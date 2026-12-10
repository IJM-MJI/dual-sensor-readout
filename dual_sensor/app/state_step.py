import hashlib
import importlib.util
import json
from collections import OrderedDict
from pathlib import Path
from threading import RLock

import cv2
import numpy as np

from dual_sensor import geometry as _geometry_package
from dual_sensor import reference_regions as _rr_package
from dual_sensor.h2_reader import BackgroundGuardReader, load_model
from dual_sensor.provenance import verify_sources
from dual_sensor.rh_reader import read_rh_only
from dual_sensor.segment import resize

FROZEN = Path(__file__).resolve().parents[1] / "models/app"
H2_MODEL = Path(__file__).resolve().parents[1] / "models/h2_balanced/model.json"
WORKING_SIDE = 960


def _private_copy(module, name):
    spec = importlib.util.spec_from_file_location(f"dual_sensor._{name}_960", module.__file__)
    copy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(copy)
    return copy


_rr = _private_copy(_rr_package, "reference_regions")
_rr.resize = lambda frame: resize(frame, WORKING_SIDE)
_geometry = _private_copy(_geometry_package, "geometry")
_geometry.ReferenceRegions = _rr.ReferenceRegions
auto_rectangles = _geometry.auto_rectangles
SIM = verify_sources(json.loads((FROZEN / "sim_reader.json").read_text(encoding="utf-8")), "sim_reader.json")
STATE = verify_sources(json.loads((FROZEN / "state_step.json").read_text(encoding="utf-8")), "state_step.json")
RHS, H2S = [40, 50, 60, 70, 80], [0, 1, 2, 3, 4]
CELLS = [tuple(c) for c in SIM["cells"]]
KEYS = [f"{s}_{c}" for s in ("flame", "drop") for c in "Lab"]


def _prep(cells):
    return [
        (np.array(c["mean"]), np.linalg.inv(np.array(c["cov"])), np.linalg.slogdet(np.array(c["cov"]))[1])
        for c in cells
    ]


DROP, DROP_RH, FLAME, FLAME_H2 = (_prep(SIM[k]) for k in ("drop", "drop_rh", "flame", "flame_h2"))
FLAME_H2_LA = _prep([dict(mean=c["mean"][:2], cov=[r[:2] for r in c["cov"][:2]]) for c in SIM["flame_h2"]])
BW = np.array([SIM["h2_flame_b_weight"].get(str(r), 1.0) for r, _ in CELLS])


def _loglik(cells, x):
    return np.array([-0.5 * (len(x) * np.log(2 * np.pi) + ld + (x - mu) @ ic @ (x - mu)) for mu, ic, ld in cells])


def _marginals(L):
    P = np.exp(L - L.max())
    P = (P / P.sum()).reshape(len(RHS), len(H2S))
    return P.sum(1), P.sum(0)


def read_sim(f, ref_drop_chroma, h2_min=0, rh_min=0):
    xd = np.array([f["drop_da"], f["drop_dL"]])
    xf = np.array([f["flame_dL"], f["flame_da"], f["flame_db"]])
    p_rh, _ = _marginals(
        _loglik(DROP_RH, xd * (SIM["drop_chroma_mean"] / ref_drop_chroma)) + SIM["rh_flame_weight"] * _loglik(FLAME, xf)
    )
    full, la = _loglik(FLAME_H2, xf), _loglik(FLAME_H2_LA, xf[:2])
    _, p_h2 = _marginals(_loglik(DROP, xd) + la + BW * (full - la))
    h2 = H2S[int(np.argmax(np.where(np.array(H2S) >= h2_min, p_h2, -1)))]
    rh = RHS[int(np.argmax(np.where(np.array(RHS) >= rh_min, p_rh, -1)))]
    return dict(
        RH=rh,
        H2=h2,
        p_rh={str(r): round(float(p), 4) for r, p in zip(RHS, p_rh)},
        p_h2={str(h): round(float(p), 4) for h, p in zip(H2S, p_h2)},
    )


def classify_state(f):
    x = (np.array([f[k] for k in STATE["features"]]) - STATE["mean"]) / np.array(STATE["scale"])
    z = np.array(STATE["coef"]) @ x + np.array(STATE["intercept"])
    for s, b in STATE["bias"].items():
        z[STATE["states"].index(s)] += b
    p = np.exp(z - z.max())
    p /= p.sum()
    return STATE["states"][int(z.argmax())], {s: round(float(v), 4) for s, v in zip(STATE["states"], p)}


def _clean(tracker):
    for name in ("flame", "drop"):
        mask = tracker.masks[name]
        x0, y0, x1, y1 = tracker.boxes[name]
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        if count <= 2:
            continue
        largest = stats[1:, cv2.CC_STAT_AREA].argmax() + 1
        keep = np.zeros(count, bool)
        keep[largest] = True
        for i in range(1, count):
            if i == largest:
                continue
            left, top, w, h, area = stats[i]
            border = left <= x0 or top <= y0 or left + w >= x1 or top + h >= y1
            thin = min(w, h) <= 3 or area / float(w * h) < 0.25
            keep[i] = not (border or thin)
        tracker.masks[name] = keep[labels].astype(np.uint8)


class Reference:
    def __init__(self, initial):
        self.tracker = _rr.ReferenceRegions(initial, auto_rectangles(initial)["rectangles"])
        _clean(self.tracker)
        base, _ = self.tracker.measure(initial)
        if base is None:
            raise LookupError("initial photograph could not be measured")
        self.base = {k: float(v) for k, v in base.items()}
        self.ref_drop_chroma = float(np.hypot(round(self.base["drop_a"], 3), round(self.base["drop_b"], 3)))

    def read(self, photo):
        r, info = self.tracker.measure(photo)
        if r is None:
            return dict(status="rejected", reason=info["reason"])
        f = {f'{k.split("_")[0]}_d{k.split("_")[1]}': round(r[k] - self.base[k], 3) for k in KEYS}
        return dict(status="ok", features=f, score=info.get("score"))


_references = OrderedDict()
_lock = RLock()


def _reference(initial, keep=8):
    key = (initial.shape, hashlib.sha256(initial.tobytes()).hexdigest())
    with _lock:
        if key not in _references:
            _references[key] = Reference(initial)
            if len(_references) > keep:
                _references.popitem(last=False)
        return _references[key]


def read_staged(initial, reaction, *, state_hint=None):
    if state_hint == "no_sensor":
        return dict(status="rejected", reason="no sensor found in the photograph")
    try:
        ref = _reference(initial)
        r = ref.read(reaction)
    except (LookupError, ValueError, cv2.error) as error:
        r = dict(status="rejected", reason=str(error))
    if r["status"] != "ok":
        return dict(status="rejected", reason=r["reason"])
    state, probability = classify_state(r["features"])
    step = dict(used=True, state=state, probability=probability, features=r["features"], browser_hint=state_hint)
    common = dict(automatic_state=state, automatic_route="state_step", state_step=step)
    if state == "initial":
        return dict(status="ok", h2_stage=0, h2_setting_percent=0.0, rh_band="<45", **common)
    if state == "simultaneous":
        v = read_sim(r["features"], ref.ref_drop_chroma, h2_min=1, rh_min=50)
        return dict(
            status="ok",
            h2_stage=v["H2"],
            h2_setting_percent=float(v["H2"]),
            rh_band=f'~{v["RH"]}',
            rh_percent=float(v["RH"]),
            concentration_reader="sim",
            sim_reader=v,
            **common,
        )
    if state == "H2O_only":
        answer = read_rh_only(initial, reaction)
        if answer.get("status") == "ok" and answer.get("rh_band") == "<45":
            step["rh_band_raised_from"] = "<45"
            step["rh_percent_raised_from"] = answer.get("rh_percent", answer.get("percent"))
            answer = dict(answer, rh_band="~50", band="~50", value=50, percent=50.0, rh_percent=50.0)
        return dict(answer, h2_stage=0, concentration_reader="rh_only", **common)
    answer = BackgroundGuardReader(initial, policy="ink_halo_guard").read(reaction, load_model(H2_MODEL))
    if answer.get("status") == "ok" and answer.get("h2_stage", 0) < 1:
        step["h2_stage_raised_from"] = answer.get("h2_stage")
        answer = dict(answer, h2_stage=1)
    return dict(answer, rh_band="<45", concentration_reader="h2_only", **common)


def final_reading(answer, hint=None):
    ok = answer.get("status") == "ok"
    return dict(
        status=answer.get("status"),
        state=answer.get("automatic_state") if ok else hint,
        h2_stage=answer.get("h2_stage") if ok else None,
        rh_band=(answer.get("rh_band") or answer.get("band")) if ok else None,
        h2_setting_percent=answer.get("h2_setting_percent") if ok else None,
        rh_percent=answer.get("rh_percent", answer.get("percent")) if ok else None,
        route=answer.get("automatic_route"),
        reason=answer.get("reason"),
        details=answer,
    )
