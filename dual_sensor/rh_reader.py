from __future__ import annotations

import json
import math
import statistics as st
from pathlib import Path

import cv2
import numpy as np

from dual_sensor.color import extract_profile
from dual_sensor.geometry import auto_rectangles
from dual_sensor.provenance import file_hash, verify_sources

HUMIDITY_BANDS = [32, 50, 60, 70, 80, 90]
HUMIDITY_LABELS = ["<45", "~50", "~60", "~70", "~80", "~90"]
HUMIDITY_EDGES = [20.0, 45.0, 57.5, 67.5, 77.5, 87.5]


def _index(value: float) -> int:
    for i in range(len(HUMIDITY_EDGES) - 1, 0, -1):
        if value >= HUMIDITY_EDGES[i]:
            return i
    return 0


def humidity_label(value: float) -> str:
    return HUMIDITY_LABELS[_index(value)]


def humidity_band_of_label(label: str) -> int | None:
    return dict(zip(HUMIDITY_LABELS, HUMIDITY_BANDS)).get(label)


THRESHOLD = 5.0
WINDOW = 5.0
NEIGHBOURS = 20
CHANNEL = "delta_drop_b_mean"


def build(readings: list[tuple[float, float]], *, step: float = 2.5) -> dict:
    if not readings:
        raise ValueError("no readings to build the fold guard from")
    low = min(v for v, _ in readings)
    high = max(v for v, _ in readings)
    points = []
    position = low
    while position <= high + step:
        near = [c for v, c in readings if abs(v - position) <= WINDOW]
        if len(near) >= NEIGHBOURS:
            points.append(
                {
                    "rh": round(position, 3),
                    "mean": round(st.mean(near), 6),
                    "scatter": round(max(st.pstdev(near), 1e-6), 6),
                    "n": len(near),
                }
            )
        position += step
    if not points:
        raise ValueError("the readings are too sparse to build a fold guard")
    return {
        "channel": CHANNEL,
        "threshold": THRESHOLD,
        "window": WINDOW,
        "range": [round(low, 3), round(high, 3)],
        "points": points,
        "what": "scatters of delta_drop_b_mean away from the curve this channel "
        "traces against the reading; a folded reading is far off it",
    }


def distance(guard: dict, reading: float, value: float) -> float | None:
    points = guard.get("points") or []
    if not points:
        return None
    nearest = min(points, key=lambda p: abs(p["rh"] - reading))
    if abs(nearest["rh"] - reading) > WINDOW:
        return None
    return abs(value - nearest["mean"]) / nearest["scatter"]


def check(guard: dict | None, reading: float, features: dict) -> dict:
    if not guard:
        return {"ok": True, "distance": None, "reason": None, "why": "no fold guard in this model"}
    channel = guard.get("channel", CHANNEL)
    if channel not in features:
        return {"ok": True, "distance": None, "reason": None, "why": f"{channel} not measured"}
    off = distance(guard, reading, features[channel])
    threshold = guard.get("threshold", THRESHOLD)
    if off is None:
        return {
            "ok": True,
            "distance": None,
            "reason": None,
            "why": "the reading is outside the range the guard covers",
        }
    if off <= threshold:
        return {"ok": True, "distance": round(off, 2), "reason": None, "why": None}
    return {
        "ok": False,
        "distance": round(off, 2),
        "reason": f"the droplet color is {off:.1f} scatters away from anything "
        f"this model saw at a reading of {reading:.0f} %RH, so the "
        f"reading is not supported. A humidity above the fold near "
        f"RH 95 reads this way, and so does a frame from a recording "
        f"the model was not fitted on",
        "why": None,
    }


fold_check = check


def build_features(profile, baseline):
    return dict(profile, **{"delta_" + k: v - baseline[k] for k, v in profile.items()})


class RHColorModel:
    def __init__(self, parameters):
        if parameters.get("schema") != "rh-color-profile":
            raise ValueError("unsupported RH model")
        self.parameters = parameters

    def read(self, profile, baseline, *, verified_rh_only=False):
        if not verified_rh_only:
            raise ValueError("RH-only condition required; flame response is confounded by H2")
        features = build_features(profile, baseline)
        x = np.array([features[k] for k in self.parameters["columns"]], dtype=float)
        if not np.isfinite(x).all():
            raise ValueError("nonfinite color features")
        kind = self.parameters.get("estimator", "ridge")
        if kind == "trees":
            x = x.astype(np.float32)
            predictions = []
            for tree in self.parameters["trees"]:
                node = 0
                while tree["left"][node] != -1:
                    node = (
                        tree["left"][node]
                        if x[tree["feature"][node]] <= tree["threshold"][node]
                        else tree["right"][node]
                    )
                predictions.append(tree["value"][node])
            value = float(np.mean(predictions))
        elif kind == "boosting":
            value = float(self.parameters["baseline"])
            for tree in self.parameters["trees"]:
                node = 0
                while not tree["leaf"][node]:
                    node = (
                        tree["left"][node]
                        if x[tree["feature"][node]] <= tree["threshold"][node]
                        else tree["right"][node]
                    )
                value += tree["value"][node]
        else:
            value = float(x @ np.array(self.parameters["coefficients"]) + self.parameters["intercept"])
        valid = 20 <= value <= 90
        fold = fold_check(self.parameters.get("fold_guard"), value, features)
        if valid and not fold["ok"]:
            return dict(
                rh_percent_estimate=value,
                rh_band=None,
                status="above_the_color_fold",
                fold_guard=fold,
                color_fractions={k: v for k, v in profile.items() if k.endswith("_fraction")},
            )
        label = humidity_label(value) if valid else None
        return dict(
            rh_percent_estimate=value,
            rh_band=label,
            status="experimental_rh_only" if valid else "outside_validated_range",
            fold_guard=fold,
            color_fractions={k: v for k, v in profile.items() if k.endswith("_fraction")},
        )


DEFAULT_MODEL = Path(__file__).parent / "models/rh_color_stepped.json"


class ColorHumidityReader:
    def __init__(self, dry):
        path = DEFAULT_MODEL
        if not path.exists():
            raise LookupError(f"no color model at {path}; run train_rh_color.py")
        self.model = RHColorModel(verify_sources(json.loads(path.read_text(encoding="utf-8")), path.name))
        self.model_path = path
        found = auto_rectangles(dry)
        self.rectangles = found["rectangles"]
        self.located = {
            "aperture": [float(v) for v in found["aperture"]],
            "quarter_turns": int(found["quarter_turns"]),
            "rotation_source": found.get("rotation_source"),
            "margin": found["margin"],
            "drop_growth": found["drop_growth"],
            "rectangles_from": "located automatically",
        }
        self.tracker = found["regions"]
        _, quality = self.tracker.measure(dry)
        if quality.get("reason") != "ok":
            raise LookupError(f"the dry photograph did not track its own masks ({quality.get('reason')})")
        self.baseline = extract_profile(dry, self.tracker, quality)

    def read(self, frame, *, verified_rh_only: bool) -> dict:
        if not verified_rh_only:
            return {
                "value": None,
                "source": "color",
                "reason": "hydrogen present; the color model is fitted on "
                "humidity-only recordings and the flame is confounded",
            }
        reading, quality = self.tracker.measure(frame)
        if reading is None:
            return {
                "value": None,
                "source": "color",
                "reason": f"masks could not be tracked ({quality.get('reason')})",
            }
        try:
            profile = extract_profile(frame, self.tracker, quality)
            out = self.model.read(profile, self.baseline, verified_rh_only=True)
        except ValueError as error:
            return {"value": None, "source": "color", "reason": str(error)}
        if out["status"] == "above_the_color_fold":
            reason = out["fold_guard"]["reason"]
        elif not out["rh_band"]:
            reason = "outside the 20-90 %RH range the model was fitted on"
        else:
            reason = None
        return {
            "value": humidity_band_of_label(out["rh_band"]),
            "band": out["rh_band"],
            "percent": float(out["rh_percent_estimate"]),
            "source": "color",
            "status": out["status"],
            "tracking_score": float(quality.get("score", float("nan"))),
            "fold_distance": out.get("fold_guard", {}).get("distance"),
            "reason": reason,
        }

    def provenance(self) -> dict:
        return {
            "model": str(self.model_path.name),
            "estimator": self.model.parameters.get("estimator"),
            "trained_on": self.model.parameters.get("n"),
            "rectangles": {k: [round(float(v), 4) for v in box] for k, box in self.rectangles.items()},
            **self.located,
        }


DOMAIN = dict(
    min_rh_percent=20.0,
    max_rh_percent=90.0,
    basis="Conservative existing RH-only range; rising color response before the fold.",
    high_rh_report="supported_upper_range_saturates_to_~90",
    b_fold_guard_required=True,
    independent_validation=False,
)


def training_input(image):
    h, w = image.shape[:2]
    s = min(1.0, 960 / max(h, w))
    return cv2.resize(image, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)

HIGH_BAND_MAX = 95.0


def supported_high_band(answer):
    if answer.get("status") != "outside_validated_range":
        return answer
    value = answer.get("percent")
    if value is None or not math.isfinite(float(value)) or not 90 <= float(value) <= HIGH_BAND_MAX:
        return answer
    distance = answer.get("fold_distance")
    return dict(
        answer,
        status="ok",
        reader_status="ok",
        band="~90",
        rh_band="~90",
        value=90,
        percent=90.0,
        rh_percent=90.0,
        h2_stage=0,
        automatic_state="H2O_only",
        automatic_route="rh_only",
        reason=None,
        rh_high_band=dict(
            action="upper_band_saturation",
            original_status=answer["status"],
            original_estimate=float(value),
            fold_distance=None if distance is None else float(distance),
            continuous_quantification=False,
            display="~90",
            meaning="upper RH band: estimates from 90 to 95 %RH; not an exact 90% measurement",
        ),
    )


def read_pair(initial, reaction):
    if initial is None or reaction is None:
        raise ValueError("both photographs must be readable")
    try:
        reader = ColorHumidityReader(initial)
        answer = reader.read(reaction, verified_rh_only=True)
        native_status = answer.get("status")
        answer["reader_status"] = native_status
        usable = (
            answer.get("value") is not None
            and answer.get("band") is not None
            and native_status in (None, "ok", "experimental_rh_only")
        )
        answer["status"] = "ok" if usable else native_status or "rejected"
        answer["model"] = reader.provenance()
        answer["model_sha256"] = file_hash(reader.model_path)
        answer["condition"] = "rh_only"
        return answer
    except (LookupError, ValueError) as error:
        return dict(status="rejected", reason=str(error), condition="rh_only")


def read_rh_only(initial, reaction):
    answer = read_pair(training_input(initial), training_input(reaction))
    if answer.get("status") == "ok":
        answer = dict(
            answer,
            automatic_state="H2O_only" if answer["band"] != "<45" else "initial",
            automatic_route="rh_only",
            h2_stage=0,
            rh_band=answer["band"],
            extraction_version="rh-training-resize-full-field",
        )
    answer = supported_high_band(answer)
    answer = dict(answer, rh_quantification_domain=dict(DOMAIN))
    if answer.get("status") == "above_the_color_fold":
        answer["reason"] = (
            "The droplet color is outside the response range of the RH model; it cannot be read (high-humidity color change or different capture conditions)."
        )
        answer["rh_band"] = None
    elif answer.get("status") == "outside_validated_range":
        answer["reason"] = "Outside the quantitative RH range (20–90 %); high humidity is not quantified."
        answer["rh_band"] = None
    return answer
