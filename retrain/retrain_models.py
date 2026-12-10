import json
import sys
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "retrained"
warnings.filterwarnings("ignore")


def rh_model():
    from retrain import train_rh_color

    return train_rh_color.main(["--out", str(OUT / "rh_color_stepped.json")])


def rh_difference(path):
    from retrain.train_rh_color import stepped_rows

    shipped = json.loads((ROOT / "dual_sensor/models/rh_color_stepped.json").read_text(encoding="utf-8"))
    refit = json.loads(path.read_text(encoding="utf-8"))
    if refit == shipped:
        return dict(identical=True)
    rows = stepped_rows()
    X = np.array([[r["features"][c] for c in shipped["columns"]] for r in rows], dtype=float)

    def boosted(m):
        out = np.full(len(X), float(m["baseline"]))
        for t in m["trees"]:
            for i, x in enumerate(X):
                node = 0
                while not t["leaf"][node]:
                    node = t["left"][node] if x[t["feature"][node]] <= t["threshold"][node] else t["right"][node]
                out[i] += t["value"][node]
        return out

    pa, pb = boosted(shipped), boosted(refit)
    band = lambda v: np.searchsorted([45, 57.5, 67.5, 77.5, 87.5], v, side="right")
    return dict(
        identical=False,
        frames=len(rows),
        mean_abs_difference_rh=float(np.abs(pa - pb).mean()),
        max_abs_difference_rh=float(np.abs(pa - pb).max()),
        band_agreement=float((band(pa) == band(pb)).mean()),
    )


def h2_prototypes():
    from dual_sensor.h2_reader import fit_prototypes, load_model
    from reproduce.h2_balanced_calibration import rows as h2_rows

    model = load_model(ROOT / "dual_sensor/models/h2_balanced/model.json")
    rows = h2_rows(model)
    refit = fit_prototypes(rows)
    difference = float(np.max(np.abs(np.array(refit["prototypes"]) - model["prototypes"])))
    return dict(
        photo_pairs=len(rows),
        max_prototype_difference=difference,
        identical=difference <= 1e-10 and abs(refit["scale"] - model["scale"]) <= 1e-10,
    )


def json_difference(a, b):
    if isinstance(a, dict):
        assert set(a) == set(b)
        return max([json_difference(a[k], b[k]) for k in a] or [0.0])
    if isinstance(a, list):
        assert len(a) == len(b)
        return max([json_difference(x, y) for x, y in zip(a, b)] or [0.0])
    if isinstance(a, (int, float)) and not isinstance(a, bool):
        return abs(float(a) - float(b))
    assert a == b
    return 0.0


def app_model(name, train):
    path = OUT / name
    result = train.main(["--out", str(path)])
    shipped = json.loads((ROOT / "dual_sensor/models/app" / name).read_text(encoding="utf-8"))
    difference = json_difference(shipped, json.loads(path.read_text(encoding="utf-8")))
    out = dict(max_abs_difference=difference, identical=difference == 0.0)
    if name == "sim_reader.json":
        out["leave_one_test_chip_out"] = result
    return out


def main():
    from retrain import train_sim_reader, train_state_step

    OUT.mkdir(exist_ok=True)
    results = dict(rh_color_model=rh_difference(rh_model()), h2_balanced_prototypes=h2_prototypes(),
                   sim_reader=app_model("sim_reader.json", train_sim_reader),
                   state_step=app_model("state_step.json", train_state_step))
    (OUT / "report.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(json.dumps(results, indent=1))
    exact = ("rh_color_model", "h2_balanced_prototypes", "sim_reader", "state_step")
    return 0 if all(results[k]["identical"] for k in exact) else 1


if __name__ == "__main__":
    sys.exit(main())
