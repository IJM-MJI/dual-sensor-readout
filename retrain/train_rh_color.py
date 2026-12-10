import argparse
import json
from pathlib import Path

import numpy as np

from dual_sensor import rh_reader as fold_guard
from dual_sensor.provenance import RH_SOURCES, source_hashes
from dual_sensor.rh_reader import RHColorModel

ROOT = Path(__file__).resolve().parent.parent
STEPPED = ROOT / "data/stepped"
TRAINING_GROUPS = [
    "stepped-H2O_only", "stepped-H2O_only_2", "stepped-H2O_only_4",
    "stepped-H2O_only_5", "stepped-H2O_only_6", "stepped-H2O_only_7",
]
SETTLED_WINDOW = 1.5
PAIR = ("delta_drop_a_mean", "delta_drop_L_mean")
PAIR_CONSTRAINT = (1, -1)


def monotone_boosting():
    from sklearn.ensemble import HistGradientBoostingRegressor

    return HistGradientBoostingRegressor(
        max_iter=200, max_depth=3, learning_rate=0.1, random_state=0, monotonic_cst=list(PAIR_CONSTRAINT)
    )


def export_boosted(predictor) -> dict:
    nodes = predictor.nodes
    return {
        "feature": [int(n["feature_idx"]) for n in nodes],
        "threshold": [float(n["num_threshold"]) for n in nodes],
        "left": [int(n["left"]) for n in nodes],
        "right": [int(n["right"]) for n in nodes],
        "leaf": [bool(n["is_leaf"]) for n in nodes],
        "value": [float(n["value"]) for n in nodes],
    }


def stepped_rows(folder: Path = STEPPED, allowed=TRAINING_GROUPS) -> list[dict]:
    allowed = set(allowed)
    files = sorted(folder.glob("*.features.json"))
    if not files:
        raise SystemExit(f"no feature files in {folder}")
    rows, seen, unsettled = [], set(), 0
    for path in files:
        for row in json.loads(path.read_text(encoding="utf-8")):
            seen.add(row["group_id"])
            if row["group_id"] not in allowed:
                continue
            window = row.get("rh_window")
            if window is None or window > SETTLED_WINDOW:
                unsettled += 1
                continue
            rows.append(row)
    missing = allowed - seen
    if missing:
        raise ValueError(f"training groups that were not extracted: {sorted(missing)}")
    held = seen - allowed
    print(dict(settled=len(rows), dropped_unsettled=unsettled, trained_on=sorted(allowed), held_out=sorted(held)))
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=ROOT / "retrained/rh_color_stepped.json")
    args = parser.parse_args(argv)
    rows = stepped_rows()
    columns = list(PAIR)
    features = lambda rs: np.array([[r["features"][k] for k in columns] for r in rs])
    x, y = features(rows), [r["measured_value"] for r in rows]
    model = monotone_boosting().fit(x, y)

    out_of_fold = []
    for group in sorted({r["group_id"] for r in rows}):
        inside = [r for r in rows if r["group_id"] != group]
        outside = [r for r in rows if r["group_id"] == group]
        fold = monotone_boosting().fit(features(inside), [r["measured_value"] for r in inside])
        predicted = fold.predict(features(outside))
        out_of_fold += [(float(v), float(r["features"][fold_guard.CHANNEL])) for v, r in zip(predicted, outside)]
    guard = fold_guard.build(out_of_fold)
    print(dict(fold_guard_points=len(guard["points"]), over_readings=guard["range"], threshold=guard["threshold"]))

    parameters = dict(
        schema="rh-color-profile",
        columns=columns,
        estimator="boosting",
        baseline=float(np.ravel(model._baseline_prediction)[0]),
        trees=[export_boosted(p[0]) for p in model._predictors],
        monotonic_cst=list(PAIR_CONSTRAINT),
        settled_rh_window=SETTLED_WINDOW,
        fold_guard=guard,
        source_sha256=source_hashes(RH_SOURCES),
    )
    runtime = RHColorModel(parameters)
    portable = []
    for row in rows:
        profile = {k: v for k, v in row["features"].items() if not k.startswith(("legacy_", "delta_"))}
        baseline = {k: v - row["features"]["delta_" + k] for k, v in profile.items()}
        portable.append(runtime.read(profile, baseline, verified_rh_only=True)["rh_percent_estimate"])
    error = float(np.max(np.abs(model.predict(x) - portable)))
    if error > 1e-8:
        raise AssertionError(f"portable model differs from fitted estimator: {error}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes((json.dumps(parameters, indent=2, allow_nan=False) + "\n").replace("\n", "\r\n").encode())
    print(dict(n=len(rows), groups=sorted({r["group_id"] for r in rows}), export_error=error, path=str(args.out)))
    return args.out


if __name__ == "__main__":
    main()
