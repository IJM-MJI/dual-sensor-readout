import argparse
import csv
import json
import math
from pathlib import Path

from dual_sensor.rh_reader import RHColorModel

ROOT = Path(__file__).resolve().parent.parent
EXPECTED = {
    "H2, simultaneous experiment": (200, 200, 0.040, 0.200, -0.020),
    "RH, RH-only recording, RH model": (394, 394, 3.30, 4.62, -2.96),
}


def rows(path):
    with open(path, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def number(text):
    return float(text) if text not in ("", "None") else None


def errors(pairs):
    e = [p - r for r, p in pairs if p is not None and r is not None]
    n = len(e)
    return n, len(pairs), sum(map(abs, e)) / n, math.sqrt(sum(x * x for x in e) / n), sum(e) / n


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    cohort = {r["case_id"]: r for r in rows(ROOT / "cohort/figure_cohort_answers.csv")}
    reference = [r for r in rows(ROOT / "data/figure_cohort/reference.csv") if r["experiment"] == "simultaneous"]
    h2_cohort = [
        (number(r["reference_h2_flow_setting"]), number(cohort[r["case_id"]]["h2_setting"])) for r in reference
    ]
    model = RHColorModel(json.loads((ROOT / "dual_sensor/models/rh_color_stepped.json").read_text(encoding="utf-8")))
    rh_model = []
    for f in rows(ROOT / "data/rh_only_holdout/frames.csv"):
        logged = float(f["logged_rh"])
        if not 45 <= logged <= 90:
            continue
        profile = {k: float(v) for k, v in f.items() if k.startswith("drop_")}
        baseline = {k: v - float(f["delta_" + k]) for k, v in profile.items()}
        a = model.read(profile, baseline, verified_rh_only=True)
        ok = a["status"] == "experimental_rh_only" and math.isfinite(a["rh_percent_estimate"])
        rh_model.append((logged, a["rh_percent_estimate"] if ok else None))
    rh_app = [
        (float(r["logged_rh"]), number(r["app_rh_percent"]))
        for r in rows(ROOT / "data/rh_only_holdout/app_answers.csv")
        if 45 <= float(r["logged_rh"]) <= 90
    ]

    got = {
        "H2, simultaneous experiment": errors(h2_cohort),
        "RH, RH-only recording, RH model": errors(rh_model),
        "RH, RH-only recording, complete app": errors(rh_app),
    }
    unit = {"H2": "percentage points of the H2 flow setting", "RH": "%RH"}
    for name, (n, total, mae, rmse, bias) in got.items():
        print(f"{name}: estimates {n}/{total} | MAE {mae:.3f} | RMSE {rmse:.3f} | bias {bias:+.3f} ({unit[name[:2]]})")
    same = [
        k
        for k, v in EXPECTED.items()
        if got[k][:2] == v[:2] and all(round(g, len(str(e).split(".")[1])) == e for g, e in zip(got[k][2:], v[2:]))
    ]
    print(
        f"\n{len(same)}/{len(EXPECTED)} results identical to the reported values (rounded as printed there)",
        "" if len(same) == len(EXPECTED) else {k: (got[k], v) for k, v in EXPECTED.items() if k not in same},
    )


if __name__ == "__main__":
    main()
