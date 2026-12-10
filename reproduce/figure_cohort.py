import argparse
import csv
import json
import math
import os
import warnings
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data/figure_cohort"
STATES = ["initial", "H2_only", "H2O_only", "simultaneous"]
OUTPUTS = STATES + ["undecided"]
BANDS = ["<45", "~50", "~60", "~70", "~80", "~90"]
EXPECTED = {'four-state': (599, 600), 'initial': (78, 78), 'H2_only': (152, 153), 'H2O_only': (169, 169), 'simultaneous': (200, 200), 'H2 stage, H2-only experiment': (186, 200), 'RH band, RH-only experiment': (192, 200), 'H2 stage, simultaneous experiment': (192, 200), 'RH band, simultaneous experiment': (190, 200)}


BROWSER_STATE_HINT = "undecided"
BROWSER_PHOTO_ALIGNMENT = False


def rows(path):
    with open(path, encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def read(job):
    warnings.simplefilter("ignore")
    import cv2

    from dual_sensor.app import final_reading, read_staged
    from dual_sensor.geometry import align_pair

    initial_path, reaction_path, hint, aligned = job
    initial, reaction = cv2.imread(initial_path), cv2.imread(reaction_path)
    if aligned:
        reaction, _ = align_pair(initial, reaction)
    answer = read_staged(initial, reaction, state_hint=hint)
    return json.loads(json.dumps(final_reading(answer, hint), allow_nan=False))


def finite(value):
    return isinstance(value, (int, float)) and math.isfinite(value)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--photos", type=Path, required=True, help="folder of the Figure cohort photographs record (cases.csv, photos/)"
    )
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    photos = {r["case_id"]: r for r in rows(args.photos / "cases.csv")}
    reference = rows(DATA / "reference.csv")
    jobs = [
        (
            str(args.photos / "photos" / photos[r["case_id"]]["initial"]),
            str(args.photos / "photos" / photos[r["case_id"]]["reaction"]),
            BROWSER_STATE_HINT,
            BROWSER_PHOTO_ALIGNMENT,
        )
        for r in reference
    ]
    with ProcessPoolExecutor(args.workers) as pool:
        answers = list(pool.map(read, jobs, chunksize=4))

    out = []
    for r, a in zip(reference, answers):
        ok = a["status"] == "ok"
        out.append(
            dict(
                case_id=r["case_id"],
                status=a["status"],
                state=a["state"],
                h2_stage=int(a["h2_stage"]) if ok and a["h2_stage"] is not None else "",
                rh_band=a["rh_band"] if ok and a["rh_band"] in BANDS else "",
                h2_setting=a["h2_setting_percent"] if ok and finite(a["h2_setting_percent"]) else "",
                rh_percent=a["rh_percent"] if ok and finite(a["rh_percent"]) else "",
            )
        )
    with open(ROOT / "cohort/figure_cohort_answers.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(out)

    pairs = list(zip(reference, out))
    matrix = Counter((r["reference_state"], o["state"]) for r, o in pairs)
    print("Four-state confusion matrix (rows: reference, columns: app)")
    print(f"{'':14s}" + "".join(f"{s:>14s}" for s in OUTPUTS))
    for s in STATES:
        print(f"{s:14s}" + "".join(f"{matrix[(s, p)]:>14d}" for p in OUTPUTS))
    got = {"four-state": (sum(matrix[(s, s)] for s in STATES), len(pairs))}
    for s in STATES:
        got[s] = (matrix[(s, s)], sum(matrix[(s, p)] for p in OUTPUTS))

    def agree(subset, field, ref):
        return sum(str(o[field]) == r[ref] for r, o in subset), len(subset)

    experiment = {k: [(r, o) for r, o in pairs if r["experiment"] == k] for k in ("h2", "rh", "simultaneous")}
    got["H2 stage, H2-only experiment"] = agree(experiment["h2"], "h2_stage", "reference_h2_stage")
    got["RH band, RH-only experiment"] = agree(experiment["rh"], "rh_band", "reference_rh_band")
    got["H2 stage, simultaneous experiment"] = agree(experiment["simultaneous"], "h2_stage", "reference_h2_stage")
    got["RH band, simultaneous experiment"] = agree(experiment["simultaneous"], "rh_band", "reference_rh_band")

    print()
    for name, (k, n) in got.items():
        print(f"{name}: {k}/{n} ({100 * k / n:.1f}%)")
    same = [name for name in EXPECTED if got[name] == EXPECTED[name]]
    print(
        f"\n{len(same)}/{len(EXPECTED)} counts identical to the reported cohort values",
        "" if len(same) == len(EXPECTED) else {k: (got[k], v) for k, v in EXPECTED.items() if got[k] != v},
    )


if __name__ == "__main__":
    main()
