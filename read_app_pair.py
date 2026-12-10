import argparse
import csv
import json
import sys
import warnings
from pathlib import Path

import cv2

from dual_sensor.app import final_reading, read_staged

STATES = ["initial", "H2_only", "H2O_only", "simultaneous", "undecided", "no_sensor"]
DEMO = Path(__file__).resolve().parent / "demo"


def read(initial, reaction, state_hint):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        answer = read_staged(initial, reaction, state_hint=state_hint)
        return final_reading(answer, state_hint)


def demo():
    with open(DEMO / "pairs.csv", encoding="utf-8") as fh:
        pairs = list(csv.DictReader(fh))
    fields = ("state", "h2_stage", "rh_band")
    columns = ("automatic_state", "h2_stage", "rh_band")
    matched = 0
    for p in pairs:
        answer = read(
            cv2.imread(str(DEMO / p["initial"])), cv2.imread(str(DEMO / p["reaction"])), p["state_hint"]
        )
        got = ["" if answer.get(f) is None else str(answer[f]) for f in fields]
        ok = got == [p[c] for c in columns]
        matched += ok
        print(
            f"{p['pair']:<14} {' '.join(f'{f}={v}' for f, v in zip(fields, got)):<60} {'match' if ok else 'DIFFERENT'}"
        )
    print(f"{matched}/{len(pairs)} match the expected answers")
    return 0 if matched == len(pairs) else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--demo", action="store_true", help="read the demo pairs (demo/pairs.csv)")
    parser.add_argument("--initial")
    parser.add_argument("--reaction")
    parser.add_argument("--state-hint", choices=STATES)
    parser.add_argument("--out", help="write the answer here instead of stdout")
    args = parser.parse_args(argv)
    if args.demo:
        return demo()
    if not (args.initial and args.reaction):
        parser.error("--initial and --reaction are required (or --demo)")
    initial, reaction = cv2.imread(args.initial), cv2.imread(args.reaction)
    for name, image in (("initial", initial), ("reaction", reaction)):
        if image is None:
            parser.error(f"cannot read the {name} photograph")
    answer = read(initial, reaction, args.state_hint)
    text = json.dumps(answer, ensure_ascii=False, indent=1, allow_nan=False)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    else:
        sys.stdout.write(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
