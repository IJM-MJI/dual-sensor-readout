import csv
import json
from pathlib import Path

import numpy as np

from dual_sensor.h2_reader import fit_prototypes, load_model
ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "dual_sensor/models/h2_balanced/model.json"
PAIRS = ROOT / "data/h2_training/pairs.csv"


def rows(model):
    with open(PAIRS, encoding="utf-8") as fh:
        pairs = list(csv.DictReader(fh))
    recorded = [(p["group"], p["stage"], p["initial_sha256"], p["reaction_sha256"]) for p in model["training_photos"]]
    listed = [(p["group"], int(p["stage"]), p["initial_sha256"], p["reaction_sha256"]) for p in pairs]
    if listed != recorded:
        raise ValueError("data/h2_training/pairs.csv does not list the model's training photographs")
    return [dict(group=p["group"], stage=int(p["stage"]), delta=float(p["delta"])) for p in pairs]


def main():
    model = load_model(MODEL)
    pairs = rows(model)
    reproduced = fit_prototypes(pairs)
    difference = float(np.max(np.abs(np.array(reproduced["prototypes"]) - model["prototypes"])))
    if difference > 1e-10 or abs(reproduced["scale"] - model["scale"]) > 1e-10:
        raise ValueError("calibration differs from frozen release")
    print(
        json.dumps(
            dict(
                status="reproduced",
                photo_pairs=len(pairs),
                maximum_prototype_difference=difference,
                independent_test=False,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
