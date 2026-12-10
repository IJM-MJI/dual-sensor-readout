import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from retrain import train_sim_reader as sim
from dual_sensor.provenance import STATE_STEP_SOURCES, source_hashes

ROOT = Path(__file__).resolve().parent.parent
F = ["drop_dL", "drop_da", "drop_db", "flame_dL", "flame_da", "flame_db"]
STATES = ["initial", "H2O_only", "H2_only", "simultaneous"]
SIMULTANEOUS_BIAS = 1.0


def frames():
    _, te, _, trace = sim.load(sim.DATA / "one_photo_reference")
    ok = ~te.anomaly_excluded
    cols = ["state", "RH", "H2"] + F
    s = pd.concat([trace[(trace.reason == "ok") & (sim.video_time(trace) <= 30)].assign(state="initial"),
                   te[(te.RH == 40) & (te.H2 == 0)].assign(state="initial"),
                   te[(te.RH == 40) & (te.H2 > 0) & ok].assign(state="H2_only"),
                   te[(te.RH >= 50) & (te.H2 > 0) & ok].assign(state="simultaneous")])[cols].assign(source="sim")
    p = pd.read_csv(ROOT / "data/state_step_training/paper_state_frames.csv")
    p = p.assign(RH=lambda d: d.rh)[cols].assign(source="paper")
    return pd.concat([s, p], ignore_index=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "retrained/state_step.json"))
    args = ap.parse_args(argv)
    D = frames()
    m = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=3000)).fit(D[F].values, D.state.values)
    sc, lr = m.steps[0][1], m.steps[1][1]
    order = [list(lr.classes_).index(c) for c in STATES]
    model = dict(states=STATES, features=F, mean=sc.mean_.tolist(), scale=sc.scale_.tolist(),
                 coef=lr.coef_[order].tolist(), intercept=lr.intercept_[order].tolist(),
                 bias={"simultaneous": SIMULTANEOUS_BIAS},
                 training=dict(rows={f"{a}/{b}": int(n) for (a, b), n in D.groupby(["source", "state"]).size().items()},
                               rule="paper rule: RH < 45 is dry (Sim RH40 = initial / H2_only)",
                               reference="one initial photograph (state_step.Reference)"),
                 source_sha256=source_hashes(STATE_STEP_SOURCES))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(model, indent=1), encoding="utf-8", newline="\n")
    Z = (D[F].values - sc.mean_) / sc.scale_ @ np.array(model["coef"]).T + np.array(model["intercept"])
    Z[:, STATES.index("simultaneous")] += SIMULTANEOUS_BIAS
    pred = np.array(STATES)[Z.argmax(1)]
    print("training rows", model["training"]["rows"])
    print("train-fit recall", {c: round(float((pred[D.state == c] == c).mean()), 3) for c in STATES})
    print("written", out)
    return model


if __name__ == "__main__":
    main()
