import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import multivariate_normal as mvn

from dual_sensor.provenance import STATE_STEP_SOURCES, source_hashes

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data/sim_training"
RHS, H2S = [40, 50, 60, 70, 80], [0, 1, 2, 3, 4]
CELLS = [(r, h) for r in RHS for h in H2S]
DROP_F, FLAME_F = ["drop_da", "drop_dL"], ["flame_dL", "flame_da", "flame_db"]
WEND = {0: 88, 1: 148, 2: 208, 3: 268, 4: 328}
SEGMENT = 331
FLAME_H2_CHIPS = {
    40: ["80_1"],
    50: ["90_3", "80_1"],
    60: ["80_1", "90_3"],
    70: ["80_1", "90_1"],
    80: ["80_1", "90_3", "90_1"],
}
TEST_CHIPS = ["90_2", "90_4", "80_2", "80_4"]
EXTRA_FLAME_CHIP = "80_2"
L_SPREAD = {(40, 1): 4.0, (60, 4): 4.0, (70, 4): 4.0, (80, 4): 4.0}
RH_FLAME_WEIGHT = 0.25
H2_FLAME_B_WEIGHT = {40: 0.25, 50: 0.25}
ZERO_WINDOW = (62, 76)


def video_time(df):
    return df.t - SEGMENT * (df.RH - 40) // 10


def late(df):
    return df[video_time(df) >= df.H2.map(WEND) - 14]


def load(tables=DATA):
    th = late(pd.read_csv(DATA / "sim_chips.csv")).dropna(subset=FLAME_F)
    te = pd.read_csv(tables / "test_chips.csv")
    te = late(te[te.reason == "ok"]).dropna(subset=DROP_F + FLAME_F)
    ref = json.loads((tables / "test_chip_reference.json").read_text(encoding="utf-8"))
    chroma = {s: float(np.hypot(ref[s]["drop_a"], ref[s]["drop_b"])) for s in te.series.unique()}
    trace = pd.read_csv(tables / "test_chips_rh40_1s.csv")
    zero = trace[(trace.reason == "ok") & video_time(trace).between(*ZERO_WINDOW)].assign(H2=0)
    assert zero.groupby("series").size().eq(15).all()
    te = pd.concat([te[~((te.RH == 40) & (te.H2 == 0))], zero[te.columns]], ignore_index=True)
    te["residual_H2_0"] = (te.H2 == 0) & (te.RH >= 50)
    te["rh_scored"] = te.H2 > 0
    te["ref_drop_chroma"] = te.series.map(chroma)
    te["anomaly_excluded"] = (te.series == "80_2") & (te.RH == 80) & (te.H2 == 4)
    te = te.sort_values(["series", "RH", "t"], key=lambda c: c.map(TEST_CHIPS.index) if c.name == "series" else c,
                        kind="stable").reset_index(drop=True)
    return th, te, chroma, trace


def gauss(g, spread=1.0):
    c = np.cov(g.T) + np.eye(g.shape[1]) * 0.05
    c[0, :] *= spread
    c[:, 0] *= spread
    return g.mean(0), c


def flame_cells(th, chips=None, extra=None):
    res = []
    for r, h in CELLS:
        src = th if (chips is None or h == 0) else th[th.series.isin(chips[r])]
        g = src[(src.RH == r) & (src.H2 == h)][FLAME_F].values
        if chips is not None and h > 0 and extra is not None:
            g = np.concatenate([g, extra[(extra.RH == r) & (extra.H2 == h)][FLAME_F].values])
        res.append(gauss(g, L_SPREAD.get((r, h), 1.0) if chips is not None else 1.0))
    return res


def drop_cells(src, scale=None):
    src = src[src.H2 > 0]
    X = src[DROP_F].values * (1.0 if scale is None else scale.loc[src.index].values[:, None])
    return [gauss(X[((src.RH == r) & (src.H2 == max(h, 1))).values]) for r, h in CELLS]


def build(train, flame, flame_h2, chroma):
    mean = float(np.mean([chroma[s] for s in train.series.unique()]))
    scale = pd.Series(mean / train.ref_drop_chroma.values, index=train.index)
    return dict(drop=drop_cells(train), drop_rh=drop_cells(train, scale), flame=flame, flame_h2=flame_h2,
                drop_chroma_mean=mean, rh_flame_weight=RH_FLAME_WEIGHT, h2_flame_b_weight=H2_FLAME_B_WEIGHT)


def loglik(cells, X):
    return np.stack([mvn(m, c, allow_singular=True).logpdf(X) for m, c in cells], 1)


def posterior(drop, Xd, flame, Xf, flame_weight=1.0, b_weight=None):
    full = loglik(flame, Xf)
    if b_weight is not None:
        la = np.stack([mvn(m[:2], c[:2, :2], allow_singular=True).logpdf(Xf[:, :2]) for m, c in flame], 1)
        full = la + b_weight[None] * (full - la)
    L = loglik(drop, Xd) + flame_weight * full
    P = np.exp(L - L.max(1, keepdims=True))
    return (P / P.sum(1, keepdims=True)).reshape(-1, len(RHS), len(H2S))


def read(model, df):
    Xd, Xf = df[DROP_F].values, df[FLAME_F].values
    k = model["drop_chroma_mean"] / df["ref_drop_chroma"].values.astype(float)
    P = posterior(model["drop_rh"], Xd * k[:, None], model["flame"], Xf, flame_weight=model["rh_flame_weight"])
    rh = np.array(RHS)[P.sum(2).argmax(1)]
    bw = np.array([float(model["h2_flame_b_weight"].get(r, 1.0)) for r, _ in CELLS])
    P = posterior(model["drop"], Xd, model["flame_h2"], Xf, b_weight=bw)
    return rh, np.array(H2S)[P.sum(1).argmax(1)]


def score(th, te, chroma):
    flame = flame_cells(th)
    flame_h2 = flame_cells(th, FLAME_H2_CHIPS, te[(te.series == EXTRA_FLAME_CHIP) & (te.H2 > 0) & ~te.anomaly_excluded])
    flame_h2_no_extra = flame_cells(th, FLAME_H2_CHIPS)
    parts = []
    for s in sorted(te.series.unique()):
        ho = te[te.series == s].copy()
        model = build(te[te.series != s], flame, flame_h2_no_extra if s == EXTRA_FLAME_CHIP else flame_h2, chroma)
        ho["RH_read"], ho["H2_read"] = read(model, ho)
        parts.append(ho)
    P = pd.concat(parts)
    h = P[~P.anomaly_excluded & ~P.residual_H2_0]
    r = P[~P.anomaly_excluded & P.rh_scored]
    result = dict(n_rh=len(r), n_h2=len(h),
                  rh_exact=round(float((r.RH == r.RH_read).mean()), 3),
                  rh_within10=round(float((abs(r.RH - r.RH_read) <= 10).mean()), 3),
                  h2_exact=round(float((h.H2 == h.H2_read).mean()), 3),
                  h2_within1=round(float((abs(h.H2 - h.H2_read) <= 1).mean()), 3))
    return result, build(te, flame, flame_h2, chroma)


def to_json(model):
    def cells(k):
        return [dict(mean=[float(x) for x in mu], cov=[[float(x) for x in row] for row in c]) for mu, c in model[k]]

    return dict(cells=[list(c) for c in CELLS], drop_features=DROP_F,
                flame_features=FLAME_F, drop=cells("drop"), drop_rh=cells("drop_rh"), flame=cells("flame"),
                flame_h2=cells("flame_h2"), drop_chroma_mean=float(model["drop_chroma_mean"]),
                rh_flame_weight=float(model["rh_flame_weight"]),
                h2_flame_b_weight={str(k): float(v) for k, v in model["h2_flame_b_weight"].items()},
                source_sha256=source_hashes(STATE_STEP_SOURCES))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "retrained/sim_reader.json"))
    args = ap.parse_args(argv)
    th, te, chroma, _ = load()
    result, model = score(th, te, chroma)
    print("leave-one-test-chip-out", json.dumps(result))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(to_json(model)), encoding="utf-8")
    print("written", out)
    return result


if __name__ == "__main__":
    main()
    sys.exit(0)
