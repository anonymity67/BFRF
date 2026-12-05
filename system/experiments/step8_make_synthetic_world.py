"""Builds the synthetic twin of input/step1_launch_history.csv (seed 0, fully reproducible).
    python system/experiments/step8_make_synthetic_world.py
Same 7,240 rows, same dates, vehicles, providers, test flags and masses as the REAL file. Only the outcomes are re-drawn from a PLANTED model, so the truth is known.
  output/step8_synthetic/launch_history_synth_totals.csv : real columns + true_q. Outcomes follow the same chain + readout the sandbox fits (what a data-poor provider has).
  output/step8_synthetic/launch_history_synth_rich.csv   : same, but failure ALSO depends on the timing of events in a per-launch event stream (what a well-instrumented operator has).
  output/step8_synthetic/synth_rich_streams.npz          : the streams, X[7240, 60 steps, 6 channels] (bool), aligned row for row with the rich csv.
The planted timing signal is the 'L1 longer lags' rung of the difficulty ladder (channel 0 then channel 1 within 1-8 steps, minus the reverse), so totals carry no signal."""
import sys, numpy as np, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT))
from bfrf.paths import data_path
from bfrf.step2_5_engine import Engine, fbin, K_FRAIL, EPISODES, fit_logistic
from bfrf.step8_synthetic import make_ladder_world

SEED, RICH_STRENGTH, LEVEL = 0, 1.2, "L1 longer lags"
real = pd.read_csv(data_path("step1_launch_history.csv")); real["_t"] = pd.to_datetime(real.t, utc=True)
real = real.sort_values("_t", kind="stable").reset_index(drop=True); n = len(real)
eng = Engine(); curve = eng.curve                             # planted truth = the curve fitted on the real file
cfg, prov, test = real.rocket_config.values, real.provider.fillna("NA").values, real.test_demo.fillna(0).values.astype(float)
pl = np.zeros(n); c = {}
for i, p in enumerate(prov): pl[i] = c.get(p, 0); c[p] = pl[i] + 1
# planted readout: chain + smooth provider curve log(1 + launches) + test flag, fitted on the real file (kept fixed so the synthetic twin does not change with the engine's readout)
w = fit_logistic(np.column_stack([np.log(eng.q_chain_hist / (1 - eng.q_chain_hist)), np.log1p(pl), test]), real.fail.values.astype(float))
rng = np.random.default_rng(SEED); U = rng.random(n)
Xs, _, sig = make_ladder_world(LEVEL, n, seed=SEED + 1)

def simulate(off, extra):
    y = np.zeros(n, int); q = np.zeros(n); cnt = {}; lin = {}
    for i in range(n):
        k = cnt.get(cfg[i], 0) + 1; cnt[cfg[i]] = k; pc = curve[fbin(k)]; F, E = lin.get(cfg[i], (0., 0.))
        qc = np.clip(pc * (F + K_FRAIL) / (E + K_FRAIL), 1e-4, .95)
        z = off + w[0] + w[1] * np.log(qc / (1 - qc)) + w[2] * np.log1p(pl[i]) + w[3] * test[i] + extra[i]
        q[i] = np.clip(1 / (1 + np.exp(-z)), 1e-4, .95); y[i] = U[i] < q[i]; lin[cfg[i]] = (F + y[i], E + pc)
    return y, q

def calibrate(extra, target):
    lo, hi = -3.0, 3.0
    for _ in range(25):
        m = (lo + hi) / 2; y, _ = simulate(m, extra); lo, hi = (m, hi) if y.mean() < target else (lo, m)
    return simulate((lo + hi) / 2, extra)

target = real.fail.mean(); pi = eng.pi; K = len(EPISODES); r2 = np.random.default_rng(SEED + 2)
def episodes(y):
    out = []
    for f in y:
        if not f: out.append(""); continue
        u = r2.random()
        if u < .722: out.append("|".join(EPISODES))
        elif u < .944: out.append(EPISODES[r2.choice(K, p=pi)])
        else:
            s = r2.choice(K, p=pi); out.append("|".join(EPISODES[j] for j in sorted({s, min(s + 1, K - 1)})))
    return out
out = data_path("step8_synthetic"); out.mkdir(exist_ok=True)
for name, extra in (("totals", np.zeros(n)), ("rich", RICH_STRENGTH * sig)):
    y, q = calibrate(extra, target); d = real.drop(columns=["_t"]).copy()
    d["fail"] = y; d["episodes"] = episodes(y); d["cause"] = np.where(y == 1, "synthetic", ""); d["true_q"] = q.round(5)
    d.to_csv(out / f"launch_history_synth_{name}.csv", index=False); print(name, "failure rate", round(y.mean(), 4), "failures", int(y.sum()))
np.savez_compressed(out / "synth_rich_streams.npz", X=Xs)
print("real failure rate", round(target, 4))
