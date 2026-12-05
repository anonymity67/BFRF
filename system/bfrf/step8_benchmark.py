"""Difficulty-ladder benchmark for the optional spiking branch.
Every level plants one known pattern. Models are scored on a held-out test block (train 60% | validation 20% | test 20%; settings chosen on validation only).
Reported: test log-loss (lower is better) and the SKILL share = (totals - model) / (totals - oracle): 0 = no better than totals, 1 = as good as knowing the planted signal.
A spiking model is added as one function:  fn(X_train, y_train, X_val, y_val, X_test) -> test probabilities   (see `register` below).
    python -m bfrf.step8_benchmark --seeds 5 --out ladder.csv"""
from __future__ import annotations
import argparse, csv, numpy as np
from .step8_synthetic import make_ladder_world, LADDER
from .step8_gate import Logit, LogitL1, ll, totals, lag_features, window_pair_features

SPLIT = (0.6, 0.8)

def _fit_predict(feats, y, tr, va, te):
    return Logit().fit(feats[tr], y[tr], feats[va], y[va]).predict(feats[te])

def m_totals(X, y, sig, tr, va, te): return _fit_predict(totals(X), y, tr, va, te)
def m_lag3(X, y, sig, tr, va, te): return _fit_predict(np.column_stack([totals(X), lag_features(X, 3)]), y, tr, va, te)
def m_window(X, y, sig, tr, va, te): return _fit_predict(np.column_stack([totals(X), window_pair_features(X, (3, 8, 16))]), y, tr, va, te)
def m_window_l1(X, y, sig, tr, va, te): return LogitL1().fit(*(lambda F: (F[tr], y[tr], F[va], y[va]))(np.column_stack([totals(X), window_pair_features(X, (3, 8, 16))])), ).predict(np.column_stack([totals(X), window_pair_features(X, (3, 8, 16))])[te])
def m_oracle(X, y, sig, tr, va, te): return _fit_predict(np.column_stack([totals(X), sig]), y, tr, va, te)

def m_random_reservoir(X, y, sig, tr, va, te, N=120, leak=0.85, thr=1.0, seed=0):
    """Fixed random leaky integrate-and-fire reservoir, spike counts in 4 time bins, logistic readout (the untrained spiking reference)."""
    n, T, C = X.shape; r = np.random.default_rng(seed); Win = r.normal(0, 1, (C, N)) * (r.random((C, N)) < .5) * 1.2
    Wr = r.normal(0, 1, (N, N)) * (r.random((N, N)) < .1) * .35; v = np.zeros((n, N)); s = np.zeros((n, N)); bins = np.zeros((n, N, 4))
    for t in range(T):
        v = leak * v + X[:, t, :].astype(float) @ Win + s @ Wr; s = (v >= thr).astype(float); v = np.where(s > 0, 0., v); bins[:, :, t * 4 // T] += s
    return _fit_predict(np.column_stack([totals(X), bins.reshape(n, -1)]), y, tr, va, te)

MODELS = {"totals logistic": m_totals, "lag-3 pair logistic": m_lag3, "window-pair logistic": m_window, "window-pair L1 logistic": m_window_l1,
          "random reservoir + logistic": m_random_reservoir, "oracle (knows the planted signal)": m_oracle}
def register(name, fn):
    """Add your own model: fn(X_train, y_train, X_val, y_val, X_test) -> probabilities for the test block."""
    MODELS[name] = lambda X, y, sig, tr, va, te: np.asarray(fn(X[tr], y[tr], X[va], y[va], X[te]))

def run(levels=None, seeds=5, n=6000, models=None, verbose=True):
    models = models or MODELS; rows = []
    for lv in (levels or LADDER):
        res = {k: [] for k in models}; ev = []; cor = []
        for s in range(seeds):
            X, y, sig = make_ladder_world(lv, n, seed=1000 + s); a, b = int(SPLIT[0] * n), int(SPLIT[1] * n)
            tr, va, te = slice(0, a), slice(a, b), slice(b, n); ev.append(int(y[tr].sum())); cor.append(max(abs(np.corrcoef(totals(X)[:, k], sig)[0, 1]) for k in range(X.shape[2])))
            for k, fn in models.items(): res[k].append(ll(np.clip(fn(X, y, sig, tr, va, te), 1e-4, 1 - 1e-4), y[te]).mean())
        base = np.mean(res["totals logistic"]); orc = np.mean(res["oracle (knows the planted signal)"])
        for k in models:
            v = np.array(res[k]); rows.append(dict(level=lv, model=k, test_logloss=round(v.mean(), 4), se=round(v.std(ddof=1) / np.sqrt(len(v)), 4) if len(v) > 1 else "",
                skill_share=round((base - v.mean()) / (base - orc), 3) if base - orc > 1e-9 else "", train_failures=int(np.mean(ev)), max_total_signal_corr=round(float(np.mean(cor)), 2)))
            if verbose: print(f"{lv:22s} {k:36s} loss {v.mean():.4f}  skill {rows[-1]['skill_share']}", flush=True)
    return rows

if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--seeds", type=int, default=5); a.add_argument("--n", type=int, default=6000); a.add_argument("--out", default="ladder.csv"); r = a.parse_args()
    rows = run(seeds=r.seeds, n=r.n)
    with open(r.out, "w", newline="") as f: w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
