"""Stronger simple baseline for the gate: gradient-boosted trees on totals + windowed pair counts (the same features the logistic rung uses).
Question: does a flexible tree model on those features beat the window-pair logistic anywhere on the difficulty ladder? If it does, the ladder's 'temporal rung' should be the trees, and any spiking claim has a higher bar.
    python system/experiments/step8_gbt_baseline.py --seeds 5 --out step8_gbt_ladder.csv       (needs scikit-learn; about 10-20 minutes)"""
import sys, argparse, csv, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sklearn.ensemble import HistGradientBoostingClassifier
from bfrf import step8_benchmark as B
from bfrf.step8_gate import totals, window_pair_features

def m_gbt(X, y, sig, tr, va, te):
    F = np.column_stack([totals(X), window_pair_features(X, (3, 8, 16))]); best, bp = 1e9, None
    for lr, depth in ((0.05, 2), (0.05, 3), (0.1, 3)):                      # settings chosen on validation only
        m = HistGradientBoostingClassifier(learning_rate=lr, max_depth=depth, max_iter=300, early_stopping=True, validation_fraction=0.15, n_iter_no_change=20, random_state=0).fit(F[tr], y[tr])
        l = B.ll(np.clip(m.predict_proba(F[va])[:, 1], 1e-4, 1 - 1e-4), y[va]).mean()
        if l < best: best, bp = l, m.predict_proba(F[te])[:, 1]
    return bp
if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--seeds", type=int, default=5); a.add_argument("--n", type=int, default=6000); a.add_argument("--out", default="step8_gbt_ladder.csv"); r = a.parse_args()
    models = {k: B.MODELS[k] for k in ("totals logistic", "window-pair logistic", "oracle (knows the planted signal)")}; models["boosted trees on windowed features"] = m_gbt
    rows = B.run(seeds=r.seeds, n=r.n, models=models)
    with open(r.out, "w", newline="") as f: w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
