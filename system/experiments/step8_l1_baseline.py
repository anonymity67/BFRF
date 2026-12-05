"""Is the boosted-trees advantage on the ladder real flexibility, or just better regularisation? Same features as the window-pair logistic, but with an L1 (lasso) penalty
that can switch useless features off. Penalty strength chosen on the validation block only.
    python system/experiments/step8_l1_baseline.py --seeds 5 --out step8_l1_ladder.csv"""
import sys, argparse, csv, numpy as np, warnings
from pathlib import Path
warnings.filterwarnings("ignore"); sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sklearn.linear_model import LogisticRegression
from bfrf import step8_benchmark as B
from bfrf.step8_gate import totals, window_pair_features

def m_l1(X, y, sig, tr, va, te):
    F = np.column_stack([totals(X), window_pair_features(X, (3, 8, 16))]); mu, sd = F[tr].mean(0), F[tr].std(0) + 1e-9; F = (F - mu) / sd; best, bp = 1e9, None
    for C in (0.003, 0.01, 0.03, 0.1, 0.3):
        m = LogisticRegression(penalty="l1", solver="liblinear", C=C, max_iter=200).fit(F[tr], y[tr]); l = B.ll(np.clip(m.predict_proba(F[va])[:, 1], 1e-4, 1 - 1e-4), y[va]).mean()
        if l < best: best, bp = l, m.predict_proba(F[te])[:, 1]
    return bp
if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--seeds", type=int, default=5); a.add_argument("--n", type=int, default=6000); a.add_argument("--out", default="step8_l1_ladder.csv"); r = a.parse_args()
    models = {k: B.MODELS[k] for k in ("totals logistic", "window-pair logistic", "oracle (knows the planted signal)")}; models["L1 logistic on windowed features"] = m_l1
    rows = B.run(seeds=r.seeds, n=r.n, models=models)
    with open(r.out, "w", newline="") as f: w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
