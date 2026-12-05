"""Best possible adaptive policy vs best fixed plan (exact dynamic programming on the lineage's updated risk).
State = (flights so far, failures so far). Actions: T = fly a test flight, C = fly the customer flight (ends the game; at most 6 tests).
Loss = effort lost on every failed flight + V if the customer flight fails. A fixed plan is 'k tests, then the customer flight' whatever happens;
the adaptive policy may look at each outcome. No learning agent can beat the adaptive optimum, so its gain is the ceiling for any RL agent.
Assumes the fitted model is right (including the test-flight effect, an association), a test flight costs the same effort as a customer flight, and no fixes between flights.
    python system/experiments/step7_adaptive_policy.py     -> output/step7_adaptive_policy.csv"""
import sys, numpy as np, pandas as pd; from functools import lru_cache; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bfrf.paths import data_path
from bfrf.step2_5_engine import Engine, K_FRAIL, DATA
e = Engine(); eff = float((np.asarray(e.pi) * np.asarray(e.w)).sum()); KM = 6
def qnext(n, F, pl, test):
    E = sum(e.p_curve(i + 1) for i in range(n)); ratio = (F + K_FRAIL) / (E + K_FRAIL)
    return float(e.readout(np.clip(e.p_curve(n + 1) * ratio, 1e-4, .95), pl, test)[0])
def solve(pl0, V, fixed=None):
    @lru_cache(None)
    def val(n, F):
        qc = qnext(n, F, pl0 + n, 0); c = qc * (eff + V)
        if n >= KM or (fixed is not None and n >= fixed): return c, "C"
        qt = qnext(n, F, pl0 + n, 1); t = qt * eff + qt * val(n + 1, F + 1)[0] + (1 - qt) * val(n + 1, F)[0]
        if fixed is not None: return t, "T"
        return (t, "T") if t < c else (c, "C")
    return val
rows = []
for name, pl0 in (("Level 1", 0), ("Level 2", 5), ("Level 3", 50), ("Level 4", 300)):
    for V in (1, 2, 3, 4, 5, 6, 7, 8, 10):
        ad = solve(pl0, V)(0, 0)[0]; fx = min((solve(pl0, V, fixed=k)(0, 0)[0], k) for k in range(KM + 1)); g = fx[0] - ad
        rows.append(dict(level=name, V=V, adaptive_loss=round(ad, 4), best_fixed_loss=round(fx[0], 4), best_fixed_tests=fx[1], gain=round(g, 4), gain_pct=round(100 * g / fx[0], 2)))
        print(f"{name} V={V:<3} adaptive {ad:.4f} | best fixed ({fx[1]} tests) {fx[0]:.4f} | gain {g:.4f} = {100*g/fx[0]:.2f}% of expected loss")
pd.DataFrame(rows).to_csv(data_path("step7_adaptive_policy.csv"), index=False)
