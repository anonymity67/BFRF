"""Does a learning agent add anything to the exact decision rule?
A small tabular Q-learning agent plays the test-or-fly game on the engine's own simulator (it only sees sampled outcomes, never the probabilities),
then its learned policy is scored EXACTLY and compared with the exact optimum (dynamic programming) and with the best fixed plan.
State = (flights so far, failures so far): the lineage's updated risk. Actions: T = fly a test flight, C = fly the customer flight (ends the game; at most 6 tests).
Loss = effort lost on every failed flight + V if the customer flight fails.
    python system/experiments/step7_rl_check.py [episodes]  (default 200000; about a minute)"""
import sys, warnings, numpy as np; from functools import lru_cache; from pathlib import Path
warnings.filterwarnings("ignore"); sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bfrf.paths import data_path
from bfrf.step2_5_engine import Engine, K_FRAIL, DATA
import pandas as pd
EP = int(sys.argv[1]) if len(sys.argv) > 1 else 200000; KM = 6; SEEDS = 5
e = Engine(); eff = float((np.asarray(e.pi) * np.asarray(e.w)).sum())
def qnext(n, F, pl, test):
    E = sum(e.p_curve(i + 1) for i in range(n)); ratio = (F + K_FRAIL) / (E + K_FRAIL)
    return float(e.readout(np.clip(e.p_curve(n + 1) * ratio, 1e-4, .95), pl, test)[0])
def tables(pl0):
    qt = {(n, F): qnext(n, F, pl0 + n, 1) for n in range(KM + 1) for F in range(n + 1)}; qc = {(n, F): qnext(n, F, pl0 + n, 0) for n in range(KM + 1) for F in range(n + 1)}; return qt, qc
def exact(qt, qc, V, policy=None, fixed=None):
    @lru_cache(None)
    def val(n, F):
        c = qc[n, F] * (eff + V)
        if n >= KM: return c, "C"
        t = qt[n, F] * eff + qt[n, F] * val(n + 1, F + 1)[0] + (1 - qt[n, F]) * val(n + 1, F)[0]
        if fixed is not None: return (t, "T") if n < fixed else (c, "C")
        if policy is not None: return (t, "T") if policy.get((n, F)) == "T" else (c, "C")
        return (t, "T") if t < c else (c, "C")
    return val
def qlearn(qt, qc, V, rng):
    Q = np.zeros((KM + 1, KM + 1, 2)); N = np.zeros_like(Q)
    for ep in range(EP):
        n = F = 0; eps = max(0.05, 1 - ep / (0.5 * EP))
        while True:
            a = 1 if n >= KM else (rng.integers(2) if rng.random() < eps else int(Q[n, F, 1] > Q[n, F, 0]))   # 0 = T, 1 = C
            if a == 1:
                fail = rng.random() < qc[n, F]; r = -(fail * (eff + V)); target = r; done = True
            else:
                fail = rng.random() < qt[n, F]; r = -(fail * eff); n2, F2 = n + 1, F + int(fail)
                target = r + (Q[n2, F2, 1] if n2 >= KM else max(Q[n2, F2, 0], Q[n2, F2, 1])); done = False
            N[n, F, a] += 1; Q[n, F, a] += (target - Q[n, F, a]) / N[n, F, a] ** 0.7
            if done: break
            n, F = n2, F2
    return {(n, F): ("T" if Q[n, F, 0] > Q[n, F, 1] and n < KM else "C") for n in range(KM + 1) for F in range(n + 1)}
rng = np.random.default_rng(0); out = []
print("level | V | exact optimum | best fixed | RL agent (mean of 5 runs, worst run) | regret of RL vs exact | runs matching exact policy on visited states")
for name, pl0 in (("Level 1", 0), ("Level 2", 5), ("Level 3", 50)):
    qt, qc = tables(pl0)
    for V in (3, 5, 7, 8, 10):
        ex = exact(qt, qc, V); opt = ex(0, 0)[0]; fx = min(exact(qt, qc, V, fixed=k)(0, 0)[0] for k in range(KM)); vals = []; same = 0
        for s in range(SEEDS):
            pol = qlearn(qt, qc, V, rng); vals.append(exact(qt, qc, V, policy=pol)(0, 0)[0])
            # agreement on states the optimal policy can reach
            ok = True; stack = [(0, 0)]; seen = set()
            while stack:
                st = stack.pop()
                if st in seen: continue
                seen.add(st); a_opt = ex(*st)[1]; ok &= (pol[st] == a_opt)
                if a_opt == "T": stack += [(st[0] + 1, st[1]), (st[0] + 1, st[1] + 1)]
            same += ok
        out.append((name, V, opt, fx, np.mean(vals), max(vals)))
        print(f"{name} | V={V:<2} | {opt:.4f} | {fx:.4f} | {np.mean(vals):.4f}, {max(vals):.4f} | {np.mean(vals)-opt:+.5f} | {same}/{SEEDS}")

pd.DataFrame(out, columns=["level", "V", "exact_optimum", "best_fixed", "rl_mean", "rl_worst"]).assign(episodes=EP).to_csv(data_path("step7_rl_check.csv"), index=False)
