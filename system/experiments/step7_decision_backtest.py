"""Decision layer judged on what really happened: does a reinforcement-learning planner on top of the FAA-style forecast beat the FAA-style forecast with a plain expected-loss plan, and how do both compare with BFRF?
    python system/experiments/step7_decision_backtest.py   ->  output/step7_decision_backtest.csv   (a few minutes)

Why this design. step7_rl_check.py scores planners inside BFRF's own simulator, so it cannot judge a planner that runs on another forecast. Here every
planner is judged on the real flight sequences of new vehicles instead:
  * Vehicles: every vehicle whose first orbital flight is in 2000-2026 and that flew at least KM+1 times (so every plan can be played out on real flights).
  * Forecasts are made as of the vehicle's first flight (fitted only on earlier launches):
        FAA-style  failure chance from the flight-number table only (the engine's flight-number curve; no vehicle record, no provider experience, no test flag)
        BFRF       the engine: flight-number curve x vehicle record, provider experience (four levels; provider launches = launches before the vehicle's first flight + flights so far), test flag
  * Planners, each run inside the world its forecast describes (it never sees the real outcomes):
        fixed      the expected-loss plan choice: fly k test flights, then the customer flight (k = 0..KM), the k with the smallest expected loss
        exact      dynamic programming: the best adaptive policy (re-decides after every test flight)
        RL         tabular Q-learning on sampled outcomes from that forecast's world (same agent as step7_rl_check.py), SEEDS runs
    plus two rules that use no forecast: always fly the customer flight first (C), always one test first (TC).
  * Realised loss on the vehicle's actual flights: test flights are its flights 1..k, the customer flight is flight k+1;
        loss = effort lost on each failed test flight + (effort + V) if the customer flight failed.   Effort = the engine's expected effort lost per failure.
  * Intervals: paired bootstrap over vehicles (3000 draws). Lower loss is better; difference = planner A minus planner B (negative = A better).
Test-flight cost c: the engine's planner counts a successful flight as no loss, which favours testing (decision.py says so). A second run charges every
test flight c = 0.5 flight-efforts whatever its outcome, in planning and in the realised loss alike.
Limits: only vehicles that flew KM+1 times can be scored, so vehicles retired after early failures are missing (the same vehicles are used for
every planner, so the comparison is paired and fair, but absolute losses are lower than for all new vehicles). A sensitivity run with KM = 1
(fly direct or one test) keeps every vehicle with two or more flights."""
import sys, warnings, numpy as np, pandas as pd; from functools import lru_cache; from pathlib import Path
warnings.filterwarnings("ignore"); sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bfrf.paths import data_path
from bfrf.step2_5_engine import Engine, K_FRAIL
H = pd.read_csv(data_path("step1_launch_history.csv"), parse_dates=["t"]).sort_values("t", kind="stable").reset_index(drop=True)
VS = (1, 3, 5, 7, 10); SEEDS = 3; EP = 40000; B = 3000
prov = H.provider.fillna("NA"); H["prov_prior"] = prov.groupby(prov).cumcount(); H["fidx"] = H.groupby("rocket_config").cumcount()

def tables(e, pl0, km, kind):
    def q(n, F, test):
        if kind == "FAA-style": return float(np.clip(e.p_curve(n + 1), 1e-4, .95))
        E = sum(e.p_curve(i + 1) for i in range(n)); ratio = (F + K_FRAIL) / (E + K_FRAIL)
        return float(e.readout(np.clip(e.p_curve(n + 1) * ratio, 1e-4, .95), pl0 + n, test)[0])
    return ({(n, F): q(n, F, 1) for n in range(km + 1) for F in range(n + 1)}, {(n, F): q(n, F, 0) for n in range(km + 1) for F in range(n + 1)})
def solve(qt, qc, eff, V, km, policy=None, fixed=None, c=0.0):
    cost = c
    @lru_cache(None)
    def val(n, F):
        cc = qc[n, F] * (eff + V)
        if n >= km: return cc, "C"
        t = cost + qt[n, F] * eff + qt[n, F] * val(n + 1, F + 1)[0] + (1 - qt[n, F]) * val(n + 1, F)[0]
        if fixed is not None: return (t, "T") if n < fixed else (cc, "C")
        if policy is not None: return (t, "T") if policy[(n, F)] == "T" else (cc, "C")
        return (t, "T") if t < cc else (cc, "C")
    return val
def qlearn(qt, qc, eff, V, km, rng, c=0.0):
    Q = np.zeros((km + 1, km + 1, 2)); N = np.zeros_like(Q)
    for ep in range(EP):
        n = F = 0; eps = max(0.05, 1 - ep / (0.5 * EP))
        while True:
            a = 1 if n >= km else (rng.integers(2) if rng.random() < eps else int(Q[n, F, 1] > Q[n, F, 0]))
            if a == 1: fail = rng.random() < qc[n, F]; target = -(fail * (eff + V)); done = True
            else:
                fail = rng.random() < qt[n, F]; n2, F2 = n + 1, F + int(fail)
                target = -(fail * eff + c) + (Q[n2, F2, 1] if n2 >= km else max(Q[n2, F2, 0], Q[n2, F2, 1])); done = False
            N[n, F, a] += 1; Q[n, F, a] += (target - Q[n, F, a]) / N[n, F, a] ** 0.7
            if done: break
            n, F = n2, F2
    return {(n, F): ("T" if n < km and Q[n, F, 0] > Q[n, F, 1] else "C") for n in range(km + 1) for F in range(n + 1)}
def play(policy, y, eff, V, km, c=0.0):
    """policy(n, F) -> 'T'/'C'; y = the vehicle's real outcomes (1 = failed), flights 1..km+1."""
    n = F = 0; loss = 0.0
    while True:
        if n >= km or policy(n, F) == "C": return loss + y[n] * (eff + V), n
        loss += y[n] * eff + c; F += int(y[n]); n += 1

rows, summ = [], []
for km, c in ((3, 0.0), (3, 0.5), (1, 0.0)):
    firsts = H[(H.fidx == 0) & (H.t.dt.year >= 2000)]; veh = []
    for r in firsts.itertuples():
        y = H.loc[H.rocket_config == r.rocket_config, "fail"].astype(int).values
        if len(y) >= km + 1: veh.append((r.rocket_config, r.t, int(r.prov_prior), y[:km + 1]))
    print(f"\nKM = {km}, test-flight cost {c}: {len(veh)} vehicles first flown 2000-2026 with at least {km + 1} flights; first flights failed: {sum(v[3][0] for v in veh)}")
    engines = {}; rng = np.random.default_rng(0); L = {}
    for vi, (cfg, t0, pl0, y) in enumerate(veh):
        yr = t0.year
        if yr not in engines: engines[yr] = Engine(as_of=f"{yr}-01-01")
        e = engines[yr]; eff = float((np.asarray(e.pi) * np.asarray(e.w)).sum())
        for V in VS:
            L.setdefault(("always C", V), []).append(play(lambda n, F: "C", y, eff, V, km, c)[0])
            L.setdefault(("always TC", V), []).append(play(lambda n, F: "T" if n < 1 else "C", y, eff, V, km, c)[0])
            for kind in ("FAA-style", "BFRF"):
                qt, qc = tables(e, pl0, km, kind)
                k_best = min(range(km + 1), key=lambda k: solve(qt, qc, eff, V, km, fixed=k, c=c)(0, 0)[0])
                L.setdefault((f"{kind} + fixed plan", V), []).append(play(lambda n, F: "T" if n < k_best else "C", y, eff, V, km, c)[0])
                ex = solve(qt, qc, eff, V, km, c=c)
                L.setdefault((f"{kind} + exact adaptive", V), []).append(play(lambda n, F: ex(n, F)[1], y, eff, V, km, c)[0])
                rl = [play(lambda n, F, p=qlearn(qt, qc, eff, V, km, rng, c): p[(n, F)], y, eff, V, km, c)[0] for _ in range(SEEDS)]
                L.setdefault((f"{kind} + RL", V), []).append(float(np.mean(rl)))
        if vi % 20 == 0: print(f"   {vi + 1}/{len(veh)} vehicles", flush=True)
    nv = len(veh); br = np.random.default_rng(1); idx = br.integers(0, nv, (B, nv))
    planners = ["always C", "always TC", "FAA-style + fixed plan", "FAA-style + exact adaptive", "FAA-style + RL", "BFRF + fixed plan", "BFRF + exact adaptive", "BFRF + RL"]
    pooled = {p: np.mean([np.asarray(L[(p, V)]) for V in VS], axis=0) for p in planners}
    for V in VS + ("all V (mean)",):
        get = (lambda p: np.asarray(L[(p, V)])) if V != "all V (mean)" else (lambda p: pooled[p])
        for p in planners: rows.append(dict(max_tests=km, test_cost=c, vehicles=nv, V=V, item=p, kind="mean realised loss", value=round(get(p).mean(), 4), lo=np.nan, hi=np.nan))
        for a, b in (("FAA-style + RL", "FAA-style + fixed plan"), ("FAA-style + exact adaptive", "FAA-style + fixed plan"), ("BFRF + fixed plan", "FAA-style + fixed plan"),
                     ("BFRF + RL", "FAA-style + RL"), ("BFRF + RL", "BFRF + fixed plan"), ("BFRF + fixed plan", "always C"), ("FAA-style + fixed plan", "always C")):
            d = get(a) - get(b); bs = d[idx].mean(1)
            rows.append(dict(max_tests=km, test_cost=c, vehicles=nv, V=V, item=f"{a}  minus  {b}", kind="difference (negative = first better)", value=round(d.mean(), 4), lo=round(np.percentile(bs, 2.5), 4), hi=round(np.percentile(bs, 97.5), 4)))
    out = pd.DataFrame(rows); s = out[(out.max_tests == km) & (out.test_cost == c)]
    print(s[s.V == "all V (mean)"][["item", "value", "lo", "hi"]].to_string(index=False))
pd.DataFrame(rows).to_csv(data_path("step7_decision_backtest.csv"), index=False); print("\nwrote", data_path("step7_decision_backtest.csv"))
