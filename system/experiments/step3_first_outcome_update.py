"""Registry candidate: a stronger update after a vehicle's first outcomes (smaller frailty prior strength K in the lineage factor (F+K)/(E+K); the shipped K is 1).
Why: the cold-start check in step8_robustness_checks.py showed the forecast reacts less to a vehicle's first outcome than the data do.
Win criterion, fixed before the run: choose K only on the tuning years 1990-2012 (every prediction uses earlier launches only; the logistic readout is refit each year);
freeze it; score on 2013-2026. Adopt the stronger update only if the chosen K is below 1 AND its gain over K = 1 on the 2013-2026 launches is positive with a lineage-clustered
95% interval (3000 draws, seed 0) that excludes zero. Otherwise it is recorded in the registry as 'tested, no gain'.
Second part: the same procedure is run on synthetic worlds where the truth is planted (K = 1, and a stronger K = 0.3), to see whether it finds a planted stronger update and whether it
raises a false alarm when there is none. Synthetic worlds cannot say what the real K is; they only test the procedure.
    python system/experiments/step3_first_outcome_update.py            (a few minutes)
Sign convention: gain = loss(K = 1) - loss(K chosen); positive means the stronger update is better. Writes output/step3_first_outcome_update.csv and output/step3_first_outcome_update_synth.csv."""
import sys, numpy as np, pandas as pd
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bfrf.paths import data_path
from bfrf.step2_5_engine import level_onehot, Engine, fit_logistic, fbin, BINS, A_CURVE, K_FRAIL, DECAY

ROOT = Path(__file__).resolve().parent.parent
h = pd.read_csv(data_path("step1_launch_history.csv"), parse_dates=["t"]).sort_values("t", kind="stable").reset_index(drop=True)
yreal = h.fail.values.astype(float); cfg = h.rocket_config.values; yr = h.t.dt.year.values; n = len(h); prov = h.provider.fillna("NA").values
test = h.test_demo.fillna(0).values.astype(float)
_RU = ("Soviet Space Program", "Russian Federal Space Agency (ROSCOSMOS)", "Khrunichev", "Russian Space Forces", "Progress Rocket Space Center", "Production Corporation Polyot", "Russian Aerospace Defence Forces", "Strategic Rocket Forces")
prov = np.array(["USSR/Russia lineage" if any(str(p).startswith(k) for k in _RU) else p for p in prov])
cum = np.zeros(n); pcount = {}
for i in range(n): cum[i] = pcount.get(prov[i], 0); pcount[prov[i]] = cum[i] + 1
LC = level_onehot(cum)
fidx = np.zeros(n, int); cnt = {}
for i in range(n): cnt[cfg[i]] = cnt.get(cfg[i], 0) + 1; fidx[i] = cnt[cfg[i]] - 1
g = pd.Series(cfg).astype("category").cat.codes.values
TUNE = (yr >= 1990) & (yr <= 2012); TEST = yr >= 2013; GRID = [0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 4.0]

def chain(y, K):
    nb = len(BINS); bf = np.zeros(nb); bn = np.zeros(nb); gf, gn = 1.0, 20.0; c = {}; lin = {}; q = np.zeros(n)
    for i in range(n):
        k = c.get(cfg[i], 0) + 1; c[cfg[i]] = k; b = fbin(k)
        pc = (bf[b] + A_CURVE * gf / gn) / (bn[b] + A_CURVE); F, E = lin.get(cfg[i], (0., 0.)); q[i] = np.clip(pc * (F + K) / (E + K), 1e-4, .95); lin[cfg[i]] = (F + y[i], E + pc)
        gf = gf * DECAY + y[i]; gn = gn * DECAY + 1; bf *= DECAY; bn *= DECAY; bf[b] += y[i]; bn[b] += 1
    return np.log(q / (1 - q))
def forward(X, y, start=1990):
    p = np.full(n, np.nan)
    for Y in range(start, 2027):
        tr, te = yr < Y, yr == Y
        if te.any(): w = fit_logistic(X[tr], y[tr]); p[te] = np.clip(1 / (1 + np.exp(-(w[0] + X[te] @ w[1:]))), 1e-4, .95)
    return p
def boot(d, m, B=3000):
    S = np.bincount(g[m], d[m], g.max() + 1); C = np.bincount(g[m], minlength=g.max() + 1); r = np.random.default_rng(0); out = []
    for _ in range(B): i = r.integers(0, len(S), len(S)); c = C[i].sum(); out.append(S[i].sum() / c if c else 0)
    return np.percentile(out, [2.5, 97.5])
def run(y, label, full=True):
    ll = lambda p: -(y * np.log(p) + (1 - y) * np.log(1 - p))
    P = {K: forward(np.column_stack([chain(y, K), LC, test]), y) for K in GRID}
    tune_loss = {K: ll(P[K])[TUNE].mean() for K in GRID}; test_loss = {K: ll(P[K])[TEST].mean() for K in GRID}; Kc = min(tune_loss, key=tune_loss.get)
    d = ll(P[1.0]) - ll(P[Kc]); out = dict(K_chosen=Kc, gain_test=d[TEST].mean(), tune_loss_K1=tune_loss[1.0], tune_loss_chosen=tune_loss[Kc])
    if full:
        lo, hi = boot(d, TEST); out.update(lo=lo, hi=hi)
        for nm, mk in (("first two flights", TEST & (fidx <= 1)), ("flight 3 onward", TEST & (fidx >= 2))):
            lo2, hi2 = boot(d, mk); out[f"gain_{nm}"] = d[mk].mean(); out[f"lo_{nm}"] = lo2; out[f"hi_{nm}"] = hi2
    return out, tune_loss, test_loss, P

# ---------------- real data
print(f"Real data: tuning years 1990-2012 ({int((TUNE).sum())} launches, {int(yreal[TUNE].sum())} failures), test years 2013-2026 ({int(TEST.sum())} launches, {int(yreal[TEST].sum())} failures)\n")
res, tl, sl, P = run(yreal, "real")
print(f"{'K':>5s} {'tuning loss 1990-2012':>22s} {'test loss 2013-2026 (not used to choose)':>42s}")
rows = []
for K in GRID: print(f"{K:5.2f} {tl[K]:22.5f} {sl[K]:42.5f}" + ("   <- chosen on the tuning years" if K == res["K_chosen"] else "")); rows.append(dict(row="grid", K=K, tune_loss=round(tl[K], 5), test_loss=round(sl[K], 5)))
print(f"\nChosen K = {res['K_chosen']} (shipped K = 1).")
print(f"Test-window gain of K = {res['K_chosen']} over K = 1: {res['gain_test']:+.4f} [{res['lo']:+.4f}, {res['hi']:+.4f}]")
for nm in ("first two flights", "flight 3 onward"): print(f"   {nm:20s} {res['gain_' + nm]:+.4f} [{res['lo_' + nm]:+.4f}, {res['hi_' + nm]:+.4f}]")
adopt = res["K_chosen"] < 1 and res["lo"] > 0
print("\nDECISION:", "adopt the stronger update (registry: ON)" if adopt else "do not adopt (registry: tested, no gain)")
rows.append(dict(row="result", K=res["K_chosen"], gain_test=round(res["gain_test"], 4), lo=round(res["lo"], 4), hi=round(res["hi"], 4), decision="adopt" if adopt else "no gain",
                 gain_first_two=round(res["gain_first two flights"], 4), lo_first_two=round(res["lo_first two flights"], 4), hi_first_two=round(res["hi_first two flights"], 4)))
# cold-start table on the test years for K = 1 and the chosen K
print("\nCold start on the test years (2013-2026): forecast % for K = 1 and the chosen K, against observed %")
print(f"   {'flight':8s} {'n':>5s} {'fail':>5s} {'observed':>9s} {'K=1':>7s} {'K=' + str(res['K_chosen']):>7s}")
for nm, mk in (("1", fidx == 0), ("2", fidx == 1), ("3", fidx == 2), ("4-5", (fidx >= 3) & (fidx <= 4)), ("6+", fidx >= 5)):
    mk = mk & TEST; print(f"   {nm:8s} {int(mk.sum()):5d} {int(yreal[mk].sum()):5d} {100 * yreal[mk].mean():9.1f} {100 * P[1.0][mk].mean():7.1f} {100 * P[res['K_chosen']][mk].mean():7.1f}")
    rows.append(dict(row="cold_start", flight=nm, n=int(mk.sum()), failures=int(yreal[mk].sum()), observed_pct=round(100 * yreal[mk].mean(), 1), forecast_pct_K1=round(100 * P[1.0][mk].mean(), 1), forecast_pct_chosen=round(100 * P[res['K_chosen']][mk].mean(), 1)))
pd.DataFrame(rows).to_csv(data_path("step3_first_outcome_update.csv"), index=False)

# ---------------- synthetic worlds with a planted K
eng = Engine(); curve = eng.curve
pl = np.zeros(n); c = {}
for i, p in enumerate(h.provider.fillna("NA").values): pl[i] = c.get(p, 0); c[p] = pl[i] + 1
# planted world: the chain plus the smooth provider curve log(1 + launches) and test flag, fitted on the real file (fixed, so the synthetic check does not move with the engine's readout)
w = fit_logistic(np.column_stack([np.log(eng.q_chain_hist / (1 - eng.q_chain_hist)), np.log1p(pl), test]), yreal)
def simulate(off, K, U):
    y = np.zeros(n, int); cn = {}; lin = {}
    for i in range(n):
        k = cn.get(cfg[i], 0) + 1; cn[cfg[i]] = k; pc = curve[fbin(k)]; F, E = lin.get(cfg[i], (0., 0.))
        qc = np.clip(pc * (F + K) / (E + K), 1e-4, .95); z = off + w[0] + w[1] * np.log(qc / (1 - qc)) + w[2] * np.log1p(pl[i]) + w[3] * test[i]
        y[i] = U[i] < np.clip(1 / (1 + np.exp(-z)), 1e-4, .95); lin[cfg[i]] = (F + y[i], E + pc)
    return y
def world(K, seed):
    U = np.random.default_rng(1000 + seed).random(n); lo, hi = -3.0, 3.0
    for _ in range(18): m = (lo + hi) / 2; y = simulate(m, K, U); lo, hi = (m, hi) if y.mean() < yreal.mean() else (lo, m)
    return simulate((lo + hi) / 2, K, U).astype(float)
NW = 20; srows = []
print(f"\nSynthetic check of the procedure ({NW} worlds per planted K; same launches, dates and vehicles as the real file; only outcomes are redrawn)")
for Ktrue in (1.0, 0.3):
    ch = []; adopts = 0; gains = []
    for s in range(NW):
        r, _, _, _ = run(world(Ktrue, s), "synth", full=False); ch.append(r["K_chosen"]); gains.append(r["gain_test"])
        srows.append(dict(planted_K=Ktrue, world=s, K_chosen=r["K_chosen"], gain_test=round(r["gain_test"], 4)))
    ch = np.array(ch); gains = np.array(gains)
    print(f"   planted K = {Ktrue}: chosen K median {np.median(ch)}, chosen K < 1 in {int((ch < 1).sum())}/{NW} worlds, chosen K = planted in {int((ch == Ktrue).sum())}/{NW}; test gain over K = 1: mean {gains.mean():+.4f}, positive in {int((gains > 0).sum())}/{NW}")
pd.DataFrame(srows).to_csv(data_path("step3_first_outcome_update_synth.csv"), index=False)
print("\nwrote output/step3_first_outcome_update.csv and output/step3_first_outcome_update_synth.csv")
