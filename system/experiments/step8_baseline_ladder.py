"""Baseline ladder: does each added piece beat simpler, literature-style rules? Same forward test as step6_backtest_tiers.py (tuned 1990-99, frozen, scored 2000+, lineage-clustered bootstrap).
    python system/experiments/step8_baseline_ladder.py
Rungs: R0 constant rate | R1 flight-number table only (stand-in for the FAA/infancy-style rule) | R1b vehicle own record only (Laplace) | R2 chain = table x lineage | R3 + provider experience | R4 + test flag."""
import sys, numpy as np, pandas as pd
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bfrf.paths import data_path
from bfrf.step2_5_engine import level_onehot, fit_logistic, fbin, BINS, A_CURVE, K_FRAIL, DECAY
import sys, numpy as np, pandas as pd
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bfrf.step2_5_engine import fit_logistic, fbin, BINS, A_CURVE, K_FRAIL, DECAY, TIER_EDGES, TIER_LABELS

h = pd.read_csv(data_path("step1_launch_history.csv"), parse_dates=["t"]).sort_values("t", kind="stable").reset_index(drop=True)
y = h.fail.values.astype(float); cfg = h.rocket_config.values; yr = h.t.dt.year.values; n = len(h); ev = yr >= 2000
test = h.test_demo.fillna(0).values.astype(float); mass = h.launch_mass_t.values.astype(float); prov = h.provider.fillna("NA").values

# ---- chain: flight-number curve x lineage factor, one pass, every q known before its outcome
nb = len(BINS); bf = np.zeros(nb); bn = np.zeros(nb); gf, gn = 1.0, 20.0; cnt = {}; lin = {}; q = np.zeros(n); pc_hist = np.zeros(n); fidx = np.zeros(n, int)
for i in range(n):
    c = cfg[i]; k = cnt.get(c, 0) + 1; cnt[c] = k; fidx[i] = k - 1; b = fbin(k)
    pc = (bf[b] + A_CURVE * gf / gn) / (bn[b] + A_CURVE); F, E = lin.get(c, (0., 0.)); q[i] = np.clip(pc * (F + K_FRAIL) / (E + K_FRAIL), 1e-4, .95); pc_hist[i] = pc; lin[c] = (F + y[i], E + pc)
    gf = gf * DECAY + y[i]; gn = gn * DECAY + 1; bf *= DECAY; bn *= DECAY; bf[b] += y[i]; bn[b] += 1
lg = np.log(q / (1 - q))
cum = np.zeros(n); pcount = {}
for i in range(n): cum[i] = pcount.get(prov[i], 0); pcount[prov[i]] = cum[i] + 1
ll = lambda p: -(y * np.log(p) + (1 - y) * np.log(1 - p))

def forward(X, start=1990):
    p = np.full(n, np.nan)
    for Y in range(start, 2027):
        tr, te = yr < Y, yr == Y
        if te.any(): w = fit_logistic(X[tr], y[tr]); p[te] = np.clip(1 / (1 + np.exp(-(w[0] + X[te] @ w[1:]))), 1e-4, .95)
    return p
g = pd.Series(cfg).astype("category").cat.codes.values
def boot(d, m, B=3000):
    S = np.bincount(g[m], d[m], g.max() + 1); C = np.bincount(g[m], minlength=g.max() + 1); r = np.random.default_rng(0); out = []
    for _ in range(B): i = r.integers(0, len(S), len(S)); c = C[i].sum(); out.append(S[i].sum() / c if c else 0)
    return np.percentile(out, [2.5, 97.5])
def report(name, base, new, m):
    d = ll(base) - ll(new); lo, hi = boot(d, m); print(f"  {name:58s} gain {d[m].mean():+.4f}  [{lo:+.4f}, {hi:+.4f}]")
L = lambda p: np.log(np.clip(p, 1e-4, .95) / (1 - np.clip(p, 1e-4, .95)))
# vehicle's own record only: Laplace rate from its earlier flights, prior pulled to the running global rate
own = np.zeros(n); cf = {}; cn = {}; gfa, gna = 1.0, 20.0
for i in range(n):
    c = cfg[i]; f_, k_ = cf.get(c, 0.0), cn.get(c, 0); own[i] = (f_ + 2 * gfa / gna) / (k_ + 2); cf[c] = f_ + y[i]; cn[c] = k_ + 1; gfa += y[i]; gna += 1
R = {"R0 constant rate": np.zeros((n, 1)), "R1 flight-number table only": L(pc_hist)[:, None], "R1b vehicle own record only": L(own)[:, None], "R2 chain (table x lineage)": lg[:, None],
     "R3 + provider experience": np.column_stack([lg, level_onehot(cum)]), "R4 + test flag": np.column_stack([lg, level_onehot(cum), test])}
P = {k: forward(v) for k, v in R.items()}; m = ev & ~np.isnan(P["R0 constant rate"]); first = m & (fidx == 0)
print(f"launches {n}; scored 2000+: {int(m.sum())} launches, {int(y[m].sum())} failures ({int(y[first].sum())} failures in {int(first.sum())} first flights)\n")
print(f"{'rung':34s} {'mean log loss':>13s} {'first-flight loss':>18s}")
for k, p in P.items(): print(f"{k:34s} {ll(p)[m].mean():13.4f} {ll(p)[first].mean():18.4f}")
for ref in ("R1 flight-number table only", "R2 chain (table x lineage)"):
    print(f"\nGain over '{ref}' (positive = better), 95% lineage-clustered interval")
    for k in P:
        if k != ref: report(f"{k}", P[ref], P[k], m); report(f"   ...first flights only", P[ref], P[k], first)

# ---- the table behind Fig 2: written here, so the figure never rests on numbers typed in by hand
# gain = loss(R1 flight-number table) - loss(rung): positive is better; 95% lineage-clustered interval
SHORT = {"R0 constant rate": "R0 constant rate", "R1 flight-number table only": "R1 flight-number table", "R1b vehicle own record only": "R1b vehicle own record",
         "R2 chain (table x lineage)": "R2 chain", "R3 + provider experience": "R3 + provider experience", "R4 + test flag": "R4 + test flag"}
def _gain(k, mask):
    d = ll(P["R1 flight-number table only"]) - ll(P[k]); lo, hi = boot(d, mask); return d[mask].mean(), lo, hi
rows = []
for k, pk in P.items():
    ga, gf = _gain(k, m), _gain(k, first)
    rows.append(dict(rung=SHORT[k], log_loss_all=ll(pk)[m].mean(), log_loss_first_flights=ll(pk)[first].mean(), gain_all=ga[0], gain_all_lo=ga[1], gain_all_hi=ga[2], gain_first=gf[0], gain_first_lo=gf[1], gain_first_hi=gf[2]))
out_csv = data_path("step8_results_baselines.csv"); pd.DataFrame(rows).round(4).to_csv(out_csv, index=False); print("\nwrote", out_csv)
