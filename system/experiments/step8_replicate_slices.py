"""Replication by time slice: is the provider-experience gain present in each period, or only in the pooled 2000+ block?"""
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
base = forward(lg[:, None]); prov_p = forward(np.column_stack([lg, level_onehot(cum)])); tp = forward(np.column_stack([lg, level_onehot(cum), test]))
for a, b in ((2000, 2009), (2010, 2017), (2018, 2026)):
    m = (yr >= a) & (yr <= b) & ~np.isnan(base); f = m & (fidx == 0)
    print(f"\n{a}-{b}: {int(m.sum())} launches, {int(y[m].sum())} failures; first flights {int(f.sum())}, failures {int(y[f].sum())}")
    report("provider experience, all launches", base, prov_p, m); report("provider experience, first flights", base, prov_p, f); report("test flag over provider, first flights", prov_p, tp, f)

# ---- the table behind Fig 3: provider experience (over the chain) on first flights and on all launches, by period, plus the pooled 2000+ block
def _g(mask):
    d = ll(base) - ll(prov_p); lo, hi = boot(d, mask); return d[mask].mean(), lo, hi
rows = []
for name, a, b in (("2000-2009", 2000, 2009), ("2010-2017", 2010, 2017), ("2018-2026", 2018, 2026), ("2000-2026 (pooled)", 2000, 2026)):
    m = (yr >= a) & (yr <= b) & ~np.isnan(base); f = m & (fidx == 0); gf, ga = _g(f), _g(m)
    rows.append(dict(period=name, first_flights=int(f.sum()), first_flight_failures=int(y[f].sum()), gain_first=gf[0], lo=gf[1], hi=gf[2], gain_all=ga[0], gain_all_lo=ga[1], gain_all_hi=ga[2]))
out_csv = data_path("step8_results_slices.csv"); pd.DataFrame(rows).round(4).to_csv(out_csv, index=False); print("\nwrote", out_csv)
