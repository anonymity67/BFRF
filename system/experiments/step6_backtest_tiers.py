"""Reproduces the headline forward-in-time results from input/step1_launch_history.csv alone (no other files).
Prequential (test-then-train): every prediction uses only earlier launches; each year the logistic readout is refit on years before it.
Settings were tuned on 1990-99 and frozen; results are reported for 2000 onward. Intervals: bootstrap that resamples whole vehicle lineages (3000 draws, seed 0).
    python system/experiments/step6_backtest_tiers.py            (about a minute)
Sign convention: 'gain' = loss(base) - loss(new): positive is better."""
import sys, numpy as np, pandas as pd
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bfrf.paths import data_path
from bfrf.step2_5_engine import level_onehot, fit_logistic, fbin, BINS, A_CURVE, K_FRAIL, DECAY, TIER_EDGES, TIER_LABELS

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

print(f"launches {n}, test period (2000+): {int(ev.sum())} launches, {int(y[ev].sum())} failures\n")
pc_ = np.clip(pc_hist, 1e-4, .95)
base = forward(lg[:, None]); m = ev & ~np.isnan(base)
print("Forward gains (positive = better), 2000 onward, lineage-clustered 95% intervals")
report("lineage factor over the flight-number curve alone", forward(np.log(pc_ / (1 - pc_))[:, None]), base, m)
prov_p = forward(np.column_stack([lg, level_onehot(cum)])); report("+ provider experience, over the chain", base, prov_p, m)
report("   ...first flight of a vehicle only", base, prov_p, m & (fidx == 0))
tp = forward(np.column_stack([lg, level_onehot(cum), test])); report("+ test/demo flag, over chain + provider experience", prov_p, tp, m)
report("   ...first flight of a vehicle only", prov_p, tp, m & (fidx == 0))
mm = np.where(np.isnan(mass), np.nanmedian(mass[yr < 2000]), mass); miss = np.isnan(mass).astype(float)
mp = forward(np.column_stack([lg, level_onehot(cum), test, np.log1p(mm), miss])); report("+ launch mass (candidate), over the previous row", tp, mp, m)

print("\nTiers on failure chance (edges frozen from 1990-99 quantiles 50/80/95 of the provider-experience readout)")
tune = (yr >= 1990) & (yr < 2000); edges = np.percentile(prov_p[tune], [50, 80, 95]); print("  edges recomputed here:", np.round(edges, 4), "| shipped in engine.py:", TIER_EDGES)
tier = np.searchsorted(np.array(TIER_EDGES), prov_p, side="right"); T = pd.DataFrame(dict(tier=np.array(TIER_LABELS)[tier[ev]], y=y[ev], p=prov_p[ev]))
t = T.groupby("tier").agg(flights=("y", "size"), failures=("y", "sum"), observed=("y", "mean"), predicted=("p", "mean")).reindex(TIER_LABELS)
t["share_of_flights"] = t.flights / t.flights.sum(); t["share_of_failures"] = t.failures / t.failures.sum(); print(t.round(3).to_string())
# the table behind Fig 4 (percent): predicted = mean model failure chance in the tier, observed = share of those flights that failed
tt = pd.DataFrame({"tier": t.index, "n": t.flights.values, "fail": t.failures.values.astype(float), "obs": 100 * t.observed.values, "pred": 100 * t.predicted.values,
                   "flights%": 100 * t.share_of_flights.values, "failures%": 100 * t.share_of_failures.values}).round(3)
_out = data_path("step6_tier_table.csv"); tt.to_csv(_out, index=False); print("  wrote", _out)
from itertools import product
o = np.argsort(prov_p[ev]); yy = y[ev][o]; pos = yy.sum(); ranks = np.argsort(np.argsort(prov_p[ev])) + 1; auc = (ranks[y[ev] == 1].sum() - pos * (pos + 1) / 2) / (pos * (len(yy) - pos)); print(f"  AUC (rank-based) provider-experience readout: {auc:.3f}")
