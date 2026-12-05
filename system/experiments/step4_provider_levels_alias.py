"""Provider levels vs smooth log curve (adapted from step8_baseline_ladder.py). Baseline ladder: does each added piece beat simpler, literature-style rules? Same forward test as step6_backtest_tiers.py (tuned 1990-99, frozen, scored 2000+, lineage-clustered bootstrap).
    python system/experiments/step8_baseline_ladder.py
Rungs: R0 constant rate | R1 flight-number table only (stand-in for the FAA/infancy-style rule) | R1b vehicle own record only (Laplace) | R2 chain = table x lineage | R3 + provider experience | R4 + test flag."""
import sys, numpy as np, pandas as pd
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bfrf.paths import data_path
from bfrf.step2_5_engine import fit_logistic, fbin, BINS, A_CURVE, K_FRAIL, DECAY
import sys, numpy as np, pandas as pd
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bfrf.step2_5_engine import fit_logistic, fbin, BINS, A_CURVE, K_FRAIL, DECAY, TIER_EDGES, TIER_LABELS

h = pd.read_csv(data_path("step1_launch_history.csv"), parse_dates=["t"]).sort_values("t", kind="stable").reset_index(drop=True)
y = h.fail.values.astype(float); cfg = h.rocket_config.values; yr = h.t.dt.year.values; n = len(h); ev = yr >= 2000
test = h.test_demo.fillna(0).values.astype(float); mass = h.launch_mass_t.values.astype(float); prov = h.provider.fillna("NA").values
_RU = ("Soviet Space Program","Russian Federal Space Agency (ROSCOSMOS)","Khrunichev","Russian Space Forces","Progress Rocket Space Center","Production Corporation Polyot","Russian Aerospace Defence Forces","Strategic Rocket Forces")
prov = np.array(["USSR/Russia lineage" if any(str(p).startswith(k) for k in _RU) else p for p in prov])
print("ALIAS: Soviet + Russian successors merged into one provider\n")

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

lvl = np.digitize(cum, [1, 10, 100])  # 0:first launch,1:1-9,2:10-99,3:100+
OH = np.column_stack([(lvl == k).astype(float) for k in (1, 2, 3)])
R = {"R2 chain only": lg[:, None], "chain + smooth log(1+provider launches)": np.column_stack([lg, np.log1p(cum)]),
     "chain + 4 provider levels (steps)": np.column_stack([lg, OH]), "chain + first-launch flag only (2 boxes)": np.column_stack([lg, (cum == 0).astype(float)]),
     "4 levels only, no chain": OH, "smooth log only, no chain": np.log1p(cum)[:, None]}
P = {k: forward(v) for k, v in R.items()}; m = ev & ~np.isnan(P["R2 chain only"]); first = m & (fidx == 0)
print(f"scored 2000+: {int(m.sum())} launches, {int(y[m].sum())} failures; first flights {int(first.sum())}\n")
print(f"{'model':44s} {'log loss all':>12s} {'first flights':>14s}")
for k, p in P.items(): print(f"{k:44s} {ll(p)[m].mean():12.4f} {ll(p)[first].mean():14.4f}")
ref = "chain + smooth log(1+provider launches)"
print(f"\nGain vs '{ref}' (positive = new is better)")
for k in P:
    if k != ref: report(k, P[ref], P[k], m); report("   ...first flights only", P[ref], P[k], first)
print("\nGain vs chain only")
for k in list(P)[1:4]: report(k, P["R2 chain only"], P[k], m); report("   ...first flights only", P["R2 chain only"], P[k], first)
# observed vs predicted by level (2000+)
p4 = P["chain + 4 provider levels (steps)"]
print("\nlevel, launches, observed fail %, predicted % (4-level model)")
for k, nm in enumerate(["1: first launch", "2: 1-9", "3: 10-99", "4: 100+"]):
    mm = m & (lvl == k); print(f"  {nm:16s} {int(mm.sum()):5d} {100*y[mm].mean():6.1f} {100*p4[mm].mean():6.1f}")

# ---- the two tables behind the provider-level results, written here (gain = loss(base) - loss(new): positive is better; 95% lineage-clustered interval)
def _gg(base, new, mask):
    d = ll(base) - ll(new); lo, hi = boot(d, mask); return d[mask].mean(), lo, hi
rows = []
for k, pk in P.items():
    r = dict(model=k, log_loss_all=ll(pk)[m].mean(), log_loss_first_flights=ll(pk)[first].mean())
    for tag, ref_ in (("vs_smooth_log", "chain + smooth log(1+provider launches)"), ("vs_chain_only", "R2 chain only")):
        for sub, mask in (("all", m), ("first", first)):
            g_ = _gg(P[ref_], pk, mask); r.update({f"gain_{tag}_{sub}": g_[0], f"gain_{tag}_{sub}_lo": g_[1], f"gain_{tag}_{sub}_hi": g_[2]})
    rows.append(r)
_root = data_path("")
pd.DataFrame(rows).round(4).to_csv(_root / "step4_provider_levels_models.csv", index=False)
pd.DataFrame([dict(level=nm, launches=int((m & (lvl == k)).sum()), observed_fail_pct=100 * y[m & (lvl == k)].mean(), predicted_pct=100 * p4[m & (lvl == k)].mean())
              for k, nm in enumerate(["1: first launch", "2: 1-9", "3: 10-99", "4: 100+"])]).round(1).to_csv(_root / "step4_provider_levels_table.csv", index=False)
print("\nwrote", _root / "step4_provider_levels_models.csv", "and", _root / "step4_provider_levels_table.csv")
