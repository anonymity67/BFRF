"""Robustness checks on the failure-chance (q) claim. Same forward test as step6_backtest_tiers.py: every prediction uses only earlier launches, the logistic readout is refit each year on years before it,
the three chain settings (A_CURVE, K_FRAIL, DECAY) were tuned on 1990-99 and frozen. Scored on 2000 onward. Intervals resample whole vehicle lineages (3000 draws, seed 0).
Soviet/Russian successor agencies are merged into one provider lineage, as in step4_provider_levels_alias.py.
    python system/experiments/step8_robustness_checks.py            (a few minutes)
Checks:
  1. four provider levels against the two-box version (first launch yes/no), with an interval
  2. placebo: shuffle the provider-experience columns among launches of the same year (breaks the link to each launch's own outcome, keeps the yearly mix) and refit;
     if the real gain is not clearly above the shuffled gains, the provider-experience effect is not real
  3. tuned window against forward window: the gain of the full chain over the running global rate in 1990-99 (where the three settings were tuned) and in 2000+
  4. more renamed providers: merge the clear corporate successions (ULA with Lockheed Martin/Martin Marietta/General Dynamics/Boeing; Orbital Sciences/Orbital ATK/Northrop Grumman Space Systems;
     the Chinese ministries and China Aerospace Corporation with CASC; ISAS and NASDA with JAXA; Antrix with ISRO; ELDO and ESRO with ESA) and see whether the provider-experience gain changes
  5. cold start: forecast against what happened on a vehicle's first flights (flight 1 to 5, 6-10), and on flight 2 split by what flight 1 did
  6. cold start against the simpler rules: on first flights, how far below what happened is each model (running rate, flight-number table, chain, chain + provider experience), its log loss, and how well it ranks flights (AUC)
Sign convention: gain = loss(base) - loss(new); positive means the new model is better. Writes output/step8_robustness_checks.csv."""
import sys, numpy as np, pandas as pd
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bfrf.paths import data_path
from bfrf.step2_5_engine import fit_logistic, fbin, BINS, A_CURVE, K_FRAIL, DECAY

ROOT = Path(__file__).resolve().parent.parent
h = pd.read_csv(data_path("step1_launch_history.csv"), parse_dates=["t"]).sort_values("t", kind="stable").reset_index(drop=True)
y = h.fail.values.astype(float); cfg = h.rocket_config.values; yr = h.t.dt.year.values; n = len(h); ev = yr >= 2000; prov = h.provider.fillna("NA").values
_RU = ("Soviet Space Program", "Russian Federal Space Agency (ROSCOSMOS)", "Khrunichev", "Russian Space Forces", "Progress Rocket Space Center", "Production Corporation Polyot", "Russian Aerospace Defence Forces", "Strategic Rocket Forces")
prov = np.array(["USSR/Russia lineage" if any(str(p).startswith(k) for k in _RU) else p for p in prov])

nb = len(BINS); bf = np.zeros(nb); bn = np.zeros(nb); gf, gn = 1.0, 20.0; cnt = {}; lin = {}; q = np.zeros(n); fidx = np.zeros(n, int); pglob = np.zeros(n); pcv = np.zeros(n)
for i in range(n):
    c = cfg[i]; k = cnt.get(c, 0) + 1; cnt[c] = k; fidx[i] = k - 1; b = fbin(k); pglob[i] = gf / gn
    pc = (bf[b] + A_CURVE * gf / gn) / (bn[b] + A_CURVE); F, E = lin.get(c, (0., 0.)); q[i] = np.clip(pc * (F + K_FRAIL) / (E + K_FRAIL), 1e-4, .95); lin[c] = (F + y[i], E + pc); pcv[i] = pc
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
def wilson(k, nn, z=1.96):
    if nn == 0: return np.nan, np.nan
    p = k / nn; d = 1 + z * z / nn; c = (p + z * z / (2 * nn)) / d; w = z * np.sqrt(p * (1 - p) / nn + z * z / (4 * nn * nn)) / d; return 100 * (c - w), 100 * (c + w)
rows = []
def add(check, quantity, est, lo=np.nan, hi=np.nan, note=""): rows.append(dict(check=check, quantity=quantity, estimate=est, lo=lo, hi=hi, note=note))
def gain(base, new, m): d = ll(base) - ll(new); lo, hi = boot(d, m); return d[m].mean(), lo, hi

lvl = np.digitize(cum, [1, 10, 100]); OH = np.column_stack([(lvl == k).astype(float) for k in (1, 2, 3)])
X_chain = lg[:, None]; X_smooth = np.column_stack([lg, np.log1p(cum)]); X_4 = np.column_stack([lg, OH]); X_2 = np.column_stack([lg, (cum == 0).astype(float)])
X_engine = np.column_stack([lg, OH, h.test_demo.fillna(0).astype(int).values.astype(float)])
P = {k: forward(v) for k, v in dict(chain=X_chain, smooth=X_smooth, four=X_4, two=X_2, engine=X_engine).items()}
m = ev & ~np.isnan(P["chain"]); first = m & (fidx == 0)
print(f"scored 2000+: {int(m.sum())} launches, {int(y[m].sum())} failures; first flights {int(first.sum())} ({int(y[first].sum())} failures)\n")

# ---- 1. four levels against two boxes
print("1. Four provider levels against the two-box version (first launch yes/no); gain = two-box loss - four-level loss")
for nm, mask in (("all launches", m), ("first flights of a vehicle", first)):
    e, lo, hi = gain(P["two"], P["four"], mask); print(f"   {nm:28s} {e:+.4f} [{lo:+.4f}, {hi:+.4f}]"); add("four_levels_vs_two_boxes", nm, e, lo, hi, "positive = four levels better")

# ---- 2. placebo
B = 300; rng = np.random.default_rng(1)
print(f"\n2. Placebo: provider-experience columns shuffled among launches of the same year ({B} shuffles), gain over the chain alone")
real = {}
for key, nm in (("smooth", "smooth log(1+provider launches)"), ("four", "four provider levels")):
    for sub, mask in (("all", m), ("first", first)): real[(key, sub)] = (ll(P["chain"]) - ll(P[key]))[mask].mean()
plc = {k: [] for k in real}
yrs = np.unique(yr[yr >= 1962])
for b in range(B):
    perm = np.arange(n)
    for Y in yrs:
        idx = np.where(yr == Y)[0]
        if len(idx) > 1: perm[idx] = rng.permutation(idx)
    cs = cum[perm]; lv = np.digitize(cs, [1, 10, 100]); oh = np.column_stack([(lv == k).astype(float) for k in (1, 2, 3)])
    for key, X in (("smooth", np.column_stack([lg, np.log1p(cs)])), ("four", np.column_stack([lg, oh]))):
        p = forward(X); d = ll(P["chain"]) - ll(p)
        for sub, mask in (("all", m), ("first", first)): plc[(key, sub)].append(d[mask].mean())
for (key, sub), r_ in real.items():
    pl = np.array(plc[(key, sub)]); pv = (1 + (pl >= r_).sum()) / (1 + B)
    nm = {"smooth": "smooth log", "four": "four levels"}[key] + (" / first flights" if sub == "first" else " / all launches")
    print(f"   {nm:30s} real gain {r_:+.4f} | shuffled: mean {pl.mean():+.4f}, 95th percentile {np.percentile(pl, 95):+.4f}, best {pl.max():+.4f} | p = {pv:.3f}")
    add("placebo_provider_shuffle", nm, r_, float(np.percentile(pl, 2.5)), float(np.percentile(pl, 97.5)), f"real gain; lo/hi = 2.5/97.5 percentile of {B} within-year shuffles (mean {pl.mean():+.4f}); p = {pv:.3f}")

# ---- 3. tuned window against forward window
print("\n3. Tuned window against forward window: gain of the chain + provider experience over the running global rate")
full = P["smooth"]; base = np.clip(pglob, 1e-4, .95)
for nm, mask in (("1990-99 (the three chain settings were tuned here)", (yr >= 1990) & (yr < 2000)), ("2000-2012 (forward)", (yr >= 2000) & (yr < 2013)), ("2013-2026 (forward)", yr >= 2013), ("2000-2026 (forward, all)", ev)):
    mk = mask & ~np.isnan(full); e, lo, hi = gain(base, full, mk)
    print(f"   {nm:52s} {int(mk.sum()):5d} launches, {int(y[mk].sum()):3d} failures: gain {e:+.4f} [{lo:+.4f}, {hi:+.4f}]  (log loss {ll(full)[mk].mean():.4f} vs {ll(base)[mk].mean():.4f})"); add("tuned_vs_forward", nm, e, lo, hi, f"{int(mk.sum())} launches, {int(y[mk].sum())} failures")
# ---- 4. more renamed providers
MERGE = {"United Launch Alliance": "ULA lineage", "Lockheed Martin": "ULA lineage", "Martin Marietta": "ULA lineage", "General Dynamics": "ULA lineage", "Boeing": "ULA lineage",
         "Orbital Sciences Corporation": "Orbital lineage", "Orbital ATK": "Orbital lineage", "Northrop Grumman Space Systems": "Orbital lineage",
         "Seventh Ministry of Machine Building Industry": "China CASC lineage", "Ministry of Space Industry": "China CASC lineage", "Ministry of Aerospace Industry": "China CASC lineage",
         "China Aerospace Corporation": "China CASC lineage", "China Aerospace Science and Technology Corporation": "China CASC lineage",
         "Institute of Space and Astronautical Science": "JAXA lineage", "National Space Development Agency of Japan": "JAXA lineage", "Japan Aerospace Exploration Agency": "JAXA lineage",
         "Antrix Corporation Limited": "ISRO lineage", "Indian Space Research Organization": "ISRO lineage",
         "European Launcher Development Organisation": "ESA lineage", "European Space Research Organisation": "ESA lineage", "European Space Agency": "ESA lineage"}
prov2 = np.array([MERGE.get(p, p) for p in prov]); cum2 = np.zeros(n); pc2 = {}
for i in range(n): cum2[i] = pc2.get(prov2[i], 0); pc2[prov2[i]] = cum2[i] + 1
lvl2 = np.digitize(cum2, [1, 10, 100]); OH2 = np.column_stack([(lvl2 == k).astype(float) for k in (1, 2, 3)])
print(f"\n4. More renamed providers merged ({int((cum2 != cum).sum())} launches get a higher experience count; {len(set(prov))} provider names become {len(set(prov2))})")
P2 = {"smooth": forward(np.column_stack([lg, np.log1p(cum2)])), "four": forward(np.column_stack([lg, OH2]))}
for key, nm in (("smooth", "smooth log"), ("four", "four levels")):
    for sub, mask in (("all launches", m), ("first flights", first)):
        e0, lo0, hi0 = gain(P["chain"], P[key], mask); e1, lo1, hi1 = gain(P["chain"], P2[key], mask)
        print(f"   {nm:12s} {sub:14s} current merge {e0:+.4f} [{lo0:+.4f}, {hi0:+.4f}] | more merges {e1:+.4f} [{lo1:+.4f}, {hi1:+.4f}]"); add("more_renamed_providers", f"{nm} / {sub}", e1, lo1, hi1, f"current merge gives {e0:+.4f}")
# ---- 5. cold start
pf = P["smooth"]; prevfail = np.zeros(n); last = {}
for i in range(n): prevfail[i] = last.get(cfg[i], -1); last[cfg[i]] = y[i]
print("\n5. Cold start: model forecast against what happened, by the vehicle's flight number (2000 onward, chain + provider experience)")
print(f"   {'flight':14s} {'launches':>8s} {'failures':>8s} {'observed % [95% interval]':>26s} {'forecast %':>11s}")
for nm, mk in (("1", fidx == 0), ("2", fidx == 1), ("3", fidx == 2), ("4", fidx == 3), ("5", fidx == 4), ("6-10", (fidx >= 5) & (fidx <= 9)), ("11+", fidx >= 10)):
    mk = mk & m; o, f_ = 100 * y[mk].mean(), 100 * pf[mk].mean(); lo, hi = wilson(y[mk].sum(), mk.sum()); print(f"   {nm:14s} {int(mk.sum()):8d} {int(y[mk].sum()):8d} {o:6.1f} [{lo:4.1f}, {hi:4.1f}] {f_:11.1f}"); add("cold_start_by_flight", f"flight {nm}", f_, lo, hi, f"forecast %; lo/hi = 95% Wilson interval of the observed % ({o:.1f}); {int(mk.sum())} launches, {int(y[mk].sum())} failures")
for nm, mk in (("flight 2 after a flight-1 success", (fidx == 1) & (prevfail == 0)), ("flight 2 after a flight-1 failure", (fidx == 1) & (prevfail == 1))):
    mk = mk & m; o, f_ = 100 * y[mk].mean(), 100 * pf[mk].mean(); lo, hi = wilson(y[mk].sum(), mk.sum()); print(f"   {nm:36s} {int(mk.sum()):4d} launches, {int(y[mk].sum()):3d} failures: observed {o:5.1f}% [{lo:4.1f}, {hi:4.1f}], forecast {f_:5.1f}%"); add("cold_start_flight2_by_flight1", nm, f_, lo, hi, f"forecast %; lo/hi = 95% Wilson interval of the observed % ({o:.1f}); {int(mk.sum())} launches, {int(y[mk].sum())} failures")
# ---- 6. first flights against the simpler rules
from scipy.stats import rankdata
def auc(score, lab):
    r = rankdata(score); n1 = lab.sum(); n0 = len(lab) - n1; return (r[lab == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
R1 = forward(np.log(np.clip(pcv, 1e-4, .95) / (1 - np.clip(pcv, 1e-4, .95)))[:, None]); R0 = np.clip(pglob, 1e-4, .95)
print(f"\n6. First flights 2000-2026 ({int(first.sum())} launches, {int(y[first].sum())} failures, observed {100 * y[first].mean():.1f}%): each model's forecast, log loss and ranking (AUC)")
print(f"   {'model':44s} {'mean forecast %':>16s} {'log loss':>9s} {'AUC':>6s}")
for nm, p in (("running global rate (no structure)", R0), ("flight-number table (R1, FAA-style)", R1), ("chain: table x lineage factor", P["chain"]), ("chain + smooth provider curve", P["smooth"]), ("chain + four provider levels (R3)", P["four"]), ("R3 + test/demo flag (engine default)", P["engine"])):
    a = auc(p[first], y[first]); print(f"   {nm:44s} {100 * p[first].mean():16.1f} {ll(p)[first].mean():9.4f} {a:6.3f}"); add("first_flights_vs_baselines", nm, 100 * p[first].mean(), np.nan, np.nan, f"mean forecast %; log loss {ll(p)[first].mean():.4f}; AUC {a:.3f}; observed {100 * y[first].mean():.1f}%")
out = data_path("step8_robustness_checks.csv"); pd.DataFrame(rows).round(4).to_csv(out, index=False); print("\nwrote", out)
