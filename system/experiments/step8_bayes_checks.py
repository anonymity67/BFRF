"""Bayesian reading of the system, and checks that the reading holds.  python system/experiments/step8_bayes_checks.py  ->  output/step8_bayes_checks.csv  (about a minute)
Where the system is Bayesian: the lineage factor is a Gamma posterior (prior strength K, updated by failures seen against failures expected); the flight-number curve is a Beta-style posterior mean pulled
toward the overall rate (prior strength A); the episode profile is a Dirichlet posterior (prior alpha); the plan choice minimises expected loss under that posterior. A and K are set once on 1990-99 and
frozen (empirical Bayes); the provider-experience readout is a ridge (Gaussian-prior) point fit, not a posterior.
Checks:
  1. Prior sensitivity, forward: A_CURVE and K_FRAIL varied over a grid; scored 2000-2026 on the same forward test as everywhere else.
  2. Episode prior: Dirichlet strength varied; does the ranking of episodes change?
  3. Plan choice against the priors: does the recommended plan change when A and K change?
  4. Posterior predictive check: does the model's own predictive distribution cover what happened? Observed failures against expected, by group, with an interval from the model's own forecasts
     (given the history so far, each outcome is a Bernoulli draw at its forecast, so the count has mean sum(q) and variance sum(q(1-q))).
  5. What a posterior looks like for five example flights: mean and 80% credible interval of the failure chance.
Sign convention for log loss: lower is better."""
import sys, numpy as np, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT))
from bfrf.paths import data_path
import bfrf.step2_5_engine as EN
from bfrf import EPISODES, fold
from bfrf.step2_5_engine import fit_logistic, fbin, BINS, em_profile, K, Engine
from bfrf.step7_decision import recommend
from bfrf.step7_campaign import simulate, flight_q
A0, K0 = EN.A_CURVE, EN.K_FRAIL
h = pd.read_csv(data_path("step1_launch_history.csv"), parse_dates=["t"]).sort_values("t", kind="stable").reset_index(drop=True)
y = h.fail.values.astype(float); cfg = h.rocket_config.values; yr = h.t.dt.year.values; n = len(h); ev = yr >= 2000; prov = h.provider.fillna("NA").values
_RU = ("Soviet Space Program", "Russian Federal Space Agency (ROSCOSMOS)", "Khrunichev", "Russian Space Forces", "Progress Rocket Space Center", "Production Corporation Polyot", "Russian Aerospace Defence Forces", "Strategic Rocket Forces")
prov = np.array(["USSR/Russia lineage" if any(str(p).startswith(k) for k in _RU) else p for p in prov])
cum = np.zeros(n); pcount = {}
for i in range(n): cum[i] = pcount.get(prov[i], 0); pcount[prov[i]] = cum[i] + 1
ll = lambda p: -(y * np.log(p) + (1 - y) * np.log(1 - p))
rows = []
def add(check, item, value, lo=np.nan, hi=np.nan, note=""): rows.append(dict(check=check, item=item, value=round(float(value), 4), lo=round(float(lo), 4), hi=round(float(hi), 4), note=note))

def chain(A, Kf):
    nb = len(BINS); bf = np.zeros(nb); bn = np.zeros(nb); gf, gn = 1.0, 20.0; cnt = {}; lin = {}; q = np.zeros(n); pcv = np.zeros(n); fidx = np.zeros(n, int)
    for i in range(n):
        c = cfg[i]; k = cnt.get(c, 0) + 1; cnt[c] = k; fidx[i] = k - 1; b = fbin(k)
        pc = (bf[b] + A * gf / gn) / (bn[b] + A); F, E = lin.get(c, (0., 0.)); q[i] = np.clip(pc * (F + Kf) / (E + Kf), 1e-4, .95); lin[c] = (F + y[i], E + pc); pcv[i] = pc
        gf += y[i]; gn += 1; bf[b] += y[i]; bn[b] += 1
    return q, pcv, fidx, (bf, bn, gf, gn)
def forward(X, start=1990):
    p = np.full(n, np.nan)
    for Y in range(start, 2027):
        tr, te = yr < Y, yr == Y
        if te.any(): w = fit_logistic(X[tr], y[tr]); p[te] = np.clip(1 / (1 + np.exp(-(w[0] + X[te] @ w[1:]))), 1e-4, .95)
    return p
test = h.test_demo.fillna(0).astype(int).values.astype(float)
def shipped(A, Kf, kind="engine"):
    """kind 'engine' = the engine's default readout (chain, four provider-experience levels, test/demo flag); 'R3' = without the test flag; 'smooth+test (previous default)' = log(1 + provider launches) instead of levels."""
    q, pcv, fidx, st = chain(A, Kf); lg = np.log(q / (1 - q)); lvl = np.digitize(cum, [1, 10, 100]); OH = np.column_stack([(lvl == k).astype(float) for k in (1, 2, 3)])
    X = {"engine": np.column_stack([lg, OH, test]), "R3": np.column_stack([lg, OH]), "smooth+test (previous default)": np.column_stack([lg, np.log1p(cum), test])}[kind]
    return forward(X), pcv, fidx, st

# ---- 1. prior sensitivity, forward
print("1. Prior sensitivity: forward log loss of the engine's default model on 2000-2026 (lower is better); shipped setting marked *")
GA = [5, 10, 20, 40, 80]; GK = [0.3, 0.5, 1, 2, 4]; res = {}
for A in GA:
    for Kf in GK:
        p, pcv, fidx, st = shipped(A, Kf); m = ev & ~np.isnan(p); first = m & (fidx == 0); R1 = forward(np.log(np.clip(pcv, 1e-4, .95) / (1 - np.clip(pcv, 1e-4, .95)))[:, None])
        res[(A, Kf)] = dict(all=ll(p)[m].mean(), first=ll(p)[first].mean(), fc_first=100 * p[first].mean(), gain_vs_table=(ll(R1) - ll(p))[m].mean())
        add("prior_sensitivity", f"A={A}, K={Kf}", res[(A, Kf)]["all"], note=f"first-flight log loss {res[(A, Kf)]['first']:.4f}; first-flight forecast {res[(A, Kf)]['fc_first']:.1f}%; gain over flight-number table {res[(A, Kf)]['gain_vs_table']:+.4f}")
print(f"   {'A \\ K':>6s}" + "".join(f"{k:>9g}" for k in GK) + "     (all 2000+ launches)")
for A in GA: print(f"   {A:>6g}" + "".join(f"{res[(A, k)]['all']:8.4f}{'*' if (A, k) == (A0, K0) else ' '}" for k in GK))
print(f"   {'A \\ K':>6s}" + "".join(f"{k:>9g}" for k in GK) + "     (first flights only: mean forecast %, observed 21.9%)")
for A in GA: print(f"   {A:>6g}" + "".join(f"{res[(A, k)]['fc_first']:8.1f}{'*' if (A, k) == (A0, K0) else ' '}" for k in GK))
allv = np.array([v["all"] for v in res.values()]); gv = np.array([v["gain_vs_table"] for v in res.values()])
print(f"   across the 25 settings: log loss {allv.min():.4f} to {allv.max():.4f} (shipped {res[(A0, K0)]['all']:.4f}); gain over the flight-number table {gv.min():+.4f} to {gv.max():+.4f}, positive in {int((gv > 0).sum())} of 25")
add("prior_sensitivity_summary", "log loss range min", allv.min(), note="25 settings"); add("prior_sensitivity_summary", "log loss range max", allv.max()); add("prior_sensitivity_summary", "settings with gain over table > 0", (gv > 0).sum(), note="of 25")

# ---- 2. episode prior
print("\n2. Episode prior (Dirichlet strength per episode); located failures of the last 15 years, as the engine uses them")
f = h[h.fail == 1].copy(); f["set"] = [fold(s) if isinstance(s, str) else tuple(EPISODES) for s in f.episodes]; f = f[f.set.map(len) < K]
sets = list(f[f.t >= f.t.max() - pd.DateOffset(years=15)].set); print(f"   n = {len(sets)}")
for a in (0.1, 0.5, 1, 2, 5):
    pr = em_profile(sets, alpha=np.full(K, a)); print(f"   alpha {a:>3g}: " + " ".join(f"{EPISODES[j]} {100*pr[j]:4.1f}%" for j in range(K)) + f"   first: {EPISODES[int(pr.argmax())]}")
    for j in range(K): add("episode_prior", f"alpha={a} / {EPISODES[j]}", pr[j])

# ---- 3. plan choice against the priors
print("\n3. Recommended plan under different priors (new vehicle at a first-time provider, V = 1, 3, 5, 7); plans C, TC, TTC, TTTC")
SC = {"new vehicle, provider with 0 launches": ((), 0), "vehicle with one success, provider 5": ((0,), 5), "vehicle with one failure, provider 5": ((1,), 5)}
Vs = (1, 3, 5, 7); table = {}
for (A, Kf) in [(A0, K0), (10, K0), (40, K0), (A0, 0.3), (A0, 4), (10, 0.3), (40, 4)]:
    EN.A_CURVE, EN.K_FRAIL = A, Kf; e = Engine()
    for nm, (lin_, pl) in SC.items():
        sims = [simulate(e, lin_, p, n_sims=20000, provider_launches=pl) for p in ("C", "TC", "TTC", "TTTC")]
        for V in Vs: table[(A, Kf, nm, V)] = recommend(sims, V)["best"]
EN.A_CURVE, EN.K_FRAIL = A0, K0
for nm in SC:
    print(f"   {nm}")
    for (A, Kf) in [(A0, K0), (10, K0), (40, K0), (A0, 0.3), (A0, 4), (10, 0.3), (40, 4)]:
        print(f"      A={A:<3g} K={Kf:<4g}: " + "  ".join(f"V={V}: {table[(A, Kf, nm, V)]:5s}" for V in Vs))
        for V in Vs: add("plan_choice", f"{nm} / A={A}, K={Kf} / V={V}", 0, note=table[(A, Kf, nm, V)])
same = np.mean([table[(A, Kf, nm, V)] == table[(A0, K0, nm, V)] for (A, Kf) in [(10, K0), (40, K0), (A0, 0.3), (A0, 4), (10, 0.3), (40, 4)] for nm in SC for V in Vs])
print(f"   same plan as the shipped setting in {100*same:.0f}% of the {6*len(SC)*len(Vs)} comparisons"); add("plan_choice_summary", "share of comparisons with the same plan", same)

# ---- 4. posterior predictive check by group
p, pcv, fidx, st = shipped(A0, K0); m = ev & ~np.isnan(p)
lv = np.digitize(cum, [1, 10, 100]); G = [("all scored launches", m), ("first flights", m & (fidx == 0)), ("flights 2 to 5", m & (fidx >= 1) & (fidx <= 4)), ("flights 6 to 10", m & (fidx >= 5) & (fidx <= 9)), ("flights 11 and later", m & (fidx >= 10)),
     ("provider level 1 (first launch)", m & (lv == 0)), ("provider level 2 (1-9)", m & (lv == 1)), ("provider level 3 (10-99)", m & (lv == 2)), ("provider level 4 (100+)", m & (lv == 3)),
     ("test/demo flights", m & (test == 1)), ("customer flights", m & (test == 0)), ("2000-2012", m & (yr <= 2012)), ("2013-2026", m & (yr >= 2013))]
print("\n4. Posterior predictive check: observed failures against what the model expects (mean, and a 95% range from the forecasts themselves)")
print(f"   {'group':34s}{'launches':>9s}{'observed':>9s}{'expected':>9s}{'95% range':>14s}{'z':>7s}  inside?")
inside = 0
for nm, mk in G:
    obs = y[mk].sum(); mu = p[mk].sum(); sd = np.sqrt((p[mk] * (1 - p[mk])).sum()); z = (obs - mu) / sd; ok = abs(z) <= 1.96; inside += ok
    print(f"   {nm:34s}{int(mk.sum()):9d}{int(obs):9d}{mu:9.1f}{f'{mu-1.96*sd:.0f} to {mu+1.96*sd:.0f}':>14s}{z:7.2f}  {'yes' if ok else 'NO'}")
    add("posterior_predictive", nm, obs, mu - 1.96 * sd, mu + 1.96 * sd, f"launches {int(mk.sum())}; expected {mu:.1f}; z {z:.2f}; {'inside' if ok else 'outside'} the 95% range")
print(f"   inside the 95% range: {inside} of {len(G)} groups (about 12 of 13 expected if the model were right)")
dec = pd.qcut(p[m], 10, labels=False); di = 0
for d in range(10):
    mk = np.zeros(n, bool); mk[np.where(m)[0][dec == d]] = True; mu = p[mk].sum(); sd = np.sqrt((p[mk] * (1 - p[mk])).sum()); di += abs((y[mk].sum() - mu) / sd) <= 1.645
print(f"   forecast deciles: {di} of 10 inside the 90% range (about 9 expected)"); add("posterior_predictive_deciles", "deciles inside 90% range", di, note="of 10")

print("\n   Same check for three readouts (groups inside the 95% range, out of 13; log loss on 2000+; first-flight and level-4 expected against observed)")
PK = {}
for kind in ("R3", "smooth+test (previous default)", "engine"):
    pk, _, fk, _ = shipped(A0, K0, kind); PK[kind] = pk; mk0 = ev & ~np.isnan(pk); ins = 0
    for nm, mk in G:
        mk = mk & ~np.isnan(pk); mu = pk[mk].sum(); sd = np.sqrt((pk[mk] * (1 - pk[mk])).sum()); ins += abs((y[mk].sum() - mu) / sd) <= 1.96
    f1 = mk0 & (fk == 0); l4 = mk0 & (np.digitize(cum, [1, 10, 100]) == 3)
    print(f"   {kind:32s} log loss {ll(pk)[mk0].mean():.4f}  inside {ins:2d} of 13  first flights {y[f1].sum():.0f} observed / {pk[f1].sum():.0f} expected  level 4 {y[l4].sum():.0f} / {pk[l4].sum():.0f}")
    add("posterior_predictive_readouts", kind, ll(pk)[mk0].mean(), note=f"groups inside 95% range {ins} of 13; first flights {y[f1].sum():.0f} observed / {pk[f1].sum():.0f} expected; level 4 {y[l4].sum():.0f} / {pk[l4].sum():.0f}")

g = pd.Series(cfg).astype("category").cat.codes.values
def boot(d, mk, B=3000):
    S = np.bincount(g[mk], d[mk], g.max() + 1); C = np.bincount(g[mk], minlength=g.max() + 1); r = np.random.default_rng(0); out = []
    for _ in range(B): i = r.integers(0, len(S), len(S)); c = C[i].sum(); out.append(S[i].sum() / c if c else 0)
    return np.percentile(out, [2.5, 97.5])
for lab, a, b in (("engine default (four levels + test flag) over the previous smooth default", "smooth+test (previous default)", "engine"), ("engine default over R3 (the test flag)", "R3", "engine")):
    d = ll(PK[a]) - ll(PK[b]); mk = ev & ~np.isnan(PK[a]) & ~np.isnan(PK[b]); lo, hi = boot(d, mk); print(f"   gain, {lab}: {d[mk].mean():+.4f} [{lo:+.4f}, {hi:+.4f}] (positive = second is better)")
    add("readout_gain", lab, d[mk].mean(), lo, hi, "log-loss gain 2000-2026, lineage bootstrap 3000 draws; positive = second model better")

# ---- 5. what a posterior looks like (final fit on all launches)
EN.A_CURVE, EN.K_FRAIL = A0, K0; e = Engine(); rng = np.random.default_rng(0)
def example(nm, lineage, pl):
    s = e.lineage_state(lineage); r = rng.gamma(s["shape"], 1.0 / s["rate"], 20000); qd = flight_q(e, len(lineage) + 1, r, s["ratio"], pl, 0)
    print(f"   {nm:52s} {100*qd.mean():5.1f}%   80% credible interval {100*np.percentile(qd, 10):4.1f} to {100*np.percentile(qd, 90):4.1f}%"); add("credible_interval", nm, qd.mean(), np.percentile(qd, 10), np.percentile(qd, 90), "mean and 10th to 90th percentile of the failure chance")
print("\n5. Posterior of the failure chance for example next flights (mean, 80% credible interval)")
for nm, lin_, pl in (("first flight, provider with 0 launches", (), 0), ("first flight, provider with 10 launches", (), 10), ("flight 2 after a success, provider 3", (0,), 3), ("flight 5, one failure in four, provider 8", (0, 1, 0, 0), 8), ("flight 20, no failures, provider 50", (0,) * 19, 50)): example(nm, lin_, pl)
pd.DataFrame(rows).to_csv(data_path("step8_bayes_checks.csv"), index=False); print("\nwrote", data_path("step8_bayes_checks.csv"))
