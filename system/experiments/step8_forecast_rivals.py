"""Forecast layer: does BFRF stand against its rivals?  python system/experiments/step8_forecast_rivals.py  ->  output/step8_forecast_rivals.csv, output/step8_ppc_groups.csv  (a few minutes)
Every model is scored on the same forward test: each year's forecasts use only earlier launches; scored 2000-2026 (3,056 launches, 148 failures). Provider names as the engine uses them (no merging).
Models
  R0  running rate                     overall failure rate so far (no structure)
  R1  FAA-style flight-number table    failure rate by flight-number group, pulled toward the overall rate (the published infancy rule; fitted here, not the FAA's Table A)
  BFRF                                 engine default: flight-number curve x lineage factor (Gamma posterior), then a ridge readout with provider experience (four levels: first launch, 1-9, 10-99, 100+ earlier launches) and the test/demo flag; A = 20, K = 1 set on 1990-99 and frozen
  Full Bayes (stochastic rival)        nothing fixed: (a) A and K averaged over a 5 x 5 grid (A 5-80, K 0.3-4, uniform prior), each weighted by how well it predicted every earlier launch (its evidence);
                                       (b) the readout has a posterior (Gaussian prior as in the ridge, Laplace approximation, predictive by the probit approximation) instead of a point fit;
                                       (c) variant 'full Bayes + lineage draws' also pushes 100 draws of each vehicle's lineage factor through the readout.
  Boosted trees (ML rival)             gradient-boosted trees on the same raw information (flight number, the vehicle's own flights and failures, provider launches, test flag, overall rate),
                                       settings chosen on 1990-99 from three options and frozen.
Reported: forward log loss (lower is better), first flights, BFRF's gain over each rival with a 95% interval (resampling whole vehicle lineages, 3000 draws), the posterior predictive check by group, and run time."""
import sys, time, numpy as np, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT))
from bfrf.paths import data_path
from bfrf.step2_5_engine import level_onehot, fit_logistic, fbin, BINS, A_CURVE, K_FRAIL
from sklearn.ensemble import HistGradientBoostingClassifier
h = pd.read_csv(data_path("step1_launch_history.csv"), parse_dates=["t"]).sort_values("t", kind="stable").reset_index(drop=True)
y = h.fail.values.astype(float); cfg = h.rocket_config.values; yr = h.t.dt.year.values; n = len(h); prov = h.provider.fillna("NA").values
test = h.test_demo.fillna(0).astype(int).values.astype(float)
cum = np.zeros(n); pcount = {}
for i in range(n): cum[i] = pcount.get(prov[i], 0); pcount[prov[i]] = cum[i] + 1
ll = lambda p: -(y * np.log(p) + (1 - y) * np.log(1 - p)); sig = lambda z: 1 / (1 + np.exp(-z)); clip = lambda p: np.clip(p, 1e-4, .95)
YEARS = range(1990, 2027); ev = yr >= 2000

def chain(A, Kf):
    nb = len(BINS); bf = np.zeros(nb); bn = np.zeros(nb); gf, gn = 1.0, 20.0; cnt = {}; lin = {}
    q = np.zeros(n); pcv = np.zeros(n); fidx = np.zeros(n, int); Fv = np.zeros(n); Ev = np.zeros(n); pg = np.zeros(n)
    for i in range(n):
        c = cfg[i]; k = cnt.get(c, 0) + 1; cnt[c] = k; fidx[i] = k - 1; b = fbin(k); pg[i] = gf / gn
        pc = (bf[b] + A * gf / gn) / (bn[b] + A); F, E = lin.get(c, (0., 0.)); q[i] = clip(pc * (F + Kf) / (E + Kf)); pcv[i] = pc; Fv[i] = F; Ev[i] = E
        lin[c] = (F + y[i], E + pc); gf += y[i]; gn += 1; bf[b] += y[i]; bn[b] += 1
    return q, pcv, fidx, Fv, Ev, pg
logit = lambda p: np.log(p / (1 - p))
def design(lg): return np.column_stack([lg, level_onehot(cum), test])
def forward_point(X):
    p = np.full(n, np.nan)
    for Y in YEARS:
        tr, te = yr < Y, yr == Y
        if te.any(): w = fit_logistic(X[tr], y[tr]); p[te] = clip(sig(w[0] + X[te] @ w[1:]))
    return p
def laplace(X, w, lam=1.0):
    A = np.column_stack([np.ones(len(X)), X]); p = sig(A @ w); R = lam * np.eye(A.shape[1]); R[0, 0] = 1e-6
    return np.linalg.inv((A * (p * (1 - p))[:, None]).T @ A + R)
def pred_bayes(Xte, w, S):
    A = np.column_stack([np.ones(len(Xte)), Xte]); mu = A @ w; s2 = np.einsum("ij,jk,ik->i", A, S, A); return sig(mu / np.sqrt(1 + np.pi * s2 / 8))

T0 = time.time()
# ---- R0, R1, BFRF
q0, pcv0, fidx, F0, E0, pg0 = chain(A_CURVE, K_FRAIL)
P = {"R0 running rate": clip(pg0), "R1 FAA-style flight-number table": forward_point(logit(clip(pcv0))[:, None])}
t = time.time(); P["BFRF (engine default)"] = forward_point(design(logit(q0))); RT = {"BFRF (engine default)": time.time() - t}

# ---- full Bayes
t = time.time(); GA = [5, 10, 20, 40, 80]; GK = [0.3, 0.5, 1, 2, 4]; rng = np.random.default_rng(0); ND = 100
pk = {}; pkd = {}; lp = {}
for A in GA:
    for Kf in GK:
        q, pcv, _, Fv, Ev, _ = chain(A, Kf); X = design(logit(q)); lp[(A, Kf)] = -ll(q)
        pa = np.full(n, np.nan); pd_ = np.full(n, np.nan)
        for Y in YEARS:
            tr, te = yr < Y, yr == Y
            if not te.any(): continue
            w = fit_logistic(X[tr], y[tr]); S = laplace(X[tr], w); pa[te] = pred_bayes(X[te], w, S)
            idx = np.where(te)[0]; r = rng.gamma((Fv[idx] + Kf)[:, None], 1.0 / (Ev[idx] + Kf)[:, None], (len(idx), ND))
            lgd = logit(clip(pcv[idx][:, None] * r)); acc = np.zeros(len(idx))
            for d in range(ND): acc += pred_bayes(np.column_stack([lgd[:, d], X[idx, 1:]]), w, S)
            pd_[te] = acc / ND
        pk[(A, Kf)] = clip(pa); pkd[(A, Kf)] = clip(pd_)
keys = list(pk); W = np.zeros((n, len(keys)))
for Y in YEARS:                                   # evidence = log predictive of the chain on every launch before year Y (uniform prior over the grid)
    ev_ = np.array([lp[k][yr < Y].sum() for k in keys]); ww = np.exp(ev_ - ev_.max()); W[yr == Y] = ww / ww.sum()
P["Full Bayes (stochastic rival)"] = clip(np.nansum(W * np.column_stack([pk[k] for k in keys]), 1)); P["Full Bayes + lineage draws"] = clip(np.nansum(W * np.column_stack([pkd[k] for k in keys]), 1))
RT["Full Bayes (stochastic rival)"] = time.time() - t
w2000 = W[np.argmax(yr == 2000)]; top = sorted(zip(w2000, keys), reverse=True)[:3]; w2026 = W[np.where(yr == yr.max())[0][0]]; top26 = sorted(zip(w2026, keys), reverse=True)[:3]
print("Full Bayes: weight on the prior settings (A, K), top three: in 2000 " + ", ".join(f"{k}: {v:.2f}" for v, k in top) + "; in 2026 " + ", ".join(f"{k}: {v:.2f}" for v, k in top26))

# ---- boosted trees
t = time.time(); own_f = F0.copy(); own_n = fidx.astype(float)
Xg = np.column_stack([fidx, own_n, own_f, np.log1p(cum), test, pg0])
def gbt_forward(lr, depth, years):
    p = np.full(n, np.nan)
    for Y in years:
        tr, te = yr < Y, yr == Y
        if te.any(): m = HistGradientBoostingClassifier(learning_rate=lr, max_depth=depth, max_iter=200, random_state=0).fit(Xg[tr], y[tr]); p[te] = clip(m.predict_proba(Xg[te])[:, 1])
    return p
tune = (yr >= 1990) & (yr < 2000); best = None
for lr, d in ((0.03, 2), (0.05, 3), (0.1, 3)):
    pt = gbt_forward(lr, d, range(1990, 2000)); s = ll(pt)[tune].mean(); print(f"   trees lr {lr} depth {d}: 1990-99 log loss {s:.4f}"); best = (s, lr, d) if best is None or s < best[0] else best
P["Boosted trees (ML rival)"] = gbt_forward(best[1], best[2], YEARS); RT["Boosted trees (ML rival)"] = time.time() - t
print(f"   chosen: lr {best[1]}, depth {best[2]}")

# ---- scores
m = ev; first = m & (fidx == 0); g = pd.Series(cfg).astype("category").cat.codes.values
def boot(d, mk, B=3000):
    S = np.bincount(g[mk], d[mk], g.max() + 1); C = np.bincount(g[mk], minlength=g.max() + 1); r = np.random.default_rng(0); out = []
    for _ in range(B): i = r.integers(0, len(S), len(S)); c = C[i].sum(); out.append(S[i].sum() / c if c else 0)
    return np.percentile(out, [2.5, 97.5])
lv = np.digitize(cum, [1, 10, 100])
G = [("all scored launches", m), ("first flights", m & (fidx == 0)), ("flights 2 to 5", m & (fidx >= 1) & (fidx <= 4)), ("flights 6 to 10", m & (fidx >= 5) & (fidx <= 9)), ("flights 11 and later", m & (fidx >= 10)),
     ("provider level 1 (first launch)", m & (lv == 0)), ("provider level 2 (1-9)", m & (lv == 1)), ("provider level 3 (10-99)", m & (lv == 2)), ("provider level 4 (100+)", m & (lv == 3)),
     ("test/demo flights", m & (test == 1)), ("customer flights", m & (test == 0)), ("2000-2012", m & (yr <= 2012)), ("2013-2026", m & (yr >= 2013))]
rows = []; prow = []; H = P["BFRF (engine default)"]
print(f"\nScored 2000-2026: {int(m.sum())} launches, {int(y[m].sum())} failures; first flights {int(first.sum())} ({int(y[first].sum())} failures)")
print(f"{'model':34s}{'log loss':>9s}{'first fl.':>10s}{'BFRF gain over it [95%]':>30s}{'PPC groups in':>15s}{'deciles in':>12s}")
for nm, p in P.items():
    d = ll(p) - ll(H); lo, hi = boot(d, m); df = ll(p) - ll(H); flo, fhi = boot(df, first); ins = 0
    for gn_, mk in G:
        obs = y[mk].sum(); mu = p[mk].sum(); sd = np.sqrt((p[mk] * (1 - p[mk])).sum()); ok = abs(obs - mu) <= 1.96 * sd; ins += ok
        prow.append(dict(model=nm, group=gn_, launches=int(mk.sum()), observed=int(obs), expected=round(mu, 2), lo=round(mu - 1.96 * sd, 2), hi=round(mu + 1.96 * sd, 2), inside=int(ok)))
    dec = pd.qcut(p[m], 10, labels=False, duplicates="drop"); di = 0; nd = int(dec.max()) + 1
    for k in range(nd):
        mk = np.zeros(n, bool); mk[np.where(m)[0][dec == k]] = True; mu = p[mk].sum(); sd = np.sqrt((p[mk] * (1 - p[mk])).sum()); di += abs(y[mk].sum() - mu) <= 1.645 * sd
    gtxt = "-" if nm.startswith("BFRF") else f"{d[m].mean():+.4f} [{lo:+.4f}, {hi:+.4f}]"
    print(f"{nm:34s}{ll(p)[m].mean():9.4f}{ll(p)[first].mean():10.4f}{gtxt:>30s}{f'{ins} of 13':>15s}{f'{di} of {nd}':>12s}")
    rows.append(dict(model=nm, log_loss=round(ll(p)[m].mean(), 4), log_loss_first=round(ll(p)[first].mean(), 4), mean_forecast_first_pct=round(100 * p[first].mean(), 1),
                     bfrf_gain=round(d[m].mean(), 4), bfrf_gain_lo=round(lo, 4), bfrf_gain_hi=round(hi, 4), bfrf_gain_first=round(df[first].mean(), 4), bfrf_gain_first_lo=round(flo, 4), bfrf_gain_first_hi=round(fhi, 4),
                     ppc_groups_inside=ins, deciles_inside=di, deciles=nd))
print("(BFRF gain = rival's log loss minus BFRF's; positive = BFRF better. PPC = posterior predictive check, 13 groups, 95% range; deciles = forecast deciles inside the 90% range.)")
print("Run time: " + ", ".join(f"{k} {v:.0f}s" for k, v in RT.items()))
pd.DataFrame(rows).to_csv(data_path("step8_forecast_rivals.csv"), index=False); pd.DataFrame(prow).to_csv(data_path("step8_ppc_groups.csv"), index=False)
print("wrote output/step8_forecast_rivals.csv, output/step8_ppc_groups.csv")
