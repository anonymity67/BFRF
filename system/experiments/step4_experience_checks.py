"""Two checks on BFRF's provider-experience claim.  python system/experiments/step4_experience_checks.py  ->  output/step4_experience_checks.csv  (under a minute)
Same forward test as everywhere else (each year's forecasts use only earlier launches; scored 2000-2026; intervals resample whole vehicle lineages, 3000 draws). Provider names as the engine uses them.
1. Practice-style rivals. How current practice treats experience, fitted here on the same data:
   FAA-style        flight-number table + a yes/no 'experienced developer' flag that applies only to a vehicle's first two flights (FAA 2005 guide adjusts flights 1-2 for operator experience)
   NASA-style       flight-number table that stops changing after flight 10 + a yes/no flag 'provider has 5 or more earlier successes' (Cross & Vesely 2018: experienced developer = 5+ successes; maturity credit up to 10 flights)
   BFRF             chain (flight-number curve x lineage factor) + graduated provider experience (four levels) + test/demo flag (engine default)
   Experienced developer = provider with 5 or more earlier successful launches.
2. Without SpaceX. Is the experience effect a SpaceX effect? Remove every SpaceX launch, rebuild everything, and compare (a) the gain from adding graduated provider experience and (b) the fitted odds change per step of experience."""
import sys, numpy as np, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT))
from bfrf.paths import data_path
from bfrf.step2_5_engine import level_onehot, fit_logistic, fbin, BINS, A_CURVE, K_FRAIL
H0 = pd.read_csv(data_path("step1_launch_history.csv"), parse_dates=["t"]).sort_values("t", kind="stable").reset_index(drop=True)
sig = lambda z: 1 / (1 + np.exp(-z)); clip = lambda p: np.clip(p, 1e-4, .95); logit = lambda p: np.log(p / (1 - p))
rows = []
def add(check, item, value, lo=np.nan, hi=np.nan, note=""): rows.append(dict(check=check, item=item, value=round(float(value), 4), lo=round(float(lo), 4), hi=round(float(hi), 4), note=note))

def build(h):
    y = h.fail.values.astype(float); cfg = h.rocket_config.values; yr = h.t.dt.year.values; n = len(h); prov = h.provider.fillna("NA").values; test = h.test_demo.fillna(0).astype(int).values.astype(float)
    cum = np.zeros(n); succ = np.zeros(n); pc_, ps_ = {}, {}
    for i in range(n): cum[i] = pc_.get(prov[i], 0); succ[i] = ps_.get(prov[i], 0); pc_[prov[i]] = cum[i] + 1; ps_[prov[i]] = succ[i] + (1 - y[i])
    nb = len(BINS); bf = np.zeros(nb); bn = np.zeros(nb); gf, gn = 1.0, 20.0; cnt = {}; lin = {}; q = np.zeros(n); pcv = np.zeros(n); fidx = np.zeros(n, int)
    CB = [1, 2, 3, 4, 5, 8, 10, 10**9]; cbf = np.zeros(len(CB)); cbn = np.zeros(len(CB)); pcap = np.zeros(n)
    for i in range(n):
        c = cfg[i]; k = cnt.get(c, 0) + 1; cnt[c] = k; fidx[i] = k - 1; b = fbin(k); cb = next(j for j, v in enumerate(CB) if k <= v)
        pc = (bf[b] + A_CURVE * gf / gn) / (bn[b] + A_CURVE); F, E = lin.get(c, (0., 0.)); q[i] = clip(pc * (F + K_FRAIL) / (E + K_FRAIL)); pcv[i] = pc
        pcap[i] = (cbf[cb] + A_CURVE * gf / gn) / (cbn[cb] + A_CURVE)
        lin[c] = (F + y[i], E + pc); gf += y[i]; gn += 1; bf[b] += y[i]; bn[b] += 1; cbf[cb] += y[i]; cbn[cb] += 1
    return dict(y=y, cfg=cfg, yr=yr, n=n, test=test, cum=cum, succ=succ, q=q, pcv=pcv, pcap=pcap, fidx=fidx)
def forward(d, X):
    p = np.full(d["n"], np.nan)
    for Y in range(1990, 2027):
        tr, te = d["yr"] < Y, d["yr"] == Y
        if te.any(): w = fit_logistic(X[tr], d["y"][tr]); p[te] = clip(sig(w[0] + X[te] @ w[1:]))
    return p
def ll(d, p): y = d["y"]; return -(y * np.log(p) + (1 - y) * np.log(1 - p))
def boot(d, v, mk, B=3000):
    g = pd.Series(d["cfg"]).astype("category").cat.codes.values; S = np.bincount(g[mk], v[mk], g.max() + 1); C = np.bincount(g[mk], minlength=g.max() + 1); r = np.random.default_rng(0); out = []
    for _ in range(B): i = r.integers(0, len(S), len(S)); c = C[i].sum(); out.append(S[i].sum() / c if c else 0)
    return np.percentile(out, [2.5, 97.5])

# ---- 1. practice-style rivals
d = build(H0); m = d["yr"] >= 2000; first = m & (d["fidx"] == 0); exp_ = (d["succ"] >= 5).astype(float)
X_faa = np.column_stack([logit(clip(d["pcv"])), exp_ * (d["fidx"] <= 1)]); X_nasa = np.column_stack([logit(clip(d["pcap"])), exp_])
X_bfrf = np.column_stack([logit(d["q"]), level_onehot(d["cum"]), d["test"]])
P = {"FAA-style: table + yes/no experience on flights 1-2": forward(d, X_faa), "NASA-style: table capped at flight 10 + yes/no experience (5+ successes)": forward(d, X_nasa), "BFRF (engine default)": forward(d, X_bfrf)}
H = P["BFRF (engine default)"]
print(f"1. Practice-style rivals, scored 2000-2026 ({int(m.sum())} launches; {int(first.sum())} first flights). BFRF gain = rival's log loss minus BFRF's (positive = BFRF better)")
for nm, p in P.items():
    dv = ll(d, p) - ll(d, H); lo, hi = boot(d, dv, m); flo, fhi = boot(d, dv, first)
    txt = "" if nm.startswith("BFRF") else f"   BFRF gain all {dv[m].mean():+.4f} [{lo:+.4f}, {hi:+.4f}]   first flights {dv[first].mean():+.4f} [{flo:+.4f}, {fhi:+.4f}]"
    print(f"   {nm:72s} log loss {ll(d, p)[m].mean():.4f}  first {ll(d, p)[first].mean():.4f}{txt}")
    add("practice_rivals", nm, ll(d, p)[m].mean(), note=f"first-flight log loss {ll(d, p)[first].mean():.4f}")
    if not nm.startswith("BFRF"): add("practice_rivals_bfrf_gain", nm, dv[m].mean(), lo, hi, "all 2000+ launches; positive = BFRF better"); add("practice_rivals_bfrf_gain_first", nm, dv[first].mean(), flo, fhi, "first flights; positive = BFRF better")

# ---- 2. with and without SpaceX
print("\n2. Is the experience effect a SpaceX effect? Gain from adding graduated provider experience (chain + test flag  ->  + four provider-experience levels), and fitted odds against a first-launch provider")
for tag, h in (("all providers", H0), ("SpaceX removed", H0[~H0.provider.fillna("").str.contains("SpaceX")].reset_index(drop=True))):
    d = build(h); m = d["yr"] >= 2000; first = m & (d["fidx"] == 0)
    Xa = np.column_stack([logit(d["q"]), d["test"]]); Xb = np.column_stack([logit(d["q"]), level_onehot(d["cum"]), d["test"]])
    pa, pb = forward(d, Xa), forward(d, Xb); dv = ll(d, pa) - ll(d, pb); lo, hi = boot(d, dv, m); flo, fhi = boot(d, dv, first)
    w = fit_logistic(Xb, d["y"]); o = np.exp(w[2:5])
    print(f"   {tag:15s} launches {d['n']}, scored {int(m.sum())}: gain all {dv[m].mean():+.4f} [{lo:+.4f}, {hi:+.4f}], first flights {dv[first].mean():+.4f} [{flo:+.4f}, {fhi:+.4f}];  odds against a first-launch provider: x{o[0]:.2f} (1-9), x{o[1]:.2f} (10-99), x{o[2]:.2f} (100+)")
    add("spacex_check_gain_all", tag, dv[m].mean(), lo, hi, "gain from adding provider experience, all 2000+ launches"); add("spacex_check_gain_first", tag, dv[first].mean(), flo, fhi, "gain on first flights")
    for k, lab in enumerate(("1-9", "10-99", "100+")): add("spacex_check_odds", f"{tag} / {lab} earlier launches", o[k], note="odds ratio against a first-launch provider; final fit on all launches")
pd.DataFrame(rows).to_csv(data_path("step4_experience_checks.csv"), index=False); print("\nwrote output/step4_experience_checks.csv")
