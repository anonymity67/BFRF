"""Registry candidate: a 'first flight of this vehicle' flag in the logistic readout.
Why: step8_robustness_checks.py and step3_first_outcome_update.py showed the forecast for a vehicle's first flight is below what happened (2000-2026: 14.4% against 21.9%), and that a stronger update
after the first outcome (smaller K) cannot fix it, because a first flight has no earlier flights to update from.
The flag's weight is learned the same way as every readout weight: refit each year on earlier years only, so no setting is tuned on the scored years.
Win criterion, fixed before the run: adopt the flag only if its gain over the shipped readout (chain + provider experience + test flag) is positive with a lineage-clustered 95% interval
(3000 draws, seed 0) that excludes zero on all scored launches 2000-2026, AND the gain is positive in both halves (2000-2012 and 2013-2026). Otherwise: 'tested, no gain'.
    python system/experiments/step2_first_flight_flag.py            (about 20 seconds)
Sign convention: gain = loss(shipped readout) - loss(readout with the flag); positive means the flag is better. Writes output/step2_first_flight_flag.csv."""
import sys, numpy as np, pandas as pd
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bfrf.paths import data_path
from bfrf.step2_5_engine import level_onehot, fit_logistic, fbin, BINS, A_CURVE, K_FRAIL, DECAY

ROOT = Path(__file__).resolve().parent.parent
h = pd.read_csv(data_path("step1_launch_history.csv"), parse_dates=["t"]).sort_values("t", kind="stable").reset_index(drop=True)
y = h.fail.values.astype(float); cfg = h.rocket_config.values; yr = h.t.dt.year.values; n = len(h); prov = h.provider.fillna("NA").values; test = h.test_demo.fillna(0).values.astype(float)
_RU = ("Soviet Space Program", "Russian Federal Space Agency (ROSCOSMOS)", "Khrunichev", "Russian Space Forces", "Progress Rocket Space Center", "Production Corporation Polyot", "Russian Aerospace Defence Forces", "Strategic Rocket Forces")
prov = np.array(["USSR/Russia lineage" if any(str(p).startswith(k) for k in _RU) else p for p in prov])
nb = len(BINS); bf = np.zeros(nb); bn = np.zeros(nb); gf, gn = 1.0, 20.0; c = {}; lin = {}; q = np.zeros(n); fidx = np.zeros(n, int)
for i in range(n):
    k = c.get(cfg[i], 0) + 1; c[cfg[i]] = k; fidx[i] = k - 1; b = fbin(k)
    pc = (bf[b] + A_CURVE * gf / gn) / (bn[b] + A_CURVE); F, E = lin.get(cfg[i], (0., 0.)); q[i] = np.clip(pc * (F + K_FRAIL) / (E + K_FRAIL), 1e-4, .95); lin[cfg[i]] = (F + y[i], E + pc)
    gf = gf * DECAY + y[i]; gn = gn * DECAY + 1; bf *= DECAY; bn *= DECAY; bf[b] += y[i]; bn[b] += 1
lg = np.log(q / (1 - q)); cum = np.zeros(n); pcount = {}
for i in range(n): cum[i] = pcount.get(prov[i], 0); pcount[prov[i]] = cum[i] + 1
LC = level_onehot(cum); first = (fidx == 0).astype(float)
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
    for _ in range(B): i = r.integers(0, len(S), len(S)); cc = C[i].sum(); out.append(S[i].sum() / cc if cc else 0)
    return np.percentile(out, [2.5, 97.5])
base = forward(np.column_stack([lg, LC, test])); flag = forward(np.column_stack([lg, LC, test, first]))
d = ll(base) - ll(flag); rows = []
print("Gain of adding the first-flight flag to the shipped readout (positive = flag better), lineage-clustered 95% interval")
res = {}
for nm, mk in (("2000-2026, all launches", yr >= 2000), ("   2000-2012", (yr >= 2000) & (yr < 2013)), ("   2013-2026", yr >= 2013), ("2000-2026, first flights only", (yr >= 2000) & (fidx == 0)), ("2000-2026, flight 2 onward", (yr >= 2000) & (fidx >= 1))):
    lo, hi = boot(d, mk); res[nm.strip()] = (d[mk].mean(), lo, hi); print(f"   {nm:32s} {int(mk.sum()):5d} launches: {d[mk].mean():+.4f} [{lo:+.4f}, {hi:+.4f}]")
    rows.append(dict(window=nm.strip(), n=int(mk.sum()), gain=round(d[mk].mean(), 4), lo=round(lo, 4), hi=round(hi, 4)))
print("\nFirst flights: forecast % (shipped readout / with flag) against observed %")
for nm, mk in (("1990-1999", (yr >= 1990) & (yr < 2000)), ("2000-2012", (yr >= 2000) & (yr < 2013)), ("2013-2026", yr >= 2013)):
    mk = mk & (fidx == 0); print(f"   {nm}: {int(mk.sum()):4d} first flights, observed {100 * y[mk].mean():5.1f}%, shipped {100 * base[mk].mean():5.1f}%, with flag {100 * flag[mk].mean():5.1f}%")
    rows.append(dict(window=f"first flights {nm}", n=int(mk.sum()), observed_pct=round(100 * y[mk].mean(), 1), forecast_pct_shipped=round(100 * base[mk].mean(), 1), forecast_pct_flag=round(100 * flag[mk].mean(), 1)))
a = res["2000-2026, all launches"]; halves = res["2000-2012"][0] > 0 and res["2013-2026"][0] > 0
adopt = a[1] > 0 and halves
print("\nDECISION:", "adopt the flag (registry: ON)" if adopt else "do not adopt (registry: tested, no gain)")
rows.append(dict(window="decision", note="adopt" if adopt else "no gain")); pd.DataFrame(rows).to_csv(data_path("step2_first_flight_flag.csv"), index=False); print("wrote output/step2_first_flight_flag.csv")
