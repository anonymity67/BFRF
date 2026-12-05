"""Does the stage profile (where in the flight failures happen) earn its place? Forward-in-time test on the five episodes.
For every failure from 2000 on whose episode is recorded (as one episode or a set of episodes), the score is log P(recorded set) under a profile fitted ONLY on earlier failures.
Gains are mean log-score differences (positive = the first profile is better); intervals resample whole vehicle lineages (3000 draws).
  pooled vs uniform | per-lineage vs pooled (light and heavy shrinkage) | per-provider-level vs pooled (light and heavy shrinkage)
    python system/experiments/step5_stage_profile_tests.py"""
import sys, numpy as np, pandas as pd; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bfrf.paths import data_path
from bfrf import EPISODES, fold
from bfrf.step2_5_engine import em_profile, K, IDX, DATA
from bfrf.step6_checks import SUCCESSORS, level_of
h = pd.read_csv(data_path("step1_launch_history.csv"), parse_dates=["t"]).sort_values("t", kind="stable").reset_index(drop=True)
prov = np.array(["USSR/Russia lineage" if any(str(p).startswith(k) for k in SUCCESSORS) else p for p in h.provider.fillna("NA")])
h["level"] = [level_of(n) for n in pd.Series(prov).groupby(prov).cumcount().values]
f = h[(h.fail == 1) & h.episodes.notna()].copy(); f["set"] = [fold(s) for s in f.episodes]; loc = f[f.set.map(len) < K].sort_values("t").reset_index(drop=True); yr = loc.t.dt.year.values
def prof(sets, prior=None, s=10.0):
    if not len(sets): return prior
    return em_profile(sets, alpha=(None if prior is None else s * prior))
def score(p, st): return float(np.log(p[[IDX[e] for e in st]].sum()))
def forward(kind, S=None):
    out = []; cl = []
    for Y in range(2000, 2027):
        tr = loc[yr < Y]; te = np.where(yr == Y)[0]
        if not len(te) or len(tr) < 5: continue
        pool = em_profile(list(tr.set))
        for i in te:
            r = loc.iloc[i]
            if kind == "uniform": out.append(score(pool, r.set) - np.log(len(r.set) / K))
            elif kind == "lineage": sub = list(tr[tr.rocket_config == r.rocket_config].set); out.append(score(prof(sub, pool, S) if sub else pool, r.set) - score(pool, r.set))
            elif kind == "level": sub = list(tr[tr.level == r.level].set); out.append(score(prof(sub, pool, S) if sub else pool, r.set) - score(pool, r.set))
            cl.append(r.rocket_config)
    return np.array(out), np.array(cl)
def boot(d, cl, B=3000):
    u = list(dict.fromkeys(cl)); sm = {k: d[cl == k].sum() for k in u}; ct = {k: (cl == k).sum() for k in u}; r = np.random.default_rng(2); b = []
    for _ in range(B): k = [u[j] for j in r.integers(0, len(u), len(u))]; b.append(sum(sm[x] for x in k) / sum(ct[x] for x in k))
    return np.percentile(b, [2.5, 97.5])
print(f"located failures {len(loc)}; scored 2000+: {int((yr >= 2000).sum())}")
rows = []
for name, kind, S in (("pooled profile vs uniform", "uniform", None), ("per-lineage profile vs pooled, light shrinkage (10)", "lineage", 10.0), ("per-lineage profile vs pooled, heavy shrinkage (100)", "lineage", 100.0),
                      ("per-provider-level profile vs pooled, light shrinkage (10)", "level", 10.0), ("per-provider-level profile vs pooled, heavy shrinkage (30)", "level", 30.0)):
    d, cl = forward(kind, S); lo, hi = boot(d, cl); print(f"  {name:62s} n={len(d)} gain {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]"); rows.append(dict(test=name, n=len(d), gain=round(d.mean(), 4), lo=round(lo, 4), hi=round(hi, 4)))
pd.DataFrame(rows).to_csv(data_path("step5_stage_profile_tests.csv"), index=False)
