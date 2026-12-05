"""Where in the flight do failures happen, and does that depend on the provider's experience level?  (five episodes E1-E5)
Failures whose episode is only known to lie in a SET of episodes are handled by the same EM step the engine uses, so nothing is dropped or guessed; failures with no recorded episode are left out of the profile and counted.
Per level: share of failures per episode with a 95% interval (resampling whole vehicle lineages, 1000 draws), alone and shrunk toward the all-level profile (prior strength S = 10 pseudo-failures).
Also: how many failures at each level have a recorded episode, and a permutation test of whether the profile differs across levels (single-episode failures only; all years and 2000+).
    python system/experiments/step5_episode_spread.py"""
import sys, numpy as np, pandas as pd; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bfrf.paths import data_path
from bfrf import EPISODES, EPISODE_NAMES, fold
from bfrf.step2_5_engine import em_profile, K, IDX, DATA
from bfrf.step6_checks import SUCCESSORS, level_of
S = 10.0; B = 1000; LV = ["Level 1 (first launch)", "Level 2 (1-9)", "Level 3 (10-99)", "Level 4 (100+)"]
h = pd.read_csv(data_path("step1_launch_history.csv"), parse_dates=["t"]).sort_values("t", kind="stable").reset_index(drop=True)
prov = np.array(["USSR/Russia lineage" if any(str(p).startswith(k) for k in SUCCESSORS) else p for p in h.provider.fillna("NA")])
h["level"] = [level_of(n) for n in pd.Series(prov).groupby(prov).cumcount().values]
f = h[h.fail == 1].copy(); f["set"] = [fold(s) if isinstance(s, str) else tuple(EPISODES) for s in f.episodes]; f["located"] = f.set.map(len) < K
print(f"failures {len(f)}; with a recorded episode {int(f.located.sum())} ({100*f.located.mean():.0f}%)")
t = f.groupby("level").agg(failures=("fail", "size"), located=("located", "sum")); t["located_pct"] = (100 * t.located / t.failures).round(0); t.index = LV; print(t.to_string())
f["era"] = np.where(f.t.dt.year >= 2000, "2000+", "before 2000"); print(f.groupby("era").agg(failures=("fail", "size"), located=("located", "sum")).assign(pct=lambda d: (100 * d.located / d.failures).round(0)).to_string())
def prof(sets, prior=None, s=S):
    if not len(sets): return prior if prior is not None else np.full(K, 1 / K)
    return em_profile(sets, alpha=(None if prior is None else s * prior))
loc = f[f.located]; pooled = prof(list(loc.set)); print("\nAll levels pooled:", dict(zip(EPISODES, pooled.round(3))), f"(n={len(loc)})")
cfgs = list(h.rocket_config.unique()); by_cfg = {c: g for c, g in loc.groupby("rocket_config")}; rng = np.random.default_rng(0)
est = {l: (prof(list(loc[loc.level == l].set)), prof(list(loc[loc.level == l].set), prior=pooled)) for l in range(4)}; boot = {l: ([], []) for l in range(4)}
for b in range(B):
    pick = rng.integers(0, len(cfgs), len(cfgs)); d = pd.concat([by_cfg[cfgs[i]] for i in pick if cfgs[i] in by_cfg]); bp = prof(list(d.set))
    for l in range(4): sl = list(d[d.level == l].set); boot[l][0].append(prof(sl)); boot[l][1].append(prof(sl, prior=bp))
rows = []; print("\nShare of failures by episode (point [95% interval]); 'alone' = that level only, 'pooled' = shrunk toward the all-level profile")
for l in range(4):
    n = int((loc.level == l).sum())
    for mode, k in (("alone", 0), ("pooled", 1)):
        pt = est[l][k]; lo = np.percentile(boot[l][k], 2.5, 0); hi = np.percentile(boot[l][k], 97.5, 0)
        print(f"  {LV[l]:24s} n={n:3d} {mode:6s} " + " | ".join(f"{EPISODES[j]} {100*pt[j]:3.0f}% [{100*lo[j]:.0f},{100*hi[j]:.0f}]" for j in range(K)))
        rows.append(dict(level=LV[l], located_failures=n, mode=mode, **{EPISODES[j]: round(pt[j], 4) for j in range(K)}, **{f"{EPISODES[j]}_lo": round(lo[j], 4) for j in range(K)}, **{f"{EPISODES[j]}_hi": round(hi[j], 4) for j in range(K)}))
def chi(lv, g):
    tab = np.zeros((4, K)); np.add.at(tab, (lv, g), 1); ex = tab.sum(1, keepdims=True) * tab.sum(0, keepdims=True) / tab.sum(); m = ex > 0; return (((tab - ex) ** 2)[m] / ex[m]).sum()
for label, d in (("all years", loc), ("2000+", loc[loc.t.dt.year >= 2000])):
    one = d[d.set.map(len) == 1]; lv = one.level.values; g = np.array([IDX[s[0]] for s in one.set]); obs = chi(lv, g); pr = np.random.default_rng(1); p = np.mean([chi(pr.permutation(lv), g) >= obs for _ in range(10000)])
    print(f"\nPermutation test, profile differs across levels? {label}: single-episode failures n={len(one)}, chi-square {obs:.1f}, p = {p:.4f}")
    print(pd.crosstab(one.level.map(dict(enumerate(LV))), one.set.map(lambda s: s[0])).to_string())
pd.DataFrame(rows).to_csv(data_path("step5_episode_spread.csv"), index=False)
