"""Supporting layer for the episode statistics: how firm is "which episode carries the most failures / the most lost effort"?
Four checks on the failures that record their episode (the located ones). Nothing here is a headline claim; it says how far the episode table can be trusted.
  1. Rank stability: resample whole vehicle lineages (1000 draws) and count how often each episode ranks first, by share of failures and by share of expected effort lost.
     Also with the effort-if-fail weights shaken (each multiplied by a random factor, spread 0.3 on the log scale), because that pattern is a default, not data.
  2. Era split: the same profile before 2000 and from 2000 on.
  3. Located versus unlocated: do the failures with a recorded episode look like the ones without (era, provider level, test flights)? And does re-weighting the 2000+ located failures so each decade counts at its full size move the profile?
  4. Coverage by decade, so the reader sees where the table rests.
    python system/experiments/step5_episode_support.py   ->  output/step5_episode_support.csv"""
import sys, numpy as np, pandas as pd; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bfrf.paths import data_path
from bfrf import EPISODES, fold
from bfrf.step2_5_engine import Engine, em_profile, K, IDX, DATA
from bfrf.step6_checks import SUCCESSORS, level_of
B = 1000; SD_W = 0.3
h = pd.read_csv(data_path("step1_launch_history.csv"), parse_dates=["t"]).sort_values("t", kind="stable").reset_index(drop=True)
prov = np.array(["USSR/Russia lineage" if any(str(p).startswith(k) for k in SUCCESSORS) else p for p in h.provider.fillna("NA")])
h["level"] = [level_of(n) for n in pd.Series(prov).groupby(prov).cumcount().values]
f = h[h.fail == 1].copy(); f["set"] = [fold(s) if isinstance(s, str) else tuple(EPISODES) for s in f.episodes]; f["located"] = f.set.map(len) < K
f["decade"] = (f.t.dt.year // 10) * 10; loc = f[f.located]
e = Engine(); w = np.asarray(e.w, float); rows = []
def add(check, item, value, lo=np.nan, hi=np.nan, note=""): rows.append(dict(check=check, item=item, value=round(float(value), 4), lo=round(float(lo), 4), hi=round(float(hi), 4), note=note))
def effort_share(pi, ww): x = pi * ww; return x / x.sum()
def wem(sets, wt, iters=200):
    """Same step as em_profile with a weight per failure (alpha 0.5 as in the engine)."""
    M = np.zeros((len(sets), K))
    for i, s in enumerate(sets):
        for ep in s: M[i, IDX[ep]] = 1
    th = np.full(K, 1 / K); a = np.full(K, 0.5)
    for _ in range(iters):
        R = M * th; R /= R.sum(1, keepdims=True); new = ((R * wt[:, None]).sum(0) + a) / (wt.sum() + a.sum())
        if np.abs(new - th).max() < 1e-10: th = new; break
        th = new
    return th
# The engine's headline profile uses the located failures of the last 15 years (the window); the all-years profile is shown beside it.
cut = f.t.max() - pd.DateOffset(years=15); SAMPLES = (("last 15 years (engine profile)", loc[loc.t >= cut]), ("all years", loc))
pooled = em_profile(list(SAMPLES[0][1].set)); assert np.allclose(pooled, e.pi / e.pi.sum(), atol=1e-6)
cfgs = list(h.rocket_config.unique()); print(f"Located failures: {len(loc)} of {len(f)} in all, {len(SAMPLES[0][1])} in the last 15 years.")
def effort_stats(tag, d):
    p0 = em_profile(list(d.set)); es0 = effort_share(p0, w); by = {c: g for c, g in d.groupby("rocket_config")}; rng = np.random.default_rng(0); S_ = []; E_ = []; E_w = []
    for b in range(B):
        pick = rng.integers(0, len(cfgs), len(cfgs)); x = pd.concat([by[cfgs[i]] for i in pick if cfgs[i] in by]); p = em_profile(list(x.set))
        S_.append(p); E_.append(effort_share(p, w)); E_w.append(effort_share(p, w * np.exp(rng.normal(0, SD_W, K))))
    S_, E_, E_w = map(np.array, (S_, E_, E_w))
    print(f"\n1. [{tag}, n={len(d)}] pooled share of failures: " + " ".join(f"{EPISODES[j]} {100*p0[j]:.1f}%" for j in range(K)))
    print("   share of expected effort lost:      " + " ".join(f"{EPISODES[j]} {100*es0[j]:.1f}%" for j in range(K)))
    print("   How often each episode ranks first (lineage resampling, 1000 draws)")
    print(f"   {'':34s}" + "".join(f"{x:>7s}" for x in EPISODES))
    for lab, a in (("by share of failures", S_), ("by share of effort lost", E_), ("by effort lost, weights shaken", E_w)):
        t = np.bincount(a.argmax(1), minlength=K) / len(a); print(f"   {lab:34s}" + "".join(f"{100*x:6.0f}%" for x in t))
        for j in range(K): add("rank_first", f"{tag} / {lab} / {EPISODES[j]}", t[j], note="share of resamples in which this episode ranks first")
    for j in range(K):
        print(f"   {EPISODES[j]}: failures {100*p0[j]:4.1f}% [{100*np.percentile(S_[:, j], 2.5):.1f}, {100*np.percentile(S_[:, j], 97.5):.1f}]   effort lost {100*es0[j]:4.1f}% [{100*np.percentile(E_[:, j], 2.5):.1f}, {100*np.percentile(E_[:, j], 97.5):.1f}]")
        add("share_failures", f"{tag} / {EPISODES[j]}", p0[j], np.percentile(S_[:, j], 2.5), np.percentile(S_[:, j], 97.5)); add("share_effort_lost", f"{tag} / {EPISODES[j]}", es0[j], np.percentile(E_[:, j], 2.5), np.percentile(E_[:, j], 97.5))
    gap = S_[:, 3] - np.delete(S_, 3, 1).max(1); add("e4_lead", f"{tag} / E4 share minus best other episode", np.median(gap), np.percentile(gap, 2.5), np.percentile(gap, 97.5), "median and 95% interval; positive = E4 ahead")
    print(f"   E4 lead over the next episode, share of failures: median {100*np.median(gap):.1f} points [{100*np.percentile(gap, 2.5):.1f}, {100*np.percentile(gap, 97.5):.1f}]")
for tag, d in SAMPLES: effort_stats(tag, d)
es0 = effort_share(pooled, w)

# 2. era split
print("\n2. Profile by era (located failures)")
for lab, d in (("before 2000", loc[loc.t.dt.year < 2000]), ("2000+", loc[loc.t.dt.year >= 2000])):
    p = em_profile(list(d.set)); es = effort_share(p, w)
    print(f"   {lab:12s} n={len(d):3d} share " + " ".join(f"{EPISODES[j]} {100*p[j]:3.0f}%" for j in range(K)) + " | effort lost " + " ".join(f"{EPISODES[j]} {100*es[j]:3.0f}%" for j in range(K)))
    for j in range(K): add("era_share_failures", f"{lab} / {EPISODES[j]}", p[j], note=f"n={len(d)} located failures"); add("era_share_effort_lost", f"{lab} / {EPISODES[j]}", es[j], note=f"n={len(d)}")

# 3. located vs unlocated
print("\n3. Located versus unlocated failures")
f["era"] = np.where(f.t.dt.year >= 2000, "2000+", "before 2000")
def perm(lab, grp):
    tab = pd.crosstab(grp, lab).values.astype(float); ex = tab.sum(1, keepdims=True) * tab.sum(0, keepdims=True) / tab.sum(); obs = (((tab - ex) ** 2)[ex > 0] / ex[ex > 0]).sum()
    r = np.random.default_rng(2); g = pd.factorize(grp)[0]; l = lab.astype(int); c = 0
    for _ in range(5000):
        t2 = np.zeros((g.max() + 1, 2)); np.add.at(t2, (g, r.permutation(l)), 1); e2 = t2.sum(1, keepdims=True) * t2.sum(0, keepdims=True) / t2.sum(); c += (((t2 - e2) ** 2)[e2 > 0] / e2[e2 > 0]).sum() >= obs
    return c / 5000
LVN = {0: "1 first launch", 1: "2 (1-9)", 2: "3 (10-99)", 3: "4 (100+)"}; f["level_name"] = f.level.map(LVN); f["test"] = f.test_demo.fillna(0).astype(int)
for lab, col, ff in (("era", f.era, f), ("provider level, all years", f.level_name, f), ("provider level, 2000+ only", f.level_name, f[f.t.dt.year >= 2000]), ("test/demo flight, all years", f.test, f), ("test/demo flight, 2000+ only", f.test, f[f.t.dt.year >= 2000])):
    col = col.loc[ff.index]; t = pd.crosstab(col, ff.located); t.columns = ["not located", "located"]; t["located %"] = (100 * t["located"] / t[["not located", "located"]].sum(axis=1)).round(0); p = perm(ff.located.values, col.values)
    print(f"   by {lab} (permutation p = {p:.4f}):"); print("   " + t.to_string().replace("\n", "\n   "))
    add("located_vs_unlocated", f"{lab}: permutation p", p, note="chance of a difference this large if location were unrelated to this variable")
# within the modern era, where coverage is high, does anything differ?
m = f[f.t.dt.year >= 2000]; print(f"   2000+ only: located {int(m.located.sum())} of {len(m)} ({100*m.located.mean():.0f}%)"); add("coverage", "2000+ located share", m.located.mean(), note=f"{int(m.located.sum())} of {len(m)}")
# re-weight located failures of 2000+ by decade, so each stands for all failures of its decade (before 2000 the table rests on 14 failures and is not reweighted)
m2 = f[f.t.dt.year >= 2000]; cov = m2.groupby("decade").located.mean(); l2 = m2[m2.located]; wt = (1 / l2.decade.map(cov)).values
p2 = em_profile(list(l2.set)); pw = wem(list(l2.set), wt); es2 = effort_share(p2, w); esw = effort_share(pw, w)
print("\n   2000+ located failures, plain versus re-weighted by decade (weights " + ", ".join(f"{int(k)}s {1/v:.2f}" for k, v in cov.items()) + ")")
print("   share of failures " + " ".join(f"{EPISODES[j]} {100*pw[j]:.1f}% (plain {100*p2[j]:.1f}%)" for j in range(K)))
print("   effort lost       " + " ".join(f"{EPISODES[j]} {100*esw[j]:.1f}% (plain {100*es2[j]:.1f}%)" for j in range(K)))
for j in range(K): add("reweighted_2000plus_share_failures", EPISODES[j], pw[j], note=f"plain 2000+ {p2[j]:.4f}"); add("reweighted_2000plus_share_effort_lost", EPISODES[j], esw[j], note=f"plain 2000+ {es2[j]:.4f}")

# 4. coverage by decade
print("\n4. Coverage by decade")
cv = f.groupby("decade").agg(failures=("fail", "size"), located=("located", "sum")); cv["located %"] = (100 * cv.located / cv.failures).round(0); print("   " + cv.to_string().replace("\n", "\n   "))
for d_, r in cv.iterrows(): add("coverage_by_decade", f"{int(d_)}s", r["located %"] / 100, note=f"{int(r.located)} of {int(r.failures)}")
pd.DataFrame(rows).to_csv(data_path("step5_episode_support.csv"), index=False); print("\nwrote", data_path("step5_episode_support.csv"))
