"""Fig 6: provider experience as four levels over time (Rosling-style). Descriptive only; Soviet/Russian successors merged into one lineage.
    python system/experiments/step9_fig6_provider_levels.py   -> figures/fig6_provider_levels.png/.pdf"""
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
import sys as _sys; _sys.path.insert(0, str(Path(__file__).resolve().parent.parent)); from bfrf.paths import data_path
root = Path(__file__).resolve().parent.parent
h = pd.read_csv(data_path("step1_launch_history.csv"), parse_dates=["t"]).sort_values("t", kind="stable").reset_index(drop=True)
RU = ("Soviet Space Program","Russian Federal Space Agency (ROSCOSMOS)","Khrunichev","Russian Space Forces","Progress Rocket Space Center","Production Corporation Polyot","Russian Aerospace Defence Forces","Strategic Rocket Forces")
h["prov"] = ["USSR/Russia lineage" if any(str(p).startswith(k) for k in RU) else p for p in h.provider.fillna("NA")]
h["n"] = h.groupby("prov").cumcount(); h["lvl"] = np.digitize(h.n, [1, 10, 100]) + 1
eras = [("before 1980", 0, 1979), ("1980s", 1980, 1989), ("1990s", 1990, 1999), ("2000s", 2000, 2009), ("2010-17", 2010, 2017), ("2018-26", 2018, 2026)]
yr = h.t.dt.year
NAMES = {1: "First launch", 2: "1-9 earlier", 3: "10-99 earlier", 4: "100+ earlier"}
COL = {1: "#86b6ef", 2: "#3987e5", 3: "#1c5cab", 4: "#0d366b"}
SURF, INK, INK2, MUTED, GRID = "#ffffff", "#1a1a1a", "#555555", "#555555", "#e3e3e3"
plt.rcParams.update({"font.family": "Arial" if any(f.name == "Arial" for f in matplotlib.font_manager.fontManager.ttflist) else "Liberation Sans", "pdf.fonttype": 42})
def wilson(k, n, z=1.96):
    if n == 0: return np.nan, np.nan
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; w = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d; return c - w, c + w
cnt = {}; rate = {}
for lab, a, b in eras:
    e = h[(yr >= a) & (yr <= b)]
    for L in (1, 2, 3, 4):
        s = e[e.lvl == L]; cnt[(lab, L)] = s.prov.nunique(); rate[(lab, L)] = (int(s.fail.sum()), len(s))
fig, ax = plt.subplots(1, 2, figsize=(7.16, 2.7), facecolor=SURF)
for a_ in ax:
    a_.set_facecolor(SURF)
    for s in ("top", "right"): a_.spines[s].set_visible(False)
    for s in ("left", "bottom"): a_.spines[s].set_color(MUTED)
    a_.tick_params(colors=INK2, labelsize=7); a_.grid(axis="y", color=GRID, lw=.5); a_.set_axisbelow(True)
x = np.arange(len(eras)); bottom = np.zeros(len(eras))
for L in (1, 2, 3, 4):
    v = np.array([cnt[(lab, L)] for lab, _, _ in eras]); ax[0].bar(x, v, .62, bottom=bottom, color=COL[L], edgecolor=SURF, lw=1, label=NAMES[L])
    for i, vv in enumerate(v):
        if vv >= 4: ax[0].text(x[i], bottom[i] + vv / 2, str(vv), ha="center", va="center", fontsize=6.5, color="#ffffff" if L >= 2 else INK)
    bottom += v
ax[0].set_xticks(x); ax[0].set_xticklabels([e[0] for e in eras]); ax[0].set_ylabel("Providers flying", color=INK, fontsize=7.5)
ax[0].set_title("Providers by experience level", loc="left", fontsize=8.5, color=INK, fontweight="bold")
ax[0].legend(frameon=False, fontsize=6.5, labelcolor=INK2, loc="upper left")
for L in (1, 2, 3, 4):
    ys, lo, hi, xs = [], [], [], []
    for i, (lab, _, _) in enumerate(eras):
        k, n_ = rate[(lab, L)]
        if n_ >= 5: l, u = wilson(k, n_); ys.append(100 * k / n_); lo.append(100 * l); hi.append(100 * u); xs.append(i)
    ys, lo, hi = map(np.array, (ys, lo, hi)); ax[1].plot(xs, ys, color=COL[L], lw=1.4, marker="o", ms=4, mec=SURF, mew=.8, label=NAMES[L])
    ax[1].vlines(xs, lo, hi, color=COL[L], lw=.8, alpha=.5)
    ax[1].text(xs[-1] + .12, ys[-1], f"{ys[-1]:.0f}%", color=INK2, fontsize=6.5, va="center")
ax[1].set_xticks(x); ax[1].set_xticklabels([e[0] for e in eras]); ax[1].set_xlim(-.3, len(eras) - .1); ax[1].set_ylim(0, 80)
ax[1].set_ylabel("Launches that failed (%)", color=INK, fontsize=7.5)
ax[1].set_title("Failure rate by experience level", loc="left", fontsize=8.5, color=INK, fontweight="bold")
# footnote removed: the paper caption explains levels, Wilson intervals (5+ launches) and the merged Soviet/Russian lineage
fig.tight_layout(); out = data_path("step9_figures"); out.mkdir(exist_ok=True)
fig.savefig(out / "fig6_provider_levels.png", dpi=300, facecolor=SURF, bbox_inches="tight"); fig.savefig(out / "fig6_provider_levels.pdf", facecolor=SURF, bbox_inches="tight")
print({k: v for k, v in cnt.items() if k[0] == "2018-26"}); print({k: v for k, v in rate.items() if k[1] == 1})
