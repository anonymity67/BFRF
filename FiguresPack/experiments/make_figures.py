"""Paper figures 1-5 and 7-10 (PNG 300 dpi + vector PDF), drawn only from the CSV files in data/. Nothing is typed in by hand except colours and labels.
The CSVs are written by the BFRF experiment scripts into BFRF/output (see README.txt for figure -> csv -> script).
    python experiments/make_figures.py          -> figures/fig1 ... fig10 (except fig0 and fig6) (+ .pdf)
Fig 0 (framework) is drawn from experiments/fig0_framework.mmd with Mermaid; Fig 6 by BFRF/system/experiments/step9_fig6_provider_levels.py.
Style: short titles, no footnotes; the paper's captions carry the details. Log loss: lower is better. Gain: higher is better."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon, FancyArrowPatch
from matplotlib.transforms import Affine2D
from scipy.interpolate import PchipInterpolator
import textwrap
from matplotlib.colors import LinearSegmentedColormap
from matplotlib import font_manager as fm
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; D = ROOT / "data"; OUT = ROOT / "figures"; OUT.mkdir(exist_ok=True)

INK, INK2, GRID = "#1a1a1a", "#555555", "#e3e3e3"; BLUE, ORANGE, GRAY, LBLUE = "#2563a8", "#d9622b", "#9a9a9a", "#d6e4f5"
fam = next((f for f in ("Arial", "Liberation Sans", "DejaVu Sans") if any(f == x.name for x in fm.fontManager.ttflist)), "DejaVu Sans")
plt.rcParams.update({"font.family": fam, "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.7, "pdf.fonttype": 42, "savefig.facecolor": "white", "figure.facecolor": "white",
                     "axes.titlesize": 8.5, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.labelsize": 7.5})
def save(fig, name): fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight"); fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight"); plt.close(fig); print("wrote", name)
def xgrid(a): a.xaxis.grid(True, color=GRID, lw=.5); a.set_axisbelow(True)
def ygrid(a): a.yaxis.grid(True, color=GRID, lw=.5); a.set_axisbelow(True)

# ---------------- Fig 1: episodes  (data/step5_episode_profile.csv <- step5_episode_profile.py); panel (a) is a generic, not-to-scale drawing coloured by the data
ep = pd.read_csv(D / "step5_episode_profile.csv"); pi = ep.share_of_failures.to_numpy(); w = ep.effort_if_fail.to_numpy(); EPI = list(ep.episode); ENAME = dict(zip(ep.episode, ep.name))
def mix(t, a=(0xd6, 0xe4, 0xf5), b=(0x1d, 0x4f, 0x91)): return tuple((np.array(a) + t * (np.array(b) - np.array(a))) / 255)
def rocket(ax, x, y, ang=0.0, s=1.0, stages=2, flame=False, z=6):
    T = Affine2D().scale(s).rotate_deg(ang).translate(x, y) + ax.transData
    def add(poly, fc, ec=INK, lw=0.6): ax.add_patch(Polygon(poly, closed=True, fc=fc, ec=ec, lw=lw, transform=T, zorder=z))
    if flame: add([(-.07, 0), (.07, 0), (0, -.38)], ORANGE, ORANGE, .3)
    add([(-.11, 0), (.11, 0), (.11, .72), (-.11, .72)], "#f4f3ef")
    if stages == 2: ax.plot([-.11, .11], [.36, .36], color=INK, lw=.6, transform=T, zorder=z + .1)
    add([(-.11, .72), (.11, .72), (0, 1.0)], "#c9c8c1")
    add([(-.11, 0), (-.25, -.08), (-.11, .2)], "#c9c8c1"); add([(.11, 0), (.25, -.08), (.11, .2)], "#c9c8c1")
def satellite(ax, x, y, s=1.0, z=6):
    T = Affine2D().scale(s).translate(x, y) + ax.transData
    for dx in (-.34, .16): ax.add_patch(Rectangle((dx, -.07), .18, .14, fc=BLUE, ec=INK, lw=.5, transform=T, zorder=z))
    ax.add_patch(Rectangle((-.16, -.1), .32, .2, fc="#f4f3ef", ec=INK, lw=.6, transform=T, zorder=z + .1))
fig = plt.figure(figsize=(7.16, 5.6)); gs = fig.add_gridspec(2, 2, height_ratios=[2.2, 1], hspace=0.16, wspace=0.28)
ax = fig.add_subplot(gs[0, :]); ax.set_xlim(0, 104); ax.set_ylim(-12, 50); ax.set_aspect("equal"); ax.axis("off")
ax.set_title("(a) One launch, five episodes", loc="left")
xs = [8, 16, 34, 42, 70, 83, 100]; ys = [3.0, 10.5, 23, 28.5, 38, 41, 41.8]; path = PchipInterpolator(xs, ys)
ax.add_patch(Rectangle((0, -1.2), 104, 3.2, fc="#eeeeee", ec="none", zorder=1)); ax.plot([0, 104], [2, 2], color=INK2, lw=.8, zorder=2)
ax.add_patch(Rectangle((3.1, 2), 4.6, .9, fc="#bdbdbd", ec=INK, lw=.5, zorder=3)); ax.plot([2.6, 2.6], [2, 9], color=INK2, lw=1.2, zorder=3)
ax.plot([78, 104], [41.8, 41.8], color=INK2, lw=.7, ls=(0, (4, 3)), zorder=2); ax.text(103.5, 44.2, "orbit", ha="right", fontsize=7, color=INK2, style="italic")
seg = [(5.2, 16), (16, 34), (34, 42), (42, 70), (70, 100)]; mids = [(a + b) / 2 for a, b in seg]; mx = pi.max()
for k, (a, b) in enumerate(seg):
    c = mix(pi[k] / mx); t = np.linspace(max(a, 8) if k == 0 else a, b, 40); ax.plot(t, path(t), color=c, lw=7.5, solid_capstyle="butt", zorder=4)
    if k == 0: ax.plot([5.5, 5.5], [2.1, 3.0], color=c, lw=8, solid_capstyle="butt", zorder=4)
rocket(ax, 5.5, 2.4, 0, 9.5)
for k, xa in ((2, 25), (4, 56)):
    ang = np.degrees(np.arctan2(path(xa + .5) - path(xa - .5), 1.0)) - 90; rocket(ax, xa, path(xa), ang, 6.5 if k == 2 else 6.0, stages=2 if k == 2 else 1, flame=True)
ax.add_patch(Polygon([(34.6, 24.2), (36.4, 24.8), (35.6, 20.2), (33.8, 19.8)], fc="#f4f3ef", ec=INK, lw=.6, zorder=6))
ax.add_patch(FancyArrowPatch((36, 20.5), (38.2, 12.5), arrowstyle="-|>", mutation_scale=7, lw=.8, color=INK2, ls=(0, (3, 2)), zorder=5)); ax.text(39, 14.5, "first stage\nfalls away", fontsize=6.6, color=INK2, va="center")
satellite(ax, 93.5, 45.2, 5.2); ax.text(93.5, 48.2, "payload released", ha="center", fontsize=6.8, color=INK2)
for k, (e, m) in enumerate(zip(EPI, mids)):
    yb = [-3.4, -8.6][k % 2]; yp = float(path(min(max(m, 8), 100)))
    ax.plot([m, m], [yb + 2.2, yp - 1.6], color=GRID, lw=.7, zorder=1)
    ax.text(m, yb, f"{e}  " + "\n".join(textwrap.wrap(ENAME[e], 16)), ha="center", va="center", fontsize=6.6, color=INK, linespacing=1.05, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=GRID, lw=.6), zorder=7)
xi = np.arange(len(ep))
for a, v, col, ttl in ((fig.add_subplot(gs[1, 0]), 100 * pi / pi.sum(), BLUE, "(b) Where failures happen (% of failures)"), (fig.add_subplot(gs[1, 1]), 100 * w, ORANGE, "(c) Effort lost if that episode fails (% of total)")):
    a.bar(xi, v, width=.55, color=col); a.set_xticks(xi, EPI); a.set_title(ttl); a.set_ylim(0, v.max() * 1.2); ygrid(a)
    for i, t in enumerate(v): a.text(i, t + v.max() * .02, f"{t:.0f}" if t >= 9.5 else f"{t:.1f}", ha="center", fontsize=6.8)
save(fig, "fig1_episodes")

# ---------------- Fig 2: from simple rules to BFRF  (data/step8_results_baselines.csv <- step8_baseline_ladder.py)
b = pd.read_csv(D / "step8_results_baselines.csv")
plain = {"R0": "Constant rate", "R1": "Flight-number table (FAA-style)", "R1b": "Vehicle's own record", "R2": "Flight number x vehicle record", "R3": "+ provider experience", "R4": "+ test flag (BFRF)"}
labels = [plain[r.split(" ")[0]] for r in b.rung]; fig, axs = plt.subplots(1, 2, figsize=(7.16, 2.4), sharey=True); yy = np.arange(len(b))[::-1]
for a, col, ttl in ((axs[0], "log_loss_all", "All launches, 2000-2026"), (axs[1], "log_loss_first_flights", "First flights")):
    a.barh(yy, b[col], height=.55, color=[GRAY if r.split(" ")[0] in ("R0", "R1", "R1b") else BLUE for r in b.rung]); a.set_title(ttl)
    a.set_xlim(0, b[col].max() * 1.18); xgrid(a); a.set_xlabel("Log loss (lower is better)")
    for y_, v in zip(yy, b[col]): a.text(v + b[col].max() * .01, y_, f"{v:.4f}", va="center", fontsize=6.8)
axs[0].set_yticks(yy, labels); axs[0].tick_params(axis="y", labelsize=7.2)
save(fig, "fig2_baseline_ladder")

# ---------------- Fig 3: provider experience on first flights, by period  (data/step8_results_slices.csv <- step8_replicate_slices.py)
s = pd.read_csv(D / "step8_results_slices.csv"); fig, a = plt.subplots(figsize=(3.5, 2.2)); yy = np.arange(len(s))[::-1]
for y_, r in zip(yy, s.itertuples()):
    pooled = "pooled" in r.period; col = INK if pooled else BLUE
    a.plot([r.lo, r.hi], [y_, y_], color=col, lw=1.6); a.plot(r.gain_first, y_, "D" if pooled else "o", ms=6 if pooled else 5, color=col, mec="white", mew=.8)
a.axvline(0, color=INK2, lw=.8); xgrid(a)
a.set_yticks(yy, [f"{p.replace(' (pooled)', ', all')}\n({n} first flights)" for p, n in zip(s.period, s.first_flights)]); a.tick_params(axis="y", labelsize=6.8)
a.set_xlabel("Gain from provider experience (higher is better)"); a.set_title("Provider experience on first flights, by period")
save(fig, "fig3_provider_experience")

# ---------------- Fig 4: tiers  (data/step6_tier_table.csv <- step6_backtest_tiers.py)
t = pd.read_csv(D / "step6_tier_table.csv"); fig, a = plt.subplots(figsize=(3.5, 2.4)); x = np.arange(len(t)); wd = .36
a.bar(x - wd / 2, t.pred, wd, color=GRAY, label="Forecast"); a.bar(x + wd / 2, t.obs, wd, color=BLUE, label="Observed")
for i, r in t.iterrows(): a.text(i - wd / 2, r.pred + .8, f"{r.pred:.1f}", ha="center", fontsize=6.4); a.text(i + wd / 2, r.obs + .8, f"{r.obs:.1f}", ha="center", fontsize=6.4)
a.set_xticks(x, [f"{n}\n{int(f):,} flights" for n, f in zip(t.tier, t.n)]); a.tick_params(axis="x", labelsize=6.8)
a.set_ylabel("Failure rate (%)"); a.set_ylim(0, t[["pred", "obs"]].max().max() * 1.15); ygrid(a); a.legend(frameon=False, fontsize=6.8, loc="upper left")
a.set_title("Failure rate by tier, 2000-2026"); save(fig, "fig4_tiers")

# ---------------- Fig 5: synthetic difficulty ladder  (data/step8_ladder_results.csv, step8_gbt_ladder.csv, step8_l1_ladder.csv <- benchmark runs)
L = pd.read_csv(D / "step8_ladder_results.csv"); G = pd.read_csv(D / "step8_gbt_ladder.csv"); L1 = pd.read_csv(D / "step8_l1_ladder.csv")
sk = lambda df, m: df[df.model == m].set_index("level").skill_share.astype(float); lv = list(L.level.unique())
series = [("Ridge logistic", sk(L, "window-pair logistic"), GRAY, "s", "--"), ("Boosted trees", sk(G, "boosted trees on windowed features"), ORANGE, "^", "-"), ("L1 logistic", sk(L1, "L1 logistic on windowed features"), BLUE, "o", "-")]
fig, a = plt.subplots(figsize=(3.5, 2.4)); xx = np.arange(len(lv))
for name, v, c, m, ls in series: a.plot(xx, v.loc[lv].values, color=c, marker=m, ms=4.5, lw=1.4, ls=ls, mec="white", mew=.7, label=name)
a.axhline(0, color=INK2, lw=.8); a.set_xticks(xx, [l.split(" ")[0] for l in lv]); a.set_ylim(-.7, 1.08)
a.set_xlabel("Difficulty level (synthetic data)"); a.set_ylabel("Skill share (higher is better)"); ygrid(a); a.legend(frameon=False, fontsize=6.8, loc="lower left")
a.set_title("Readouts on synthetic data of rising difficulty"); save(fig, "fig5_gate_ladder")

# ---------------- Fig 7: BFRF against its rivals  (data/step8_forecast_rivals.csv <- step8_forecast_rivals.py; data/step4_experience_checks.csv <- step4_experience_checks.py)
r = pd.read_csv(D / "step8_forecast_rivals.csv"); r = r[~r.model.str.startswith("BFRF")][["model", "bfrf_gain", "bfrf_gain_lo", "bfrf_gain_hi", "bfrf_gain_first", "bfrf_gain_first_lo", "bfrf_gain_first_hi"]]
xc = pd.read_csv(D / "step4_experience_checks.csv")
for nm in xc[xc.check == "practice_rivals_bfrf_gain"].item:
    a_ = xc[(xc.check == "practice_rivals_bfrf_gain") & (xc.item == nm)].iloc[0]; f_ = xc[(xc.check == "practice_rivals_bfrf_gain_first") & (xc.item == nm)].iloc[0]
    r = pd.concat([r, pd.DataFrame([dict(model=nm, bfrf_gain=a_.value, bfrf_gain_lo=a_.lo, bfrf_gain_hi=a_.hi, bfrf_gain_first=f_.value, bfrf_gain_first_lo=f_.lo, bfrf_gain_first_hi=f_.hi)])])
lab = {"R0 running rate": "Running rate", "R1 FAA-style flight-number table": "FAA-style table", "FAA-style: table + yes/no experience on flights 1-2": "FAA-style + yes/no experience",
       "NASA-style: table capped at flight 10 + yes/no experience (5+ successes)": "NASA-style", "Boosted trees (ML rival)": "Boosted trees", "Full Bayes (stochastic rival)": "Fully Bayesian", "Full Bayes + lineage draws": "Fully Bayesian + draws"}
heavy = {"Boosted trees (ML rival)", "Full Bayes (stochastic rival)", "Full Bayes + lineage draws"}
r = r.set_index("model").loc[list(lab)].reset_index(); fig, axs = plt.subplots(1, 2, figsize=(7.16, 2.5), sharey=True); yy = np.arange(len(r))[::-1]
for a, (c, lo, hi, ttl) in zip(axs, (("bfrf_gain", "bfrf_gain_lo", "bfrf_gain_hi", "All launches, 2000-2026"), ("bfrf_gain_first", "bfrf_gain_first_lo", "bfrf_gain_first_hi", "First flights"))):
    for y_, row in zip(yy, r.itertuples()):
        col = ORANGE if row.model in heavy else GRAY
        a.plot([getattr(row, lo), getattr(row, hi)], [y_, y_], color=col, lw=1.6, solid_capstyle="round"); a.plot(getattr(row, c), y_, "o", ms=5, color=col, mec="white", mew=.8)
    a.axvline(0, color=INK2, lw=.8); xgrid(a); a.set_title(ttl); a.set_xlabel("BFRF's gain over the rival (> 0: BFRF better)")
axs[0].set_yticks(yy, [lab[m] for m in r.model]); axs[0].tick_params(axis="y", labelsize=7.2)
save(fig, "fig7_forecast_rivals")

# ---------------- Fig 8: plan choice against reinforcement learning  (data/step7_rl_check.csv <- step7_rl_check.py)
d = pd.read_csv(D / "step7_rl_check.csv"); lvls = list(d.level.unique()); fig, axs = plt.subplots(1, len(lvls), figsize=(7.16, 2.2), sharey=True)
ttl = {"Level 1": "First launch", "Level 2": "1-9 earlier launches", "Level 3": "10-99 earlier launches"}
for a, L_ in zip(axs, lvls):
    s_ = d[d.level == L_]; ex = lambda c: 100 * (s_[c].values / s_.exact_optimum.values - 1); V_ = s_.V.values
    a.vlines(V_ + .12, ex("rl_mean"), ex("rl_worst"), color=ORANGE, lw=1, alpha=.6)
    a.plot(V_ - .12, ex("best_fixed"), "o-", color=BLUE, ms=4, lw=1.4, mec="white", mew=.7, label="Best fixed plan")
    a.plot(V_ + .12, ex("rl_mean"), "^-", color=ORANGE, ms=4, lw=1.4, mec="white", mew=.7, label="RL (mean; bar to worst run)")
    a.axhline(0, color=INK2, lw=.8); a.set_title(ttl.get(L_, L_)); a.set_xticks(V_); a.set_xlabel("Payload value V (flights of effort)"); ygrid(a)
axs[0].set_ylabel("Extra loss over the\nbest adaptive policy (%)"); axs[0].legend(frameon=False, fontsize=6.5, loc="upper left")
save(fig, "fig8_decision_rivals")

# ---------------- Fig 9: posterior predictive check  (data/step8_ppc_groups.csv <- step8_forecast_rivals.py)
p_ = pd.read_csv(D / "step8_ppc_groups.csv"); grp = list(p_[p_.model.str.startswith("BFRF")].group); fig, axs = plt.subplots(1, 3, figsize=(7.16, 3.1), sharey=True, sharex=True); yy = np.arange(len(grp))[::-1]
for a, mdl, name in ((axs[0], "R1 FAA-style flight-number table", "FAA-style table"), (axs[1], "BFRF (engine default)", "BFRF"), (axs[2], "Full Bayes (stochastic rival)", "Fully Bayesian")):
    s_ = p_[p_.model == mdl].set_index("group").loc[grp]; e_ = s_.expected.values; ins = s_.inside.values == 1
    a.barh(yy, (s_.hi.values - s_.lo.values) / e_, left=s_.lo.values / e_, height=.5, color=LBLUE, lw=0); a.axvline(1, color=INK2, lw=.8)
    a.plot((s_.observed.values / e_)[ins], yy[ins], "o", color=BLUE, ms=4.2, mec="white", mew=.7); a.plot((s_.observed.values / e_)[~ins], yy[~ins], "D", color=ORANGE, ms=4.2, mec="white", mew=.7)
    a.set_title(f"{name}: {int(ins.sum())} of {len(grp)} inside"); a.set_xscale("log"); a.set_xlim(0.15, 4); a.set_xticks([0.25, 0.5, 1, 2, 4], ["0.25", "0.5", "1", "2", "4"]); a.minorticks_off(); xgrid(a)
axs[1].set_xlabel("Observed / expected failures (log scale; 1 = exactly as forecast)")
axs[0].set_yticks(yy, [g[0].upper() + g[1:] for g in grp]); axs[0].tick_params(axis="y", labelsize=6.6)
save(fig, "fig9_predictive_check")

# ---------------- Fig 10: prior sensitivity  (data/step8_bayes_checks.csv <- step8_bayes_checks.py)
bc = pd.read_csv(D / "step8_bayes_checks.csv"); ps = bc[bc.check == "prior_sensitivity"].copy()
ps["A"] = ps["item"].str.extract(r"A=([\d.]+)").astype(float); ps["K"] = ps["item"].str.extract(r"K=([\d.]+)").astype(float)
M = ps.pivot(index="A", columns="K", values="value").sort_index(ascending=False); fig, a = plt.subplots(figsize=(3.5, 2.5))
im = a.imshow(M.values, cmap=LinearSegmentedColormap.from_list("seq", ["#e8f0fa", "#1d4f91"]), aspect="auto")
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        v = M.values[i, j]; t_ = (v - M.values.min()) / (M.values.max() - M.values.min()); used = (M.index[i] == 20 and M.columns[j] == 1)
        a.text(j, i, f"{v:.4f}", ha="center", va="center", fontsize=6, color="white" if t_ > .55 else INK, fontweight="bold" if used else "normal")
        if used: a.add_patch(Rectangle((j - .5, i - .5), 1, 1, fill=False, ec=ORANGE, lw=1.5))
a.set_xticks(range(M.shape[1]), [f"{k:g}" for k in M.columns]); a.set_yticks(range(M.shape[0]), [f"{x:g}" for x in M.index]); a.spines[:].set_visible(False)
a.set_xlabel("Lineage prior K"); a.set_ylabel("Curve prior A"); a.set_title("Log loss across prior settings (used setting boxed)")
cb = fig.colorbar(im, ax=a, fraction=.05, pad=.03); cb.ax.tick_params(labelsize=6); cb.outline.set_visible(False)
save(fig, "fig10_prior_sensitivity")
