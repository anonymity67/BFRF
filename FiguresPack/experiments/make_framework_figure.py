"""Figure 0 (paper Figure 1): the BFRF framework, drawn for a two-column journal page (7.16 in wide).
    python experiments/make_framework_figure.py   ->  figures/fig0_framework.png (300 dpi) + .pdf
Input (Step 1) -> Bayesian forecasting core (Steps 2-5) -> Output: BFRF launch risk index (Step 6) and decision (Step 7);
Validation (Step 8, prequential forward test) sits under the core and decides which modules stay. No data is plotted."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib import font_manager as fm
from pathlib import Path
OUT = Path(__file__).resolve().parent.parent / "figures"; OUT.mkdir(exist_ok=True)
fam = next((f for f in ("Arial", "Liberation Sans", "DejaVu Sans") if any(f == x.name for x in fm.fontManager.ttflist)), "DejaVu Sans")
plt.rcParams.update({"font.family": fam, "pdf.fonttype": 42, "mathtext.fontset": "custom", "mathtext.rm": fam, "mathtext.it": f"{fam}:italic"})
INK, GREY, BLUE, FILL = "#1a1a1a", "#8c8c8c", "#2563a8", "#f2f2f2"
W, H = 7.16, 3.05
fig = plt.figure(figsize=(W, H)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")

def frame(x, y, w, h, title, color=GREY, ls="-", lw=0.8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.08", fc="none", ec=color, lw=lw, ls=ls))
    ax.text(x + 0.08, y + h - 0.07, title, ha="left", va="top", fontsize=7.6, fontweight="bold", color=color if color != GREY else INK)
def box(x, y, w, h, title, sub, fc="white", ec=INK, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.05", fc=fc, ec=ec, lw=0.8, ls=ls))
    ax.text(x + w / 2, y + h - 0.09, title, ha="center", va="top", fontsize=7, fontweight="bold", color=INK)
    ax.text(x + w / 2, y + h - 0.27, sub, ha="center", va="top", fontsize=6.3, color=INK, linespacing=1.3)
def arrow(p, q, ls="-", text=None, toff=(0, 0), rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=7, lw=0.8, color=INK, ls=ls, shrinkA=0, shrinkB=0, connectionstyle=f"arc3,rad={rad}"))
    if text: ax.text((p[0] + q[0]) / 2 + toff[0], (p[1] + q[1]) / 2 + toff[1], text, fontsize=6.3, ha="center", va="center", color=INK)

# ---- Input
frame(0.05, 1.12, 1.30, 1.78, "Input")
box(0.13, 1.22, 1.14, 1.38, "Step 1. Launch record", "Launch Library 2\n7,240 orbital launches\n1962–2026\n\nflight number, vehicle,\nprovider, test flag,\nfailure episode", fc=FILL)

# ---- Bayesian forecasting core
frame(1.50, 1.12, 3.06, 1.78, "Bayesian forecasting core")
box(1.60, 1.98, 1.32, 0.56, "Step 2. Flight-number prior", "beta-binomial shrinkage\ntoward the fleet rate")
box(1.60, 1.22, 1.32, 0.56, "Step 3. Vehicle record", "gamma–Poisson posterior\nof the vehicle's own record")
box(3.12, 1.98, 1.34, 0.56, "Step 4. Experience readout", "ridge logistic; four provider-\nexperience levels + test flag")
box(3.12, 1.22, 1.34, 0.56, "Step 5. Episode loss model", "Dirichlet shares over\nfive flight episodes")
arrow((2.92, 2.26), (3.12, 2.26)); arrow((2.92, 1.50), (3.12, 2.08))
arrow((3.79, 1.98), (3.79, 1.78), text="$q$", toff=(0.08, 0))
arrow((1.27, 1.91), (1.50, 1.91))

# ---- Output: risk index + decision
frame(4.71, 1.12, 2.40, 1.78, "Output: BFRF launch risk index", color=BLUE, lw=1.0)
ax.add_patch(FancyBboxPatch((4.80, 1.22), 1.40, 1.38, boxstyle="round,pad=0,rounding_size=0.05", fc="white", ec=BLUE, lw=0.9))
ax.text(4.88, 2.51, "Step 6. Risk index", fontsize=7, fontweight="bold", va="top", color=INK)
for i, t in enumerate(["failure chance  $q$", "effort lost  $L = q\\,\\Sigma_k\\,\\pi_k w_k$", "risk  $R = x \\cdot L$", "tier  Low to Critical"]):
    ax.text(4.88, 2.22 - i * 0.255, t, fontsize=6.3, va="center", color=INK)
box(6.29, 1.58, 0.76, 0.66, "Step 7.", "fly or test\nfirst (minimum\nexpected loss)")
ax.texts[-2].set_text("Step 7. Decision"); ax.texts[-2].set_fontsize(6.4)
arrow((6.20, 1.91), (6.29, 1.91))
arrow((4.46, 2.26), (4.80, 2.26)); arrow((4.46, 1.50), (4.80, 1.50))

# ---- Validation
frame(1.50, 0.08, 3.06, 0.86, "Validation", ls=(0, (4, 3)))
box(2.40, 0.16, 2.06, 0.58, "Step 8. Prequential forward test", "each forecast uses only earlier launches\n2000–2026 · log loss · calibration · rivals", ls=(0, (4, 3)))
arrow((5.50, 1.12), (4.46, 0.45), ls=(0, (4, 3)), rad=-0.25)
arrow((2.40, 0.45), (2.26, 1.12), ls=(0, (4, 3)), rad=-0.3)
ax.text(1.58, 0.36, "a module is\nkept only if it\nimproves the score", fontsize=6, ha="left", va="center", color=INK, linespacing=1.2)
ax.text(5.12, 0.55, "scored against\nwhat happened", fontsize=6, ha="left", va="center", color=INK, linespacing=1.2)

fig.savefig(OUT / "fig0_framework.png", dpi=300); fig.savefig(OUT / "fig0_framework.pdf"); print("wrote fig0_framework")
