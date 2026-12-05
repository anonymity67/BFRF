"""How sure is the plan recommendation? Resample whole vehicle lineages (same scheme as the forward backtest), refit the engine on each resample,
re-run the plan comparison, and count how often each plan is recommended and how much the break-even payload value moves.
    python system/experiments/step7_decision_uncertainty.py [draws]      (default 200 draws; about a minute)
Three fictional operators: Level 1 (provider's first launch), Level 2 (5 earlier launches), Level 3 (50 earlier launches); all with a brand-new vehicle.
Caveat printed with the result: the draws capture uncertainty in the fitted curve and readout; they cannot capture that the future may differ from the past."""
import sys, warnings, numpy as np, pandas as pd; from pathlib import Path
warnings.filterwarnings("ignore"); sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bfrf.paths import data_path
from bfrf.step2_5_engine import Engine, DATA
from bfrf.step7_campaign import simulate
from bfrf.step7_decision import recommend, break_even
B = int(sys.argv[1]) if len(sys.argv) > 1 else 200; PLANS = ("C", "TC", "TTC", "TTTC"); VS = (0.5, 1, 2, 3, 5, 8)
SCEN = {"Level 1 (provider's first launch)": 0, "Level 2 (5 earlier launches)": 5, "Level 3 (50 earlier launches)": 50}
h = pd.read_csv(data_path("step1_launch_history.csv"), parse_dates=["t"]).sort_values("t", kind="stable").reset_index(drop=True)
groups = {c: g for c, g in h.groupby("rocket_config", sort=False)}; names = list(groups); rng = np.random.default_rng(0)
def resample():
    pick = rng.integers(0, len(names), len(names)); parts = []
    for k, i in enumerate(pick):
        g = groups[names[i]].copy(); g["rocket_config"] = f"{names[i]}#{k}"; parts.append(g)       # duplicates stay separate lineages
    return pd.concat(parts).sort_values("t", kind="stable").reset_index(drop=True)
def run(eng, pl):
    res = [simulate(eng, [], p, n_sims=4000, provider_launches=pl) for p in PLANS]; base = res[0]
    return {V: recommend(res, V)["best"] for V in VS}, {r["plan"]: break_even(base, r) for r in res[1:]}, {r["plan"]: r["p_customer_flight_fails"] for r in res}
rows = []
for name, pl in SCEN.items():
    best, be, cf = run(Engine(), pl)
    rows.append(dict(scenario=name, kind="point", **{f"best_V{V}": best[V] for V in VS}, **{f"be_{p}": be[p] for p in be}, **{f"cust_{p}": cf[p] for p in cf}))
    bs = []
    for b in range(B):
        eng = Engine(history=resample()); bs.append(run(eng, pl))
    for V in VS:
        c = pd.Series([x[0][V] for x in bs]).value_counts(normalize=True); top = c.index[0]
        print(f"{name:36s} V={V:<4} point rec {best[V]:5s} | bootstrap: " + ", ".join(f"{k} {100*v:.0f}%" for k, v in c.items()) + f"  -> flips from the modal plan in {100*(1-c.iloc[0]):.0f}% of draws")
        rows.append(dict(scenario=name, kind="boot_share", V=V, **{f"share_{p}": float((pd.Series([x[0][V] for x in bs]) == p).mean()) for p in PLANS}))
    for p in ("TC", "TTC"):
        v = np.array([x[1][p] if x[1][p] is not None else np.nan for x in bs], float)
        print(f"   break-even V, plan {p}: point {be[p] if be[p] is None else round(be[p],2)} | bootstrap median {np.nanmedian(v):.2f}, 95% [{np.nanpercentile(v,2.5):.2f}, {np.nanpercentile(v,97.5):.2f}]  (never pays in {100*np.isnan(v).mean():.0f}% of draws)")
        rows.append(dict(scenario=name, kind="boot_be", plan=p, point=be[p], med=float(np.nanmedian(v)), lo=float(np.nanpercentile(v, 2.5)), hi=float(np.nanpercentile(v, 97.5)), never=float(np.isnan(v).mean())))
    for p in PLANS:
        v = np.array([x[2][p] for x in bs]); print(f"   customer-flight failure chance, plan {p}: point {100*cf[p]:.1f}% | bootstrap 95% [{100*np.percentile(v,2.5):.1f}, {100*np.percentile(v,97.5):.1f}]")
pd.DataFrame(rows).to_csv(data_path("step7_decision_uncertainty.csv"), index=False)
