"""Factfulness-style checks (design principles from Rosling et al., 2018). READ-ONLY: they never change a probability, a tier or an effort figure.
They add context lines and watch-outs that the code writes, so no number stands alone and thin evidence is said out loud.
  context   : overall rate, flight-number group, provider level (each with how many launches it rests on), and both sides of the failure chance
  watch-outs: vehicle record very short | few launches behind the flight-number group | few launches behind the provider level | chance close to a tier line
Descriptive rates are taken from the launches before `as_of` held by the engine. Soviet and Russian successor agencies are counted as one provider lineage here
(Launch Library 2 files them under different names, which would otherwise restart their experience count at zero); the engine itself is unchanged."""
from __future__ import annotations
import numpy as np
from .step2_5_engine import BINS, TIER_EDGES, TIER_LABELS, fbin

SUCCESSORS = ("Soviet Space Program", "Russian Federal Space Agency (ROSCOSMOS)", "Khrunichev", "Russian Space Forces", "Progress Rocket Space Center",
              "Production Corporation Polyot", "Russian Aerospace Defence Forces", "Strategic Rocket Forces")
LEVEL_CUTS = (1, 10, 100)                       # provider's earlier launches: 0 | 1-9 | 10-99 | 100+  (a user can change these)
LEVEL_TEXT = ("first launch", "1 to 9 earlier launches", "10 to 99 earlier launches", "100 or more earlier launches")
THIN_LINEAGE, THIN_BIN, THIN_LEVEL, EDGE_MARGIN = 5, 30, 100, 0.01

def bin_label(i):
    lo = 1 if i == 0 else BINS[i - 1] + 1; hi = BINS[i]
    return f"flight {hi}" if lo == hi else (f"flight {lo} or later" if hi >= 10**8 else f"flights {lo} to {hi}")

def level_of(n_prior): return int(np.digitize(n_prior, LEVEL_CUTS))

def _tables(eng):
    if getattr(eng, "_ctx", None) is not None: return eng._ctx
    h = eng.h; y = h.fail.values.astype(float)
    fn = h.groupby("rocket_config").cumcount().values + 1; fb = np.array([fbin(n) for n in fn])
    prov = np.array(["USSR/Russia lineage" if any(str(p).startswith(k) for k in SUCCESSORS) else p for p in h.provider.fillna("NA")])
    lv = np.array([level_of(n) for n in h.groupby(prov).cumcount().values])
    t = dict(n=len(h), rate=float(y.mean()),
             bins={i: (int((fb == i).sum()), float(y[fb == i].mean()) if (fb == i).any() else float("nan")) for i in range(len(BINS))},
             levels={l: (int((lv == l).sum()), float(y[lv == l].mean()) if (lv == l).any() else float("nan")) for l in range(4)})
    eng._ctx = t; return t

def pct(x): return round(100 * x, 1)

def run_checks(eng, pred, n_prior_flights):
    """Returns dict(context=[...], watch=[...], n_launches, overall_pct, bin_launches, level_launches, level, safe_pct, fail_pct). Strings only restate numbers held in the dict."""
    T = _tables(eng); n = n_prior_flights + 1; b = fbin(n); bn, br = T["bins"][b]; lvl = level_of(pred["provider_launches"]); ln, lr = T["levels"][lvl]; q = pred["q"]
    fail100 = int(round(100 * q)); ok100 = 100 - fail100
    ctx = [f"Overall: {pct(T['rate'])}% of all {T['n']} launches on record failed, so a single figure like {pct(q)}% should be read against that.",
           f"Flight number: launches in the {bin_label(b)} group failed about {pct(float(eng.curve[b]))}% of the time (smoothed; {bn} launches on record).",
           f"Provider level {lvl + 1} of 4 ({LEVEL_TEXT[lvl]}): launches at this level failed {pct(lr)}% of the time ({ln} launches on record, all years; the model's own figure above also allows for flight number and this vehicle's record).",
           f"Both sides: of 100 flights like this one, about {ok100} would reach orbit and about {fail100} would fail."]
    watch = []
    if n_prior_flights < THIN_LINEAGE:
        watch.append(f"This vehicle has only {n_prior_flights} earlier flight(s). A record this short is weak evidence and can move the estimate a lot; one more flight will change it noticeably.")
    if bn < THIN_BIN: watch.append(f"Only {bn} launches on record sit behind the {bin_label(b)} group, so its rate is rough.")
    if ln < THIN_LEVEL: watch.append(f"Only {ln} launches on record sit behind provider level {lvl + 1}, so treat its rate as rough and expect it to move as more data arrive.")
    edges = np.asarray(TIER_EDGES); j = int(np.argmin(np.abs(edges - q)))
    if abs(edges[j] - q) <= EDGE_MARGIN:
        watch.append(f"{pct(q)}% is within one percentage point of the {pct(edges[j])}% line between {TIER_LABELS[j]} and {TIER_LABELS[j + 1]}: a close call, so a small change in the inputs could move the tier.")
    return dict(context=ctx, watch=watch, n_launches=T["n"], overall_pct=pct(T["rate"]), bin_launches=bn, level=lvl + 1, level_launches=ln, safe_pct=ok100, fail_pct=fail100)

def render_checks(C):
    L = ["CONTEXT (so no number stands alone)"] + [f"- {s}" for s in C["context"]]
    if C["watch"]: L += ["WATCH-OUTS"] + [f"- {s}" for s in C["watch"]]
    return "\n".join(L)
