"""Core engine: flight-index curve x lineage factor (Bayesian head) and a stage chain (Markov head)."""
from __future__ import annotations
import numpy as np, pandas as pd
from .paths import data_path
from pathlib import Path
from . import EPISODES, fold
K = len(EPISODES); IDX = {e: i for i, e in enumerate(EPISODES)}
BINS = [1, 2, 3, 4, 5, 8, 12, 20, 40, 10**9]          # flight-index bins
A_CURVE, K_FRAIL, DECAY = 20.0, 1.0, 1.0              # prior strength, frailty prior strength, era forgetting (1.0 = none; the pipeline every reported number was validated with)
LEVEL_CUTS = (1, 10, 100)                             # provider experience levels: first launch | 1-9 | 10-99 | 100+ earlier launches
def level_onehot(n_prior):
    """Provider experience as four graduated levels (first launch is the reference): columns for 1-9, 10-99 and 100+ earlier launches."""
    lv = np.digitize(np.atleast_1d(np.asarray(n_prior, float)), LEVEL_CUTS); return np.column_stack([(lv == k).astype(float) for k in (1, 2, 3)])
TIER_EDGES = (0.0490, 0.1007, 0.1613)     # failure-chance edges; frozen from 1990-99 quantiles 50/80/95 of the provider-experience readout, tested on 2000-2026
TIER_LABELS = ("Low", "Medium", "High", "Critical")
from .paths import INPUT as DATA, data_path

def fbin(n): return next(i for i, b in enumerate(BINS) if n <= b)

def em_profile(sets, alpha=None, iters=200):
    """Stage profile from failures whose stage is only known to lie in a set (coarsened labels)."""
    alpha = np.full(K, 0.5) if alpha is None else alpha
    M = np.zeros((len(sets), K))
    for i, s in enumerate(sets):
        for e in s: M[i, IDX[e]] = 1
    th = np.full(K, 1 / K)
    for _ in range(iters):
        R = M * th; R /= R.sum(1, keepdims=True)
        new = (R.sum(0) + alpha) / (len(sets) + alpha.sum())
        if np.abs(new - th).max() < 1e-10: th = new; break
        th = new
    return th

def hazards_from(q, pi):
    f = q * np.asarray(pi); S_prev = 1 - np.concatenate([[0], np.cumsum(f)[:-1]])
    return f / S_prev, f

def fit_logistic(X, y, lam=1.0, iters=50):
    """Ridge logistic regression by Newton steps (numpy only). Penalises coefficients, not the intercept (same as scikit-learn C=1)."""
    A = np.column_stack([np.ones(len(X)), X]); w = np.zeros(A.shape[1]); R = lam * np.eye(A.shape[1]); R[0, 0] = 0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(A @ w))); g = A.T @ (p - y) + R @ w; H = (A * (p * (1 - p))[:, None]).T @ A + R
        step = np.linalg.solve(H, g); w -= step
        if np.abs(step).max() < 1e-9: break
    return w

def parse_cost_split(x):
    """The startup's own cost split: share of the total effort/spend already sunk when each episode E1..E5 is reached (cumulative, 0 to 1).
    Accepts 5 numbers, a comma-separated string, or a dict {"E0": .., ...}. Returns None for None."""
    if x is None: return None
    v = [float(t) for t in x.split(",")] if isinstance(x, str) else [float(x[e]) for e in EPISODES] if isinstance(x, dict) else [float(t) for t in x]
    if len(v) != K: raise ValueError(f"cost split needs {K} numbers, one per episode E1..E5 (cumulative share sunk, 0 to 1); got {len(v)}")
    if any(t < 0 or t > 1 for t in v) or any(b < a for a, b in zip(v, v[1:])):
        raise ValueError("cost split must rise from stage to stage and stay between 0 and 1 (it is the share of effort already spent)")
    return np.array(v)

def loss_weights(path=data_path("step5_loss_weights.csv"), scalars=data_path("step5_loss_scalars.csv"), cost_split=None):
    w = pd.read_csv(path).set_index("episode").loc[EPISODES]
    sc = pd.read_csv(scalars).set_index("name")["value"].astype(float)
    t, r = w["tau"].to_numpy(float), w["rho"].to_numpy(float)
    if cost_split is not None: t = np.asarray(cost_split, float)
    return (1 - r) * t ** sc["gamma"] + r * sc["eta"] + sc["v"]

class Engine:
    """Fit on launches strictly before `as_of`; predict for any lineage history."""
    def __init__(self, history: pd.DataFrame | None = None, as_of=None, candidates=("test_demo",), cost_split=None):
        h = pd.read_csv(data_path("step1_launch_history.csv"), parse_dates=["t"]) if history is None else history.copy()
        h = h.sort_values("t", kind="stable").reset_index(drop=True)
        if as_of is not None: h = h[h.t < pd.Timestamp(as_of, tz="UTC")].reset_index(drop=True)
        self.h = h; self.candidates = tuple(candidates)
        self._fit_curve(); self._fit_stages(); self.cost_split = parse_cost_split(cost_split); self.w = loss_weights(cost_split=self.cost_split); self._fit_readout()

    def _fit_curve(self):
        nb = len(BINS); bf = np.zeros(nb); bn = np.zeros(nb); gf, gn = 1.0, 20.0; cnt = {}; lin = {}; qs = []
        for c, y in zip(self.h.rocket_config.values, self.h.fail.values):
            n = cnt.get(c, 0) + 1; cnt[c] = n; b = fbin(n)
            pc = (bf[b] + A_CURVE * gf / gn) / (bn[b] + A_CURVE); F, E = lin.get(c, (0.0, 0.0))     # chain q known BEFORE this outcome
            qs.append(np.clip(pc * (F + K_FRAIL) / (E + K_FRAIL), 1e-4, .95)); lin[c] = (F + y, E + pc)
            gf = gf * DECAY + y; gn = gn * DECAY + 1; bf *= DECAY; bn *= DECAY; bf[b] += y; bn[b] += 1
        self.pglob = gf / gn; self.curve = (bf + A_CURVE * self.pglob) / (bn + A_CURVE); self.q_chain_hist = np.array(qs)

    def _fit_stages(self):
        f = self.h[(self.h.fail == 1) & self.h.episodes.notna()]
        sets = [fold(s) for s in f.episodes]
        cut = f.t.max() - pd.DateOffset(years=15)
        sets = [s for s, t in zip(sets, f.t) if len(s) < K and t >= cut]
        self.pi = em_profile(sets); self.n_stage_sets = len(sets)

    # ---- logistic readout: combines logit(chain q) with provider experience (+ candidate factors); refit on launches before as_of
    def _features(self, q_chain, prov_launches, test=0):
        q_chain = np.atleast_1d(np.clip(np.asarray(q_chain, float), 1e-4, .95)); one = np.ones_like(q_chain)
        cols = [np.log(q_chain / (1 - q_chain))] + list((level_onehot(np.asarray(prov_launches, float) * one)).T)
        if "test_demo" in self.candidates: cols.append(np.asarray(test, float) * one)
        return np.column_stack(cols)

    def _fit_readout(self):
        h = self.h; prov = h.provider.fillna("NA").values if "provider" in h else np.array(["NA"] * len(h)); cnt = {}; pl = []
        for p in prov: pl.append(cnt.get(p, 0)); cnt[p] = cnt.get(p, 0) + 1
        test = h.test_demo.fillna(0).values if "test_demo" in h else np.zeros(len(h))
        self.readout_w = fit_logistic(self._features(self.q_chain_hist, pl, test), h.fail.values.astype(float))

    def readout(self, q_chain, prov_launches, test=0):
        X = self._features(q_chain, prov_launches, test); z = self.readout_w[0] + X @ self.readout_w[1:]
        return np.clip(1 / (1 + np.exp(-z)), 1e-4, .95)

    def p_curve(self, n): return float(self.curve[fbin(n)])

    def lineage_state(self, outcomes):
        """outcomes: list of 0/1 for the lineage's earlier flights, oldest first."""
        F = float(sum(outcomes)); E = float(sum(self.p_curve(i + 1) for i in range(len(outcomes))))
        return dict(F=F, E=E, shape=F + K_FRAIL, rate=E + K_FRAIL, ratio=(F + K_FRAIL) / (E + K_FRAIL), n=len(outcomes))

    def predict(self, outcomes, provider_launches=None, test=0):
        """provider_launches: all launches the provider has flown so far (default: only this vehicle's earlier flights)."""
        st = self.lineage_state(outcomes); n = st["n"] + 1
        pl = len(outcomes) if provider_launches is None else int(provider_launches)
        q_chain = float(np.clip(self.p_curve(n) * st["ratio"], 1e-4, .95)); q = float(self.readout(q_chain, pl, test)[0])
        p, f = hazards_from(q, self.pi)
        eff = float((f * self.w).sum() / f.sum()); score = 100 * q * eff
        tier = TIER_LABELS[int(np.searchsorted(TIER_EDGES, q, side="right"))]      # the tier sorts on failure chance only; effort never moves it
        return dict(risk_score=score, tier=tier, q=q, q_chain=q_chain, provider_launches=pl, q_curve=self.p_curve(n), ratio=st["ratio"], stage_hazard=p, stage_share=f / f.sum(),
                    stage_prob=f, effort_if_fail=eff, effort_by_stage=self.w, effort_source=("your cost split" if self.cost_split is not None else "the default time-based pattern"), state=st)
