"""Readout gate. Chooses the simplest readout that earns its place on a held-out validation block.
Ladder: (1) logistic on totals  ->  (2) L1-penalised logistic on simple temporal features (windowed pair counts, windows of 3, 8 and 16 steps)  ->  (3) a spiking model, only if it beats rung 2.
Four checks: streams exist; enough events; timing beats totals; the gain is not just nonlinearity (a flexible non-temporal model must not explain it).
Constants below are the frozen thresholds. The gate has been validated on synthetic worlds only; no launch data has event streams, so it returns rung 1."""
from __future__ import annotations
import itertools, numpy as np
from .step2_5_engine import fit_logistic

MIN_EVENTS_PER_INPUT = 10       # logistic rule of thumb: about 10-20 failures per input
MIN_EVENTS_SPIKING = 100        # a spiking branch needs at least this many failures
MAX_LAG = 3
LAMBDAS = (1.0, 10.0, 100.0, 1000.0)

def ll(p, y): p = np.clip(p, 1e-4, 1 - 1e-4); return -(y * np.log(p) + (1 - y) * np.log(1 - p))
def totals(X): return X.sum(1).astype(float)
def lag_features(X, max_lag=MAX_LAG):
    """For every ordered channel pair (a, b) and lag 1..max_lag: how often a fires and b fires `lag` steps later."""
    C = X.shape[2]; Xf = X.astype(np.float32); out = []
    for l in range(1, max_lag + 1): out.append(np.einsum("nta,ntb->nab", Xf[:, :-l], Xf[:, l:]).reshape(len(X), C * C))
    return np.concatenate(out, 1).astype(float)

def window_pair_features(X, windows=(3, 8, 16)):
    """For every ordered channel pair (a, b) and window W: how many times b fires with a having fired within the W steps before it."""
    n, T, C = X.shape; Xf = X.astype(np.float32); c = np.concatenate([np.zeros((n, 1, C)), np.cumsum(Xf, 1)], 1); t = np.arange(T); out = []
    for W in windows:
        prior = ((c[:, np.clip(t, 0, T)] - c[:, np.clip(t - W, 0, T)]) > 0).astype(np.float32)     # a fired in the W steps before t
        out.append(np.einsum("nta,ntb->nab", prior, Xf).reshape(n, C * C))
    return np.concatenate(out, 1).astype(float)

class Logit:
    """Ridge logistic on standardised inputs; the penalty is chosen on validation only."""
    def fit(self, A, y, Av, yv):
        self.m, self.s = A.mean(0), A.std(0) + 1e-9; Z = (A - self.m) / self.s; Zv = (Av - self.m) / self.s
        best = min((ll(self._p(fit_logistic(Z, y, lam), Zv), yv).mean(), lam) for lam in LAMBDAS)
        self.w = fit_logistic(Z, y, best[1]); return self
    @staticmethod
    def _p(w, Z): return 1 / (1 + np.exp(-(w[0] + Z @ w[1:])))
    def predict(self, A): return self._p(self.w, (A - self.m) / self.s)

class LogitL1:
    """L1 (lasso) logistic on standardised inputs; the penalty is chosen on validation only. It can switch useless features off, which a ridge penalty cannot (see the ladder: this is what the many-channel level needed).
    Falls back to the ridge `Logit` when scikit-learn is missing."""
    CS = (0.003, 0.01, 0.03, 0.1, 0.3)
    def fit(self, A, y, Av, yv):
        try: from sklearn.linear_model import LogisticRegression
        except ImportError: self.fb = Logit().fit(A, y, Av, yv); return self
        self.fb = None; self.m, self.s = A.mean(0), A.std(0) + 1e-9; Z = (A - self.m) / self.s; Zv = (Av - self.m) / self.s; best = (1e9, None)
        for C in self.CS:
            mdl = LogisticRegression(penalty="l1", solver="liblinear", C=C, max_iter=200).fit(Z, y); l = ll(mdl.predict_proba(Zv)[:, 1], yv).mean()
            if l < best[0]: best = (l, mdl)
        self.mdl = best[1]; return self
    def predict(self, A): return self.fb.predict(A) if self.fb is not None else self.mdl.predict_proba((A - self.m) / self.s)[:, 1]

def _lower_bound(d, B=2000, seed=1):
    b = np.random.default_rng(seed).integers(0, len(d), (B, len(d))); return float(np.percentile(d[b].mean(1), 2.5))

def gate(X, y, split=(0.6, 0.8), spiking_val_pred=None):
    """X: (records, steps, channels) boolean spike streams, or None. y: 0/1 failures. Rows must be in time order (train | validation | test).
    spiking_val_pred: validation-block probabilities from a spiking model, if one was trained (it is never trained here)."""
    out = dict(rung="logistic_totals", checks={}, gains={}, notes=[])
    if X is None: out["checks"]["streams_exist"] = False; out["notes"].append("no event streams: logistic on totals"); return out
    out["checks"]["streams_exist"] = True; n = len(y); a, b = int(split[0] * n), int(split[1] * n); tr, va = slice(0, a), slice(a, b)
    ev = int(y[tr].sum()); out["events"] = ev; C = X.shape[2]
    out["checks"]["enough_events"] = ev >= MIN_EVENTS_PER_INPUT * C
    if not out["checks"]["enough_events"]: out["notes"].append(f"{ev} failures for {C} channels: too few for anything beyond totals"); return out
    T = totals(X); base = Logit().fit(T[tr], y[tr], T[va], y[va]); pb = base.predict(T[va])
    L = np.column_stack([T, window_pair_features(X)]); temporal = LogitL1().fit(L[tr], y[tr], L[va], y[va]); pt = temporal.predict(L[va])
    g = ll(pb, y[va]) - ll(pt, y[va]); out["gains"]["temporal_vs_totals"] = (float(g.mean()), _lower_bound(g))
    out["checks"]["timing_beats_totals"] = out["gains"]["temporal_vs_totals"][1] > 0
    try:
        from sklearn.neural_network import MLPClassifier
        mu, sd = T[tr].mean(0), T[tr].std(0) + 1e-9; m = MLPClassifier((16,), alpha=1e-2, max_iter=500, random_state=0).fit((T[tr] - mu) / sd, y[tr])
        gm = ll(pb, y[va]) - ll(m.predict_proba((T[va] - mu) / sd)[:, 1], y[va]); out["gains"]["flexible_totals_vs_totals"] = (float(gm.mean()), _lower_bound(gm))
        out["checks"]["not_just_nonlinearity"] = not (out["gains"]["flexible_totals_vs_totals"][1] > 0)
    except ImportError: out["checks"]["not_just_nonlinearity"] = True; out["notes"].append("scikit-learn missing: nonlinearity check skipped")
    if out["checks"]["timing_beats_totals"] and out["checks"]["not_just_nonlinearity"]: out["rung"] = "logistic_temporal_features"
    if spiking_val_pred is not None and ev >= MIN_EVENTS_SPIKING and out["rung"] == "logistic_temporal_features":
        gs = ll(pt, y[va]) - ll(np.asarray(spiking_val_pred), y[va]); out["gains"]["spiking_vs_temporal"] = (float(gs.mean()), _lower_bound(gs))
        if out["gains"]["spiking_vs_temporal"][1] > 0: out["rung"] = "spiking"
    out["fitted"] = dict(totals=base, temporal=temporal); return out
