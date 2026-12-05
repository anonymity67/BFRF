"""Planted-truth worlds for testing the readout gate. Each record is a T-step, C-channel spike stream with a known cause of failure.
World A: risk depends on a spike COUNT (channel 0). World B: risk depends only on the ORDER 'channel 0 then channel 1' minus the reverse
within `max_lag` steps (zero mean, unrelated to totals). Make the world harder by raising max_lag, channels, steps or lowering rate."""
import numpy as np

def make_world(kind, n, seed=0, C=6, T=40, rate=0.10, max_lag=3, strength=1.2):
    rng = np.random.default_rng(seed); X = rng.random((n, T, C)) < rate
    s0, s1 = X[:, :, 0], X[:, :, 1]; fwd = np.zeros(n); rev = np.zeros(n)
    for lag in range(1, max_lag + 1): fwd += (s0[:, :-lag] & s1[:, lag:]).sum(1); rev += (s1[:, :-lag] & s0[:, lag:]).sum(1)
    z = lambda v: (v - v.mean()) / (v.std() + 1e-9)
    sig = z(s0.sum(1)) if kind == "A" else z(fwd - rev)
    y = (rng.random(n) < 1 / (1 + np.exp(-(-2.3 + strength * sig)))).astype(int)
    return X, y


# ---------------------------------------------------------------- difficulty ladder (for the optional spiking branch)
# Each level plants ONE pattern whose cause is known and whose totals carry no signal. Levels get harder in one named way.
LADDER = {
 "L0 short pair":       dict(C=6,  T=40,  rate=.10, lag=(1, 3),  pattern="pair",   strength=1.2, flip=0.0),
 "L1 longer lags":      dict(C=6,  T=60,  rate=.10, lag=(1, 8),  pattern="pair",   strength=1.2, flip=0.0),
 "L2 long lags":        dict(C=6,  T=100, rate=.10, lag=(8, 20), pattern="pair",   strength=1.2, flip=0.0),
 "L3 many channels":    dict(C=20, T=60,  rate=.10, lag=(1, 8),  pattern="pair",   strength=1.2, flip=0.0),
 "L4 three-step chain": dict(C=10, T=60,  rate=.10, lag=(1, 6),  pattern="triple", strength=1.2, flip=0.0),
 "L5 sparse and noisy": dict(C=20, T=100, rate=.04, lag=(1, 12), pattern="triple", strength=0.9, flip=0.10),
}

def _within(src, lo, hi):
    """out[:, t] is True when `src` fired at some step in [t-hi, t-lo] (strictly earlier, lo >= 1)."""
    c = np.concatenate([np.zeros((src.shape[0], 1), int), np.cumsum(src, 1)], 1)       # c[:, k] = spikes in steps < k
    T = src.shape[1]; t = np.arange(T); a = np.clip(t - hi, 0, T); b = np.clip(t - lo + 1, 0, T)
    return (c[:, b] - c[:, a]) > 0

def make_ladder_world(level, n, seed=0):
    """Returns X (n, T, C) bool, y (n,), and the planted signal (the oracle's input). The planted signal is a z-scored forward-minus-reverse order count, so totals carry little of it (the benchmark reports how little)."""
    P = LADDER[level]; C, T, lo, hi = P["C"], P["T"], *P["lag"]; rng = np.random.default_rng(seed)
    X = rng.random((n, T, C)) < P["rate"]
    a1 = X[:, :, 1] & _within(X[:, :, 0], lo, hi)                          # channel 1 fires after channel 0
    if P["pattern"] == "pair": fwd = a1.sum(1); rev = (X[:, :, 0] & _within(X[:, :, 1], lo, hi)).sum(1)
    else: fwd = (X[:, :, 2] & _within(a1, lo, hi)).sum(1); rev = (X[:, :, 0] & _within(X[:, :, 1] & _within(X[:, :, 2], lo, hi), lo, hi)).sum(1)
    d = (fwd - rev).astype(float); sig = (d - d.mean()) / (d.std() + 1e-9)
    y = (rng.random(n) < 1 / (1 + np.exp(-(-2.3 + P["strength"] * sig)))).astype(int)
    if P["flip"]: y = np.where(rng.random(n) < P["flip"], 1 - y, y)          # label noise
    return X, y, sig
