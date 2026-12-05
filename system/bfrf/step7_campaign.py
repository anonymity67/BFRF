"""Campaign comparison: simulate a fixed sequence of flights from the lineage posterior.
'T' = test flight, 'C' = customer flight. A T flight is flagged test/demo in the logistic readout (candidate factor), so it is riskier than a C flight
at the same flight number; the provider's experience grows by one with every flight in the plan.
No assumption about fixes or stand-down (the data do not support one)."""
from __future__ import annotations
import numpy as np
from .step2_5_engine import Engine, hazards_from, K

def flight_q(eng, n, r, ratio, prov, test):
    """Failure chance of one flight for each draw of the lineage factor r. The readout is calibrated at the point estimate (ratio), so the draws are
    rescaled to average exactly the point-estimate probability: the spread across draws is kept, and the plan matches the headline number."""
    qs = eng.readout(np.clip(eng.p_curve(n) * r, 1e-4, .95), prov, test)
    point = eng.readout(np.clip(eng.p_curve(n) * ratio, 1e-4, .95), prov, test)[0]
    return np.clip(qs * point / qs.mean(), 1e-4, .95)

def simulate(eng: Engine, outcomes, plan: str, n_sims=20000, seed=0, provider_launches=None):
    rng = np.random.default_rng(seed); st = eng.lineage_state(outcomes)
    r = rng.gamma(st["shape"], 1.0 / st["rate"], n_sims)           # latent lineage factor ~ Gamma posterior
    n0 = st["n"]; pl0 = n0 if provider_launches is None else int(provider_launches); fails = np.zeros(n_sims); eff = np.zeros(n_sims); cust_fail = np.zeros(n_sims); n_cust = 0
    tests_ok = np.ones(n_sims, bool); cust_fail_ok = np.zeros(n_sims, bool)
    for j, kind in enumerate(plan):
        q = flight_q(eng, n0 + j + 1, r, st["ratio"], pl0 + j, 1 if kind == "T" else 0); fail = rng.random(n_sims) < q
        stage = rng.choice(K, n_sims, p=eng.pi)                    # stage of failure ~ pooled profile
        fails += fail; eff += fail * eng.w[stage]
        if kind == "C":
            cust_fail = np.maximum(cust_fail, fail); n_cust += 1
            if n_cust == 1: cust_fail_ok = fail & tests_ok; ok_mass = tests_ok.copy()
        if kind == "T": tests_ok &= ~fail
    any_fail = fails > 0
    cond = float(cust_fail_ok.sum() / max(ok_mass.sum(), 1)) if n_cust else None
    return dict(plan=plan, flights=len(plan), p_customer_flight_fails=float(cust_fail.mean()) if n_cust else None,
                p_customer_fails_if_tests_pass=cond, p_any_failure=float(any_fail.mean()), expected_failures=float(fails.mean()),
                expected_effort_lost=float(eff.mean()),
                interval_customer=tuple(np.percentile(flight_q(eng, n0 + plan.index("C") + 1, r, st["ratio"], pl0 + plan.index("C"), 0), [5, 95]).round(4)) if n_cust else None)
