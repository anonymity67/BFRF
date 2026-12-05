"""Decision support on top of the planner: which plan should the operator fly, and when does flying test flights first pay off?
The rule is written out so it can be read and challenged:
    expected total loss of a plan = expected effort lost on failures over the whole plan  +  V x P(the customer flight fails)
V is the operator's own number: how much MORE than one flight's effort the customer payload (contract, reputation, insurance excess) is worth.
The recommended plan is the one with the smallest expected total loss. For any plan the code also gives its break-even V: the payload value above which that plan beats flying the customer flight directly.
Assumptions (stated in every output): a test flight costs as much effort as a customer flight; the money spent on a flight that succeeds is not counted as a loss
(which favours testing, so the break-even is a floor); the planner's flight-number and provider-experience effects are associations from past launches, not proof that testing causes the drop.
The effort and the failure chance come from the engine. Nothing here is a prediction of what an operator will do; a person decides."""
from __future__ import annotations
from .step2_5_engine import Engine
from .step7_campaign import simulate

ASSUMPTIONS = ("Assumes a test flight costs as much effort as a customer flight and that a successful flight's cost is not a loss, which favours testing. "
               "The benefit of testing comes from the flight-number and provider-experience patterns in past launches; these are associations, not proof that testing causes the lower risk.")

def total_loss(res, V): return res["expected_effort_lost"] + V * res["p_customer_flight_fails"]

def break_even(base, other):
    """Payload value above which `other` beats `base` (flying the customer flight directly). None = it never pays (it does not lower the customer-flight failure chance)."""
    dE = other["expected_effort_lost"] - base["expected_effort_lost"]; dp = base["p_customer_flight_fails"] - other["p_customer_flight_fails"]
    if dp <= 1e-9: return None
    return max(dE / dp, 0.0)

def recommend(results, V):
    base = next(r for r in results if r["plan"] == "C"); ranked = sorted(results, key=lambda r: total_loss(r, V))
    rows = [dict(plan=r["plan"], customer_fail_pct=round(100 * r["p_customer_flight_fails"], 1), any_failure_pct=round(100 * r["p_any_failure"], 1), effort_lost_pct=round(100 * r["expected_effort_lost"], 1),
                 total_loss=round(total_loss(r, V), 3), break_even_V=(None if r["plan"] == "C" else (lambda b: None if b is None else round(b, 2))(break_even(base, r)))) for r in results]
    margin = total_loss(base, V) - total_loss(ranked[0], V)
    return dict(best=ranked[0]["plan"], V=V, rows=rows, margin=round(margin, 3))

def render(rec):
    L = [f"DECISION SUPPORT  |  customer payload worth {rec['V']:g} extra flight-efforts  |  recommended plan: {rec['best']}" + (f" (gain over flying the customer flight directly: {rec['margin']:g} flight-efforts; a close call)" if rec['best'] != 'C' and rec['margin'] < 0.05 else (f" (gain over flying the customer flight directly: {rec['margin']:g} flight-efforts)" if rec['best'] != 'C' else "")), "plan | customer flight fails | any flight fails | expected effort lost | total expected loss | pays off if payload value is above"]
    for r in rec["rows"]:
        be = "-" if r["break_even_V"] is None and r["plan"] != "C" else ("(direct)" if r["plan"] == "C" else f"{r['break_even_V']:g}")
        L.append(f"{r['plan']} | {r['customer_fail_pct']}% | {r['any_failure_pct']}% | {r['effort_lost_pct']}% of one flight's effort | {r['total_loss']:g} | {be}")
    return "\n".join(L) + "\n" + ASSUMPTIONS

class Advisor:
    """Holds one vehicle's story and updates it as real outcomes arrive (the feedback loop): advise -> fly -> observe -> advise again."""
    def __init__(self, eng: Engine | None = None, lineage=(), provider_launches=None):
        self.eng = eng or Engine(); self.lineage = list(lineage); self.pl = len(self.lineage) if provider_launches is None else int(provider_launches); self.log = []
    def predict(self): return self.eng.predict(self.lineage, self.pl)
    def advise(self, V, plans=("C", "TC", "TTC", "TTTC"), n_sims=20000):
        plans = tuple(dict.fromkeys(("C",) + tuple(plans)))
        res = [simulate(self.eng, self.lineage, p, n_sims=n_sims, provider_launches=self.pl) for p in plans]; rec = recommend(res, V); p = self.predict()
        rec.update(next_flight_failure_pct=round(100 * p["q"], 1), tier=p["tier"], flights_so_far=len(self.lineage), provider_launches=self.pl); self.log.append(rec); return rec
    def observe(self, failed: bool):
        """Record what actually happened on the flight just flown. The vehicle's own record and the provider's experience move; the global curve is refitted only when you rebuild the engine on new history."""
        self.lineage.append(1 if failed else 0); self.pl += 1; return self.predict()
