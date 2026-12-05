"""Explanation layer. The probabilities are fixed by the engine; the language layer only words them.
render() is a deterministic template; slm_prompt() builds the prompt a small language model would receive.
verify() rejects any wording whose numbers are not in the facts."""
import re
from . import EPISODE_NAMES, EPISODES
from .step6_checks import run_checks, render_checks
DISCLAIMER = ("This estimate is based only on publicly recorded orbital launches (Launch Library 2, 1962-2026). "
              "It is not a certification, not an engineering assessment, and it cannot say which fix would help. "
              "Treat it as one input to your own review.")

CAUTION = ("Caution: risk falls with flight number in past data partly because programmes that fail early are often cancelled, "
           "so later flights describe the vehicles that kept flying. Test flights are treated as riskier than customer flights because launches recorded "
           "as tests or demonstrations failed more often; this is a candidate factor still being checked.")
GLOSSARY = ("In plain terms: the failure chance and the tier come from past launches; expected effort lost is the failure chance times the share of "
            "the flight's effort lost if it fails, which depends on the cost split (yours if you entered one, otherwise a default based on time through the flight, partly assumed); the lineage factor compares "
            "this vehicle's own record with a typical vehicle (above one means a worse record, below one a better one); "
            "E1 is pad and liftoff, E2 first-stage ascent, E3 staging, E4 the upper-stage burn and E5 orbit insertion and payload deployment.")

FIRST_FLIGHT_NOTE = ("* No flight history was entered, so this is a starting estimate for a first flight by a provider with {prov} earlier launch(es). "
                     "It describes such flights in general, not your vehicle in particular.")

def finish(body, F, caution=False):
    """Code, not the model, writes the headline, the caution, the glossary, the first-flight note and the disclaimer."""
    new = F["n_prior_flights"] == 0
    head = (f"FAILURE CHANCE {F['next_flight_failure_pct']}%{'*' if new else ''}  |  TIER {F['tier'].upper()} ({F['tier_band']})  |  "
            f"EXPECTED EFFORT LOST {F['risk_score']}% of this flight's effort ({F['effort_source']})")
    parts = [head, body.strip()]
    if F.get("checks"): parts.append(render_checks(F["checks"]))
    if caution and any("T" in p["plan"] for p in F["plans"]): parts.append(CAUTION)
    parts.append(GLOSSARY)
    if new: parts.append(FIRST_FLIGHT_NOTE.format(prov=F["provider_launches"]))
    if F["provider_launches"] == 0: parts.append(FIRST_PROVIDER_NOTE.format(**F["first_provider"]))
    parts.append(DISCLAIMER)
    return "\n\n".join(parts)

TIER_ORDER = ("Low", "Medium", "High", "Critical")
def tier_band(tier):
    from .step2_5_engine import TIER_EDGES
    e = [round(100 * x, 1) for x in TIER_EDGES]
    return {"Low": f"failure chance below {e[0]}%", "Medium": f"failure chance {e[0]}% to {e[1]}%", "High": f"failure chance {e[1]}% to {e[2]}%", "Critical": f"failure chance above {e[2]}%"}[tier]

FIRST_PROVIDER_NOTE = ("Note: this provider has no earlier launches. Among {n} such first launches since {since}, {f} failed, about {pct}%, which is higher than the model's "
                       "estimate for them; treat the failure chance as a lower guide here.")

def facts(pred, lineage_outcomes, plans=None, recalled=None, eng=None):
    top = max(range(len(EPISODES)), key=lambda k: pred["stage_share"][k])
    return dict(risk_score=round(pred["risk_score"], 1), tier=pred["tier"], tier_band=tier_band(pred["tier"]), first_provider=dict(n=41, f=17, pct=41, since=2000), effort_source=pred.get("effort_source", "the default time-based pattern"),
                effort_by_stage={e: round(100 * float(pred["effort_by_stage"][i])) for i, e in enumerate(EPISODES) } if "effort_by_stage" in pred else {}, n_prior_flights=len(lineage_outcomes), n_prior_failures=int(sum(lineage_outcomes)), provider_launches=int(pred.get("provider_launches", len(lineage_outcomes))),
                next_flight_failure_pct=round(100 * pred["q"], 1), baseline_pct=round(100 * pred["q_curve"], 1),
                lineage_factor=round(pred["ratio"], 2), top_stage=EPISODES[top], top_stage_name=EPISODE_NAMES[EPISODES[top]],
                top_stage_share_pct=round(100 * pred["stage_share"][top]),
                checks=(run_checks(eng, pred, len(lineage_outcomes)) if eng is not None else None),
                effort_lost_if_fail_pct=round(100 * pred["effort_if_fail"]),
                plans=[dict(p, customer_flight_fail_pct=(round(100 * p["p_customer_flight_fails"], 1) if p["p_customer_flight_fails"] is not None else None),
                            tests_before=(p["plan"].index("C") if "C" in p["plan"] else None))
                       for p in (plans or [])], recalled=recalled or [])

def render_body(F):
    st = "; ".join(f"{e} ({EPISODE_NAMES[e]}) {v}%" for e, v in F["effort_by_stage"].items())
    s = (f"Tier {F['tier']} ({F['tier_band']}). Across {F['n_prior_flights']} earlier flights with {F['n_prior_failures']} failure(s), the next flight carries about "
         f"{F['next_flight_failure_pct']}% failure risk, against {F['baseline_pct']}% for a typical vehicle at this flight number "
         f"(lineage factor {F['lineage_factor']}), allowing for the provider having flown {F['provider_launches']} launch(es) so far; "
         f"providers with fewer launches fail more often. If it fails, the most likely stage is {F['top_stage']} ({F['top_stage_name']}), "
         f"about {F['top_stage_share_pct']}% of failures across all past launches (an industry-wide pattern, not this vehicle's own record). "
         f"Using {F['effort_source']}, the share of effort lost if it fails at each point is: {st}; averaged over where failures usually happen, "
         f"about {F['effort_lost_if_fail_pct']}%. Expected effort lost on this flight: {F['risk_score']}% of its effort. ")
    for p in F["plans"]:
        if p["p_customer_flight_fails"] is not None:
            when = ("the customer flight is the next flight" if p["tests_before"] == 0
                    else f"the customer flight comes after {p['tests_before']} test flight(s)")
            s += (f"Plan {p['plan']}: {when} and fails with about {p['customer_flight_fail_pct']}% chance"
                  + ("" if p["tests_before"] == 0 else f" ({round(100*p['p_customer_fails_if_tests_pass'],1)}% if every earlier flight in the plan succeeds)")
                  + f"; {round(p['expected_failures'],2)} failures expected across all {p['flights']} flight(s) in the plan. ")
    if any("T" in p["plan"] for p in F["plans"]):
        s += CAUTION + " "
    return s.strip()

def render(F):
    return finish(framing_default(F) + "\n\n" + render_body(F), F)

def allowed_numbers(F):
    out = set()
    def walk(x):
        if isinstance(x, dict): [walk(v) for v in x.values()]
        elif isinstance(x, (list, tuple)): [walk(v) for v in x]
        elif isinstance(x, str): out.update(re.findall(r"\d+(?:\.\d+)?", x))
        elif isinstance(x, (int, float)): out.update({str(x), str(round(x, 1)), str(round(x, 2)), str(int(round(x))), str(round(100 * x, 1)), str(round(100 * x, 2)), str(round(100 * x, 3)), str(round(x, 3))})
    walk(F); return out

def verify(text, F):
    ok = allowed_numbers(F); bad = [m for m in re.findall(r"(?<![A-Za-z\d.])\d+(?:\.\d+)?", text.replace(DISCLAIMER, "").replace(GLOSSARY, "").replace(CAUTION, "")) if m not in ok and m.rstrip("0").rstrip(".") not in ok]
    return bad            # empty list = every number is traceable to the facts

def slm_prompt(F, feedback=""):
    return ("You explain launch-risk results to a startup founder in plain words, in under 130 words, plain text, no lists. Write it in your own words.\n"
            "Rules: use ONLY numbers that appear in FACTS and copy them exactly as written (no rounding, no new numbers). "
            "Mention: the risk score, the tier, the next-flight failure percentage, whether it is above or below baseline_pct, "
            "and the likeliest failure stage. "
            "For EACH entry in plans, state its customer_flight_fail_pct. "
            "Never promise an outcome or call a flight safe. If you want to hedge, write that it is an estimate, not a promise. Avoid the word guarantee entirely. "
            "Do not write a caution, a glossary or a disclaimer; they are added for you.\n\n"
            f"FACTS: {F}\n"
            + (f"YOUR PREVIOUS ANSWER WAS REJECTED: {feedback} Fix it.\n" if feedback else "") + "ANSWER:")

BANNED = ("guarantee", "certif", "completely safe", "no risk", "will succeed", "will fail", "definitely", "doomed", "catastroph", "disaster")
def problems(text, F):
    p = []; bad = verify(text, F)
    if bad: p.append("numbers not in FACTS: " + ", ".join(bad))
    for need in (str(F["risk_score"]), F["tier"], str(F["next_flight_failure_pct"])):
        if need not in text: p.append(f"missing {need}")
    for pl in F["plans"]:
        v = pl.get("customer_flight_fail_pct")
        if v is not None and str(v) not in text: p.append(f"missing plan {pl['plan']} figure {v}")
    low = re.sub(r"\b(not|no|never|cannot|can't|don't|doesn't)\s+(a\s+|an\s+|the\s+)?(guarantee\w*|certif\w*)", "", text.lower())
    p += [f"banned wording '{b}'" for b in BANNED if b in low]
    return p


# ---- option B: the code writes every fact; the model writes ONE short framing sentence with no numbers
def direction_key(F):
    if F["n_prior_flights"] == 0: return "new"
    r = F["lineage_factor"]
    return "lower" if r < 0.9 else "higher" if r > 1.1 else "typical"

DIR_PHRASE = {"new": "a typical starting estimate, because no flights have been entered", "lower": "lower than typical",
              "higher": "higher than typical", "typical": "close to typical"}
DIR_WORDS = {"new": ("starting", "typical", "average", "new", "estimate"), "lower": ("lower", "below", "better"),
             "higher": ("higher", "above", "worse", "elevated"), "typical": ("typical", "average", "close", "similar")}
DIR_DEFAULT = {"new": "There is no flight history yet, so this is the typical starting estimate for a new vehicle.",
               "lower": "This vehicle's record looks better than typical, so its risk looks lower than average.",
               "higher": "This vehicle's record looks worse than typical, so its risk looks higher than average.",
               "typical": "This vehicle's risk looks close to typical."}

def framing_default(F): return DIR_DEFAULT[direction_key(F)]

def banned_hits(text):
    low = re.sub(r"\b(not|no|never|cannot|can't|don't|doesn't)\s+(a\s+|an\s+|the\s+)?(guarantee\w*|certif\w*)", "", text.lower())
    return [b for b in BANNED if b in low]

def framing_problems(text, F):
    p = []
    if not text.strip(): return ["empty answer"]
    if re.search(r"\d", text) or "%" in text or "percent" in text.lower(): p.append("no digits or percentages allowed")
    if len(text.split()) > 45: p.append("longer than 45 words")
    if not any(w in text.lower() for w in DIR_WORDS[direction_key(F)]): p.append("must say the risk looks " + DIR_PHRASE[direction_key(F)])
    return p + [f"banned wording '{b}'" for b in banned_hits(text)]

def framing_prompt(F, feedback=""):
    return ("Write ONE friendly sentence (at most 30 words) for a startup founder. It must say that this vehicle's risk looks "
            f"{DIR_PHRASE[direction_key(F)]}. Plain words only: no digits, no percentages, no lists, no promises. "
            "If you want to hedge, say it is an estimate, not a promise. Avoid the word guarantee. Output only the sentence.\n"
            + (f"YOUR PREVIOUS ANSWER WAS REJECTED: {feedback} Fix it.\n" if feedback else "") + "SENTENCE:")
