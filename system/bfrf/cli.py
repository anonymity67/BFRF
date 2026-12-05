import argparse, json
from .step2_5_engine import Engine
from .step7_campaign import simulate
from .step6_memory import EpisodicMemory
from .step6_explain import facts, render, verify
from .step8_modules import table
from . import EPISODES

def main(argv=None):
    a = argparse.ArgumentParser(description="BFRF demo")
    a.add_argument("--lineage", default="", help='earlier flights oldest first, S=success F=failure, e.g. "S F S"')
    a.add_argument("--plans", default="C;TTTC", help="semicolon-separated plans, T=test flight C=customer flight")
    a.add_argument("--provider-launches", type=int, default=None, help="launches the provider has flown so far (default: the vehicle's own earlier flights)"); a.add_argument("--cost-split", default=None, help="your cost split: 5 numbers, E1..E5, the share of total effort already spent when each stage is reached (0 to 1, rising), e.g. 0.05,0.3,0.45,0.85,1"); a.add_argument("--no-candidates", action="store_true", help="switch off candidate factors (test/demo flag)"); a.add_argument("--as-of", default=None); a.add_argument("--modules", action="store_true")
    a.add_argument("--payload-value", type=float, default=None, help="how many extra flight-efforts the customer payload is worth; gives a recommended plan and break-even table")
    r = a.parse_args(argv)
    if r.modules:
        for row in table(): print(" | ".join(row))
        return
    out = [1 if c == "F" else 0 for c in r.lineage.replace(" ", "").upper()]
    eng = Engine(as_of=r.as_of, candidates=() if r.no_candidates else ("test_demo",), cost_split=r.cost_split); pred = eng.predict(out, r.provider_launches)
    plans = [simulate(eng, out, p, provider_launches=r.provider_launches) for p in r.plans.split(";") if p]
    mem = EpisodicMemory(eng.h); top = [EPISODES[i] for i in range(len(EPISODES)) if pred["stage_share"][i] == pred["stage_share"].max()]
    recalled = [dict(date=str(x.t.date()), lineage=x.rocket_config, stages="/".join(sorted(x.stages))) for x in mem.recall(top).itertuples()]
    F = facts(pred, out, plans, recalled, eng=eng); txt = render(F)
    print(txt)
    if r.payload_value is not None or len(plans) > 1:
        from .step7_decision import recommend, render as drender
        base = [x for x in plans if x["plan"] == "C"] or [simulate(eng, out, "C", provider_launches=r.provider_launches)]
        allp = base + [x for x in plans if x["plan"] != "C"]; print("\n" + drender(recommend(allp, r.payload_value if r.payload_value is not None else 0.0)) + ("" if r.payload_value is not None else "\n(no payload value given, so V = 0 was used above; read the break-even column.)"))
    print("\nStage shares of failure:", {e: round(float(s), 2) for e, s in zip(EPISODES, pred["stage_share"])})
    print("Closest past failures:", recalled); print("Numbers not traceable to facts:", verify(txt, F) or "none")
if __name__ == "__main__": main()
