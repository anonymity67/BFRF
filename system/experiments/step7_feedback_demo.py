"""Feedback loop on a FICTIONAL new vehicle (shows the mechanics, not a real vehicle): advise -> fly -> observe the real outcome -> advise again.
    python system/experiments/step7_feedback_demo.py [payload_value]     (default 3 = the customer payload is worth 3 extra flight-efforts)"""
import sys, warnings; from pathlib import Path
warnings.filterwarnings("ignore"); sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bfrf.step7_decision import Advisor
V = float(sys.argv[1]) if len(sys.argv) > 1 else 3.0; adv = Advisor(lineage=[], provider_launches=0)
for step, outcome in enumerate([None, False, False, True]):
    if outcome is not None: adv.observe(outcome)
    r = adv.advise(V, plans=("C", "TC", "TTC")); story = "".join("F" if x else "S" for x in adv.lineage) or "(none yet)"
    print(f"\nStep {step}: flights so far {story}; provider launches {adv.pl}\n  next flight failure chance {r['next_flight_failure_pct']}% ({r['tier']});  recommended plan: {r['best']}")
    for row in r["rows"]: print(f"    {row['plan']:4s} customer flight fails {row['customer_fail_pct']:5.1f}%  expected effort lost {row['effort_lost_pct']:5.1f}%  pays off if payload value > {row['break_even_V'] if row['plan'] != 'C' else '(direct)'}")
