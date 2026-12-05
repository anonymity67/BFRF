"""Mini-quiz for the Factfulness checks. 12 cases; each is scored on 9 yes/no items by CODE (not by the language model).
It tests that the checks are implemented and fire when they should; it does not test whether users decide better (that would need a user study).
The naive output is the plain headline + body, with no checks.
    python system/experiments/step6_factfulness_quiz.py   -> prints the table and writes output/step6_factfulness_quiz.csv"""
import sys, itertools, re
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bfrf.paths import data_path
from bfrf.step2_5_engine import Engine, TIER_EDGES
from bfrf.step6_explain import facts, render, render_body, finish, verify, banned_hits
from bfrf.step6_checks import THIN_LINEAGE, THIN_BIN, THIN_LEVEL, EDGE_MARGIN, run_checks, level_of

eng = Engine()
def case(name, lin, pl): return name, [1 if c == "F" else 0 for c in lin.replace(" ", "")], pl
cases = [case("first flight, brand-new provider", "", 0), case("first flight, provider with 5 launches", "", 5), case("first flight, provider with 50", "", 50), case("first flight, provider with 500", "", 500),
         case("one success, provider 1 launch", "S", 1), case("one failure, provider 1 launch", "F", 1), case("six successes, provider 6", "SSSSSS", 6),
         case("ten flights, one failure, provider 150", "SFSSSSSSSS", 150), case("four flights, two failures, provider 8", "SFSF", 8),
         case("45 flights, no failures, provider 300", "S" * 45, 300)]
# two cases built to sit near a tier line: scan small grids for q within 0.5 percentage point of an edge
found = []
for lin, pl in itertools.product(["", "S", "SS", "F", "SSS", "SFS"], range(0, 40)):
    o = [1 if c == "F" else 0 for c in lin]; q = eng.predict(o, pl)["q"]
    for e, nm in zip(TIER_EDGES, ("Low/Medium", "Medium/High", "High/Critical")):
        if abs(q - e) <= 0.004 and not any(f[0] == nm for f in found): found.append((nm, lin, pl))
for nm, lin, pl in found[:2]: cases.append(case(f"near the {nm} line ({lin or 'no flights'}, provider {pl})", lin, pl))

ITEMS = ["overall rate shown", "flight-number group with count", "provider level with count", "both sides (successes and failures)", "short-record warning when it should",
         "thin-flight-group warning when it should", "thin-level warning when it should", "near-tier-line note when it should", "all numbers traceable, no banned wording"]
def score(txt, F, pred, nflights, naive):
    T = run_checks(eng, pred, nflights); bn = T["bin_launches"]; ln = T["level_launches"]; q = pred["q"]
    near = min(abs(e - q) for e in TIER_EDGES) <= EDGE_MARGIN
    has = lambda pat: bool(re.search(pat, txt))
    want = [nflights < THIN_LINEAGE, bn < THIN_BIN, ln < THIN_LEVEL, near]
    got = [has(r"only \d+ earlier flight"), has(r"Only \d+ launches on record sit behind the"), has(r"Only \d+ launches on record sit behind provider level"), has(r"within one percentage point")]
    return [has(r"Overall: [\d.]+% of all"), has(r"Flight number: .*launches on record"), has(r"Provider level \d of 4"), has(r"of 100 flights like this one")] + [w == g for w, g in zip(want, got)] + [(not verify(txt, F)) and not banned_hits(txt)]
rows = []
for name, o, pl in cases:
    pred = eng.predict(o, pl); F = facts(pred, o, [], [], eng=eng); full = render(F)
    Fn = facts(pred, o, [], [], eng=None); naive = finish(render_body(Fn), Fn)
    a, b = score(full, F, pred, len(o), False), score(naive, F, pred, len(o), True)
    rows.append(dict(case=name, q_pct=round(100 * pred["q"], 1), checked=sum(a), naive=sum(b), **{f"c{i+1}": int(v) for i, v in enumerate(a)}))
df = pd.DataFrame(rows); out = data_path("step6_factfulness_quiz.csv"); df.to_csv(out, index=False)
print(f"{len(df)} cases x {len(ITEMS)} items\n"); print(df[["case", "q_pct", "naive", "checked"]].to_string(index=False)); print(f"\nitems passed: naive {int(df.naive.sum())}/{len(df)*len(ITEMS)}   with checks {int(df.checked.sum())}/{len(df)*len(ITEMS)}")
print("\nitems: " + "; ".join(f"{i+1}={t}" for i, t in enumerate(ITEMS)))
