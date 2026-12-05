"""Build input/step1_launch_history.csv from the raw Launch Library 2 export. No network needed.

Step 0 (done once, needs internet; already done for the paper): `python step1_export_ll2_launches.py` pulls every previous launch from the
Launch Library 2 API and saves input/step1_raw_ll2_launches.csv. That raw file is the frozen snapshot (last launch 2026-10-27) the paper uses.
Step 1 (this script): turn the raw export into the file the engine reads. The rules are fixed:
  - keep orbital launches only: drop rows whose orbit is "Suborbital" (209 rows); rows with no orbit listed are kept
  - sort by launch time, then LL2 id
  - fail = 1 if status is "Launch Failure" or "Launch was a Partial Failure" (the 16 partial failures count as failures), else 0
  - test_demo = 1 if mission type is "Test Flight" or "Test Target"
  - provider, rocket_config and launch mass (t) are copied from the raw columns
  - failed-stage set (episodes) and cause for each failure come from input/step1_failure_labels.csv (read from the failure text and the
    hand-checked 80-record dataset; this is curated labelling, so it is stored as a table, not recomputed)
Run: python system/experiments/step1_build_launch_history.py   (writes input/step1_launch_history.csv; reproduce.py checks the result against the shipped file)
"""
import sys
from pathlib import Path
import sys as _sys; _sys.path.insert(0, str(Path(__file__).resolve().parent.parent)); from bfrf.paths import data_path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW, LAB, OUT = data_path("step1_raw_ll2_launches.csv"), data_path("step1_failure_labels.csv"), data_path("step1_launch_history.csv")
FAIL_STATUS = {"Launch Failure", "Launch was a Partial Failure"}
TEST_TYPES = {"Test Flight", "Test Target"}

r = pd.read_csv(RAW, low_memory=False)
r["t"] = pd.to_datetime(r["net"], utc=True)
d = r[r["orbit"] != "Suborbital"].sort_values(["t", "id"]).reset_index(drop=True)
d["fail"] = d["status"].isin(FAIL_STATUS).astype(int)
d["test_demo"] = d["mission_type"].isin(TEST_TYPES).astype(int)
lab = pd.read_csv(LAB).set_index("id")
d["episodes"] = d["id"].map(lab["episodes"]); d["cause"] = d["id"].map(lab["cause"])
missing = d[(d.fail == 1) & d.episodes.isna()]
extra = set(lab.index) - set(d.loc[d.fail == 1, "id"])
if len(missing) or extra: sys.exit(f"labels do not match the failures: {len(missing)} failures without a label, {len(extra)} unused labels")
out = d.rename(columns={"rocket_launch_mass_t": "launch_mass_t"})[["t", "rocket_config", "fail", "episodes", "cause", "provider", "test_demo", "launch_mass_t"]]
out.to_csv(OUT, index=False)
print(f"{len(out)} launches, {int(out.fail.sum())} failures ({int(d.status.eq('Launch was a Partial Failure').sum())} of them partial) -> {OUT.name}")
