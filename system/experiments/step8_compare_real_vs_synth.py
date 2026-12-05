"""Side-by-side: REAL file vs its synthetic twins. Prints descriptive stats, whether the sandbox recovers the planted readout, and what the gate does on each.
    python system/experiments/step8_compare_real_vs_synth.py"""
import sys, numpy as np, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT))
from bfrf.paths import data_path
from bfrf.step2_5_engine import Engine
from bfrf.step8_gate import gate
files = {"REAL": data_path("step1_launch_history.csv"), "SYNTH totals": data_path("step8_synthetic") / "launch_history_synth_totals.csv", "SYNTH rich": data_path("step8_synthetic") / "launch_history_synth_rich.csv"}
rows = {}; engs = {}
for k, f in files.items():
    h = pd.read_csv(f, parse_dates=["t"]).sort_values("t", kind="stable").reset_index(drop=True); e = Engine(history=h); engs[k] = e
    first = h.groupby("rocket_config").cumcount() == 0; late = h.t.dt.year >= 2000
    rows[k] = {"launches": len(h), "failures": int(h.fail.sum()), "failure rate %": round(100 * h.fail.mean(), 2), "first-flight failure %": round(100 * h.fail[first].mean(), 1),
               "flagged test/demo failure %": round(100 * h.fail[h.test_demo == 1].mean(), 1), "2000+ failures": int(h.fail[late].sum()),
               "readout: chain": round(e.readout_w[1], 3), "readout: provider 1-9": round(e.readout_w[2], 3), "readout: provider 10-99": round(e.readout_w[3], 3), "readout: provider 100+": round(e.readout_w[4], 3), "readout: test flag": round(e.readout_w[5], 3)}
print(pd.DataFrame(rows).to_string()); print("\nreadout fitted on REAL:", np.round(engs["REAL"].readout_w, 3), "(the synthetic twins were planted with the smooth provider curve; see step8_make_synthetic_world.py)")
X = np.load(data_path("step8_synthetic") / "synth_rich_streams.npz")["X"]; h = pd.read_csv(files["SYNTH rich"], parse_dates=["t"]).sort_values("t", kind="stable")
print("\nGate on the rich world (7,240 launches with event streams):"); r = gate(X, h.fail.values.astype(int)); print({k: v for k, v in r.items() if not hasattr(v, "shape")} if isinstance(r, dict) else r)
print("Gate on the REAL file: no event streams exist, so the gate returns rung 1 (logistic on totals).")
