"""Writes output/step5_episode_profile.csv: the two numbers per episode that Fig 1 (b) and (c) draw.
    python system/experiments/step5_episode_profile.py
share_of_failures = pooled stage profile (EM estimate from the 124 failures that record their phase, folded to five episodes; sums to 1).
effort_if_fail    = effort lost if that episode fails, from the default time-based pattern (input/step5_loss_weights.csv, input/step5_loss_scalars.csv); a startup replaces it with its own cost split."""
import sys, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT))
from bfrf.paths import data_path
from bfrf.step2_5_engine import Engine
from bfrf import EPISODES, EPISODE_NAMES
e = Engine()
d = pd.DataFrame({"episode": EPISODES, "name": [EPISODE_NAMES[k] for k in EPISODES], "share_of_failures": e.pi / e.pi.sum(), "effort_if_fail": e.w}).round(4)
out = data_path("step5_episode_profile.csv"); d.to_csv(out, index=False); print(d.to_string(index=False)); print("wrote", out)
