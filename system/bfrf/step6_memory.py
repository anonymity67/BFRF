"""Episodic memory: every recorded failure kept as an episode (lineage, time, admissible stages, cause).
Used for retrieval (closest past cases) in explanations. It does NOT feed the probabilities."""
from __future__ import annotations
import pandas as pd
from .step2_5_engine import K
from . import fold

class EpisodicMemory:
    def __init__(self, history: pd.DataFrame):
        f = history[history.fail == 1].copy()
        f["stages"] = [frozenset(fold(s)) if isinstance(s, str) and s else frozenset() for s in f.episodes]
        self.f = f[f.stages.map(len) > 0].reset_index(drop=True)
    def recall(self, stages=None, lineage=None, top=3):
        d = self.f.copy(); stages = frozenset(stages or [])
        d["score"] = [(len(s & stages) / len(s | stages) if stages else 0) + (1.0 if lineage and c == lineage else 0)
                      + (0 if len(s) == K else 0.2) + t.year / 1e4 for s, c, t in zip(d.stages, d.rocket_config, d.t)]
        return d.sort_values("score", ascending=False).head(top)[["t", "rocket_config", "stages", "cause"]]
