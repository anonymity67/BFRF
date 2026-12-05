"""BFRF: episodic launch-risk sandbox following the NeuXPRISM module layout.
Every number comes from past launches; modules carry their own forward-test evidence (see step8_modules.py).
Five episodes. The launch file keeps its finer raw labels E0-E6; RAW_TO_EPISODE folds them: E0+E1 -> E1 (pad and liftoff), E5+E6 -> E5 (orbit insertion and payload deployment).
Reason: E0, E1 and E6 each hold only 2 to 4 failures with a recorded single stage; merged, the five episodes hold 8, 20, 12, 36 and 23."""
EPISODES = ["E1", "E2", "E3", "E4", "E5"]
EPISODE_NAMES = {"E1": "Pad & liftoff", "E2": "First-stage ascent", "E3": "Staging", "E4": "Upper-stage burn", "E5": "Orbit insertion & deployment"}
RAW_TO_EPISODE = {"E0": "E1", "E1": "E1", "E2": "E2", "E3": "E3", "E4": "E4", "E5": "E5", "E6": "E5"}
def fold(label):
    """'E0|E1|E4' (raw labels) -> ('E1', 'E4') (the five episodes). A failure with no recorded stage stays 'could be any'."""
    return tuple(sorted({RAW_TO_EPISODE[x] for x in str(label).split("|") if x in RAW_TO_EPISODE}))
