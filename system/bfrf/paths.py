"""Where BFRF reads and writes. The project root holds input/ (the launch record and fixed inputs), system/ (this code) and output/ (every result).
data_path(name) returns input/<name> for the inputs and output/<name> for everything a script writes."""
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
INPUT, OUTPUT = ROOT / "input", ROOT / "output"
INPUT_FILES = {"step1_raw_ll2_launches.csv", "step1_launch_history.csv", "step1_failure_labels.csv", "step5_loss_weights.csv", "step5_loss_scalars.csv"}
def data_path(name):
    name = str(name)
    return INPUT / name if (name in INPUT_FILES) else OUTPUT / name
