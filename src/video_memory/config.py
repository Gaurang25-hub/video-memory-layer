"""Project-wide paths, the seed, the search grids and the learned numbers."""

import os
from pathlib import Path

# config.py lives in src/<package>/, so parents[2] points back to the repo root.
PROJECT_DIR = Path(__file__).resolve().parents[2]
REPORTS_DIR = PROJECT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# The arms save their answers, tracks and notes here. In Colab this is Google Drive.
# Set TOC_RES and TOC_KEY to run the CPU steps somewhere else.
RESULTS_DIR = Path(os.environ.get("TOC_RES", "/content/drive/MyDrive/toc_project/results"))
ANSWER_KEY_PATH = Path(os.environ.get("TOC_KEY", "/content/toc_bench_code/answer_final.json"))
TOC_BENCH_REPO = "https://github.com/cjzcjz666/toc_bench.git"      # TOC-Bench's own code and answer key

SPLIT_PATH = RESULTS_DIR / "split.json"
FITTED_NOTES_PATH = RESULTS_DIR / "arm4_fitted_test_notes.json"       # the learned dense notes Arm 4 gives to Qwen
ABLATION_NOTES_PATH = RESULTS_DIR / "ablation_notes.json"
ARM4_PATH = RESULTS_DIR / "arm4.jsonl"                                # Qwen's Arm 4 answers
ABLATION_QWEN_PATH = RESULTS_DIR / "arm4_ablation_qwen.jsonl"
SUMMARY_PATH = RESULTS_DIR / "learned_numbers_summary.json"
ERROR_ANALYSIS_PATH = RESULTS_DIR / "error_analysis_arm4.json"

RANDOM_STATE = 4444          # the split and the bootstrap
N_BOOT = 2000        # bootstrap rounds (whole videos are resampled)

# Grid search for the two leaving chances: 36 pairs around the hand-set 0.02 and 0.5.
R_MID = [0.005, 0.01, 0.02, 0.04, 0.08, 0.16]      # doubling
R_EDGE = [0.1, 0.2, 0.35, 0.5, 0.7, 0.9]
R_MID_WIDER = [0.16, 0.32, 0.64]                    # Arm 3's best r_mid sat on the edge of the grid, so it was widened

# Identity check: 8 values for each of the four identity numbers (the hand-set value is always one of them).
IDENTITY = {
    "tau": [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
    "w": [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0],
    "rho": [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5],
    "kappa": [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2],
}

# The numbers learned on the development half (development.py prints them).
# Arm 4 is the Arm 3 (dense) notes written with the "arm3" numbers.
# The hand-set numbers live in memory.py (the dictionary memory.P).
LEARNED = {
    "arm2": {"r_mid": 0.04, "r_edge": 0.35, "u": 254 / 1234},     # u = returns / chances to return = 0.2058
    "arm3": {"r_mid": 0.16, "r_edge": 0.5, "u": 0.2055},
}

# The parts switched off in the ablation.
PIECES = {
    "full": {},
    "no colour": {"w": 0.0},
    "no position check": {"no_position": True},
    "no backward look": {"no_backward": True},
}
