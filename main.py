"""Project entry point for the AI-Driven Cyber Threat Awareness and Detection Prototype."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"

PIPELINE_SCRIPTS = [
    "data_analysis.py",
    "train_ml_model.py",
    "train_dl_model.py",
    "compare_models.py",
    "ethical_analysis.py",
]


def main() -> None:
    """Run the full analysis, model training, comparison, and ethical evaluation pipeline."""
    for script in PIPELINE_SCRIPTS:
        script_path = SRC / script
        print(f"\n>>> Running {script}...")
        subprocess.run([sys.executable, str(script_path)], check=True)


if __name__ == "__main__":
    main()
