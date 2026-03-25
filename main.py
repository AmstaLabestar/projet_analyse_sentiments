"""Simple entry point for the UVBF sentiment analysis project.

Usage:
    python main.py train
    python main.py predict "Votre texte"
    python main.py app
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def run_python(script: Path, *args: str) -> int:
    return subprocess.call([sys.executable, str(script), *args], cwd=ROOT)


def run_streamlit() -> int:
    app_path = ROOT / "src" / "app" / "app.py"
    return subprocess.call([sys.executable, "-m", "streamlit", "run", str(app_path)], cwd=ROOT)


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 1

    command = sys.argv[1].lower()

    if command == "train":
        return run_python(ROOT / "src" / "training" / "train_models.py")

    if command == "predict":
        if len(sys.argv) < 3:
            print('Usage: python main.py predict "Votre texte"')
            return 1
        return run_python(ROOT / "src" / "prediction" / "predict.py", sys.argv[2])

    if command == "app":
        return run_streamlit()

    print(__doc__)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
