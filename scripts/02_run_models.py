"""Compatibility entry point for run_project.py evaluate."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from run_project import main


if __name__ == "__main__":
    args = sys.argv[1:]
    args = [arg for arg in args if arg != "--include-mlp"]
    main(["evaluate", *args])
