"""Alias for 'python -m main plot ...' - same flags, same figure.

    python vistualizer.py --runs 2026-12-18-a 2026-12-18-g --reference bigram=2.551
    python vistualizer.py --runs artifacts/runs --init-loss --output artifacts/plots/all.png

Run it with the project venv, like every other entry point.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from main import main

if __name__ == "__main__":
    sys.argv = [sys.argv[0], "plot", *sys.argv[1:]]
    main()
