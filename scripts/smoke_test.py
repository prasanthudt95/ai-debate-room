"""Live smoke test: one real call to a configured model.

Usage (from the project root, with your key in .env):
    python scripts/smoke_test.py gpt-4o-mini
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.main import main  # noqa: E402

if __name__ == "__main__":
    model_id = sys.argv[1] if len(sys.argv) > 1 else "gpt-4o-mini"
    sys.exit(main(["ping", model_id, *sys.argv[2:]]))
