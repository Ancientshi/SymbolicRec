"""Check the published tables without raw data, or compare them with a fresh run."""

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from symbolicrec.results import verify


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, nargs="?", help="Optional run directory to compare")
    verify(parser.parse_args().run)
