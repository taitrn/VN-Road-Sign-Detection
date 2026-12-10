"""Freeze the experiment before explicitly evaluating its previously exposed test set."""
from __future__ import annotations
import argparse
import sys
from pathlib import Path

repo_root = Path(__file__).resolve().parents[1]
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from vn_tsd.pipelines.yolo.protocol import lock_run_protocol


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--note", required=True, help="Validation selection rule and frozen design")
    args = parser.parse_args(argv)
    print(lock_run_protocol(args.run_dir, note=args.note))


if __name__ == "__main__":
    main()
