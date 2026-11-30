"""Recompute E6 matched-pair and fixed-budget results from a frozen set of four answers."""
import argparse
import json
from pathlib import Path

from .selection.replay import (
    FLAGGED, RULES, audit_probabilities, keyed_rows, matched, natural, numeric_truth,
    reference_feature, score_group,
)

__all__ = [
    "FLAGGED", "RULES", "audit_probabilities", "keyed_rows", "matched", "natural",
    "numeric_truth", "reference_feature", "score_group", "main",
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=("matched", "natural"))
    parser.add_argument("directory", type=Path, help="extracted study or natural panel directory")
    args = parser.parse_args()
    analyze = matched if args.study == "matched" else natural
    print(json.dumps(analyze(args.directory), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
