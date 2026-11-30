"""Run a stage of the E6b frozen-candidate audit in its configured workspace."""

import argparse
from pathlib import Path

from . import answer_review, bank, quantity_review, question_review


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    stages.add_parser("bank", help="Recover the 200 frozen E1 groups").set_defaults(
        action=bank.build_bank
    )
    score = stages.add_parser("score", help="Score candidates and prepare blinded readings")
    score.add_argument("panel", nargs="?", default="archive", help="Panel directory name")
    score.set_defaults(action=answer_review.score_answers)
    reading = stages.add_parser("lock-answers", help="Reconcile the two independent readings")
    reading.add_argument("panel", nargs="?", default="archive", help="Panel directory name")
    reading.add_argument("--from-archive", type=Path, metavar="DIRECTORY",
                         help="Restore ID-only readings after verifying the original review packet")
    numeric = stages.add_parser("analyze", help="Compute the equal-budget numeric results")
    numeric.add_argument("panel", help="Panel directory name")
    for command, module in (
        ("review-questions", question_review),
        ("review-quantities", quantity_review),
    ):
        actions = stages.add_parser(command).add_subparsers(dest="operation", required=True)
        for name, action in (("prepare", module.prepare), ("arbitrate", module.arbitrate),
                             ("lock", module.lock)):
            actions.add_parser(name).set_defaults(action=action)
        if command == "review-quantities":
            actions.add_parser("summarize", help="Recompute outcomes with unit/object judgments")
    compare = stages.add_parser("compare", help="Apply frozen exclusions and compute both endpoints")
    compare.add_argument("panel", choices=("screened", "precautionary"))
    args = parser.parse_args()
    if args.stage == "lock-answers":
        return answer_review.lock_answers(args.panel, from_archive=args.from_archive)
    if hasattr(args, "action"):
        if hasattr(args, "panel"):
            return args.action(args.panel)
        return args.action()
    if args.stage == "analyze":
        from .metrics import analyze

        return analyze(args.panel)
    from . import sensitivity

    if args.stage == "compare":
        return sensitivity.compare(args.panel)
    return sensitivity.summarize_quantities()


if __name__ == "__main__":
    raise SystemExit(main())
