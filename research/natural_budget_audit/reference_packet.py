"""Outcome-blind, complete reference review after two unit ambiguities were identified in the legacy frozen panel."""

import random
from number_controls import records
from natural_bank import BASE, official_test, write_rows, write_json


def main():
    root = BASE / "reference-review"
    root.mkdir()
    src = official_test()
    qs = list(records(BASE / "archive/questions.jsonl"))
    rng = random.Random(2026112831)
    rng.shuffle(qs)
    rows = []
    mapping = []
    for i, r in enumerate(qs, 1):
        ref = src[int(r["q"].split(":")[1])]
        assert ref["question"].strip() == r["question"]
        rows.append(dict(i=i, question=ref["question"], completion=ref["answer"]))
        mapping.append(dict(i=i, q=r["q"]))
    write_json(
        root / "protocol.json",
        dict(
            scope="Recheck the entire historical 200-prompt panel independently of scores after two concerns emerged. Retain the pre-specified 200-item results and additionally compute an outcome-blind question-screened sensitivity analysis. No original question or official label is edited or replaced.",
            trigger_exclusions={
                "test:988": "Counts shoes in question; reference counts purchasable pairs.",
                "test:1208": "Transaction-wide vs per-copy purchase/profit lacks a specified quantity; unit interpretation affects the diagnosis.",
            },
            review="Only question and official worked answer shown in shuffled order to two independent readers. Identify material contradiction, erroneous gold, missing condition with a defensible alternative outcome, or inconsistent unit/object. Conventional textbook assumptions, harmless prose/arithmetic artifacts not changing the requested value, and alternative derivations alone do not warrant exclusion. Concrete disagreements are adjudicated on the reference texts before joining with any scores; do not scan further answer cohorts.",
            decision="Freeze excluded IDs and reasons before recomputing any filtered statistic. Apply the same exclusions to all fixed policies, including both endpoints. No replacements.",
        ),
    )
    write_rows(root / "review.jsonl", rows)
    write_rows(root / "key.jsonl", mapping)
    print(len(rows), "masked source questions and references")


if __name__ == "__main__":
    main()
