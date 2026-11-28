"""Masked follow-up of explicit final quantity or unit, prompted by two reader notes."""

import json
import random
from fractions import Fraction
from natural_bank import BASE, write_json, write_rows
from number_controls import records


def main():
    ds = BASE / "archive"
    dest = BASE / "quantity-review"
    dest.mkdir()
    protocol = dict(
        status="Exploratory follow-up after the numeric endpoint and after two blind readers noted an explicitly wrong quantity/unit. Does not change the primary endpoint or gate.",
        scope="Census of the historical bank's numerically successful responses, plus a random masked sample of up to 80 numerically unsuccessful distinct responses as decoys. The decoys are not a complete survey of alternate-unit correct answers. All appearances of identical question/text share a reading.",
        reference="Two independent readers see only the question and full response in shuffled order. They do not see official answers, numeric-success flags, model grader verdicts or each other's labels. Mark a definite target error only for a final numeric claim explicitly bound to a different entity, unit, population, time span, direction or requested quantity. The closing tag can inherit the clearly asserted referent of the immediately preceding conclusion. Do not grade reasoning/arithmetic, subject matter plausibility or ordinary untyped final numbers. Uncertain object bindings are reported separately; only clear differences require primary adjudication. Equivalent units and zero conversions are handled separately.",
        analysis="Apply additional exclusions among originally numerically successful responses with definite target errors under the blinded review. Quantify false awards, four-answer selection and budget policies under this sensitivity endpoint. Numeric-wrong responses remain unsuccessful; do not claim exhaustive process correctness. Report the relation to pre-generation flags descriptively. No new generation is authorized by this secondary analysis alone.",
    )
    write_json(dest / "protocol.json", protocol)
    meta = {r["q"]: r for r in records(ds / "questions.jsonl")}
    text = {(r["q"], r["j"]): r["text"] for r in records(ds / "answers.jsonl")}
    labels = {r["i"]: r["declared"] for r in records(ds / "adjudicated.jsonl")}
    groups = {}
    for r in records(ds / "scores.jsonl"):
        val = labels[r["read_id"]] if r["read_id"] is not None else r["literal"]
        right = val not in ("?", "NA") and Fraction(val) == Fraction(meta[r["q"]]["gold"])
        k = (r["q"], text[r["q"], r["j"]])
        if k not in groups:
            groups[k] = dict(right=right, members=[])
        assert groups[k]["right"] == right
        groups[k]["members"].append(r["j"])
    positives = sorted(k for k, v in groups.items() if v["right"])
    negatives = sorted(k for k, v in groups.items() if not v["right"])
    rng = random.Random(2026112819)
    chosen = positives + rng.sample(negatives, min(80, len(negatives)))
    rng.shuffle(chosen)
    rows = []
    key = []
    for i, (q, t) in enumerate(chosen, 1):
        rows.append(dict(i=i, question=meta[q]["question"], completion=t))
        key.append(dict(i=i, q=q, **groups[q, t]))
    write_rows(dest / "review.jsonl", rows)
    write_rows(dest / "key.jsonl", key)
    print(
        json.dumps(
            dict(
                masked_distinct=len(rows),
                numeric_successful_distinct=len(positives),
                decoys=len(rows) - len(positives),
            )
        )
    )


if __name__ == "__main__":
    main()
