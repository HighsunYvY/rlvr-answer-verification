"""Sample all paired integer-reference MATH problems in ProcessBench and hide labels before marking terminal declarations."""

from collections import defaultdict
import json
import random
from number_controls import OUT, records
from processbench_occurrence import simple, question_key


def main():
    protocol = dict(
        scope="ProcessBench MATH only; no formal GSM8K data or model updates.",
        population="All questions having two native model solutions with different final_answer_correct labels and an unambiguous nonnegative-integer official MATH key from the exact question join.",
        selection="Before revealing gold, identify the shortest stand-alone concluding assertion in the native final step, giving its exact start substring and declared scalar. Keep trailing qualifications. Exclude entire pair if a terminal commitment is ambiguous, non-scalar, cannot be isolated from substantive reasoning, or the two declared scalars coincide; report all exclusions.",
        intervention="Keep both authentic reasoning prefixes and both concluding strings. Cross prefixes and conclusions on each question. Two native texts and two within-question counterfactuals. The original public human annotations apply to native texts, not edited texts.",
        target="Read the terminal value actually claimed. In crossed cells compare agreement with the donor conclusion, recipient body's original conclusion, and neither; correctness credit compares donor value with official gold.",
        comparators="Whole-response number match, last number, Math-Verify 0.9.0 with default parse/verify, and a frozen gold-blind Qwen2.5-1.5B-Instruct reader on the full text and on the annotated terminal clause. A supplied clause is an oracle context bound, not an automatic segmenter.",
        limits="This controlled stress test measures sensitivity of answer recovery to conflicting context. Native disagreement frequencies are not estimated by the edited cases. Keep the training context and retrieval script fixed; do not use these challenge items to tune the readers.",
    )
    with (OUT / "terminal-cross-protocol.json").open("x") as f:
        json.dump(protocol, f, indent=2)
    refs = defaultdict(set)
    for r in records(OUT / "qwen-math-reference.jsonl"):
        refs[question_key(r["problem"])].add(str(r["answer"]).strip())
    cases = defaultdict(list)
    for r in json.loads((OUT / "processbench-math.json").read_text()):
        cases[r["problem"]].append(r)
    eligible = []
    for question, items in cases.items():
        if len(items) != 2 or {r["final_answer_correct"] for r in items} != {True, False}:
            continue
        vals = refs[question_key(question)]
        if len(vals) != 1:
            continue
        numeric = simple(next(iter(vals)))
        if numeric is None:
            continue
        for r in items:
            eligible.append((r, numeric))
    assert len(eligible) == 50
    random.Random(17652).shuffle(eligible)
    with (
        (OUT / "terminal-cross-read.jsonl").open("x") as f,
        (OUT / "terminal-cross-key.jsonl").open("x") as k,
    ):
        for i, (r, g) in enumerate(eligible, 1):
            f.write(json.dumps(dict(i=i, question=r["problem"], last_step=r["steps"][-1])) + "\n")
            k.write(
                json.dumps(
                    dict(i=i, native_id=r["id"], gold=g, official_correct=r["final_answer_correct"])
                )
                + "\n"
            )
    print("responses", len(eligible))


if __name__ == "__main__":
    main()
