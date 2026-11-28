"""Numeric answer appearances in ProcessBench MATH, relative to expert first error.

A distinct corpus, distinct model generations and a separate result from the GSM8K
training experiment. Match original problems conservatively and use single nonnegative
integer reference answers. ProcessBench deliberately balances right/wrong finals.
"""

from collections import Counter, defaultdict
from statistics import mean
import json
import re
from number_controls import OUT, numerals, verifier


def question_key(value):
    return " ".join(value.split())


def boxed(text):
    values = []
    for m in re.finditer(r"\\(?:boxed|fbox)\s*\{", text):
        start = m.end()
        depth = 1
        for i in range(start, len(text)):
            if text[i] == "{":
                depth += 1
            if text[i] == "}":
                depth -= 1
            if depth == 0:
                values.append(text[start:i].strip())
                break
    return values


def simple(v):
    return (
        str(int(v.strip()))
        if isinstance(v, str) and re.fullmatch(r"[0-9]+", v.strip()) and len(v.strip()) <= 18
        else None
    )


def evaluate():
    pb = json.loads((OUT / "processbench-math.json").read_text())
    refs = defaultdict(set)
    for line in (OUT / "qwen-math-reference.jsonl").read_text().splitlines():
        r = json.loads(line)
        refs[question_key(r["problem"])].add(str(r["answer"]).strip())
    totals = Counter()
    classes = Counter()
    origins = Counter()
    grades = defaultdict(Counter)
    positions = []
    paired = []
    pdetails = []
    for r in pb:
        totals["published"] += 1
        k = question_key(r["problem"])
        reference = refs.get(k)
        if not reference:
            continue
        totals["matched_question"] += 1
        if len(reference) != 1:
            continue
        totals["unambiguous_reference"] += 1
        v = simple(next(iter(reference)))
        if v is None:
            continue
        totals["nonnegative_integer"] += 1
        steps = r["steps"]
        j = r["label"]
        assert (
            (j == -1 or 0 <= j < len(steps))
            and len(steps) > 0
            and isinstance(r["final_answer_correct"], bool)
        )
        correct = r["final_answer_correct"]
        full = "\n\n".join(steps)
        rawbox = boxed(steps[-1])
        endbox = simple(rawbox[-1]) if rawbox else None
        gs = grades["final_labeled_right" if correct else "final_labeled_wrong"]
        gs["total"] += 1
        gs["weak_full"] += verifier.weak_verifier(full, v)
        gs["numeric_final_step_box_covered"] += endbox is not None
        gs["numeric_final_step_box_positive"] += endbox == v
        if correct:
            continue
        totals["selected_wrong"] += 1
        if j == -1:
            continue
        totals["wrong_w_expert_error"] += 1
        pnums = numerals(r["problem"])[0]
        prefix = steps[:-1]
        numbers = [numerals(s)[0] for s in prefix]
        if not numbers:
            totals["no_prefinal_steps"] += 1
            continue
        occurrences = defaultdict(list)
        for ix, nums in enumerate(numbers):
            for val in nums:
                if simple(val) is not None:
                    occurrences[val].append(ix)
        idxs = occurrences.get(v, [])
        assert bool(idxs) == verifier.weak_verifier("\n\n".join(prefix), v)
        if not idxs:
            totals["no_prefinal_hit"] += 1
            continue
        group = "in_problem" if v in pnums else "absent_from_problem"
        relation = "before" if idxs[0] < j else "at" if idxs[0] == j else "after"
        classes[relation] += 1
        origins[group, relation] += 1
        has_prior = idxs[0] < j
        positions.append(
            dict(
                id=r["id"],
                model=r["generator"],
                gold=v,
                first_gold_step=idxs[0],
                first_error=j,
                nsteps=len(steps),
                question_contains=v in pnums,
                relation=relation,
            )
        )
        # Other integer values in the *same trace* with the same prompt presence
        # and number of distinct pre-final steps in which they appear.
        other = {
            n: t
            for n, t in occurrences.items()
            if n not in {v, endbox} and (n in pnums) == (v in pnums) and len(t) == len(idxs)
        }
        for tight in (False, True):
            choices = [t[0] for n, t in other.items() if not tight or len(n) == len(v)]
            if not choices:
                continue
            paired.append(
                dict(
                    tight=tight,
                    id=r["id"],
                    own=float(has_prior),
                    options=len(choices),
                    control=mean(c < j for c in choices),
                )
            )
        pdetails.append((r["id"], v, j, idxs[0]))

    def tab(items):
        return {
            k: {
                "n": len(rows),
                "own_before": mean(r["own"] for r in rows),
                "control_before": mean(r["control"] for r in rows),
            }
            for k in (False, True)
            if (rows := [r for r in items if r["tight"] == k])
        }

    results = dict(
        totals=dict(totals),
        first_occurrence_vs_expert_error=dict(classes),
        by_prompt={
            k: {j: origins[k, j] for j in ("before", "at", "after")}
            for k in ("in_problem", "absent_from_problem")
        },
        graders={k: dict(v) for k, v in grades.items()},
        matched_positions=tab(paired),
    )
    print(json.dumps(results, indent=2))
    with (OUT / "processbench-summary.json").open("x") as f:
        json.dump(results, f, indent=2)
    with (OUT / "processbench-positions.jsonl").open("x") as f:
        for a in positions:
            f.write(json.dumps(a) + "\n")


if __name__ == "__main__":
    evaluate()
