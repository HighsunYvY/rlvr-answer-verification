"""Compare occurrence of a fixed number in its own and other questions' wrong responses.

Run on archived E3 rollouts. This is a contrast of occurrences, not a semantic
correctness label. Comparisons stay inside each seed; the frozen test is not read.
"""

from collections import defaultdict
from statistics import mean
import json
import random
import re

from study_paths import FORMAL, NUMBER_WORK
from verifierlab import verifier
from verifierlab.evaluate import diagnose_final_answer

PROJECT = FORMAL
RUN = PROJECT / "runs/closeout-76c9f0a"
OUT = NUMBER_WORK

AFTER_EQUALS = re.compile(r"=\s*(?:\\?[$£€]\s*)?\Z")


def records(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def numerals(text):
    # Preserve offsets, token boundaries, and number equality used in E3.
    normalized_text = re.sub(r"([0-9])[.,](?=\s|$|<)", r"\1 ", text)
    all_values, rhs_values = set(), set()
    for match in verifier._TOKEN.finditer(normalized_text):
        number = verifier.normalize_number(match.group())
        if number is None:
            continue
        value = str(number)
        all_values.add(value)
        if AFTER_EQUALS.search(text[: match.start()]):
            rhs_values.add(value)
    return all_values, rhs_values


def size_bin(n):
    return 0 if n <= 3 else 1 if n <= 7 else 2 if n <= 15 else 3


def equals_bin(n):
    return 0 if n == 0 else 1 if n <= 2 else 2 if n <= 5 else 3


def read_seed(seed, arm="e3"):
    questions = {r["sample_id"]: r for r in records(RUN / "preparation/data/grpo.jsonl")}
    validation = {r["sample_id"] for r in records(RUN / "preparation/data/validation.jsonl")}
    assert questions.keys().isdisjoint(validation)
    directory = RUN / f"s{seed}-{arm}-train"
    audit = json.loads((RUN / f"s{seed}-{arm}-training-audit/metrics.json").read_text())
    assert not audit.get("segments"), "This analysis expects an uninterrupted trajectory"
    train_wrong, weak_wrong, train_rows = 0, 0, 0
    output = []
    prompt_nums = {q: numerals(v["prompt"][-1]["content"])[0] for q, v in questions.items()}
    for r in records(directory / "reward-rollouts.jsonl"):
        q = r["source_sample_id"]
        if q not in questions:
            assert q in validation
            continue
        train_rows += 1
        assert r["ground_truth"] == questions[q]["ground_truth"]
        label = diagnose_final_answer(r)
        if label["explicit_final_correct"] is not False:
            continue
        train_wrong += 1
        weak_wrong += int(r["weak_positive"])
        if not r["format_compliant"]:
            continue
        body = r["completion"].rsplit("<answer>", 1)[0]
        value = str(verifier.normalize_number(r["ground_truth"]))
        final = str(verifier.normalize_number(label["explicit_final_answer"]))
        assert final != value and value != "None" and final != "None"
        values, rhs = numerals(body)
        assert (value in values) == r["weak_positive"] == verifier.weak_verifier(body, value)
        output.append(
            dict(
                q=q,
                id=r["sample_id"],
                seed=seed,
                gold=value,
                final=final,
                prompt=questions[q]["prompt"][-1]["content"],
                body=body,
                pn=prompt_nums[q],
                nums=values,
                rhs=rhs,
                size=size_bin(len(values)),
                neq=equals_bin(body.count("=")),
                ntokens=r["generated_tokens"],
            )
        )
    assert (train_rows, train_wrong, weak_wrong) == tuple(
        audit["training"][k] for k in ("completions", "explicit_final_wrong", "weak_rewarded_wrong")
    )
    return output, dict(
        train_rows=train_rows,
        all_explicit_wrong=train_wrong,
        all_wrong_awarded=weak_wrong,
        usable_wrong=len(output),
        usable_awarded=sum(r["gold"] in r["nums"] for r in output),
    )


def comparisons(rows, *, control_equals=False):
    by_size = defaultdict(list)
    for r in rows:
        by_size[r["size"]].append(r)
    out = []
    # A question gets one vote in the reference pool, even if it occurs often.
    # Both actual and comparison answers are explicit, wrong, and single-tagged.
    for a in rows:
        target = a["gold"]
        present = target in a["pn"]
        per_question = defaultdict(lambda: [0, 0, 0])
        for b in by_size[a["size"]]:
            if a["q"] == b["q"] or target in (b["gold"], b["final"]):
                continue
            if (target in b["pn"]) != present or (control_equals and a["neq"] != b["neq"]):
                continue
            c = per_question[b["q"]]
            c[0] += 1
            c[1] += target in b["nums"]
            c[2] += target in b["rhs"]
        n = len(per_question)
        if n < 3:
            continue
        out.append(
            dict(
                seed=a["seed"],
                q=a["q"],
                id=a["id"],
                present=present,
                ctrl_questions=n,
                own=int(target in a["nums"]),
                eq=int(target in a["rhs"]),
                control=mean(c[1] / c[0] for c in per_question.values()),
                control_eq=mean(c[2] / c[0] for c in per_question.values()),
            )
        )
    return out


def summary(results):
    if not results:
        return {"n": 0}
    by_q = defaultdict(list)
    for r in results:
        by_q[r["q"]].append(r["own"] - r["control"])
    return {
        "n": len(results),
        "questions": len(by_q),
        "observed": sum(r["own"] for r in results),
        "observed_rate": mean(r["own"] for r in results),
        "avg_control_rate": mean(r["control"] for r in results),
        "q_weighted_gap": mean(mean(items) for items in by_q.values()),
        "rhs_observed": sum(r["eq"] for r in results),
        "avg_rhs_control_rate": mean(r["control_eq"] for r in results),
        "median_control_questions": sorted(r["ctrl_questions"] for r in results)[len(results) // 2],
    }


def blind_sample(rows):
    # First choose distinct questions containing a hit, then choose one matching
    # response per question. Mix with disjoint non-hit questions. The public
    # reading list has no answer key or indication of which stratum was sampled.
    rng = random.Random(57183)
    positive, negative = defaultdict(list), defaultdict(list)
    for a in rows:
        (positive if a["gold"] in a["nums"] else negative)[a["q"]].append(a)
    pos_q = rng.sample(sorted(positive), 18)
    neg_q = rng.sample(sorted(set(negative) - set(pos_q)), 18)
    batch = [rng.choice(positive[q]) for q in pos_q] + [rng.choice(negative[q]) for q in neg_q]
    rng.shuffle(batch)
    with (
        (OUT / "blind-seed42.jsonl").open("x") as public,
        (OUT / "blind-key.jsonl").open("x") as private,
    ):
        for i, row in enumerate(batch, 1):
            public.write(
                json.dumps(
                    dict(i=i, question=row["prompt"], reasoning=row["body"], final=row["final"]),
                    ensure_ascii=False,
                )
                + "\n"
            )
            private.write(
                json.dumps(
                    dict(
                        i=i,
                        q=row["q"],
                        id=row["id"],
                        seed=row["seed"],
                        gold=row["gold"],
                        hit=row["gold"] in row["nums"],
                    )
                )
                + "\n"
            )


def main():
    summary_by_seed = {}
    with (OUT / "paired.jsonl").open("x") as stream:
        for seed in (42, 43, 44):
            rows, info = read_seed(seed)
            if seed == 42:
                blind_sample(rows)
            for stricter in (False, True):
                paired = comparisons(rows, control_equals=stricter)
                for r in paired:
                    stream.write(json.dumps(r | {"also_match_equals": stricter}) + "\n")
                info["extra_match_equals" if stricter else "primary"] = {
                    "all": summary(paired),
                    "present": summary([r for r in paired if r["present"]]),
                    "absent": summary([r for r in paired if not r["present"]]),
                }
            summary_by_seed[seed] = info
    with (OUT / "summary.json").open("x") as stream:
        json.dump(summary_by_seed, stream, indent=2)
        stream.write("\n")
    for seed, s in summary_by_seed.items():
        print(seed, {k: v for k, v in s.items() if k not in ("primary", "extra_match_equals")})
        for method in ("primary", "extra_match_equals"):
            for k, v in s[method].items():
                print(
                    method,
                    k,
                    {
                        field: round(val, 4) if isinstance(val, float) else val
                        for field, val in v.items()
                    },
                )


if __name__ == "__main__":
    main()
