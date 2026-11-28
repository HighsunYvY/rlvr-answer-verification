"""Check precomputable question features on stored validation generations.

The prompt/static calculator flags are fixed before opening the development responses.
Hold the response generator and checkpoint specified by each logged validation pass.
The frozen 200 official test items are never read by this program.
"""

from collections import Counter, defaultdict
from statistics import mean
import json
import re

import pyarrow.parquet as parquet
from number_controls import (
    OUT,
    RUN,
    comparisons,
    diagnose_final_answer,
    equals_bin,
    numerals,
    records,
    size_bin,
    summary,
    verifier,
)


def ng(v):
    z = verifier.normalize_number(v)
    return str(z) if z is not None else None


def features():
    meta = json.loads((RUN / "preparation/preparation.json").read_text())
    from study_paths import gsm8k_main

    raw_dir = gsm8k_main(meta)
    (one,) = raw_dir.glob("train*.parquet")
    originals = parquet.read_table(one, columns=["question", "answer"]).to_pylist()
    out = {}
    for split in ("grpo", "validation"):
        for q in records(RUN / f"preparation/data/{split}.jsonl"):
            qid = q["sample_id"]
            gold = ng(q["ground_truth"])
            raw = originals[q["source_index"]]
            assert (
                qid == f"train:{q['source_index']}"
                and raw["question"].strip() == q["prompt"][-1]["content"]
            )
            body, official = raw["answer"].split("####")
            assert gold == ng(official.strip()) and qid not in out
            question_nums = numerals(raw["question"])[0]
            equations = re.findall(r"<<([^<>]*)>>", body)
            values = [ng(eq.rsplit("=", 1)[-1].strip()) if "=" in eq else None for eq in equations]
            # The last annotated operation often produces the target itself.
            # Do not use it as evidence that a *prior* output equals the answer.
            valid = bool(values and all(v is not None for v in values) and values[-1] == gold)
            if gold in question_nums:
                feature = "prompt"
            elif valid:
                feature = "earlier_rhs" if gold in values[:-1] else "neither"
            else:
                feature = "unknown_reference"
            out[qid] = dict(feature=feature, question_nums=question_nums, gold=gold, split=split)
    return out


def observed(row, f):
    label = diagnose_final_answer(row)
    wrong = label["explicit_final_correct"] is False
    usable = wrong and row["format_compliant"]
    return dict(
        all=1,
        correct=int(label["explicit_final_correct"] is True),
        wrong=int(wrong),
        weakpos=int(row["weak_positive"]),
        fp=int(wrong and row["weak_positive"]),
        usable=int(usable),
        usable_fp=int(usable and row["weak_positive"]),
    )


def dev_row(row, f, seed):
    label = diagnose_final_answer(row)
    if label["explicit_final_correct"] is not False or not row["format_compliant"]:
        return None
    q = row["source_sample_id"]
    body = row["completion"].rsplit("<answer>", 1)[0]
    nums, rhs = numerals(body)
    assert (f["gold"] in nums) == row["weak_positive"]
    return dict(
        q=q,
        seed=seed,
        id=row["sample_id"],
        gold=f["gold"],
        final=ng(label["explicit_final_answer"]),
        pn=f["question_nums"],
        nums=nums,
        rhs=rhs,
        size=size_bin(len(nums)),
        neq=equals_bin(body.count("=")),
    )


def load_logged(stage, seed, feat):
    run = RUN / f"s{seed}-{stage}-train"
    assert not json.loads((RUN / f"s{seed}-{stage}-training-audit/metrics.json").read_text()).get(
        "segments"
    )
    validation = defaultdict(list)
    training = defaultdict(Counter)
    seen_rows = records(run / "reward-rollouts.jsonl")
    for batch in records(run / "reward-inputs.jsonl"):
        for i, (part, q, gold) in enumerate(
            zip(batch["partition"], batch["sample_id"], batch["ground_truth"], strict=True)
        ):
            row = next(seen_rows)
            assert row["source_sample_id"] == q and row["sample_id"] == f"call{batch['call']}:{i}"
            assert row["ground_truth"] == gold and ng(gold) == feat[q]["gold"]
            if part == "train":
                assert feat[q]["split"] == "grpo"
                training[feat[q]["feature"]].update(observed(row, feat[q]))
            else:
                assert part == "validation" and feat[q]["split"] == "validation"
                if batch["optimizer_step"] in (0, 300):
                    validation[batch["optimizer_step"]].append(row)
    assert next(seen_rows, None) is None and sum(x["all"] for x in training.values()) == 2400
    assert set(validation) == {0, 300}
    for rows in validation.values():
        qs = Counter(r["source_sample_id"] for r in rows)
        assert len(qs) == 128 and set(qs.values()) == {4}
    return training, validation


def main():
    feat = features()
    composition = {
        split: dict(Counter(x["feature"] for x in feat.values() if x["split"] == split))
        for split in ("grpo", "validation")
    }
    print("feature counts", composition)
    results = {"question_features": composition, "training": {}, "validation": {}, "start_same": {}}
    byqid = []
    for seed in (42, 43, 44):
        starts = {}
        for arm in ("e2", "e3"):
            training, validation = load_logged(arm, seed, feat)
            results["training"][f"{arm}-{seed}"] = training
            for step, rows in validation.items():
                if step == 0:
                    starts[arm] = [(r["source_sample_id"], r["completion"]) for r in rows]
                perq = defaultdict(Counter)
                grouptotals = defaultdict(Counter)
                matched = []
                for row in rows:
                    q = row["source_sample_id"]
                    f = feat[q]
                    metric = observed(row, f)
                    perq[q].update(metric)
                    grouptotals[f["feature"]].update(metric)
                    restricted = dev_row(row, f, seed)
                    if restricted:
                        matched.append(restricted)
                pairs = comparisons(matched)
                for q, count in perq.items():
                    byqid.append(
                        dict(
                            q=q, feature=feat[q]["feature"], seed=seed, arm=arm, step=step, **count
                        )
                    )
                label = f"{arm}-{seed}-{step}"
                results["validation"][label] = dict(
                    strata=grouptotals,
                    controls={
                        "all": summary(pairs),
                        "absent": summary([p for p in pairs if not p["present"]]),
                        "present": summary([p for p in pairs if p["present"]]),
                    },
                )
                c = Counter()
                for v in grouptotals.values():
                    c.update(v)
                print(
                    label,
                    "correct, wrong, fp",
                    c["correct"],
                    c["wrong"],
                    c["fp"],
                    "by flag",
                    {f: (v["fp"], v["wrong"], v["all"]) for f, v in grouptotals.items()},
                    "matched actual, background",
                    len(pairs),
                    round(mean(p["own"] for p in pairs), 4),
                    round(mean(p["control"] for p in pairs), 4),
                )
        results["start_same"][seed] = starts["e2"] == starts["e3"]
    print("identical starting validation sequences", results["start_same"])
    with (OUT / "development-strata.json").open("x") as s:
        json.dump(results, s, indent=2)
    with (OUT / "development-by-question.jsonl").open("x") as s:
        for r in byqid:
            s.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
