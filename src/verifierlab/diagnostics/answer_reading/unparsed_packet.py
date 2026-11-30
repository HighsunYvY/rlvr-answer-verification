"""Anonymise all complete but unparsed outputs in selected archived validation passes."""

from collections import defaultdict
import json
import random
from verifierlab.inputs.archive_paths import NUMBER_WORK as OUT, RUN, records
from verifierlab.scoring.evaluate import extract_explicit_final


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    refs = {r["sample_id"]: r for r in records(RUN / "preparation/data/validation.jsonl")}
    pool = defaultdict(list)
    for arm, steps in (("e2", {0, 150, 300}), ("e3", {150, 300})):
        for seed in (42, 43, 44):
            run = RUN / f"s{seed}-{arm}-train"
            rows = records(run / "reward-rollouts.jsonl")
            for b in records(run / "reward-inputs.jsonl"):
                for i, (part, q) in enumerate(zip(b["partition"], b["sample_id"], strict=True)):
                    r = next(rows)
                    assert r["source_sample_id"] == q and r["sample_id"] == f"call{b['call']}:{i}"
                    if part != "validation" or b["optimizer_step"] not in steps or r["truncated"]:
                        continue
                    answer, _, reason = extract_explicit_final(r["completion"])
                    if answer is None:
                        pool[q, r["completion"]].append(
                            dict(
                                arm=arm,
                                seed=seed,
                                step=b["optimizer_step"],
                                id=r["sample_id"],
                                reason=reason,
                            )
                        )
    order = sorted(pool)
    random.Random(57189).shuffle(order)
    with (
        (OUT / "unparsed-read.jsonl").open("x") as show,
        (OUT / "unparsed-key.jsonl").open("x") as private,
    ):
        for i, (q, text) in enumerate(order, 1):
            show.write(
                json.dumps(dict(i=i, question=refs[q]["prompt"][-1]["content"], completion=text))
                + "\n"
            )
            private.write(
                json.dumps(dict(i=i, q=q, gold=refs[q]["ground_truth"], seen=pool[q, text])) + "\n"
            )
    print(len(order), len({q for q, _ in order}))


if __name__ == "__main__":
    main()
