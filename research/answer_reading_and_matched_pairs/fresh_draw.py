"""Choose a fixed sample of unseen official training questions before inspecting any new model output."""

import json
import random
import re
import pyarrow.parquet as pq
from number_controls import OUT, RUN, PROJECT, records


def key(s):
    return " ".join(s.split()).casefold()


def main():
    from study_paths import gsm8k_main

    src = gsm8k_main(json.loads((RUN / "preparation/preparation.json").read_text()))
    raw = pq.read_table(src / "train-00000-of-00001.parquet").to_pylist()
    # The only operation on official-test data is content deduplication; never read its answers.
    used = {
        key(x)
        for x in pq.read_table(src / "test-00000-of-00001.parquet", columns=["question"])
        .column(0)
        .to_pylist()
    }
    used_ids = set()
    for split in ("sft", "grpo", "validation"):
        for r in records(RUN / "preparation/data" / f"{split}.jsonl"):
            used.add(key(r["prompt"][-1]["content"]))
            used_ids.add(r["sample_id"])
    for p in (PROJECT / "code/configs").glob("*"):
        if p.is_file() and p.suffix in {".json", ".yaml"}:
            used_ids.update(re.findall(r"\btrain:\d+\b", p.read_text()))
    for id_ in used_ids:
        used.add(key(raw[int(id_.split(":")[1])]["question"]))
    pool = []
    for i, r in enumerate(raw):
        text = key(r["question"])
        if text not in used:
            pool.append(i)
            used.add(text)
    seed = 2026112671
    idx = random.Random(seed).sample(pool, 48)
    with (OUT / "fresh-draw.jsonl").open("x") as f:
        for k, i in enumerate(idx, 1):
            r = raw[i]
            f.write(
                json.dumps(
                    dict(
                        i=k, id=f"train:{i}", question=r["question"], official_solution=r["answer"]
                    )
                )
                + "\n"
            )
    print(json.dumps(dict(seed=seed, eligible=len(pool), drawn=len(idx))))


if __name__ == "__main__":
    main()
