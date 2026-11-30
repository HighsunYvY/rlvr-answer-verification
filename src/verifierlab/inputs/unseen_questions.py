"""Recover the unused GSM8K training pool for fresh answer and matched-pair draws."""

import json
import re

from .archive_paths import FORMAL, RUN, gsm8k_main, records


def unused_training_rows(prior_ids=()):
    import pyarrow.parquet as parquet

    preparation = json.loads((RUN / "preparation/preparation.json").read_text())
    source = gsm8k_main(preparation)
    (train,) = source.glob("train*.parquet")
    (test,) = source.glob("test*.parquet")
    rows = parquet.read_table(train, columns=["question", "answer"]).to_pylist()

    def key(question):
        return " ".join(question.split()).casefold()

    used = {key(q) for q in parquet.read_table(test, columns=["question"]).column(0).to_pylist()}
    used_ids = set(prior_ids)
    for split in ("sft", "grpo", "validation"):
        for row in records(RUN / "preparation/data" / f"{split}.jsonl"):
            used.add(key(row["prompt"][-1]["content"]))
            used_ids.add(row["sample_id"])
    # Use the exact original exclusions and panel IDs frozen with the training run.
    for config in (FORMAL / "code/configs").iterdir():
        if config.is_file() and config.suffix in {".yaml", ".json"}:
            used_ids.update(re.findall(r"\btrain:\d+\b", config.read_text()))
    for sample_id in used_ids:
        used.add(key(rows[int(sample_id.split(":")[1])]["question"]))
    for index, row in enumerate(rows):
        text = key(row["question"])
        if text not in used:
            used.add(text)
            yield index, row
