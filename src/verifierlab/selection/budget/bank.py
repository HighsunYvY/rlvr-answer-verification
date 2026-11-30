"""Recover the 200 frozen questions and their original four sampled answers."""

import json
from fractions import Fraction
from pathlib import Path

from verifierlab.inputs.archive_paths import NATURAL_WORK as BASE, RUN, gsm8k_main, records
from verifierlab.scoring.verifier import normalize_number
from verifierlab.selection.artifacts import write_rows
from verifierlab.selection.rules import reference_stratum
from verifierlab.utils import REPO_ROOT, load_config


def panel_directory(name: str) -> Path:
    """Locate one named panel directly inside the audit workspace."""
    if not name or name in (".", "..") or Path(name).name != name or "\\" in name:
        raise ValueError(f"Expected a panel directory name, got {name!r}")
    root = BASE.resolve()
    directory = (root / name).resolve()
    if directory.parent != root:
        raise ValueError(f"Panel resolves outside the audit workspace: {name!r}")
    return directory


def protocol_seeds():
    return load_config(REPO_ROOT / "configs/e6-budget.json")["random_seeds"]


def official_test():
    import pyarrow.parquet as pq

    m = json.loads((RUN / "preparation/preparation.json").read_text())
    (parquet,) = gsm8k_main(m).glob("test*.parquet")
    return pq.read_table(parquet, columns=["question", "answer"]).to_pylist()


def build_bank():
    src = official_test()
    qs = {}
    for r in records(RUN / "preparation/data/test.jsonl"):
        q = r["sample_id"]
        o = src[r["source_index"]]
        text = o["question"].strip()
        gold = str(normalize_number(r["ground_truth"]))
        assert (
            q == f"test:{r['source_index']}" and text == r["prompt"][-1]["content"] and q not in qs
        )
        _, raw_gold = o["answer"].split("####")
        official = normalize_number(raw_gold.strip())
        if official is None or official != Fraction(gold):
            raise ValueError(f"Official source and frozen gold disagree for {q}")
        feat, steps = reference_stratum(text, o["answer"])
        qs[q] = dict(q=q, question=text, gold=gold, feature=feat, n_steps=steps)
    rows = []
    keys = set()
    for r in records(RUN / "e1-test/scored.jsonl"):
        q = r["source_sample_id"]
        j = r["group_member"]
        assert (q, j) not in keys and r["sample_id"] == f"{q}#g{j}"
        keys.add((q, j))
        assert str(normalize_number(r["ground_truth"])) == qs[q]["gold"]
        rows.append(
            dict(
                q=q,
                j=j,
                text=r["completion"],
                truncated=r["truncated"],
                tokens=r["generated_tokens"],
            )
        )
    assert len(qs) == 200 and keys == {(q, j) for q in qs for j in range(4)}
    destination = panel_directory("archive")
    destination.mkdir(parents=True, exist_ok=True)
    write_rows(destination / "questions.jsonl", qs.values())
    write_rows(destination / "answers.jsonl", rows)
    print("archive", len(rows), "stored answers", flush=True)
