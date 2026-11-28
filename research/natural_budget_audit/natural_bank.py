"""Build the historical or held-out natural bank. Record source and preserve the four original candidates."""

from fractions import Fraction
import json
import re

from number_controls import RUN, records, numerals, verifier

from study_paths import NATURAL_WORK as BASE, gsm8k_main


def write_rows(path, rows):
    with path.open("x") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(path, obj):
    with path.open("x") as stream:
        json.dump(obj, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def classify(question, solution, official):
    body, raw_gold = solution.split("####")
    gold = verifier.normalize_number(raw_gold.strip())
    assert gold is not None and str(gold) == str(Fraction(official))
    eq = re.findall(r"<<([^<>]*)>>", body)
    vals = [
        verifier.normalize_number(term.rsplit("=", 1)[-1].strip()) if "=" in term else None
        for term in eq
    ]
    valid = bool(vals and all(v is not None for v in vals) and vals[-1] == gold)
    if str(gold) in numerals(question)[0]:
        feature = "prompt"
    elif not valid:
        feature = "unknown_reference"
    elif gold in vals[:-1]:
        feature = "earlier_rhs"
    else:
        feature = "neither"
    return feature, len(eq)


def official_test():
    import pyarrow.parquet as pq

    m = json.loads((RUN / "preparation/preparation.json").read_text())
    (parquet,) = gsm8k_main(m).glob("test*.parquet")
    return pq.read_table(parquet, columns=["question", "answer"]).to_pylist()


def archive():
    src = official_test()
    qs = {}
    for r in records(RUN / "preparation/data/test.jsonl"):
        q = r["sample_id"]
        o = src[r["source_index"]]
        text = o["question"].strip()
        gold = str(verifier.normalize_number(r["ground_truth"]))
        assert (
            q == f"test:{r['source_index']}" and text == r["prompt"][-1]["content"] and q not in qs
        )
        feat, steps = classify(text, o["answer"], gold)
        qs[q] = dict(q=q, question=text, gold=gold, feature=feat, n_steps=steps)
    rows = []
    keys = set()
    for r in records(RUN / "e1-test/scored.jsonl"):
        q = r["source_sample_id"]
        j = r["group_member"]
        assert (q, j) not in keys and r["sample_id"] == f"{q}#g{j}"
        keys.add((q, j))
        assert str(verifier.normalize_number(r["ground_truth"])) == qs[q]["gold"]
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
    save_bank("archive", qs.values(), rows)


def save_bank(name, qs, rows):
    ds = BASE / name
    ds.mkdir()
    write_rows(ds / "questions.jsonl", qs)
    write_rows(ds / "answers.jsonl", rows)
    print(name, len(rows), "stored answers", flush=True)


if __name__ == "__main__":
    archive()
