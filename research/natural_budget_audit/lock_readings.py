"""Lock independent readings before access to reference answers and audit policy outcomes."""

from fractions import Fraction
import json
import sys
from number_controls import records
from natural_bank import BASE, write_json, write_rows


def normalize(v):
    return v if v in ("NA", "?") else str(Fraction(v))


def run(name):
    ds = BASE / name
    blind = list(records(ds / "review.jsonl"))
    expected = {r["i"] for r in blind}
    columns = []
    for code in ("a", "b"):
        read = list(records(ds / f"reader-{code}.jsonl"))
        entries = {r["i"]: normalize(r["v"]) for r in read}
        assert len(entries) == len(read) and set(entries) == expected
        columns.append(entries)
    a, b = columns
    diff = {i: (a[i], b[i]) for i in expected if a[i] != b[i]}
    overrides = ds / "reading-adjudication.json"
    override = (
        {int(i): v for i, v in json.loads(overrides.read_text()).items()}
        if overrides.is_file()
        else {}
    )
    if set(override) != set(diff):
        print("Blind reconciliation required for IDs", sorted(diff))
        return 2
    final = {i: normalize(override[i]) if i in override else a[i] for i in expected}
    key = {r["i"]: r for r in records(ds / "review-key.jsonl")}
    scores = list(records(ds / "scores.jsonl"))
    controls = {
        r["read_id"]: r["literal"] for r in scores if r["read_id"] and key[r["read_id"]]["control"]
    }
    mismatches = {i for i, v in controls.items() if v != final[i]}
    if mismatches:
        print(
            "Expand full-text review of literal-declaration controls before unrestricted reporting:",
            sorted(mismatches),
        )
        return 3
    write_rows(ds / "adjudicated.jsonl", [dict(i=i, declared=v) for i, v in sorted(final.items())])
    write_json(
        ds / "reading-quality.json",
        dict(
            independent_unique_texts=len(expected),
            identical_normalized=len(expected) - len(diff),
            adjudicated_disagreement_ids=sorted(diff),
            blind_random_agreement_controls=len(controls),
            literal_disagreements=len(mismatches),
            no_final=sum(v == "NA" for v in final.values()),
            ambiguous=sum(v == "?" for v in final.values()),
        ),
    )
    print((ds / "reading-quality.json").read_text(), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(run(sys.argv[1]))
