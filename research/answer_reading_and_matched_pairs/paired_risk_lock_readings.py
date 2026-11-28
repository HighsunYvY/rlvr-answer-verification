"""Lock two independent numerical readings and reconcile only explicit disagreements."""

from fractions import Fraction
import json
import sys
from number_controls import OUT, records
from paired_risk_write import put_json, write_rows


def normalized(value):
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError("A reading must be a numerical string or null")
    return str(Fraction(value.strip()))


def as_map(arr, expected):
    result = {}
    for i, value in arr:
        if type(i) is not int or i in result:
            raise ValueError("Invalid or duplicate ID")
        result[i] = normalized(value)
    if set(result) != expected:
        raise ValueError("IDs differ from the blind reading packet")
    return result


def main():
    packet = list(records(OUT / "paired-risk-answer-review.jsonl"))
    ids = {r["i"] for r in packet}
    if len(ids) != len(packet):
        raise ValueError("Duplicate packet IDs")
    x = json.load(sys.stdin)
    a = as_map(x["reader1"], ids)
    b = as_map(x["reader2"], ids)
    for label, reader in (("1", a), ("2", b)):
        write_rows(
            "paired-risk-independent-reader" + label + ".jsonl",
            [dict(i=i, declared_value=reader[i]) for i in sorted(ids)],
        )
    disagreements = {i for i in ids if a[i] != b[i]}
    if x.get("adjudicate") is None and disagreements:
        print(
            json.dumps(
                dict(
                    reviewed=len(ids),
                    agree=len(ids) - len(disagreements),
                    disagreements=sorted(disagreements),
                )
            )
        )
        return
    settled = as_map(x.get("adjudicate") or [], disagreements)
    final = {i: settled.get(i, a[i]) for i in ids}
    write_rows(
        "paired-risk-answer-adjudicated.jsonl",
        [dict(i=i, declared_value=final[i]) for i in sorted(ids)],
    )
    meta = dict(
        reviewed_distinct_questions_and_texts=len(ids),
        exact_normalized_agreements=len(ids) - len(disagreements),
        disagreements=sorted(disagreements),
        unresolved_ids=sorted(i for i in ids if final[i] is None),
        note="Two separate context-isolated model readers each saw only the original question, answer text and shuffled ID. Values are compared using exact rational arithmetic. Any disagreements are adjudicated on those same blinded texts.",
    )
    put_json("paired-risk-independent-review.json", meta)
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
