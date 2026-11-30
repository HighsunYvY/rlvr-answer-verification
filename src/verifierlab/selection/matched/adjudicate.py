"""Lock two independent numerical readings and reconcile only explicit disagreements."""

import argparse
from fractions import Fraction
import json
from pathlib import Path
import sys

from verifierlab.inputs.archive_paths import NUMBER_WORK as OUT, records
from verifierlab.selection.artifacts import write_json, write_rows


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


def packet_frame(directory):
    """Identify the questions, candidate texts and membership that the reviewers actually saw."""
    tables = (
        ("paired-risk-answer-review.jsonl", ("i",), ("question", "completion")),
        ("paired-risk-answer-key.jsonl", ("i",), ("q", "members", "control")),
        (
            "paired-risk-scored-preaudit.jsonl",
            ("q", "j"),
            ("text", "truncated", "gold", "review_id"),
        ),
    )
    frame = {}
    for name, keys, fields in tables:
        table = {}
        for row in records(directory / name):
            identity = tuple(row[k] for k in keys)
            if identity in table:
                raise ValueError(f"Duplicate {identity} in {directory / name}")
            table[identity] = tuple(row[field] for field in fields)
        frame[name] = table
    return frame


def archived_readings(directory, ids):
    current = packet_frame(OUT)
    saved = packet_frame(directory)
    for name, table in current.items():
        if table != saved[name]:
            raise ValueError(f"Archived readings belong to different candidates or review IDs: {name}")

    def read_values(filename):
        return as_map(((r["i"], r["declared_value"]) for r in records(directory / filename)), ids)

    first = read_values("paired-risk-independent-reader1.jsonl")
    second = read_values("paired-risk-independent-reader2.jsonl")
    settled = None
    if (directory / "paired-risk-answer-adjudicated.jsonl").is_file():
        final = read_values("paired-risk-answer-adjudicated.jsonl")
        if any(first[i] == second[i] and final[i] != first[i] for i in ids):
            raise ValueError("Archived adjudication changed an agreed reading")
        settled = [(i, final[i]) for i in ids if first[i] != second[i]]
    return first, second, settled


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--from-archive",
        type=Path,
        metavar="DIRECTORY",
        help="Restore two readings from the original matched-pair work directory after verifying the review packet.",
    )
    args = parser.parse_args()
    packet = list(records(OUT / "paired-risk-answer-review.jsonl"))
    ids = {r["i"] for r in packet}
    if not ids or len(ids) != len(packet) or any(type(i) is not int for i in ids):
        raise ValueError("Expected a nonempty packet with unique integer IDs")
    if args.from_archive is None:
        payload = json.load(sys.stdin)
        a = as_map(payload["reader1"], ids)
        b = as_map(payload["reader2"], ids)
        adjudication = payload.get("adjudicate")
    else:
        a, b, adjudication = archived_readings(args.from_archive, ids)
    disagreements = {i for i in ids if a[i] != b[i]}
    settled = None if adjudication is None else as_map(adjudication, disagreements)
    for label, reader in (("1", a), ("2", b)):
        write_rows(
            OUT / f"paired-risk-independent-reader{label}.jsonl",
            [dict(i=i, declared_value=reader[i]) for i in sorted(ids)],
        )
    if settled is None and disagreements:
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
    final = dict(a)
    if settled:
        final.update(settled)
    write_rows(
        OUT / "paired-risk-answer-adjudicated.jsonl",
        [dict(i=i, declared_value=final[i]) for i in sorted(ids)],
    )
    meta = dict(
        reviewed_distinct_questions_and_texts=len(ids),
        exact_normalized_agreements=len(ids) - len(disagreements),
        disagreements=sorted(disagreements),
        unresolved_ids=sorted(i for i in ids if final[i] is None),
        note="Two separate context-isolated model readers each saw only the original question, answer text and shuffled ID. Values are compared using exact rational arithmetic. Any disagreements are adjudicated on those same blinded texts.",
    )
    write_json(OUT / "paired-risk-independent-review.json", meta)
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
