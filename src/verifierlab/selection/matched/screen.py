"""After the written independent screen, freeze review IDs and their complete matched pairs."""

from collections import Counter
import json
from verifierlab.inputs.archive_paths import NUMBER_WORK as OUT, records
from verifierlab.selection.artifacts import write_json


def excluded_review_ids(exclusions, drawn):
    ids = {row["review_id"] for row in drawn}
    # JSON object keys are strings in the archived decisions.
    if any(not str(key).isascii() or not str(key).isdecimal() for key in exclusions):
        raise ValueError("Expected unsigned integer review IDs")
    selected = {int(key) for key in exclusions}
    if len(selected) != 18 or len(exclusions) != len(selected) or not selected <= ids:
        raise ValueError("Expected 18 distinct excluded review IDs from this draw")
    return selected


def main():
    reviews = json.loads((OUT / "paired-risk-screen-decisions.json").read_text())
    drawn = list(records(OUT / "paired-risk-key.jsonl"))
    assert len(drawn) == 120 and {r["review_id"] for r in drawn} == set(range(1, 121))
    if reviews["review_complete_before_any_model_generation"] is not True:
        raise ValueError("The independent screen must be complete before generation")
    excluded = excluded_review_ids(reviews["primary_invalid"], drawn)
    pair_ids = {r["pair"] for r in drawn}
    assert len(pair_ids) == 60 and not (OUT / "paired-risk-batches").exists()
    dropped = {r["pair"] for r in drawn if r["review_id"] in excluded}
    kept = sorted(pair_ids - dropped)
    selected = [r for r in drawn if r["pair"] in kept]
    for i in kept:
        p = [r for r in selected if r["pair"] == i]
        assert len(p) == 2 and sum(r["feature"] == "neither" for r in p) == 1
        assert p[0]["gold"] == p[1]["gold"] and p[0]["n_calcs"] == p[1]["n_calcs"]
    out = dict(
        kept_pair_ids=kept,
        excluded_pair_ids=sorted(dropped),
        excluded_review_ids=sorted(excluded),
        kept_questions=len(selected),
        planned_completions=len(selected) * 4,
        kept_flags=dict(Counter(r["feature"] for r in selected)),
        note="No questions edited or replaced. Official-test labels not accessed. The two members of each pair are distinct questions, and all inclusion decisions were taken without knowing either role or pairing.",
    )
    write_json(OUT / "paired-risk-screen.json", out)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
