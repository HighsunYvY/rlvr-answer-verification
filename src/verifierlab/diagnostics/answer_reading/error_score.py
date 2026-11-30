from collections import Counter
from verifierlab.inputs.archive_paths import NUMBER_WORK as OUT, records
import json


def indexed(name):
    return {r["i"]: r for r in records(OUT / name)}


def main():
    a = indexed("fault-localization-reading-a.jsonl")
    b = indexed("fault-localization-reading-b.jsonl")
    k = indexed("fault-localization-key.jsonl")
    assert set(a) == set(b) == set(k) == set(range(1, 25))
    by = {}
    for arm in ("E0", "E1"):
        wrong = [i for i, x in k.items() if x["arm"] == arm and x["correct"] is False]
        by[arm] = dict(
            all_generated=40,
            all_wrong=len(wrong),
            role_counts=dict(Counter(a[i]["role"] for i in wrong)),
            first_fault_reviewer_a=dict(Counter(a[i]["fault"] for i in wrong)),
            first_fault_reviewer_b=dict(Counter(b[i]["fault"] for i in wrong)),
            weak_awarded_wrong_ids=[i for i in wrong if k[i]["weak"]],
            target_explicit_before_a_wrong_final=[
                i for i in wrong if a[i]["role"] == b[i]["role"] == "ready"
            ],
        )
    for i in a:
        assert (a[i]["role"] == "correct") is k[i]["correct"]
    summary = dict(
        rows=len(a),
        control_count=sum(x["correct"] for x in k.values()),
        role_agreement=sum(a[i]["role"] == b[i]["role"] for i in a),
        fault_agreement=sum(a[i]["fault"] == b[i]["fault"] for i in a),
        fault_disagreements=[i for i in a if a[i]["fault"] != b[i]["fault"]],
        arms=by,
        note="Both readers agree that #23 explicitly reached the 240-dollar price, then gave the 80-dollar surcharge. Reader A calls choosing the extra cost a target/setup switch and reader B calls it a reporting error. The two readings of that distinction are retained.",
    )
    with (OUT / "fault-localization-summary.json").open("x") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
