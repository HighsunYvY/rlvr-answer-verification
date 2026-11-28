"""Lock the two source-only exclusion lists before linking to any evaluation outcomes."""

import json
from natural_bank import BASE, write_json
from number_controls import records


def main():
    ref = BASE / "reference-review"
    arb = BASE / "reference-arbiter"
    reports = [
        {int(i): v for i, v in json.loads((ref / f"reader-{r}.json").read_text())["cases"].items()}
        for r in ("a", "b")
    ]
    third = json.loads((arb / "reading.json").read_text())
    mapping = {k["i"]: k["source_i"] for k in records(arb / "map.jsonl")}
    assert len(mapping) == third["coverage"][1] and third["coverage"][0] == 1
    arb_ex = {mapping[int(j)]: v for j, v in third["exclude"].items()}
    case_set = set(reports[0]) | set(reports[1]) | set(arb_ex)
    additional = {mapping[j] for j in third.get("root_rechecked_arbiter_ids", [])}
    excluded = {}
    precautionary = {}
    for i in sorted(case_set):
        entries = [rep[i] for rep in reports if i in rep]
        hard = sum(row[0] == "HARD" for row in entries)
        if i in arb_ex:
            reason = arb_ex[i]
        elif entries:
            reason = entries[0][1]
        else:
            raise AssertionError(i)
        precautionary[i] = reason
        if hard == 2 or (i in arb_ex and bool(entries)) or i in additional:
            excluded[i] = reason
    write_json(
        ref / "decisions.json",
        dict(
            rule="Both first readers independently classified as hard, or the third independently excludes and at least one initial reader identified a material or borderline issue. An extra concern on a random control is included only after an independent source-only check. Both initial trigger exclusions are additionally included before filtering.",
            exclude=excluded,
        ),
    )
    write_json(
        ref / "precautionary.json",
        dict(
            rule="All explicitly supported hard or borderline flags from either initial reader, the adjudicator's exclusions, and both predefined trigger exclusions; this is a conservative sensitivity population.",
            exclude=precautionary,
        ),
    )
    keys = {r["i"]: r["q"] for r in records(ref / "key.jsonl")}
    trigger = json.loads((ref / "protocol.json").read_text())["trigger_exclusions"]
    print(
        json.dumps(
            dict(
                adjudicated=len(set(trigger) | {keys[i] for i in excluded}),
                precautionary=len(set(trigger) | {keys[i] for i in precautionary}),
                arb_source_extra=sorted(set(arb_ex) - set(reports[0]) - set(reports[1])),
            )
        )
    )


if __name__ == "__main__":
    main()
