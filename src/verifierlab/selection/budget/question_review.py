"""Prepare blind source review, independent adjudication, and the two frozen exclusion lists."""

import json
import random

from verifierlab.inputs.archive_paths import NATURAL_WORK as BASE, records
from verifierlab.selection.artifacts import write_json, write_rows
from .bank import official_test


def prepare():
    root = BASE / "reference-review"
    root.mkdir(parents=True, exist_ok=True)
    src = official_test()
    qs = list(records(BASE / "archive/questions.jsonl"))
    rng = random.Random(2026112831)
    rng.shuffle(qs)
    rows = []
    mapping = []
    for i, r in enumerate(qs, 1):
        ref = src[int(r["q"].split(":")[1])]
        assert ref["question"].strip() == r["question"]
        rows.append(dict(i=i, question=ref["question"], completion=ref["answer"]))
        mapping.append(dict(i=i, q=r["q"]))
    write_json(
        root / "protocol.json",
        dict(
            scope="Recheck the entire historical 200-prompt panel independently of scores after two concerns emerged. Retain the pre-specified 200-item results and additionally compute an outcome-blind question-screened sensitivity analysis. No original question or official label is edited or replaced.",
            trigger_exclusions={
                "test:988": "Counts shoes in question; reference counts purchasable pairs.",
                "test:1208": "Transaction-wide vs per-copy purchase/profit lacks a specified quantity; unit interpretation affects the diagnosis.",
            },
            review="Only question and official worked answer shown in shuffled order to two independent readers. Identify material contradiction, erroneous gold, missing condition with a defensible alternative outcome, or inconsistent unit/object. Conventional textbook assumptions, harmless prose/arithmetic artifacts not changing the requested value, and alternative derivations alone do not warrant exclusion. Concrete disagreements are adjudicated on the reference texts before joining with any scores; do not scan further answer cohorts.",
            decision="Freeze excluded IDs and reasons before recomputing any filtered statistic. Apply the same exclusions to all fixed policies, including both endpoints. No replacements.",
        ),
    )
    write_rows(root / "review.jsonl", rows)
    write_rows(root / "key.jsonl", mapping)
    print(len(rows), "masked source questions and references")


def arbitrate():
    ds = BASE / "reference-review"
    arb = BASE / "reference-arbiter"
    public = {r["i"]: r for r in records(ds / "review.jsonl")}
    flag = set()
    for code in ("a", "b"):
        report = json.loads((ds / f"reader-{code}.json").read_text())
        assert report["coverage"] == [1, len(public)]
        flag.update(map(int, report["cases"]))
    prereg = json.loads((ds / "protocol.json").read_text())["trigger_exclusions"]
    added = {r["i"] for r in records(ds / "key.jsonl") if r["q"] in prereg}
    flag |= added
    rng = random.Random(2026112833)
    selected = sorted(flag) + rng.sample(
        sorted(set(public) - flag), min(10, len(public) - len(flag))
    )
    rng.shuffle(selected)
    arb.mkdir(parents=True, exist_ok=True)
    write_rows(arb / "review.jsonl", [dict(public[i], i=j) for j, i in enumerate(selected, 1)])
    write_rows(
        arb / "map.jsonl",
        [dict(i=j, source_i=i, control=i not in flag) for j, i in enumerate(selected, 1)],
    )
    write_json(
        arb / "protocol.json",
        dict(
            criterion="A material quality defect is one affecting the answer under a natural reading. For disputed cases use the independent source-only adjudication and the literal text; conventional word-problem assumptions alone are not a defect. Additional potential exclusions are decided before inspecting effects. Two previously identified quantity ambiguities are already excluded in this sensitivity population."
        ),
    )
    print(len(selected), "anonymous source reviews")


def lock():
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
