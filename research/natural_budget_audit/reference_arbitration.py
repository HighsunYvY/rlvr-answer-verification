"""Mask and independently shuffle all source-review flags alongside randomly selected unflagged prompts."""

import json
import random
from natural_bank import BASE, write_json, write_rows
from number_controls import records


def main():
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
    arb.mkdir()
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


if __name__ == "__main__":
    main()
