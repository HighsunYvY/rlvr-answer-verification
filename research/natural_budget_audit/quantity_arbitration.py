"""Prepare an independently re-indexed blinded adjudication of potentially different target labels."""

import json
import random
from natural_bank import BASE, write_rows
from number_controls import records


def main():
    name = "quantity-review"
    src = BASE / name
    public = {r["i"]: r for r in records(src / "review.jsonl")}
    candidates = set()
    for who in ("a", "b"):
        d = json.loads((src / f"reader-{who}.json").read_text())
        assert d["coverage"] == [1, len(public)]
        candidates.update(map(int, d["cases"]))
    other = sorted(set(public) - candidates)
    rng = random.Random(2026112823)
    ids = sorted(candidates) + rng.sample(other, min(24, len(other)))
    rng.shuffle(ids)
    dest = BASE / "quantity-arbiter"
    dest.mkdir()
    write_rows(dest / "review.jsonl", [dict(public[i], i=j) for j, i in enumerate(ids, 1)])
    write_rows(
        dest / "map.jsonl",
        [dict(i=j, source_i=i, random_control=i not in candidates) for j, i in enumerate(ids, 1)],
    )
    print(json.dumps(dict(items=len(ids), extra_random_controls=len(ids) - len(candidates))))


if __name__ == "__main__":
    main()
