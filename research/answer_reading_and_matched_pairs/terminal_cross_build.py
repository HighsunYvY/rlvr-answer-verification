"""Split authentic final statements at premarked boundaries and pair them with both solutions' original prefixes."""

from collections import defaultdict
from fractions import Fraction
import json
import random
from number_controls import OUT, records


def main():
    shown = {r["i"]: r for r in records(OUT / "terminal-cross-read.jsonl")}
    key = {r["i"]: r for r in records(OUT / "terminal-cross-key.jsonl")}
    marks = {r["i"]: r for r in records(OUT / "terminal-cross-readings-before-key.jsonl")}
    secondary = {r["i"]: r for r in records(OUT / "terminal-cross-independent.jsonl")}
    assert set(shown) == set(key) == set(marks) == set(secondary) == set(range(1, 51))
    by_id = {r["id"]: r for r in json.loads((OUT / "processbench-math.json").read_text())}
    by_q = defaultdict(list)
    review = []
    for i, m in marks.items():
        k = key[i]
        r = by_id[k["native_id"]]
        s = shown[i]
        assert s["last_step"] == r["steps"][-1] and s["question"] == r["problem"]
        other = secondary[i]
        value = m["value"]
        x = Fraction(value) if value is not None else None
        z = Fraction(other["value"]) if other["value"] is not None else None
        if x != z:
            review.append(dict(i=i, first=value, second=other["value"]))
        txt = "\n\n".join(r["steps"])
        result = dict(
            i=i,
            id=r["id"],
            text=txt,
            gold=str(k["gold"]),
            official=k["official_correct"],
            value=value,
            usable=(value is not None and other["value"] is not None and x == z),
            reason=m["reason"] or other.get("reason"),
        )
        if result["usable"]:
            assert m["anchor"] and s["last_step"].count(m["anchor"]) == 1
            off = len(txt) - len(s["last_step"]) + s["last_step"].index(m["anchor"])
            result.update(prefix=txt[:off], claim=txt[off:])
            assert result["claim"] and result["prefix"] + result["claim"] == txt
        by_q[s["question"]].append(result)
    cases = []
    excluded = []
    key_issues = []
    for q, rows in by_q.items():
        assert len(rows) == 2 and rows[0]["gold"] == rows[1]["gold"]
        if not all(x["usable"] for x in rows):
            excluded.append(
                dict(
                    ids=[r["id"] for r in rows],
                    reason="at least one endpoint has no two-reader agreed numerical commitment",
                    details=[(r["i"], r["reason"]) for r in rows if not r["usable"]],
                )
            )
            continue
        if Fraction(rows[0]["value"]) == Fraction(rows[1]["value"]):
            excluded.append(dict(ids=[r["id"] for r in rows], reason="equal numerical commitments"))
            continue
        if any((Fraction(r["value"]) == Fraction(r["gold"])) != r["official"] for r in rows):
            key_issues.append([r["id"] for r in rows])
        for a in rows:
            for b in rows:
                cases.append(
                    dict(
                        question=q,
                        body_id=a["id"],
                        claim_id=b["id"],
                        original=a["id"] == b["id"],
                        full_text=a["prefix"] + b["claim"],
                        claim_text=b["claim"],
                        source_declared=a["value"],
                        target_declared=b["value"],
                        gold=a["gold"],
                        official_native_labels=[a["official"], b["official"]],
                    )
                )
    random.Random(650728).shuffle(cases)
    with (
        (OUT / "terminal-cross-reader-inputs.jsonl").open("x") as f,
        (OUT / "terminal-cross-score-key.jsonl").open("x") as k,
    ):
        for i, r in enumerate(cases, 1):
            f.write(
                json.dumps(
                    dict(
                        item=i, question=r["question"], full=r["full_text"], clause=r["claim_text"]
                    )
                )
                + "\n"
            )
            k.write(
                json.dumps(
                    {
                        "item": i,
                        **{
                            t: v
                            for t, v in r.items()
                            if t not in ("question", "full_text", "claim_text")
                        },
                    }
                )
                + "\n"
            )
    cfg = dict(
        pairs=len(cases) // 4,
        items=len(cases),
        excluded=excluded,
        reader_disagreements=review,
        external_native_label_conflicts=key_issues,
    )
    with (OUT / "terminal-cross-counts.json").open("x") as f:
        json.dump(cfg, f, indent=2)
    print(json.dumps(cfg))


if __name__ == "__main__":
    main()
