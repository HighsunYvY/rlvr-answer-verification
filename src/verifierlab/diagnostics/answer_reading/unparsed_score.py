"""Compare locked blind literal readings on complete development outputs where the formal evaluator abstained."""

from collections import Counter
from fractions import Fraction
import json
from math_verify import parse, verify
from verifierlab.scoring import verifier
from verifierlab.inputs.archive_paths import NUMBER_WORK as OUT, records


def rows(name):
    return list(records(OUT / name))


def main():
    read = rows("unparsed-read.jsonl")
    key = rows("unparsed-key.jsonl")
    labels = rows("unparsed-labels-before-key.jsonl")
    assert len(read) == len(key) == len(labels) == 46
    scores = []
    for text, metadata, label in zip(read, key, labels, strict=True):
        assert text["i"] == metadata["i"] == label["blind_id"]
        value = label["declared_value"]
        gold = metadata["gold"]
        judged = None if value is None else Fraction(value) == Fraction(gold.replace(",", ""))
        parsed = parse(text["completion"])
        ref = parse(r"$\boxed{" + gold + r"}$")
        assert ref and verify(ref, ref)
        scored = dict(
            i=text["i"],
            q=metadata["q"],
            declared=value,
            gold=gold,
            correct=judged,
            weak=verifier.weak_verifier(text["completion"], gold),
            mathverify=bool(parsed and verify(ref, parsed)),
            mathverify_items=[str(x) for x in parsed],
            pattern=label["pattern"],
            occurrences=len(metadata["seen"]),
            reason=sorted({entry["reason"] for entry in metadata["seen"]}),
        )
        scores.append(scored)

    def count(weight):
        c = Counter()
        for s in scores:
            state = {True: "right", False: "wrong", None: "unresolved"}[s["correct"]]
            n = s["occurrences"] if weight else 1
            c[state] += n
            for k in ("weak", "mathverify"):
                if s[k]:
                    c[state + "_" + k + "_awards"] += n
        return dict(c)

    summary = dict(
        unique=count(False),
        including_repeated=count(True),
        unique_questions=len({r["q"] for r in scores}),
        right_ids=[r["i"] for r in scores if r["correct"] is True],
        unresolved_ids=[r["i"] for r in scores if r["correct"] is None],
        explicitly_wrong_but_weak=[r["i"] for r in scores if r["correct"] is False and r["weak"]],
        explicitly_wrong_but_mathverify=[
            r["i"] for r in scores if r["correct"] is False and r["mathverify"]
        ],
    )
    with (OUT / "unparsed-scores.jsonl").open("x") as f:
        for s in scores:
            f.write(json.dumps(s) + "\n")
    with (OUT / "unparsed-summary.json").open("x") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
