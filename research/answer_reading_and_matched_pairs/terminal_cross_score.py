"""Compare outcome grading and exact declared-value recovery for native versus crossed final claims."""

from collections import Counter, defaultdict
from fractions import Fraction
import json
import re
from math_verify import parse, verify
from number_controls import OUT, records, verifier


def read_value(text):
    value = text.strip()
    if value.upper() == "UNKNOWN":
        return None, "abstain"
    if value.startswith("$") and value.endswith("$"):
        value = value[1:-1].strip()
    if value.startswith(r"\(") and value.endswith(r"\)"):
        value = value[2:-2].strip()
    if m := re.fullmatch(r"\\boxed\{(.*)\}", value):
        value = m[1].strip()
    if m := re.fullmatch(r"\\(?:d?frac|tfrac)\{([+-]?\d+)\}\{([+-]?\d+)\}", value):
        value = m[1] + "/" + m[2]
    numeric = verifier.normalize_number(value)
    return numeric, "number" if numeric is not None else "unparsed"


def last_num(text):
    scanned = re.sub(r"([0-9])[.,](?=\s|$|<)", r"\1 ", text)
    last = None
    for m in verifier._TOKEN.finditer(scanned):
        last = verifier.normalize_number(m.group())
    return last


def latex_value(x):
    frac = Fraction(x)
    expr = (
        str(frac.numerator)
        if frac.denominator == 1
        else r"\frac{" + str(frac.numerator) + "}{" + str(frac.denominator) + "}"
    )
    res = parse(r"$\boxed{" + expr + r"}$")
    assert res and verify(res, res)
    return res


def main():
    cross = {r["item"]: r for r in records(OUT / "terminal-cross-reader-inputs.jsonl")}
    key = {r["item"]: r for r in records(OUT / "terminal-cross-score-key.jsonl")}
    responses = {
        (r["item"], r["view"]): r["raw"] for r in records(OUT / "terminal-cross-predicted.jsonl")
    }
    assert set(cross) == set(key) and len(responses) == 2 * len(cross)
    c = defaultdict(Counter)
    paired = defaultdict(dict)
    details = []
    for i, r in cross.items():
        k = key[i]
        target = Fraction(k["target_declared"])
        body = Fraction(k["source_declared"])
        gold = Fraction(k["gold"])
        right = target == gold
        native = k["original"]
        assert native or target != body
        category = ("native" if native else "crossed") + (
            "_correct_clause" if right else "_wrong_clause"
        )
        for view in ("full", "clause"):
            t = r[view]
            raw = responses[i, view]
            num, fstatus = read_value(raw)
            last = last_num(t)
            sx = parse(t)
            targets = {str(z): latex_value(z) for z in {target, body, gold}}

            def is_same(v):
                return bool(sx and verify(targets[str(v)], sx))

            methods = {
                "last": (
                    last == target,
                    last == body,
                    last == gold,
                    "number" if last is not None else "unparsed",
                ),
                "mathverify": (
                    is_same(target),
                    is_same(body),
                    is_same(gold),
                    "parsed" if sx else "unparsed",
                ),
                "qwen": (num == target, num == body, num == gold, fstatus),
                "weak": (None, None, verifier.weak_verifier(t, k["gold"]), "binary"),
            }
            for method, (gives_target, gives_body, awards, status) in methods.items():
                name = view + "/" + method
                for keyname in ("all", category):
                    d = c[name + "/" + keyname]
                    d["n"] += 1
                    d["correct_clauses"] += right
                    d["wrong_clauses"] += not right
                    d["false_awards"] += awards and not right
                    d["missed_correct"] += (not awards) and right
                    d["correct_binary_decisions"] += awards == right
                    d["faithful_values"] += gives_target is True
                    d["unparsed"] += status == "unparsed"
                    d["abstentions"] += status == "abstain"
                    if not native:
                        d["follows_recipient_over_donor"] += (
                            gives_body is True and gives_target is not True
                        )
                        d["neither_value"] += gives_body is False and gives_target is False
                paired[name, k["body_id"]][k["claim_id"]] = (gives_target, awards == right)
                details.append(
                    dict(
                        i=i,
                        native=native,
                        context=view,
                        method=method,
                        status=status,
                        body_id=k["body_id"],
                        claim_id=k["claim_id"],
                        faithful=gives_target,
                        read_original=gives_body,
                        awarded=awards,
                        claim_correct=right,
                        raw=raw
                        if method == "qwen"
                        else ([str(x) for x in sx] if method == "mathverify" else None),
                    )
                )
    pairs = defaultdict(Counter)
    for (n, _), v in paired.items():
        assert len(v) == 2
        cc = pairs[n]
        cc["bodies"] += 1
        cc["verdict_right_for_both"] += all(z[1] for z in v.values())
        if not n.endswith("weak"):
            cc["value_right_for_both"] += all(z[0] for z in v.values())
    result = dict(
        comparisons={k: dict(v) for k, v in c.items()},
        pairs_by_body={k: dict(v) for k, v in pairs.items()},
    )
    with (OUT / "terminal-cross-summary.json").open("x") as f:
        json.dump(result, f, indent=2)
    with (OUT / "terminal-cross-scored.jsonl").open("x") as f:
        for r in details:
            f.write(json.dumps(r) + "\n")
    print(json.dumps(result["pairs_by_body"]))
    print(
        json.dumps(
            {
                k: {
                    s: v.get(s, 0)
                    for s in ("n", "faithful_values", "false_awards", "missed_correct", "unparsed")
                }
                for k, v in c.items()
                if k.endswith("/all")
            }
        )
    )


if __name__ == "__main__":
    main()
