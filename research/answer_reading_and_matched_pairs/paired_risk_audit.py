"""Create a blind audit for every response affecting a paired selection contrast."""

from collections import defaultdict
from fractions import Fraction
from importlib.metadata import version
import json
import random
from math_verify import parse, verify
from paired_risk_write import write_rows
from number_controls import OUT, records, verifier
from verifierlab.evaluate import score_prediction, diagnose_final_answer
from verifierlab.repair_policy import tag_priority_accuracy_reward

UNITS = 12


def tie_units(scores):
    assert len(scores) == 4
    top = max(scores)
    return [UNITS // scores.count(top) if s == top else 0 for s in scores]


def ref_number(s):
    z = verifier.normalize_number(s)
    if z is None:
        return None
    v = Fraction(str(z))
    return str(v)


def math_ref(s, cache):
    f = Fraction(s)
    key = str(f)
    if key not in cache:
        expr = (
            str(f.numerator)
            if f.denominator == 1
            else r"\frac{" + str(f.numerator) + "}{" + str(f.denominator) + "}"
        )
        parsed = parse(r"$\boxed{" + expr + "}$")
        assert parsed and verify(parsed, parsed)
        cache[key] = parsed
    return cache[key]


def main():
    assert version("math-verify") == "0.9.0"
    run = json.loads((OUT / "paired-risk-run.json").read_text())
    keep = set(json.loads((OUT / "paired-risk-screen.json").read_text())["kept_pair_ids"])
    src = {r["q"]: r for r in records(OUT / "paired-risk-key.jsonl") if r["pair"] in keep}
    natural = defaultdict(list)
    for path in sorted((OUT / "paired-risk-batches").glob("*.jsonl")):
        for r in records(path):
            natural[r["q"]].append(r)
    assert set(src) == set(natural) and len(src) * 4 == run["responses"]
    cache = {}
    files = []
    required = set()
    non_text = {}
    for q, meta in src.items():
        gold = ref_number(meta["gold"])
        expect = math_ref(gold, cache)
        rows = []
        for r in sorted(natural[q], key=lambda x: x["j"]):
            s = score_prediction(q, r["completion"], meta["gold"], r["generated_tokens"])
            s["truncated"] = r["truncated"]
            d = diagnose_final_answer(s)
            explicit = (
                ref_number(d["explicit_final_answer"])
                if d["explicit_final_answer"] is not None
                else None
            )
            tag_num = ref_number(s["parsed_answer"]) if s["parsed_answer"] is not None else None
            out = parse(r["completion"])
            mv = bool(out and verify(expect, out))
            mv_agrees_value = bool(
                explicit is not None and out and verify(math_ref(explicit, cache), out)
            )
            nonempty = [line.strip() for line in r["completion"].splitlines() if line.strip()]
            last = nonempty[-1] if nonempty else ""
            a = dict(
                weak=int(s["weak_positive"]),
                tag=int(tag_priority_accuracy_reward(s)),
                last_line=int(verifier.weak_verifier(last, meta["gold"])),
                mathverify=int(mv),
            )
            id_ = (q, r["completion"])
            non_text.setdefault(id_, []).append(r["j"])
            if (
                r["truncated"]
                or explicit is None
                or not mv_agrees_value
                or d["explicit_final_correct"] != mv
            ):
                required.add(id_)
            rows.append(
                dict(
                    q=q,
                    j=r["j"],
                    text=r["completion"],
                    gold=gold,
                    parsed_tag=tag_num,
                    project_declared=explicit,
                    explicit_correct=d["explicit_final_correct"],
                    truncated=r["truncated"],
                    format=int(s["format_compliant"]),
                    rewards=a,
                    mv_supports_explicit_value=mv_agrees_value,
                )
            )
        assert [r["j"] for r in rows] == list(range(4))
        probs = {
            rule: tie_units([5 * r["rewards"][rule] + r["format"] for r in rows])
            for rule in rows[0]["rewards"]
        }
        for i, r in enumerate(rows):
            r["pick_units"] = {k: v[i] for k, v in probs.items()}
            # All nonzero coefficients in the main and two prespecified scoring contrasts
            # go to both readers, even when the two automatic graders already agree.
            if len(set(r["pick_units"].values())) > 1:
                required.add((q, r["text"]))
        files.extend(rows)
    rng = random.Random(2026112699)
    other = sorted(set(non_text) - required)
    controls = set(rng.sample(other, min(8, len(other))))
    selected = sorted(required | controls)
    rng.shuffle(selected)
    index = {k: i for i, k in enumerate(selected, 1)}
    key_rows = []
    blind = []
    for (q, txt), i in index.items():
        blind.append(dict(i=i, question=src[q]["question"], completion=txt))
        key_rows.append(dict(i=i, q=q, members=non_text[q, txt], control=(q, txt) in controls))
    for r in files:
        r["review_id"] = index.get((r["q"], r["text"]))
    write_rows("paired-risk-scored-preaudit.jsonl", files)
    write_rows("paired-risk-answer-review.jsonl", blind)
    write_rows("paired-risk-answer-key.jsonl", key_rows)
    print(
        json.dumps(
            dict(
                generated=len(files),
                unique_texts=len(non_text),
                requires_read=len(required),
                controls=len(controls),
                blind=len(blind),
            )
        )
    )


if __name__ == "__main__":
    main()
