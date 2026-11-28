"""Blind routing independent of gold. Raw declarations determine correctness only after readers have finished."""

from collections import Counter
import json
import random
import re
import sys
from fractions import Fraction
from importlib.metadata import version
from math_verify import parse, verify
from paired_risk_audit import math_ref, ref_number
from number_controls import verifier, records
from verifierlab.evaluate import score_prediction, diagnose_final_answer
from verifierlab.repair_policy import tag_priority_accuracy_reward
from natural_bank import BASE, write_json, write_rows


def literal(text, truncated):
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if (
        truncated
        or not lines
        or text.lower().count("<answer>") != 1
        or text.lower().count("</answer>") != 1
    ):
        return None
    if re.search(r"\\boxed\s*\{|####|\bfinal\s+answer\s*(?:is|:)", "\n".join(lines[:-1]), re.I):
        return None
    m = re.fullmatch(r"<answer>\s*([+-]?(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+))\s*</answer>", lines[-1])
    return str(Fraction(m.group(1))) if m else None


def run(name):
    assert version("math-verify") == "0.9.0"
    ds = BASE / name
    meta = {r["q"]: r for r in records(ds / "questions.jsonl")}
    cache = {}
    scored = []
    required = set()
    texts = set()
    by_identity = {}
    for r in records(ds / "answers.jsonl"):
        q = r["q"]
        gold = meta[q]["gold"]
        t = r["text"]
        ident = (q, t)
        z = score_prediction(q, t, gold, r["tokens"])
        z["truncated"] = r["truncated"]
        explicit = diagnose_final_answer(z)["explicit_final_answer"]
        ex = ref_number(explicit) if explicit is not None else None
        native = parse(t)

        def agrees(v):
            return bool(native and v is not None and verify(math_ref(v, cache), native))

        mv = agrees(gold)
        lines = [s.strip() for s in t.splitlines() if s.strip()]
        rewards = dict(
            mathverify=int(mv),
            last_line=int(verifier.weak_verifier(lines[-1] if lines else "", gold)),
            tag=int(tag_priority_accuracy_reward(z)),
            weak=int(z["weak_positive"]),
        )
        lit = literal(t, r["truncated"])
        mismatch = ex is None or not native or not agrees(ex) or (ex == gold) != mv
        if (
            lit is None
            or mismatch
            or any(rewards[k] != (lit == gold) for k in ("mathverify", "tag", "last_line"))
        ):
            required.add(ident)
        texts.add(ident)
        by_identity[ident] = dict(question=meta[q]["question"], completion=t)
        scored.append(
            dict(
                q=q,
                j=r["j"],
                rewards=rewards,
                format=int(z["format_compliant"]),
                disagree=int(mismatch),
                literal=lit,
            )
        )
    ids = {(r["q"], r["j"]): r["text"] for r in records(ds / "answers.jsonl")}
    assert len(ids) == len(scored) == 4 * len(meta)
    extra = set(
        random.Random(2026112802).sample(sorted(texts - required), min(80, len(texts - required)))
    )
    picked = sorted(required | extra)
    random.Random(2026112801).shuffle(picked)
    lookup = {ident: k for k, ident in enumerate(picked, 1)}
    for r in scored:
        r["read_id"] = lookup.get((r["q"], ids[r["q"], r["j"]]))
    public = [dict(i=i, **by_identity[ident]) for ident, i in lookup.items()]
    private = [dict(i=i, q=ident[0], control=ident in extra) for ident, i in lookup.items()]
    write_rows(ds / "review.jsonl", public)
    write_rows(ds / "review-key.jsonl", private)
    write_rows(ds / "scores.jsonl", scored)
    setup = dict(
        questions=len(meta),
        answers=len(scored),
        unique_texts=len(texts),
        mandatory_full_texts=len(required),
        random_agreement_controls=len(extra),
        total_to_blind_read=len(picked),
        mathverify=version("math-verify"),
        risk_groups=dict(Counter(r["feature"] for r in meta.values())),
    )
    write_json(ds / "setup.json", setup)
    print(json.dumps(setup), flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
