"""Score each candidate and reconcile the independent numeric readings."""

from collections import Counter
from fractions import Fraction
from importlib.metadata import version
import json
from pathlib import Path
import random
import re

from verifierlab.inputs.archive_paths import records
from verifierlab.scoring.verifier import weak_verifier
from verifierlab.selection.artifacts import write_json, write_rows
from verifierlab.selection.replay import keyed_rows
from .bank import panel_directory, protocol_seeds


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


def score_answers(name="archive"):
    ds = panel_directory(name)
    from math_verify import parse, verify
    from verifierlab.learning.repair_policy import tag_priority_accuracy_reward
    from verifierlab.scoring.evaluate import diagnose_final_answer, score_prediction
    from verifierlab.selection.math_grader import math_ref, ref_number

    assert version("math-verify") == "0.9.0"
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
            last_line=int(weak_verifier(lines[-1] if lines else "", gold)),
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
    seeds = protocol_seeds()
    extra = set(
        random.Random(seeds["agreement_controls"]).sample(sorted(texts - required), min(80, len(texts - required)))
    )
    picked = sorted(required | extra)
    random.Random(seeds["blind"]).shuffle(picked)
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


def normalize(v):
    return v if v in ("NA", "?") else str(Fraction(v))


def review_packet(directory):
    """Bind each blind ID to its question, response text and original group members."""
    public = keyed_rows(directory / "review.jsonl", "i")
    keys = keyed_rows(directory / "review-key.jsonl", "i")
    questions = keyed_rows(directory / "questions.jsonl", "q")
    if keys.keys() != public.keys():
        raise ValueError("Blind packet and private review key cover different IDs")
    frame = {}
    by_text = {}
    for i, row in public.items():
        q = keys[i]["q"]
        identity = (q, row["completion"])
        if (type(i) is not int or q not in questions or questions[q]["question"] != row["question"]
                or identity in by_text or type(keys[i]["control"]) is not bool):
            raise ValueError(f"Invalid or duplicate blind-packet identity at {i}")
        by_text[identity] = i
        frame[i] = dict(question=row["question"], completion=row["completion"], q=q,
                        control=keys[i]["control"], members={})

    answers = {}
    for row in records(directory / "answers.jsonl"):
        key = (row["q"], row["j"])
        if key in answers:
            raise ValueError(f"Duplicate answer {key}")
        answers[key] = row
    expected = {(q, j) for q in questions for j in range(4)}
    if answers.keys() != expected:
        raise ValueError("Expected four answers per question in the review bank")
    for row in records(directory / "scores.jsonl"):
        key = (row["q"], row["j"])
        if key not in expected:
            raise ValueError(f"Duplicate or unexpected scored member {key}")
        expected.remove(key)
        answer = answers[key]
        i = by_text.get((row["q"], answer["text"]))
        if i != row["read_id"]:
            raise ValueError(f"Blind read ID differs from the answer text at {key}")
        if i is not None:
            frame[i]["members"][row["j"]] = answer["truncated"]
    if expected or any(not item["members"] for item in frame.values()):
        raise ValueError("Incomplete scored members or unmatched blind entries")
    return frame


def read_values(path, frame, expected, *, legacy=False):
    rows = keyed_rows(path, "i")
    if rows.keys() != expected or any(type(i) is not int for i in rows):
        raise ValueError(f"Reading IDs differ from the expected blind IDs in {path.name}")
    for i, row in rows.items():
        if not legacy or "question" in row or "completion" in row:
            if any(row.get(field) != frame[i][field] for field in ("question", "completion")):
                raise ValueError(f"Reading {i} in {path.name} does not match the blind text")
    return {i: normalize(row["v"]) for i, row in rows.items()}


def lock_answers(name="archive", *, from_archive=None):
    ds = panel_directory(name)
    frame = review_packet(ds)
    source = ds
    if from_archive is not None:
        source = Path(from_archive).resolve()
        if source == ds.resolve() or review_packet(source) != frame:
            raise ValueError("Restore readings from a separate original archive with matching candidates")
    expected = set(frame)
    a, b = (read_values(source / f"reader-{code}.jsonl", frame, expected,
                        legacy=from_archive is not None) for code in ("a", "b"))
    diff = {i: (a[i], b[i]) for i in expected if a[i] != b[i]}
    overrides = ds / "reading-adjudication.jsonl"
    override = {}
    if overrides.is_file():
        override = read_values(overrides, frame, set(diff))
    elif from_archive is not None and (source / "reading-adjudication.json").is_file():
        archived = json.loads((source / "reading-adjudication.json").read_text())
        override = {int(i): normalize(v) for i, v in archived.items()}
    elif from_archive is not None and (source / "adjudicated.jsonl").is_file():
        settled = keyed_rows(source / "adjudicated.jsonl", "i")
        if settled.keys() != expected or any(normalize(settled[i]["declared"]) != a[i]
                                             for i in expected - diff.keys()):
            raise ValueError("Archived final readings conflict with agreement or coverage")
        override = {i: normalize(settled[i]["declared"]) for i in diff}
    if set(override) != set(diff):
        print("Blind reconciliation required for IDs", sorted(diff))
        return 2
    final = {i: normalize(override[i]) if i in override else a[i] for i in expected}
    scores = list(records(ds / "scores.jsonl"))
    controls = {
        r["read_id"]: r["literal"] for r in scores if r["read_id"] and frame[r["read_id"]]["control"]
    }
    mismatches = {i for i, v in controls.items() if v != final[i]}
    if mismatches:
        print(
            "Expand full-text review of literal-declaration controls before unrestricted reporting:",
            sorted(mismatches),
        )
        return 3
    write_rows(ds / "adjudicated.jsonl", [dict(i=i, declared=v) for i, v in sorted(final.items())])
    write_json(
        ds / "reading-quality.json",
        dict(
            independent_unique_texts=len(expected),
            identical_normalized=len(expected) - len(diff),
            adjudicated_disagreement_ids=sorted(diff),
            blind_random_agreement_controls=len(controls),
            literal_disagreements=len(mismatches),
            no_final=sum(v == "NA" for v in final.values()),
            ambiguous=sum(v == "?" for v in final.values()),
        ),
    )
    print((ds / "reading-quality.json").read_text(), flush=True)
    return 0
