"""Replay the two frozen four-answer studies from their archived scores and blind readings."""
import argparse
import json
import re
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
from statistics import mean

from .cli import read_jsonl
from .utils import load_config
from .verifier import normalize_number, weak_verifier

RULES = ("weak", "tag", "last_line", "mathverify")
FLAGGED = {"prompt", "earlier_rhs"}


def reference_feature(question, reference):
    """Classify a GSM8K question before generation using its official worked solution."""
    work, sep, raw_gold = reference.rpartition("####")
    gold = normalize_number(raw_gold.strip())
    if not sep or gold is None:
        raise ValueError("Missing numeric GSM8K reference answer")
    if weak_verifier(question, raw_gold.strip()):
        return "prompt"
    operations = re.findall(r"<<([^<>]*)>>", work)
    results = [normalize_number(op.rsplit("=", 1)[1].strip()) if "=" in op else None
               for op in operations]
    if not results or None in results or results[-1] != gold:
        return "unknown_reference"
    return "earlier_rhs" if gold in results[:-1] else "neither"


def keyed_rows(path, key):
    rows = read_jsonl(path)
    indexed = {row[key]: row for row in rows}
    if len(rows) != len(indexed):
        raise ValueError(f"Duplicate {key} in {path}")
    return indexed


def numeric_truth(value, gold):
    if value == "NA":  # no numerical final declaration in the response
        return False
    if value is None or value == "?":
        raise ValueError("The point estimate requires resolved numerical readings")
    return Fraction(value) == Fraction(gold)


def score_group(rows):
    """Expected correct choice with uniform ties at correctness + 0.2 × format."""
    if sorted(row["j"] for row, _ in rows) != list(range(4)):
        raise ValueError("Expected members 0, 1, 2 and 3 exactly once")
    if any(type(right) is not bool for _, right in rows):
        raise ValueError("Every final declaration must have a resolved verdict")
    truth = [right for _, right in rows]
    outcomes = {}
    for rule in RULES:
        rewards = [row["rewards"][rule] for row, _ in rows]
        formats = [row["format"] for row, _ in rows]
        if any(x not in (0, 1) for x in rewards + formats):
            raise ValueError("Expected binary correctness and format rewards")
        scores = [5 * reward + fmt for reward, fmt in zip(rewards, formats, strict=True)]
        top = max(scores)
        chosen = mean(right for s, right in zip(scores, truth, strict=True) if s == top)
        outcomes[rule] = dict(chosen=chosen, gain=int(any(truth)) - chosen,
                              fp=sum(r and not y for r, y in zip(rewards, truth, strict=True)),
                              fn=sum(not r and y for r, y in zip(rewards, truth, strict=True)))
    return outcomes


def audit_probabilities(ranks, budget):
    """Marginal inclusion probabilities when higher ranks win and ties share the quota."""
    counts = Counter(ranks)
    remaining = budget
    probabilities = {}
    for rank, count in sorted(counts.items(), reverse=True):
        take = min(remaining, count)
        probabilities[rank] = take / count
        remaining -= take
    return [probabilities[rank] for rank in ranks]


def natural(panel):
    questions = keyed_rows(panel / "questions.jsonl", "q")
    reads = keyed_rows(panel / "adjudicated.jsonl", "i")
    groups = defaultdict(list)
    used_reads = set()
    for row in read_jsonl(panel / "scores.jsonl"):
        q = row["q"]
        value = row["literal"]
        if row["read_id"] is not None:
            used_reads.add(row["read_id"])
            value = reads[row["read_id"]]["declared"]
        groups[q].append((row, numeric_truth(value, questions[q]["gold"])))
    if not questions or groups.keys() != questions.keys() or used_reads != reads.keys():
        raise ValueError("Questions, scores and blind readings do not cover the same panel")
    outcomes = [score_group(groups[q]) for q in questions]
    flags = [record["feature"] in FLAGGED for record in questions.values()]
    disagreements = [sum(row["disagree"] for row, _ in groups[q]) for q in questions]
    n = len(questions)
    budget = max(1, (n + 5) // 10)
    policies = {"random": [0] * n, "flag": flags, "disagreement": disagreements}
    result = {}
    for rule in RULES:
        scores = [group[rule] for group in outcomes]
        base = 100 * mean(s["chosen"] for s in scores)
        audits = {}
        for policy, ranks in policies.items():
            weights = audit_probabilities(ranks, budget)
            fp = sum(w * s["fp"] for w, s in zip(weights, scores, strict=True))
            gain = 100 * mean(w * s["gain"] for w, s in zip(weights, scores, strict=True))
            audits[policy] = dict(expected_false_awards_found=fp, selected_correct_pct=base + gain)
        result[rule] = dict(false_awards=sum(s["fp"] for s in scores),
                            missed_correct=sum(s["fn"] for s in scores),
                            unaudited_correct_pct=base, policies=audits)
    return dict(questions=n, responses=4 * n, flagged=sum(flags), audited_questions=budget,
                oracle_correct_pct=100 * mean(any(y for _, y in groups[q]) for q in questions),
                rules=result)


def matched(directory):
    keys = keyed_rows(directory / "paired-risk-key.jsonl", "q")
    kept = set(load_config(directory / "paired-risk-screen.json")["kept_pair_ids"])
    reads = keyed_rows(directory / "paired-risk-answer-adjudicated.jsonl", "i")
    used_reads = set()
    groups = defaultdict(list)
    for row in read_jsonl(directory / "paired-risk-scored-preaudit.jsonl"):
        q = row["q"]
        if row["gold"] != keys[q]["gold"]:
            raise ValueError(f"Reference mismatch for {q}")
        if row["review_id"] is None:
            if row["truncated"] or not row["mv_supports_explicit_value"]:
                raise ValueError(f"Missing blind reading for {q}")
            right = row["explicit_correct"]
        else:
            used_reads.add(row["review_id"])
            right = numeric_truth(reads[row["review_id"]]["declared_value"], row["gold"])
        groups[q].append((row, right))
    kept_questions = {q for q, key in keys.items() if key["pair"] in kept}
    if groups.keys() != kept_questions or used_reads != reads.keys():
        raise ValueError("Scores or readings do not cover the retained pairs")
    pairs = defaultdict(list)
    by_role = {"flagged": [], "control": []}
    wrong = Counter()
    for q, rows in groups.items():
        key = keys[q]
        feature = reference_feature(key["question"], key["official_solution"])
        if feature != key["feature"] or feature == "unknown_reference":
            raise ValueError(f"Unmatched reference feature for {q}")
        role = "flagged" if feature in FLAGGED else "control"
        pairs[key["pair"]].append((role, key["gold"], key["n_calcs"]))
        by_role[role].append(score_group(rows))
        wrong[role] += sum(not right for _, right in rows)
    for members in pairs.values():
        if (len(members) != 2 or {m[0] for m in members} != by_role.keys()
                or len({m[1:] for m in members}) != 1):
            raise ValueError("Expected one flagged and one control with equal gold and step count")
    if not kept or pairs.keys() != kept:
        raise ValueError("Missing matched pairs")
    results = {}
    for role, panel in by_role.items():
        rates = {r: 100 * mean(g[r]["chosen"] for g in panel) for r in RULES}
        results[role] = dict(groups=len(panel), wrong=wrong[role],
                             weak_false_awards=sum(g["weak"]["fp"] for g in panel),
                             chosen_correct_pct=rates,
                             tag_minus_weak_pp=rates["tag"] - rates["weak"])
    diff = results["flagged"]["tag_minus_weak_pp"] - results["control"]["tag_minus_weak_pp"]
    # One switch per pair, averaged over both questions. Random chooses each side half the time.
    return dict(pairs=len(kept), roles=results, difference_in_gains_pp=diff,
                flag_minus_random_one_switch_per_pair_pp=diff / 4)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=("matched", "natural"))
    parser.add_argument("directory", type=Path, help="extracted study or natural panel directory")
    args = parser.parse_args()
    analyze = matched if args.study == "matched" else natural
    print(json.dumps(analyze(args.directory), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
