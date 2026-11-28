"""Draw unseen risk/control pairs matched on exact numeric gold and number of official annotated operations."""

from collections import Counter, defaultdict
import json
import random
import re
import pyarrow.parquet as pq
from fresh_draw import key
from number_controls import OUT, RUN, PROJECT, records, numerals
from development_strata import ng

SEED = 2026112695
N_PAIRS = 60


def write_rows(name, data):
    with (OUT / name).open("x") as f:
        for r in data:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    meta = json.loads((RUN / "preparation/preparation.json").read_text())
    from study_paths import gsm8k_main

    src = gsm8k_main(meta)
    (train,) = src.glob("train*.parquet")
    (test,) = src.glob("test*.parquet")
    rows = pq.read_table(train, columns=["question", "answer"]).to_pylist()
    used_text = {
        key(q) for q in pq.read_table(test, columns=["question"]).column("question").to_pylist()
    }
    used_ids = set()
    for split in ("sft", "grpo", "validation"):
        for row in records(RUN / "preparation/data" / f"{split}.jsonl"):
            used_text.add(key(row["prompt"][-1]["content"]))
            used_ids.add(row["sample_id"])
    for p in (PROJECT / "code/configs").glob("*"):
        if p.is_file() and p.suffix in {".json", ".yaml"}:
            used_ids.update(re.findall(r"\btrain:\d+\b", p.read_text()))
    for row in records(OUT / "fresh-draw.jsonl"):
        used_ids.add(row["id"])
    for q in used_ids:
        used_text.add(key(rows[int(q.split(":")[1])]["question"]))
    groups = defaultdict(lambda: [[], []])
    all_valid = Counter()
    pool = 0
    for idx, row in enumerate(rows):
        q = row["question"]
        norm = key(q)
        if norm in used_text:
            continue
        used_text.add(norm)
        pool += 1
        explanation, official = row["answer"].split("####")
        gold = ng(official.strip())
        expr = re.findall(r"<<([^<>]*)>>", explanation)
        vals = [ng(v.rsplit("=", 1)[-1].strip()) if "=" in v else None for v in expr]
        if not vals or not all(x is not None for x in vals) or vals[-1] != gold:
            continue
        if gold in numerals(q)[0]:
            feature = "prompt"
        elif gold in vals[:-1]:
            feature = "earlier_rhs"
        else:
            feature = "neither"
        flagged = feature != "neither"
        all_valid[feature] += 1
        groups[gold, len(vals)][int(flagged)].append(
            dict(
                q=f"train:{idx}",
                question=q,
                official_solution=row["answer"],
                gold=gold,
                n_calcs=len(vals),
                feature=feature,
            )
        )
    assert pool == 6290 - 48
    rng = random.Random(SEED)
    possible = []
    for k, (controls, flagged) in sorted(groups.items()):
        rng.shuffle(controls)
        rng.shuffle(flagged)
        possible.extend(zip(controls, flagged))
    chosen = rng.sample(possible, N_PAIRS)
    assigned = []
    labels = []
    for i, (ctrl, flag) in enumerate(chosen, 1):
        assert flag["gold"] == ctrl["gold"] and flag["n_calcs"] == ctrl["n_calcs"]
        for row in (ctrl, flag):
            assigned.append(dict(pair=i, **row))
    assert len({r["q"] for r in assigned}) == 2 * N_PAIRS
    shuffled = rng.sample(assigned, len(assigned))
    for i, r in enumerate(shuffled, 1):
        r["review_id"] = i
        labels.append(dict(i=i, question=r["question"], reference=r["official_solution"]))
    protocol = dict(
        seed=SEED,
        eligible_unseen_questions=pool,
        parseable_final_calculator=all_valid,
        possible_one_to_one_pairs=len(possible),
        draw_pairs=N_PAIRS,
        design="One flagged and one unflagged official train question per matched pair. Exact normalized gold and count of annotated calculations are identical. Whole questions, without replacement. Final reference calculation must produce the gold. Test question strings for deduplication only, no test answers. Exclude all frozen project training/validation/panel rows and prior fresh draw.",
        flag="Gold is a whole numeric literal in the question, or is the explicit numeric result of a pre-final reference calculation. Only prior results before the last annotated calculation count.",
        screening="Model has not run. Two anonymous reference reviews. Exclude the entire pair for a material ambiguity or erroneous reference in either member, without editing or replacing it. Judge normal textbook conventions in context. Resolve genuine disagreement on text before opening any outputs.",
        generation="Use frozen 1.5B E1, project system prompt, four stochastic outputs per question, temperature 0.8, top-p 0.95, max512, one fixed sampling seed, one group per question. Standard bf16 single-GPU batch size eight responses. Record package versions, seed, stop reason, GPU and run time.",
        endpoint="Per question select uniformly among candidates tied for the maximum of 5 times binary correctness reward plus binary format reward. Compute increase in probability that the selected candidate actually declares the gold after switching from full-text weak to tag-priority. Compare that increase for flagged minus matched control, averaged by pair. Descriptive mixed, all-right, all-wrong group counts and known-wrong awards/corrections shown separately. This observational comparison controls two features, does not randomize question text, and does not train or estimate population prevalence.",
        measurement="Accept clear project-declared numbers when corroborated by independent unmodified Math-Verify; blind-read all scorer disagreements and unread or truncated outputs, and audit changed choices as needed. Use extremal bounds for genuinely unresolved labels, one shared label per identical question/text, and pair bootstrap for sampling uncertainty. Report both even with null or reverse results. No parameter tuning or early peek.",
        small_sample="Target 60 pairs before reference-only screening; 480 maximum completions. One independently sampled group per question. Analysis targets common-support pairs only.",
    )
    with (OUT / "paired-risk-protocol.json").open("x") as f:
        json.dump(protocol, f, indent=2)
    write_rows("paired-risk-key.jsonl", shuffled)
    write_rows("paired-risk-review.jsonl", labels)
    print(
        json.dumps(
            dict(
                unseen=pool,
                eligible=all_valid,
                potential=len(possible),
                pairs=len(chosen),
                types=Counter(r["feature"] for r in assigned),
            )
        )
    )


if __name__ == "__main__":
    main()
