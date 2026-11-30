"""Draw unseen risk/control pairs matched on exact numeric gold and number of official annotated operations."""

from collections import Counter, defaultdict
import json
import random

from verifierlab.inputs.archive_paths import NUMBER_WORK as OUT, records
from verifierlab.inputs.unseen_questions import unused_training_rows
from verifierlab.scoring.verifier import normalize_number
from verifierlab.selection.artifacts import put_text, write_rows
from verifierlab.selection.rules import reference_stratum
from verifierlab.utils import REPO_ROOT


def main():
    configs = REPO_ROOT / "configs"
    protocol_text = (configs / "e6-matched.json").read_text()
    protocol = json.loads(protocol_text)
    prior_ids = {r["id"] for r in records(OUT / "fresh-draw.jsonl")}
    groups = defaultdict(lambda: [[], []])
    all_valid = Counter()
    pool = 0
    for idx, row in unused_training_rows(prior_ids):
        pool += 1
        q = row["question"]
        _, raw_gold = row["answer"].split("####")
        gold = normalize_number(raw_gold.strip())
        if gold is None:
            continue
        feature, n_calcs = reference_stratum(q, row["answer"], require_calculations=True)
        if feature == "unknown_reference":
            continue
        flagged = feature != "neither"
        all_valid[feature] += 1
        groups[str(gold), n_calcs][int(flagged)].append(
            dict(
                q=f"train:{idx}",
                question=q,
                official_solution=row["answer"],
                gold=str(gold),
                n_calcs=n_calcs,
                feature=feature,
            )
        )
    assert pool == protocol["eligible_unseen_questions"]
    assert dict(all_valid) == protocol["parseable_final_calculator"]
    rng = random.Random(protocol["seed"])
    possible = []
    for _, (controls, flagged) in sorted(groups.items()):
        rng.shuffle(controls)
        rng.shuffle(flagged)
        possible.extend(zip(controls, flagged))
    assert len(possible) == protocol["possible_one_to_one_pairs"]
    chosen = rng.sample(possible, protocol["draw_pairs"])
    assigned = []
    labels = []
    for i, (ctrl, flag) in enumerate(chosen, 1):
        assert flag["gold"] == ctrl["gold"] and flag["n_calcs"] == ctrl["n_calcs"]
        for row in (ctrl, flag):
            assigned.append(dict(pair=i, **row))
    assert len({r["q"] for r in assigned}) == 2 * protocol["draw_pairs"]
    shuffled = rng.sample(assigned, len(assigned))
    for i, r in enumerate(shuffled, 1):
        r["review_id"] = i
        labels.append(dict(i=i, question=r["question"], reference=r["official_solution"]))
    put_text(OUT / "paired-risk-protocol.json", protocol_text)
    put_text(
        OUT / "paired-risk-secondary-protocol.json",
        (configs / "e6-matched-secondary.json").read_text(),
    )
    write_rows(OUT / "paired-risk-key.jsonl", shuffled)
    write_rows(OUT / "paired-risk-review.jsonl", labels)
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
