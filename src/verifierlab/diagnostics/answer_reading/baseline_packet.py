"""Design a one-shot measurement audit of the archived two baselines. No regeneration or changes to the formal files."""

from collections import defaultdict
import json
import random
from verifierlab.inputs.archive_paths import NUMBER_WORK as OUT, RUN, records
from verifierlab.scoring.evaluate import diagnose_final_answer


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    protocol = dict(
        scope="Only the stored E0 and E1 baseline output; no GRPO arm, new generation or changes to formal metrics.",
        question="How many additional archived responses stated a correct numerical answer even though the frozen explicit-final parser abstained?",
        estimand="Finite 800 stored responses per baseline. Preserve determinate labels. Count a newly read response only if its final requested value is clearly stated and correct. Report uncertain separately.",
        announced_counts={"E0": [258, 112, 430], "E1": [403, 381, 16]},
        selection="48 of the E0 unknowns sampled uniformly without replacement over response IDs, census of all 16 E1 unknowns. For each arm, hide four sampled known-correct and four known-wrong controls among them. Freeze once, no resizing or reroll.",
        sampling_seed=4087316,
        shuffle_seed=9350711,
        reading="Question and generated text only. Read the student's final committed answer to the requested quantity, in requested units. A clearly designated answer tag controls when reasoning differs. Accept explicit equivalent units and uniquely stated arithmetic. Give null for unresolved alternatives or an unfinished calculation with no answer. A cutoff can still contain an earlier unequivocal final commitment; no solving missing steps. Partial answer to a different quantity does not qualify. Reviewer is one assistant, saw previous reports but receives no gold or checkpoint in the reading packet.",
        inference="Two-sided 95% exact finite-population hypergeometric interval for total additionally correct E0 cases, conditional on the fixed 430 and locked readings. E1 additional count exact. Range will also allow unresolved explicit values to be correct. Controls descriptive. For an interval that also covers the maximal-unknown endpoint use Bonferroni one-sided 97.5% limits on clearly correct and possibly correct. No extrapolation beyond stored outputs.",
        use="Supplemental accuracy-under-reading audit. Do not use these examples to choose or tune graders, prompts, training settings or follow-up questions.",
    )
    with (OUT / "baseline-audit-protocol.json").open("x") as f:
        json.dump(protocol, f, indent=2)
    data = {r["sample_id"]: r for r in records(RUN / "preparation/data/test.jsonl")}
    assert len(data) == 200
    rng = random.Random(protocol["sampling_seed"])
    entries = []
    for arm in ("E0", "E1"):
        strata = defaultdict(list)
        for r in records(RUN / (arm.lower() + "-test") / "scored.jsonl"):
            assert r["ground_truth"] == data[r["source_sample_id"]]["ground_truth"]
            final = diagnose_final_answer(r)["explicit_final_correct"]
            strata[{None: "unknown", False: "wrong", True: "right"}[final]].append(r)
        assert [len(strata[k]) for k in ("right", "wrong", "unknown")] == protocol[
            "announced_counts"
        ][arm]
        for k in ("unknown", "right", "wrong"):
            n = (48 if arm == "E0" else 16) if k == "unknown" else 4
            options = sorted(strata[k], key=lambda r: r["sample_id"])
            for r in rng.sample(options, n):
                entries.append((arm, k, r))
    random.Random(protocol["shuffle_seed"]).shuffle(entries)
    with (
        (OUT / "baseline-audit-read.jsonl").open("x") as f,
        (OUT / "baseline-audit-key.jsonl").open("x") as hidden,
    ):
        for i, (arm, k, r) in enumerate(entries, 1):
            source = data[r["source_sample_id"]]
            f.write(
                json.dumps(
                    dict(i=i, question=source["prompt"][-1]["content"], completion=r["completion"])
                )
                + "\n"
            )
            hidden.write(
                json.dumps(
                    dict(
                        i=i,
                        arm=arm,
                        stratum=k,
                        id=r["sample_id"],
                        q=r["source_sample_id"],
                        truncated=r["truncated"],
                        gold=r["ground_truth"],
                    )
                )
                + "\n"
            )
    print(len(entries))


if __name__ == "__main__":
    main()
