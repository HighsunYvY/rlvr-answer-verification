"""Build a model-anonymous error-location packet for the pre-existing fresh panel."""

import json
import random
from verifierlab.inputs.archive_paths import NUMBER_WORK as OUT, records


def write_rows(name, rows):
    with (OUT / name).open("x") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    source = {r["id"]: r for r in records(OUT / "fresh-draw.jsonl")}
    raw = {(r["id"], r["arm"]): r for r in records(OUT / "fresh-raw.jsonl")}
    scores = list(records(OUT / "fresh-scores.jsonl"))
    wrong = [r for r in scores if r["readable_correct"] is False]
    correct = [r for r in scores if r["readable_correct"] is True]
    assert len(scores) == 80 and len(wrong) == 19
    rng = random.Random(2026112693)
    # Include ordinary correct controls from questions where neither model made a final error.
    wrong_q = {r["q"] for r in wrong}
    both_right = sorted({r["q"] for r in correct if r["q"] not in wrong_q})
    control_questions = rng.sample(both_right, 5)
    controls = [
        rng.choice(sorted([r for r in correct if r["q"] == q], key=lambda r: r["arm"]))
        for q in control_questions
    ]
    select = wrong + controls
    rng.shuffle(select)
    protocol = dict(
        panel="All 19 incorrect natural outputs of the existing 40-problem paired greedy panel plus five controls selected from distinct jointly correct questions before fault review.",
        definitions=dict(
            ready="A candidate explicitly computes or states the right value for the requested quantity with appropriate unit, then declares a different final answer. An unstated computation, a single useful operand, or a value belonging to another entity is insufficient.",
            incidental="A wrong answer contains the reference value elsewhere as a number, but never as the result for the requested quantity.",
            absent="An incorrect answer contains neither the correct target result nor the reference numeral elsewhere; repeated subexpressions are not a standalone literal.",
            unclear="The stated target quantity or the first mathematical error cannot be determined; explain why.",
            fault="setup = wrong interpretation, state, units or choice of expression. arithmetic = relevant expression specified correctly but evaluated incorrectly. report = correct target already attained and merely written differently at the end. correct = final value actually matches the question. Check reference against question if suspect.",
        ),
        use="Two independent contexts see question, official worked reference, complete candidate and case number. No checkpoint, first-reader results or sampling keys in the packet. Checkpoint style could still be recognizable. Assessments are descriptive for the generated outputs.",
        decode="same 40 questions and the two historical greedy outputs; no new model generation",
        seed=2026112693,
    )
    with (OUT / "fault-localization-protocol.json").open("x") as f:
        json.dump(protocol, f, indent=2)
    packet = []
    key = []
    for i, r in enumerate(select, 1):
        q = r["q"]
        arm = r["arm"]
        packet.append(
            dict(
                i=i,
                question=source[q]["question"],
                reference=source[q]["official_solution"],
                completion=raw[q, arm]["completion"],
            )
        )
        key.append(
            dict(
                i=i,
                source_i=r["i"],
                q=q,
                arm=arm,
                correct=r["readable_correct"],
                weak=r["weak"],
                gold=r["gold"],
                declared=r["declared"],
            )
        )
    write_rows("fault-localization-read.jsonl", packet)
    write_rows("fault-localization-key.jsonl", key)
    print("anonymous cases", len(packet))


if __name__ == "__main__":
    main()
