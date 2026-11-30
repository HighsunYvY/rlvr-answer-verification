"""Choose a fixed sample of unseen official training questions before inspecting any new model output."""

import json
import random
from verifierlab.inputs.archive_paths import NUMBER_WORK as OUT
from verifierlab.inputs.unseen_questions import unused_training_rows


def main():
    pool = list(unused_training_rows())
    seed = 2026112671
    selected = random.Random(seed).sample(pool, 48)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "fresh-draw.jsonl").open("x") as f:
        for k, (i, r) in enumerate(selected, 1):
            f.write(
                json.dumps(
                    dict(
                        i=k, id=f"train:{i}", question=r["question"], official_solution=r["answer"]
                    )
                )
                + "\n"
            )
    print(json.dumps(dict(seed=seed, eligible=len(pool), drawn=len(selected))))


if __name__ == "__main__":
    main()
