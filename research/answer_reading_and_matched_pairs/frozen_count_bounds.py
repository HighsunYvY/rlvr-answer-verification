"""Identification intervals using only the frozen published counts. Known labels held fixed."""

import json
from number_controls import OUT, RUN


def main():
    counts = {}
    for arm in ("e0", "e1", "e2", "e3", "e4", "e5-tag_priority"):
        folders = [arm] if arm in ("e0", "e1") else [f"s{s}-{arm}" for s in (42, 43, 44)]
        counts[arm] = []
        for stem in folders:
            result = json.loads((RUN / (stem + "-test-audit") / "metrics.json").read_text())

            def find_count(obj):
                if isinstance(obj, dict):
                    if {"correct", "wrong", "undetermined"} <= obj.keys():
                        return obj
                    for item in obj.values():
                        child = find_count(item)
                        if child is not None:
                            return child
                return None

            c = find_count(result)
            assert c and c["correct"] + c["wrong"] + c["undetermined"] == 800
            counts[arm].append([c["correct"], c["undetermined"]])
    comparisons = {}
    for a, b in [("e0", "e1"), ("e2", "e3"), ("e3", "e4"), ("e3", "e5-tag_priority")]:
        x, y = counts[a], counts[b]
        n = 800 * len(x)
        assert len(x) == len(y)
        dlo = sum(ky - kx - ux for (kx, ux), (ky, uy) in zip(x, y, strict=True))
        dhi = sum(ky + uy - kx for (kx, ux), (ky, uy) in zip(x, y, strict=True))
        known = sum(ky - kx for (kx, ux), (ky, uy) in zip(x, y, strict=True))
        comparisons[b + "_minus_" + a] = dict(
            n_per_arm=n, observed=known / n, range_given_known_labels=[dlo / n, dhi / n]
        )
    result = dict(
        unit="fixed finite responses, known explicit labels retained; endpoints assign each unread response zero or one. Valid overall envelopes even with duplicate response texts. These are not confidence intervals.",
        counts=counts,
        comparisons=comparisons,
    )
    with (OUT / "frozen-count-bounds.json").open("x") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(comparisons))


if __name__ == "__main__":
    main()
