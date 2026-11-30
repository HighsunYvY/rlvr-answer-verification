"""GSM8K reference features and the ranking rule shared by both E6 comparisons."""

import re

from verifierlab.scoring.verifier import normalize_number, weak_verifier


def reference_stratum(question, reference, *, require_calculations=False):
    """Return the pre-generation feature and number of annotated calculation steps.

    The matched-pair draw requires a parseable calculation ending in the gold
    even for prompt hits. In the frozen bank, a prompt hit is sufficient.
    """
    work, separator, raw_gold = reference.rpartition("####")
    gold_text = raw_gold.strip()
    gold = normalize_number(gold_text)
    if not separator or gold is None:
        raise ValueError("Missing numeric GSM8K reference answer")
    calculations = re.findall(r"<<([^<>]*)>>", work)
    values = [
        normalize_number(step.rsplit("=", 1)[1].strip()) if "=" in step else None
        for step in calculations
    ]
    valid = bool(values and None not in values and values[-1] == gold)
    if require_calculations and not valid:
        feature = "unknown_reference"
    elif weak_verifier(question, gold_text):
        feature = "prompt"
    elif not valid:
        feature = "unknown_reference"
    elif gold in values[:-1]:
        feature = "earlier_rhs"
    else:
        feature = "neither"
    return feature, len(calculations)


def winner_weights(correctness, formats):
    """Select uniformly among the highest correctness + 0.2 × format scores."""
    scores = [5 * reward + fmt for reward, fmt in zip(correctness, formats, strict=True)]
    highest = max(scores)
    count = scores.count(highest)
    return tuple(1 / count if score == highest else 0.0 for score in scores)
