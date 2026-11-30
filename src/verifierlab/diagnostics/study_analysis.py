"""Summarize verifier-study evidence using previously generated answers or gradients."""
import argparse
from collections import Counter
import json
from pathlib import Path

from verifierlab.execution.experiment import (
    prepared_inputs,
    read_json,
    verify_inventory,
    write_json,
)
from verifierlab.learning.repair_policy import tag_priority_accuracy_reward
from .analysis import diagnose_scored_row
from .repair_replay import groups_from_run


def panel_rewards(probe_dir, preparation_dir, review_file=None):
    directory = Path(probe_dir)
    run = read_json(directory / 'run.json')
    splits, _, preparation = prepared_inputs(preparation_dir, 'full')
    if (run['stage'] != 'repair_probe' or run['status'] != 'passed' or run['mode'] != 'run'
            or run['manifest_sha256'] != preparation['split_manifest_sha256']):
        raise ValueError('a complete training-panel probe on this frozen split is required')
    evidence = run['artifacts']['scored.jsonl']
    verify_inventory(directory, {'scored.jsonl': evidence})
    decisions = {}
    if review_file is not None:
        review = read_json(review_file)
        if (review['source_commit'] != run['code']['commit']
                or review['source_scored_artifact'] != evidence):
            raise ValueError('review decisions apply to a different archived answer bank')
        decisions = review['decisions']
    gold = {row['sample_id']: row['ground_truth'] for row in splits['grpo']}
    panel = run['settings']['repair_panel']
    schedule = [(q, d) for d in range(panel['draws']) for q in panel['sample_ids']]
    automatic, reviewed, unresolved = Counter(), Counter(), set()
    for (_, members), (key, draw) in zip(groups_from_run(directory, run), schedule, strict=True):
        for row in members:
            if (row['source_sample_id'], row['panel_draw']) != (key, draw):
                raise ValueError('frozen panel schedule mismatch')
            scored = diagnose_scored_row(row, gold[key])
            correct = scored['explicit_final_correct']
            label = {True: 'correct', False: 'wrong', None: 'unresolved'}[correct]
            if correct is None:
                unresolved.add(row['sample_id'])
            alternate = decisions.get(row['sample_id'], label)
            if correct is not None and row['sample_id'] in decisions:
                raise ValueError('only parser-undetermined answers can be reviewed')
            if alternate not in ('correct', 'wrong', 'unresolved'):
                raise ValueError('unknown review label')
            for totals, outcome in ((automatic, label), (reviewed, alternate)):
                totals[outcome] += 1
                totals[f'weak_{outcome}'] += int(scored['weak_positive'])
                totals[f'tag_priority_{outcome}'] += int(tag_priority_accuracy_reward(scored))
    if review_file is not None and unresolved != decisions.keys():
        raise ValueError('archived review does not cover the exact unresolved answers')
    return {'groups': len(schedule), 'automatic': automatic,
            'post_hoc_review': reviewed if review_file is not None else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    panel = commands.add_parser('panel-rewards')
    panel.add_argument('--probe-dir', required=True)
    panel.add_argument('--preparation-dir', required=True)
    panel.add_argument('--review-file', help='optional archived post-hoc final-answer decisions')
    panel.add_argument('--output', required=True)
    args = parser.parse_args()
    result = panel_rewards(args.probe_dir, args.preparation_dir, args.review_file)
    write_json(args.output, result)


if __name__ == '__main__':
    main()
