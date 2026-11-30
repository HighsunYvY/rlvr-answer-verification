"""Replay the logged GRPO reward signal for completed GRPO runs."""
import json
from collections import Counter
from itertools import islice
from pathlib import Path

from verifierlab.execution.experiment import (
    file_identity,
    prepared_inputs,
    read_json,
    training_segments,
    verify_inventory,
    write_json,
)
from verifierlab.learning.repair_policy import RepairPolicy, select_frozen_rows
from verifierlab.execution.recovery import REWARD_LOGS, verify_reward_prefixes
from verifierlab.learning.rewards import completion_text, shuffled_weak_rewards
from .analysis import diagnose_scored_row, group_reward_evidence


def audit_group(rows, verifier, weights, recorded):
    strict, strict_members = group_reward_evidence(rows, 'strict', weights)
    weak, weak_members = group_reward_evidence(rows, 'weak', weights)
    applied, applied_members = (strict, strict_members) if verifier == 'strict' else (weak, weak_members)
    if verifier in ('shuffled_weak', 'repair'):
        applied, applied_members = group_reward_evidence(rows, verifier, weights)
        if verifier == 'shuffled_weak' and sorted(r['total_reward'] for r in applied_members) != sorted(r['total_reward'] for r in weak_members):
            raise ValueError('E4 total-reward multiset differs from weak on the same group')
    if (recorded['selected_total_rewards'] != [r['total_reward'] for r in applied_members]
            or recorded['variable_selected_total'] != applied['variable_total']):
        raise ValueError('replayed rewards differ from the logged trainer rewards')
    correct_weak_advantages = [w['advantage'] for r, w in zip(rows, weak_members, strict=True)
                               if r['explicit_final_correct'] is True]
    best_correct = max(correct_weak_advantages, default=None)
    counts = Counter(groups=1, completions=len(rows),
                     zero_applied_total_groups=int(not applied['variable_total']),
                     zero_applied_correctness_groups=int(not applied['variable_correctness']),
                     zero_weak_total_groups=int(not weak['variable_total']))
    members = []
    for row, s, w, actual in zip(rows, strict_members, weak_members, applied_members, strict=True):
        correct = row['explicit_final_correct']
        paid_wrong = correct is False and row['weak_positive']
        applied_award = row[f'{verifier}_accuracy_reward'] == 1
        positive_paid_wrong = paid_wrong and w['sign'] == 'positive'
        counts['explicit_final_correct'] += correct is True
        counts['explicit_final_wrong'] += correct is False
        counts['explicit_final_undetermined'] += correct is None
        counts['weak_rewarded_wrong'] += paid_wrong
        counts['applied_rewarded_wrong'] += correct is False and applied_award
        counts['weak_wrong_awards_withdrawn'] += paid_wrong and not applied_award
        counts['wrong_awards_added_over_weak'] += correct is False and applied_award and not row['weak_positive']
        counts['weak_correct_awards_withdrawn'] += correct is True and row['weak_positive'] and not applied_award
        counts['weak_rewarded_wrong_positive_under_weak'] += positive_paid_wrong
        counts['weak_rewarded_wrong_became_positive'] += positive_paid_wrong and s['sign'] != 'positive'
        counts['weak_rewarded_wrong_positive_under_applied'] += paid_wrong and actual['sign'] == 'positive'
        counts['correct_positive_under_applied'] += correct is True and actual['sign'] == 'positive'
        counts['wrong_positive_under_applied'] += correct is False and actual['sign'] == 'positive'
        if verifier == 'shuffled_weak':
            counts['reassigned_correctness_awards'] += row['weak_accuracy_reward'] == 0 and row['shuffled_weak_accuracy_reward'] == 1
        if positive_paid_wrong:
            if best_correct is None:
                comparison = 'no_explicit_correct'
            elif w['advantage'] == best_correct:
                comparison = 'tied_best_correct'
            elif w['advantage'] < best_correct:
                comparison = 'below_best_correct'
            else:
                comparison = 'above_best_correct'
            counts[f'weak_positive_wrong_{comparison}'] += 1
        members.append({'sample_id': row['sample_id'], 'explicit_final_answer': row['explicit_final_answer'],
                        'explicit_final_correct': correct, 'weak_positive': row['weak_positive'],
                        'truncated': row['truncated'], 'strict': s, 'weak': w})
        if verifier == 'shuffled_weak':
            members[-1]['shuffled_weak'] = actual
        if verifier == 'repair':
            members[-1]['repair'] = actual
            counts['withdrawn_awards'] += row['repair_accuracy_reward'] < row['weak_accuracy_reward']
            counts['added_awards'] += row['repair_accuracy_reward'] > row['weak_accuracy_reward']
    return counts, {'strict': strict, 'weak': weak, 'members': members}


def checkpoint_lines(stream, size):
    """Yield only complete JSONL records published by the checkpoint callback."""
    while size:
        line = stream.readline(size)
        if not line.endswith(b'\n'):
            raise ValueError('checkpoint ends inside a reward record')
        size -= len(line)
        yield line


def reward_batches(directory, report, generations, start, end, checkpoint_prefix):
    filenames = REWARD_LOGS
    sealed = 'reward_log_prefixes' in report
    if sealed:
        if not checkpoint_prefix or report['optimizer_steps'] != end:
            raise ValueError('checkpoint evidence does not match the replay boundary')
        verify_reward_prefixes(directory, report)
    else:
        verify_inventory(directory, {name: report['artifacts'][name] for name in filenames})
    next_step = start
    with (directory / filenames[0]).open('rb') as inputs, (directory / filenames[1]).open('rb') as recorded, \
            (directory / filenames[2]).open('rb') as rollouts:
        if sealed:
            inputs, recorded, rollouts = (
                checkpoint_lines(stream, report['reward_log_prefixes'][name]['bytes'])
                for stream, name in zip((inputs, recorded, rollouts), filenames, strict=True)
            )
        for call_id, (input_line, group_line) in enumerate(zip(inputs, recorded, strict=True)):
            batch, logged = json.loads(input_line), json.loads(group_line)
            step = batch['optimizer_step']
            if (batch['call'] != call_id or logged['call'] != call_id
                    or logged['optimizer_step'] != step or type(step) is not int or not 0 <= step <= end):
                raise ValueError(f'call/step mismatch at call {call_id}')
            logged_groups = logged['groups']
            fields = ('sample_id', 'partition', 'prompts', 'completions', 'ground_truth', 'completion_ids')
            count = len(logged_groups) * generations
            rows = [json.loads(line) for line in islice(rollouts, count)]
            if not count or len(rows) != count or any(len(batch[name]) != count for name in fields):
                raise ValueError(f'incomplete reward batch at call {call_id}')
            parts = {group['partition'] for group in logged_groups}
            if len(parts) != 1 or not parts <= {'train', 'validation'}:
                raise ValueError(f'unknown or mixed partitions at call {call_id}')
            partition = next(iter(parts))
            if partition == 'train':
                if step != next_step or step >= end:
                    raise ValueError('expected one training generation call before each optimizer step')
                next_step += 1
            yield call_id, step, batch, logged_groups, rows, partition
            if checkpoint_prefix and not sealed and next_step == end:
                # Historical run.json lacks byte boundaries for later validation and rolled-back steps.
                break
        if next_step != end or ((sealed or not checkpoint_prefix) and next(rollouts, None) is not None):
            raise ValueError('incomplete optimizer-step coverage or excess rollout rows')


def audit_training(run_dir, preparation_dir, output_dir, window_steps=25):
    if type(window_steps) is not int or window_steps <= 0:
        raise ValueError('window size must be a positive integer')
    directory = Path(run_dir)
    report = read_json(directory / 'run.json')
    stage = report['stage']
    resolved = report['resolved_trainer']
    steps = report['optimizer_steps']
    generations = resolved['num_generations']
    weights = report['settings']['reward_weights']
    verifier = {'E2': 'strict', 'E3': 'weak', 'E4': 'shuffled_weak', 'E5': 'repair'}.get(stage)
    if (not verifier or report['status'] != 'passed' or report['mode'] != 'run'
            or not report['trainer_validated'] or (stage == 'E5' and report.get('resume'))
            or report['environment']['packages']['trl']['installed'] != '0.24.0'
            or resolved['scale_rewards'] != 'group' or resolved['num_iterations'] != 1
            or resolved['mask_truncated_completions'] is not False
            or generations < 2 or len(weights) != 2 or steps != report['settings']['max_steps']):
        raise ValueError('replay requires a complete TRL 0.24.0 GRPO run with group-scaled rewards')

    splits, _, preparation = prepared_inputs(preparation_dir, report['profile'])
    if report['manifest_sha256'] != preparation['split_manifest_sha256']:
        raise ValueError('frozen training manifest differs from the recorded run')
    repair_policy = None
    if stage == 'E5':
        plan = report['settings']['repair_plan']
        repair_policy = RepairPolicy(plan, steps, report['settings']['seed'])
        for name, field in [('grpo', 'train_ids'), ('validation', 'validation_ids')]:
            splits[name] = select_frozen_rows(splits[name], plan[field])
    references = {part: {r['sample_id']: r for r in splits[split]}
                  for part, split in (('train', 'grpo'), ('validation', 'validation'))}
    total, windows, groups = Counter(), {}, []
    validation_rows = 0
    segments = training_segments(directory, report)
    for run_dir, segment, segment_start, segment_end in segments:
        batches = reward_batches(run_dir, segment, generations, segment_start, segment_end,
                                 checkpoint_prefix=segment_end < steps)
        for call_id, step, batch, logged_groups, rows, partition in batches:
            for group_index, group in enumerate(logged_groups):
                start = group_index * generations
                source_id = group['sample_id']
                ref = references[partition][source_id]
                members = []
                for i in range(start, start + generations):
                    row = rows[i]
                    if (row['sample_id'] != f'call{call_id}:{i}' or row['source_sample_id'] != source_id
                            or batch['sample_id'][i] != source_id or batch['partition'][i] != partition
                            or batch['prompts'][i] != ref['prompt'] or batch['ground_truth'][i] != ref['ground_truth']
                            or completion_text(batch['completions'][i]) != row['completion']
                            or batch['completion_ids'][i] != row['trainer_completion_ids']):
                        raise ValueError(f'reward inputs, rollout, group or frozen row differ at call {call_id}:{i}')
                    if partition == 'train' or repair_policy is not None:
                        members.append(diagnose_scored_row(row, ref['ground_truth']))
                if repair_policy is not None:
                    saved = [row['repair_accuracy_reward'] for row in members]
                    ledger = repair_policy.apply(members, partition, step, group_index)
                    if ledger != group['repair'] or saved != [row['repair_accuracy_reward'] for row in members]:
                        raise ValueError(f'repair allocation disagrees with policy at call {call_id}')
                if partition == 'validation':
                    if step >= segment_start:
                        validation_rows += generations
                    continue
                if verifier == 'shuffled_weak':
                    shuffled = shuffled_weak_rewards(members, report['settings']['seed'], partition,
                                                     step, source_id, group_index)
                    if shuffled != [row['shuffled_weak_accuracy_reward'] for row in members]:
                        raise ValueError(f'E4 deterministic assignment differs at call {call_id}')
                counts, evidence = audit_group(members, verifier, weights, group)
                if repair_policy is not None:
                    evidence['intervention'] = group['repair']
                total.update(counts)
                windows.setdefault(step // window_steps, Counter()).update(counts)
                groups.append({'call': call_id, 'completed_steps_before_sampling': step,
                               'source_sample_id': source_id, **evidence})
                if len(segments) > 1:
                    groups[-1]['source_run'] = str(run_dir)

    summary = {'source_run': str(directory.resolve()), 'stage': stage, 'applied_verifier': verifier,
               'optimizer_steps': steps, 'window_steps': window_steps, 'group_size': generations,
               'trl_version': '0.24.0', 'format_and_correctness_weights': weights,
               'validation_completions_excluded': validation_rows, 'training': dict(total),
               'windows': [{'optimizer_updates': [index * window_steps + 1, min((index + 1) * window_steps, steps)],
                            **dict(counts)} for index, counts in sorted(windows.items())]}
    summary['source_run_sha256'] = file_identity(directory / 'run.json')['sha256']
    if len(segments) > 1:
        summary['segments'] = [{'source_run': str(path), 'optimizer_updates': [start + 1, end]}
                               for path, _, start, end in segments]
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)
    group_path = output / 'training-groups.jsonl'
    with group_path.open('x') as stream:
        for group in groups:
            stream.write(json.dumps(group, ensure_ascii=False) + '\n')
    summary['training_groups_sha256'] = file_identity(group_path)['sha256']
    write_json(output / 'metrics.json', summary)
    return summary
