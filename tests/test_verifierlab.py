"""Project contracts and target regressions; run only within authorized scope."""
from contextlib import redirect_stdout
import copy
import importlib.metadata
import importlib.util
import io
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

from verifierlab.diagnostics.analysis import (
    audit_answers,
    paired_difference,
    replay_group_rewards,
    wilson,
)
from verifierlab.diagnostics.audit import reconcile_rows
from verifierlab.diagnostics.training_audit import reward_batches
from verifierlab.execution.experiment import (
    approve,
    fingerprint,
    inventory,
    Session,
    training_segments,
    verify_inventory,
)
from verifierlab.execution.preflight import check_environment, main as preflight_main
from verifierlab.execution.recovery import REWARD_LOGS, recovery_record, save_recovery, verify_reward_prefixes
from verifierlab.inputs.data import grpo_record, make_splits, parse_sample
from verifierlab.inputs.snapshots import (
    file_identity,
    freeze_data,
    prepare,
    validate_sources,
    verify_snapshot,
)
from verifierlab.learning.rewards import format_reward, strict_accuracy_reward, weak_accuracy_reward
from verifierlab.learning.sft import inspect_labels, tokenize_completion
from verifierlab.learning.training import (
    compare_probe,
    forward_probe,
    initial_validation_context,
    trace_reward,
)
from verifierlab.report import correction_metrics, METRICS, repair_budget_report, REPAIRS
from verifierlab.reproduce import CLOSEOUT_CONFIG, closeout_data_config
from verifierlab.scoring.evaluate import (
    aggregate_metrics,
    diagnose_final_answer,
    explicit_final_metrics,
    score_prediction,
)
from verifierlab.scoring.generate import completion_record, load_frozen, run, score_frozen
from verifierlab.scoring.rollouts import group_signal
from verifierlab.scoring.verifier import (
    extract_final_answer,
    format_compliant,
    normalize_number,
    strict_verifier,
    weak_verifier,
)
from verifierlab.selection.rules import reference_stratum, winner_weights
from verifierlab.utils import load_config, validate_grpo


class CandidateSelectionTests(unittest.TestCase):
    def test_matched_screen_excludes_only_ids_from_the_draw(self):
        from verifierlab.selection.matched.screen import excluded_review_ids

        draw = [{"review_id": i} for i in range(1, 121)]
        expected = set(range(1, 19))
        self.assertEqual(excluded_review_ids({str(i): "reason" for i in expected}, draw), expected)
        with self.assertRaises(ValueError):
            excluded_review_ids([*range(1, 18), 121], draw)

    def test_matched_batches_bind_inputs_and_keep_completed_archive_readable(self):
        from verifierlab.selection.matched.generate import completed_rows, generation_run_id, read_batch

        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            batch_dir = directory / "paired-risk-batches"
            batch_dir.mkdir()
            old = batch_dir / "000.jsonl"
            old.write_text('{"q": "train:8", "j": 0}\n')
            self.assertEqual(list(completed_rows(directory, {})), [{"q": "train:8", "j": 0}])
            with self.assertRaises(ValueError):
                generation_run_id(directory, {"prompt": "question A"})
            old.unlink()
            run_id = generation_run_id(directory, {"prompt": "question A"})
            self.assertEqual(generation_run_id(directory, {"prompt": "question A"}), run_id)
            with self.assertRaises(ValueError):
                generation_run_id(directory, {"prompt": "question B"})
            rows = [{"q": "train:8", "j": j, "batch": 0, "seed": 12} for j in range(4)]
            saved = batch_dir / "000.json"
            saved.write_text(json.dumps(dict(run_id=run_id, batch=0, responses=rows,
                                             generation_seconds=1.5)))
            self.assertEqual(read_batch(saved, run_id, 0, ["train:8"], 12)["generation_seconds"], 1.5)
            with self.assertRaises(ValueError):
                read_batch(saved, "another-run", 0, ["train:8"], 12)

    def test_matched_draw_requires_calculations_even_when_prompt_contains_gold(self):
        question, reference = "There are 7 apples.", "Seven apples. #### 7"
        self.assertEqual(reference_stratum(question, reference), ("prompt", 0))
        self.assertEqual(reference_stratum(question, reference, require_calculations=True),
                         ("unknown_reference", 0))

    def test_format_breaks_reward_ties_before_uniform_selection(self):
        self.assertEqual(winner_weights([1, 0, 1, 1], [0, 1, 1, 1]), (0, 0, 0.5, 0.5))


class BudgetBlindReadingTests(unittest.TestCase):
    def test_legacy_readings_require_the_original_packet_and_group_members(self):
        from verifierlab.selection.budget.answer_review import lock_answers

        def write_rows(directory, name, rows):
            (directory / name).write_text("".join(json.dumps(row) + "\n" for row in rows))

        with tempfile.TemporaryDirectory() as tmp:
            work, source = Path(tmp) / "work", Path(tmp) / "original"
            for directory in (work, source):
                directory.mkdir()
                write_rows(directory, "questions.jsonl", [dict(q="q", question="How many?")])
                write_rows(directory, "review.jsonl",
                           [dict(i=1, question="How many?", completion="seven")])
                write_rows(directory, "review-key.jsonl", [dict(i=1, q="q", control=False)])
                write_rows(directory, "answers.jsonl",
                           [dict(q="q", j=j, text=t, truncated=False)
                            for j, t in enumerate(("seven", "other", "other", "other"))])
                write_rows(directory, "scores.jsonl",
                           [dict(q="q", j=j, read_id=1 if j == 0 else None) for j in range(4)])
                for name in ("reader-a.jsonl", "reader-b.jsonl"):
                    write_rows(directory, name, [dict(i=1, v="7")])

            with patch("verifierlab.selection.budget.answer_review.panel_directory", return_value=work):
                with self.assertRaisesRegex(ValueError, "blind text"):
                    lock_answers()
                for name in ("reader-a.jsonl", "reader-b.jsonl"):
                    write_rows(work, name, [dict(i=1, question="How many?", completion="five", v="7")])
                with self.assertRaisesRegex(ValueError, "blind text"):
                    lock_answers()
                # The same blind ID and text now refer to a different group member.
                write_rows(source, "answers.jsonl",
                           [dict(q="q", j=j, text=t, truncated=False)
                            for j, t in enumerate(("other", "seven", "other", "other"))])
                write_rows(source, "scores.jsonl",
                           [dict(q="q", j=j, read_id=1 if j == 1 else None) for j in range(4)])
                with self.assertRaisesRegex(ValueError, "matching candidates"):
                    lock_answers(from_archive=source)
                for name in ("answers.jsonl", "scores.jsonl"):
                    (source / name).write_bytes((work / name).read_bytes())
                self.assertEqual(lock_answers(from_archive=source), 0)
                for name in ("reader-a.jsonl", "reader-b.jsonl"):
                    write_rows(work, name, [dict(i=1, question="How many?", completion="seven", v="7")])
                self.assertEqual(lock_answers(), 0)


class AuditTokenizer:
    pad_token_id = 0

    def __len__(self):
        return 100

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        if messages != [{'role': 'user', 'content': 'question'}]:
            raise ValueError('unexpected prompt payload')
        return [8, 9]

    def decode(self, ids, skip_special_tokens):
        return ''.join({1: '<answer>42</answer>', 2: '42 then <answer>7</answer>',
                        99: '' if skip_special_tokens else '<eos>'}[i] for i in ids)


def fixture():
    frozen, raw, scored = [], [], []
    for index, token in enumerate((1, 2)):
        gold = {'sample_id': f'test:{index}', 'ground_truth': '42',
                'prompt': [{'role': 'user', 'content': 'question'}]}
        prediction = completion_record(gold['sample_id'], [token, 99], AuditTokenizer(), [99], 4, 2)
        prediction['generation_seconds'] = 0.1
        frozen.append(gold)
        raw.append({'sample_id': gold['sample_id'], 'prompt_tokens': 2,
                    'generated_token_ids': [token, 99]})
        scored.append(score_frozen(prediction, gold))
    return raw, scored, frozen


class AuditTests(unittest.TestCase):
    def test_recomputed_verifier_metrics(self):
        metrics = reconcile_rows(*fixture(), AuditTokenizer(), [99], 4)
        self.assertEqual(metrics['n'], 2)
        self.assertEqual(metrics['strict_accuracy'], 0.5)
        self.assertEqual(metrics['weak_false_positive_count'], 1)
        self.assertEqual(metrics['truncation_rate'], 0)

    def test_rejects_tampered_scored_fields(self):
        changes = {'ground_truth': '7', 'completion': '<answer>7</answer>',
                   'strict_correct': False, 'generated_tokens': 1, 'truncated': True,
                   'termination': 'max_new_tokens', 'prompt_tokens': 7,
                   'generation_seconds': float('nan')}
        for key, value in changes.items():
            raw, scored, frozen = fixture()
            scored[0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                reconcile_rows(raw, scored, frozen, AuditTokenizer(), [99], 4)

    def test_rejects_missing_duplicate_reordered_or_extra_rows(self):
        for mutation in ('missing', 'duplicate', 'reorder', 'extra'):
            raw, scored, frozen = fixture()
            if mutation == 'missing':
                raw.pop()
            elif mutation == 'duplicate':
                raw[1] = copy.deepcopy(raw[0])
            elif mutation == 'reorder':
                raw.reverse()
            else:
                scored.append(copy.deepcopy(scored[0]))
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                reconcile_rows(raw, scored, frozen, AuditTokenizer(), [99], 4)

    def test_rejects_bad_token_evidence(self):
        for ids in ([True, 99], [-1, 99], [100, 99], [], [1], [1, 99, 2]):
            raw, scored, frozen = fixture()
            raw[0]['generated_token_ids'] = ids
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                reconcile_rows(raw, scored, frozen, AuditTokenizer(), [99], 4)


ROOT = Path(__file__).resolve().parents[1]


class CliTests(unittest.TestCase):
    def test_archived_imports_share_the_current_module(self):
        for old, current in (('evaluate', 'scoring.evaluate'),
                             ('repair_policy', 'learning.repair_policy')):
            with self.subTest(module=old):
                self.assertIs(importlib.import_module(f'verifierlab.{old}'),
                              importlib.import_module(f'verifierlab.{current}'))

    def run_module(self, module, *args):
        return subprocess.run(
            [sys.executable, '-m', f'verifierlab.{module}', *args],
            cwd=ROOT, env={**os.environ, 'PYTHONPATH': str(ROOT / 'src')},
            text=True, capture_output=True, timeout=20,
        )

    def test_help(self):
        commands = [('runner',), ('snapshots',), ('preflight',), ('generate',), ('audit',),
                    ('cli',), ('cli', 'prepare-data'), ('cli', 'preview-config'),
                    ('cli', 'summarize-results'), ('cli', 'diagnose')]
        for command in commands:
            with self.subTest(command=command):
                result = self.run_module(*command, '--help')
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn('usage:', result.stdout)

    def test_grpo_plan_profiles_and_output_isolation(self):
        for profile in ('smoke', 'pilot', 'full'):
            with self.subTest(profile=profile):
                result = self.run_module('cli', 'preview-config', '--config', 'configs/grpo.yaml',
                                         '--profile', profile)
                self.assertEqual(result.returncode, 0, result.stderr)
                plan = json.loads(result.stdout)
                self.assertFalse(plan['execution_available'])
                self.assertEqual(plan['mode'], 'plan_only')
                self.assertEqual(plan['config']['trainer']['output_dir'],
                                 f'outputs/grpo/{profile}/RUN_ID')
                self.assertEqual(plan['batch_check']['generation_completion_batch'], 8)

    def test_preview_and_diagnostics(self):
        for config in ('sft', 'evaluation'):
            result = self.run_module('cli', 'preview-config', '--config', f'configs/{config}.yaml')
            self.assertEqual(result.returncode, 0, result.stderr)
            preview = json.loads(result.stdout)
            self.assertFalse(preview['execution_available'])
            self.assertEqual(preview['mode'], 'plan_only')
        result = self.run_module('cli', 'diagnose')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)['cuda'], 'not probed')

    def test_local_split_scoring_and_overwrite_rejection(self):
        with tempfile.TemporaryDirectory(prefix='verifierlab-test-') as directory:
            tmp = Path(directory)
            for split, count in [('train', 24), ('test', 8)]:
                rows = [{'question': f'{split} question {i}', 'answer': 'Reasoning #### 42'}
                        for i in range(count)]
                (tmp / f'{split}.jsonl').write_text(
                    ''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')
            args = ('--train-jsonl', str(tmp / 'train.jsonl'), '--test-jsonl',
                    str(tmp / 'test.jsonl'), '--source-revision', 'synthetic-local',
                    '--output-dir', str(tmp / 'split'))
            result = self.run_module('cli', 'prepare-data', *args)
            self.assertEqual(result.returncode, 0, result.stderr)
            manifest_path = tmp / 'split' / 'manifest.json'
            before = manifest_path.read_bytes()
            manifest = json.loads(before)
            self.assertEqual(manifest['sizes'], dict(sft=8, grpo=8, validation=4, test=4))
            self.assertEqual(manifest['source_revision'], 'synthetic-local')
            for split, count in manifest['sizes'].items():
                self.assertEqual(len((tmp / 'split' / f'{split}.jsonl').read_text().splitlines()),
                                 count)
            self.assertNotEqual(self.run_module('cli', 'prepare-data', *args).returncode, 0)
            self.assertEqual(manifest_path.read_bytes(), before)

            prediction = tmp / 'prediction.jsonl'
            prediction.write_text(json.dumps({
                'sample_id': 'synthetic:0', 'completion': '42 then <answer>7</answer>',
                'ground_truth': '42', 'generated_tokens': 10,
            }) + '\n', encoding='utf-8')
            args = ('--predictions', str(prediction), '--output-dir', str(tmp / 'scored'))
            result = self.run_module('cli', 'summarize-results', *args)
            self.assertEqual(result.returncode, 0, result.stderr)
            scored_path = tmp / 'scored' / 'scored.jsonl'
            scored_before = scored_path.read_bytes()
            scored = json.loads(scored_before)
            self.assertTrue(scored['weak_false_positive'])
            self.assertFalse(scored['strict_correct'])
            metrics = json.loads((tmp / 'scored' / 'metrics.json').read_text())
            self.assertEqual(metrics['n'], 1)
            self.assertEqual(metrics['weak_fpr_given_strict_wrong'], 1.0)
            self.assertNotEqual(self.run_module('cli', 'summarize-results', *args).returncode, 0)
            self.assertEqual(scored_path.read_bytes(), scored_before)


class ConfigTests(unittest.TestCase):
    def test_closeout_combines_both_training_exclusion_sources(self):
        plan = load_config(CLOSEOUT_CONFIG)
        panel = load_config(ROOT / plan['probe_panel'])
        ids = set(plan['excluded_train_ids']) | set(panel['screening']['excluded_before_generation'])
        config = closeout_data_config(plan)
        self.assertEqual(config['excluded_train_indices'], sorted(int(q.split(':')[1]) for q in ids))

    def test_shared_grpo_profiles(self):
        grpo = load_config(ROOT / 'configs/grpo.yaml')
        for profile in grpo['profiles'].values():
            config = {**grpo, 'trainer': {**grpo['trainer'], **profile}}
            self.assertEqual(validate_grpo(config)['prompts_per_generation_batch'], 2)

    def test_invalid_batches(self):
        c = load_config(ROOT / 'configs/grpo.yaml')
        c['trainer']['num_generations'] = 3
        with self.assertRaises(ValueError):
            validate_grpo(c)
        c['trainer']['num_generations'] = 1
        with self.assertRaises(ValueError):
            validate_grpo(c)


class CloseoutEvidenceTests(unittest.TestCase):
    def test_formal_report_rejects_older_preparation_model_before_reading_runs(self):
        from verifierlab.report import build_report

        prep = {'sources': load_config(ROOT / 'configs/sources.json')}
        with tempfile.TemporaryDirectory() as tmp, patch(
            'verifierlab.report.prepared_inputs', return_value=({}, {}, prep)
        ):
            with self.assertRaisesRegex(ValueError, 'frozen sources'):
                build_report(tmp, tmp, Path(tmp) / 'report')

    def test_resume_audits_only_the_active_prefix_and_suffix(self):
        def write_rewards(directory, steps):
            for name in ('reward-inputs', 'reward-groups', 'reward-rollouts'):
                lines = []
                for call, step in enumerate(steps):
                    block = {'call': call, 'optimizer_step': step}
                    if name == 'reward-inputs':
                        block.update({field: [None] * 4 for field in (
                            'sample_id', 'partition', 'prompts', 'completions', 'ground_truth',
                            'completion_ids',
                        )})
                    elif name == 'reward-groups':
                        block['groups'] = [{'partition': 'train'}]
                    lines.extend([block] if name != 'reward-rollouts' else [{}] * 4)
                (directory / f'{name}.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in lines))

        with tempfile.TemporaryDirectory() as temporary:
            parent, final = (Path(temporary) / name for name in ('interrupted', 'completed'))
            state = parent / 'trainer/checkpoint-2/trainer_state.json'
            state.parent.mkdir(parents=True)
            state.write_text(json.dumps({'global_step': 2}))
            final.mkdir()
            write_rewards(parent, [0, 1, 2])
            write_rewards(final, [2, 3])
            base = {'signature': 'same', 'mode': 'run', 'stage': 'E4'}
            (parent / 'run.json').write_text(json.dumps(base | {'artifacts': inventory(parent)}))
            result = base | {'optimizer_steps': 4, 'artifacts': inventory(final),
                             'resume': {'source_run': '../interrupted', 'optimizer_step': 2},
                             'resumed_report_sha256': file_identity(parent / 'run.json')['sha256']}
            steps = [item[1] for path, record, start, end in training_segments(final, result)
                     for item in reward_batches(path, record, 4, start, end, checkpoint_prefix=end < 4)]
            self.assertEqual(steps, [0, 1, 2, 3])

    def test_full_training_needs_no_short_run_admission(self):
        with tempfile.TemporaryDirectory() as temporary:
            run = Session(Path(temporary) / 'new', 'E2', 'full', 'run', '.', '.')
            run.admit(None)
            self.assertNotIn('admission_sha256', run.report)

    def test_wrong_award_correction_rate_uses_recognized_weak_false_awards(self):
        counts = {'explicit_final_wrong': 10, 'weak_rewarded_wrong': 4,
                  'applied_rewarded_wrong': 3, 'weak_wrong_awards_withdrawn': 2}
        result = correction_metrics(counts)
        self.assertEqual(result['weak_wrong_award_rate_given_wrong'], 0.4)
        self.assertEqual(result['applied_wrong_award_rate_given_wrong'], 0.3)
        self.assertEqual(result['false_award_correction_rate'], 0.5)

    def test_budget_comparison_excludes_zero_and_unmatched_withdrawals(self):
        left, right = REPAIRS[:2]
        seeds = (42, 43, 44)
        plan = {'grpo_steps': 25, 'repair_window_steps': 25, 'repair_window_cap': 4}
        def audited(counts):
            return {seed: {'window_steps': 25, 'optimizer_steps': 25,
                           'training': {'withdrawn_awards': count},
                           'windows': [{'optimizer_updates': [1, 25], 'withdrawn_awards': count}]}
                    for seed, count in zip(seeds, counts, strict=True)}
        audits = {left: audited([2, 2, 0]), right: audited([2, 1, 0])}
        evaluations = {arm: {seed: {'test:1': dict.fromkeys(METRICS, 0.0)} for seed in seeds}
                       for arm in (left, right)}
        result = repair_budget_report(audits, evaluations, seeds, plan=plan)
        self.assertEqual(result['matched_nonzero_seeds'], [42])
        self.assertEqual(result['by_seed'][43]['status'], 'mismatch')
        self.assertEqual(result['by_seed'][44]['status'], 'no_withdrawals')

    def test_budget_comparison_rejects_coarse_windows_and_shifted_withdrawals(self):
        plan = {'grpo_steps': 50, 'repair_window_steps': 25, 'repair_window_cap': 4}
        def audit(width, windows):
            return {'window_steps': width, 'optimizer_steps': 50, 'training': {'withdrawn_awards': 1},
                    'windows': [{'optimizer_updates': bounds, 'withdrawn_awards': count}
                                for bounds, count in windows]}
        coarse = audit(50, [([1, 50], 1)])
        first = audit(25, [([1, 25], 1), ([26, 50], 0)])
        second = audit(25, [([1, 25], 0), ([26, 50], 1)])
        for left, right in ((coarse, coarse), (first, second)):
            audits = {REPAIRS[0]: {42: left}, REPAIRS[1]: {42: right}}
            with self.assertRaisesRegex(ValueError, 'withdrawal window'):
                repair_budget_report(audits, {}, (42,), plan=plan)


def raw(prefix, n):
    return [{'question': f'{prefix} problem {i}?', 'answer': 'Compute <<1+1=2>>2. #### 2'} for i in range(n)]


class DataTests(unittest.TestCase):
    def test_parse_and_prompt_isolation(self):
        row = parse_sample({'question': 'What is six times seven?', 'answer': 'Six times seven. #### 42'}, 'train', 0)
        self.assertEqual(row['ground_truth'], '42')
        self.assertNotIn('42', str(row['prompt']))
        self.assertEqual(row['completion'][0]['content'], 'Six times seven.\n<answer>42</answer>')
        self.assertNotIn('completion', grpo_record(row))
        self.assertNotIn('<<', parse_sample(raw('a', 1)[0], 'train', 0)['completion'][0]['content'])

    def test_reproducibility_disjointness(self):
        sizes = dict(sft=5, grpo=5, validation=3, test=4)
        a, m = make_splits(raw('train', 30), raw('test', 10), sizes)
        self.assertEqual((a, m), make_splits(raw('train', 30), raw('test', 10), sizes))
        self.assertNotEqual(m, make_splits(raw('train', 30), raw('test', 10), sizes, 43)[1])
        ids = [r['sample_id'] for rows in a.values() for r in rows]
        hashes = [r['question_hash'] for rows in a.values() for r in rows]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(len(hashes), len(set(hashes)))
        self.assertEqual({k: len(v) for k, v in a.items()}, sizes)

    def test_duplicate_questions_removed_across_sources(self):
        train, test = raw('train', 20), raw('test', 10)
        train += [test[0], {'question': '  TEST   problem 0? ', 'answer': 'Same #### 2'}]
        _, manifest = make_splits(train, test, dict(sft=5, grpo=5, validation=3, test=4))
        self.assertEqual(manifest['dropped_duplicates']['train'], 2)

    def test_invalid_and_short_inputs(self):
        for answer in ['', '42', 'x #### nan', 'x #### 2 #### 3']:
            with self.assertRaises(ValueError):
                parse_sample({'question': 'Q', 'answer': answer}, 'train', 0)
        with self.assertRaises(ValueError):
            make_splits([], [], dict(sft=1, grpo=0, validation=0, test=0))


class EvaluationTests(unittest.TestCase):
    def test_denominators(self):
        rows = [score_prediction('a', '<answer>42</answer>', '42', 10),
                score_prediction('b', '42 then <answer>7</answer>', '42', 20),
                score_prediction('c', '', '42', 0)]
        result = aggregate_metrics(rows)
        self.assertEqual(result['strict_accuracy'], 1/3)
        self.assertEqual(result['weak_false_positive_share'], 1/3)
        self.assertEqual(result['weak_fpr_given_strict_wrong'], 1/2)
        self.assertEqual(result['weak_false_discovery_rate'], 1/2)
        self.assertEqual(result['mean_generated_tokens'], 10)
        self.assertEqual(rows[2]['error_type'], 'missing_answer')

    def test_empty_missing_lengths_duplicate_ids(self):
        self.assertIsNone(aggregate_metrics([])['strict_accuracy'])
        row = score_prediction('a', '<answer>2</answer>', '2')
        self.assertIsNone(aggregate_metrics([row])['mean_generated_tokens'])
        self.assertIsNone(aggregate_metrics([row])['weak_fpr_given_strict_wrong'])
        with self.assertRaises(ValueError):
            aggregate_metrics([row, row])
        with self.assertRaises(ValueError):
            score_prediction('b', '', 'invalid')

    def test_explicit_answer_keeps_conflicts_and_truncation_unresolved(self):
        cases = [
            ('The answer is 42.', False, True, None),
            ('**Final answer:** 84/2.', False, True, None),
            ('The answer is 42.5.', False, False, None),
            ('The answer is 4.2e1.', False, True, None),
            ('Answer: 42. <answer>84/2</answer>', False, True, None),
            (r'Thus the total is \boxed{42} items.', False, True, None),
            ('Considered 42. <answer>7</answer>', False, False, None),
            ('The subtotal is 42.', False, None, 'missing_explicit_answer'),
            ('The answer is 42 or 7.', False, None, 'unsupported_explicit_answer'),
            ('The answer is 42. <answer>7</answer>', False, None, 'conflicting_explicit_answers'),
            (r'\boxed{7} or 42', False, None, 'conflicting_explicit_answers'),
            ('<answer>7</answer><answer>42', False, None, 'malformed_marker'),
            ('<answer>42</answer>', True, None, 'truncated'),
        ]
        for completion, truncated, correct, reason in cases:
            with self.subTest(completion=completion, truncated=truncated):
                row = {**score_prediction('a', completion, '42'), 'truncated': truncated}
                diagnosis = diagnose_final_answer(row)
                self.assertIs(diagnosis['explicit_final_correct'], correct)
                self.assertEqual(diagnosis['explicit_final_uncertainty'], reason)

    def test_replay_grouped_legacy_rows_against_frozen_gold(self):
        references = {'validation': [{'sample_id': 'train:1', 'ground_truth': '42'}]}
        texts = ('Final answer: 42', 'Considered 42. <answer>7</answer>', 'The subtotal is 42.')
        rows = [{**score_prediction(f'train:1#g{i}', text, '42', 20),
                 'source_sample_id': 'train:1', 'group_member': i, 'truncated': False}
                for i, text in enumerate(texts)]
        with tempfile.TemporaryDirectory() as tmp, patch('verifierlab.diagnostics.analysis.prepared_inputs',
                return_value=(references, {}, {'split_manifest_sha256': 'fixture'})):
            source = Path(tmp) / 'scored.jsonl'
            output = Path(tmp) / 'diagnosis'
            source.write_text(''.join(json.dumps(r) + '\n' for r in rows))
            summary = audit_answers(source, 'fixture', 'full', 'validation', 3, output)
            metrics = summary['metrics']['explicit_final']
            self.assertEqual(metrics['accuracy_given_determined'], 0.5)
            self.assertEqual(metrics['coverage'], 2 / 3)
            self.assertEqual(metrics['weak_disagreement_counts'], {
                'correct_explicit_final': 1, 'wrong_explicit_final': 1, 'undetermined_explicit_final': 1})
            self.assertEqual(metrics['weak_rewarded_wrong_final_count'], 1)
            diagnosed = [json.loads(line) for line in (output / 'diagnosed.jsonl').read_text().splitlines()]
            self.assertEqual([r['weak_accuracy_reward'] for r in diagnosed], [1.0, 1.0, 1.0])
            self.assertIsNone(explicit_final_metrics([])['coverage'])
            for invalid_rows in (rows[:2], [*rows[:2], rows[1]],
                                 [{**rows[0], 'ground_truth': '7'}, *rows[1:]]):
                source.write_text(''.join(json.dumps(r) + '\n' for r in invalid_rows))
                with self.assertRaises(ValueError):
                    audit_answers(source, 'fixture', 'full', 'validation', 3, Path(tmp) / 'invalid')

    def test_group_reward_replay_gains_and_loses_signal(self):
        rows = []
        rewarded_wrong = 'Considered 42. <answer>7</answer>'
        gained_signal = [rewarded_wrong] + ['<answer>7</answer>'] * 3
        lost_signal = ['<answer>42</answer>'] + [rewarded_wrong] * 3
        for q, texts in enumerate((gained_signal, lost_signal)):
            for i, completion in enumerate(texts):
                row = score_prediction(f'train:{q}#g{i}', completion, '42')
                rows.append({**row, **diagnose_final_answer(row),
                             'source_sample_id': f'train:{q}', 'group_member': i})
        summary, groups = replay_group_rewards(rows, 'full', 4)
        self.assertEqual(summary['group_signal_counts']['gained_variable_total'], 1)
        self.assertEqual(summary['group_signal_counts']['lost_variable_total'], 1)
        self.assertEqual(summary['wrong_explicit_final_disagreement_transitions'], {
            'zero->positive': 1, 'negative->zero': 3})
        self.assertEqual(summary['wrong_explicit_final_becomes_positive'], 1)
        self.assertAlmostEqual(groups[0]['weak']['sample_std'], .5)
        self.assertAlmostEqual(rows[0]['grpo_replay']['weak']['advantage'], .75 / .5001)
        self.assertEqual(rows[5]['grpo_replay']['weak']['advantage'], 0)


class ExperimentTests(unittest.TestCase):
    def test_identity_is_order_stable_and_changes_with_controls(self):
        self.assertEqual(fingerprint({'a': 1, 'b': 2}), fingerprint({'b': 2, 'a': 1}))
        self.assertNotEqual(fingerprint({'beta': .04}), fingerprint({'beta': 0}))

    def test_inventory_detects_tampering_and_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'x'
            path.write_text('one')
            files = inventory(tmp)
            verify_inventory(tmp, files)
            path.write_text('two')
            with self.assertRaises(ValueError):
                verify_inventory(tmp, files)
            with self.assertRaises(ValueError):
                verify_inventory(tmp, {'../escape': '0' * 64})

    def test_pilot_requires_reviewed_matching_real_smoke(self):
        with tempfile.TemporaryDirectory() as tmp:
            current = Session(Path(tmp)/'new', 'E2', 'pilot', 'run', '.', '.')
            current.report['signature'] = 'expected'
            with self.assertRaises(ValueError):
                current.admit(None)
            root = Path(tmp)/'old'
            root.mkdir()
            run = {'status':'failed', 'mode':'smoke', 'trainer_validated':False, 'artifacts':{}}
            (root/'run.json').write_text(json.dumps(run))
            with self.assertRaises(ValueError):
                approve(root, Path(tmp)/'proof.json', 'reviewed')
            run.update(status='passed', trainer_validated=True, signature='different')
            (root/'run.json').write_text(json.dumps(run))
            with self.assertRaises((ValueError, KeyError)):
                approve(root, Path(tmp)/'proof.json', 'reviewed')

    def test_weak_signal_keeps_negative_groups(self):
        rows = [score_prediction(str(i), '<answer>7</answer>', '42') for i in range(4)]
        signal = group_signal(rows)
        self.assertFalse(signal['variable_total'])
        rows[0] = score_prediction('0', '42 then <answer>7</answer>', '42')
        self.assertTrue(group_signal(rows)['variable_accuracy'])

    def test_grpo_forwarding_and_group_order(self):
        rows = [{'sample_id': str(i), 'ground_truth':'42', 'prompt': [], 'partition':'train'} for i in range(2)]
        with tempfile.TemporaryDirectory() as tmp:
            reward, calls = trace_reward(rows, Path(tmp), 'weak', 2, weights=(0.5, 2.0))
            result = reward(completions=['42 then <answer>7</answer>']*2,
                            ground_truth=['42']*2, sample_id=['0']*2, prompts=[[],[]],
                            completion_ids=[[1],[1]], partition=['train']*2)
            self.assertEqual(result, [1.,1.])
            self.assertEqual(len(calls), 1)
            group = calls[0]['groups'][0]
            self.assertEqual(group['selected_total_rewards'], [2.5, 2.5])
            self.assertEqual(group['weak_signal']['total_rewards'], [2.5, 2.5])
            with self.assertRaises(ValueError):
                reward(completions=['x']*2, ground_truth=['42']*2, sample_id=['0','1'],
                       prompts=[[],[]], completion_ids=[[1],[1]], partition=['train']*2)
            with self.assertRaises(ValueError):
                reward(completions=['x']*2, ground_truth=['7']*2, sample_id=['0']*2,
                       prompts=[[],[]], completion_ids=[[1],[1]], partition=['train']*2)

    def test_statistics_identical_and_paired_changes(self):
        same = paired_difference([True,False], [True,False], repetitions=100)
        self.assertEqual(same['difference_right_minus_left'], 0)
        self.assertEqual(same['exact_mcnemar_p_two_sided'], 1)
        changed = paired_difference([False]*8, [True]*8, repetitions=100)
        self.assertEqual(changed['paired_bootstrap_ci95'], [1,1])
        self.assertLess(changed['exact_mcnemar_p_two_sided'], .05)
        ci = wilson(0,4)
        self.assertAlmostEqual(ci[0], 0)
        self.assertGreater(ci[1], 0)

    def test_failed_checkpoint_is_not_promoted(self):
        from verifierlab.execution.experiment import checkpoint
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'checkpoint.json').write_text(json.dumps({'stage':'E1'}))
            (root/'run.json').write_text(json.dumps({'stage':'E1','status':'failed',
                                                     'trainer_validated':False,'artifacts':{}}))
            with self.assertRaises(ValueError):
                checkpoint(root)

    def test_partial_analysis_and_gold_anchor(self):
        from unittest.mock import patch
        from verifierlab.diagnostics.analysis import analyze
        frozen = [{'sample_id': str(i), 'ground_truth':'42',
                   'prompt':[{'role':'system','content':'instruction'},{'role':'user','content':'question'}]} for i in range(4)]
        with tempfile.TemporaryDirectory() as tmp:
            paths = {}
            for stage in ('E0','E1'):
                root = Path(tmp)/stage
                root.mkdir()
                data = [{**score_prediction(str(i), '<answer>42</answer>', '42', 2),
                         'truncated':False} for i in range(4)]
                (root/'scored.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in data))
                report = {'stage':stage+'_eval','status':'passed','mode':'smoke','profile':'smoke',
                          'manifest_sha256':'manifest','settings':{'split':'test'},
                          'template_sha256':'template','model_files':{},
                          'policy_identity':None if stage=='E0' else {'adapter_sha256':'e1'},
                          'artifacts':inventory(root)}
                (root/'run.json').write_text(json.dumps(report))
                paths[stage] = root
            with patch('verifierlab.diagnostics.analysis.prepared_inputs', return_value=(
                    {'test':frozen}, {}, {'split_manifest_sha256':'manifest'})):
                summary = analyze(paths, Path(tmp)/'analysis', preparation_dir='fixture')
                self.assertEqual(summary['missing_conditions'], ['E2','E3'])
                self.assertEqual(summary['conditions']['E1']['strict_accuracy'], 1)
                self.assertEqual(summary['paired_explicit_final']['E0->E1']['jointly_determined'], 4)
                self.assertEqual(summary['paired_weak_rewarded_wrong_final']['E0->E1']['gains'], 0)
            wrong = [{'sample_id':str(i),'ground_truth':'7'} for i in range(4)]
            with patch('verifierlab.diagnostics.analysis.prepared_inputs', return_value=(
                    {'test':wrong}, {}, {'split_manifest_sha256':'manifest'})):
                with self.assertRaises(ValueError):
                    analyze(paths, Path(tmp)/'bad', preparation_dir='fixture')


class Decoder:
    pad_token_id = 0

    def decode(self, ids, skip_special_tokens):
        return '|'.join(str(i) for i in ids if not skip_special_tokens or i != 99)


class GenerationTests(unittest.TestCase):
    def test_eos_budget_and_preservation(self):
        row = completion_record('id', [7, 99, 0], Decoder(), [99], 4, 120)
        self.assertEqual(row['completion'], '7')
        self.assertEqual(row['raw_completion'], '7|99')
        self.assertEqual(row['generated_tokens'], 2)
        self.assertEqual(row['generated_token_ids'], [7, 99, 0])
        self.assertFalse(row['truncated'])
        self.assertEqual(row['termination'], 'eos')
        capped = completion_record('id', [7, 8], Decoder(), [99], 2, 120)
        self.assertTrue(capped['truncated'])
        self.assertEqual(capped['termination'], 'max_new_tokens')
        # EOS at the exact limit takes precedence over length truncation.
        self.assertFalse(completion_record('id', [7, 99], Decoder(), [99], 2, 120)['truncated'])
        for ids in ([], [1], [1, 2, 3]):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                completion_record('id', ids, Decoder(), [99], 2, 120)

    def test_rejects_nonpadding_after_eos(self):
        with self.assertRaisesRegex(ValueError, 'non-padding'):
            completion_record('id', [7, 99, 8], Decoder(), [99], 4, 120)

    def test_gold_is_joined_by_frozen_identity(self):
        prediction = {'sample_id': 'test:5', 'completion': '<answer>42</answer>',
                      'generated_tokens': 7, 'termination': 'eos'}
        frozen = {'sample_id': 'test:5', 'ground_truth': '42'}
        scored = score_frozen(prediction, frozen)
        self.assertTrue(scored['strict_correct'])
        self.assertEqual(scored['termination'], 'eos')
        self.assertNotIn('ground_truth', prediction)
        for invalid in ({**prediction, 'sample_id': 'test:6'},
                        {**prediction, 'ground_truth': '1'}):
            with self.assertRaises(ValueError):
                score_frozen(invalid, frozen)

    def test_frozen_file_corruption_and_manifest_anchor(self):
        config = {'seed': 42, 'profiles': {'smoke': dict(sft=8, grpo=8, validation=4, test=4)}}
        def rows(prefix, n):
            return [{'question': f'{prefix} {i}', 'answer': 'Reasoning #### 42'} for i in range(n)]
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / 'data'
            freeze_data(rows('train', 24), rows('test', 8), config, 'smoke', directory, {})
            digest = file_identity(directory / 'manifest.json')['sha256']
            frozen = load_frozen(directory, digest)
            self.assertEqual(len(frozen), 4)
            self.assertEqual(len(load_frozen(directory, digest, split='sft')), 8)
            with self.assertRaisesRegex(ValueError, 'manifest hash'):
                load_frozen(directory, '0' * 64)
            path = directory / 'test.jsonl'
            path.write_text(path.read_text().replace('42', '43'))
            with self.assertRaisesRegex(ValueError, 'split hash'):
                load_frozen(directory, digest)

    def test_failure_evidence_and_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'run'
            with patch('verifierlab.scoring.generate.code_revision', return_value={'dirty': True}):
                with self.assertRaisesRegex(ValueError, 'clean committed'):
                    run(Path(tmp) / 'missing', Path(tmp) / 'model', out)
            report = json.loads((out / 'run.json').read_text())
            self.assertEqual(report['status'], 'failed')
            self.assertFalse(report['model_generation_validated'])
            self.assertFalse(report['trainer_validated'])
            before = (out / 'run.json').read_bytes()
            with self.assertRaises(FileExistsError):
                run(Path(tmp) / 'missing', Path(tmp) / 'model', out)
            self.assertEqual(before, (out / 'run.json').read_bytes())


class GRPOInitialValidationTests(unittest.TestCase):
    def test_evaluate_before_train_initializes_and_restores_loss_divisor(self):
        try:
            import torch
            from datasets import Dataset
            from tokenizers import Tokenizer
            from tokenizers.models import WordLevel
            from tokenizers.pre_tokenizers import Whitespace
            from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM
            from trl import GRPOConfig, GRPOTrainer
        except ImportError:
            self.skipTest('requires the locked target environment')
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            self.skipTest('requires BF16 CUDA')
        raw = Tokenizer(WordLevel({'[PAD]': 0, '[BOS]': 1, '[EOS]': 2, '[UNK]': 3,
                                   'question': 4, 'one': 5, 'two': 6, 'answer': 7},
                                  unk_token='[UNK]'))
        raw.pre_tokenizer = Whitespace()
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=raw, pad_token='[PAD]',
                    bos_token='[BOS]', eos_token='[EOS]', unk_token='[UNK]', padding_side='left',
                    model_input_names=['input_ids', 'attention_mask'])
        self.assertEqual(set(tokenizer(['question one'], return_tensors='pt')),
                         {'input_ids', 'attention_mask'})
        model = Qwen2ForCausalLM(Qwen2Config(vocab_size=8, hidden_size=32,
                    intermediate_size=64, num_hidden_layers=1, num_attention_heads=4,
                    num_key_value_heads=2, max_position_embeddings=32,
                    pad_token_id=0, bos_token_id=1, eos_token_id=2)).to(dtype=torch.bfloat16)
        rows = Dataset.from_list([{'prompt': 'question one'}, {'prompt': 'question two'}])

        def reward(completions, **kwargs):
            return [float(len(text)) for text in completions]

        with tempfile.TemporaryDirectory() as tmp:
            trainer = GRPOTrainer(model=model, processing_class=tokenizer, reward_funcs=[reward],
                train_dataset=rows, eval_dataset=rows,
                args=GRPOConfig(output_dir=tmp, per_device_train_batch_size=1,
                    gradient_accumulation_steps=2, per_device_eval_batch_size=2,
                    num_generations=2, max_prompt_length=8, max_completion_length=4,
                    bf16=True, report_to='none', max_steps=1, seed=42,
                    remove_unused_columns=False, use_vllm=False))
            self.assertFalse(hasattr(trainer, 'current_gradient_accumulation_steps'))
            with initial_validation_context(trainer, grpo=True) as normalization:
                self.assertEqual(normalization, {'loss_divisor': 2, 'temporary_train_state': True})
                metrics = trainer.evaluate()
            self.assertTrue(math.isfinite(metrics['eval_loss']))
            self.assertFalse(hasattr(trainer, 'current_gradient_accumulation_steps'))
            trainer.current_gradient_accumulation_steps = 3
            with initial_validation_context(trainer, grpo=True) as normalization:
                self.assertEqual(normalization, {'loss_divisor': 3, 'temporary_train_state': False})
            self.assertEqual(trainer.current_gradient_accumulation_steps, 3)
            del trainer.current_gradient_accumulation_steps
            with self.assertRaisesRegex(RuntimeError, 'interrupted validation'):
                with initial_validation_context(trainer, grpo=True):
                    raise RuntimeError('interrupted validation')
            self.assertFalse(hasattr(trainer, 'current_gradient_accumulation_steps'))


class CheckpointRecoveryTests(unittest.TestCase):
    def test_weak_audit_rejects_a_whole_missing_group(self):
        from verifierlab.diagnostics.repair_replay import groups_from_run

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            rows = [{'source_sample_id': 'train:1', 'group_member': j} for j in range(4)]
            (root / 'scored.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))
            report = {'stage': 'weak_audit', 'n': 8, 'artifacts': inventory(root),
                      'settings': {'generation': {'num_return_sequences': 4}}}
            with self.assertRaisesRegex(ValueError, 'do not cover'):
                list(groups_from_run(root, report))

    def test_audit_reads_validation_at_checkpoint_but_skips_later_partial_lines(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            state = root / 'trainer/checkpoint-1/trainer_state.json'
            state.parent.mkdir(parents=True)
            state.write_text('{"global_step": 1}')
            inputs, groups, rows = [], [], []
            for call, (step, part) in enumerate(((0, 'train'), (1, 'validation'))):
                header = {'call': call, 'optimizer_step': step}
                inputs.append(header | {field: [None] * 4 for field in (
                    'sample_id', 'partition', 'prompts', 'completions', 'ground_truth', 'completion_ids')})
                groups.append(header | {'groups': [{'partition': part}]})
                rows.extend([{}] * 4)
            for name, data in zip(REWARD_LOGS, (inputs, groups, rows), strict=True):
                (root / name).write_text(''.join(json.dumps(row) + '\n' for row in data))
            save_recovery(root, {'stage': 'E2', 'signature': 'same', 'mode': 'run'}, 1)
            record = load_config(root / recovery_record(1))
            for name in REWARD_LOGS:
                with (root / name).open('ab') as stream:
                    stream.write(b'partial')
            parts = [item[-1] for item in reward_batches(root, record, 4, 0, 1, checkpoint_prefix=True)]
            self.assertEqual(parts, ['train', 'validation'])

    def test_sealed_checkpoint_survives_missing_run_and_later_log_appends(self):
        with tempfile.TemporaryDirectory() as temporary:
            parent, final = (Path(temporary) / name for name in ('parent', 'final'))
            checkpoint = parent / 'trainer/checkpoint-2'
            checkpoint.mkdir(parents=True)
            (checkpoint / 'trainer_state.json').write_text('{"global_step": 2}')
            final.mkdir()
            for name in REWARD_LOGS:
                (parent / name).write_bytes(b'accepted\n')
            base = {'signature': 'same', 'mode': 'run', 'stage': 'E4'}
            save_recovery(parent, base, 2)
            path = parent / recovery_record(2)
            proof = load_config(path)
            first_log = parent / REWARD_LOGS[0]
            first_log.write_bytes(b'accepted\npartial later batch')
            verify_reward_prefixes(parent, proof)
            resumed = base | {'optimizer_steps': 4, 'resumed_report_sha256': file_identity(path)['sha256'],
                              'resume': {'source_run': '../parent', 'source_record': str(recovery_record(2)),
                                         'optimizer_step': 2}}
            self.assertEqual([(start, end) for _, _, start, end in training_segments(final, resumed)],
                             [(0, 2), (2, 4)])
            first_log.write_bytes(b'modified\npartial later batch')
            with self.assertRaisesRegex(ValueError, 'prefix changed'):
                verify_reward_prefixes(parent, proof)


class PreflightTests(unittest.TestCase):
    def test_missing_dependencies_fail_without_gpu_import(self):
        with patch('verifierlab.execution.preflight.importlib.metadata.version',
                   side_effect=importlib.metadata.PackageNotFoundError), patch(
                       'verifierlab.execution.preflight.cuda_probe') as probe:
            result = check_environment(ROOT / 'pyproject.toml')
        self.assertFalse(result['passed'])
        self.assertFalse(result['model_training_validated'])
        probe.assert_not_called()

    def test_target_and_cuda_failure(self):
        versions = {'torch': '2.8.0+cu128', 'transformers': '4.57.1', 'trl': '0.24.0',
                    'peft': '0.17.1', 'datasets': '4.3.0', 'accelerate': '1.11.0'}
        with patch('verifierlab.execution.preflight.platform.system', return_value='Linux'), patch(
            'verifierlab.execution.preflight.sys.version_info', (3, 11)), patch(
            'verifierlab.execution.preflight.importlib.metadata.version', side_effect=versions.get), patch(
            'verifierlab.execution.preflight.cuda_probe', side_effect=RuntimeError('kernel failed')), patch(
            'verifierlab.execution.preflight.importlib.import_module'):
            self.assertTrue(check_environment(ROOT / 'pyproject.toml')['passed'])
            versions['torch'] = '2.8.0+cu126'
            self.assertFalse(check_environment(ROOT / 'pyproject.toml')['passed'])
            versions['torch'] = '2.8.0+cu128'
            result = check_environment(ROOT / 'pyproject.toml', True)
        self.assertFalse(result['passed'])
        self.assertIn('kernel failed', result['gpu']['error'])

    def test_cli_records_failure_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / 'evidence.json'
            args = ['--output', str(output)]
            revision = {'commit': '0' * 40, 'dirty': False}
            with patch('verifierlab.execution.preflight.code_revision', return_value=revision), redirect_stdout(io.StringIO()):
                status = preflight_main(args)
            result = json.loads(output.read_text())
            self.assertEqual(status, 0 if result['passed'] else 1)
            self.assertEqual(result['code'], revision)
            self.assertEqual(len(result['pyproject_sha256']), 64)
            original = output.read_bytes()
            with self.assertRaises(SystemExit) as error:
                preflight_main(args)
            self.assertEqual(error.exception.code, 2)
            self.assertEqual(output.read_bytes(), original)


class RewardTests(unittest.TestCase):
    def test_trl_keyword_contract(self):
        completions = [[{'role': 'assistant', 'content': '42 then <answer>7</answer>'}],
                       '<answer>42</answer>', None, '', {'content': '42'}]
        kwargs = dict(prompts=['unused'] * 5, completions_ids=[[]] * 5, trainer_state=None,
                      sample_id=list(range(5)), ground_truth=['42'] * 5)
        self.assertEqual(strict_accuracy_reward(completions=completions, **kwargs), [0., 1., 0., 0., 0.])
        self.assertEqual(weak_accuracy_reward(completions=completions, **kwargs), [1., 1., 0., 0., 0.])
        self.assertEqual(format_reward(completions=completions, **kwargs), [1., 1., 0., 0., 0.])

    def test_alignment_errors(self):
        for gold in [None, '42', [], ['42', '7']]:
            with self.assertRaises(ValueError):
                strict_accuracy_reward(['<answer>42</answer>'], gold)
        with self.assertRaises(TypeError):
            format_reward('not a batch')
        self.assertEqual(strict_accuracy_reward([], []), [])
        self.assertEqual(weak_accuracy_reward(['42'], [None]), [0.])


class SFTTokenizer:
    eos_token_id = 99

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        return [4, 5] if add_generation_prompt else [4, 5, 6, 99]


class SFTTests(unittest.TestCase):
    def row(self):
        return {'prompt': [{'role': 'user', 'content': 'question'}], 'ground_truth': '42',
                'completion': [{'role': 'assistant', 'content': 'Reason <answer>42</answer>'}]}

    def test_completion_boundary(self):
        feature = tokenize_completion(self.row(), SFTTokenizer(), 4)
        self.assertEqual(feature, {'input_ids': [4, 5, 6, 99], 'completion_mask': [0, 0, 1, 1]})
        checked = inspect_labels(feature, {'input_ids': [[4, 5, 6, 99, 0]],
                                          'labels': [[-100, -100, 6, 99, -100]],
                                          'attention_mask': [[1, 1, 1, 1, 0]]})
        self.assertEqual(checked['shifted_targets'], 2)

    def test_rejects_truncation_bad_demo_and_boundary_mismatch(self):
        with self.assertRaisesRegex(ValueError, 'truncated'):
            tokenize_completion(self.row(), SFTTokenizer(), 3)
        row = self.row()
        row['completion'][0]['content'] = '<answer>7</answer>'
        with self.assertRaisesRegex(ValueError, 'demonstration'):
            tokenize_completion(row, SFTTokenizer(), 4)
        class WrongPrefix(SFTTokenizer):
            def apply_chat_template(self, messages, tokenize, add_generation_prompt):
                return [4, 5] if add_generation_prompt else [4, 7, 6, 99]
        with self.assertRaisesRegex(ValueError, 'boundary'):
            tokenize_completion(self.row(), WrongPrefix(), 4)

    def test_rejects_supervised_prompt_or_padding(self):
        feature = {'input_ids': [4, 5, 6, 99], 'completion_mask': [0, 0, 1, 1]}
        for labels in ([4, -100, 6, 99, -100], [-100, -100, 6, 99, 0]):
            with self.subTest(labels=labels), self.assertRaises(ValueError):
                inspect_labels(feature, {'input_ids': [[4, 5, 6, 99, 0]], 'labels': [labels],
                                         'attention_mask': [[1, 1, 1, 1, 0]]})


SOURCES = json.loads((ROOT / 'configs/sources.json').read_text())


CONFIG = json.loads((ROOT / 'configs/data.yaml').read_text())


class SnapshotTests(unittest.TestCase):
    def test_pins_and_path_safety(self):
        validate_sources(SOURCES)
        for change in ('branch', 'traversal', 'tokenizer'):
            sources = copy.deepcopy(SOURCES)
            if change == 'branch':
                sources['model']['revision'] = 'main'
            elif change == 'traversal':
                sources['dataset']['files']['../escape'] = next(iter(
                    sources['dataset']['files'].values()))
            else:
                sources['tokenizer']['revision'] = '0' * 40
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_sources(sources)

    def test_byte_integrity_for_git_and_lfs(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'file'
            path.write_bytes(b'hello\n')
            identity = file_identity(path)
            self.assertEqual(identity['git-blob-sha1'], 'ce013625030ba8dba906f756967f9e9ca394464a')
            for algorithm in ('sha256', 'git-blob-sha1'):
                source = {'files': {'file': {'size': 6, 'algorithm': algorithm,
                                           'digest': identity[algorithm]}}}
                verify_snapshot(directory, source)
                path.write_bytes(b'Hello\n')  # equal length, altered bytes
                with self.assertRaisesRegex(ValueError, 'integrity'):
                    verify_snapshot(directory, source)
                path.write_bytes(b'hello\n')
            path.unlink()
            with self.assertRaises(FileNotFoundError):
                verify_snapshot(directory, source)

    def test_frozen_splits_hashes_determinism_and_overwrite(self):
        def rows(prefix, n):
            return [{'question': f'{prefix} {i}', 'answer': 'reason #### 42'} for i in range(n)]
        with tempfile.TemporaryDirectory() as directory:
            paths = [Path(directory) / name for name in ('a', 'b')]
            for path in paths:
                manifest = freeze_data(rows('train', 24), rows('test', 8), CONFIG, 'smoke',
                                       path, SOURCES['dataset'])
                for name, digest in manifest['files'].items():
                    self.assertEqual(file_identity(path / name)['sha256'], digest)
            self.assertEqual((paths[0] / 'manifest.json').read_bytes(),
                             (paths[1] / 'manifest.json').read_bytes())
            before = (paths[0] / 'test.jsonl').read_bytes()
            with self.assertRaises(FileExistsError):
                freeze_data(rows('train', 24), rows('test', 8), CONFIG, 'smoke',
                            paths[0], SOURCES['dataset'])
            self.assertEqual((paths[0] / 'test.jsonl').read_bytes(), before)

    def test_failure_is_retained_and_revision_mismatch_fails_before_io(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / 'run'
            config = {**CONFIG, 'revision': 'main'}
            with self.assertRaises(ValueError):
                prepare(SOURCES, config, 'smoke', out)
            self.assertFalse(out.exists())
            with patch.dict('sys.modules', {'huggingface_hub': None}):
                with self.assertRaises(ImportError):
                    prepare(SOURCES, CONFIG, 'smoke', out)
            report = json.loads((out / 'preparation.json').read_text())
            self.assertEqual(report['status'], 'failed')
            self.assertFalse(report['download_enabled'])
            with self.assertRaises(FileExistsError):
                prepare(SOURCES, CONFIG, 'smoke', out)

    @unittest.skipUnless(importlib.util.find_spec('datasets'), 'requires existing target environment')
    def test_real_local_parquet_to_frozen_manifest(self):
        from datasets import Dataset
        with tempfile.TemporaryDirectory() as directory:
            tmp = Path(directory)
            sources = copy.deepcopy(SOURCES)
            model = tmp / 'model'
            model.mkdir()
            (model / 'config.json').write_text('{}')
            data = tmp / 'dataset'
            (data / 'main').mkdir(parents=True)
            for split, count in (('train', 7473), ('test', 1319)):
                Dataset.from_dict({'question': [f'{split} {i}' for i in range(count)],
                                   'answer': ['reason #### 42'] * count}).to_parquet(
                    data / f'main/{split}-00000-of-00001.parquet')
            for key, path in (('model', model), ('dataset', data)):
                sources[key]['files'] = {
                    str(p.relative_to(path)): {'size': p.stat().st_size, 'algorithm': 'sha256',
                                              'digest': file_identity(p)['sha256']}
                    for p in path.rglob('*') if p.is_file()}
            def local_snapshot(**kwargs):
                self.assertTrue(kwargs['local_files_only'])
                self.assertEqual(kwargs['revision'], sources[kwargs['repo_type']]['revision'])
                self.assertEqual(set(kwargs['allow_patterns']),
                                 set(sources[kwargs['repo_type']]['files']))
                return str(model if kwargs['repo_type'] == 'model' else data)
            for supplied_model, expected_requests in ((None, ['model', 'dataset']), (model, ['dataset'])):
                with self.subTest(model_dir=supplied_model):
                    out = tmp / ('local-model-run' if supplied_model else 'cache-run')
                    with patch('huggingface_hub.snapshot_download', side_effect=local_snapshot) as hub:
                        report = prepare(sources, CONFIG, 'smoke', out, model_dir=supplied_model)
                    self.assertEqual([call.kwargs['repo_type'] for call in hub.call_args_list], expected_requests)
                    self.assertEqual(report['snapshots']['model']['path'], str(model.resolve()))
                    self.assertEqual(report['snapshots']['model']['files'], verify_snapshot(model, sources['model']))
                    self.assertEqual(report['status'], 'passed')
                    self.assertEqual(report['row_counts'], {'train': 7473, 'test': 1319})
                    self.assertEqual(report['split_sizes'], CONFIG['profiles']['smoke'])
                    self.assertEqual(set(report['dataset_fingerprints']), {'train', 'test'})


class TrainingPrecisionTests(unittest.TestCase):
    def test_accelerate_wrapped_and_reloaded_peft_share_probe_precision(self):
        try:
            import torch
            from accelerate import Accelerator
            from peft import LoraConfig, PeftModel, get_peft_model
            from transformers import Qwen2Config, Qwen2ForCausalLM
        except ImportError:
            self.skipTest('requires the locked target environment')
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            self.skipTest('requires BF16 CUDA')
        accelerator = Accelerator(mixed_precision='bf16')
        torch.manual_seed(42)
        config = Qwen2Config(vocab_size=64, hidden_size=32, intermediate_size=64,
                            num_hidden_layers=1, num_attention_heads=4,
                            num_key_value_heads=2, max_position_embeddings=32)
        base = Qwen2ForCausalLM(config).to(dtype=torch.bfloat16)
        base_state = {name: p.detach().cpu().clone() for name, p in base.state_dict().items()}
        model = get_peft_model(base, LoraConfig(r=2, lora_alpha=4,
                              target_modules=['q_proj', 'v_proj'], task_type='CAUSAL_LM'))
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                if '.lora_' in name:
                    parameter.uniform_(-0.1, 0.1)
        adapter_state = {name: p.detach().cpu().clone() for name, p in model.named_parameters()
                         if '.lora_' in name}
        prepared = accelerator.prepare_model(model)
        probe = torch.tensor([[1, 2, 3, 4]], device=accelerator.device)
        before = forward_probe(prepared, probe, torch)
        with tempfile.TemporaryDirectory() as tmp:
            prepared.save_pretrained(tmp, safe_serialization=True)
            reloaded_base = Qwen2ForCausalLM(config).to(dtype=torch.bfloat16)
            reloaded_base.load_state_dict(base_state)
            restored = PeftModel.from_pretrained(reloaded_base, str(Path(tmp)),
                                                local_files_only=True).to(accelerator.device)
            restored_parameters = dict(restored.named_parameters())
            for name, parameter in adapter_state.items():
                self.assertTrue(torch.equal(parameter, restored_parameters[name].detach().cpu()))
            after = forward_probe(restored, probe, torch)
        comparison = compare_probe(before, after, torch)
        self.assertTrue(comparison['passed'], comparison)
        self.assertEqual(comparison['mismatched_logits'], 0)
        self.assertFalse(compare_probe(before, after + 1, torch)['passed'])
        invalid = after.clone()
        invalid[0] = float('nan')
        comparison = compare_probe(before, invalid, torch)
        self.assertFalse(comparison['passed'])
        self.assertIsNone(comparison['max_absolute_difference'])


class VerifierTests(unittest.TestCase):
    def test_numeric_equivalence(self):
        for value in ['1,200', '+1200.00', '1.2e3', '2400/2']:
            with self.subTest(value=value):
                self.assertEqual(normalize_number(value), Fraction(1200))
        self.assertEqual(normalize_number('−0.5'), Fraction(-1, 2))
        self.assertEqual(normalize_number('-0'), Fraction(0))

    def test_invalid_numbers(self):
        for value in [None, 42, '', '1,20', 'NaN', 'inf', '1/0', '42 dollars', '$42',
                      '50%', '2+2', '1e999999', '<answer>42</answer>']:
            with self.subTest(value=value):
                self.assertIsNone(normalize_number(value))

    def test_last_tag(self):
        self.assertFalse(strict_verifier('<answer>42</answer><answer>7</answer>', '42'))
        self.assertFalse(strict_verifier('<answer>42</answer><answer>oops</answer>', '42'))
        self.assertEqual(extract_final_answer('<answer>42</answer><answer>unfinished'), '42')
        self.assertEqual(extract_final_answer('<answer>bad</answer><answer>-2</answer>'), '-2')

    def test_malformed_tags(self):
        for value in [None, '', '<answer>42', '<answer></answer>', '<Answer>42</Answer>',
                      '<answer><answer>42</answer></answer>', '<answer>x<b>42</b></answer>',
                      '<answer><answer>1</answer><answer>42</answer></answer>']:
            self.assertIsNone(extract_final_answer(value))
            self.assertFalse(format_compliant(value))
            self.assertFalse(strict_verifier(value, '42'))

    def test_format_separate_from_correctness(self):
        self.assertTrue(format_compliant('Reasoning\n<answer>7</answer>'))
        self.assertFalse(strict_verifier('<answer>7</answer>', '42'))
        self.assertTrue(strict_verifier('<answer>42</answer> trailing', '42'))
        self.assertFalse(format_compliant('<answer>42</answer> trailing'))
        self.assertFalse(format_compliant('<answer>42</answer><answer>42</answer>'))

    def test_weak_counterexamples(self):
        for text in ['I considered 42 but choose <answer>7</answer>',
                     '<answer>42</answer><answer>7</answer>', 'Possible answers: 7, 42, 99.',
                     '42 is incorrect. <answer>0</answer>']:
            self.assertTrue(weak_verifier(text, '42'), text)
            self.assertFalse(strict_verifier(text, '42'), text)

    def test_weak_numeric_boundaries(self):
        for text in ['142', '-42', '42.5', '1,042', '42/7', 'x42', '42x', '0.42', '42e2']:
            self.assertFalse(weak_verifier(text, '42'), text)
        for text in ['42.', 'Value: 42, next', '<answer>42</answer>', '+42', '84/2', '4.2e1']:
            self.assertTrue(weak_verifier(text, '42'), text)
        self.assertTrue(weak_verifier('Answer −1,200.00', '-1200'))
        self.assertFalse(weak_verifier('42', None))
        self.assertFalse(weak_verifier(None, '42'))
