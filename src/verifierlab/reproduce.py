"""Print the experiment sequence for the GSM8K verifier study or materialize an E5 reward plan."""
import argparse
from collections import Counter
import json
from pathlib import Path
import shlex

from verifierlab.execution.experiment import (
    file_identity,
    prepared_inputs,
    read_json,
    ROOT,
    verify_inventory,
    write_json,
)
from verifierlab.scoring.rollouts import load_repair_panel


REPAIR_CONFIG = Path('configs/repair-e5-online.json')
CLOSEOUT_CONFIG = ROOT / 'configs/closeout.json'
CLOSEOUT_REWARD_WEIGHTS = (0.2, 1.0)
REPAIR_POLICIES = ('all_wrong', 'mixed', 'tag_priority')


def closeout_plan():
    """The fixed E4 replay and E6 selection protocols both use these reward weights."""
    if tuple(read_json(ROOT / 'configs/grpo.yaml')['reward_weights']) != CLOSEOUT_REWARD_WEIGHTS:
        raise ValueError('the formal study requires format weight 0.2 and correctness weight 1.0')
    return read_json(CLOSEOUT_CONFIG)


def closeout_data_config(design):
    config = read_json(ROOT / 'configs/data.yaml')
    panel = read_json(ROOT / design['probe_panel'])
    excluded = set(design['excluded_train_ids'])
    excluded.update(panel['screening']['excluded_before_generation'])
    indices = []
    for name in excluded:
        split, _, index = name.partition(':')
        if split != 'train' or not index.isdecimal():
            raise ValueError(f'invalid excluded training ID: {name}')
        indices.append(int(index))
    return config | {'excluded_train_indices': sorted(indices)}


def closeout_repair_design(plan, preparation_dir):
    splits, manifest, prep = prepared_inputs(preparation_dir, plan['profile'])
    if (manifest['data_config'] != closeout_data_config(plan)
            or prep['sources'] != read_json(ROOT / plan['source_config'])):
        raise ValueError('repair training requires the clean closeout preparation')
    return repair_design_for_splits(plan, splits)


def repair_design_for_splits(plan, splits):
    steps, width = plan['grpo_steps'], plan['repair_window_steps']
    return {'seeds': plan['grpo_seeds'], 'policies': REPAIR_POLICIES,
            'max_steps': steps, 'window_steps': width,
            'all_wrong_caps': [plan['repair_window_cap']] * ((steps + width - 1) // width),
            'train_ids': [row['sample_id'] for row in splits['grpo']],
            'validation_ids': [row['sample_id'] for row in splits['validation']]}


def audited_withdrawals(audit, steps, width, caps=None):
    """Check the complete sequence of optimizer-step windows, including zero withdrawals."""
    starts = range(0, steps, width)
    if (audit['optimizer_steps'] != steps or audit['window_steps'] != width
            or len(audit['windows']) != len(starts) or (caps is not None and len(caps) != len(starts))):
        raise ValueError('audit does not cover the prescribed withdrawal windows')
    counts = []
    for index, (start, window) in enumerate(zip(starts, audit['windows'], strict=True)):
        count = window.get('withdrawn_awards', 0)
        if (window['optimizer_updates'] != [start + 1, min(start + width, steps)]
                or type(count) is not int or count < 0 or (caps is not None and count > caps[index])):
            raise ValueError('invalid withdrawal window boundaries, count or cap')
        counts.append(count)
    if sum(counts) != audit['training'].get('withdrawn_awards', 0):
        raise ValueError('window totals differ from recorded withdrawals')
    return counts


def repair_plan(design, seed, policy, all_wrong_run=None, all_wrong_audit=None):
    if seed not in design['seeds'] or policy not in design['policies']:
        raise ValueError('seed or policy is outside the frozen study design')
    caps = design['all_wrong_caps']
    plan = {'policy': policy, 'window_steps': design['window_steps'],
            'train_ids': design['train_ids'], 'validation_ids': design['validation_ids']}
    if policy == 'all_wrong':
        return plan | {'caps': caps}
    if policy != 'mixed':
        return plan | {'caps': [0] * len(caps)}
    if all_wrong_run is None or all_wrong_audit is None:
        raise ValueError('mixed requires the completed same-seed all-wrong run and its training audit')

    run_dir = Path(all_wrong_run)
    run = read_json(run_dir / 'run.json')
    audit = read_json(all_wrong_audit)
    expected = plan | {'policy': 'all_wrong', 'caps': caps}
    if (run['stage'] != 'E5' or run['status'] != 'passed' or run['mode'] != 'run'
            or run['settings']['seed'] != seed or run['settings']['repair_plan'] != expected
            or run['optimizer_steps'] != design['max_steps']
            or audit['stage'] != 'E5' or audit['applied_verifier'] != 'repair'
            or Path(audit['source_run']).name != run_dir.name
            or ('source_run_sha256' in audit
                and audit['source_run_sha256'] != file_identity(run_dir / 'run.json')['sha256'])):
        raise ValueError('the all-wrong audit must match a completed training run of this seed and plan')
    width = design['window_steps']
    matched = audited_withdrawals(audit, design['max_steps'], width, caps)
    ledger = 'reward-groups.jsonl'
    verify_inventory(run_dir, {ledger: run['artifacts'][ledger]})
    observed = Counter()
    with (run_dir / ledger).open() as stream:
        for call in map(json.loads, stream):
            for group in call['groups']:
                if group['partition'] == 'train':
                    observed[call['optimizer_step'] // width] += len(group['repair']['changed_indices'])
    if matched != [observed[i] for i in range(len(caps))]:
        raise ValueError('audited withdrawal counts differ from the selected all-wrong run')
    return plan | {'caps': matched}


class CommandPlan:
    def __init__(self, args):
        self.python = args.python
        self.out = Path(args.work_dir)
        self.baseline = Path(args.baseline_dir) if args.baseline_dir else self.out
        self.e1 = Path(args.sft_run) if args.sft_run else self.baseline / 'e1-train'
        self.bank = Path(args.probe_dir) if args.probe_dir else self.out / 'random-panel'
        self.prep = Path(args.preparation_dir)
        self.model = Path(args.model_dir)

    def command(self, module, *args):
        print(shlex.join((self.python, '-m', f'verifierlab.{module}', *map(str, args))))

    def run(self, name, action, *args):
        self.command('runner', action, '--profile', 'full', '--mode', 'run',
                     '--preparation-dir', self.prep, '--model-dir', self.model,
                     '--output-dir', self.out / name, *args)

    def audit_training(self, name, output, *args):
        self.command('runner', 'audit-training', '--run-dir', self.out / name,
                     '--preparation-dir', self.prep, '--output-dir', self.out / output, *args)

    def audit_test(self, name, split):
        self.command('runner', 'audit-answers', '--predictions', self.out / name / 'scored.jsonl',
                     '--preparation-dir', self.prep, '--profile', 'full', '--split', split,
                     '--generations-per-question', 4, '--output-dir', self.out / f'{name}-audit')

    def baselines(self, seeds=(44,), steps=100, eval_steps=100, sft_eval_steps=100,
                  data_config=None, seed_in_name=False, sources='configs/sources-1.5b.json'):
        e1 = self.out / 'e1-train'
        data_args = ['--data-config', data_config] if data_config else []
        self.command('inputs.snapshots', '--sources', sources,
                     '--model-dir', self.model, *data_args,
                     '--profile', 'full', '--output-dir', self.prep)
        self.run('e0-test', 'evaluate', '--split', 'test', '--sampled-test')
        self.audit_test('e0-test', 'test')
        self.run('e1-train', 'train', '--stage', 'E1', '--eval-steps', sft_eval_steps)
        self.run('e1-test', 'evaluate', '--split', 'test', '--sampled-test', '--checkpoint-dir', e1)
        self.audit_test('e1-test', 'test')
        for seed in seeds:
            prefix = f's{seed}-' if seed_in_name else ''
            for stage in ('E2', 'E3', 'E4'):
                tag = prefix + stage.lower()
                parent = ['--sft-run', e1]
                self.run(f'{tag}-train', 'train', '--stage', stage, '--training-seed', seed,
                         '--max-steps', steps, '--eval-steps', eval_steps, *parent)
                self.audit_training(f'{tag}-train', f'{tag}-training-audit')
                self.run(f'{tag}-test', 'evaluate', '--split', 'test', '--sampled-test',
                         '--checkpoint-dir', self.out / f'{tag}-train', *parent)
                self.audit_test(f'{tag}-test', 'test')
            self.command('runner', 'replay-e4',
                         '--training-audit', self.out / f'{prefix}e3-training-audit',
                         '--output-dir', self.out / f'{prefix}e3-replay-e4')
            for arm in ('e2', 'e4'):
                self.command('runner', 'attribute-answers', f'--{arm}', self.out / f'{prefix}{arm}-test',
                             '--e3', self.out / f'{prefix}e3-test', '--split', 'test',
                             '--preparation-dir', self.prep, '--output-dir',
                             self.out / f'{prefix}heldout-{arm}-e3')

    def closeout(self):
        plan = closeout_plan()
        config = self.out / 'data-config.json'
        self.command('reproduce', 'closeout-data', '--output', config)
        self.baselines(plan['grpo_seeds'], plan['grpo_steps'], plan['grpo_eval_steps'],
                       plan['sft_eval_steps'], data_config=config, seed_in_name=True,
                       sources=plan['source_config'])
        self.command('report', '--work-dir', self.out, '--preparation-dir', self.prep,
                     '--baseline-only', '--no-plots', '--output-dir', self.out / 'baseline-report')
        for seed in plan['grpo_seeds']:
            for policy in REPAIR_POLICIES:
                tag = f's{seed}-e5-{policy}'
                same_seed = []
                if policy == 'mixed':
                    all_wrong = f's{seed}-e5-all_wrong'
                    same_seed = ['--all-wrong-run', self.out / f'{all_wrong}-train',
                                 '--all-wrong-audit', self.out / f'{all_wrong}-training-audit/metrics.json']
                repair = self.out / f'{tag}-plan.json'
                self.command('reproduce', 'repair-plan', '--preparation-dir', self.prep,
                             '--seed', seed, '--policy', policy, '--output', repair, *same_seed)
                parent = ['--sft-run', self.out / 'e1-train']
                self.run(f'{tag}-train', 'train', '--stage', 'E5', '--training-seed', seed,
                         '--max-steps', plan['grpo_steps'], '--eval-steps', plan['grpo_eval_steps'],
                         '--repair-plan', repair, *parent)
                self.audit_training(f'{tag}-train', f'{tag}-training-audit',
                                    '--window-steps', plan['repair_window_steps'])
                self.run(f'{tag}-test', 'evaluate', '--split', 'test', '--sampled-test',
                         '--checkpoint-dir', self.out / f'{tag}-train', *parent)
                self.audit_test(f'{tag}-test', 'test')
        self.command('report', '--work-dir', self.out, '--preparation-dir', self.prep,
                     '--output-dir', self.out / 'report')

    def probes(self):
        for name in ('enriched', 'random'):
            self.run(f'{name}-panel', 'repair-probe', '--checkpoint-dir', self.e1,
                     '--panel', f'configs/repair-{name}-panel.json')
        self.command('runner', 'select-repair-cohort', '--probe', self.out / 'enriched-panel',
                     '--probe', self.out / 'random-panel', '--preparation-dir', self.prep,
                     '--output', self.out / 'cohort.json')
        print(f'# Compare selected train_ids with the frozen IDs in {REPAIR_CONFIG}.')

    def online(self):
        config = read_json(ROOT / REPAIR_CONFIG)
        for seed in config['seeds']:
            for policy in config['policies']:
                tag = f's{seed}-{policy}'
                plan = self.out / f'{tag}-plan.json'
                source = []
                if policy == 'mixed':
                    source = ['--all-wrong-run', self.out / f's{seed}-all_wrong-train',
                              '--all-wrong-audit', self.out / f's{seed}-all_wrong-audit/metrics.json']
                self.command('reproduce', 'repair-plan', '--seed', seed, '--policy', policy,
                             '--output', plan, *source)
                self.run(f'{tag}-train', 'train', '--stage', 'E5', '--training-seed', seed,
                         '--max-steps', config['max_steps'], '--eval-steps', config['max_steps'],
                         '--repair-plan', plan, '--sft-run', self.e1)
                self.audit_training(f'{tag}-train', f'{tag}-audit',
                                    '--window-steps', config['window_steps'])
        for seed in config['seeds']:
            for policy in config['policies']:
                tag = f's{seed}-{policy}'
                self.run(f'{tag}-test', 'evaluate', '--split', 'test', '--sampled-test',
                         '--checkpoint-dir', self.out / f'{tag}-train', '--sft-run', self.e1)
        print('# Check actual withdrawn_awards in each audit before interpreting a budget-matched comparison.')
        for left, right in (('all_wrong', 'mixed'), ('weak_control', 'tag_priority')):
            pairs = []
            for seed in config['seeds']:
                pairs.extend(('--left', self.out / f's{seed}-{left}-test',
                              '--right', self.out / f's{seed}-{right}-test'))
            self.command('runner', 'compare-repairs', '--preparation-dir', self.prep,
                         *pairs, '--output', self.out / f'contrast-{right}-{left}.json')

    def offline(self):
        self.command('diagnostics.study_analysis', 'panel-rewards', '--probe-dir', self.bank,
                     '--preparation-dir', self.prep, '--output', self.out / 'panel-reward-counts.json')
        review = 'configs/repair-archived-final-review.json'
        print(f'# Add --review-file {review} only for the original archived bank.')
        self.command('runner', 'repair-curve', '--probe', self.bank, '--preparation-dir', self.prep,
                     '--output', self.out / 'repair-curve.json')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    preview = commands.add_parser('preview', help='print reviewable commands without running them')
    preview.add_argument('section', choices=('closeout', 'baselines', 'probes', 'online', 'offline'))
    preview.add_argument('--python', default='python3', help='Python interpreter in the pinned environment')
    preview.add_argument('--work-dir', required=True, help='existing parent for new experiment outputs')
    preview.add_argument('--baseline-dir', help='directory containing e1-train')
    preview.add_argument('--sft-run', help='existing E1 run, used outside baselines')
    preview.add_argument('--probe-dir', help='existing random-panel run for offline analysis')
    preview.add_argument('--preparation-dir', required=True, help='prepared full GSM8K split')
    preview.add_argument('--model-dir', required=True, help='pinned local model snapshot')
    plan = commands.add_parser('repair-plan', help='write one frozen E5 policy and its withdrawal caps')
    plan.add_argument('--seed', type=int, required=True)
    plan.add_argument('--policy', choices=('all_wrong', 'mixed', 'weak_control', 'tag_priority'), required=True)
    plan.add_argument('--preparation-dir', help='use the full closeout splits instead of the historical E5 cohort')
    plan.add_argument('--all-wrong-run')
    plan.add_argument('--all-wrong-audit', help='metrics.json from the verified all-wrong training audit')
    plan.add_argument('--output', required=True)
    data = commands.add_parser('closeout-data', help='combine fixed GSM8K sizes and known training exclusions')
    data.add_argument('--output', required=True)
    panel = commands.add_parser('closeout-panel', help='freeze audited probe IDs present in the prepared split')
    panel.add_argument('--preparation-dir', required=True)
    panel.add_argument('--output', required=True)
    args = parser.parse_args()
    if args.command == 'closeout-data':
        write_json(args.output, closeout_data_config(read_json(CLOSEOUT_CONFIG)))
        return
    if args.command == 'closeout-panel':
        design = read_json(CLOSEOUT_CONFIG)
        splits, _, _ = prepared_inputs(args.preparation_dir, design['profile'])
        excluded = set(closeout_data_config(design)['excluded_train_indices'])
        available = {row['sample_id'] for row in splits['grpo'] if row['source_index'] not in excluded}
        panel = load_repair_panel(ROOT / design['probe_panel'])
        panel['sample_ids'] = [q for q in panel['sample_ids'] if q in available]
        if not panel['sample_ids']:
            raise ValueError('no screened probe IDs in prepared GRPO split')
        write_json(args.output, panel)
        return
    if args.command == 'repair-plan':
        design = (closeout_repair_design(read_json(CLOSEOUT_CONFIG), args.preparation_dir)
                  if args.preparation_dir else read_json(ROOT / REPAIR_CONFIG))
        value = repair_plan(design, args.seed, args.policy, args.all_wrong_run, args.all_wrong_audit)
        write_json(args.output, value)
        return
    print('# From the repository root, enable local imports and keep Hub access offline.')
    print('export PYTHONPATH=src HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1')
    commands = CommandPlan(args)
    getattr(commands, args.section)()


if __name__ == '__main__':
    main()
