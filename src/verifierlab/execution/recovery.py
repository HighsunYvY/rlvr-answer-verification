"""Checkpoint evidence for single-GPU Trainer runs interrupted before finalization."""
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory


REWARD_LOGS = ('reward-inputs.jsonl', 'reward-groups.jsonl', 'reward-rollouts.jsonl')


def recovery_record(step):
    return Path('recovery') / f'checkpoint-{step}.json'


def prefix_digest(path, size):
    """Hash the bytes already committed at checkpoint time, ignoring later appends."""
    if type(size) is not int or size < 0:
        raise ValueError(f'invalid checkpoint log length: {path}')
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        remaining = size
        while remaining:
            data = stream.read(min(1 << 20, remaining))
            if not data:
                raise ValueError(f'log shorter than the checkpoint boundary: {path}')
            digest.update(data)
            remaining -= len(data)
    return digest.hexdigest()


def verify_reward_prefixes(root, report):
    proofs = report['reward_log_prefixes']
    if set(proofs) != set(REWARD_LOGS):
        raise ValueError('checkpoint is missing GRPO reward evidence')
    for name, proof in proofs.items():
        if prefix_digest(root / name, proof['bytes']) != proof['sha256']:
            raise ValueError(f'checkpoint reward prefix changed: {name}')


def save_recovery(root, report, step):
    """Publish evidence only after Trainer has finished saving this exact checkpoint."""
    checkpoint = root / 'trainer' / f'checkpoint-{step}'
    if json.loads((checkpoint / 'trainer_state.json').read_text())['global_step'] != step:
        raise ValueError('checkpoint Trainer state has a different optimizer step')
    artifacts = {}
    for path in checkpoint.rglob('*'):
        if path.is_file():
            with path.open('rb') as stream:
                artifacts[str(path.relative_to(root))] = hashlib.file_digest(stream, 'sha256').hexdigest()
    record = {key: report[key] for key in ('signature', 'stage', 'mode', 'resume', 'resumed_report_sha256')
              if key in report}
    record.update(optimizer_steps=step, artifacts=artifacts)
    if report['stage'] != 'E1':
        prefixes = {}
        for name in REWARD_LOGS:
            size = (root / name).stat().st_size
            prefixes[name] = {'bytes': size, 'sha256': prefix_digest(root / name, size)}
        record['reward_log_prefixes'] = prefixes
    target = root / recovery_record(step)
    target.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as temporary:
        staged = Path(temporary) / 'record.json'
        with staged.open('w') as stream:
            json.dump(record, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(staged, target)
