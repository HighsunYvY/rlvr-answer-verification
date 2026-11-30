"""Read-only target readiness checks; never load models or run a Trainer."""
import argparse
import hashlib
import importlib
import importlib.metadata
import inspect
import json
import os
import platform
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

from verifierlab.utils import REPO_ROOT


TARGET_CUDA = '12.8'


def check_environment(project_file, probe_gpu=False):
    project_file = Path(project_file)
    with project_file.open('rb') as stream:
        project = tomllib.load(stream)
    errors = []
    versions = {}
    for requirement in project['project']['optional-dependencies']['train']:
        name, expected = requirement.split('==')
        try:
            actual = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            actual = None
        if name == 'torch':
            expected += '+cu' + TARGET_CUDA.replace('.', '')
        versions[name] = {'expected': expected, 'installed': actual}
        installed = actual if name == 'torch' or actual is None else actual.split('+')[0]
        if installed != expected:
            errors.append(f'{name}: expected {expected}, found {actual}')
    if platform.system() != 'Linux' or sys.version_info[:2] != (3, 11):
        errors.append('target requires Linux and Python 3.11')
    result = {'schema_version': 1, 'check': 'environment_preflight',
              'python': platform.python_version(), 'platform': platform.platform(),
              'packages': versions, 'gpu': {'status': 'not_requested'},
              'model_training_validated': False}
    if probe_gpu:
        try:
            # Import errors from the actual stack must be visible, not just metadata.
            for name in ('transformers', 'trl', 'peft', 'datasets', 'accelerate'):
                importlib.import_module(name)
            result['gpu'] = cuda_probe()
        except Exception as exc:
            result['gpu'] = {'status': 'failed', 'error': f'{type(exc).__name__}: {exc}'}
            errors.append('stack import or CUDA device check failed')
    result['errors'] = errors
    result['passed'] = not errors
    return result


def require_cuda_device(torch):
    if torch.version.cuda != TARGET_CUDA:
        raise RuntimeError(f'expected PyTorch CUDA {TARGET_CUDA}, found {torch.version.cuda}')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; CPU/MPS fallback is forbidden')
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError('BF16 unsupported by current device/build')


def cuda_probe():
    import torch
    require_cuda_device(torch)
    free, total = torch.cuda.mem_get_info()
    return {'status': 'passed', 'name': torch.cuda.get_device_name(),
            'runtime': torch.version.cuda, 'capability': torch.cuda.get_device_capability(),
            'compiled_arches': torch.cuda.get_arch_list(), 'bf16': True,
            'free_bytes_before_probe': free, 'total_bytes': total}


def code_revision(root):
    def git(*args):
        return subprocess.check_output(['git', '-C', str(root), *args], text=True).strip()
    return {'commit': git('rev-parse', 'HEAD'), 'dirty': bool(git('status', '--porcelain'))}


def check_trainer_api(root):
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    from peft import LoraConfig
    from trl import GRPOConfig, GRPOTrainer, SFTConfig, SFTTrainer

    contracts = {}
    with tempfile.TemporaryDirectory(prefix='verifierlab-api-') as temp:
        for name, config_type, trainer_type in (
            ('sft', SFTConfig, SFTTrainer),
            ('grpo', GRPOConfig, GRPOTrainer),
        ):
            source = json.loads((root / 'configs' / f'{name}.yaml').read_text())
            kwargs = dict(source['trainer'])
            kwargs.update(source['profiles']['smoke'])
            kwargs['output_dir'] = str(Path(temp) / name)
            if 'reward_weights' in source:
                kwargs['reward_weights'] = source['reward_weights']
            config_type(**kwargs)
            LoraConfig(**source['lora'])
            parameters = inspect.signature(trainer_type.__init__).parameters
            required = {'processing_class', 'peft_config', 'args', 'train_dataset'}
            if name.startswith('grpo'):
                required.add('reward_funcs')
            missing = required - parameters.keys()
            if missing:
                raise RuntimeError(f'{name}: missing Trainer arguments {sorted(missing)}')
            contracts[name] = {'config_constructed': True, 'lora_config_constructed': True,
                               'trainer_arguments_present': sorted(required)}
    return {'contracts': contracts, 'trainer_instantiated': False, 'trainer_smoke_passed': False}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--probe-gpu', action='store_true', help='inspect CUDA device and BF16 support')
    parser.add_argument('--check-trainer-api', action='store_true', help='construct pinned Trainer configs offline')
    parser.add_argument('--output', type=Path, help='new JSON evidence file; parent must exist')
    args = parser.parse_args(argv)
    if args.output and args.output.exists():
        parser.error('output already exists; refusing overwrite')
    project = REPO_ROOT / 'pyproject.toml'
    result = check_environment(project, args.probe_gpu)
    result['code'] = code_revision(REPO_ROOT)
    result['pyproject_sha256'] = hashlib.sha256(project.read_bytes()).hexdigest()
    if args.check_trainer_api:
        try:
            result['trainer_api'] = check_trainer_api(REPO_ROOT)
        except Exception as exc:
            result['errors'].append(f'Trainer API check failed: {type(exc).__name__}: {exc}')
            result['passed'] = False
    payload = json.dumps(result, indent=2) + '\n'
    if args.output:
        with args.output.open('x') as stream:
            stream.write(payload)
    print(payload, end='')
    return 0 if result['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
