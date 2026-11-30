"""Canonical WBT inference contract; fixed-base limits belong to the controller."""
import hashlib
import json
from pathlib import Path
import numpy as np
try:
    from .wbt_protocol import action_mask,IMAGE_SIZE,PROTOCOL
except ImportError:
    from wbt_protocol import action_mask,IMAGE_SIZE,PROTOCOL


def comparison_signature(root):
    root = Path(root)
    digest = hashlib.sha256()
    for name in ['wbt_server.py','wbt_protocol.py','zero_shot_contract.py','run_server.sh',
                 'request_actions.py','math_utils.py']:
        digest.update(name.encode()+b'\0'+(root/'sotr_wla_zero_shot'/name).read_bytes())
    base = root/'models/UnifoLM-WLA-1.0-Base'
    for name in ['config.yaml','dataset_statistics.json']:
        digest.update((base/name).read_bytes())
    weight = (base/'checkpoints/model.safetensors').stat()
    digest.update(str((weight.st_size,weight.st_mtime_ns)).encode())
    return digest.hexdigest()


def require_server_parity(root):
    signature = comparison_signature(root)
    for path in sorted((Path(root)/'logs').glob('wla_wbt_parity_*/report.json'),reverse=True):
        try:
            report = json.loads(path.read_text())
            if (report.get('comparison_passed') is True and report.get('signature') == signature
                    and report.get('websocket_tested') is True and len(report.get('samples',[])) >= 12
                    and all(item.get('passed') is True for item in report['samples'])):
                return path
        except (OSError,ValueError,TypeError):
            continue
    raise RuntimeError('No matching successful WBT server comparison; run repo/tools/wbt_parity.py first')


def model_identity(model, root):
    adapters = [name for name, _ in model.named_parameters() if 'lora_' in name.lower()]
    if adapters or getattr(model, 'peft_config', None):
        raise RuntimeError('A LoRA/PEFT adapter is attached; this is not a base-model test')
    base = Path(root) / 'models/UnifoLM-WLA-1.0-Base'
    return {'lora_loaded': False, 'lora_parameters': 0,
            'checkpoint': str(base / 'checkpoints/model.safetensors'),
            'checkpoint_bytes': (base / 'checkpoints/model.safetensors').stat().st_size,
            'config_sha256': hashlib.sha256((base / 'config.yaml').read_bytes()).hexdigest(),
            'statistics_sha256': hashlib.sha256((base / 'dataset_statistics.json').read_bytes()).hexdigest(),
            'action_mask': action_mask().tolist(), 'obs_image_size': list(IMAGE_SIZE),
            'protocol':PROTOCOL,'comparison_signature':comparison_signature(root),
            'recorded_actions_used_as_policy_input': False}


def check_endpoint(metadata, root=None):
    if metadata.get('env') != 'sotr_zero_shot_inspire_v2':
        raise RuntimeError('Wrong endpoint: start sotr_wla_zero_shot/run_server.sh')
    if metadata.get('sotr_adapter'):
        raise RuntimeError('Fine-tuned endpoint rejected')
    identity = metadata.get('sotr_zero_shot', {})
    if identity.get('lora_loaded') is not False or identity.get('lora_parameters') != 0:
        raise RuntimeError('Endpoint did not confirm an adapter-free base model')
    if identity.get('action_mask') != action_mask().tolist():
        raise RuntimeError('Action contract differs')
    if identity.get('protocol') != PROTOCOL or identity.get('obs_image_size') != list(IMAGE_SIZE):
        raise RuntimeError('Preprocessing contract differs')
    if root is not None and identity.get('comparison_signature') != comparison_signature(root):
        raise RuntimeError('Endpoint weights or runtime code differ from this project')
    if metadata.get('hand_convention') != 'native_inspire_1_open_0_closed':
        raise RuntimeError('Wrong hand convention')
    return identity
