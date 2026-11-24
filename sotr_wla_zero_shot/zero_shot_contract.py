"""Explicit upper-body WBT contract and proof that no adapter is attached."""
import hashlib
from pathlib import Path
import numpy as np


def action_mask():
    mask = np.zeros(54, dtype=bool)
    for start, stop in [(0, 6), (7, 13), (13, 19), (20, 26), (26, 29)]:
        mask[start:stop] = True
    return mask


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
            'action_mask': action_mask().tolist(), 'obs_image_size': [320, 448],
            'recorded_actions_used_as_policy_input': False}


def check_endpoint(metadata):
    if metadata.get('env') != 'sotr_zero_shot_inspire_v1':
        raise RuntimeError('Wrong endpoint: start sotr_wla_zero_shot/run_server.sh')
    if metadata.get('sotr_adapter'):
        raise RuntimeError('Fine-tuned endpoint rejected')
    identity = metadata.get('sotr_zero_shot', {})
    if identity.get('lora_loaded') is not False or identity.get('lora_parameters') != 0:
        raise RuntimeError('Endpoint did not confirm an adapter-free base model')
    if identity.get('action_mask') != action_mask().tolist():
        raise RuntimeError('Action contract differs')
    if metadata.get('hand_convention') != 'native_inspire_1_open_0_closed':
        raise RuntimeError('Wrong hand convention')
    return identity
