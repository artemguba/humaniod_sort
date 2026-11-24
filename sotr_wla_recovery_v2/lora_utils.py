"""Small adapter files; all original VLM and action-expert weights stay unchanged."""
import hashlib
import json
from pathlib import Path
import numpy as np

TARGET_MODULES = ['to_q', 'to_k', 'to_v', 'to_out.0',
                  'add_q_proj', 'add_k_proj', 'add_v_proj', 'to_add_out']


def configure_observations(model, training=False):
    # predict_action has a legacy optional PIL resize absent from forward().
    # Capture, training and inference all use exactly the same 448x320 pixels.
    model.config.datasets.vla_data.obs_image_size = None
    if training:
        build = model.qwen_vl_interface.build_qwenvl_inputs
        def aligned_inputs(*args, **kwargs):
            # Native forward defaults to an assistant generation prefix, while
            # native predict_action explicitly disables it. Align this loop.
            if kwargs.get('add_generation_prompt') is None:
                kwargs['add_generation_prompt'] = False
            return build(*args, **kwargs)
        model.qwen_vl_interface.build_qwenvl_inputs = aligned_inputs


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def inject(model, rank=16):
    from peft import LoraConfig, inject_adapter_in_model
    # Freeze the complete model, including its robot-state projector. Only DiT LoRA trains.
    model.requires_grad_(False)
    config = LoraConfig(r=rank, lora_alpha=rank * 2, lora_dropout=.05,
                        target_modules=TARGET_MODULES, bias='none')
    inject_adapter_in_model(config, model.action_model.model)
    trainable = []
    for name, parameter in model.named_parameters():
        parameter.requires_grad_('lora_' in name and name.startswith('action_model.'))
        if parameter.requires_grad:
            parameter.data = parameter.data.float()
            trainable.append(parameter)
    if not trainable:
        raise RuntimeError('No action-expert LoRA parameters were injected')
    return trainable


def base_fingerprint(root):
    base = Path(root) / 'models/UnifoLM-WLA-1.0-Base'
    return {'config_sha256': sha256(base / 'config.yaml'),
            'statistics_sha256': sha256(base / 'dataset_statistics.json'),
            'base_checkpoint_bytes': (base / 'checkpoints/model.safetensors').stat().st_size}


def load_adapter(model, path, root):
    from safetensors.torch import load_file
    from features import action_mask, state_mask
    path = Path(path)
    metadata = json.loads(path.with_suffix('.json').read_text())
    if metadata['base'] != base_fingerprint(root):
        raise ValueError('Adapter base model / normalization statistics differ')
    if metadata['action_mask'] != action_mask().tolist() or metadata['state_mask'] != state_mask().tolist():
        raise ValueError('Adapter observation/action masks differ')
    if metadata.get('image_shape') != [320, 448, 3] or metadata.get('add_generation_prompt') is not False:
        raise ValueError('Adapter image/prompt preprocessing differs')
    inject(model, metadata['rank'])
    configure_observations(model)
    state = load_file(str(path), device='cpu')
    expected = {k for k, _ in model.named_parameters() if 'lora_' in k}
    if set(state) != expected:
        raise ValueError('Adapter key mismatch')
    model.load_state_dict(state, strict=False)
    model.requires_grad_(False)
    model.eval()
    return {'path': str(path), 'steps': metadata['steps'], 'rank': metadata['rank'],
            'dataset': metadata['dataset'], 'training_episodes': metadata.get('training_episodes', 1),
            'dataset_kind': metadata.get('dataset_kind', 'single_episode'),
            'source_demonstrations': metadata.get('source_demonstrations', 1),
            'heldout_rollouts': metadata.get('heldout_rollouts', 0),
            'independent_validation_episodes': 0}


def save_adapter(model, destination, metadata):
    from safetensors.torch import save_file
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    state = {name: parameter.detach().float().cpu().contiguous()
             for name, parameter in model.named_parameters() if 'lora_' in name}
    if not state or any(not np.isfinite(value.numpy()).all() for value in state.values()):
        raise ValueError('Invalid adapter weights')
    temporary = destination.with_suffix('.tmp')
    save_file(state, str(temporary))
    temporary.replace(destination)
    destination.with_suffix('.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
