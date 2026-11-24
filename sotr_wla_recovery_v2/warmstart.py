"""Load an existing compatible LoRA without reinitializing or freezing it."""
import json
from pathlib import Path


def warm_start(model, path, root, rank):
    from safetensors.torch import load_file
    from lora_utils import base_fingerprint
    from features import action_mask, state_mask
    path = Path(path)
    info = json.loads(path.with_suffix('.json').read_text())
    if info['base'] != base_fingerprint(root) or info['rank'] != rank:
        raise ValueError('Initial adapter uses a different base or rank')
    if info['action_mask'] != action_mask().tolist() or info['state_mask'] != state_mask().tolist():
        raise ValueError('Initial adapter masks differ')
    if info.get('image_shape') != [320,448,3] or info.get('add_generation_prompt') is not False:
        raise ValueError('Initial adapter preprocessing differs')
    weights = load_file(str(path), device='cpu')
    expected = {name for name, parameter in model.named_parameters() if 'lora_' in name}
    if set(weights) != expected:
        raise ValueError('Initial adapter parameter keys differ')
    model.load_state_dict(weights, strict=False)
    if not any(parameter.requires_grad for name, parameter in model.named_parameters() if 'lora_' in name):
        raise RuntimeError('Warm-start adapter is not trainable')
    print('WARMSTART_ADAPTER', path, 'steps=', info['steps'], flush=True)
