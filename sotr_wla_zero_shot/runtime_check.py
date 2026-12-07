"""Read-only physics prerequisites; do not import Isaac Sim or load weights."""
import hashlib
import json
from pathlib import Path, PurePosixPath

try:
    from .camera_rig import load_render_check,require_render_check
except ImportError:
    from camera_rig import load_render_check,require_render_check


def check_physics_runtime(root):
    root = Path(root).resolve()
    package = root/'sotr_wla_zero_shot'
    manifest = json.loads((package/'package_manifest.json').read_text(encoding='utf-8'))
    files = manifest.get('files')
    if not isinstance(files,dict) or not files:
        raise ValueError('Physics package manifest has no file checksums')
    errors = []
    for relative,expected in files.items():
        path = PurePosixPath(relative)
        file = package.joinpath(*path.parts)
        if path.is_absolute() or '..' in path.parts or not file.resolve().is_relative_to(package):
            errors.append('Unsafe manifest path: '+relative)
        elif not file.is_file():
            errors.append('Missing package file: '+relative)
        elif hashlib.sha256(file.read_bytes()).hexdigest() != expected:
            errors.append('Package checksum differs: '+relative)
    required = ['envs/sotr_humanoid/bin/python','envs/unifolm_wla/bin/python',
                'scene_and_example_trajectory/scene.usda','sotr_wla_finetune/env.sh',
                'models/UnifoLM-WLA-1.0-Base/checkpoints/model.safetensors',
                'unifolm-wla/model_server/action_server_wbc_msgpack_unitree.py']
    for relative in required:
        if not (root/relative).is_file():
            errors.append('Missing runtime file: '+relative)
    if errors:
        raise RuntimeError('Physics preflight failed:\n'+'\n'.join(errors))
    path = require_render_check(root)
    calibration = load_render_check(path)
    return {'ready':True,'package_files_checked':len(files),
            'scene':str(root/'scene_and_example_trajectory/scene.usda'),
            'camera_render_check':str(path),
            'camera_render_check_sha256':calibration['source_sha256'],
            'camera_rig_signature':calibration['rig_signature']}
