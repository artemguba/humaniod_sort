"""Build separate recovery collection / training / serving files from v1."""
import argparse
import ast
from pathlib import Path


def one(source, old, new):
    if source.count(old) != 1:
        raise ValueError('Installed v1 differs: ' + old[:100])
    return source.replace(old, new)


def generate(root, destination):
    v1 = root / 'sotr_wla_finetune'
    for name in ('math_utils.py', 'features.py', 'fk.py'):
        (destination / name).write_text((v1 / name).read_text(), encoding='utf-8', newline='\n')
    dataset = (v1 / 'dataset.py').read_text()
    dataset = one(dataset, 'from features import CAMERAS, ROLES, TASK, action_mask, state_mask, chunk_arrays',
        'from features import CAMERAS, ROLES, TASK, action_mask, state_mask, chunk_arrays\nfrom camera_quality import valid_observation_starts')
    dataset = one(dataset, '        self.length = n - 29',
        "        self.frame_indices = valid_observation_starts(self.data.get('camera_black_fraction'), n)\n"
        "        self.length = len(self.frame_indices)")
    dataset = one(dataset, '        images = []',
        '        index = int(self.frame_indices[index])\n        images = []')
    dataset = one(dataset,
        '    for index in range(len(dataset)):\n        action, state = chunk_arrays(dataset.data, index, stats)',
        '    for logical_index in range(len(dataset)):\n        index = int(dataset.frame_indices[logical_index])\n        action, state = chunk_arrays(dataset.data, index, stats)')
    dataset = one(dataset, "f'max_abs_normalized_action={max_action:.3f}', flush=True)",
        "f'excluded_observation_starts={len(dataset.data[\"time_s\"])-29-len(dataset)} '\n"
        "          f'max_abs_normalized_action={max_action:.3f}', flush=True)")
    ast.parse(dataset)
    (destination / 'dataset.py').write_text(dataset, encoding='utf-8', newline='\n')
    monitor = (destination / 'monitor_setup.txt').read_text()
    capture = (v1 / 'capture_teacher.py').read_text()
    capture = one(capture, 'args = parser.parse_args()',
        "parser.add_argument('--seed', type=int, required=True)\n"
        "parser.add_argument('--amplitude', type=float, required=True)\nargs = parser.parse_args()")
    capture = one(capture, '    def sample(tag):', monitor + '\n    camera_quality_rows = []\n\n    def sample(tag):')
    capture = one(capture, '        obs = {}', '        obs = {}\n        camera_fractions = []')
    capture = one(capture,
        "            if black_fraction > .85:\n                raise RuntimeError(f'{key} remains mostly obscured; see saved PNGs')",
        "            camera_fractions.append(black_fraction)\n"
        "            if black_fraction > .85:\n"
        "                black_frames.append({'frame': record_index, 'tag': tag, 'camera': key, 'black_fraction': black_fraction})\n"
        "                print('RECOVERY_CAMERA_OCCLUDED', record_index, key, black_fraction, flush=True)")
    capture = one(capture, "print('CAMERA_OK', key,", "print('CAMERA_FRAME', key,")
    capture = one(capture, "        for side in ('left', 'right'):\n            obs[",
        "        camera_quality_rows.append(np.asarray(camera_fractions, dtype=np.float32))\n"
        "        if np.all(np.asarray(camera_fractions) > .85):\n"
        "            save_monitor(tag)\n"
        "            raise RuntimeError('All three policy cameras are obscured; inspect saved images')\n"
        "        for side in ('left', 'right'):\n            obs[")
    capture = one(capture, '        return obs',
        "        if record_index % 30 == 0 or record_index == count - 1:\n"
        "            save_monitor(tag)\n        return obs")
    capture = one(capture, "    clock = {'elapsed': 0., 'control_dt': 0., 'error': None}",
        "    nominal_cameras = json.loads((root / 'datasets/wheel_v1/camera_placements.json').read_text())\n"
        "    for nominal, current in zip(nominal_cameras, camera_placements):\n"
        "        if nominal['camera'] != current['camera'] or not np.allclose(nominal['initial_eye_world'], current['initial_eye_world'], atol=5e-5, rtol=0):\n"
        "            raise RuntimeError('Camera rig differs from original training/live rig')\n"
        "    metadata['recovery'] = {'seed': args.seed, 'amplitude_rad': args.amplitude, 'fade_start_s': 18., 'fade_end_s': 22., 'labels': 'unperturbed expert targets', 'execution': 'smooth bounded arm-only perturbations'}\n"
        "    metadata['source_demonstrations'] = 1\n"
        "    (out / 'metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')\n"
        "    clock = {'elapsed': 0., 'control_dt': 0., 'error': None}")
    capture = one(capture, '    def teacher_step(dt):',
        "    from perturbation import TargetPerturbation\n"
        "    perturber = TargetPerturbation(np.concatenate(list(arms.values())), limits, speeds, q_target, args.seed, args.amplitude)\n\n"
        "    def teacher_step(dt):")
    capture = one(capture, '            robot.set_dof_position_targets(q_target, all_indices)',
        "            executed = perturber.step(q_target, clock['control_dt'], clock['elapsed'])\n"
        "            robot.set_dof_position_targets(executed, all_indices)")
    capture = one(capture, '    for record_index in range(count):',
        "    rows['applied_joint_targets'] = []\n    for record_index in range(count):")
    capture = one(capture, "        rows['joint_targets'].append(q_target[0].copy())",
        "        rows['joint_targets'].append(q_target[0].copy())\n"
        "        rows['applied_joint_targets'].append(perturber.applied[0].copy())")
    capture = one(capture, '    arrays = {k: np.asarray(v) for k, v in rows.items()}',
        "    arrays = {k: np.asarray(v) for k, v in rows.items()}\n"
        "    arrays['camera_black_fraction'] = np.asarray(camera_quality_rows, dtype=np.float32)\n"
        "    if arrays['camera_black_fraction'].shape != (count, 3):\n"
        "        raise RuntimeError('Camera-quality and trajectory frame counts differ')\n"
        "    from camera_quality import valid_observation_starts\n"
        "    eligible = valid_observation_starts(arrays['camera_black_fraction'], count)\n"
        "    metadata['camera_quality'] = {'black_threshold': .85, 'camera_order': [c[0] for c in cameras],\n"
        "        'occluded_frames': int(np.sum(np.any(arrays['camera_black_fraction'] > .85, axis=1))),\n"
        "        'training_eligible_starts': len(eligible),\n"
        "        'excluded_observation_starts': count - 29 - len(eligible),\n"
        "        'training_rule': 'skip occluded CURRENT observations, preserve future action times'}\n"
        "    (out / 'camera_occlusions.json').write_text(json.dumps(black_frames, indent=2), encoding='utf-8')")
    capture = one(capture,
        "    metadata.update(complete=True, frames=count, duration_s=float(arrays['time_s'][-1]))",
        "    difference = arrays['applied_joint_targets'] - arrays['joint_targets']\n"
        "    metadata['recovery']['max_command_offset_rad'] = float(np.max(abs(difference)))\n"
        "    metadata['recovery']['final_command_offset_rad'] = float(np.max(abs(difference[-1])))\n"
        "    if metadata['recovery']['final_command_offset_rad'] > 2e-4:\n"
        "        raise RuntimeError('Perturbed commands did not return to the expert at the end')\n"
        "    metadata.update(complete=True, frames=count, duration_s=float(arrays['time_s'][-1]))")
    capture = one(capture, 'finally:\n',
        "except Exception:\n"
        "    error_text = traceback.format_exc()\n"
        "    print('RECOVERY_CAPTURE_FAILED\\n' + error_text, flush=True)\n"
        "    (out / 'capture_error.txt').write_text(error_text, encoding='utf-8')\n"
        "    if 'black_frames' in globals():\n"
        "        (out / 'camera_occlusions.json').write_text(json.dumps(black_frames, indent=2), encoding='utf-8')\n"
        "    raise\nfinally:\n")
    ast.parse(capture)
    (destination / 'capture_recovery.py').write_text(capture, encoding='utf-8', newline='\n')

    trainer = (v1 / 'train.py').read_text()
    trainer = one(trainer, 'args = parser.parse_args()',
        "parser.add_argument('--initial-adapter', type=Path, required=True)\n    args = parser.parse_args()")
    trainer = one(trainer, "default=1000)", "default=3000)")
    trainer = one(trainer, "default=1e-4)", "default=5e-5)")
    trainer = one(trainer, "root / 'datasets/wheel_v1'", "root / 'datasets/wheel_recovery_v2/manifest.json'")
    trainer = one(trainer, "root / 'runs/wheel_lora_v1'", "root / 'runs/wheel_lora_v2'")
    trainer = one(trainer, '    from dataset import WheelDataset', '    from multi_dataset import MultiWheelDataset')
    trainer = one(trainer, '    dataset = WheelDataset(data_path, stats)',
        "    dataset = MultiWheelDataset(data_path, stats, split='train')")
    trainer = one(trainer, "'samples_sha256': sha256(data_path / 'samples.npz')", "'samples_sha256': dataset.fingerprint")
    trainer = one(trainer, "'training_episodes': 1, 'independent_validation_episodes': 0",
        "'training_episodes': len(dataset.episodes), 'independent_validation_episodes': 0,\n"
        "                'source_demonstrations': 1, 'heldout_rollouts': len(dataset.manifest['validation']),\n"
        "                'dataset_kind': 'recovery_v2',\n"
        "                'initial_adapter_sha256': sha256(args.initial_adapter),\n"
        "                'initial_adapter_steps': json.loads(args.initial_adapter.with_suffix('.json').read_text())['steps']")
    trainer = one(trainer, '    model.qwen_vl_interface.model.config.use_cache = False',
        "    if not args.resume:\n"
        "        from warmstart import warm_start\n"
        "        warm_start(model, args.initial_adapter, root, args.rank)\n"
        "    model.qwen_vl_interface.model.config.use_cache = False")
    trainer = one(trainer, "('base', 'samples_sha256', 'rank', 'learning_rate', 'accumulation')",
        "('base', 'samples_sha256', 'rank', 'learning_rate', 'accumulation', 'initial_adapter_sha256')")
    begin = trainer.index('    def fit_metrics(step):')
    end = trainer.index('    def save(step):', begin)
    trainer = trainer[:begin] + (destination / 'fit_metrics.txt').read_text() + '\n' + trainer[end:]
    ast.parse(trainer)
    (destination / 'train_multi.py').write_text(trainer, encoding='utf-8', newline='\n')

    lora = (v1 / 'lora_utils.py').read_text()
    lora = one(lora, "'training_episodes': 1,", "'training_episodes': metadata.get('training_episodes', 1),\n"
        "            'dataset_kind': metadata.get('dataset_kind', 'single_episode'),\n"
        "            'source_demonstrations': metadata.get('source_demonstrations', 1),\n"
        "            'heldout_rollouts': metadata.get('heldout_rollouts', 0),")
    (destination / 'lora_utils.py').write_text(lora, encoding='utf-8', newline='\n')
    (destination / 'wbt_server.py').write_text((v1 / 'wbt_server_finetuned.py').read_text(), encoding='utf-8', newline='\n')
    client = (v1 / 'request_actions.py').read_text()
    client = one(client, "    print('WBT_CONNECTION_OK', metadata['sotr_adapter'], flush=True)",
        "    if metadata['sotr_adapter'].get('dataset_kind') != 'recovery_v2':\n"
        "        raise RuntimeError('Start the recovery-v2 server; an older adapter is running')\n"
        "    print('WBT_CONNECTION_OK', metadata['sotr_adapter'], flush=True)")
    (destination / 'request_actions.py').write_text(client, encoding='utf-8', newline='\n')
    controller = (v1 / 'controller_finetuned.py').read_text()
    controller = one(controller, "root / 'logs/wla_finetuned_control'", "root / 'logs/wla_recovery_control'")
    controller = one(controller, '    def sample(tag):', monitor + '\n    def sample(tag):')
    controller = one(controller, '        return obs', '        save_monitor(tag)\n        return obs')
    controller = one(controller, "    print('CONTROL_COMPLETE', out, flush=True)",
        "    if not args.observe_only and len(history) != args.chunks:\n"
        "        raise RuntimeError('Evaluation interrupted before all chunks completed')\n"
        "    (out / 'completion.json').write_text(json.dumps({'complete': True, 'chunks': len(history), 'observe_only': args.observe_only}), encoding='utf-8')\n"
        "    print('CONTROL_COMPLETE', out, flush=True)")
    controller = one(controller, 'finally:\n',
        "except Exception:\n"
        "    error_text = traceback.format_exc()\n"
        "    print('RECOVERY_POLICY_FAILED\\n' + error_text, flush=True)\n"
        "    (out / 'error.txt').write_text(error_text, encoding='utf-8')\n"
        "    try:\n"
        "        save_monitor('failure')\n"
        "    except Exception:\n"
        "        pass\n"
        "    raise\nfinally:\n")
    ast.parse(controller)
    (destination / 'controller.py').write_text(controller, encoding='utf-8', newline='\n')
    print('RECOVERY_RUNTIME_READY', destination, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    generate(args.root, Path(__file__).resolve().parent)
