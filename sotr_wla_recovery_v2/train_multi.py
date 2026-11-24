"""Single-GPU LoRA BC using the published WLA forward/loss and parameter targets.

The direct PNG/NPZ loader avoids changing the original one-camera LeRobot data
or installing anything into the Isaac Sim environment. WBT normalization and
image roles exactly match the existing live adapter. No independent validation
episode exists: reported fit metrics are training diagnostics only.
"""
import argparse
import json
import math
from pathlib import Path
import random
import sys
import time
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--data', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--steps', type=int, default=3000)
    parser.add_argument('--accumulation', type=int, default=4)
    parser.add_argument('--lr', type=float, default=5e-5)
    parser.add_argument('--rank', type=int, default=16)
    parser.add_argument('--save-every', type=int, default=100)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--initial-adapter', type=Path, required=True)
    args = parser.parse_args()
    if min(args.steps, args.accumulation, args.rank, args.save_every) < 1 or args.lr <= 0:
        parser.error('Training parameters must be positive')
    root = args.root.resolve()
    data_path = args.data or root / 'datasets/wheel_recovery_v2/manifest.json'
    output = args.output or root / 'runs/wheel_lora_v2'
    output.mkdir(parents=True, exist_ok=True)
    state_path = output / 'training_state.pt'
    if state_path.exists() and not args.resume:
        raise RuntimeError('Training output exists. Use --resume or a new --output')
    if args.resume and not state_path.exists():
        raise FileNotFoundError(state_path)
    sys.path.insert(0, str(root / 'unifolm-wla'))
    import torch
    from multi_dataset import MultiWheelDataset
    from features import TASK, ACTION, action_mask, state_mask
    from lora_utils import inject, save_adapter, base_fingerprint, sha256, configure_observations
    from unifolm_wla.model.framework.base_framework import baseframework

    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required')
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision('high')
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    random.seed(42)
    np.random.seed(42)
    rng = np.random.default_rng(42)
    base = root / 'models/UnifoLM-WLA-1.0-Base'
    stats = json.loads((base / 'dataset_statistics.json').read_text())
    dataset = MultiWheelDataset(data_path, stats, split='train')
    metadata = {'version': 1, 'task': TASK, 'dataset': str(data_path), 'rank': args.rank,
                'learning_rate': args.lr, 'accumulation': args.accumulation,
                'base': base_fingerprint(root), 'samples_sha256': dataset.fingerprint,
                'action_mask': action_mask().tolist(), 'state_mask': state_mask().tolist(),
                'frozen': ['VLM', 'robot_state_projector', 'base_action_expert'],
                'trainable': 'DiT attention LoRA only',
                'image_shape': [320, 448, 3], 'add_generation_prompt': False,
                'training_episodes': len(dataset.episodes), 'independent_validation_episodes': 0,
                'source_demonstrations': 1, 'heldout_rollouts': len(dataset.manifest['validation']),
                'dataset_kind': 'recovery_v2',
                'initial_adapter_sha256': sha256(args.initial_adapter),
                'initial_adapter_steps': json.loads(args.initial_adapter.with_suffix('.json').read_text())['steps']}
    (output / 'training_config.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print('TRAINING_SETUP', {'gpu': torch.cuda.get_device_name(0), 'frames': len(dataset.data['time_s']),
                              'windows': len(dataset), 'rank': args.rank, 'steps': args.steps,
                              'effective_batch': args.accumulation}, flush=True)
    model = baseframework.from_pretrained(str(base / 'checkpoints/model.safetensors'))
    model = model.to(device='cuda', dtype=torch.bfloat16)
    configure_observations(model, training=True)
    trainable = inject(model, args.rank)
    if not args.resume:
        from warmstart import warm_start
        warm_start(model, args.initial_adapter, root, args.rank)
    model.qwen_vl_interface.model.config.use_cache = False
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, betas=(.9, .95), weight_decay=.01, eps=1e-8)
    completed = 0
    if args.resume:
        saved = torch.load(state_path, map_location='cpu', weights_only=False)
        if any(saved['metadata'][k] != metadata[k] for k in
               ('base', 'samples_sha256', 'rank', 'learning_rate', 'accumulation', 'initial_adapter_sha256')):
            raise ValueError('Resume metadata differs from this run')
        expected = {k for k, _ in model.named_parameters() if 'lora_' in k}
        if set(saved['adapter']) != expected:
            raise ValueError('Resume adapter keys differ')
        model.load_state_dict(saved['adapter'], strict=False)
        optimizer.load_state_dict(saved['optimizer'])
        completed = saved['steps']
        rng.bit_generator.state = saved['numpy_rng']
        torch.set_rng_state(saved['torch_rng'])
        torch.cuda.set_rng_state_all(saved['cuda_rng'])
        print('RESUMED', completed, flush=True)
    print('TRAINABLE_PARAMETERS', sum(p.numel() for p in trainable), flush=True)

    def train_mode():
        # Keep state preprocessing and frozen VLM deterministic in this initial
        # single-episode memorization experiment; DiT LoRA retains its dropout.
        model.eval()
        model.action_model.train()

    validation_dataset = MultiWheelDataset(data_path, stats, split='validation')

    def fit_metrics(step):
        model.eval()
        norm = stats['UnifoLM_WBT']['action']
        scale = np.asarray(norm['scale'], np.float32)
        for split, evaluation in [('training', dataset), ('heldout', validation_dataset)]:
            torch.manual_seed(123)
            squared, ee_mm = [], []
            for index in np.linspace(0, len(evaluation)-1, 8, dtype=int):
                example = evaluation[int(index)]
                with torch.inference_mode():
                    predicted = model.predict_action(examples=[example])['normalized_actions'][0]
                error = predicted - example['action']
                squared.append(float(np.mean(error[:, action_mask()] ** 2)))
                for side in ('left', 'right'):
                    xyz = ACTION[side + '_ee'].start
                    ee_mm.append(float(np.mean(np.linalg.norm(error[:, xyz:xyz+3] * scale[xyz:xyz+3], axis=-1)) * 1000))
            metric = {'steps': step, 'split': split, 'normalized_mse': float(np.mean(squared)),
                      'mean_ee_position_error_mm': float(np.mean(ee_mm)),
                      'new_disturbance_seed': split == 'heldout', 'independent_task_demonstration': False}
            if not np.isfinite(metric['normalized_mse']) or not np.isfinite(metric['mean_ee_position_error_mm']):
                raise RuntimeError('Non-finite fit prediction')
            with (output / f'{split}_fit.jsonl').open('a') as stream:
                stream.write(json.dumps(metric) + '\n')
            print('RECOVERY_FIT', metric, flush=True)
        train_mode()


    def save(step):
        info = dict(metadata, steps=step)
        path = output / 'adapters' / f'steps_{step:06d}.safetensors'
        save_adapter(model, path, info)
        (output / 'latest.json').write_text(json.dumps({'path': str(path), 'steps': step}, indent=2))
        adapter = {name: p.detach().float().cpu().clone() for name, p in model.named_parameters() if 'lora_' in name}
        state = {'steps': step, 'metadata': metadata, 'adapter': adapter,
                 'optimizer': optimizer.state_dict(), 'numpy_rng': rng.bit_generator.state,
                 'torch_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state_all()}
        temporary = state_path.with_suffix('.tmp')
        torch.save(state, temporary)
        temporary.replace(state_path)
        print('ADAPTER_SAVED', step, path, flush=True)

    fit_metrics(completed)
    started = time.monotonic()
    train_mode()
    for step in range(completed + 1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        losses = []
        for _ in range(args.accumulation):
            example = dataset[int(rng.integers(len(dataset)))]
            with torch.autocast('cuda', dtype=torch.bfloat16):
                # The official forward exposes the same loss under two keys.
                # Backpropagate action_loss ONCE, not the sum of both aliases.
                loss = model(examples=[example])['action_loss']
            if loss.numel() != 1 or not torch.isfinite(loss):
                raise RuntimeError(f'Invalid loss at step {step}: {loss}')
            (loss / args.accumulation).backward()
            losses.append(float(loss.detach()))
        gradient_norm = torch.nn.utils.clip_grad_norm_(trainable, 1.)
        if not torch.isfinite(gradient_norm):
            raise RuntimeError(f'Non-finite gradient at step {step}')
        warmup = min(50, max(1, args.steps // 10))
        factor = min(1., step / warmup) if step <= warmup else (
            .1 + .9 * .5 * (1 + math.cos(math.pi * (step - warmup) / max(1, args.steps - warmup))))
        for group in optimizer.param_groups:
            group['lr'] = args.lr * factor
        optimizer.step()
        if step == 1 or step % 10 == 0:
            metric = {'steps': step, 'loss': float(np.mean(losses)), 'grad_norm': float(gradient_norm),
                      'lr': args.lr * factor, 'seconds': round(time.monotonic() - started, 1),
                      'peak_gpu_gib': round(torch.cuda.max_memory_allocated() / 2**30, 2)}
            with (output / 'train_metrics.jsonl').open('a') as stream:
                stream.write(json.dumps(metric) + '\n')
            print('TRAIN_STEP', metric, flush=True)
        if step % args.save_every == 0 or step == args.steps:
            fit_metrics(step)
            save(step)
    print('FINETUNE_COMPLETE', output, flush=True)


if __name__ == '__main__':
    main()
