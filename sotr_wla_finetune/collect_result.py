"""Collect compact diagnostics, excluding model weights and the full image dataset."""
import argparse
from pathlib import Path
import zipfile

parser = argparse.ArgumentParser()
parser.add_argument('--root', type=Path, default=Path('/mnt/data/home/guba_av/sotr_humanoid'))
parser.add_argument('--output', type=Path,
                    default=Path('/home/guba_av/IsaacLab/Archive_from_PC/sotr_wla_finetune_result.zip'))
args = parser.parse_args()
root = args.root.resolve()
selected = set()
for name in ('wheel_prepare.log', 'wheel_train.log', 'wheel_tuned_server.log', 'wheel_eval.log'):
    selected.add(root / 'logs' / name)
run = root / 'runs/wheel_lora_v1'
for name in ('training_config.json', 'train_metrics.jsonl', 'training_fit.jsonl', 'latest.json'):
    selected.add(run / name)
if (run / 'adapters').is_dir():
    selected.update((run / 'adapters').glob('*.json'))
data = root / 'datasets/wheel_v1'
for name in ('metadata.json', 'camera_placements.json'):
    selected.add(data / name)
frames = sorted((data / 'frames').glob('*_cam_left_high.png'))
if frames:
    for index in sorted({0, len(frames)//2, len(frames)-1}):
        tag = frames[index].name.split('_')[0]
        selected.update((data / 'frames').glob(tag + '_*.png'))
control = root / 'logs/wla_finetuned_control'
if control.is_dir():
    for pattern in ('*.json', '*_joints.npz', '*_actions.npz', '*_request.log', 'final_*.png'):
        selected.update(control.glob(pattern))
    images = sorted(control.glob('*_before_cam_left_high.png'))
    for image in images[::30] + images[-1:]:
        selected.update(control.glob(image.name.split('_')[0] + '_before_*.png'))
args.output.parent.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(args.output, 'w', zipfile.ZIP_DEFLATED) as archive:
    for path in sorted(selected):
        if path.is_file() and path.resolve().is_relative_to(root):
            archive.write(path, path.relative_to(root).as_posix())
print('RESULT_ARCHIVE', args.output, 'bytes=', args.output.stat().st_size)
