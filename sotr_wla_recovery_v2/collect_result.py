import argparse
import json
from pathlib import Path
import zipfile

parser = argparse.ArgumentParser()
parser.add_argument('--root', type=Path, default=Path('/mnt/data/home/guba_av/sotr_humanoid'))
parser.add_argument('--preview-only', action='store_true')
parser.add_argument('--output', type=Path)
args = parser.parse_args()
root = args.root.resolve()
selected = set()
selected.add(root / 'logs/recovery_data.log')
data = root / 'datasets/wheel_recovery_v2'
selected.add(data / 'manifest.json')
selected.add(root / 'sotr_wla_recovery_v2/package_manifest.json')
for episode in sorted(data.glob('seed_*')):
    for name in ('samples.npz','metadata.json','camera_placements.json','capture.log','capture_error.txt','camera_occlusions.json'):
        selected.add(episode / name)
    external = sorted((episode / 'frames').glob('*_external.png'))
    if external:
        for i in sorted({0, len(external)//2, len(external)-1}):
            selected.add(external[i])
        selected.update(external[-4:])
    sensor = sorted((episode / 'frames').glob('*_cam_left_high.png'))
    if sensor:
        for i in sorted({0,len(sensor)//2,len(sensor)-1}):
            selected.update((episode / 'frames').glob(sensor[i].name.split('_')[0] + '_cam_*.png'))
    occlusions = episode / 'camera_occlusions.json'
    if occlusions.exists():
        events = json.loads(occlusions.read_text())
        if events:
            for i in sorted({0, len(events)//2, len(events)-1}):
                frame = events[i]['frame']
                selected.update((episode / 'frames').glob(f'{frame:06d}_cam_*.png'))
                selected.add(episode / 'frames' / f'{frame//30*30:06d}_external.png')
if not args.preview_only:
    run = root / 'runs/wheel_lora_v2'
    selected.update(run.glob('*.json'))
    selected.update(run.glob('*.jsonl'))
    selected.update((run / 'adapters').glob('*.json'))
    for name in ('recovery_data.log','recovery_train.log','recovery_server.log','recovery_eval.log'):
        selected.add(root / 'logs' / name)
    control = root / 'logs/wla_recovery_control'
    for pattern in ('*.json','*.txt','*_joints.npz','*_actions.npz','*_request.log','final_*.png','failure_*.png'):
        selected.update(control.glob(pattern))
    frames = sorted(control.glob('[0-9]*_before_external.png'))
    for image in frames[::30] + frames[-1:]:
        selected.add(image)
        selected.update(control.glob(image.name.split('_')[0] + '_before_cam_*.png'))
output = args.output or Path('/home/guba_av/IsaacLab/Archive_from_PC') / (
    'sotr_wla_recovery_preview.zip' if args.preview_only else 'sotr_wla_recovery_result.zip')
output.parent.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(output,'w',zipfile.ZIP_DEFLATED) as archive:
    for file in sorted(selected):
        if file.is_file() and file.resolve().is_relative_to(root):
            archive.write(file,file.relative_to(root).as_posix())
print('RECOVERY_ARCHIVE',output,'bytes=',output.stat().st_size,flush=True)
