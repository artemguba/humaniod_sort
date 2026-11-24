"""Compact expert-controller evidence plus exact teacher low-dimensional data."""
import argparse
from pathlib import Path
import zipfile

parser = argparse.ArgumentParser()
parser.add_argument('--root', type=Path, required=True)
parser.add_argument('--run', type=Path, required=True)
parser.add_argument('--output', type=Path,
                    default=Path('/home/guba_av/IsaacLab/Archive_from_PC/sotr_wla_diagnose_result.zip'))
args = parser.parse_args()
root = args.root.resolve()
run = args.run.resolve()
if not run.is_relative_to(root):
    raise ValueError('Diagnostic run must be inside the project root')
selected = set()
for pattern in ('*.log', '*.json', '*.npz'):
    selected.update(run.glob(pattern))
selected.add(root / 'logs/wla_diagnose.log')
for mode in ('joint', 'ee'):
    folder = run / mode
    if not folder.is_dir():
        continue
    for pattern in ('*.json', '*.txt', '*_state.npz', 'final_*.png'):
        selected.update(folder.glob(pattern))
    images = sorted(folder.glob('[0-9]*_external.png'))
    for image in images[::24] + images[-1:]:
        selected.add(image)
    # A few model-input views identify occlusion without archiving every RGB frame.
    for image in images[::60] + images[-1:]:
        selected.update(folder.glob(image.name.split('_')[0] + '_cam_*.png'))
for name in ('samples.npz', 'metadata.json', 'camera_placements.json'):
    selected.add(root / 'datasets/wheel_v1' / name)
selected.add(root / 'sotr_wla_diagnose/package_manifest.json')
args.output.parent.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(args.output, 'w', zipfile.ZIP_DEFLATED) as archive:
    for file in sorted(selected):
        if file.is_file() and file.resolve().is_relative_to(root):
            archive.write(file, file.relative_to(root).as_posix())
print('DIAGNOSTIC_ARCHIVE', args.output, 'bytes=', args.output.stat().st_size, flush=True)
