import argparse
from pathlib import Path
import zipfile


def collect(root, run, destination=None):
    root, run = Path(root).resolve(), Path(run).resolve()
    if not run.is_relative_to(root):
        raise ValueError('Run must be inside SOTR_ROOT')
    destination = Path(destination or '/home/guba_av/IsaacLab/Archive_from_PC/sotr_wla_zero_shot_result.zip')
    destination.parent.mkdir(parents=True, exist_ok=True)
    selected = set()
    for pattern in ['*.json', '*.log', '*.txt']:
        selected.update(run.glob(pattern))
    for directory in [run / 'expert'] + sorted(run.glob('policy_*')):
        for pattern in ['*.json', '*.txt', '*.mp4', '*.log', '*_joints.npz', '*_actions.npz', 'physical_trace.npz']:
            selected.update(directory.glob(pattern))
        selected.update(directory.glob('initial_*.png'))
        selected.update(directory.glob('final_*'))
        selected.update(directory.glob('failure_*'))
        frames = sorted(directory.glob('[0-9]*_before_external.jpg'))
        if frames:
            for index in sorted({0, len(frames)//4, len(frames)//2, 3*len(frames)//4, len(frames)-1}):
                frame = frames[index]
                selected.add(frame)
                selected.update(directory.glob(frame.name.split('_')[0] + '_before_cam_*.png'))
    package = Path(__file__).resolve().parent
    selected.add(package / 'case.json')
    selected.add(package / 'package_manifest.json')
    with zipfile.ZipFile(destination, 'w', zipfile.ZIP_DEFLATED) as archive:
        for file in sorted(selected):
            if file.is_file() and file.resolve().is_relative_to(root):
                archive.write(file, file.relative_to(root).as_posix())
    print('ZERO_SHOT_ARCHIVE', destination, 'bytes=', destination.stat().st_size, flush=True)
    return destination


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path('/mnt/data/home/guba_av/sotr_humanoid'))
    parser.add_argument('--run', type=Path)
    args = parser.parse_args()
    run = args.run
    if run is None:
        import json
        run = Path(json.loads((args.root / 'logs/wla_zero_shot_latest.json').read_text())['run'])
    collect(args.root, run)
