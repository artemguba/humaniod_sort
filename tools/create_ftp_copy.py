"""Copy scene into an isolated runtime; share existing environments and weights."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess


def create(source, root, repo):
    source, root, repo = (Path(p).resolve() for p in (source, root, repo))
    if root == source or root.is_relative_to(source) or source.is_relative_to(root):
        raise ValueError('Source and destination must be separate directories')
    if not repo.is_relative_to(root):
        raise ValueError('Clone the FTP Git branch into destination/repo first')
    if not (source / 'scene_and_example_trajectory/scene.usda').is_file():
        raise FileNotFoundError('Original scene.usda')
    if not (source / 'envs/sotr_humanoid/bin/python').is_file():
        raise FileNotFoundError('Existing Isaac Sim environment')
    marker = root / 'ftp_project.json'
    expected = {'profile': 'g1_inspire_ftp', 'source_root': str(source),
                'shared_directories': ['envs', 'models', 'unifolm-wla'],
                'scene_is_copied': True, 'factory_camera_calibration': False,
                'factory_tcp_calibration': False}
    if marker.exists():
        old = json.loads(marker.read_text())
        if any(old.get(k) != v for k, v in expected.items()):
            raise ValueError('Destination belongs to another project')
        if not (root / 'source_scene/scene.usda').is_file():
            raise ValueError('Previously created copy is incomplete')
        print('FTP_COPY_ALREADY_EXISTS', root)
        return
    allowed = {'repo', 'source_scene', 'envs', 'models', 'unifolm-wla'}
    if root.exists() and any(p.name not in allowed for p in root.iterdir()):
        raise ValueError('Destination contains unrelated files')
    for name in ('envs', 'models', 'unifolm-wla'):
        link, target = root / name, source / name
        if not target.exists():
            continue
        if link.is_symlink():
            if link.resolve() != target.resolve():
                raise ValueError('Unexpected shared directory: ' + str(link))
        elif link.exists():
            raise ValueError('Refusing to replace: ' + str(link))
        else:
            link.symlink_to(target, target_is_directory=True)
    destination = root / 'source_scene'
    if destination.is_symlink() or (destination.exists() and any(p.is_symlink() for p in destination.rglob('*'))):
        raise ValueError('Scene copy must be independent')
    print('COPYING_SCENE', source / 'scene_and_example_trajectory', '->', destination, flush=True)
    shutil.copytree(source / 'scene_and_example_trajectory', destination,
                    dirs_exist_ok=True, symlinks=False,
                    ignore=shutil.ignore_patterns('__pycache__', '.git', '*.log'))
    expected['revision'] = subprocess.check_output(
        ['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip()
    marker.write_text(json.dumps(expected, indent=2) + '\n')
    print('FTP_COPY_CREATED', root, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source-root', type=Path, required=True)
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    create(args.source_root, args.root, Path(__file__).resolve().parents[1])
