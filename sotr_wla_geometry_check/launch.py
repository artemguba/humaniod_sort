import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--run', type=Path)
    parser.add_argument('--gpu', type=int, default=1)
    parser.add_argument('--gui', action='store_true')
    parser.add_argument('--compare-compact', action='store_true')
    args = parser.parse_args()
    root = args.root.resolve()
    package = Path(__file__).resolve().parent
    output = root / 'logs' / ('wla_geometry_check_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    output.mkdir(parents=True, exist_ok=False)
    child = None
    code = 1
    try:
        manifest = json.loads((package / 'package_manifest.json').read_text())
        for relative, digest in manifest['files'].items():
            if hashlib.sha256((package / relative).read_bytes()).hexdigest() != digest:
                raise RuntimeError('Package differs: ' + relative)
        candidates = [args.run] if args.run else sorted((root / 'logs').glob('wla_zero_shot_wood_*'), reverse=True)
        source = next((Path(p).resolve() for p in candidates if p and
                       (Path(p) / 'policy_01/000_joints.npz').is_file() and
                       (Path(p) / 'policy_01/camera_placements.json').is_file() and
                       (Path(p) / 'policy_01/physical_trace.npz').is_file() and
                       (Path(p) / 'expert/result.json').is_file() and
                       (Path(p) / 'expert/physical_trace.npz').is_file()), None)
        if source is None:
            raise FileNotFoundError('No recorded zero-shot run with camera placement and joint states')
        if not source.is_relative_to(root):
            raise ValueError('Source must be inside SOTR_ROOT')
        (output / 'source.json').write_text(json.dumps({'source_run': str(source), 'gpu': args.gpu,
                                                      'model_loaded': False, 'training': False}, indent=2))
        (root / 'logs/wla_geometry_check_latest.json').write_text(json.dumps({'run': str(output)}, indent=2))
        env = os.environ.copy()
        for name in ['PYTHONPATH','LD_LIBRARY_PATH','CUDA_VISIBLE_DEVICES']:
            env.pop(name, None)
        command = [str(root / 'envs/sotr_humanoid/bin/python'), '-u', str(package / 'frame_check.py'),
                   '--root', str(root), '--source', str(source), '--output', str(output), '--gpu', str(args.gpu)]
        if args.gui:
            command.append('--gui')
        if args.compare_compact:
            command.append('--compare-compact')
        print('GEOMETRY_CHECK_SOURCE', source, flush=True)
        with (output / 'check.log').open('w') as log:
            child = subprocess.Popen(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                     text=True, errors='replace')
            for line in child.stdout:
                print(line, end='', flush=True)
                log.write(line)
            code = child.wait()
        if code == 0 and not (output / 'report.json').is_file():
            raise RuntimeError('Diagnostic process exited without a report')
    except BaseException:
        import traceback
        error = traceback.format_exc()
        (output / 'launch_error.txt').write_text(error)
        print(error, flush=True)
        code = 1
    finally:
        if child is not None and child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
        archive = Path('/home/guba_av/IsaacLab/Archive_from_PC/sotr_wla_geometry_check_result.zip')
        archive.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as z:
            for file in sorted(output.rglob('*')):
                if file.is_file():
                    z.write(file, file.relative_to(root).as_posix())
            z.write(package / 'package_manifest.json', 'sotr_wla_geometry_check/package_manifest.json')
        print('GEOMETRY_ARCHIVE', archive, 'bytes=', archive.stat().st_size, flush=True)
    return code


if __name__ == '__main__':
    raise SystemExit(main())
