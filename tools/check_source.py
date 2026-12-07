"""Portable source and manifest checks. Does not import Isaac Sim or WLA."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import subprocess


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--bash', help='Optional Bash executable for shell syntax checks')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    checked = 0
    for directory in [root/'tools'] + sorted(root.glob('sotr_wla_*')) + sorted(root.glob('sotr_g1_*')):
        for file in directory.rglob('*'):
            if not file.is_file() or '__pycache__' in file.parts:
                continue
            if file.suffix == '.py':
                ast.parse(file.read_text(encoding='utf-8'), filename=str(file))
                checked += 1
            elif file.suffix == '.json':
                json.loads(file.read_text(encoding='utf-8'))
            elif file.suffix == '.sh':
                if b'\r' in file.read_bytes():
                    raise ValueError('Shell script must use LF: '+str(file))
                if args.bash:
                    subprocess.run([args.bash, '-n', str(file)], check=True)
    for path in sorted(root.glob('sotr_wla_*/package_manifest.json')):
        manifest = json.loads(path.read_text(encoding='utf-8'))
        for relative, digest in manifest.get('files', {}).items():
            file = path.parent/relative
            if file.is_file():
                actual = hashlib.sha256(file.read_bytes()).hexdigest()
                if actual != digest:
                    raise ValueError('Stale code checksum: '+str(file))
            elif file.suffix.lower() not in {'.usd','.usdc','.usdz','.npz','.npy','.png','.jpg','.jpeg','.mp4'}:
                raise FileNotFoundError('Missing source file: '+str(file))
    print('SOURCE_CHECKS_OK', checked, 'Python files; JSON, LF and manifest checks passed')


if __name__ == '__main__':
    main()
