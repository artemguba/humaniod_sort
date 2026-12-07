"""Download pinned URDF dependencies with SHA-256 verification."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import time
import urllib.request


def safe_target(root, relative):
    path = PurePosixPath(relative)
    if path.is_absolute() or '..' in path.parts or '\\' in relative:
        raise ValueError('Unsafe asset path')
    target = root.joinpath(*path.parts)
    if not target.resolve().is_relative_to(root.resolve()):
        raise ValueError('Asset escapes destination')
    return target


def fetch(root, verify_only=False):
    package = Path(__file__).resolve().parent
    manifest = json.loads((package / 'source_manifest.json').read_text())
    destination = Path(root) / 'assets/unitree_g1_ftp/source'
    destination.mkdir(parents=True, exist_ok=True)
    base = 'https://raw.githubusercontent.com/unitreerobotics/unitree_ros/' + manifest['revision'] + '/'

    def one(item):
        relative, spec = item
        target = safe_target(destination, relative)
        def valid(data):
            return len(data) == spec['bytes'] and hashlib.sha256(data).hexdigest() == spec['sha256']
        if target.is_file() and valid(target.read_bytes()):
            return
        if verify_only:
            raise ValueError('Missing or changed asset: ' + relative)
        bundled = package / 'vendor' / relative
        data = bundled.read_bytes() if bundled.is_file() else None
        for attempt in range(3):
            try:
                if data is None:
                    with urllib.request.urlopen(base + spec['upstream_path'], timeout=90) as response:
                        data = response.read()
                if not valid(data):
                    raise ValueError('Checksum mismatch: ' + relative)
                target.parent.mkdir(parents=True, exist_ok=True)
                temporary = target.with_name(target.name + '.part')
                temporary.write_bytes(data)
                os.replace(temporary, target)
                return
            except Exception:
                data = None
                if attempt == 2:
                    raise
                time.sleep(1 + attempt)
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(one, manifest['files'].items()))
    urdf = destination / 'g1_description' / manifest['urdf_name']
    print('FTP_ASSETS_VERIFIED', len(manifest['files']), manifest['revision'], flush=True)
    return urdf


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    fetch(args.root, args.verify_only)
