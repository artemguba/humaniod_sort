"""Refresh code checksums after editing, retaining checksums of server-only assets."""
import hashlib
import json
from pathlib import Path


def refresh(root):
    count = 0
    for path in sorted(Path(root).glob('sotr_wla_*/package_manifest.json')):
        manifest = json.loads(path.read_text(encoding='utf-8'))
        for relative in manifest.get('files', {}):
            file = path.parent / relative
            if file.is_file():
                manifest['files'][relative] = hashlib.sha256(file.read_bytes()).hexdigest()
        path.write_bytes((json.dumps(manifest, indent=2, ensure_ascii=False)+'\n').encode('utf-8'))
        count += 1
    print('MANIFESTS_UPDATED', count)


if __name__ == '__main__':
    refresh(Path(__file__).resolve().parents[1])
