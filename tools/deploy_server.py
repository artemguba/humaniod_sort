"""Copy committed project code into the existing server runtime, preserving data."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import tempfile

PACKAGES = {'sotr_wla_probe', 'sotr_wla_control', 'sotr_wla_finetune',
            'sotr_wla_diagnose', 'sotr_wla_recovery_v2', 'sotr_wla_zero_shot',
            'sotr_wla_geometry_check'}
EXTENSIONS = {'.py','.sh','.json','.md','.txt','.usda'}


def deploy(repo, root, relative_paths, revision, dry_run=False):
    repo, root = Path(repo).resolve(), Path(root).resolve()
    if root == repo or not (root/'scene_and_example_trajectory/scene.usda').is_file():
        raise ValueError('Target must be the existing sotr_humanoid runtime with scene.usda')
    plan = []
    for relative in relative_paths:
        rel = PurePosixPath(relative)
        if rel.is_absolute() or '..' in rel.parts or not rel.parts:
            raise ValueError('Unsafe repository path: '+relative)
        if rel.parts[0] not in PACKAGES:
            continue
        if rel.suffix not in EXTENSIONS:
            raise ValueError('Runtime data must not be deployed from Git: '+relative)
        source, target = repo.joinpath(*rel.parts), root.joinpath(*rel.parts)
        if not source.resolve().is_relative_to(repo) or not source.is_file():
            raise ValueError('Invalid source: '+relative)
        if not target.resolve().is_relative_to(root):
            raise ValueError('Target escapes runtime through a symlink: '+relative)
        if target.exists() and not target.is_file():
            raise ValueError('Expected a file: '+str(target))
        content = source.read_bytes()
        old = target.read_bytes() if target.is_file() else None
        if content != old:
            plan.append((relative, source, target, old))
    print('DEPLOY_PLAN', len(plan), 'changed files; revision', revision)
    if dry_run or not plan:
        return {'changed':len(plan), 'dry_run':dry_run}
    backup = root/'backups'/('code_deploy_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'))
    backup.mkdir(parents=True, exist_ok=False)
    record = {'revision': revision, 'files': [], 'data_directories_modified': False}
    # Back up every existing destination before replacing any file.
    for relative, source, target, old in plan:
        if old is not None:
            saved = backup.joinpath(*PurePosixPath(relative).parts)
            saved.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(target, saved)
        record['files'].append({'path':relative, 'existed':old is not None,
                                'old_sha256':hashlib.sha256(old).hexdigest() if old is not None else None,
                                'new_sha256':hashlib.sha256(source.read_bytes()).hexdigest()})
    (backup/'deployment.json').write_text(json.dumps(record,indent=2)+'\n')
    for relative, source, target, old in plan:
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=target.parent, prefix='.sotr_deploy_', delete=False) as file:
                temporary = Path(file.name)
                file.write(source.read_bytes())
            shutil.copymode(source, temporary)
            os.replace(temporary, target)
        finally:
            if temporary is not None and temporary.exists():
                temporary.unlink()
    print('CODE_DEPLOYED', len(plan), 'BACKUP', backup)
    return {'changed':len(plan), 'backup':str(backup), 'dry_run':False}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path('/mnt/data/home/guba_av/sotr_humanoid'))
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    revision = subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip()
    paths = subprocess.check_output(['git','ls-files','-z'],cwd=repo).decode('utf-8').split('\0')
    deploy(repo,args.root,[p for p in paths if p],revision,args.dry_run)


if __name__ == '__main__':
    main()
