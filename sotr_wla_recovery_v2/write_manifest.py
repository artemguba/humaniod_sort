import argparse
import json
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('--root', type=Path, required=True)
args = parser.parse_args()
folder = args.root / 'datasets/wheel_recovery_v2'
train = [args.root / 'datasets/wheel_v1'] + [folder / f'seed_{seed}' for seed in (11,22,33)]
validation = [folder / 'seed_44']
for episode in train + validation:
    if not json.loads((episode / 'metadata.json').read_text()).get('complete'):
        raise RuntimeError('Incomplete episode ' + str(episode))
manifest = {'version': 2, 'train': [str(p) for p in train],
            'validation': [str(p) for p in validation],
            'source_demonstrations': 1, 'validation_type': 'new disturbance seed on the same task/scene',
            'visual_review_pending': True}
(folder / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
print('RECOVERY_MANIFEST_READY', folder / 'manifest.json')
