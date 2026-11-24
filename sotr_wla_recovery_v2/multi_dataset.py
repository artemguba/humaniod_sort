"""Whole-rollout splits; action windows never cross an episode boundary."""
import hashlib
import json
from pathlib import Path
import numpy as np
from dataset import WheelDataset


class MultiWheelDataset:
    def __init__(self, manifest, stats, split='train'):
        manifest = Path(manifest)
        self.manifest = json.loads(manifest.read_text())
        paths = [Path(path) for path in self.manifest[split]]
        if not paths:
            raise ValueError('No episodes in ' + split)
        train = {str(Path(p).resolve()) for p in self.manifest['train']}
        validation = {str(Path(p).resolve()) for p in self.manifest['validation']}
        if train & validation:
            raise ValueError('Training and validation episodes overlap')
        self.episodes = [WheelDataset(path, stats) for path in paths]
        self.ends = np.cumsum([len(episode) for episode in self.episodes])
        self.data = {'time_s': np.concatenate([episode.data['time_s'] for episode in self.episodes])}
        h = hashlib.sha256(manifest.read_bytes())
        for path in paths:
            h.update(hashlib.sha256((path / 'samples.npz').read_bytes()).digest())
        self.fingerprint = h.hexdigest()
        self.split = split

    def __len__(self):
        return int(self.ends[-1])

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        episode = int(np.searchsorted(self.ends, index, side='right'))
        local = index - (int(self.ends[episode-1]) if episode else 0)
        return self.episodes[episode][local]
