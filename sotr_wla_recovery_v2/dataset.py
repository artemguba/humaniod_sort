"""Read rendered teacher samples directly as the official WLA examples contract."""
import json
from pathlib import Path
import numpy as np
from PIL import Image
from features import CAMERAS, ROLES, TASK, action_mask, state_mask, chunk_arrays
from camera_quality import valid_observation_starts


class WheelDataset:
    def __init__(self, path, stats):
        self.path = Path(path)
        self.metadata = json.loads((self.path / 'metadata.json').read_text())
        if not self.metadata.get('complete'):
            raise ValueError('Teacher capture did not finish')
        with np.load(self.path / 'samples.npz', allow_pickle=False) as data:
            self.data = {k: data[k].copy() for k in data.files}
        self.stats = stats
        n = len(self.data['time_s'])
        if n < 60:
            raise ValueError('At least 60 teacher frames are required')
        gaps = np.diff(self.data['time_s'])
        if not np.allclose(gaps, 1 / 30, atol=2e-4):
            raise ValueError('Teacher frame timestamps must be 30 Hz')
        self.frame_indices = valid_observation_starts(self.data.get('camera_black_fraction'), n)
        self.length = len(self.frame_indices)

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        index = int(self.frame_indices[index])
        images = []
        for key in CAMERAS:
            p = self.path / 'frames' / f'{index:06d}_{key}.png'
            with Image.open(p) as image:
                images.append(image.convert('RGB').copy())
        action, state = chunk_arrays(self.data, index, self.stats)
        return {'image': images, 'image_roles': list(ROLES), 'lang': TASK,
                'action': action, 'action_mask': action_mask(),
                'state': state, 'state_mask': state_mask(),
                'arm_type': 'dual_with_legs', 'robot_type': 'unitree'}


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    args = parser.parse_args()
    stats = json.loads((args.root / 'models/UnifoLM-WLA-1.0-Base/dataset_statistics.json').read_text())
    dataset = WheelDataset(args.data, stats)
    for key, value in dataset.data.items():
        if value.dtype.kind in 'fc' and not np.isfinite(value).all():
            raise ValueError('Non-finite dataset field ' + key)
    max_action = 0.
    for logical_index in range(len(dataset)):
        index = int(dataset.frame_indices[logical_index])
        action, state = chunk_arrays(dataset.data, index, stats)
        max_action = max(max_action, float(np.max(np.abs(action[:, action_mask()]))))
        for camera in CAMERAS:
            if not (args.data / 'frames' / f'{index:06d}_{camera}.png').is_file():
                raise FileNotFoundError((index, camera))
    for index in [0, len(dataset) // 2, len(dataset) - 1]:
        example = dataset[index]
        if any(image.size != (448, 320) for image in example['image']):
            raise ValueError('Wrong rendered image size')
    print(f'DATASET_READY frames={len(dataset.data["time_s"])} windows={len(dataset)} '
          f'action_dims={action_mask().sum()} state_dims={state_mask().sum()} '
          f'excluded_observation_starts={len(dataset.data["time_s"])-29-len(dataset)} '
          f'max_abs_normalized_action={max_action:.3f}', flush=True)
    if max_action > 50:
        raise ValueError('Extreme normalized action; inspect the capture before training')


if __name__ == '__main__':
    main()
