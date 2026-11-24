"""Extend the published Unitree server with the WBT six-finger protocol."""
import argparse
import logging
from pathlib import Path
import sys
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument('--root', type=Path, required=True)
parser.add_argument('--port', type=int, default=8600)
parser.add_argument('--instruction', default='Grasp the steering wheel with both hands.')
parser.add_argument('--adapter', type=Path, required=True)
args = parser.parse_args()
root = args.root.resolve()
sys.path.insert(0, str(root / 'unifolm-wla'))
from model_server.action_server_sotr import ActionServerWBCMsgpack
from unifolm_wla.dataloader.multi_source_dataset.action_mapping import SLICES, STATE_SLICES, STATE_DIM


class InspireServer(ActionServerWBCMsgpack):
    def __init__(self, config):
        super().__init__(config)
        from lora_utils import load_adapter
        from features import action_mask
        self.adapter_info = load_adapter(self.model, args.adapter, root)
        self.model.eval()
        self._action_mask = np.zeros(54, dtype=bool)
        for key in ('left_xyz_rotvec', 'right_xyz_rotvec', 'left_fig6d', 'right_fig6d',
                    'waist_joint', 'base_vx_vy', 'base_vw', 'height', 'base_rotvec',
                    'left_leg_joint', 'right_leg_joint'):
            self._action_mask[SLICES[key]] = True
        self._action_mask = action_mask()

    @property
    def metadata(self):
        result = dict(super().metadata)
        result['env'] = 'sotr_g1_inspire_wbt_v1'
        result['sotr_adapter'] = self.adapter_info
        result['default_unnorm_key'] = 'UnifoLM_WBT'
        result['hand_order'] = ['thumb_bend', 'thumb_rotation', 'index', 'middle', 'ring', 'pinky']
        result['hand_convention'] = 'native_inspire_1_open_0_closed'
        result['data_keys'] = [
            'observation.images.cam_left_high', 'observation.images.cam_left_wrist',
            'observation.images.cam_right_wrist', 'observation.state.left_ee_6d',
            'observation.state.right_ee_6d', 'observation.state.left_fig6d',
            'observation.state.right_fig6d', 'observation.state.lower_body',
            'observation.state.base_inertial', 'action.left_ee_rpy', 'action.right_ee_rpy',
            'action.left_fig6d', 'action.right_fig6d',
        ]
        return result

    def _resolve_unnorm_key(self, obs):
        if obs.get('unnorm_key', 'UnifoLM_WBT') != 'UnifoLM_WBT':
            raise ValueError('This endpoint requires UnifoLM_WBT statistics')
        return 'UnifoLM_WBT'

    def _build_state_unnorm(self, obs):
        state = np.zeros(STATE_DIM, dtype=np.float32)
        mask = np.zeros(STATE_DIM, dtype=bool)
        def fill(key, slot, width):
            value = np.asarray(obs[key], dtype=np.float32)
            if value.shape != (width,) or not np.isfinite(value).all():
                raise ValueError(f'Invalid {key}: expected ({width},), got {value.shape}')
            state[slot] = value
            mask[slot] = True
        fill('observation.state.left_ee_6d', STATE_SLICES['left_xyz_rot6d'], 9)
        fill('observation.state.right_ee_6d', STATE_SLICES['right_xyz_rot6d'], 9)
        fill('observation.state.left_fig6d', STATE_SLICES['left_fig6d'], 6)
        fill('observation.state.right_fig6d', STATE_SLICES['right_fig6d'], 6)
        lower = np.asarray(obs['observation.state.lower_body'], dtype=np.float32)
        if lower.shape != (15,) or not np.isfinite(lower).all():
            raise ValueError('Expected 15 finite lower-body joint positions')
        state[STATE_SLICES['left_leg_joint']] = lower[:6]
        state[STATE_SLICES['right_leg_joint']] = lower[6:12]
        state[STATE_SLICES['waist_joint']] = lower[12:15]
        mask[STATE_SLICES['left_leg_joint']] = True
        mask[STATE_SLICES['right_leg_joint']] = True
        mask[STATE_SLICES['waist_joint']] = True
        fill('observation.state.base_inertial', STATE_SLICES['base_rotvec'], 6)
        return state, mask

    def _encode_action(self, pred_norm, unnorm_key, state_unnorm):
        result = super()._encode_action(pred_norm, unnorm_key, state_unnorm)
        norm = self._norm_arrays[unnorm_key]
        unnorm = pred_norm * norm['action_scale'] + norm['action_offset']
        for side in ('left', 'right'):
            result.pop(f'action.{side}_gripper', None)
            result[f'action.{side}_fig6d'] = np.clip(
                unnorm[:, SLICES[f'{side}_fig6d']], 0, 1).astype(np.float32)[None]
        return result


logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s', force=True)
config = argparse.Namespace(
    ckpt_path=str(root / 'models/UnifoLM-WLA-1.0-Base/checkpoints/model.safetensors'),
    instruction=args.instruction, unnorm_key='UnifoLM_WBT', use_bf16=True,
    image_size=[320, 448], debug_save_dir=None,
)
InspireServer(config).run('127.0.0.1', args.port)
