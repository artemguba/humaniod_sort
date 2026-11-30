"""Unitree WBT server with the native observation schema and Inspire channels."""
import argparse
import json
import logging
from pathlib import Path
import sys
import numpy as np
try:
    from .wbt_protocol import IMAGE_SIZE,PROTOCOL,action_mask,prepare,input_summary
except ImportError:
    from wbt_protocol import IMAGE_SIZE,PROTOCOL,action_mask,prepare,input_summary


def create_server(config,root,model=None,comparison=False):
    """A supplied, strictly loaded reference model avoids loading weights twice."""
    import torch
    from model_server.action_server_wbc_msgpack_unitree import ActionServerWBCMsgpack
    from unifolm_wla.model.framework.base_framework import baseframework
    from unifolm_wla.dataloader.multi_source_dataset.action_mapping import SLICES
    try:
        from .zero_shot_contract import model_identity
    except ImportError:
        from zero_shot_contract import model_identity

    class InspireServer(ActionServerWBCMsgpack):
        def __init__(self):
            self.args = config
            self.instruction = config.instruction
            self.model = model if model is not None else baseframework.from_pretrained(config.ckpt_path)
            self.model = self.model.to(torch.bfloat16).to('cuda').eval()
            self.model.requires_grad_(False)
            self.model.config.datasets.vla_data.obs_image_size = None
            self._norm_stats_all = self.model.norm_stats
            self._norm_arrays = {key:{field+'_'+parameter:np.asarray(stats[field][parameter],dtype=np.float32)
                for field in ('action','state') for parameter in ('offset','scale')}
                for key,stats in self._norm_stats_all.items()}
            self._default_unnorm_key = 'UnifoLM_WBT'
            self._action_chunk_size = int(self.model.config.framework.action_model.action_horizon)
            self._action_mask = action_mask()
            self._image_size = IMAGE_SIZE
            self.identity = model_identity(self.model,root)
            print('BASE_MODEL_NO_LORA',self.identity,flush=True)

        @property
        def metadata(self):
            result = dict(super().metadata)
            result.update(env='sotr_zero_shot_inspire_v2',sotr_zero_shot=self.identity,
                          protocol=PROTOCOL,comparison_enabled=comparison,
                          default_unnorm_key='UnifoLM_WBT',
                          hand_order=['thumb_bend','thumb_rotation','index','middle','ring','pinky'],
                          hand_convention='native_inspire_1_open_0_closed')
            result['data_keys'] = [
                'observation.images.cam_left_high','observation.images.cam_left_wrist',
                'observation.images.cam_right_wrist','observation.state.left_ee_6d',
                'observation.state.right_ee_6d','observation.state.left_fig6d',
                'observation.state.right_fig6d','observation.state.lower_body',
                'observation.state.base_inertial','action.left_ee_rpy','action.right_ee_rpy',
                'action.left_fig6d','action.right_fig6d','action.lower_body']
            return result

        def _build_example(self,obs):
            if obs.get('unnorm_key','UnifoLM_WBT') != 'UnifoLM_WBT':
                raise ValueError('This endpoint requires UnifoLM_WBT statistics')
            return prepare(obs,self._norm_arrays['UnifoLM_WBT'],self.instruction)

        def _encode_action(self,pred_norm,unnorm_key,state_unnorm):
            result = super()._encode_action(pred_norm,unnorm_key,state_unnorm)
            norm = self._norm_arrays[unnorm_key]
            unnorm = pred_norm*norm['action_scale']+norm['action_offset']
            for side in ('left','right'):
                result.pop('action.'+side+'_gripper',None)
                result['action.'+side+'_fig6d'] = np.clip(
                    unnorm[:,SLICES[side+'_fig6d']],0,1).astype(np.float32)[None]
            return result

        def get_action(self,obs):
            prepared = self._build_example(obs)
            pred = np.asarray(self.model.predict_action([prepared['example']])['normalized_actions'][0])
            if pred.shape != (self._action_chunk_size,54) or not np.isfinite(pred).all():
                raise ValueError('Invalid normalized WLA output')
            result = self._encode_action(pred,'UnifoLM_WBT',prepared['state_unnorm'])
            if obs.get('_sotr_debug'):
                if not comparison:
                    raise ValueError('Comparison diagnostics are disabled')
                result['_sotr_debug'] = {'normalized_actions':pred,
                    'prepared':input_summary(prepared['example'])}
            return result

    return InspireServer()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--port',type=int,default=8610)
    parser.add_argument('--instruction',default=json.loads(Path(__file__).with_name('case.json').read_text())['instruction'])
    args = parser.parse_args()
    root = args.root.resolve()
    sys.path.insert(0,str(root/'unifolm-wla'))
    logging.basicConfig(level=logging.INFO,format='%(asctime)s [%(levelname)s] %(message)s',force=True)
    config = argparse.Namespace(ckpt_path=str(root/'models/UnifoLM-WLA-1.0-Base/checkpoints/model.safetensors'),
        instruction=args.instruction,unnorm_key='UnifoLM_WBT',use_bf16=True,image_size=list(IMAGE_SIZE),debug_save_dir=None)
    create_server(config,root).run('127.0.0.1',args.port)


if __name__=='__main__':
    main()
