import ast
import importlib.util
import json
import logging
import os
from pathlib import Path
import shutil
import sys
import tempfile
import traceback
from types import ModuleType, SimpleNamespace
import typing
import unittest
from unittest.mock import patch
import numpy as np

from sotr_wla_zero_shot import wbt_protocol as protocol
from sotr_wla_zero_shot.zero_shot_contract import comparison_signature,require_server_parity,check_endpoint
from tools.wbt_parity import LocalServer,compare_inputs,observations,output_errors

ROOT=Path(__file__).resolve().parents[1]
REFERENCE=json.loads((ROOT/'tests/fixtures/wbt_reference_contract.json').read_text())
VENDOR=Path(os.environ.get('UNITREE_TEST_SOURCE',str(ROOT/'work/unitree_reference_sources/full/unifolm-wla-0a1aa87be8f775c7883fcd27216e3666ac18a8c5')))


def observation():
    obs={'observation.state.left_ee_6d':np.array([.3,.15,.4,1,0,0,0,1,0],np.float32),
         'observation.state.right_ee_6d':np.array([.4,-.2,.3,0,1,0,-1,0,0],np.float32),
         'observation.state.left_fig6d':np.linspace(.1,.6,6,dtype=np.float32),
         'observation.state.right_fig6d':np.linspace(.6,.1,6,dtype=np.float32),
         'observation.state.lower_body':np.arange(15,dtype=np.float32)/20,
         'observation.state.base_inertial':np.array([0,0,-1,.1,.2,.3],np.float32),
         'instruction':'same recorded task','unnorm_key':'UnifoLM_WBT'}
    for key in protocol.IMAGE_KEYS:
        frame=np.zeros((*protocol.IMAGE_SIZE,3),np.uint8);frame[...,0]=13;frame[...,2]=211
        obs['observation.images.'+key]=frame
    return obs


def runtime(root):
    package=root/'sotr_wla_zero_shot';package.mkdir()
    for name in ['wbt_server.py','wbt_protocol.py','zero_shot_contract.py','run_server.sh','request_actions.py','math_utils.py']:
        shutil.copyfile(ROOT/'sotr_wla_zero_shot'/name,package/name)
    base=root/'models/UnifoLM-WLA-1.0-Base';(base/'checkpoints').mkdir(parents=True)
    (base/'checkpoints/model.safetensors').write_bytes(b'test placeholder, never loaded')
    (base/'config.yaml').write_text('test: true\n')
    (base/'dataset_statistics.json').write_text('{}')


class ProtocolTests(unittest.TestCase):
    def test_mask_and_state_layout_match_recorded_native_fixture(self):
        obs=observation();state,mask=protocol.raw_state(obs)
        np.testing.assert_array_equal(protocol.action_mask(),REFERENCE['action_mask'])
        np.testing.assert_array_equal(mask,REFERENCE['state_mask'])
        np.testing.assert_array_equal(state[48:54],obs['observation.state.lower_body'][:6])
        np.testing.assert_array_equal(state[54:60],obs['observation.state.lower_body'][6:12])
        np.testing.assert_array_equal(state[32:35],obs['observation.state.lower_body'][12:15])
        for side,slot in [('left',slice(10,16)),('right',slice(26,32))]:
            np.testing.assert_array_equal(state[slot],obs['observation.state.'+side+'_fig6d'])

    def test_normalization_and_bgr_decode_do_not_send_future_actions(self):
        obs=observation();obs['action.left_fig6d']=np.full((30,6),999.)
        offset=np.linspace(-.2,.2,60,dtype=np.float32);scale=np.linspace(.3,1.3,60,dtype=np.float32)
        prepared=protocol.prepare(obs,{'state_offset':offset,'state_scale':scale},'fallback')
        raw,mask=protocol.raw_state(obs)
        expected=(raw-offset)/scale;expected[~mask]=0
        np.testing.assert_array_equal(prepared['example']['state'],expected)
        self.assertNotIn('action',prepared['example'])
        self.assertNotIn('action.left_fig6d',prepared['example'])
        np.testing.assert_array_equal(np.asarray(prepared['example']['image'][0])[0,0],[211,0,13])
        self.assertEqual(prepared['example']['image_roles'],REFERENCE['image_roles'])

    def test_invalid_state_rejected(self):
        for value in [np.zeros(5),np.full(6,np.nan)]:
            obs=observation();obs['observation.state.left_fig6d']=value
            with self.assertRaises(ValueError):protocol.raw_state(obs)

    def test_transport_extracts_only_current_observations(self):
        obs=observation();state,_=protocol.raw_state(obs)
        class Tensor:
            def detach(self):return self
            def cpu(self):return self
            def numpy(self):return np.array([[[1.]],[[.5]],[[0.]]],np.float32)
        sample={'state_unnorm':state,'task':'task','action':np.ones((30,54))}
        result=observations(sample,{'a':Tensor(),'b':Tensor(),'c':Tensor()},['a','b','c'])
        self.assertFalse(any(key.startswith('action.') or key=='action' for key in result))
        np.testing.assert_array_equal(result['observation.images.cam_left_high'][0,0],[0,128,255])
        np.testing.assert_array_equal(result['observation.state.lower_body'],obs['observation.state.lower_body'])

    @unittest.skipUnless(importlib.util.find_spec('torch') and importlib.util.find_spec('torchvision')
                         and (VENDOR/'unifolm_wla').is_dir(),'Optional CPU Torch image parity test')
    def test_resize_matches_vendor_image_processing(self):
        import torch
        import torchvision.transforms.functional as TF
        path=VENDOR/'unifolm_wla/dataloader/multi_source_dataset/single_source_dataset.py'
        tree=ast.parse(path.read_text())
        cls=next(node for node in tree.body if isinstance(node,ast.ClassDef) and node.name=='SingleSourceDataset')
        fn=next(node for node in cls.body if isinstance(node,ast.FunctionDef) and node.name=='_process_images')
        namespace={'torch':torch,'TF':TF}
        exec(compile(ast.Module(body=[fn],type_ignores=[]),str(path),'exec'),namespace)
        owner=SimpleNamespace(image_size=list(protocol.IMAGE_SIZE),_image_shapes={'head_left':(3,336,448)},
                              config=SimpleNamespace(image_keys=[SimpleNamespace(role='head_left',key='rgb')]))
        rgb=np.random.default_rng(9).integers(0,256,(480,640,3),dtype=np.uint8)
        for contiguous in [False,True]:
            raw=torch.from_numpy(rgb).permute(2,0,1)
            if contiguous:raw=raw.contiguous()
            native,_=namespace['_process_images'](owner,{'rgb':raw.to(torch.float32)/255.})
            expected=np.asarray(TF.to_pil_image(native['head_left']))
            actual=np.asarray(protocol.decode_bgr(np.ascontiguousarray(rgb[...,::-1])))
            np.testing.assert_array_equal(actual,expected)

    def test_physics_gate_rejects_missing_failed_or_stale_comparison(self):
        with tempfile.TemporaryDirectory(prefix='sotr_parity_') as directory:
            root=Path(directory);runtime(root)
            with self.assertRaises(RuntimeError):require_server_parity(root)
            folder=root/'logs/wla_wbt_parity_test';folder.mkdir(parents=True)
            report={'comparison_passed':True,'signature':comparison_signature(root),'websocket_tested':True,
                    'samples':[{'passed':True} for _ in range(12)]}
            path=folder/'report.json';path.write_text(json.dumps(report))
            self.assertEqual(require_server_parity(root),path)
            report['samples'][5]['passed']=False;path.write_text(json.dumps(report))
            with self.assertRaises(RuntimeError):require_server_parity(root)
            report['samples'][5]['passed']=True;path.write_text(json.dumps(report))
            (root/'sotr_wla_zero_shot/wbt_protocol.py').write_text('changed')
            with self.assertRaises(RuntimeError):require_server_parity(root)


def vendor_namespace():
    """Use actual pinned vendor functions without importing or loading its model."""
    from scipy.spatial.transform import Rotation
    import websockets
    namespace={'np':np,'Rotation':Rotation,'logging':logging,'websockets':websockets,'traceback':traceback,
               'Dict':typing.Dict,'List':typing.List,'Tuple':typing.Tuple,'Optional':typing.Optional,'Any':typing.Any}
    def selected(relative,names,assignments=False):
        tree=ast.parse((VENDOR/relative).read_text(encoding='utf-8'))
        nodes=[node for node in tree.body if
            (isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef)) and node.name in names)
            or (assignments and isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name)
                and node.targets[0].id in names)]
        exec(compile(ast.Module(body=nodes,type_ignores=[]),relative,'exec'),namespace)
    prefix='unifolm_wla/dataloader/multi_source_dataset/'
    selected(prefix+'action_mapping.py',['SLICES','STATE_SLICES','STATE_DIM'],True)
    selected(prefix+'se3_utils.py',['pose_to_se3','rotvec_to_matrix','matrix_to_rot6d'])
    selected('model_server/unifolm_wla_action_adapter.py',['_rot6d_to_matrix','_compose_ee9'])
    selected('examples/unifolm_wla/eval_files/unitree/eval_local_episode.py',
             ['rot6d_to_matrix','relative_to_absolute_ee','unnormalize'])
    path=VENDOR/'model_server/tools/msgpack_numpy.py'
    spec=importlib.util.spec_from_file_location('unitree_test_msgpack',path)
    codec=importlib.util.module_from_spec(spec);spec.loader.exec_module(codec)
    namespace['msgpack_numpy']=codec
    selected('model_server/action_server_wbc_msgpack_unitree.py',
             ['_compose_ee_to_xyz_rpy','_DATA_KEYS'],True)
    tree=ast.parse((VENDOR/'model_server/action_server_wbc_msgpack_unitree.py').read_text())
    node=next(item for item in tree.body if isinstance(item,ast.ClassDef) and item.name=='ActionServerWBCMsgpack')
    node.body=[item for item in node.body if isinstance(item,(ast.FunctionDef,ast.AsyncFunctionDef))
               and item.name in ['metadata','_handler','_encode_action']]
    exec(compile(ast.Module(body=[node],type_ignores=[]),'vendor_server.py','exec'),namespace)
    return namespace,codec


@unittest.skipUnless((VENDOR/'model_server/action_server_wbc_msgpack_unitree.py').is_file(),
                     'Set UNITREE_TEST_SOURCE to the pinned Unitree checkout')
class WebsocketTests(unittest.TestCase):
    def test_real_transport_and_vendor_pose_decoder_with_stub_model(self):
        from websockets.sync.client import connect
        from sotr_wla_zero_shot.wbt_server import create_server
        namespace,codec=vendor_namespace()
        stats={'action':{'offset':np.linspace(-.2,.2,54).tolist(),'scale':np.linspace(.1,.8,54).tolist()},
               'state':{'offset':[0.]*60,'scale':[1.]*60}}
        predicted=np.linspace(-2,2,30*54,dtype=np.float32).reshape(30,54)
        class Model:
            config=SimpleNamespace(datasets=SimpleNamespace(vla_data=SimpleNamespace()),
                framework=SimpleNamespace(action_model=SimpleNamespace(action_horizon=30)))
            norm_stats={'UnifoLM_WBT':stats}
            def to(self,*a):return self
            def eval(self):return self
            def requires_grad_(self,*a):return self
            def named_parameters(self):return [('base.weight',None)]
            def predict_action(self,examples):
                self.last_input=examples[0]
                return {'normalized_actions':predicted[None].copy()}
        fake_torch=ModuleType('torch');fake_torch.bfloat16='stub dtype';fake_torch.Tensor=type('Tensor',(),{})
        backend=ModuleType('model_server.action_server_wbc_msgpack_unitree')
        backend.ActionServerWBCMsgpack=namespace['ActionServerWBCMsgpack']
        base=ModuleType('unifolm_wla.model.framework.base_framework')
        base.baseframework=SimpleNamespace(from_pretrained=lambda *a:(_ for _ in ()).throw(AssertionError('Reloaded model')))
        mapping=ModuleType('unifolm_wla.dataloader.multi_source_dataset.action_mapping');mapping.SLICES=namespace['SLICES']
        modules={'torch':fake_torch,backend.__name__:backend,base.__name__:base,mapping.__name__:mapping}
        with tempfile.TemporaryDirectory(prefix='sotr_parity_ws_') as directory,patch.dict(sys.modules,modules):
            root=Path(directory);runtime(root)
            model=Model()
            server=create_server(SimpleNamespace(instruction='fallback',ckpt_path='unused'),root,model,True)
            active=LocalServer(server,0);active.start()
            try:
                obs=observation();obs['_sotr_debug']=True
                with connect(f'ws://127.0.0.1:{active.port}',max_size=128*1024*1024,ping_interval=None) as ws:
                    metadata=codec.unpackb(ws.recv(timeout=10));check_endpoint(metadata,root)
                    ws.send(codec.packb({'type':'get_action','obs':obs}))
                    reply=ws.recv(timeout=10)
                    if isinstance(reply,str):self.fail(reply)
                    result=codec.unpackb(reply)
                debug=result.pop('_sotr_debug')
                np.testing.assert_array_equal(debug['normalized_actions'],predicted)
                expected=protocol.prepare(obs,server._norm_arrays['UnifoLM_WBT'],'fallback')['example']
                comparison=compare_inputs(protocol.input_summary(expected),debug['prepared'])
                self.assertTrue(comparison['passed'],comparison)
                self.assertEqual(comparison['state_max_abs_error'],0.)
                self.assertNotIn('action',model.last_input)
                state,_=protocol.raw_state(obs)
                norm=server._norm_arrays['UnifoLM_WBT']
                official=SimpleNamespace(**{key:namespace[key] for key in ['unnormalize','relative_to_absolute_ee']})
                errors=output_errors(predicted,result,state,official,norm)
                self.assertLess(max(errors.values()),2e-5,errors)
            finally:
                active.close()
