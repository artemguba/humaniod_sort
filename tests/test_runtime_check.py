import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock,patch
import numpy as np

from sotr_wla_zero_shot import runtime_check,wbt_protocol,zero_shot_contract
from tools import wbt_parity
from test_camera_rig import saved_render_report

ROOT = Path(__file__).resolve().parents[1]


@contextlib.contextmanager
def preserve_environment():
    # Clearing os.environ on Windows deletes native empty-valued variables
    # (including Git config entries). Restore only keys changed by the CLI.
    before = dict(os.environ)
    try:
        yield
    finally:
        for key in set(os.environ)-set(before):
            del os.environ[key]
        for key,value in before.items():
            if os.environ.get(key) != value:
                os.environ[key] = value


def physics_runtime(root):
    """Real code, synthetic assets and render metrics; never start Isaac Sim."""
    package = root/'sotr_wla_zero_shot'
    package.mkdir()
    manifest = json.loads((ROOT/'sotr_wla_zero_shot/package_manifest.json').read_text())
    for relative in manifest['files']:
        source = ROOT/'sotr_wla_zero_shot'/relative
        file = package/relative
        file.parent.mkdir(parents=True,exist_ok=True)
        file.write_bytes(source.read_bytes() if source.is_file() else b'synthetic asset, not loaded')
        manifest['files'][relative] = hashlib.sha256(file.read_bytes()).hexdigest()
    (package/'package_manifest.json').write_text(json.dumps(manifest))
    for relative in ['envs/sotr_humanoid/bin/python','envs/unifolm_wla/bin/python',
                     'scene_and_example_trajectory/scene.usda','sotr_wla_finetune/env.sh',
                     'models/UnifoLM-WLA-1.0-Base/checkpoints/model.safetensors',
                     'models/UnifoLM-WLA-1.0-Base/config.yaml',
                     'unifolm-wla/model_server/action_server_wbc_msgpack_unitree.py']:
        file = root/relative;file.parent.mkdir(parents=True,exist_ok=True)
        file.write_text('synthetic file, not executed')
    report = root/'logs/wla_geometry_check_test/report.json'
    report.parent.mkdir(parents=True)
    report.write_text(json.dumps(saved_render_report()))
    return report


class RuntimeCheckTests(unittest.TestCase):
    def test_existing_assets_and_saved_extrinsics_are_ready(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory);camera = physics_runtime(root)
            result = runtime_check.check_physics_runtime(root)
            self.assertTrue(result['ready'])
            self.assertEqual(Path(result['camera_render_check']),camera)
            self.assertEqual(result['camera_render_check_sha256'],hashlib.sha256(camera.read_bytes()).hexdigest())
            self.assertEqual(result['package_files_checked'],len(json.loads(
                (root/'sotr_wla_zero_shot/package_manifest.json').read_text())['files']))

    def test_reports_multiple_missing_and_changed_files_together(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory);physics_runtime(root)
            package = root/'sotr_wla_zero_shot'
            (package/'object.usda').unlink()
            (package/'trajectories/episode_0007.npz').unlink()
            (package/'run_case.py').write_text('changed')
            (root/'envs/sotr_humanoid/bin/python').unlink()
            with self.assertRaises(RuntimeError) as caught:
                runtime_check.check_physics_runtime(root)
            for name in ['object.usda','episode_0007.npz','run_case.py','envs/sotr_humanoid/bin/python']:
                self.assertIn(name,str(caught.exception))

    def test_missing_or_failed_camera_check_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory);camera = physics_runtime(root)
            report = json.loads(camera.read_text())
            report['compact_camera_regression']['passed'] = False
            camera.write_text(json.dumps(report))
            with self.assertRaisesRegex(RuntimeError,'render check'):
                runtime_check.check_physics_runtime(root)
            camera.unlink()
            with self.assertRaises(RuntimeError):runtime_check.check_physics_runtime(root)

    def test_manifest_cannot_read_outside_package(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory);physics_runtime(root)
            path = root/'sotr_wla_zero_shot/package_manifest.json'
            manifest = json.loads(path.read_text())
            manifest['files']['../outside'] = 'not a checksum'
            path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(RuntimeError,'Unsafe manifest path'):
                runtime_check.check_physics_runtime(root)

    def test_runtime_failure_is_packaged_before_dataset_or_model_loading(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory);physics_runtime(root)
            (root/'sotr_wla_zero_shot/object.usda').unlink()
            args = ['wbt_parity.py','--root',str(root),'--with-physics']
            with patch.object(sys,'argv',args),patch.object(sys,'path',sys.path.copy()), \
                 preserve_environment(),patch.dict(sys.modules,{'runtime_check':runtime_check}), \
                 patch.object(wbt_parity,'base_identity') as identity, \
                 patch.object(wbt_parity,'package') as archive,contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(wbt_parity.main(),1)
                identity.assert_not_called()
                archive.assert_called_once()
            report = json.loads(next((root/'logs').glob('wla_wbt_parity_*/report.json')).read_text())
            self.assertEqual(report['status'],'FAILED')
            self.assertEqual(report['failed_stage'],'runtime_preflight')
            self.assertFalse(report['physics_started'])
            self.assertFalse(report['shared_strictly_loaded_model'])

    def test_input_only_mode_does_not_load_weights_or_open_websocket(self):
        from test_wbt_parity import observation
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory);physics_runtime(root)
            profile = wbt_parity.PROFILES['wbt-inspire']
            info = root/'datasets/unitree_reference'/profile['data_folder']/profile['dataset'].split('/')[-1]/'meta/info.json'
            info.parent.mkdir(parents=True);info.write_text('{}')
            norm = {'state_offset':[0.]*60,'state_scale':[1.]*60}
            stats = {'UnifoLM_WBT':{'state':{'offset':norm['state_offset'],'scale':norm['state_scale']},
                                   'action':{'offset':[0.]*54,'scale':[1.]*54}}}
            (root/'models/UnifoLM-WLA-1.0-Base/dataset_statistics.json').write_text(json.dumps(stats))
            obs = observation()
            state,_ = wbt_protocol.raw_state(obs)
            sample = {'state_unnorm':state,'task':obs['instruction']}
            class Tensor:
                def __init__(self,value):self.value = value
                def detach(self):return self
                def cpu(self):return self
                def numpy(self):return self.value
            raw = {key:Tensor(obs['observation.images.'+key][...,::-1].transpose(2,0,1).astype(np.float32)/255.)
                   for key in wbt_protocol.IMAGE_KEYS}
            class RawDataset:
                def __getitem__(self,index):return raw
            class Dataset:
                _datasets = [RawDataset()]
                def __getitem__(self,index):return sample
            training = SimpleNamespace(datasets=[SimpleNamespace(image_keys=[SimpleNamespace(key=key)
                                        for key in wbt_protocol.IMAGE_KEYS])])
            config = ModuleType('unifolm_wla.dataloader.multi_source_dataset.config')
            config.load_config = lambda path:training
            loader = ModuleType('unifolm_wla.dataloader.multi_source_dataset.single_source_dataset')
            loader.create_single_source_dataset = lambda *args:Dataset()
            backend = ModuleType('wbt_server');backend.create_server = Mock(side_effect=AssertionError('Started model'))
            official = SimpleNamespace(
                _build_example_from_sample=lambda sample:wbt_protocol.prepare(obs,norm,'')['example'],
                load_model=Mock(side_effect=AssertionError('Loaded weights')))
            import_module = wbt_parity.importlib.import_module
            def reference_import(name,*args,**kwargs):
                if name == 'examples.unifolm_wla.eval_files.unitree.eval_local_episode':
                    return official
                return import_module(name,*args,**kwargs)
            modules = {config.__name__:config,loader.__name__:loader,'runtime_check':runtime_check,
                       'wbt_server':backend,'wbt_protocol':wbt_protocol,'zero_shot_contract':zero_shot_contract,
                       'msgpack_numpy':ModuleType('msgpack_numpy')}
            args = ['wbt_parity.py','--root',str(root),'--with-physics','--preflight-only']
            output = io.StringIO()
            with patch.object(sys,'argv',args),patch.object(sys,'path',sys.path.copy()), \
                 preserve_environment(),patch.dict(sys.modules,modules), \
                 patch.object(wbt_parity,'base_identity',return_value={}), \
                 patch.object(wbt_parity,'export_official_source',return_value=root/'official'), \
                 patch.object(wbt_parity,'prepare_config',return_value=root/'config.yaml'), \
                 patch.object(wbt_parity,'check_dataset',return_value={'episode_frames':24}), \
                 patch.object(wbt_parity.importlib,'import_module',side_effect=reference_import), \
                 patch.object(wbt_parity,'LocalServer') as websocket, \
                 patch.object(wbt_parity,'package') as archive,contextlib.redirect_stdout(output):
                self.assertEqual(wbt_parity.main(),0,output.getvalue())
                official.load_model.assert_not_called()
                backend.create_server.assert_not_called()
                websocket.assert_not_called()
                archive.assert_called_once()
            report = json.loads(next((root/'logs').glob('wla_wbt_parity_*/report.json')).read_text())
            self.assertEqual(report['status'],'WBT_INPUT_PREFLIGHT_PASS')
            self.assertEqual(report['input_preflight_frames'],12)
            self.assertTrue(all(item['passed'] for item in report['input_preflight']))
            self.assertFalse(report['comparison_passed'])
            self.assertFalse(report['physics_started'])
            self.assertFalse(report['shared_strictly_loaded_model'])
            with self.assertRaises(RuntimeError):zero_shot_contract.require_server_parity(root)


if __name__ == '__main__':unittest.main()
