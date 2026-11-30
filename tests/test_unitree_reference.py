import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

from tools.unitree_reference import (base_identity, collect, export_official_source,
                                    finger_channel_names, prepare_config)
from tools.unitree_reference_observer import ActionRecorder, hand_metrics, observed_unnormalize
from tools import unitree_reference_observer
import numpy as np


class UnitreeReferenceTests(unittest.TestCase):
    def test_finger_metadata_accepts_json_and_lerobot_shapes(self):
        names=['thumb_oc','thumb_lat','index','middle','ring','little']
        for shape in ([6],(6,)):
            with self.subTest(shape=shape):
                features={'action.'+side+'_fig6d':{'shape':shape,'names':names.copy()}
                          for side in ('left','right')}
                result=finger_channel_names(features)
                self.assertEqual(result,{'left':names,'right':names})
                self.assertIsNot(result['left'],features['action.left_fig6d']['names'])

    def test_invalid_finger_width_or_names_still_rejected(self):
        for shape,names in [((5,),['a']*6),((2,3),['a']*6),((6,),['a']*5),((6,),None)]:
            with self.subTest(shape=shape,names=names):
                features={'action.'+side+'_fig6d':{'shape':shape,'names':names}
                          for side in ('left','right')}
                with self.assertRaises(ValueError):finger_channel_names(features)

    def test_clean_export_ignores_local_changes_and_custom_server(self):
        with tempfile.TemporaryDirectory(prefix='sotr_reference_') as directory:
            root=Path(directory);repo=root/'repo';repo.mkdir();output=root/'run';output.mkdir()
            def git(*args):
                return subprocess.check_output(['git','-C',str(repo),*args],stderr=subprocess.STDOUT,text=True).strip()
            git('init')
            (repo/'evaluate.py').write_text('official original\n')
            git('add','evaluate.py')
            git('-c','user.name=Test','-c','user.email=test@example.invalid','commit','-m','fixture')
            revision=git('rev-parse','HEAD')
            (repo/'evaluate.py').write_text('local modification\n')
            (repo/'custom_server.py').write_text('custom adapter\n')
            with patch('tools.unitree_reference.UNITREE_REVISION',revision):
                target=export_official_source(repo,output)
            self.assertEqual((target/'evaluate.py').read_text(),'official original\n')
            self.assertFalse((target/'custom_server.py').exists())
            self.assertEqual((repo/'evaluate.py').read_text(),'local modification\n')

    def test_config_preserves_camera_order_and_official_processing(self):
        import yaml
        with tempfile.TemporaryDirectory(prefix='sotr_reference_') as directory:
            root=Path(directory)
            config=root/'unifolm_wla/dataloader/multi_source_dataset/configs/unitree.yaml'
            config.parent.mkdir(parents=True)
            dex1={'name':'UnifoLM_G1_Dex1_Dataset','data_path':'UnifoLM_G1_Dex1_Dataset/',
                  'image_keys':[{'key':key,'role':role} for key,role in [
                      ('observation.images.head_stereo_left','head_left'),
                      ('observation.images.wrist_left','cam_wrist_left'),
                      ('observation.images.wrist_right','cam_wrist_right')]],
                  'precollected_stats_path':'relative/stats','action_keys':{'left_gripper':'action.left_gripper'}}
            original={'image_size':[336,448],'chunk_size':30,'target_fps':30,
                      'norm_type':'minmax_q','datasets':[dex1,{'name':'UnifoLM_WBT_Dataset'}]}
            config.write_text(yaml.safe_dump(original))
            result=prepare_config(root,root/'data',root/'cache',root)
            raw=yaml.safe_load(result.read_text())
            self.assertEqual(len(raw['datasets']),1)
            for key in ['image_size','chunk_size','target_fps','norm_type']:
                self.assertEqual(raw[key],original[key])
            for key in ['image_keys','action_keys','name','data_path']:
                self.assertEqual(raw['datasets'][0][key],dex1[key])
            self.assertEqual(yaml.safe_load(config.read_text()),original)

    def test_base_inspection_rejects_adapter_without_loading_model(self):
        with tempfile.TemporaryDirectory(prefix='sotr_reference_') as directory:
            base=Path(directory);(base/'checkpoints').mkdir();(base/'tokenizer').mkdir()
            (base/'tokenizer/config.json').write_text('{}')
            (base/'config.yaml').write_text('trainer: {}\n')
            (base/'dataset_statistics.json').write_text(json.dumps({'UnifoLM_G1_Dex1':{}}))
            checkpoint=base/'checkpoints/model.safetensors'
            def weights(name):
                header=json.dumps({name:{'dtype':'F32','shape':[1],'data_offsets':[0,4]}}).encode()
                checkpoint.write_bytes(struct.pack('<Q',len(header))+header+struct.pack('<f',0.))
            weights('model.weight')
            before=checkpoint.read_bytes()
            identity=base_identity(base)
            self.assertFalse(identity['lora_used'])
            self.assertEqual(identity['tensor_count'],1)
            self.assertEqual(checkpoint.read_bytes(),before)
            weights('model.lora_A.weight')
            with self.assertRaises(ValueError):base_identity(base)
            weights('model.weight')
            (base/'config.yaml').write_text('trainer:\n  lora:\n    enabled: true\n')
            with self.assertRaises(ValueError):base_identity(base)

    def test_wbt_config_keeps_finger_and_base_fields(self):
        import yaml
        with tempfile.TemporaryDirectory(prefix='sotr_reference_') as directory:
            root=Path(directory)
            config=root/'unifolm_wla/dataloader/multi_source_dataset/configs/unitree.yaml'
            config.parent.mkdir(parents=True)
            wbt={'name':'UnifoLM_WBT_Dataset','data_path':'UnifoLM_WBT_Dataset/',
                 'action_keys':{'left_fig6d':'action.left_fig6d','right_fig6d':'action.right_fig6d',
                                'base_pose':'action.action_base_pose'},
                 'state_keys':{'left_fig6d':'observation.state.left_fig6d',
                               'right_fig6d':'observation.state.right_fig6d',
                               'base_rot':'observation.state.state_base_rot'}}
            config.write_text(yaml.safe_dump({'datasets':[{'name':'UnifoLM_G1_Dex1_Dataset'},wbt]}))
            result=prepare_config(root,root/'data',root/'cache',root,'wbt-inspire')
            selected=yaml.safe_load(result.read_text())['datasets']
            self.assertEqual(len(selected),1)
            self.assertEqual(selected[0]['action_keys'],wbt['action_keys'])
            self.assertEqual(selected[0]['state_keys'],wbt['state_keys'])
            base=root/'base';(base/'checkpoints').mkdir(parents=True);(base/'tokenizer').mkdir()
            (base/'tokenizer/config.json').write_text('{}')
            (base/'config.yaml').write_text('trainer: {}\n')
            (base/'dataset_statistics.json').write_text(json.dumps({'UnifoLM_WBT':{}}))
            header=json.dumps({'model.weight':{'dtype':'F32','shape':[1],'data_offsets':[0,4]}}).encode()
            (base/'checkpoints/model.safetensors').write_bytes(struct.pack('<Q',len(header))+header+struct.pack('<f',0.))
            self.assertFalse(base_identity(base,'UnifoLM_WBT')['lora_used'])
            with self.assertRaises(ValueError):base_identity(base)

    def test_failure_archive_includes_report_and_log_but_no_weights(self):
        with tempfile.TemporaryDirectory(prefix='sotr_reference_') as directory:
            root=Path(directory);output=root/'run';output.mkdir()
            (output/'report.json').write_text('{"status":"FAILED"}')
            (output/'evaluation.log').write_text('exception')
            (output/'model.safetensors').write_bytes(b'not part of results')
            (output/'actions.npz').write_bytes(b'raw predictions')
            (output/'official_source').mkdir()
            (output/'official_source/source.py').write_text('not a result')
            destination=root/'result.zip'
            collect(output,destination)
            with zipfile.ZipFile(destination) as archive:
                self.assertIsNone(archive.testzip())
                self.assertEqual(set(archive.namelist()),{'run/report.json','run/evaluation.log','run/actions.npz'})


class WBTObserverTests(unittest.TestCase):
    def test_observer_cli_forwards_arguments_and_saves_hand_arrays(self):
        with tempfile.TemporaryDirectory(prefix='sotr_wbt_observer_') as directory:
            root=Path(directory);source=root/'source';source.mkdir();output=root/'output';output.mkdir()
            names={side:['thumb_oc','thumb_lat','index','middle','ring','little'] for side in ('left','right')}
            (output/'dataset_check.json').write_text(json.dumps({'finger_channels':names,'action_mask':[True]*54}))
            def unnormalize(value,offset,scale):return value*scale+offset
            official=SimpleNamespace(__file__=str(source/'evaluate.py'),unnormalize=unnormalize)
            forwarded=[]
            def main():
                forwarded.extend(sys.argv[1:])
                for _ in range(2):
                    prediction=np.zeros((30,54));prediction[:,7:13]=1.
                    official.unnormalize(prediction,0.,1.)
                    official.unnormalize(np.zeros((30,54)),0.,1.)
            official.main=main
            def plot(truth,predictions,starts,labels,colors,title,path):
                self.assertEqual(predictions.shape,(31,12))
                self.assertEqual(len(labels),12)
                Path(path).write_bytes(b'plot fixture')
            official._plot_episode_grid=plot
            argv=['observer','--official-source',str(source),'--output',str(output),'--frames','31',
                  '--','--source_name','UnifoLM_WBT']
            with patch.object(sys,'argv',argv),patch.object(unitree_reference_observer.importlib,'import_module',return_value=official):
                unitree_reference_observer.main()
            self.assertEqual(forwarded,['--source_name','UnifoLM_WBT'])
            self.assertIs(official.unnormalize,unnormalize)
            metrics=json.loads((output/'episode0000_wbt_metrics.json').read_text())
            self.assertEqual(metrics['hands']['left']['mean_channel_mae'],1.)
            self.assertEqual(metrics['hands']['right']['mean_channel_mae'],0.)
            with np.load(output/'episode0000_actions.npz',allow_pickle=False) as arrays:
                self.assertEqual(arrays['predicted'].shape,(31,54))
                np.testing.assert_array_equal(arrays['recorded'],0.)

    def test_recording_preserves_original_return_and_trims_last_chunk(self):
        recorder=ActionRecorder(31)
        returned=np.zeros((30,54),dtype=np.float32)
        def original():return returned
        wrapped=observed_unnormalize(original,recorder)
        self.assertIs(wrapped(),returned)
        returned.fill(7.)
        recorder.add(np.ones((30,54)))
        recorder.add(np.full((30,54),2.))
        recorder.add(np.full((30,54),3.))
        predictions,truth,starts=recorder.arrays()
        self.assertEqual(starts,[0,30])
        self.assertEqual(predictions.shape,(31,54))
        np.testing.assert_array_equal(predictions[:30],0.)
        np.testing.assert_array_equal(predictions[-1],2.)
        np.testing.assert_array_equal(truth[:30],1.)
        np.testing.assert_array_equal(truth[-1],3.)

    def test_hand_metrics_use_twelve_finger_slots_and_metadata_order(self):
        predictions=np.zeros((31,54));truth=np.zeros_like(predictions)
        predictions[:,6]=999.;predictions[:,19]=999.  # Dex1 slots are irrelevant to WBT fingers.
        predictions[:,7:13]=np.arange(6)
        predictions[:,20:26]=np.arange(6,12)
        names={side:['thumb_oc','thumb_lat','index','middle','ring','little'] for side in ['left','right']}
        result=hand_metrics(predictions,truth,names)
        self.assertEqual(result['hands']['left']['channels'],names['left'])
        np.testing.assert_array_equal(result['hands']['left']['mae_per_channel'],np.arange(6))
        np.testing.assert_array_equal(result['hands']['right']['mae_per_channel'],np.arange(6,12))

    def test_incomplete_or_invalid_recordings_rejected(self):
        recorder=ActionRecorder(31)
        recorder.add(np.zeros((30,54)))
        with self.assertRaises(ValueError):recorder.arrays()
        for value in [np.zeros((30,53)),np.full((30,54),np.nan),np.zeros(54)]:
            with self.assertRaises(ValueError):recorder.add(value)
        for value in [np.zeros((1,54))]*3:recorder.add(value)
        with self.assertRaises(ValueError):recorder.arrays()


if __name__=='__main__':unittest.main()
