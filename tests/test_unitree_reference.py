import json
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from tools.unitree_reference import base_identity, collect, export_official_source, prepare_config


class UnitreeReferenceTests(unittest.TestCase):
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

    def test_failure_archive_includes_report_and_log_but_no_weights(self):
        with tempfile.TemporaryDirectory(prefix='sotr_reference_') as directory:
            root=Path(directory);output=root/'run';output.mkdir()
            (output/'report.json').write_text('{"status":"FAILED"}')
            (output/'evaluation.log').write_text('exception')
            (output/'model.safetensors').write_bytes(b'not part of results')
            (output/'official_source').mkdir()
            (output/'official_source/source.py').write_text('not a result')
            destination=root/'result.zip'
            collect(output,destination)
            with zipfile.ZipFile(destination) as archive:
                self.assertIsNone(archive.testzip())
                self.assertEqual(set(archive.namelist()),{'run/report.json','run/evaluation.log'})


if __name__=='__main__':unittest.main()
