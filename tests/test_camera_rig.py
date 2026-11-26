import json
from pathlib import Path
import tempfile
import unittest
import numpy as np

from sotr_wla_zero_shot.camera_rig import compact_wrist_eye,require_render_check,rig_signature


class CompactCameraTests(unittest.TestCase):
    def test_ray_leaves_nearest_housing_face(self):
        eye,details=compact_wrist_eye(np.eye(4),[1,0,0],([-0.02,-0.03,-0.01],[0.04,0.03,0.02]))
        np.testing.assert_allclose(eye,[.07,0,0])
        self.assertAlmostEqual(details['optical_center_offset_m'],.07)
        self.assertFalse(details['vendor_calibrated'])

    def test_negative_axis_and_rotated_mount(self):
        mount=np.array([[0,-1,0,1],[1,0,0,2],[0,0,1,3],[0,0,0,1]],float)
        focus=mount@np.array([0,0,-1,1])
        eye,_=compact_wrist_eye(mount,focus[:3],([-.02,-.03,-.01],[.04,.03,.02]))
        np.testing.assert_allclose(eye,[1,2,2.96])

    def test_invalid_mounts_bounds_and_long_offsets_rejected(self):
        bounds=([-.02,-.03,-.01],[.04,.03,.02])
        bad=np.eye(4);bad[0,0]=-1
        for mount,focus,box in [(bad,[1,0,0],bounds),(np.eye(4),[0,0,0],bounds),
                                (np.eye(4),[1,0,0],([.01,-.03,-.01],[.04,.03,.02])),
                                (np.eye(4),[1,0,0],([-.2,-.2,-.2],[.2,.2,.2])),
                                (np.eye(4),[np.nan,0,0],bounds)]:
            with self.assertRaises(ValueError):compact_wrist_eye(mount,focus,box)

    def test_recorded_blackout_pose_no_longer_places_eye_in_body_boxes(self):
        fixture=json.loads((Path(__file__).parent/'fixtures/wrist_camera_regression.json').read_text())
        initial=fixture['poses'][0]
        locals_={}
        for side in ['left','right']:
            mount=np.asarray(initial['mounts_world'][side])
            eye,details=compact_wrist_eye(mount,fixture['focus_world'],
                                        fixture['bounds'][side+'_hand_camera_base_link'])
            locals_[side]=np.linalg.inv(mount)@np.r_[eye,1]
            self.assertLess(details['optical_center_offset_m'],.12)
            self.assertGreater(np.linalg.norm(np.asarray(fixture['legacy_mount_cameras']['cam_'+side+'_wrist'])[:3,3]),.25)
        self.assertAlmostEqual(np.linalg.norm(locals_['left'][:3]),.08362195,places=5)
        self.assertAlmostEqual(np.linalg.norm(locals_['right'][:3]),.11121669,places=5)
        legacy_failed=False
        for pose in fixture['poses']:
            for side in ['left','right']:
                mount=np.asarray(pose['mounts_world'][side])
                eye=mount@locals_[side]
                for name,body in pose['obstacles_world'].items():
                    low,high=map(np.asarray,fixture['bounds'][name])
                    local=np.linalg.inv(np.asarray(body))@eye
                    self.assertFalse(np.all(local[:3]>=low)&np.all(local[:3]<=high),(pose['label'],side,name))
                if pose['label']=='policy_final' and side=='left':
                    old=mount@np.asarray(fixture['legacy_mount_cameras']['cam_left_wrist'])[:,3]
                    torso=np.linalg.inv(np.asarray(pose['obstacles_world']['torso_link']))@old
                    low,high=map(np.asarray,fixture['bounds']['torso_link'])
                    legacy_failed=bool(np.all(torso[:3]>=low)&np.all(torso[:3]<=high))
        self.assertTrue(legacy_failed,'The real legacy failure must be reproduced by the fixture')

    def test_render_check_must_match_code_and_success(self):
        with tempfile.TemporaryDirectory(prefix='sotr_camera_test_') as directory:
            root=Path(directory);folder=root/'logs/wla_geometry_check_test';folder.mkdir(parents=True)
            path=folder/'report.json'
            with self.assertRaises(RuntimeError):require_render_check(root)
            report={'complete':True,'compact_camera_regression':{'passed':True,'rig_signature':'wrong'}}
            path.write_text(json.dumps(report))
            with self.assertRaises(RuntimeError):require_render_check(root)
            report['compact_camera_regression']['rig_signature']=rig_signature()
            report['compact_camera_regression']['passed']=False
            path.write_text(json.dumps(report))
            with self.assertRaises(RuntimeError):require_render_check(root)
            report['compact_camera_regression']['passed']=True
            path.write_text(json.dumps(report))
            self.assertEqual(require_render_check(root),path)
            report['complete']=False;path.write_text(json.dumps(report))
            with self.assertRaises(RuntimeError):require_render_check(root)


if __name__=='__main__':unittest.main()
