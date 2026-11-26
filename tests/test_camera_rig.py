import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

from sotr_wla_zero_shot.camera_rig import (compact_wrist_eye, load_render_check,
    require_render_check, rig_signature, LEGACY_RENDER_SIGNATURE, RENDER_TAGS)


def saved_render_report(signature=None):
    """Real mount geometry, synthetic RGB metrics: test the loader, not RTX."""
    fixture=json.loads((Path(__file__).parent/'fixtures/wrist_camera_regression.json').read_text())
    cameras=[]
    for side in ('left','right'):
        mount=np.asarray(fixture['poses'][0]['mounts_world'][side])
        eye,placement=compact_wrist_eye(mount,fixture['focus_world'],
                                       fixture['bounds'][side+'_hand_camera_base_link'])
        forward=np.asarray(fixture['focus_world'])-eye;forward/=np.linalg.norm(forward)
        right=np.cross(forward,[0,0,1]);right/=np.linalg.norm(right)
        world=np.eye(4);world[:3,:3]=np.column_stack([right,np.cross(right,forward),-forward])
        world[:3,3]=eye
        local=np.linalg.inv(mount)@world
        cameras.append({'camera':f'cam_{side}_wrist_compact',
                        'mount':f'{side}_hand_camera_base_link','placement':placement,
                        'mount_to_USD_camera_matrix':local.tolist(),
                        'mount_to_CV_camera_matrix':(local@np.diag([1,-1,-1,1])).tolist(),
                        'optical_center_offset_m':float(np.linalg.norm(local[:3,3])),
                        'focal_length_mm':18.})
    snapshots=[{'tag':tag,'cameras':{
        'cam_left_wrist':{'black_fraction':1. if tag=='policy_final' else 0.},
        **{f'cam_{side}_wrist_compact':{'black_fraction':.004,
               'object_center_projection':{'in_frustum':True}} for side in ('left','right')}}}
        for tag in sorted(RENDER_TAGS)]
    return {'complete':True,'camera_extrinsics':cameras,'snapshots':snapshots,
            'compact_camera_regression':{'rig_id':'wrist_housing_ray_v1','passed':True,
                'rig_signature':signature or rig_signature(),'tested_snapshots':8,
                'maximum_black_fraction':.004,'initial_object_in_both_wrist_frustums':True,
                'maximum_optical_offset_m':max(c['optical_center_offset_m'] for c in cameras),
                'legacy_blackout_reproduced':True}}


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
            report=saved_render_report('wrong')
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

    def test_approved_matrices_load_without_querying_live_housing(self):
        with tempfile.TemporaryDirectory(prefix='sotr_camera_test_') as directory:
            path=Path(directory)/'report.json'
            report=saved_render_report(LEGACY_RENDER_SIGNATURE)
            path.write_text(json.dumps(report))
            # The observed live-startup envelope would fail the old runtime.
            with self.assertRaises(ValueError):
                compact_wrist_eye(np.eye(4),[1,0,0],([-.14,-.14,-.14],[.1379,.14,.14]))
            with patch('sotr_wla_zero_shot.camera_rig.compact_wrist_eye',side_effect=AssertionError('Live recomputation')):
                loaded=load_render_check(path)
            for entry in report['camera_extrinsics']:
                key=entry['camera'].removesuffix('_compact')
                np.testing.assert_array_equal(loaded['cameras'][key]['mount_to_USD_camera_matrix'],
                                              entry['mount_to_USD_camera_matrix'])
            self.assertEqual(loaded['rig_signature'],LEGACY_RENDER_SIGNATURE)
            self.assertEqual(len(loaded['source_sha256']),64)
            with patch.dict('sotr_wla_zero_shot.camera_rig.LEGACY_CASE_FILES',{'case.json':'changed'}):
                with self.assertRaises(ValueError):load_render_check(path)

    def test_invalid_saved_extrinsics_and_fabricated_pass_rejected(self):
        def missing(r):r['camera_extrinsics'].pop()
        def duplicate(r):r['camera_extrinsics'].append(r['camera_extrinsics'][0])
        def wrong_mount(r):r['camera_extrinsics'][0]['mount']='right_hand_camera_base_link'
        def long_offset(r):r['camera_extrinsics'][0]['mount_to_USD_camera_matrix'][0][3]=.2
        def reflection(r):r['camera_extrinsics'][0]['mount_to_USD_camera_matrix'][0][0]*=-1
        def nonfinite(r):r['camera_extrinsics'][0]['mount_to_USD_camera_matrix'][0][3]=float('nan')
        def wrong_cv(r):r['camera_extrinsics'][0]['mount_to_CV_camera_matrix'][0][0]+=.1
        def wrong_optics(r):r['camera_extrinsics'][0]['focal_length_mm']=12.
        def missing_pose(r):r['snapshots'].pop()
        def blackout(r):r['snapshots'][0]['cameras']['cam_left_wrist_compact']['black_fraction']=1.
        def missing_target(r):
            for item in r['snapshots']:
                if item['tag']=='policy_01_00p0s':
                    item['cameras']['cam_left_wrist_compact']['object_center_projection']['in_frustum']=False
        with tempfile.TemporaryDirectory(prefix='sotr_camera_test_') as directory:
            path=Path(directory)/'report.json'
            for corrupt in [missing,duplicate,wrong_mount,long_offset,reflection,nonfinite,
                            wrong_cv,wrong_optics,missing_pose,blackout,missing_target]:
                with self.subTest(corrupt=corrupt.__name__):
                    report=saved_render_report();corrupt(report);path.write_text(json.dumps(report))
                    with self.assertRaises(ValueError):load_render_check(path)


if __name__=='__main__':unittest.main()
