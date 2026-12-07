"""FTP joint contract, copy isolation and real USD layer replacement."""
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from scipy.spatial.transform import Rotation
from sotr_g1_ftp.model import Model, bundled_urdf
from sotr_g1_ftp.fetch_assets import safe_target

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('create_ftp_copy', ROOT / 'tools/create_ftp_copy.py')
copy_tool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(copy_tool)


class ContractTests(unittest.TestCase):
    def setUp(self):
        self.model = Model(bundled_urdf())

    def test_exact_pinned_source_and_dependency_closure(self):
        manifest = json.loads((ROOT / 'sotr_g1_ftp/source_manifest.json').read_text())
        self.assertEqual(len(self.model.links), 97)
        self.assertEqual(len(self.model.movable), 53)
        self.assertEqual(len(self.model.independent), 41)
        self.assertEqual(len(self.model.meshes), 93)
        prefix = 'g1_description/'
        for mesh in self.model.meshes:
            self.assertIn(prefix + mesh, manifest['files'])
        spec = manifest['files'][prefix + bundled_urdf().name]
        self.assertEqual(hashlib.sha256(bundled_urdf().read_bytes()).hexdigest(), spec['sha256'])
        self.assertEqual(manifest['revision'], 'de7f712acbe0b9dde77ca4e1c35183396c2a9b82')

    def test_native_channel_order_and_roundtrip(self):
        self.assertEqual(self.model.hand_names('left')[:2],
                         ['left_thumb_2_joint', 'left_thumb_1_joint'])
        command = np.array([.1, .2, .3, .4, .5, .6])
        for side in ('left', 'right'):
            targets = self.model.hand_targets(side, command)
            np.testing.assert_allclose(self.model.hand_state(side, targets), command, atol=1e-7)
        with self.assertRaises(ValueError):
            self.model.hand_targets('left', [np.nan] * 6)

    def test_mimic_chain_uses_ftp_ratios(self):
        values = self.model.hand_targets('left', np.zeros(6))
        full = self.model.complete(values)
        self.assertAlmostEqual(full['left_thumb_3_joint'], .5864 * .8024)
        self.assertAlmostEqual(full['left_thumb_4_joint'], .5864 * .8024 * .9487)
        self.assertAlmostEqual(full['left_index_2_joint'], 1.4381 * 1.0843)
        for side in ('left', 'right'):
            for fraction in np.linspace(0, 1, 21):
                full = self.model.complete(self.model.hand_targets(side, np.full(6, fraction)))
                for name, value in full.items():
                    lo, hi = self.model.joints[name]['limits']
                    self.assertLessEqual(lo, value + 1e-8)
                    self.assertGreaterEqual(hi, value - 1e-8)

    def test_hand_frame_is_urdf_base_not_legacy_tcp(self):
        frames = self.model.fk({})
        self.assertEqual(set(frames), self.model.links)
        np.testing.assert_allclose(frames['left_base_link'][:3, 3] -
                                   frames['left_wrist_yaw_link'][:3, 3],
                                   frames['left_wrist_yaw_link'][:3, :3] @ [.0415, 0, 0], atol=1e-9)
        relative = np.linalg.inv(frames['right_wrist_yaw_link']) @ frames['right_base_link']
        np.testing.assert_allclose(relative[:3, :3],
                                   Rotation.from_euler('y', np.pi / 2).as_matrix(), atol=1e-9)
        self.assertNotIn('left_hand_camera_base_link', self.model.links)

    def test_asset_path_escape_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for relative in ('../outside.STL', '/absolute.STL', 'a\\b.STL'):
                with self.assertRaises(ValueError):
                    safe_target(root, relative)


class CopyTests(unittest.TestCase):
    def test_scene_is_copied_and_existing_env_is_only_linked(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            source, root = base / 'original', base / 'ftp'
            repo = root / 'repo'
            repo.mkdir(parents=True)
            scene = source / 'scene_and_example_trajectory'
            scene.mkdir(parents=True)
            (scene / 'scene.usda').write_text('scene')
            environment = source / 'envs/sotr_humanoid/bin'
            environment.mkdir(parents=True)
            (environment / 'python').write_text('interpreter')
            try:
                with patch.object(copy_tool.subprocess, 'check_output', return_value='revision'):
                    copy_tool.create(source, root, repo)
            except OSError as error:
                if getattr(error, 'winerror', None) == 1314:
                    self.skipTest('Windows symlink privilege unavailable')
                raise
            self.assertTrue((root / 'envs').is_symlink())
            self.assertFalse((root / 'source_scene').is_symlink())
            (root / 'source_scene/scene.usda').write_text('changed')
            self.assertEqual((scene / 'scene.usda').read_text(), 'scene')
            copy_tool.create(source, root, repo)
            self.assertEqual((root / 'source_scene/scene.usda').read_text(), 'changed')

    def test_nested_or_original_destination_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory)
            for target in (source, source / 'nested'):
                with self.assertRaises(ValueError):
                    copy_tool.create(source, target, target / 'repo')


try:
    from pxr import Usd, UsdGeom, UsdPhysics, Gf, Sdf
    USD_AVAILABLE = True
except ImportError:
    USD_AVAILABLE = False


@unittest.skipUnless(USD_AVAILABLE, 'USD installed only in Isaac Sim or optional local test environment')
class SceneTests(unittest.TestCase):
    def test_complete_replacement_preserves_parent_transform_and_siblings(self):
        from sotr_g1_ftp.scene import replace_robot
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base = Usd.Stage.CreateNew(str(root / 'original.usda'))
            UsdGeom.SetStageUpAxis(base, 'Z')
            UsdGeom.SetStageMetersPerUnit(base, 1.)
            world = UsdGeom.Xform.Define(base, '/World')
            world.AddTranslateOp().Set(Gf.Vec3d(.2, .1, 0))
            old = UsdGeom.Xform.Define(base, '/World/Robot')
            old.AddTranslateOp().Set(Gf.Vec3d(1.15, -.1, .95))
            old.AddRotateZOp().Set(10.)
            pelvis = UsdGeom.Xform.Define(base, '/World/Robot/pelvis')
            pelvis.AddTranslateOp().Set(Gf.Vec3d(.03, 0, 0))
            UsdPhysics.RigidBodyAPI.Apply(pelvis.GetPrim())
            UsdGeom.Xform.Define(base, '/World/Robot/OLD_ROBOT_ONLY')
            table = UsdGeom.Cube.Define(base, '/World/Table')
            table.AddTranslateOp().Set(Gf.Vec3d(1., 2., 3.))
            original_root = root / 'old_runtime'
            original_texture = original_root / 'scene_and_example_trajectory/texture.bin'
            original_texture.parent.mkdir(parents=True)
            original_texture.write_bytes(b'original texture')
            (root / 'texture.bin').write_bytes(b'copied texture')
            table.GetPrim().CreateAttribute('test:texture', Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(original_texture)))
            old_pelvis = UsdGeom.XformCache().GetLocalToWorldTransform(pelvis.GetPrim())
            old_table = UsdGeom.XformCache().GetLocalToWorldTransform(table.GetPrim())
            base.GetRootLayer().Save()
            original_bytes = (root / 'original.usda').read_bytes()

            asset = Usd.Stage.CreateNew(str(root / 'ftp.usda'))
            top = UsdGeom.Xform.Define(asset, '/FTP')
            top.AddTranslateOp().Set(Gf.Vec3d(.05, .02, .01))
            asset.SetDefaultPrim(top.GetPrim())
            new_pelvis = UsdGeom.Xform.Define(asset, '/FTP/pelvis')
            new_pelvis.AddTranslateOp().Set(Gf.Vec3d(.01, 0, 0))
            UsdPhysics.RigidBodyAPI.Apply(new_pelvis.GetPrim())
            UsdGeom.Xform.Define(asset, '/FTP/NEW_ROBOT_ONLY')
            asset.GetRootLayer().Save()
            stage, _, report = replace_robot(root / 'original.usda', root / 'ftp.usda', root / 'copy.usda', original_root)
            self.assertFalse(stage.GetPrimAtPath('/World/Robot/OLD_ROBOT_ONLY'))
            self.assertTrue(stage.GetPrimAtPath('/World/Robot/NEW_ROBOT_ONLY'))
            cache = UsdGeom.XformCache()
            np.testing.assert_allclose(np.asarray(cache.GetLocalToWorldTransform(
                stage.GetPrimAtPath('/World/Robot/pelvis'))), np.asarray(old_pelvis), atol=1e-8)
            np.testing.assert_allclose(np.asarray(cache.GetLocalToWorldTransform(
                stage.GetPrimAtPath('/World/Table'))), np.asarray(old_table), atol=1e-8)
            self.assertEqual((root / 'original.usda').read_bytes(), original_bytes)
            self.assertTrue(report['old_robot_removed'])
            self.assertEqual(stage.GetPrimAtPath('/World/Table').GetAttribute('test:texture').Get().path,
                             str(root / 'texture.bin'))


if __name__ == '__main__':
    unittest.main()
