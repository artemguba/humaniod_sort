"""Session-independent wrapper; the installed scene and its assets are untouched."""
from pathlib import Path
import numpy as np


def head_camera_view(eye, start, goal):
    """Frame both start and goal with a 20% margin; no goal coordinates go to WLA."""
    eye, start, goal = map(lambda v: np.asarray(v, dtype=float), (eye, start, goal))
    directions = np.stack([start-eye, goal-eye])
    distances = np.linalg.norm(directions, axis=1)
    if np.any(distances < .01):
        raise ValueError('Camera coincides with the object or target')
    forward = np.sum(directions / distances[:, None], axis=0)
    forward /= max(np.linalg.norm(forward), 1e-12)
    right = np.cross(forward, [0.,0.,1.])
    if np.linalg.norm(right) < 1e-8:
        raise ValueError('Degenerate camera viewing direction')
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    depth = directions @ forward
    if np.any(depth <= 0):
        raise ValueError('Cannot put both start and goal in front of the head camera')
    horizontal = np.max(np.abs(directions @ right / depth))
    vertical = np.max(np.abs(directions @ up / depth))
    focal = min(14., .8*18/max(horizontal,1e-9), .8*(36*320/448/2)/max(vertical,1e-9))
    if focal < 8.:
        raise ValueError('Start and target require an impractically wide head view')
    return eye + forward, float(focal)


def build_scene(base_scene, object_asset, destination, reference=None):
    from pxr import Usd, UsdGeom, Gf
    base_scene, object_asset, destination = map(lambda p: Path(p).resolve(),
                                                (base_scene, object_asset, destination))
    if not base_scene.is_file() or not object_asset.is_file():
        raise FileNotFoundError((base_scene, object_asset))
    stage = Usd.Stage.CreateNew(str(destination))
    stage.GetRootLayer().subLayerPaths = [str(base_scene)]
    stage.OverridePrim('/World/Wheel').SetActive(False)
    prim = stage.DefinePrim('/World/ZeroShotObject', 'Xform')
    prim.GetReferences().AddReference(str(object_asset), '/Object')
    if not prim.HasAttribute('physics:rigidBodyEnabled'):
        raise RuntimeError('Selected object has no rigid body')
    if reference:
        # Visible target, not an obstacle. Geometry is never passed as coordinates
        # to WLA: the policy sees it only through its three RGB cameras.
        x, y, z = reference['goal_xyz_m']
        for index, (dx, dy, sx, sy) in enumerate([
            (0., -.11, .24, .012), (0., .11, .24, .012),
            (-.11, 0., .012, .24), (.11, 0., .012, .24),
        ]):
            marker = UsdGeom.Cube.Define(stage, f'/World/GoalMarker/Edge_{index}')
            marker.CreateSizeAttr(1.)
            marker.CreateDisplayColorAttr([Gf.Vec3f(.02, 1., .05)])
            marker.AddTranslateOp().Set(Gf.Vec3d(x+dx, y+dy, z-.045))
            marker.AddScaleOp().Set(Gf.Vec3f(sx, sy, .003))
    stage.SetDefaultPrim(stage.GetPrimAtPath('/World'))
    stage.GetRootLayer().Save()
    return destination
