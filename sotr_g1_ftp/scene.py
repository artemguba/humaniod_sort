"""USD composition and PhysX setup for the FTP robot only."""
from pathlib import Path
import numpy as np


def named_prim(stage, root, name):
    from pxr import Usd, UsdGeom, UsdPhysics
    matches = [p for p in Usd.PrimRange(stage.GetPrimAtPath(root))
               if p.GetName() == name and p.IsA(UsdGeom.Xformable)]
    bodies = [p for p in matches if p.HasAPI(UsdPhysics.RigidBodyAPI)]
    matches = bodies or matches
    if len(matches) != 1:
        raise ValueError(f'Expected one link {name}; found {[str(p.GetPath()) for p in matches]}')
    return matches[0]


def replace_robot(base_scene, robot_asset, destination, original_root=None):
    """Flatten the independent scene copy, then remove the complete old robot."""
    from pxr import Usd, UsdGeom, UsdPhysics, Gf, UsdUtils
    base_scene, robot_asset, destination = map(lambda p: Path(p).resolve(),
                                              (base_scene, robot_asset, destination))
    source = Usd.Stage.Open(str(base_scene))
    if not source or not source.GetPrimAtPath('/World/Robot'):
        raise ValueError('Original /World/Robot not found')
    if UsdGeom.GetStageUpAxis(source) != 'Z' or abs(UsdGeom.GetStageMetersPerUnit(source) - 1) > 1e-8:
        raise ValueError('Expected source scene in metres with Z up')
    cache = UsdGeom.XformCache()
    old_pelvis = named_prim(source, '/World/Robot', 'pelvis')
    world_pose = cache.GetLocalToWorldTransform(old_pelvis)
    world_parent = cache.GetLocalToWorldTransform(source.GetPrimAtPath('/World'))
    initial = {}
    for prim in Usd.PrimRange(source.GetPrimAtPath('/World/Robot')):
        if prim.IsA(UsdPhysics.RevoluteJoint):
            value = UsdPhysics.DriveAPI(prim, 'angular').GetTargetPositionAttr().Get()
            if value is not None:
                initial[prim.GetName()] = float(np.deg2rad(value))
    siblings = sorted(str(p.GetPath()) for p in source.GetPrimAtPath('/World').GetChildren()
                      if p.GetName() != 'Robot')
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Flatten anchors relative assets to the copied source_scene, not the original runtime.
    layer = source.Flatten()
    stage = Usd.Stage.Open(layer)
    if not stage.RemovePrim('/World/Robot'):
        raise ValueError('Could not remove the old robot')
    if original_root is not None:
        original_root = Path(original_root).resolve()
        def reanchor(path):
            candidate = Path(path)
            if candidate.is_absolute() and candidate.is_relative_to(original_root):
                relative = candidate.relative_to(original_root)
                if not relative.parts or relative.parts[0] != 'scene_and_example_trajectory':
                    raise ValueError('Scene depends on uncopied original asset: ' + path)
                target = base_scene.parent.joinpath(*relative.parts[1:])
                if not target.is_file():
                    raise FileNotFoundError(target)
                return str(target)
            return path
        UsdUtils.ModifyAssetPaths(layer, reanchor)
    layer.Export(str(destination))
    stage = Usd.Stage.Open(str(destination))
    robot = UsdGeom.Xform.Define(stage, '/World/Robot')
    robot.GetPrim().GetReferences().AddReference(str(robot_asset))
    if not stage.GetPrimAtPath('/World/Robot').GetChildren():
        raise ValueError('Imported robot reference has no contents')
    pelvis = named_prim(stage, '/World/Robot', 'pelvis')
    cache = UsdGeom.XformCache()
    asset_local_pelvis = cache.GetLocalToWorldTransform(pelvis) * cache.GetLocalToWorldTransform(robot.GetPrim()).GetInverse()
    matrix = asset_local_pelvis.GetInverse() * world_pose * world_parent.GetInverse()
    robot.ClearXformOpOrder()
    robot.AddTransformOp().Set(matrix)
    stage.SetDefaultPrim(stage.GetPrimAtPath('/World'))
    stage.GetRootLayer().Save()
    if siblings != sorted(str(p.GetPath()) for p in stage.GetPrimAtPath('/World').GetChildren()
                          if p.GetName() != 'Robot'):
        raise ValueError('Scene contents outside the robot changed')
    return stage, initial, {'preserved_world_children': siblings,
                            'pelvis_world_matrix': np.asarray(world_pose).T.tolist(),
                            'old_robot_removed': True}


def configure_robot(stage, model, old_initial):
    """53 position drives; mimic targets are expanded by the FTP adapter.

    Remove importer mimic APIs to avoid two controllers fighting over followers.
    Ratios and offsets remain exactly as in the pinned URDF.
    """
    from pxr import Gf, Usd, UsdGeom, UsdPhysics, PhysxSchema
    root = stage.GetPrimAtPath('/World/Robot')
    joints = {p.GetName(): p for p in Usd.PrimRange(root) if p.IsA(UsdPhysics.RevoluteJoint)}
    if set(joints) != set(model.movable):
        raise ValueError('Imported revolute joints do not match URDF: ' +
                         str(set(joints).symmetric_difference(model.movable)))
    initial = {}
    for name in model.independent:
        lo, hi = model.joints[name]['limits']
        value = old_initial.get(name, 0.) if name not in sum(
            [model.hand_names(s) for s in ('left', 'right')], []) else 0.
        initial[name] = float(np.clip(value, lo, hi))
    initial = model.complete(initial)
    removed = []
    for prim in list(Usd.PrimRange(root)):
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            prim.RemoveAPI(UsdPhysics.ArticulationRootAPI)
        for schema in list(prim.GetAppliedSchemas()):
            if schema.startswith('PhysxMimicJointAPI:'):
                prim.RemoveAppliedSchema(schema)
                removed.append(str(prim.GetPath()) + ':' + schema)
    for name, prim in joints.items():
        spec = model.joints[name]
        hand = any(name in model.hand_names(s) for s in ('left', 'right')) or spec['mimic']
        arm = any(part in name for part in ('shoulder', 'elbow', 'wrist'))
        stiffness, damping = (30., 2.) if hand else ((300., 25.) if arm else (3000., 150.))
        drive = UsdPhysics.DriveAPI.Apply(prim, 'angular')
        drive.CreateTypeAttr('force')
        drive.CreateStiffnessAttr(stiffness)
        drive.CreateDampingAttr(damping)
        drive.CreateMaxForceAttr(spec['effort'])
        drive.CreateTargetPositionAttr(float(np.rad2deg(initial[name])))
        drive.CreateTargetVelocityAttr(0.)
        state = PhysxSchema.JointStateAPI.Apply(prim, 'angular')
        state.CreatePositionAttr(float(np.rad2deg(initial[name])))
        state.CreateVelocityAttr(0.)
        PhysxSchema.PhysxJointAPI.Apply(prim).CreateMaxJointVelocityAttr(float(np.rad2deg(spec['velocity'])))
    pelvis = named_prim(stage, '/World/Robot', 'pelvis')
    pose = UsdGeom.XformCache().GetLocalToWorldTransform(pelvis)
    joint = UsdPhysics.FixedJoint.Define(stage, '/World/Robot/root_joint')
    joint.CreateBody1Rel().SetTargets([pelvis.GetPath()])
    joint.CreateLocalPos0Attr(Gf.Vec3f(*pose.ExtractTranslation()))
    quaternion = pose.ExtractRotationQuat()
    joint.CreateLocalRot0Attr(Gf.Quatf(quaternion.GetReal(), Gf.Vec3f(*quaternion.GetImaginary())))
    joint.CreateLocalPos1Attr(Gf.Vec3f(0.))
    joint.CreateLocalRot1Attr(Gf.Quatf(1.))
    UsdPhysics.ArticulationRootAPI.Apply(joint.GetPrim())
    articulation = PhysxSchema.PhysxArticulationAPI.Apply(joint.GetPrim())
    articulation.CreateEnabledSelfCollisionsAttr(False)
    articulation.CreateSolverPositionIterationCountAttr(16)
    articulation.CreateSolverVelocityIterationCountAttr(4)
    stage.GetRootLayer().Save()
    return initial, {'mimic_execution': 'expanded_position_targets',
                     'importer_mimic_apis_removed': removed,
                     'initial_q_rad': initial, 'fixed_base': True,
                     'hand_channel_order': ['thumb_oc', 'thumb_lat', 'index', 'middle', 'ring', 'little'],
                     'hand_reference_links': ['left_base_link', 'right_base_link'],
                     'hand_motor_calibration_confirmed': False,
                     'tcp_calibration_confirmed': False}
