"""USD joint frames -> CPU FK, independent of the physics articulation state."""
import numpy as np
from scipy.spatial.transform import Rotation


def joint_frame(position, quaternion):
    result = np.eye(4)
    imag = quaternion.GetImaginary()
    result[:3, :3] = Rotation.from_quat([*imag, quaternion.GetReal()]).as_matrix()
    result[:3, 3] = position
    return result


class JointFK:
    def __init__(self, stage, root_link, root_pose):
        from pxr import UsdPhysics
        self.root_link = root_link
        self.root_matrix = np.eye(4)
        self.root_matrix[:3, :3] = Rotation.from_quat(root_pose[3:]).as_matrix()
        self.root_matrix[:3, 3] = root_pose[:3]
        pending = []
        for prim in stage.Traverse():
            if not str(prim.GetPath()).startswith('/World/Robot/'):
                continue
            if not prim.IsA(UsdPhysics.Joint):
                continue
            joint = UsdPhysics.Joint(prim)
            body0, body1 = joint.GetBody0Rel().GetTargets(), joint.GetBody1Rel().GetTargets()
            if not body0 or not body1:
                continue
            parent, child = body0[0].name, body1[0].name
            f0 = joint_frame(joint.GetLocalPos0Attr().Get(), joint.GetLocalRot0Attr().Get())
            f1_inv = np.linalg.inv(joint_frame(joint.GetLocalPos1Attr().Get(), joint.GetLocalRot1Attr().Get()))
            axis = None
            if prim.IsA(UsdPhysics.RevoluteJoint):
                axis = np.eye(3)['XYZ'.index(UsdPhysics.RevoluteJoint(prim).GetAxisAttr().Get())]
            elif not prim.IsA(UsdPhysics.FixedJoint):
                raise ValueError('Unsupported joint: ' + str(prim.GetPath()))
            pending.append((parent, child, prim.GetName(), f0, f1_inv, axis))
        self.joints = []
        reachable = {root_link}
        while pending:
            ready = [j for j in pending if j[0] in reachable]
            if not ready:
                raise ValueError('Disconnected USD joint graph')
            ready_ids = {id(j) for j in ready}
            pending = [j for j in pending if id(j) not in ready_ids]
            for j in ready:
                self.joints.append(j)
                reachable.add(j[1])

    def solve(self, names, values):
        q = dict(zip(names, np.asarray(values)))
        matrices = {self.root_link: self.root_matrix.copy()}
        for parent, child, name, f0, f1_inv, axis in self.joints:
            motion = np.eye(4)
            if axis is not None:
                motion[:3, :3] = Rotation.from_rotvec(axis * float(q[name])).as_matrix()
            matrices[child] = matrices[parent] @ f0 @ motion @ f1_inv
        return {name: np.r_[m[:3, 3], Rotation.from_matrix(m[:3, :3]).as_quat()]
                for name, m in matrices.items()}
