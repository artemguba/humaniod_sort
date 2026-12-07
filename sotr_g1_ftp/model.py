"""URDF contract and FK; no Isaac Sim dependency."""
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation

URDF_NAME = 'g1_29dof_rev_1_0_with_inspire_hand_FTP.urdf'
ARM_SUFFIXES = ('shoulder_pitch', 'shoulder_roll', 'shoulder_yaw', 'elbow',
                'wrist_roll', 'wrist_pitch', 'wrist_yaw')
# Native WBT dataset order: thumb_oc, thumb_lat, index, middle, ring, little.
HAND_SUFFIXES = ('thumb_2', 'thumb_1', 'index_1', 'middle_1', 'ring_1', 'little_1')


class Model:
    def __init__(self, urdf):
        tree = ET.parse(urdf).getroot()
        self.name = tree.attrib['name']
        if self.name != URDF_NAME[:-5]:
            raise ValueError('Expected the exact G1 Inspire FTP model')
        self.links = {x.attrib['name'] for x in tree.findall('link')}
        self.joints = {}
        for node in tree.findall('joint'):
            origin = node.find('origin')
            matrix = np.eye(4)
            if origin is not None:
                matrix[:3, 3] = np.fromstring(origin.get('xyz', '0 0 0'), sep=' ')
                matrix[:3, :3] = Rotation.from_euler(
                    'xyz', np.fromstring(origin.get('rpy', '0 0 0'), sep=' ')).as_matrix()
            limit, mimic, axis = node.find('limit'), node.find('mimic'), node.find('axis')
            self.joints[node.attrib['name']] = {
                'parent': node.find('parent').attrib['link'],
                'child': node.find('child').attrib['link'],
                'type': node.attrib['type'], 'origin': matrix,
                'axis': np.fromstring(axis.get('xyz'), sep=' ') if axis is not None else np.array([1., 0, 0]),
                'limits': (float(limit.get('lower')), float(limit.get('upper'))) if limit is not None else None,
                'effort': float(limit.get('effort')) if limit is not None else None,
                'velocity': float(limit.get('velocity')) if limit is not None else None,
                'mimic': (mimic.get('joint'), float(mimic.get('multiplier', 1)),
                          float(mimic.get('offset', 0))) if mimic is not None else None,
            }
        self.movable = [n for n, j in self.joints.items() if j['type'] == 'revolute']
        self.independent = [n for n in self.movable if not self.joints[n]['mimic']]
        roots = self.links - {j['child'] for j in self.joints.values()}
        if roots != {'pelvis'} or len(self.movable) != 53 or len(self.independent) != 41:
            raise ValueError('Unexpected FTP joint graph')
        self.meshes = sorted({x.get('filename') for x in tree.iter('mesh')})

    def hand_names(self, side):
        if side not in ('left', 'right'):
            raise ValueError(side)
        return [f'{side}_{suffix}_joint' for suffix in HAND_SUFFIXES]

    def hand_targets(self, side, native):
        """Provisional joint-limit mapping: 1=open, 0=closed, not motor calibration."""
        native = np.asarray(native, dtype=float)
        if native.shape != (6,) or not np.isfinite(native).all():
            raise ValueError('Expected six finite WBT hand channels')
        return {name: lo + (1 - value) * (hi - lo)
                for name, value in zip(self.hand_names(side), np.clip(native, 0, 1))
                for lo, hi in [self.joints[name]['limits']]}

    def hand_state(self, side, positions):
        return np.array([np.clip((hi - positions[name]) / (hi - lo), 0, 1)
                         for name in self.hand_names(side)
                         for lo, hi in [self.joints[name]['limits']]], dtype=np.float32)

    def complete(self, positions):
        result = {name: float(positions.get(name, 0.)) for name in self.independent}
        if not np.isfinite(list(result.values())).all():
            raise ValueError('Nonfinite joint position')
        for name, value in result.items():
            lo, hi = self.joints[name]['limits']
            if not lo - 1e-6 <= value <= hi + 1e-6:
                raise ValueError(f'Joint outside URDF limits: {name}={value}')
        pending = set(self.movable) - result.keys()
        while pending:
            ready = [n for n in pending if self.joints[n]['mimic'][0] in result]
            if not ready:
                raise ValueError('Cyclic mimic joints')
            for name in ready:
                parent, ratio, offset = self.joints[name]['mimic']
                result[name] = result[parent] * ratio + offset
                lo, hi = self.joints[name]['limits']
                if not lo - 1e-6 <= result[name] <= hi + 1e-6:
                    raise ValueError('Mimic exceeds URDF limit: ' + name)
                pending.remove(name)
        return result

    def fk(self, positions, mimic=True):
        # Measured simulation positions include follower lag; do not overwrite
        # them with ideal mimic values during the independent FK comparison.
        q = self.complete(positions) if mimic else positions
        frames = {'pelvis': np.eye(4)}
        pending = dict(self.joints)
        while pending:
            ready = [n for n, j in pending.items() if j['parent'] in frames]
            if not ready:
                raise ValueError('Disconnected URDF')
            for name in ready:
                joint = pending.pop(name)
                motion = np.eye(4)
                if joint['type'] == 'revolute':
                    motion[:3, :3] = Rotation.from_rotvec(joint['axis'] * q[name]).as_matrix()
                frames[joint['child']] = frames[joint['parent']] @ joint['origin'] @ motion
        return frames


def bundled_urdf():
    return Path(__file__).parent / 'vendor/g1_description' / URDF_NAME
