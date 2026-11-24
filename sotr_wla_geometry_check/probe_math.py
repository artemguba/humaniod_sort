"""Frame/projection diagnostics. No model loading, training or sensor correction."""
import ast
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation


def pose_matrix(pose):
    pose = np.asarray(pose, dtype=float)
    value = np.eye(4)
    value[:3, :3] = Rotation.from_quat(pose[3:7]).as_matrix()
    value[:3, 3] = pose[:3]
    return value


def camera_matrix(eye, focus):
    eye, focus = np.asarray(eye, float), np.asarray(focus, float)
    forward = focus - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0., 0., 1.])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    value = np.eye(4)
    value[:3, :3] = np.column_stack([right, up, -forward])
    value[:3, 3] = eye
    return value


def project_point(world_camera, point, focal, aperture=36., width=448, height=320):
    local = np.linalg.inv(world_camera) @ np.r_[point, 1.]
    depth = -float(local[2])
    if depth <= 1e-9:
        return {'in_frustum': False, 'depth_m': depth, 'pixel_uv': None}
    u = width * (.5 + local[0] / depth * focal / aperture)
    v = height * (.5 - local[1] / depth * focal / (aperture * height / width))
    return {'in_frustum': bool(0 <= u < width and 0 <= v < height),
            'depth_m': depth, 'pixel_uv': [float(u), float(v)]}


def relative_camera(mount_pose, camera):
    return np.linalg.inv(pose_matrix(mount_pose)) @ camera_matrix(
        camera['initial_eye_world'], camera['initial_look_at_world'])


def eye_bbox_candidates(eye, poses, bounds):
    candidates = []
    for name, (low, high) in bounds.items():
        if name not in poses:
            continue
        local = np.linalg.inv(pose_matrix(poses[name])) @ np.r_[eye, 1.]
        if np.all(local[:3] >= low) and np.all(local[:3] <= high):
            candidates.append(name)
    return candidates


def image_metrics(pixels):
    rgb = np.asarray(pixels)[..., :3].astype(np.float32)
    return {'black_fraction': float(np.mean(np.max(rgb, axis=2) < 3)),
            'mean_rgb': np.mean(rgb, axis=(0, 1)).tolist(),
            'green_fraction': float(np.mean((rgb[..., 1] > 50) &
                                             (rgb[..., 1] > 1.5*rgb[..., 0]) &
                                             (rgb[..., 1] > 1.5*rgb[..., 2])))}


def check_official_pose_math(repo, base_pose, hands, ee_in_base):
    """Run the installed vendor's numerical functions, without importing its model."""
    directory = Path(repo) / 'unifolm_wla/dataloader/multi_source_dataset'
    source = Path(repo) / 'model_server/unifolm_wla_action_adapter.py'
    namespace = {'np': np, 'Rotation': Rotation}
    functions = ['rotvec_to_matrix', 'pose_to_se3', 'matrix_to_rot6d']
    tree = ast.parse((directory / 'se3_utils.py').read_text())
    for name in functions:
        function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(directory / 'se3_utils.py'), 'exec'), namespace)
    tree = ast.parse(source.read_text())
    for name in ['_rot6d_to_matrix', '_compose_ee9']:
        function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), 'exec'), namespace)
    result = {}
    base = pose_matrix(base_pose)
    for side, hand in hands.items():
        anchor = ee_in_base(base_pose, hand)
        expected = np.linalg.inv(base) @ pose_matrix(hand)
        state_error = max(float(np.max(np.abs(anchor[:3]-expected[:3, 3]))),
                          float(np.max(np.abs(np.column_stack([anchor[3:6], anchor[6:9],
                                                               np.cross(anchor[3:6], anchor[6:9])]) - expected[:3, :3]))))
        relative = np.array([[.02, 0, 0, 0, 0, 0], [0,.02,0,0,0,0], [0,0,.02,0,0,0],
                             [0,0,0,.1,0,0], [0,0,0,0,.1,0], [0,0,0,0,0,.1]], dtype=np.float32)
        predicted = namespace['_compose_ee9'](anchor, relative)
        max_error = 0.
        for row, rel in zip(predicted, relative):
            step = np.eye(4)
            step[:3, :3] = Rotation.from_rotvec(rel[3:]).as_matrix()
            step[:3, 3] = rel[:3]
            target = expected @ step
            target9 = np.r_[target[:3,3],target[:3,0],target[:3,1]]
            max_error = max(max_error, float(np.max(np.abs(row-target9))))
        result[side] = {'state_matrix_error': state_error,
                        'official_relative_composition_max_error': max_error,
                        'rotation_determinant': float(np.linalg.det(expected[:3,:3])),
                        'passed': state_error < 2e-6 and max_error < 2e-6}
    return result
