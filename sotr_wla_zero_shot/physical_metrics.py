"""Geometry diagnostics, not a substitute for observing grasp and release."""
import json
from pathlib import Path
import numpy as np


def evaluate_trace(times, poses, velocities, mode, reference=None):
    times, poses, velocities = map(np.asarray, (times, poses, velocities))
    if len(times) < 2 or not all(np.isfinite(x).all() for x in (times, poses, velocities)):
        return {'reference_valid': False, 'geometric_success': False, 'reason': 'missing_or_nonfinite_trace'}
    xyz = poses[:, :3]
    tail = times >= times[-1] - 2.
    final = np.median(xyz[tail], axis=0)
    stable_range = float(np.max(np.linalg.norm(xyz[tail] - final, axis=1)))
    final_speed = float(np.max(np.linalg.norm(velocities[tail, :3], axis=1)))
    lift = float(np.max(xyz[:, 2]) - xyz[0, 2])
    displacement = float(np.linalg.norm(final[:2] - xyz[0, :2]))
    stable = stable_range <= .025 and final_speed <= .08
    supported_height = .3 <= final[2] <= 1.6
    transferred = lift >= .03 and displacement >= .1 and stable and supported_height
    result = {'duration_s': float(times[-1]), 'frames': len(times),
              'initial_xyz_m': xyz[0].tolist(), 'final_xyz_m': final.tolist(),
              'max_lift_m': lift, 'displacement_xy_m': displacement,
              'last_2s_max_position_deviation_m': stable_range,
              'last_2s_max_linear_speed_m_s': final_speed,
              'final_stable': stable, 'manual_grasp_and_release_review_required': True}
    if mode == 'expert':
        result.update(reference_valid=bool(transferred), geometric_success=bool(transferred),
                      goal_xyz_m=final.tolist(),
                      reason='physical_transfer_observed' if transferred else 'expert_transfer_not_confirmed')
    else:
        if not reference or not reference.get('reference_valid'):
            raise ValueError('Invalid reference')
        error = float(np.linalg.norm(final - np.asarray(reference['goal_xyz_m'])))
        result.update(reference_valid=True, goal_xyz_m=reference['goal_xyz_m'],
                      target_error_m=error,
                      geometric_success=bool(transferred and error <= .08),
                      reason='geometry_criterion_only; inspect video for grasp and release')
    return result


def write_result(output, trace, mode, case, reference, complete, error=None):
    output = Path(output)
    result = {'mode': mode, 'object': case['object'], 'episode': case['source_episode'],
              'complete': bool(complete), 'lora_used': False,
              'reference_valid': False, 'geometric_success': False,
              'manual_grasp_and_release_review_required': True}
    if trace:
        times = np.asarray([x[0] for x in trace])
        poses = np.asarray([x[1] for x in trace])
        velocities = np.asarray([x[2] for x in trace])
        joints = np.asarray([x[3] for x in trace])
        np.savez_compressed(output / 'physical_trace.npz', time_s=times,
                            object_pose_xyzw=poses, object_velocity=velocities,
                            robot_joint_positions=joints)
        result.update(evaluate_trace(times, poses, velocities, mode, reference))
    if not complete:
        result.update(reference_valid=False, geometric_success=False, error=error)
    (output / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
    print('PHYSICAL_RESULT', json.dumps(result), flush=True)
    return result
