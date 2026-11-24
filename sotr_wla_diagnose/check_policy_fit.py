"""Teacher-forced prediction check. Never applies an action to a simulator."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
from websockets.sync.client import connect
from oracle import pose_error, teacher_actions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--port', type=int, default=8600)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    report_path = args.output / 'policy_fit.json'
    sys.path.insert(0, str(args.root / 'unifolm-wla/model_server/tools'))
    import msgpack_numpy as codec
    try:
        ws = connect(f'ws://127.0.0.1:{args.port}', open_timeout=3,
                     max_size=64*1024*1024, ping_interval=None)
    except (OSError, TimeoutError) as error:
        report_path.write_text(json.dumps({'complete': False, 'skipped': True,
            'reason': str(error), 'robot_controlled': False}, indent=2))
        print('POLICY_FIT_SKIPPED: trained WBT server is unavailable', flush=True)
        return
    with ws:
        metadata = codec.unpackb(ws.recv(timeout=15))
        if metadata.get('env') != 'sotr_g1_inspire_wbt_v1' or not metadata.get('sotr_adapter'):
            report_path.write_text(json.dumps({'complete': False, 'skipped': True,
                'reason': 'Endpoint has no SOTR adapter', 'metadata': metadata,
                'robot_controlled': False}, indent=2))
            print('POLICY_FIT_SKIPPED: endpoint is not the trained SOTR adapter', flush=True)
            return
        data_path = args.root / 'datasets/wheel_v1'
        with np.load(data_path / 'samples.npz', allow_pickle=False) as data:
            samples = {k: data[k].copy() for k in data.files}
        n = len(samples['time_s'])
        if n < 30:
            raise ValueError('Teacher trajectory is too short')
        selected = sorted(set(range(0, n-29, 30)) | {n-30})
        report = {'complete': False, 'skipped': False, 'metadata': metadata,
                  'robot_controlled': False, 'independent_validation': False,
                  'source': 'recorded training trajectory, measured state + rendered images',
                  'rows': []}
        report_path.write_text(json.dumps(report, indent=2))
        prediction_rows = {}
        for frame in selected:
            state = samples['state'][frame]
            obs = {'instruction': 'Grasp the steering wheel with both hands.', 'unnorm_key': 'UnifoLM_WBT',
                   'observation.state.left_ee_6d': state[0:9],
                   'observation.state.left_fig6d': state[10:16],
                   'observation.state.right_ee_6d': state[16:25],
                   'observation.state.right_fig6d': state[26:32],
                   'observation.state.lower_body': np.r_[state[48:54], state[54:60], state[32:35]],
                   'observation.state.base_inertial': state[41:47]}
            for camera in ('cam_left_high', 'cam_left_wrist', 'cam_right_wrist'):
                with Image.open(data_path / 'frames' / f'{frame:06d}_{camera}.png') as image:
                    rgb = np.asarray(image.convert('RGB'))
                if rgb.shape != (320, 448, 3):
                    raise ValueError('Invalid recorded camera image')
                obs['observation.images.' + camera] = np.ascontiguousarray(rgb[..., ::-1])
            ws.send(codec.packb({'type': 'get_action', 'obs': obs}))
            response = ws.recv(timeout=120)
            if isinstance(response, str):
                raise RuntimeError(response)
            predicted = codec.unpackb(response)
            expected = teacher_actions(samples, frame)
            for key in expected:
                value = np.asarray(predicted[key])
                if value.shape != expected[key].shape or not np.isfinite(value).all():
                    raise ValueError('Invalid predicted ' + key)
                prediction_rows.setdefault(key, []).append(value[0])
            row = {'frame': frame, 'time_s': float(samples['time_s'][frame]), 'horizons': {}}
            for point in (0, 5, 15, 29):
                errors = {}
                for side in ('left', 'right'):
                    value = predicted[f'action.{side}_ee_rpy'][0, point]
                    rotation = Rotation.from_euler('xyz', value[3:]).as_matrix()
                    ee = np.r_[value[:3], rotation[:, 0], rotation[:, 1]]
                    error = pose_error(ee, samples['target_' + side + '_ee'][frame+point])
                    error['hand_mae_native'] = float(np.mean(abs(
                        predicted[f'action.{side}_fig6d'][0, point] -
                        samples['target_' + side + '_hand'][frame+point])))
                    errors[side] = error
                errors['waist_yaw_error_deg'] = float(np.rad2deg(abs(
                    predicted['action.lower_body'][0, point, 12] -
                    samples['target_waist'][frame+point, 0])))
                row['horizons'][str(point)] = errors
            report['rows'].append(row)
            report_path.write_text(json.dumps(report, indent=2))
            print('POLICY_FIT_FRAME', frame, row['horizons']['5'], flush=True)
        report['summary'] = {}
        for point in (0, 5, 15, 29):
            result = {}
            for side in ('left', 'right'):
                values = [row['horizons'][str(point)][side]['position_mm'] for row in report['rows']]
                result[side] = {'position_median_mm': float(np.median(values)),
                                'position_p95_mm': float(np.percentile(values, 95)),
                                'position_max_mm': float(np.max(values))}
            report['summary'][str(point)] = result
        report['complete'] = True
        report_path.write_text(json.dumps(report, indent=2))
        np.savez_compressed(args.output / 'policy_predictions.npz', frames=np.asarray(selected),
                            **{key: np.asarray(value) for key, value in prediction_rows.items()})
        print('POLICY_FIT_COMPLETE', len(selected), 'recorded observations; no action applied', flush=True)


if __name__ == '__main__':
    main()
