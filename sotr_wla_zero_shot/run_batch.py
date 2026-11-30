"""One recorded physical replay, then at most five closed-loop base-model trials."""
import argparse
from datetime import datetime
import json
import hashlib
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

from collect_result import collect
from video import make_video


def tee_run(command, logfile, env):
    print('STARTING', Path(logfile).name, flush=True)
    with Path(logfile).open('w') as log:
        child = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 text=True, errors='replace', env=env)
        try:
            for line in child.stdout:
                print(line, end='', flush=True)
                log.write(line)
            return child.wait()
        finally:
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--gui', action='store_true')
    parser.add_argument('--trials', type=int, default=5)
    parser.add_argument('--duration', type=float, default=60.)
    parser.add_argument('--port', type=int, default=8610)
    parser.add_argument('--reuse-server', action='store_true',help='Use a verified local endpoint without owning its process')
    args = parser.parse_args()
    if not 1 <= args.trials <= 5 or not 3 <= args.duration <= 120:
        parser.error('Use 1..5 trials and 3..120 simulation seconds')
    root = args.root.resolve()
    package = Path(__file__).resolve().parent
    case = json.loads((package / 'case.json').read_text())
    run = root / 'logs' / ('wla_zero_shot_wood_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    run.mkdir(parents=True, exist_ok=False)
    (root / 'logs/wla_zero_shot_latest.json').write_text(json.dumps({'run': str(run)}, indent=2))
    (run / 'case.json').write_text(json.dumps(case, indent=2))
    report = {'run': str(run), 'object': case['object'], 'requested_trials': args.trials,
              'policy_duration_s': args.duration, 'lora_used': False,
              'initial_conditions': 'same recorded robot pose and catalog object pose in every trial',
              'new_scenes_generalization_test': False,
              'manual_grasp_and_release_review_required': True, 'trials': []}
    sim_python = root / 'envs/sotr_humanoid/bin/python'
    wla_python = root / 'envs/unifolm_wla/bin/python'
    env = os.environ.copy()
    for name in ['PYTHONPATH', 'LD_LIBRARY_PATH', 'CUDA_VISIBLE_DEVICES']:
        env.pop(name, None)
    server = None
    server_log = None
    exit_code = 1
    try:
        manifest = json.loads((package / 'package_manifest.json').read_text())
        for relative, expected_hash in manifest['files'].items():
            file = package / relative
            if not file.is_file() or hashlib.sha256(file.read_bytes()).hexdigest() != expected_hash:
                raise RuntimeError('Package is incomplete or modified: ' + relative)
        for path in [sim_python, wla_python, root / 'scene_and_example_trajectory/scene.usda',
                     root / 'models/UnifoLM-WLA-1.0-Base/checkpoints/model.safetensors',
                     root / 'unifolm-wla/model_server/action_server_wbc_msgpack_unitree.py']:
            if not path.is_file():
                raise FileNotFoundError(path)
        from zero_shot_contract import require_server_parity
        parity = require_server_parity(root)
        report['server_parity_check'] = str(parity)
        (run/'server_parity_check.json').write_bytes(parity.read_bytes())
        if args.reuse_server:
            check = subprocess.run([str(wla_python),str(package/'request_actions.py'),'--root',str(root),
                                    '--port',str(args.port),'--check'],env=env,
                                   text=True,capture_output=True,timeout=60)
            (run/'endpoint_preflight.log').write_text(check.stdout+check.stderr)
            if check.returncode:
                raise RuntimeError('External endpoint verification failed; physics was not started')
        else:
            with socket.socket() as port_check:
                port_check.bind(('127.0.0.1', args.port))
            gpu = subprocess.run(['nvidia-smi', '--id=' + os.environ.get('SOTR_INFERENCE_GPU', '0'),
                                  '--query-gpu=memory.free', '--format=csv,noheader,nounits'],
                                 text=True, capture_output=True, check=True)
            if int(gpu.stdout.strip()) < 18000:
                raise RuntimeError('Inference GPU has less than 18000 MiB free. Stop the previous WLA server/training first.')
        from camera_rig import require_render_check,load_render_check
        render_check = require_render_check(root)
        report['camera_render_check'] = str(render_check)
        saved_render_check = run / 'camera_render_check.json'
        saved_render_check.write_bytes(render_check.read_bytes())
        calibration = load_render_check(saved_render_check)
        report['camera_rig_signature'] = calibration['rig_signature']
        report['camera_render_check_sha256'] = calibration['source_sha256']
        print('COMPACT_CAMERA_RENDER_CHECK_CONFIRMED',render_check,flush=True)

        def simulation(mode, directory, reference=None):
            command = [str(sim_python), '-u', str(package / 'run_case.py'), '--root', str(root),
                       '--mode', mode, '--output', str(directory), '--duration', str(args.duration),
                       '--port', str(args.port), '--chunk-steps', '5',
                       '--camera-render-check', str(saved_render_check)]
            if args.gui:
                command.append('--gui')
            if reference:
                command.extend(['--reference', str(reference)])
            return tee_run(command, run / (directory.name + '.log'), env)

        expert = run / 'expert'
        code = simulation('expert', expert)
        if not (expert / 'result.json').exists():
            raise RuntimeError('Expert process produced no result; inspect expert.log')
        reference = json.loads((expert / 'result.json').read_text())
        report['expert'] = reference
        if code or not reference.get('complete') or not reference.get('reference_valid'):
            report['status'] = 'EXPERT_CASE_NOT_VALIDATED; base-model trials skipped'
            print(report['status'], flush=True)
            return 2

        print('EXPERT_PHYSICAL_TRANSFER_CONFIRMED', reference['goal_xyz_m'], flush=True)
        if not args.reuse_server:
            print('LOADING_BASE_MODEL_WITHOUT_LORA', flush=True)
            server_log = (run / 'server.log').open('w')
            server = subprocess.Popen(['bash', str(package / 'run_server.sh'), '--port', str(args.port)],
                                      stdout=server_log, stderr=subprocess.STDOUT, env=env)
        deadline = time.monotonic() + 1200
        last_notice = 0.
        while True:
            if server is not None and server.poll() is not None:
                raise RuntimeError('Base server exited; inspect server.log')
            if time.monotonic() > deadline:
                raise TimeoutError('Base server did not start within 20 minutes')
            try:
                with socket.create_connection(('127.0.0.1', args.port), timeout=1):
                    pass
                break
            except OSError:
                if time.monotonic() - last_notice >= 30:
                    print('WAITING_FOR_BASE_MODEL; log:', run / 'server.log', flush=True)
                    last_notice = time.monotonic()
                time.sleep(2)
        check = subprocess.run([str(wla_python), str(package / 'request_actions.py'), '--root', str(root),
                                '--port', str(args.port), '--check'], env=env,
                               text=True, capture_output=True, timeout=60)
        (run / 'endpoint_check.log').write_text(check.stdout + check.stderr)
        print(check.stdout, flush=True)
        if check.returncode:
            raise RuntimeError('Endpoint is not the expected adapter-free base model')

        for trial in range(1, args.trials + 1):
            print(f'BASE_POLICY_TRIAL {trial}/{args.trials}', flush=True)
            directory = run / f'policy_{trial:02d}'
            code = simulation('policy', directory, expert / 'result.json')
            if not (directory / 'result.json').exists():
                raise RuntimeError(f'Trial {trial} produced no result')
            result = json.loads((directory / 'result.json').read_text())
            report['trials'].append(result)
            if code or not result.get('complete'):
                report['status'] = 'INCOMPLETE_POLICY_RUN; remaining trials skipped'
                print(report['status'], flush=True)
                return 3
        report['status'] = 'BASE_POLICY_TEST_COMPLETE'
        report['geometry_passes'] = sum(bool(t['geometric_success']) for t in report['trials'])
        print('BASE_POLICY_TEST_COMPLETE', report['geometry_passes'], '/', len(report['trials']),
              'geometry checks; inspect videos for grasp/release', flush=True)
        exit_code = 0
    except KeyboardInterrupt:
        report['status'] = 'INTERRUPTED'
        print('INTERRUPTED; packaging existing diagnostics', flush=True)
        exit_code = 130
    except Exception as error:
        import traceback
        report['status'] = 'FAILED'
        report['error'] = traceback.format_exc()
        print(report['error'], flush=True)
        exit_code = 1
    finally:
        if server is not None and server.poll() is None:
            server.terminate()
            try:
                server.wait(timeout=15)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()
        if server_log is not None:
            server_log.close()
        for directory in [run / 'expert'] + sorted(run.glob('policy_*')):
            try:
                path = make_video(directory, 1. if directory.name == 'expert' else 6.)
                if path:
                    print('VIDEO_READY', path, flush=True)
            except Exception as error:
                report.setdefault('video_errors', []).append(str(error))
        (run / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
        collect(root, run)
    return exit_code


if __name__ == '__main__':
    raise SystemExit(main())
