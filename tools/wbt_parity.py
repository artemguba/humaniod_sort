"""Compare native Unitree inference with the real WBT websocket, then optional physics."""
import argparse
import asyncio
from datetime import datetime
import importlib
import json
import os
from pathlib import Path
import random
import socket
import sys
import threading
import traceback
import zipfile
import numpy as np
try:
    from .unitree_reference import (PROFILES,base_identity,export_official_source,prepare_config,
                                    check_dataset,run_logged)
except ImportError:
    from unitree_reference import (PROFILES,base_identity,export_official_source,prepare_config,
                                   check_dataset,run_logged)


def compare_inputs(reference: dict, actual: dict) -> dict:
    """Explain exact differences between two input_summary() results.

    Equality remains strict: the maximum state error is diagnostic, not a
    tolerance. Invalid/nonfinite states fail even when both contain NaN.
    None means the state error could not be computed safely.
    """
    different_fields = []
    state_max_abs_error = None

    def equal_values(expected, received):
        try:
            return bool(np.array_equal(expected,received))
        except (TypeError,ValueError):
            return False

    # Metadata and masks are compared by value and shape, without broadcasting.
    fields = ('lang','arm_type','robot_type','image_roles','state_mask','action_mask')
    for field in fields:
        if field not in reference or field not in actual or not equal_values(reference[field],actual[field]):
            different_fields.append(field)

    # State must be a nonempty, finite, one-dimensional real numeric vector.
    state_equal = False
    if 'state' in reference and 'state' in actual:
        try:
            expected = np.asarray(reference['state'])
            received = np.asarray(actual['state'])
            valid = (expected.ndim == received.ndim == 1 and expected.size > 0
                     and expected.shape == received.shape
                     and expected.dtype.kind in 'iuf' and received.dtype.kind in 'iuf'
                     and np.isfinite(expected).all() and np.isfinite(received).all())
            if valid:
                state_equal = bool(np.array_equal(expected,received))
                with np.errstate(over='ignore',invalid='ignore'):
                    error = np.max(np.abs(expected.astype(np.float64)-received.astype(np.float64)))
                if np.isfinite(error):
                    state_max_abs_error = float(error)
        except (TypeError,ValueError,OverflowError):
            pass
    if not state_equal:
        different_fields.append('state')

    # Check the count before zip so an extra/missing camera cannot be ignored.
    expected_images = reference.get('images')
    received_images = actual.get('images')
    if not isinstance(expected_images,(list,tuple)) or not isinstance(received_images,(list,tuple)):
        different_fields.append('images')
    else:
        if len(expected_images) != len(received_images):
            different_fields.append('images.length')
        for index,(expected,received) in enumerate(zip(expected_images,received_images)):
            prefix = f'images[{index}]'
            if not isinstance(expected,dict) or not isinstance(received,dict):
                different_fields.append(prefix)
                continue
            names = ['shape','sha256']+sorted((set(expected)|set(received))-{'shape','sha256'})
            for name in names:
                if name not in expected or name not in received or not equal_values(expected[name],received[name]):
                    different_fields.append(prefix+'.'+name)

    # Preserve the old whole-dictionary check if a future summary gains fields.
    known = set(fields)|{'state','images'}
    for field in sorted((set(reference)|set(actual))-known):
        if field not in reference or field not in actual or not equal_values(reference[field],actual[field]):
            different_fields.append(field)

    return {'passed':not different_fields,'different_fields':different_fields,
            'state_max_abs_error':state_max_abs_error}


def observations(sample,raw,keys):
    """Only current state/images and instruction; no recorded future actions."""
    state = np.asarray(sample['state_unnorm'],dtype=np.float32)
    obs = {'unnorm_key':'UnifoLM_WBT','instruction':sample['task'],'_sotr_debug':True,
           'observation.state.left_ee_6d':state[0:9].copy(),
           'observation.state.right_ee_6d':state[16:25].copy(),
           'observation.state.left_fig6d':state[10:16].copy(),
           'observation.state.right_fig6d':state[26:32].copy(),
           'observation.state.lower_body':np.r_[state[48:54],state[54:60],state[32:35]],
           'observation.state.base_inertial':state[41:47].copy()}
    for output,key in zip(('cam_left_high','cam_left_wrist','cam_right_wrist'),keys):
        rgb = raw[key].detach().cpu().numpy()
        if rgb.ndim != 3 or rgb.shape[0] != 3:
            raise ValueError('Expected current CHW camera tensor: '+key)
        rgb = np.rint(np.clip(rgb.transpose(1,2,0),0,1)*255).astype(np.uint8)
        obs['observation.images.'+output] = np.ascontiguousarray(rgb[...,::-1])
    return obs


def output_errors(reference,result,state,official,norm):
    from scipy.spatial.transform import Rotation
    native = official.unnormalize(reference,norm['action_offset'],norm['action_scale'])
    absolute = official.relative_to_absolute_ee(state,native)
    errors = {}
    for side,offset,slot in [('left',0,slice(7,13)),('right',7,slice(20,26))]:
        actual = np.asarray(result['action.'+side+'_ee_rpy'])[0]
        expected = absolute[:,offset:offset+6]
        errors[side+'_position_m'] = float(np.max(np.abs(actual[:,:3]-expected[:,:3])))
        errors[side+'_rotation_matrix'] = float(np.max(np.abs(
            Rotation.from_euler('xyz',actual[:,3:6]).as_matrix()-Rotation.from_rotvec(expected[:,3:6]).as_matrix())))
        errors[side+'_fingers'] = float(np.max(np.abs(
            np.asarray(result['action.'+side+'_fig6d'])[0]-np.clip(native[:,slot],0,1))))
    lower = np.concatenate([native[:,42:48],native[:,48:54],native[:,26:29]],axis=1)
    errors['lower_body'] = float(np.max(np.abs(np.asarray(result['action.lower_body'])[0]-lower)))
    base = np.concatenate([native[:,32:35],native[:,41:42]],axis=1)
    errors['base_command'] = float(np.max(np.abs(np.asarray(result['action.base_command'])[0]-base)))
    pivot = np.column_stack([base[:,:3],lower[:,12],lower[:,14],lower[:,13],base[:,3]])
    errors['pivot'] = float(np.max(np.abs(np.asarray(result['action.pivot'])[0]-pivot)))
    return errors


class LocalServer:
    """Own exactly one local websocket; stop it without touching other jobs."""
    def __init__(self,server,port):
        self.server,self.port = server,port
        self.ready = threading.Event()
        self.error = None
        self.thread = threading.Thread(target=self._run,daemon=True)

    def _run(self):
        try:
            asyncio.run(self._serve())
        except BaseException as error:
            self.error = error
            self.ready.set()

    async def _serve(self):
        from websockets.asyncio.server import serve
        self.loop = asyncio.get_running_loop()
        self.stop = asyncio.Event()
        async with serve(self.server._handler,'127.0.0.1',self.port,compression=None,
                         max_size=128*1024*1024,ping_interval=None,ping_timeout=None) as listener:
            self.port = listener.sockets[0].getsockname()[1]
            self.ready.set()
            await self.stop.wait()

    def start(self):
        self.thread.start()
        if not self.ready.wait(20):
            raise TimeoutError('Comparison websocket did not start')
        if self.error is not None:
            raise self.error

    def close(self):
        if hasattr(self,'loop') and self.loop.is_running():
            self.loop.call_soon_threadsafe(self.stop.set)
        if self.thread.ident is not None:
            self.thread.join(timeout=10)


def package(output,root,with_physics):
    destination = Path('/home/guba_av/IsaacLab/Archive_from_PC/sotr_wla_wbt_parity_result.zip')
    destination.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(destination,'w',zipfile.ZIP_DEFLATED) as archive:
        for file in sorted(output.iterdir()):
            if file.is_file() and file.suffix in {'.json','.log','.png','.yaml','.npz'}:
                archive.write(file,output.name+'/'+file.name)
        physical = destination.with_name('sotr_wla_zero_shot_result.zip')
        if with_physics and physical.is_file():
            with zipfile.ZipFile(physical) as source:
                for item in source.infolist():
                    archive.writestr('physics/'+item.filename,source.read(item))
    print('WBT_PARITY_ARCHIVE',destination,'bytes=',destination.stat().st_size,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--gpu',type=int,default=0)
    parser.add_argument('--physics-gpu',type=int,default=1)
    parser.add_argument('--port',type=int,default=8612)
    parser.add_argument('--samples',type=int,default=12)
    parser.add_argument('--with-physics',action='store_true')
    parser.add_argument('--preflight-only',action='store_true',
                        help='Check files and recorded inputs without loading weights or starting physics')
    parser.add_argument('--physics-duration',type=float,default=60.)
    args = parser.parse_args()
    if not 12 <= args.samples <= 60 or not 3 <= args.physics_duration <= 60:
        parser.error('Use 12..60 samples and 3..60 simulation seconds')
    if min(args.gpu,args.physics_gpu) < 0 or not 1 <= args.port <= 65535:
        parser.error('Use nonnegative GPU indices and port 1..65535')
    if args.with_physics and args.gpu == args.physics_gpu:
        parser.error('Inference and physics must use separate GPUs')
    root = args.root.resolve()
    output = root/'logs'/('wla_wbt_parity_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    output.mkdir(parents=True)
    report = {'comparison_passed':False,'websocket_tested':False,'samples':[],'input_preflight':[],
              'status':'RUNNING','stage':'runtime_preflight','preflight_only':args.preflight_only,
              'training':False,'lora_used':False,'physics_requested':args.with_physics,
              'physics_started':False,'inference_gpu':args.gpu,'physics_gpu':args.physics_gpu,
              'shared_strictly_loaded_model':False,'raw_camera_frames_compared':False,
              'previous_runtime_differences':{'image_size_before':[320,448],'image_size_native':[336,448],
                  'action_dimensions_before':27,'action_dimensions_native':49}}
    active = None
    fresh_physics_archive = False
    exit_code = 1
    def save():
        (output/'report.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    try:
        os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
        os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
        os.environ['MPLBACKEND'] = 'Agg'
        os.environ['HF_HUB_OFFLINE'] = '1'
        os.environ['HF_DATASETS_OFFLINE'] = '1'
        for key,directory in [('HF_HOME','cache/huggingface'),('TORCH_HOME','cache/torch'),
                              ('TRITON_CACHE_DIR','cache/triton'),('XDG_CACHE_HOME','cache'),
                              ('MPLCONFIGDIR','cache/matplotlib'),('TMPDIR','tmp')]:
            path = root/directory;path.mkdir(parents=True,exist_ok=True);os.environ[key] = str(path)
        sys.path.insert(0,str(root/'sotr_wla_zero_shot'))
        if args.with_physics:
            from runtime_check import check_physics_runtime
            report['runtime_preflight'] = check_physics_runtime(root)
            print('PHYSICS_RUNTIME_READY',json.dumps(report['runtime_preflight']),flush=True)
        report['stage'] = 'dataset_preflight'
        profile = PROFILES['wbt-inspire']
        data = root/'datasets/unitree_reference'
        if not (data/profile['data_folder']/profile['dataset'].split('/')[-1]/'meta/info.json').is_file():
            raise FileNotFoundError('The downloaded official WBT Inspire dataset is required')
        base = root/'models/UnifoLM-WLA-1.0-Base'
        report['model'] = base_identity(base,'UnifoLM_WBT')
        source = export_official_source(root/'unifolm-wla',output)
        config_path = prepare_config(source,data,root/'cache/unitree_reference',output,'wbt-inspire')
        report['dataset_check'] = check_dataset(source,config_path,base,output,'UnifoLM_WBT')
        official = importlib.import_module('examples.unifolm_wla.eval_files.unitree.eval_local_episode')
        from unifolm_wla.dataloader.multi_source_dataset.config import load_config
        from unifolm_wla.dataloader.multi_source_dataset.single_source_dataset import create_single_source_dataset
        training = load_config(config_path)
        dataset = create_single_source_dataset(training.datasets[0],training)
        sys.path.insert(0,str(source/'model_server/tools'))
        import msgpack_numpy as codec
        from websockets.sync.client import connect
        from wbt_server import create_server
        from wbt_protocol import input_summary,prepare
        from zero_shot_contract import check_endpoint,comparison_signature
        report['stage'] = 'input_preflight'
        frames = np.linspace(0,min(1800,report['dataset_check']['episode_frames'])-1,args.samples,dtype=int)
        keys = [item.key for item in training.datasets[0].image_keys]
        stats = json.loads((base/'dataset_statistics.json').read_text())['UnifoLM_WBT']
        norm = {field+'_'+parameter:np.asarray(stats[field][parameter],dtype=np.float32)
                for field in ('action','state') for parameter in ('offset','scale')}
        cases = []
        for index,frame in enumerate(frames):
            random.seed(1000+index)
            sample = dataset[int(frame)]
            raw = dataset._datasets[0][int(frame)]
            reference_input = official._build_example_from_sample(sample)
            obs = observations(sample,raw,keys)
            adapted = prepare(obs,norm,'')['example']
            reference_summary,actual_summary = input_summary(reference_input),input_summary(adapted)
            comparison = compare_inputs(reference_summary,actual_summary)
            report['input_preflight'].append({'frame':int(frame),**comparison})
            (output/f'frame_{int(frame):06d}_inputs.json').write_text(json.dumps({
                'reference':reference_summary,'server':actual_summary,'comparison':comparison},indent=2))
            if not comparison['passed']:
                save()
                print('WBT_INPUT_DIFFERENCE',json.dumps(comparison),flush=True)
                for camera,(expected,actual) in enumerate(zip(reference_input['image'],adapted['image'])):
                    expected.save(output/f'frame_{int(frame):06d}_camera{camera}_reference.png')
                    actual.save(output/f'frame_{int(frame):06d}_camera{camera}_server.png')
                fields = ', '.join(comparison['different_fields'])
                raise RuntimeError(f'Input preprocessing differs at frame {frame}: {fields}; model and physics were not started')
            cases.append((int(frame),sample,reference_input,obs))
        report['input_preflight_frames'] = len(cases)
        report['raw_camera_frames_compared'] = True
        print('WBT_INPUT_PREFLIGHT_PASS',len(cases),'frames before loading weights',flush=True)
        if args.preflight_only:
            report['status'] = 'WBT_INPUT_PREFLIGHT_PASS'
            report['stage'] = 'complete'
            return 0
        report['stage'] = 'gpu_preflight'
        import torch
        if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < 18000*1024**2:
            raise RuntimeError('Comparison requires 18000 MiB free on the selected GPU')
        with socket.socket() as check:
            check.bind(('127.0.0.1',args.port))
        report['stage'] = 'model_loading'
        save()
        print('LOADING_ONE_BASE_MODEL_FOR_NATIVE_AND_WEBSOCKET',flush=True)
        model = official.load_model(base/'checkpoints/model.safetensors',base_vlm=str(base/'tokenizer'))
        report['shared_strictly_loaded_model'] = True
        config = argparse.Namespace(ckpt_path=str(base/'checkpoints/model.safetensors'),
                                   instruction='',use_bf16=True,unnorm_key='UnifoLM_WBT')
        server = create_server(config,root,model=model,comparison=True)
        report['signature'] = comparison_signature(root)
        active = LocalServer(server,args.port);active.start()
        report['stage'] = 'inference_comparison'
        def seed(value):
            random.seed(value);np.random.seed(value);torch.manual_seed(value)
        with connect('ws://127.0.0.1:'+str(args.port),open_timeout=15,
                     max_size=128*1024*1024,ping_interval=None) as ws:
            metadata = codec.unpackb(ws.recv(timeout=30));check_endpoint(metadata,root)
            report['endpoint'] = metadata
            report['websocket_tested'] = True
            norm = server._norm_arrays['UnifoLM_WBT']
            for index,(frame,sample,reference_input,obs) in enumerate(cases):
                seed(41000+index)
                reference = np.asarray(model.predict_action([reference_input])['normalized_actions'][0]).copy()
                if index == 0:
                    seed(41000+index)
                    repeat = np.asarray(model.predict_action([reference_input])['normalized_actions'][0])
                    report['native_repeat_max_abs_error'] = float(np.max(np.abs(reference-repeat)))
                    if report['native_repeat_max_abs_error'] > 1e-5:
                        raise RuntimeError('Native inference is not repeatable with the same seed')
                seed(41000+index)
                ws.send(codec.packb({'type':'get_action','obs':obs}))
                reply = ws.recv(timeout=600)
                if isinstance(reply,str):
                    raise RuntimeError(reply)
                result = codec.unpackb(reply)
                debug = result.pop('_sotr_debug')
                actual = np.asarray(debug['normalized_actions'])
                comparison = compare_inputs(input_summary(reference_input),debug['prepared'])
                detail = {'frame':int(frame),'seed':41000+index,
                          'model_inputs_equal':comparison['passed'],'input_comparison':comparison,
                          'normalized_action_max_abs_error':float(np.max(np.abs(reference-actual))),
                          'decoded_action_errors':output_errors(reference,result,np.asarray(sample['state_unnorm']),official,norm)}
                detail['passed'] = bool(detail['model_inputs_equal'] and
                    detail['normalized_action_max_abs_error'] <= 1e-5 and
                    all(value <= 2e-5 for value in detail['decoded_action_errors'].values()))
                report['samples'].append(detail)
                np.savez_compressed(output/f'frame_{int(frame):06d}.npz',reference_normalized=reference,
                                    server_normalized=actual,state=np.asarray(sample['state_unnorm']))
                (output/f'frame_{int(frame):06d}_inputs.json').write_text(json.dumps({
                    'reference':input_summary(reference_input),'server':debug['prepared'],
                    'comparison':comparison},indent=2))
                print('WBT_PARITY_FRAME',json.dumps(detail),flush=True)
                save()
                if not detail['passed']:
                    raise RuntimeError('Server differs from native inference; physics was not started')
        report['comparison_passed'] = True
        report['status'] = 'WBT_SERVER_PARITY_PASS'
        save();print(report['status'],flush=True)
        if args.with_physics:
            report['stage'] = 'physics'
            report['physics_started'] = True
            save()
            physical_archive = Path('/home/guba_av/IsaacLab/Archive_from_PC/sotr_wla_zero_shot_result.zip')
            previous_archive_mtime = physical_archive.stat().st_mtime_ns if physical_archive.is_file() else None
            print('STARTING_ONE_PHYSICS_TRIAL_WITH_THE_VERIFIED_SERVER',flush=True)
            command = ['bash',str(root/'sotr_wla_zero_shot/run.sh'),'--reuse-server','--port',str(args.port),
                       '--gpu',str(args.physics_gpu),'--trials','1','--duration',str(args.physics_duration)]
            try:
                code = run_logged(command,root,output/'physics.log')
            finally:
                fresh_physics_archive = (physical_archive.is_file() and
                    physical_archive.stat().st_mtime_ns != previous_archive_mtime)
            report['physics_exit_code'] = code
            report['fresh_physics_archive'] = fresh_physics_archive
            latest = root/'logs/wla_zero_shot_latest.json'
            if fresh_physics_archive and latest.is_file():
                physics_run = Path(json.loads(latest.read_text())['run'])
                if (physics_run/'report.json').is_file():
                    physical_report = json.loads((physics_run/'report.json').read_text())
                    report['physics'] = {'run':str(physics_run),'status':physical_report.get('status'),
                        'geometric_success':[item.get('geometric_success') for item in physical_report.get('trials',[])],
                        'manual_grasp_and_release_review_required':True}
            if code or not fresh_physics_archive:
                raise RuntimeError('Physics run did not finish; inspect physics.log and the physics archive')
            report['status'] = 'WBT_PARITY_AND_PHYSICS_COMPLETE'
        report['stage'] = 'complete'
        exit_code = 0
    except KeyboardInterrupt:
        report.update(status='INTERRUPTED',failed_stage=report['stage'],error='Interrupted')
        exit_code = 130
    except Exception:
        report.update(status='FAILED',failed_stage=report['stage'])
        report['error'] = traceback.format_exc();print(report['error'],flush=True)
    finally:
        if active is not None:
            active.close()
        save()
        print('WBT_RUN_RESULT',json.dumps({key:report[key] for key in
              ('status','stage','comparison_passed','physics_started')}),flush=True)
        package(output,root,fresh_physics_archive)
    return exit_code


if __name__=='__main__':
    raise SystemExit(main())
