"""Run Unitree's offline episode evaluator on the published Dex1 or WBT data."""
import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tarfile
import traceback
import zipfile

UNITREE_REVISION = '0a1aa87be8f775c7883fcd27216e3666ac18a8c5'
DATASET = 'unitreerobotics/G1_Dex1_HangCup'
DATASET_REVISION = '8a1ba167900a5260e68c8c2a16ff7278fc428a92'
SOURCE_NAME = 'UnifoLM_G1_Dex1'
PROFILES = {
    'dex1': {'dataset':DATASET, 'revision':DATASET_REVISION, 'source_name':SOURCE_NAME,
             'config_name':'UnifoLM_G1_Dex1_Dataset', 'data_folder':'UnifoLM_G1_Dex1_Dataset',
             'download_gb':8.8, 'max_frames':900, 'run_prefix':'wla_unitree_reference_',
             'archive':'sotr_wla_unitree_reference_result.zip'},
    'wbt-inspire': {
        'dataset':'unitreerobotics/G1_WBT_Inspire_Supermarket_Shelf_Organizing',
        'revision':'e950fe7d1ae5be06ad54e44ba57865acda23926c', 'source_name':'UnifoLM_WBT',
        'config_name':'UnifoLM_WBT_Dataset', 'data_folder':'UnifoLM_WBT_Dataset',
        'download_gb':12.3, 'max_frames':1800, 'run_prefix':'wla_unitree_wbt_reference_',
        'archive':'sotr_wla_unitree_wbt_reference_result.zip'},
}
EVALUATOR = 'examples.unifolm_wla.eval_files.unitree.eval_local_episode'
EVALUATOR_FILE = 'examples/unifolm_wla/eval_files/unitree/eval_local_episode.py'


def base_identity(base, source_name=SOURCE_NAME):
    """Inspect safetensors metadata without allocating the model or modifying files."""
    import yaml
    checkpoint = base/'checkpoints/model.safetensors'
    for file in [checkpoint, base/'config.yaml', base/'dataset_statistics.json', base/'tokenizer/config.json']:
        if not file.is_file():
            raise FileNotFoundError(file)
    with checkpoint.open('rb') as stream:
        size = struct.unpack('<Q', stream.read(8))[0]
        if not 2 <= size <= 64*1024*1024:
            raise ValueError('Invalid safetensors header size')
        header = json.loads(stream.read(size))
    if not header or any('lora_' in name.lower() for name in header):
        raise ValueError('Expected complete base weights without LoRA tensors')
    config = yaml.safe_load((base/'config.yaml').read_text())
    if config.get('trainer', {}).get('lora', {}).get('enabled'):
        raise ValueError('Base checkpoint config enables LoRA')
    statistics = json.loads((base/'dataset_statistics.json').read_text())
    if source_name not in statistics:
        raise ValueError('Base checkpoint has no normalization statistics for '+source_name)
    return {'checkpoint':str(checkpoint), 'checkpoint_bytes':checkpoint.stat().st_size,
            'tensor_count':len(header)-int('__metadata__' in header), 'lora_used':False,
            'config_sha256':hashlib.sha256((base/'config.yaml').read_bytes()).hexdigest(),
            'statistics_sha256':hashlib.sha256((base/'dataset_statistics.json').read_bytes()).hexdigest()}


def export_official_source(repo, output):
    """Export a committed revision; local server adapters cannot enter this tree."""
    archive = output/'official_source.tar'
    with archive.open('wb') as stream:
        subprocess.run(['git','-C',str(repo),'archive','--format=tar',UNITREE_REVISION],
                       stdout=stream,check=True)
    target = output/'official_source'
    target.mkdir()
    with tarfile.open(archive) as contents:
        contents.extractall(target,filter='data')
    archive.unlink()
    return target


def prepare_config(source, data, cache, output, profile='dex1'):
    import yaml
    raw = yaml.safe_load((source/'unifolm_wla/dataloader/multi_source_dataset/configs/unitree.yaml').read_text())
    selected = next(item.copy() for item in raw['datasets'] if item['name']==PROFILES[profile]['config_name'])
    # Retain the official schema, camera order, image size and normalization.
    selected['precollected_stats_path'] = str(source/'unifolm_wla/dataloader/multi_source_dataset/stats')
    raw['datasets'] = [selected]
    raw['data_base'] = str(data)
    raw['cache_dir'] = str(cache)
    path = output/'unitree_reference.yaml'
    path.write_text(yaml.safe_dump(raw,sort_keys=False),encoding='utf-8')
    return path


def finger_channel_names(features):
    """LeRobot load_info converts JSON shape lists into tuples."""
    result = {}
    for side in ('left','right'):
        feature = features['action.'+side+'_fig6d']
        names = feature.get('names')
        if (tuple(feature['shape']) != (6,) or not isinstance(names,(list,tuple))
                or len(names) != 6):
            raise ValueError('Expected six named finger channels for '+side)
        result[side] = list(names)
    return result


def check_dataset(source, config, base, output, source_name=SOURCE_NAME):
    """Use the vendor loader before spending minutes loading model weights."""
    import numpy as np
    import torchvision.transforms.functional as TF
    sys.path.insert(0,str(source))
    from unifolm_wla.dataloader.multi_source_dataset.config import load_config
    from unifolm_wla.dataloader.multi_source_dataset.single_source_dataset import create_single_source_dataset
    training = load_config(config)
    dataset = create_single_source_dataset(training.datasets[0],training)
    sample = dataset[0]
    stats = json.loads((base/'dataset_statistics.json').read_text())[source_name]
    for field in ('action','state'):
        mask = np.asarray(sample[field+'_mask'],dtype=bool)
        for parameter in ('offset','scale'):
            actual = getattr(dataset,'_'+field+'_norm_'+parameter)
            expected = np.asarray(stats[field][parameter])
            if not np.allclose(actual[mask],expected[mask],rtol=1e-5,atol=1e-6):
                raise ValueError('Official dataset/checkpoint normalization differs: '+field+'.'+parameter)
    roles = [role for role in sample['images'] if sample['image_mask'].get(role,False)]
    if roles != ['head_left','cam_wrist_left','cam_wrist_right']:
        raise ValueError('Expected all three official camera streams, got '+str(roles))
    for role in roles:
        TF.to_pil_image(sample['images'][role]).save(output/('initial_'+role+'.png'))
    metadata = dataset._datasets[0].meta
    episode = metadata.episodes[0]
    result = {'task':sample['task'],'image_roles':roles,'normalization_matches_checkpoint':True,
              'episode_frames':int(episode['dataset_to_index']-episode['dataset_from_index'])}
    if source_name == 'UnifoLM_WBT':
        action_mask = np.asarray(sample['action_mask'],dtype=bool)
        state_mask = np.asarray(sample['state_mask'],dtype=bool)
        if not (action_mask[7:13].all() and action_mask[20:26].all()
                and state_mask[10:16].all() and state_mask[26:32].all()):
            raise ValueError('WBT sample must enable all 12 hand action/state channels')
        result['finger_channels'] = finger_channel_names(metadata.features)
        result['action_mask'] = action_mask.tolist()
        result['state_mask'] = state_mask.tolist()
    return result


def run_logged(command, cwd, log):
    child = None
    with log.open('w',encoding='utf-8') as stream:
        try:
            child = subprocess.Popen(command,cwd=cwd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                                     text=True,errors='replace')
            for line in child.stdout:
                print(line,end='',flush=True)
                stream.write(line)
                stream.flush()
            return child.wait()
        finally:
            if child is not None and child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()


def collect(output, destination):
    destination.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(destination,'w',zipfile.ZIP_DEFLATED) as archive:
        for file in sorted(output.iterdir()):
            if file.is_file() and file.suffix in {'.json','.yaml','.log','.txt','.png','.npz'}:
                archive.write(file,output.name+'/'+file.name)
    print('UNITREE_REFERENCE_ARCHIVE',destination,'bytes=',destination.stat().st_size,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--gpu',type=int,default=0)
    parser.add_argument('--profile',choices=PROFILES,default='dex1')
    parser.add_argument('--max-frames',type=int)
    args = parser.parse_args()
    profile = PROFILES[args.profile]
    if args.max_frames is None:
        args.max_frames = profile['max_frames']
    if args.gpu < 0 or not 30 <= args.max_frames <= 1800:
        parser.error('Use a nonnegative GPU index and 30..1800 frames')
    root = args.root.resolve()
    output = root/'logs'/(profile['run_prefix']+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    output.mkdir(parents=True)
    report = {'status':'STARTING','test':'official recorded-episode evaluation',
              'closed_loop_robot_test':False,'training':False,'custom_scene_used':False,
              'unitree_revision':UNITREE_REVISION,'profile':args.profile,'dataset':profile['dataset'],
              'dataset_revision':profile['revision'],'source_name':profile['source_name'],
              'episode_index':0,'max_frames':args.max_frames,'gpu':args.gpu}
    exit_code = 1
    try:
        for key in ['PYTHONPATH','LD_LIBRARY_PATH']:
            os.environ.pop(key,None)
        os.environ.update(CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES=str(args.gpu),
                          HF_HOME=str(root/'cache/huggingface'),TORCH_HOME=str(root/'cache/torch'),
                          TRITON_CACHE_DIR=str(root/'cache/triton'),XDG_CACHE_HOME=str(root/'cache'),
                          HF_DATASETS_CACHE=str(root/'cache/unitree_reference/hf_datasets'),
                          MPLCONFIGDIR=str(root/'cache/matplotlib'),MPLBACKEND='Agg',
                          TOKENIZERS_PARALLELISM='false',PYTHONNOUSERSITE='1',
                          TMPDIR=str(root/'tmp'),WANDB_MODE='disabled')
        for key in ['HF_HOME','TORCH_HOME','TRITON_CACHE_DIR','HF_DATASETS_CACHE','MPLCONFIGDIR','TMPDIR']:
            Path(os.environ[key]).mkdir(parents=True,exist_ok=True)
        memory = subprocess.check_output(['nvidia-smi','--id='+str(args.gpu),
            '--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True)
        if int(memory.strip()) < 18000:
            raise RuntimeError('Selected GPU has less than 18000 MiB free; stop your previous WLA job first')
        base = root/'models/UnifoLM-WLA-1.0-Base'
        report['model'] = base_identity(base,profile['source_name'])
        print('BASE_CHECKPOINT_NO_LORA',report['model'],flush=True)
        source = export_official_source(root/'unifolm-wla',output)
        report['evaluator_sha256'] = hashlib.sha256((source/EVALUATOR_FILE).read_bytes()).hexdigest()
        data = root/'datasets/unitree_reference'
        from huggingface_hub import snapshot_download
        print('DOWNLOADING_OFFICIAL_DATASET',profile['dataset'],
              '~'+str(profile['download_gb'])+' GB; existing weights reused',flush=True)
        snapshot_download(profile['dataset'],repo_type='dataset',revision=profile['revision'],
                          local_dir=str(data/profile['data_folder']/profile['dataset'].split('/')[-1]),max_workers=4)
        config = prepare_config(source,data,root/'cache/unitree_reference',output,args.profile)
        report['dataset_check'] = check_dataset(source,config,base,output,profile['source_name'])
        print('OFFICIAL_DATASET_CHECK_OK',report['dataset_check'],flush=True)
        evaluator_args = ['--ckpt_path',str(base/'checkpoints/model.safetensors'),
                   '--base_vlm',str(base/'tokenizer'),'--data_config_path',str(config),
                   '--source_idx','0','--source_name',profile['source_name'],'--task_idx','0','--episode_idx','0',
                   '--stride','30','--max_frames',str(args.max_frames),'--use_bf16','--save_dir',str(output)]
        command = [sys.executable,'-u','-m',EVALUATOR,*evaluator_args]
        if args.profile == 'wbt-inspire':
            metadata_path = output/'dataset_check.json'
            metadata_path.write_text(json.dumps(report['dataset_check'],indent=2),encoding='utf-8')
            command = [sys.executable,'-u',str(Path(__file__).with_name('unitree_reference_observer.py')),
                       '--official-source',str(source),'--output',str(output),
                       '--frames',str(min(args.max_frames,report['dataset_check']['episode_frames'])),
                       '--',*evaluator_args]
        report['command'] = command
        print('RUNNING_UNCHANGED_UNITREE_EVALUATOR',flush=True)
        exit_code = run_logged(command,source,output/'evaluation.log')
        expected = [output/'episode0000_abs.png',output/'episode0000_rel.png']
        if args.profile == 'wbt-inspire':
            expected += [output/'episode0000_hands.png',output/'episode0000_wbt_metrics.json',
                         output/'episode0000_actions.npz']
        if exit_code or not all(path.is_file() for path in expected):
            raise RuntimeError('Official evaluator did not finish; inspect evaluation.log')
        report['status'] = 'UNITREE_REFERENCE_EVALUATION_COMPLETE'
        if args.profile == 'wbt-inspire':
            report['wbt_metrics'] = json.loads((output/'episode0000_wbt_metrics.json').read_text())
        report['interpretation'] = 'Offline prediction error on recorded observations; no physical task-success measurement'
        print(report['status'],flush=True)
    except KeyboardInterrupt:
        report['status'] = 'INTERRUPTED'
        exit_code = 130
    except Exception:
        report['status'] = 'FAILED'
        report['error'] = traceback.format_exc()
        print(report['error'],flush=True)
        exit_code = 1
    finally:
        (output/'report.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
        collect(output,Path('/home/guba_av/IsaacLab/Archive_from_PC')/profile['archive'])
    return exit_code


if __name__=='__main__':
    raise SystemExit(main())
