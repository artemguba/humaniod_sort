"""Run Unitree's unchanged offline episode evaluator on the published Dex1 data."""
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
EVALUATOR = 'examples.unifolm_wla.eval_files.unitree.eval_local_episode'
EVALUATOR_FILE = 'examples/unifolm_wla/eval_files/unitree/eval_local_episode.py'


def base_identity(base):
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
    if SOURCE_NAME not in statistics:
        raise ValueError('Base checkpoint has no Dex1 normalization statistics')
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


def prepare_config(source, data, cache, output):
    import yaml
    raw = yaml.safe_load((source/'unifolm_wla/dataloader/multi_source_dataset/configs/unitree.yaml').read_text())
    dex1 = next(item.copy() for item in raw['datasets'] if item['name']=='UnifoLM_G1_Dex1_Dataset')
    # Retain the official schema, camera order, image size and normalization.
    dex1['precollected_stats_path'] = str(source/'unifolm_wla/dataloader/multi_source_dataset/stats')
    raw['datasets'] = [dex1]
    raw['data_base'] = str(data)
    raw['cache_dir'] = str(cache)
    path = output/'unitree_reference.yaml'
    path.write_text(yaml.safe_dump(raw,sort_keys=False),encoding='utf-8')
    return path


def check_dataset(source, config, base, output):
    """Use the vendor loader before spending minutes loading model weights."""
    import numpy as np
    import torchvision.transforms.functional as TF
    sys.path.insert(0,str(source))
    from unifolm_wla.dataloader.multi_source_dataset.config import load_config
    from unifolm_wla.dataloader.multi_source_dataset.single_source_dataset import create_single_source_dataset
    training = load_config(config)
    dataset = create_single_source_dataset(training.datasets[0],training)
    sample = dataset[0]
    stats = json.loads((base/'dataset_statistics.json').read_text())[SOURCE_NAME]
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
    episode = dataset._datasets[0].meta.episodes[0]
    return {'task':sample['task'],'image_roles':roles,'normalization_matches_checkpoint':True,
            'episode_frames':int(episode['dataset_to_index']-episode['dataset_from_index'])}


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
            if file.is_file() and file.suffix in {'.json','.yaml','.log','.txt','.png'}:
                archive.write(file,output.name+'/'+file.name)
    print('UNITREE_REFERENCE_ARCHIVE',destination,'bytes=',destination.stat().st_size,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--gpu',type=int,default=0)
    parser.add_argument('--max-frames',type=int,default=900)
    args = parser.parse_args()
    if args.gpu < 0 or not 30 <= args.max_frames <= 1800:
        parser.error('Use a nonnegative GPU index and 30..1800 frames')
    root = args.root.resolve()
    output = root/'logs'/('wla_unitree_reference_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    output.mkdir(parents=True)
    report = {'status':'STARTING','test':'official recorded-episode evaluation',
              'closed_loop_robot_test':False,'training':False,'custom_scene_used':False,
              'unitree_revision':UNITREE_REVISION,'dataset':DATASET,
              'dataset_revision':DATASET_REVISION,'source_name':SOURCE_NAME,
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
        report['model'] = base_identity(base)
        print('BASE_CHECKPOINT_NO_LORA',report['model'],flush=True)
        source = export_official_source(root/'unifolm-wla',output)
        report['evaluator_sha256'] = hashlib.sha256((source/EVALUATOR_FILE).read_bytes()).hexdigest()
        data = root/'datasets/unitree_reference'
        from huggingface_hub import snapshot_download
        print('DOWNLOADING_OFFICIAL_HANGCUP_DATASET ~8.8 GB; existing weights reused',flush=True)
        snapshot_download(DATASET,repo_type='dataset',revision=DATASET_REVISION,
                          local_dir=str(data/'UnifoLM_G1_Dex1_Dataset/G1_Dex1_HangCup'),max_workers=4)
        config = prepare_config(source,data,root/'cache/unitree_reference',output)
        report['dataset_check'] = check_dataset(source,config,base,output)
        print('OFFICIAL_DATASET_CHECK_OK',report['dataset_check'],flush=True)
        command = [sys.executable,'-u','-m',EVALUATOR,'--ckpt_path',str(base/'checkpoints/model.safetensors'),
                   '--base_vlm',str(base/'tokenizer'),'--data_config_path',str(config),
                   '--source_idx','0','--source_name',SOURCE_NAME,'--task_idx','0','--episode_idx','0',
                   '--stride','30','--max_frames',str(args.max_frames),'--use_bf16','--save_dir',str(output)]
        report['command'] = command
        print('RUNNING_UNCHANGED_UNITREE_EVALUATOR',flush=True)
        exit_code = run_logged(command,source,output/'evaluation.log')
        expected = [output/'episode0000_abs.png',output/'episode0000_rel.png']
        if exit_code or not all(path.is_file() for path in expected):
            raise RuntimeError('Official evaluator did not finish; inspect evaluation.log')
        report['status'] = 'UNITREE_REFERENCE_EVALUATION_COMPLETE'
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
        collect(output,Path('/home/guba_av/IsaacLab/Archive_from_PC/sotr_wla_unitree_reference_result.zip'))
    return exit_code


if __name__=='__main__':
    raise SystemExit(main())
