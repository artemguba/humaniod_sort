"""One WBT request in the separate WLA Python environment; never loads a model."""
import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np
from websockets.sync.client import connect

parser = argparse.ArgumentParser()
parser.add_argument('--root', type=Path, required=True)
parser.add_argument('--observations', type=Path)
parser.add_argument('--output', type=Path)
parser.add_argument('--check', action='store_true')
parser.add_argument('--port', type=int, default=8600)
args = parser.parse_args()
sys.path.insert(0, str(args.root / 'unifolm-wla/model_server/tools'))
import msgpack_numpy as codec

with connect(f'ws://127.0.0.1:{args.port}', open_timeout=15, max_size=64*1024*1024,
             ping_interval=None) as ws:
    metadata = codec.unpackb(ws.recv(timeout=30))
    if metadata.get('env') != 'sotr_g1_inspire_wbt_v1':
        raise RuntimeError('Old Dex1 endpoint is running. Start sotr_wla_control/run_wbt_server.sh first.')
    if metadata.get('hand_convention') != 'native_inspire_1_open_0_closed':
        raise RuntimeError('Unexpected hand convention')
    if not metadata.get('sotr_adapter'):
        raise RuntimeError('Baseline endpoint is running; start the fine-tuned server')
    if metadata['sotr_adapter'].get('dataset_kind') != 'recovery_v2':
        raise RuntimeError('Start the recovery-v2 server; an older adapter is running')
    print('WBT_CONNECTION_OK', metadata['sotr_adapter'], flush=True)
    if not args.check:
        if args.observations is None or args.output is None:
            raise ValueError('Specify --observations and --output')
        with np.load(args.observations, allow_pickle=False) as data:
            obs = {key: data[key].copy() for key in data.files if key.startswith('observation.')}
        obs['unnorm_key'] = 'UnifoLM_WBT'
        obs['instruction'] = 'Grasp the steering wheel with both hands.'
        started = time.monotonic()
        ws.send(codec.packb({'type': 'get_action', 'obs': obs}))
        response = ws.recv(timeout=600)
        if isinstance(response, str):
            raise RuntimeError(response)
        result = codec.unpackb(response)
        horizon = None
        for side in ('left', 'right'):
            for field, width in (('ee_rpy', 6), ('fig6d', 6)):
                key = f'action.{side}_{field}'
                value = np.asarray(result[key])
                if value.ndim != 3 or value.shape[0] != 1 or value.shape[2] != width or value.shape[1] < 1:
                    raise RuntimeError(f'Invalid shape {key}: {value.shape}')
                if not np.isfinite(value).all():
                    raise RuntimeError(f'Non-finite action {key}')
                if horizon is not None and horizon != value.shape[1]:
                    raise RuntimeError('Action horizons disagree')
                horizon = value.shape[1]
        np.savez_compressed(args.output, **result)
        print(f'WBT_INFERENCE_OK horizon={horizon} seconds={time.monotonic()-started:.2f}', flush=True)
