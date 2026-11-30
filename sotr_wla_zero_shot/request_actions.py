"""A single base-model WBT inference request. No trajectory labels are sent."""
import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np
from websockets.sync.client import connect
from zero_shot_contract import check_endpoint

parser = argparse.ArgumentParser()
parser.add_argument('--root', type=Path, required=True)
parser.add_argument('--port', type=int, default=8610)
parser.add_argument('--observations', type=Path)
parser.add_argument('--output', type=Path)
parser.add_argument('--check', action='store_true')
args = parser.parse_args()
sys.path.insert(0, str(args.root / 'unifolm-wla/model_server/tools'))
import msgpack_numpy as codec

with connect(f'ws://127.0.0.1:{args.port}', open_timeout=10,
             max_size=64*1024*1024, ping_interval=None) as ws:
    metadata = codec.unpackb(ws.recv(timeout=30))
    identity = check_endpoint(metadata,args.root)
    print('BASE_MODEL_NO_LORA_CONFIRMED', json.dumps(identity), flush=True)
    if not args.check:
        if args.observations is None or args.output is None:
            raise ValueError('Specify --observations and --output')
        with np.load(args.observations, allow_pickle=False) as data:
            obs = {key: data[key].copy() for key in data.files if key.startswith('observation.')}
        obs['unnorm_key'] = 'UnifoLM_WBT'
        obs['instruction'] = json.loads(Path(__file__).with_name('case.json').read_text())['instruction']
        started = time.monotonic()
        ws.send(codec.packb({'type': 'get_action', 'obs': obs}))
        response = ws.recv(timeout=600)
        if isinstance(response, str):
            raise RuntimeError(response)
        result = codec.unpackb(response)
        horizon = None
        for side in ('left', 'right'):
            for field, width in [('ee_rpy', 6), ('fig6d', 6)]:
                key = f'action.{side}_{field}'
                value = np.asarray(result[key])
                if value.ndim != 3 or value.shape[0] != 1 or value.shape[2] != width or value.shape[1] < 1:
                    raise ValueError(f'Invalid {key}: {value.shape}')
                if not np.isfinite(value).all() or (horizon is not None and value.shape[1] != horizon):
                    raise ValueError('Invalid action values/horizons')
                horizon = value.shape[1]
        lower = np.asarray(result['action.lower_body'])
        if lower.shape != (1, horizon, 15) or not np.isfinite(lower).all():
            raise ValueError('Invalid lower-body command')
        np.savez_compressed(args.output, **result)
        print(f'BASE_INFERENCE_OK horizon={horizon} seconds={time.monotonic()-started:.2f}', flush=True)
