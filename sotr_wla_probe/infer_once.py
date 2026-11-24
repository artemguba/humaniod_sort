"""One observation-only call to the existing Dex1 server; save, never execute actions."""
import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np
from websockets.sync.client import connect

parser = argparse.ArgumentParser()
parser.add_argument("--root", type=Path, required=True)
parser.add_argument("--url", default="ws://127.0.0.1:8600")
parser.add_argument("--check", action="store_true")
args = parser.parse_args()
root = args.root.resolve()
sys.path.insert(0, str(root / "unifolm-wla/model_server/tools"))
import msgpack_numpy as codec

out = root / "logs/wla_probe"
out.mkdir(parents=True, exist_ok=True)
with connect(args.url, open_timeout=15, max_size=64 * 1024 * 1024,
             ping_interval=None, close_timeout=10) as ws:
    metadata = codec.unpackb(ws.recv(timeout=30))
    if not isinstance(metadata, dict):
        raise RuntimeError("Invalid server metadata")
    print("WLA_CONNECTION_OK", args.url, flush=True)
    print("NORMALIZATION_KEYS", metadata.get("available_unnorm_keys"), flush=True)
    (out / "server_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    if args.check:
        sys.exit(0)
    if "UnifoLM_G1_Dex1" not in metadata.get("available_unnorm_keys", []):
        raise RuntimeError("Server does not expose the expected Dex1 protocol probe profile")
    with np.load(out / "observations.npz", allow_pickle=False) as data:
        mapping = {
            "observation.images.cam_left_high": "head_bgr",
            "observation.images.cam_left_wrist": "left_wrist_bgr",
            "observation.images.cam_right_wrist": "right_wrist_bgr",
            "observation.state.left_ee_6d": "left_ee_6d",
            "observation.state.right_ee_6d": "right_ee_6d",
            "observation.state.left_gripper": "left_gripper",
            "observation.state.right_gripper": "right_gripper",
            "observation.state.lower_body": "lower_body",
        }
        obs = {wire: data[local].copy() for wire, local in mapping.items()}
    obs["unnorm_key"] = "UnifoLM_G1_Dex1"
    obs["instruction"] = "Grasp the steering wheel with both hands."
    started = time.monotonic()
    print("WLA_REQUEST_SENT; first inference may take several minutes", flush=True)
    ws.send(codec.packb({"type": "get_action", "obs": obs}))
    response = ws.recv(timeout=600)
    if isinstance(response, str):
        raise RuntimeError("Model server returned an error:\n" + response)
    actions = codec.unpackb(response)
    if not isinstance(actions, dict):
        raise RuntimeError("Expected an action dictionary")
    for key in ("action.left_ee_rpy", "action.right_ee_rpy"):
        value = np.asarray(actions.get(key))
        if value.ndim != 3 or value.shape[0] != 1 or value.shape[1] < 1 or value.shape[2] != 6:
            raise RuntimeError(f"Unexpected {key} shape: {value.shape}")
    for key, value in actions.items():
        value = np.asarray(value)
        if value.dtype.kind not in "fiu" or not np.isfinite(value).all():
            raise RuntimeError(f"Non-finite or non-numeric action: {key}")
        print("ACTION", key, value.shape, flush=True)
    np.savez_compressed(out / "predicted_actions.npz", **actions)
    print(f"WLA_INFERENCE_OK seconds={time.monotonic() - started:.2f}", flush=True)
    print("PROBE_ONLY: predicted actions saved, no model actions applied to the robot", flush=True)
