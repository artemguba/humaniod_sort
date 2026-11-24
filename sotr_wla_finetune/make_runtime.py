"""Build separate runtime copies from the already GPU-verified SOTR adapter."""
import argparse
import ast
from pathlib import Path


def replace_one(source, old, new):
    if source.count(old) != 1:
        raise ValueError('Installed adapter differs; expected once: ' + old[:100])
    return source.replace(old, new)


def generate(control, destination):
    source = (control / 'controller.py').read_text(encoding='utf-8')
    # Only reuse the tested scene, articulation, camera, and observation setup.
    prefix = source.split('    def control_step(dt):')[0]
    if prefix == source:
        raise ValueError('Cannot locate controller setup')
    prefix = replace_one(prefix, 'args = parser.parse_args()',
        "parser.add_argument('--data', type=Path)\n"
        "parser.add_argument('--end-time', type=float)\n"
        "parser.add_argument('--hold-seconds', type=float, default=2.)\n"
        "parser.add_argument('--max-frames', type=int)\nargs = parser.parse_args()")
    prefix = replace_one(prefix, "out = root / 'logs/wla_control'",
        "out = args.data or (root / 'datasets/wheel_v1')\n"
        "if (out / 'metadata.json').exists() and json.loads((out / 'metadata.json').read_text()).get('complete'):\n"
        "    raise RuntimeError('Capture already complete; choose a new --data directory to recapture')")
    prefix = replace_one(prefix,
        "            print('CAMERA_OK', key, f'black_fraction={black_fraction:.3f}', flush=True)",
        "            if record_index % 60 == 0:\n"
        "                print('CAMERA_OK', key, f'black_fraction={black_fraction:.3f}', flush=True)")
    capture = prefix + (destination / 'capture_tail.txt').read_text(encoding='utf-8')
    ast.parse(capture)
    (destination / 'capture_teacher.py').write_text(capture, encoding='utf-8', newline='\n')

    # A separate evaluation controller: waist yaw is necessary in this demonstration.
    controller = replace_one(source, "parser.add_argument('--observe-only', action='store_true')",
        "parser.add_argument('--observe-only', action='store_true')\n"
        "parser.add_argument('--output', type=Path)")
    controller = replace_one(controller, '1 <= args.chunks <= 20', '1 <= args.chunks <= 1000')
    controller = controller.replace('Use 1..20 chunks', 'Use 1..1000 chunks')
    controller = replace_one(controller, "out = root / 'logs/wla_control'",
                             "out = args.output or (root / 'logs/wla_finetuned_control')")
    controller = replace_one(controller, '    mimic = []',
        "    waist_yaw = names.index('waist_yaw_joint')\n"
        "    movable[waist_yaw] = True\n    mimic = []")
    controller = replace_one(controller, 'np.full(len(names), .5, dtype=np.float32)',
                             'np.full(len(names), 1., dtype=np.float32)')
    controller = replace_one(controller, '            speed[index] = .6', '            speed[index] = .8')
    controller = replace_one(controller, '\n    def transforms():',
                             '\n    speed[waist_yaw] = .6\n\n    def transforms():')
    controller = replace_one(controller, '            for target_index, source_index, ratio in mimic:',
        "            lower_action = np.asarray(active_actions['action.lower_body'][0, point])\n"
        "            if lower_action.shape != (15,) or not np.isfinite(lower_action).all():\n"
        "                raise RuntimeError('Invalid waist action')\n"
        "            desired[waist_yaw] = lower_action[12]\n"
        "            for target_index, source_index, ratio in mimic:")
    ast.parse(controller)
    (destination / 'controller_finetuned.py').write_text(controller, encoding='utf-8', newline='\n')

    server = (control / 'wbt_server.py').read_text(encoding='utf-8')
    server = replace_one(server, 'args = parser.parse_args()',
        "parser.add_argument('--adapter', type=Path, required=True)\nargs = parser.parse_args()")
    server = replace_one(server, '        super().__init__(config)',
        "        super().__init__(config)\n"
        "        from lora_utils import load_adapter\n"
        "        from features import action_mask\n"
        "        self.adapter_info = load_adapter(self.model, args.adapter, root)\n"
        "        self.model.eval()")
    server = replace_one(server, '            self._action_mask[SLICES[key]] = True',
        '            self._action_mask[SLICES[key]] = True\n        self._action_mask = action_mask()')
    server = replace_one(server, "        result['env'] = 'sotr_g1_inspire_wbt_v1'",
        "        result['env'] = 'sotr_g1_inspire_wbt_v1'\n"
        "        result['sotr_adapter'] = self.adapter_info")
    ast.parse(server)
    (destination / 'wbt_server_finetuned.py').write_text(server, encoding='utf-8', newline='\n')
    request = (control / 'request_actions.py').read_text(encoding='utf-8')
    request = replace_one(request, "    print('WBT_CONNECTION_OK', flush=True)",
        "    if not metadata.get('sotr_adapter'):\n"
        "        raise RuntimeError('Baseline endpoint is running; start the fine-tuned server')\n"
        "    print('WBT_CONNECTION_OK', metadata['sotr_adapter'], flush=True)")
    ast.parse(request)
    (destination / 'request_actions.py').write_text(request, encoding='utf-8', newline='\n')
    (destination / 'math_utils.py').write_text((control / 'math_utils.py').read_text(),
                                              encoding='utf-8', newline='\n')
    print('RUNTIME_READY', destination, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    generate(args.root / 'sotr_wla_control', Path(__file__).resolve().parent)
