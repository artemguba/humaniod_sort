"""Create a separate diagnostic executable; never change the trained adapter."""
import argparse
import ast
from pathlib import Path


def one(source, old, new):
    if source.count(old) != 1:
        raise ValueError('Unexpected installed controller: ' + old[:90])
    return source.replace(old, new)


def generate(root, destination):
    finetune = root / 'sotr_wla_finetune'
    source = (finetune / 'controller_finetuned.py').read_text(encoding='utf-8')
    prefix = source.split('    subscription = omni.physx.get_physx_interface().subscribe_physics_step_events(control_step)')[0]
    if prefix == source:
        raise ValueError('Cannot locate controller driver')
    prefix = one(prefix, 'args = parser.parse_args()',
                 "parser.add_argument('--mode', choices=['joint', 'ee'], required=True)\nargs = parser.parse_args()")
    prefix = one(prefix, "out = args.output or (root / 'logs/wla_finetuned_control')",
                 "out = args.output or (root / 'logs/wla_diagnose' / args.mode)\n"
                 "if (out / 'report.json').exists():\n"
                 "    raise RuntimeError('Diagnostic output exists; use a new --output directory')")
    setup = (destination / 'monitor_setup.txt').read_text(encoding='utf-8')
    prefix = one(prefix, '    def sample(tag):', setup + '\n    def sample(tag):')
    prefix = one(prefix,
        "            if black_fraction > .85:\n"
        "                raise RuntimeError(f'{key} remains mostly obscured; see saved PNGs')",
        "            if black_fraction > .85:\n"
        "                black_frames.append({'tag': tag, 'camera': key, 'black_fraction': black_fraction})\n"
        "                print('DIAGNOSTIC_CAMERA_OCCLUDED', tag, key, black_fraction, flush=True)")
    prefix = one(prefix, '        return obs', '        save_monitor(tag)\n        return obs')
    runtime = prefix + (destination / 'driver_tail.txt').read_text(encoding='utf-8')
    ast.parse(runtime)
    (destination / 'oracle_runtime.py').write_text(runtime, encoding='utf-8', newline='\n')
    (destination / 'math_utils.py').write_text((finetune / 'math_utils.py').read_text(),
                                              encoding='utf-8', newline='\n')
    # The executable contains no prediction client calls or subprocess launches.
    tree = ast.parse(runtime)
    if any(isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
           and node.func.attr in ('Popen', 'predict_action') for node in ast.walk(tree)):
        raise ValueError('A policy call remains in the diagnostic executable')
    print('DIAGNOSTIC_RUNTIME_READY', destination, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    generate(args.root, Path(__file__).resolve().parent)
