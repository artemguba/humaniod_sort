"""Observe the vendor evaluator's denormalization outputs, including WBT fingers.

The model, its inputs and prediction call are unchanged. The vendor's existing
postprocessing calls unnormalize first for predictions, then for recorded GT.
We copy these returned arrays to measure the otherwise unplotted hand slots.
"""
import argparse
import importlib
import json
from pathlib import Path
import sys
import numpy as np


class ActionRecorder:
    def __init__(self, frames, stride=30):
        if frames < 1 or stride < 1:
            raise ValueError('Expected positive frame count and stride')
        self.frames = frames
        self.stride = stride
        self.calls = []

    def add(self, value):
        value = np.asarray(value)
        if value.ndim != 2 or value.shape[1] != 54 or not np.isfinite(value).all():
            raise ValueError('Expected finite (time, 54) denormalized actions')
        self.calls.append(value.copy())

    def arrays(self):
        starts = list(range(0,self.frames,self.stride))
        if len(self.calls) != 2*len(starts):
            raise ValueError('Expected one prediction/GT pair per official inference chunk')
        predictions, truth = [], []
        for index,start in enumerate(starts):
            count = min(self.stride,self.frames-start)
            pred,gt = self.calls[2*index:2*index+2]
            if min(len(pred),len(gt)) < count:
                raise ValueError('Official evaluator did not cover all requested frames')
            predictions.append(pred[:count])
            truth.append(gt[:count])
        return np.concatenate(predictions),np.concatenate(truth),starts


def observed_unnormalize(original, recorder):
    def call(*args,**kwargs):
        value = original(*args,**kwargs)
        recorder.add(value)
        return value
    return call


def hand_metrics(predictions, truth, names):
    result = {'frames':len(predictions),'units':'original dataset finger command units',
              'closed_loop_robot_test':False,'hands':{}}
    for side,slot in [('left',slice(7,13)),('right',slice(20,26))]:
        if len(names[side]) != 6:
            raise ValueError('Expected six recorded channel names for '+side)
        errors = np.mean(np.abs(predictions[:,slot]-truth[:,slot]),axis=0)
        result['hands'][side] = {'channels':names[side],'mae_per_channel':errors.tolist(),
                                'mean_channel_mae':float(np.mean(errors))}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--official-source',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--frames',type=int,required=True)
    parser.add_argument('evaluator_args',nargs=argparse.REMAINDER)
    args = parser.parse_args()
    sys.path.insert(0,str(args.official_source.resolve()))
    official = importlib.import_module('examples.unifolm_wla.eval_files.unitree.eval_local_episode')
    if not Path(official.__file__).resolve().is_relative_to(args.official_source.resolve()):
        raise RuntimeError('Evaluator was imported from outside the clean Unitree source tree')
    recorder = ActionRecorder(args.frames)
    original = official.unnormalize
    official.unnormalize = observed_unnormalize(original,recorder)
    forwarded = args.evaluator_args
    if forwarded[:1] == ['--']:
        forwarded = forwarded[1:]
    sys.argv = [str(official.__file__),*forwarded]
    try:
        official.main()
    finally:
        official.unnormalize = original
    predictions,truth,starts = recorder.arrays()
    metadata = json.loads((args.output/'dataset_check.json').read_text())
    names = metadata['finger_channels']
    result = hand_metrics(predictions,truth,names)
    np.savez_compressed(args.output/'episode0000_actions.npz',predicted=predictions,recorded=truth,
                        chunk_starts=np.asarray(starts),action_mask=np.asarray(metadata['action_mask']))
    columns = list(range(7,13))+list(range(20,26))
    labels = [side+'_'+name for side in ('left','right') for name in names[side]]
    official._plot_episode_grid(truth[:,columns],predictions[:,columns],starts,labels,
        ['steelblue']*6+['darkorange']*6,'WBT Inspire: recorded vs predicted finger commands',
        args.output/'episode0000_hands.png')
    (args.output/'episode0000_wbt_metrics.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print('WBT_HANDS_EVALUATION_COMPLETE',json.dumps(result),flush=True)


if __name__=='__main__':
    main()
