"""Published Unitree WBT observation layout, independent of simulation control."""
import hashlib
import numpy as np

PROTOCOL = 'unitree_wbt_reference_v2'
IMAGE_SIZE = (336,448)
IMAGE_KEYS = ('cam_left_high','cam_left_wrist','cam_right_wrist')
IMAGE_ROLES = ('head_left','cam_wrist_left','cam_wrist_right')


def action_mask():
    mask = np.ones(54,dtype=bool)
    mask[[6,19,29,30,31]] = False
    return mask


def raw_state(obs):
    state = np.zeros(60,dtype=np.float32)
    mask = np.zeros(60,dtype=bool)
    def fill(key,slot,width):
        value = np.asarray(obs['observation.state.'+key],dtype=np.float32)
        if value.shape != (width,) or not np.isfinite(value).all():
            raise ValueError('Invalid observation.state.'+key)
        state[slot] = value
        mask[slot] = True
    fill('left_ee_6d',slice(0,9),9)
    fill('right_ee_6d',slice(16,25),9)
    fill('left_fig6d',slice(10,16),6)
    fill('right_fig6d',slice(26,32),6)
    fill('base_inertial',slice(41,47),6)
    lower = np.asarray(obs['observation.state.lower_body'],dtype=np.float32)
    if lower.shape != (15,) or not np.isfinite(lower).all():
        raise ValueError('Expected 15 finite lower-body positions')
    state[48:54],state[54:60],state[32:35] = lower[:6],lower[6:12],lower[12:15]
    mask[48:60],mask[32:35] = True,True
    return state,mask


def decode_bgr(frame):
    """Use the official dataset's float-tensor resize and PIL conversion."""
    from PIL import Image
    frame = np.asarray(frame)
    if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
        raise ValueError('Camera must be an HWC uint8 BGR frame')
    rgb = np.ascontiguousarray(frame[...,::-1])
    if rgb.shape[:2] == IMAGE_SIZE:
        return Image.fromarray(rgb)
    import torch
    import torchvision.transforms.functional as TF
    tensor = torch.from_numpy(rgb).permute(2,0,1).contiguous().to(torch.float32)/255.
    return TF.to_pil_image(TF.resize(tensor,list(IMAGE_SIZE),antialias=True))


def prepare(obs,norm,instruction):
    state,mask = raw_state(obs)
    offset = np.asarray(norm['state_offset'],dtype=np.float32)
    scale = np.asarray(norm['state_scale'],dtype=np.float32)
    if offset.shape != (60,) or scale.shape != (60,) or not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError('Invalid checkpoint state statistics')
    normalized = (state-offset)/scale
    normalized[~mask] = 0.
    example = {'image':[decode_bgr(obs['observation.images.'+key]) for key in IMAGE_KEYS],
               'image_roles':list(IMAGE_ROLES),'lang':obs.get('instruction') or instruction,
               'action_mask':action_mask().astype(np.float32),'state':normalized,
               'state_mask':mask.astype(np.float32),'arm_type':'dual_with_legs','robot_type':'unitree'}
    return {'example':example,'unnorm_key':'UnifoLM_WBT','state_unnorm':state}


def input_summary(example):
    return {**{key:example[key] for key in ('image_roles','lang','arm_type','robot_type')},
            **{key:np.asarray(example[key]).tolist() for key in ('state','state_mask','action_mask')},
            'images':[{'shape':list(np.asarray(im).shape),
                       'sha256':hashlib.sha256(np.ascontiguousarray(im).tobytes()).hexdigest()}
                      for im in example['image']]}
