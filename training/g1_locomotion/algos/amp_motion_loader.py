"""Load flat-ground expert state transitions from 50 Hz G1 motion clips."""

from pathlib import Path

import numpy as np
import torch

from g1_locomotion.contracts import AMP_KEY_BODIES, AMP_STATE_DIM, POLICY_JOINT_NAMES
from g1_locomotion.mdp.amp_state import build_amp_state_77
from g1_locomotion.mdp.symmetry_g1 import mirror_amp_state_77


def _indices(values, required):
    names = np.asarray(values)
    if names.ndim != 1 or names.dtype.kind not in "US":
        raise ValueError("expected a one-dimensional string name array")
    names = names.astype(str).tolist()
    if len(set(names)) != len(names) or not set(required).issubset(names):
        raise ValueError(f"duplicate names or missing names: {sorted(set(required) - set(names))}")
    return [names.index(name) for name in required]


def _load_states(path, fps):
    try:
        with np.load(path, allow_pickle=False) as data:
            rate = data["fps"].item()
            if rate != fps:
                raise ValueError(f"expected fps {fps:g}, got {rate}")
            joints = _indices(data["joint_names"], POLICY_JOINT_NAMES)
            pelvis, *key_bodies = _indices(data["body_names"], ("pelvis", *AMP_KEY_BODIES))
            frames = len(data["joint_pos"])
            if frames < 2:
                raise ValueError("expected at least two frames")

            def tensor(key, shape):
                values = np.asarray(data[key], dtype=np.float32)
                if values.shape != shape or not np.isfinite(values).all():
                    raise ValueError(f"expected finite {key} with shape {shape}")
                return torch.from_numpy(values)

            joint_shape = (frames, len(data["joint_names"]))
            body_shape = (frames, len(data["body_names"]))
            pos = tensor("body_pos_w", (*body_shape, 3))
            quat = tensor("body_quat_w", (*body_shape, 4))[:, pelvis]
            if not torch.allclose(quat.norm(dim=-1), torch.ones(frames), atol=1e-5, rtol=0.0):
                raise ValueError("pelvis orientation must be a unit WXYZ quaternion")
            states = build_amp_state_77(
                tensor("joint_pos", joint_shape)[:, joints], tensor("joint_vel", joint_shape)[:, joints],
                pos[:, pelvis], quat, tensor("body_lin_vel_w", (*body_shape, 3))[:, pelvis],
                tensor("body_ang_vel_w", (*body_shape, 3))[:, pelvis], pos[:, key_bodies], ground_z=None,
            )
            if states.shape != (frames, AMP_STATE_DIM) or not states.isfinite().all():
                raise ValueError("invalid AMP state tensor")
            return states
    except (KeyError, ValueError, TypeError, OSError) as error:
        raise ValueError(f"{path}: {error}") from error


class AMPMotionLoader:
    def __init__(self, motion_dir, device="cpu", use_symmetry=True, expected_fps=50.0):
        paths = sorted(Path(motion_dir).expanduser().glob("*.npz"))
        if not paths:
            raise FileNotFoundError(f"No expert motion NPZ files in {motion_dir}")
        clips = [_load_states(path, expected_fps) for path in paths]
        self.num_clips = len(clips)
        if use_symmetry:
            clips.extend(mirror_amp_state_77(clip) for clip in tuple(clips))
        # 先在单个片段内配对，再拼接池；片尾永远不会连接下一个文件的首帧。
        self.states = torch.cat([clip[:-1] for clip in clips]).to(device)
        self.next_states = torch.cat([clip[1:] for clip in clips]).to(device)

    @property
    def num_transitions(self):
        return len(self.states)

    def sample(self, batch_size):
        if batch_size <= 0:
            raise ValueError("expert sampling requires a positive batch size")
        indices = torch.randint(self.num_transitions, (batch_size,), device=self.states.device)
        return self.states[indices], self.next_states[indices]
