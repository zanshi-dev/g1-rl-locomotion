"""Sagittal-plane reflection of the actor contract and joint actions."""

import torch

from g1_locomotion.contracts import HISTORY, JOINT_DIM, POLICY_JOINT_NAMES, POLICY_TERMS


def _opposite(name):
    if name.startswith("left_"):
        return "right_" + name[5:]
    if name.startswith("right_"):
        return "left_" + name[6:]
    return name


JOINT_MIRROR = tuple(POLICY_JOINT_NAMES.index(_opposite(name)) for name in POLICY_JOINT_NAMES)
JOINT_SIGN = tuple(-1.0 if "_roll_" in name or "_yaw_" in name else 1.0 for name in POLICY_JOINT_NAMES)


def mirror_actions(actions):
    return actions[..., list(JOINT_MIRROR)] * actions.new_tensor(JOINT_SIGN)


def mirror_policy(obs):
    # 极向量的 y 反号；角速度是轴向量，x 和 z 反号。
    signs = ((-1, 1, -1), (1, -1, 1), (1, -1, -1))
    offset = 0
    mirrored = []
    for i, (_, dim, _) in enumerate(POLICY_TERMS):
        stop = offset + dim * HISTORY
        frame = obs[..., offset:stop].unflatten(-1, (HISTORY, dim))
        frame = mirror_actions(frame) if dim == JOINT_DIM else frame * obs.new_tensor(signs[i])
        mirrored.append(frame.flatten(-2))
        offset = stop
    return torch.cat(mirrored, dim=-1)
