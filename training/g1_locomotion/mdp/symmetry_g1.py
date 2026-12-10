"""Sagittal reflection of G1 policy, critic, estimator and AMP tensors."""

import torch
from tensordict import TensorDict

from g1_locomotion.contracts import (
    AMP_KEY_MIRROR_PERM, ANG_VEL_MIRROR_SIGN, CMD_MIRROR_SIGN, CRITIC_DIM, CRITIC_DIM_V2,
    DR_MIRROR_NEGATE_INDICES, GRAVITY_MIRROR_SIGN, HEIGHT_DIM, HEIGHT_SHAPE, HISTORY,
    JOINT_DIM, KEY_POS_MIRROR_SIGN, LATEST_DIM, LIN_VEL_MIRROR_SIGN,
    POLICY_MIRROR_PERM, POLICY_MIRROR_SIGN, POLICY_TERMS,
)


def _signed(value, signs):
    return value * value.new_tensor(signs)


def mirror_actions(actions):
    return _signed(actions[..., list(POLICY_MIRROR_PERM)], POLICY_MIRROR_SIGN)


_TERM_SIGNS = {
    "base_ang_vel": ANG_VEL_MIRROR_SIGN,
    "projected_gravity": GRAVITY_MIRROR_SIGN,
    "velocity_commands": CMD_MIRROR_SIGN,
}


def _mirror_terms(obs, history):
    terms = obs.split([width * history for _, width, _ in POLICY_TERMS], dim=-1)
    mirrored = []
    for (name, width, _), term in zip(POLICY_TERMS, terms, strict=True):
        frames = term.unflatten(-1, (history, width))
        frames = _signed(frames, _TERM_SIGNS[name]) if name in _TERM_SIGNS else mirror_actions(frames)
        mirrored.append(frames.flatten(-2))
    return torch.cat(mirrored, dim=-1)


def mirror_policy_obs(obs):
    return _mirror_terms(obs, HISTORY)


def mirror_latest(obs):
    return _mirror_terms(obs, 1)


def mirror_height_scan(scan, ordering="xy"):
    nx, ny = HEIGHT_SHAPE
    # xy 的外层为 Y，yx 的内层为 Y。两种布局都只反射横向坐标。
    if ordering == "xy":
        return scan.unflatten(-1, (ny, nx)).flip((-2,)).flatten(-2)
    if ordering == "yx":
        return scan.unflatten(-1, (nx, ny)).flip((-1,)).flatten(-2)
    raise ValueError(f"Unknown height scan ordering: {ordering!r}")


def mirror_critic_obs(obs, ordering=None):
    width = obs.shape[-1]
    if width not in (CRITIC_DIM, CRITIC_DIM_V2):
        raise ValueError(f"Unknown critic observation width: {width}")
    if ordering is None:
        ordering = "yx" if width == CRITIC_DIM else "xy"
    head = (LATEST_DIM, len(LIN_VEL_MIRROR_SIGN), 2, HEIGHT_DIM)
    latest, velocity, contacts, scan, dr = obs.split((*head, width - sum(head)), dim=-1)
    reflected_dr = dr.clone()
    reflected_dr[..., list(DR_MIRROR_NEGATE_INDICES)] *= -1
    return torch.cat((mirror_latest(latest), _signed(velocity, LIN_VEL_MIRROR_SIGN), contacts.flip((-1,)),
                      mirror_height_scan(scan, ordering), reflected_dr), dim=-1)


def mirror_estimator_gt(gt):
    return _signed(gt, LIN_VEL_MIRROR_SIGN)


def mirror_amp_state_77(state):
    nkeys, nxyz = len(AMP_KEY_MIRROR_PERM), len(KEY_POS_MIRROR_SIGN)
    q, qdot, key, v, w, height = state.split((JOINT_DIM, JOINT_DIM, nkeys * nxyz, nxyz, nxyz, 1), dim=-1)
    key = key.unflatten(-1, (nkeys, nxyz))[..., list(AMP_KEY_MIRROR_PERM), :]
    return torch.cat((mirror_actions(q), mirror_actions(qdot), _signed(key, KEY_POS_MIRROR_SIGN).flatten(-2),
                      _signed(v, LIN_VEL_MIRROR_SIGN), _signed(w, ANG_VEL_MIRROR_SIGN), height), dim=-1)


def mirror_obs_td(obs: TensorDict) -> TensorDict:
    result = obs.clone(recurse=False)
    for name, mirror in (("policy", mirror_policy_obs), ("critic", mirror_critic_obs),
                         ("estimator_gt", mirror_estimator_gt), ("amp", mirror_amp_state_77)):
        if name in obs:
            result[name] = mirror(obs[name])
    return result
