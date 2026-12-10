"""Pure PyTorch AMP state with link poses and velocities in the pelvis frame."""

import torch


def quat_apply_inverse_wxyz(quat, vector):
    """Rotate vectors by the inverse of a unit WXYZ quaternion."""
    xyz = quat[..., 1:]
    twice_cross = 2.0 * torch.linalg.cross(xyz, vector)
    return vector - quat[..., :1] * twice_cross + torch.linalg.cross(xyz, twice_cross)


def build_amp_state_77(joint_pos, joint_vel, pelvis_pos_w, pelvis_quat_w, pelvis_lin_vel_w,
                       pelvis_ang_vel_w, key_body_pos_w, ground_z=None) -> torch.Tensor:
    """Input joints follow POLICY_JOINT_NAMES and the four key bodies follow AMP_KEY_BODIES."""
    key_offsets = key_body_pos_w - pelvis_pos_w[:, None, :]
    key_local = quat_apply_inverse_wxyz(pelvis_quat_w[:, None, :], key_offsets)
    v_local = quat_apply_inverse_wxyz(pelvis_quat_w, pelvis_lin_vel_w)
    w_local = quat_apply_inverse_wxyz(pelvis_quat_w, pelvis_ang_vel_w)
    height = pelvis_pos_w[:, 2:3]
    if ground_z is not None:
        # 支持单个平面高度和逐环境射线高度，显式对齐批维，避免广播成 N×N。
        height = height - torch.as_tensor(ground_z, dtype=height.dtype, device=height.device).reshape(-1, 1)
    return torch.cat((joint_pos, joint_vel, key_local.flatten(1), v_local, w_local, height), dim=-1)
