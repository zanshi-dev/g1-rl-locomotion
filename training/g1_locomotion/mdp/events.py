"""Domain randomization with a per-environment cache of applied values."""

import torch
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_apply

from g1_locomotion.contracts import DR_NOMINAL


def dr_parameters(env):
    # ObservationManager 建表可能先于 startup，故初始值也覆盖 NoDR。
    if not hasattr(env, "g1_dr_parameters"):
        env.g1_dr_parameters = torch.tensor(DR_NOMINAL, device=env.device).repeat(env.num_envs, 1)
    return env.g1_dr_parameters


def randomize_payload(env, env_ids, asset_cfg: SceneEntityCfg):
    asset = env.scene[asset_cfg.name]
    ids = torch.arange(env.num_envs, device="cpu") if env_ids is None else env_ids.cpu()
    (pelvis,) = asset_cfg.body_ids
    view = asset.root_physx_view
    nominal = asset.data.default_mass[ids, pelvis]
    delta = torch.empty(len(ids), device="cpu").uniform_(-2.0, 4.0)
    masses = view.get_masses()
    masses[ids, pelvis] = (nominal + delta).clamp_min(0.01)
    view.set_masses(masses, ids)
    inertias = view.get_inertias()
    inertias[ids, pelvis] = asset.data.default_inertia[ids, pelvis] * (masses[ids, pelvis] / nominal)[:, None]
    view.set_inertias(inertias, ids)

    com = view.get_coms().clone()
    offset = torch.empty(len(ids), 3, device="cpu").uniform_(-0.03, 0.03)
    com[ids, pelvis, :3] += offset
    view.set_coms(com, ids)
    cache = dr_parameters(env)
    gpu_ids = ids.to(env.device)
    cache[gpu_ids, 0] = (masses[ids, pelvis] - nominal).to(env.device)
    cache[gpu_ids, 1:4] = offset.to(env.device)


def randomize_friction(env, env_ids, asset_cfg: SceneEntityCfg):
    asset = env.scene[asset_cfg.name]
    ids = torch.arange(env.num_envs, device="cpu") if env_ids is None else env_ids.cpu()
    # 每个 env 使用同一摩擦值覆盖全部碰撞形状，缓存值即生效值。
    palette = torch.linspace(0.3, 1.25, 64, device="cpu")
    mu = palette[torch.randint(len(palette), (len(ids),), device="cpu")]
    view = asset.root_physx_view
    materials = view.get_material_properties()
    materials[ids, :, :2] = mu[:, None, None]
    materials[ids, :, 2] = 0.0
    view.set_material_properties(materials, ids)
    dr_parameters(env)[ids.to(env.device), 4] = mu.to(env.device)


def randomize_pd_gains(env, env_ids, asset_cfg: SceneEntityCfg):
    asset = env.scene[asset_cfg.name]
    ids = torch.arange(env.num_envs, device=env.device) if env_ids is None else env_ids
    gains = torch.empty(len(ids), 2, device=env.device).uniform_(0.85, 1.15)
    # 显式 PD 读取 actuator 自己的张量，不能写 PhysX 的位置伺服。
    # 以名义值为基准，避免各次 reset 的 gain 随机化累乘。
    for actuator in asset.actuators.values():
        joints = actuator.joint_indices
        actuator.stiffness[ids] = asset.data.default_joint_stiffness[ids][:, joints] * gains[:, :1]
        actuator.damping[ids] = asset.data.default_joint_damping[ids][:, joints] * gains[:, 1:]
    cache = dr_parameters(env)
    cache[ids, 5:7] = gains
    cache[ids, 7:10] = 0.0


def push_velocity(env, env_ids, asset_cfg: SceneEntityCfg):
    asset = env.scene[asset_cfg.name]
    ids = torch.arange(env.num_envs, device=env.device) if env_ids is None else env_ids
    body_delta = torch.empty(len(ids), 3, device=env.device).uniform_(-0.5, 0.5)
    velocity = asset.data.root_vel_w[ids].clone()
    velocity[:, :3] += quat_apply(asset.data.root_quat_w[ids], body_delta)
    asset.write_root_velocity_to_sim(velocity, env_ids=ids)
    dr_parameters(env)[ids, 7:10] = body_delta
