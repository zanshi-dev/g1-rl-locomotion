"""Deployable actor, clean privileged critic, and current-step supervision."""

import torch
from isaaclab.envs import mdp
from isaaclab.managers import ObservationGroupCfg, ObservationTermCfg, SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg

from g1_locomotion.contracts import HEIGHT_CENTER, HEIGHT_SHAPE, HISTORY, POLICY_JOINT_NAMES
from .events import dr_parameters

FOOT_NAMES = ("left_ankle_roll_link", "right_ankle_roll_link")


def policy_joints():
    return SceneEntityCfg("robot", joint_names=list(POLICY_JOINT_NAMES), preserve_order=True)


def feet_contact(env):
    # 环境初始化后传感器连杆顺序固定，避免每个奖励或观测重复匹配名称。
    sensor = env.scene["contact_forces"]
    if not hasattr(env, "g1_foot_contact_ids"):
        ids, _ = sensor.find_bodies(list(FOOT_NAMES), preserve_order=True)
        env.g1_foot_contact_ids = torch.as_tensor(ids, device=env.device, dtype=torch.long)
    forces = sensor.data.net_forces_w.index_select(1, env.g1_foot_contact_ids)
    return (forces.square().sum(dim=-1) > 1.0).float()


def pelvis_height_over_ground(env):
    ground_z = env.scene["height_scanner"].data.ray_hits_w[:, HEIGHT_CENTER, 2]
    return env.scene["robot"].data.root_pos_w[:, 2] - ground_z


def height_scan_safe(env):
    hits = env.scene["height_scanner"].data.ray_hits_w[..., 2]
    # 用 pelvis 到地面的距离表征高程，缺失射线先置零再限幅。
    values = env.scene["robot"].data.root_pos_w[:, 2:3] - hits
    return torch.where(torch.isfinite(values), values, 0.0).clamp(-1.0, 1.0)


def estimator_velocity(env):
    return env.scene["robot"].data.root_lin_vel_b


def terrain_scan_pattern(cfg, device):
    # 11×9 网格。x 行覆盖 1.2 m，y 列覆盖 0.8 m，中心第 49 条射线位于骨盆正下方。
    x = torch.linspace(-0.6, 0.6, HEIGHT_SHAPE[0], device=device)
    y = torch.linspace(-0.4, 0.4, HEIGHT_SHAPE[1], device=device)
    xx, yy = torch.meshgrid(x, y, indexing="ij")
    starts = torch.stack((xx.flatten(), yy.flatten(), torch.zeros_like(xx).flatten()), dim=-1)
    directions = torch.zeros_like(starts)
    directions[:, 2] = -1.0
    return starts, directions


@configclass
class PolicyCfg(ObservationGroupCfg):
    base_ang_vel = ObservationTermCfg(func=mdp.base_ang_vel, scale=0.2,
                                      noise=AdditiveUniformNoiseCfg(n_min=-0.2, n_max=0.2))
    projected_gravity = ObservationTermCfg(func=mdp.projected_gravity,
                                           noise=AdditiveUniformNoiseCfg(n_min=-0.05, n_max=0.05))
    velocity_commands = ObservationTermCfg(func=mdp.generated_commands, params={"command_name": "base_velocity"})
    joint_pos_rel = ObservationTermCfg(func=mdp.joint_pos_rel, params={"asset_cfg": policy_joints()},
                                       noise=AdditiveUniformNoiseCfg(n_min=-0.01, n_max=0.01))
    joint_vel_rel = ObservationTermCfg(func=mdp.joint_vel_rel, params={"asset_cfg": policy_joints()}, scale=0.05,
                                       noise=AdditiveUniformNoiseCfg(n_min=-1.5, n_max=1.5))
    last_action = ObservationTermCfg(func=mdp.last_action)

    def __post_init__(self):
        self.history_length = HISTORY
        self.flatten_history_dim = True
        self.concatenate_terms = True
        self.enable_corruption = True


@configclass
class CriticCfg(ObservationGroupCfg):
    base_ang_vel = ObservationTermCfg(func=mdp.base_ang_vel, scale=0.2)
    projected_gravity = ObservationTermCfg(func=mdp.projected_gravity)
    velocity_commands = ObservationTermCfg(func=mdp.generated_commands, params={"command_name": "base_velocity"})
    joint_pos_rel = ObservationTermCfg(func=mdp.joint_pos_rel, params={"asset_cfg": policy_joints()})
    joint_vel_rel = ObservationTermCfg(func=mdp.joint_vel_rel, params={"asset_cfg": policy_joints()}, scale=0.05)
    last_action = ObservationTermCfg(func=mdp.last_action)
    base_lin_vel = ObservationTermCfg(func=mdp.base_lin_vel)
    feet_contact = ObservationTermCfg(func=feet_contact)
    height_scan_safe = ObservationTermCfg(func=height_scan_safe)
    domain_randomization = ObservationTermCfg(func=dr_parameters)

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = True


@configclass
class EstimatorGtCfg(ObservationGroupCfg):
    root_lin_vel_b = ObservationTermCfg(func=estimator_velocity)

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = True


@configclass
class ObservationsCfg:
    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()
    estimator_gt: EstimatorGtCfg = EstimatorGtCfg()
