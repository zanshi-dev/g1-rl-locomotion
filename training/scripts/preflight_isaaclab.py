#!/usr/bin/env python3
"""Check the four G1 v2 task configurations with a live Isaac Lab application."""

import argparse

from g1_locomotion.contracts import AMP_KEY_BODIES, COMMAND_AXES, COMMAND_MAX_V2, COMMAND_START, POLICY_JOINT_NAMES
from g1_locomotion.utils.isaac_process import isaac_session, parse_args, run_supervised

from train import _load_entry_point, _preflight_amp_motion, _preflight_urdf

TASK_CONFIGS = {
    "BaselineV2": ("RoughBaselineV2EnvCfg", "RoughBaselineV2RunnerCfg"),
    "AmpDebug": ("RoughAmpDebugV2EnvCfg", "RoughAmpDebugV2RunnerCfg"),
    "AmpFull": ("RoughAmpV2EnvCfg", "RoughAmpFullV2RunnerCfg"),
    "AmpNoSym": ("RoughAmpV2EnvCfg", "RoughAmpNoSymV2RunnerCfg"),
}


def check_task(task, spec, motion_dir):
    from g1_locomotion.mdp import curriculums, observations

    variant = task.removeprefix("G1-Locomotion-Rough-").removesuffix("-v0")
    env_type, agent_type = TASK_CONFIGS[variant]
    is_amp = variant != "BaselineV2"
    is_debug = variant == "AmpDebug"

    def require(condition, field):
        if not condition:
            raise ValueError(f"{task}: invalid {field}")

    require(spec.entry_point == "isaaclab.envs:ManagerBasedRLEnv", "Gym entry point")
    require(spec.kwargs["env_cfg_entry_point"] == f"g1_locomotion.tasks.v2_cfgs:{env_type}", "EnvCfg entry point")
    require(spec.kwargs["rsl_rl_cfg_entry_point"] == f"g1_locomotion.tasks.agent_cfg:{agent_type}", "RunnerCfg entry point")
    env = _load_entry_point(spec.kwargs["env_cfg_entry_point"])
    agent = _load_entry_point(spec.kwargs["rsl_rl_cfg_entry_point"])
    env.validate()
    _preflight_urdf(env.scene.robot.spawn.asset_path, verify_hash=True)
    _preflight_amp_motion(agent, motion_dir)

    require((env.sim.dt, env.decimation) == (0.005, 4), "physics / policy timing")
    require(env.scene.num_envs == (64 if is_debug else 4096), "num_envs")
    require(env.scene.height_scanner.update_period == env.sim.dt * env.decimation, "height scanner update period")
    grid = env.scene.height_scanner.pattern_cfg
    require((grid.size, grid.resolution, grid.ordering) == ((1.0, 0.8), 0.1, "xy"), "height scanner grid")
    require(all((scan is None) == is_amp for scan in (env.scene.left_foot_scan, env.scene.right_foot_scan)),
            "foot scanner configuration")
    require(len(env.scene.robot.actuators) == 5, "v2 actuator groups")
    command = env.commands.base_velocity
    require(tuple(getattr(command.ranges, axis) for axis in COMMAND_AXES) == COMMAND_START, "command ranges")
    require(tuple(getattr(command.limit_ranges, axis) for axis in COMMAND_AXES) == COMMAND_MAX_V2, "v2 command limits")
    require(env.curriculum.cmd_level_xy.func is curriculums.cmd_level_xy_v2
            and env.curriculum.cmd_level_yaw.func is curriculums.cmd_level_yaw_v2, "v2 curriculum callbacks")
    require(env.observations.critic.domain_randomization.func is observations.dr_parameters_v2, "v2 Critic DR")
    require((env.rewards.track_ang_vel_z.weight, env.rewards.track_ang_vel_z.params["std"]) == (1.25, 0.70),
            "yaw reward")
    require((env.rewards.gait is None) == is_amp and (env.rewards.feet_clearance is None) == is_amp, "gait rewards")
    require((env.rewards.base_height is None) == is_amp, "pelvis height reward")

    require(agent.max_iterations == (20 if is_debug else 3500), "max_iterations")
    require(agent.obs_groups == {"policy": ["policy"], "critic": ["critic"]}, "Actor/Critic observation routing")
    expected_symmetry = None if variant == "AmpNoSym" else {
        "use_data_augmentation": True, "use_mirror_loss": True, "mirror_loss_coeff": 0.5,
    }
    require(agent.algorithm["symmetry_cfg"] == expected_symmetry, "PPO symmetry")
    require(agent.algorithm["class_name"] == ("EstimatorAmpPPO" if is_amp else "EstimatorPPO"), "algorithm")
    require(hasattr(env.observations, "amp") == is_amp and ("amp_cfg" in agent.algorithm) == is_amp, "AMP routing")
    if is_amp:
        group = env.observations.amp
        require(group.concatenate_terms and not group.enable_corruption, "AMP observation group")
        require(group.amp_state.func is observations.amp_state_77, "AMP observation term")
        params = group.amp_state.params
        joints, bodies = params["asset_cfg"], params["key_body_cfg"]
        require(joints.preserve_order and tuple(joints.joint_names) == POLICY_JOINT_NAMES, "AMP joint order")
        require(bodies.preserve_order and tuple(bodies.body_names) == AMP_KEY_BODIES, "AMP body order")
        require(params["sensor_cfg"].name == "height_scanner", "AMP ground sensor")
        amp = agent.algorithm["amp_cfg"]
        require(amp["use_amp_symmetry"] == (variant != "AmpNoSym"), "AMP symmetry")
        require((amp["disc_batch_size"], amp["replay_capacity"]) == ((64, 4096) if is_debug else (512, 200_000)),
                "AMP batch and replay capacity")

    print(f"Verified {task} | {type(env).__name__} | {type(agent).__name__} | {env.scene.num_envs} envs", flush=True)


def main():
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--motion_dir", "--motion-dir", help="Override the AMP expert motion directory.")
    AppLauncher.add_app_launcher_args(parser)
    args = parse_args(parser)
    if args is None:
        return

    with isaac_session(args):
        import gymnasium as gym

        import g1_locomotion.tasks  # noqa: F401

        for variant in TASK_CONFIGS:
            task = f"G1-Locomotion-Rough-{variant}-v0"
            check_task(task, gym.spec(task), args.motion_dir)


if __name__ == "__main__":
    raise SystemExit(run_supervised(main))
