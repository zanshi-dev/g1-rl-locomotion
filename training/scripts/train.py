#!/usr/bin/env python3
"""Launch Isaac Lab training and export the finished policy."""

import argparse
import importlib
from datetime import datetime
from pathlib import Path


def _load_entry_point(value):
    module, name = value.split(":", 1)
    return getattr(importlib.import_module(module), name)()


def main():
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default="G1-Locomotion-Rough-Full-v0")
    parser.add_argument("--num-envs", type=int)
    parser.add_argument("--max-iterations", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--log-dir", type=Path)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    for name in ("num_envs", "max_iterations"):
        value = getattr(args, name)
        if value is not None and value <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")

    launcher = AppLauncher(args)
    app = launcher.app
    env = None
    try:
        import gymnasium as gym
        from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

        import g1_locomotion.tasks  # noqa: F401
        from g1_locomotion.algos.estimator_runner import EstimatorRunner
        from g1_locomotion.assets.g1_explicit import G1_URDF
        from g1_locomotion.utils.export_deploy import export_deploy

        if not G1_URDF.is_file():
            raise FileNotFoundError(f"Set UNITREE_ROS_DIR to the Unitree ROS checkout. Missing {G1_URDF}")
        spec = gym.spec(args.task)
        env_cfg = _load_entry_point(spec.kwargs["env_cfg_entry_point"])
        agent_cfg = _load_entry_point(spec.kwargs["rsl_rl_cfg_entry_point"])
        if args.num_envs is not None:
            env_cfg.scene.num_envs = args.num_envs
        if args.seed is not None:
            agent_cfg.seed = args.seed
        env_cfg.seed = agent_cfg.seed
        device = args.device or env_cfg.sim.device
        env_cfg.sim.device = device

        run_dir = (args.log_dir or Path("logs") / args.task / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")).resolve()
        env = RslRlVecEnvWrapper(gym.make(args.task, cfg=env_cfg))
        runner = EstimatorRunner(env, agent_cfg.to_dict(), log_dir=str(run_dir), device=device)
        if args.resume is not None:
            runner.load(str(args.resume), map_location=device)
        iterations = args.max_iterations if args.max_iterations is not None else agent_cfg.max_iterations
        runner.learn(num_learning_iterations=iterations, init_at_random_ep_len=False)
        if not runner.disable_logs:
            onnx_path, yaml_path, difference = export_deploy(env.unwrapped, runner.alg.policy, run_dir)
            print(f"Exported {onnx_path} and {yaml_path}; max_abs_diff={difference:.9g}")
    finally:
        try:
            if env is not None:
                env.close()
        finally:
            app.close()


if __name__ == "__main__":
    main()
