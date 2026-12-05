#!/usr/bin/env python3
"""Launch Isaac Lab training and export the finished policy."""

import argparse
import importlib
import json
import subprocess
from datetime import datetime
from pathlib import Path

from g1_locomotion.contracts import COMMAND_AXES


def _load_entry_point(value):
    module, name = value.split(":", 1)
    return getattr(importlib.import_module(module), name)()


def _write_run_metadata(run_dir, task, env_cfg, iterations):
    repo_dir = Path(__file__).resolve().parents[2]

    def git_output(*args):
        try:
            return subprocess.check_output(
                ["git", *args], cwd=repo_dir, stderr=subprocess.DEVNULL, text=True, timeout=5,
            ).strip()
        except (OSError, subprocess.SubprocessError):
            return None

    git_commit = git_output("rev-parse", "HEAD")
    git_status = git_output("status", "--porcelain")
    payload = env_cfg.events.payload
    command = env_cfg.commands.base_velocity
    metadata = {
        "task": task,
        "seed": env_cfg.seed,
        "num_envs": env_cfg.scene.num_envs,
        "max_iterations": iterations,
        "git_commit": git_commit or "unknown",
        "git_dirty": "unknown" if git_status is None else bool(git_status),
        "payload_body": None if payload is None else payload.params["asset_cfg"].body_names[0],
        "command_start_ranges": {axis: getattr(command.ranges, axis) for axis in COMMAND_AXES},
        "command_max_ranges": {axis: getattr(command.limit_ranges, axis) for axis in COMMAND_AXES},
    }
    path = run_dir / "params" / "run_meta.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print("Run metadata " + json.dumps(metadata), flush=True)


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
        iterations = args.max_iterations if args.max_iterations is not None else agent_cfg.max_iterations
        _write_run_metadata(run_dir, args.task, env_cfg, iterations)
        env = RslRlVecEnvWrapper(gym.make(args.task, cfg=env_cfg))
        runner = EstimatorRunner(env, agent_cfg.to_dict(), log_dir=str(run_dir), device=device)
        if args.resume is not None:
            runner.load(str(args.resume), map_location=device)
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
