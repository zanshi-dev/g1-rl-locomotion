#!/usr/bin/env python3
"""Launch Isaac Lab training and export the finished policy."""

import argparse
import hashlib
import importlib
import json
import subprocess
from datetime import datetime
from pathlib import Path

from g1_locomotion.contracts import COMMAND_AXES, VERIFIED_G1_URDF_SHA256
from g1_locomotion.utils.isaac_process import isaac_session, parse_args, run_supervised


def _load_entry_point(value):
    module, name = value.split(":", 1)
    return getattr(importlib.import_module(module), name)()


def _preflight_amp_motion(agent_cfg, motion_dir=None):
    amp_cfg = agent_cfg.algorithm.get("amp_cfg")
    if not amp_cfg:
        return
    source = motion_dir or amp_cfg.get("motion_dir")
    if not source:
        raise FileNotFoundError("AMP motion directory is unset. Set --motion_dir or G1_AMP_MOTION_DIR.")
    path = Path(source).expanduser().resolve()
    if not path.is_dir() or not any(clip.is_file() for clip in path.glob("*.npz")):
        raise FileNotFoundError(f"AMP motion directory has no .npz files: {path}. Check --motion_dir or G1_AMP_MOTION_DIR.")
    amp_cfg["motion_dir"] = str(path)


def _preflight_urdf(path, *, verify_hash=False, allow_unverified=False):
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Robot URDF missing at {path}. Check G1_URDF_PATH or UNITREE_ROS_DIR.")
    if verify_hash and not allow_unverified:
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != VERIFIED_G1_URDF_SHA256:
            raise ValueError(
                f"G1 v2 URDF SHA-256 mismatch at {path}: expected {VERIFIED_G1_URDF_SHA256}, got {actual}. "
                "Set G1_URDF_PATH to the verified g1_29dof.urdf or explicitly pass --allow_unverified_urdf."
            )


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
    return git_status


def main():
    import gymnasium as gym
    from isaaclab.app import AppLauncher

    import g1_locomotion.tasks  # noqa: F401

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default="G1-Locomotion-Rough-Full-v0")
    parser.add_argument("--num-envs", type=int)
    parser.add_argument("--max-iterations", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--log-dir", type=Path)
    parser.add_argument("--motion_dir", "--motion-dir", help="Override the AMP expert motion directory.")
    parser.add_argument(
        "--allow_unverified_urdf", "--allow-unverified-urdf", action="store_true",
        help="Skip the G1 v2 URDF SHA-256 comparison.",
    )
    AppLauncher.add_app_launcher_args(parser)
    args = parse_args(parser)
    if args is None:
        return
    for name in ("num_envs", "max_iterations"):
        value = getattr(args, name)
        if value is not None and value <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")

    spec = gym.spec(args.task)
    agent_cfg = _load_entry_point(spec.kwargs["rsl_rl_cfg_entry_point"])
    _preflight_amp_motion(agent_cfg, args.motion_dir)

    with isaac_session(args) as on_close:
        from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

        from g1_locomotion.algos.estimator_runner import EstimatorRunner
        from g1_locomotion.tasks.agent_cfg import RoughAmpH4RunnerCfg
        from g1_locomotion.tasks.v2_cfgs import RoughBaselineV2EnvCfg
        from g1_locomotion.utils.export_deploy import export_deploy

        env_cfg = _load_entry_point(spec.kwargs["env_cfg_entry_point"])
        _preflight_urdf(
            env_cfg.scene.robot.spawn.asset_path,
            verify_hash=isinstance(env_cfg, RoughBaselineV2EnvCfg),
            allow_unverified=args.allow_unverified_urdf,
        )
        if args.num_envs is not None:
            env_cfg.scene.num_envs = args.num_envs
        if args.seed is not None:
            agent_cfg.seed = args.seed
        env_cfg.seed = agent_cfg.seed
        device = args.device or env_cfg.sim.device
        env_cfg.sim.device = device

        run_dir = (args.log_dir or Path("logs") / args.task / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")).resolve()
        iterations = args.max_iterations if args.max_iterations is not None else agent_cfg.max_iterations
        git_status = _write_run_metadata(run_dir, args.task, env_cfg, iterations)
        raw_env = gym.make(args.task, cfg=env_cfg)
        on_close(raw_env.close)
        env = RslRlVecEnvWrapper(raw_env)
        runner = EstimatorRunner(env, agent_cfg.to_dict(), log_dir=str(run_dir), device=device)
        if args.resume is not None:
            runner.load(str(args.resume), map_location=device)
        telemetry = None
        if isinstance(agent_cfg, RoughAmpH4RunnerCfg):
            from g1_locomotion.utils.h4_metadata import H4RunMetadata

            telemetry = H4RunMetadata(run_dir, env.unwrapped, agent_cfg, git_status)
            runner.checkpoint_observer = telemetry.checkpoint
            telemetry.write("learning")
        runner.learn(num_learning_iterations=iterations, init_at_random_ep_len=False)
        if telemetry is not None:
            telemetry.write("learning_returned")
        if not runner.disable_logs:
            onnx_path, yaml_path, difference = export_deploy(env.unwrapped, runner.alg.policy, run_dir)
            if telemetry is not None:
                telemetry.verify_export(yaml_path)
            print(f"Exported {onnx_path} and {yaml_path}; max_abs_diff={difference:.9g}")


if __name__ == "__main__":
    raise SystemExit(run_supervised(main))
