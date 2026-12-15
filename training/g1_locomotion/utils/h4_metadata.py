"""Write H4 resolved configuration and live course snapshots at checkpoint boundaries."""

import hashlib
import importlib.metadata
import json
import math
import platform
from pathlib import Path

import yaml

from g1_locomotion.contracts import COMMAND_AXES


def file_identity(path):
    path = Path(path)
    with path.open("rb") as stream:
        return {"name": path.name, "bytes": path.stat().st_size,
                "sha256": hashlib.file_digest(stream, "sha256").hexdigest()}


def effective_config(rewards, command, agent_cfg):
    from g1_locomotion.mdp.h4_commands import CATEGORIES, MINIMUM, PROBABILITIES
    from g1_locomotion.mdp.h4_support import SUPPORT
    from g1_locomotion.tasks.h4_cfgs import H4_TRACKING

    terms = {name: {"std": term.params["std"], "weight": term.weight}
             for name in H4_TRACKING for term in (rewards(name),)}
    support = rewards("support_alternation")
    return {
        "tracking": terms,
        "style_weight": agent_cfg.algorithm["amp_cfg"]["style_weight"],
        "support_alternation": {"weight": support.weight, **{key: support.params[key] for key in SUPPORT},
                                "foot_names": support.params["sensor_cfg"].body_names},
        "sampling": {"probabilities": dict(zip(CATEGORIES, PROBABILITIES, strict=True)),
                     "resampling_time_s": command.resampling_time_range,
                     "heading_command": command.heading_command,
                     "pure_min": dict(zip(COMMAND_AXES, MINIMUM, strict=True)),
                     "live_ranges": {axis: getattr(command.ranges, axis) for axis in COMMAND_AXES},
                     "deployment_limits": {axis: getattr(command.limit_ranges, axis) for axis in COMMAND_AXES}},
    }


def software_versions():
    versions = {"platform": platform.platform(), "python": platform.python_version()}
    for name in ("isaaclab", "isaaclab-rl", "isaacsim", "rsl-rl-lib", "torch", "onnx", "onnxruntime"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def direction_exposure(command, step_dt):
    from g1_locomotion.mdp.h4_commands import DIRECTIONS

    directions = {}
    for name, data in zip(DIRECTIONS, command.direction_stats.tolist(), strict=True):
        count, alive, ended, survived, *axes = data
        directions[name] = {
            "samples": int(count), "effective_s": count * step_dt,
            "surviving_samples": int(alive), "sample_survival_fraction": alive / count if count else None,
            "completed_episodes_at_this_direction": int(ended),
            "episode_survival_fraction": survived / ended if ended else None,
            "pure_axis_samples": dict(zip(COMMAND_AXES, map(int, axes[:3]), strict=True)),
            "pure_axis_signed_completion": {axis: total / n if n else None
                                            for axis, n, total in zip(COMMAND_AXES, axes[:3], axes[3:6], strict=True)},
            "mixed_axis_samples": dict(zip(COMMAND_AXES, map(int, axes[6:9]), strict=True)),
            "mixed_axis_effective_s": dict(zip(COMMAND_AXES, (n * step_dt for n in axes[6:9]), strict=True)),
            "mixed_axis_rmse": {axis: math.sqrt(total / n) if n else None
                                for axis, n, total in zip(COMMAND_AXES, axes[6:9], axes[9:12], strict=True)},
        }
    return directions


class H4RunMetadata:
    def __init__(self, run_dir, env, agent_cfg, git_status):
        from .export_deploy import deploy_config

        self.env = env
        self.agent_cfg = agent_cfg
        self.command = env.command_manager.get_term("base_velocity")
        self.params = Path(run_dir) / "params"
        self.meta_path = self.params / "run_meta.json"
        self.metadata = json.loads(self.meta_path.read_text(encoding="utf-8"))
        urdf = env.cfg.scene.robot.spawn.asset_path
        motion = Path(agent_cfg.algorithm["amp_cfg"]["motion_dir"])
        clips = [file_identity(path) for path in sorted(motion.glob("*.npz"))]
        if len(clips) != 125:
            raise ValueError(f"H4 expects 125 original expert clips, got {len(clips)} from {motion}")
        self.metadata.update(config_resolution="runtime_managers", git_status=git_status,
                             software=software_versions(),
                             assets={"urdf_path": str(urdf), "urdf": file_identity(urdf),
                                     "motion_directory": str(motion), "motion_clips": clips})
        self.initial_deploy = deploy_config(env)
        (self.params / "deploy_initial.yaml").write_text(
            yaml.safe_dump(self.initial_deploy, sort_keys=False), encoding="utf-8",
        )
        self.write("initialized")

    def write(self, stage, checkpoint=None):
        from g1_locomotion.mdp.h4_commands import CATEGORIES

        env = self.env
        runtime = {
            "stage": stage, "environment_control_steps": env.common_step_counter,
            "effective_config": effective_config(env.reward_manager.get_term_cfg, self.command.cfg, self.agent_cfg),
            "curriculum": {axis: {k: state.get(k) for k in ("level", "last_check", "last_score", "last_survival")}
                           for axis in ("xy", "yaw")
                           for state in (getattr(env, f"g1_{axis}_cmd_state_v2", {}),)},
            "resampled_categories": dict(zip(CATEGORIES, self.command.category_counts.tolist(), strict=True)),
            "direction_exposure": direction_exposure(self.command, env.step_dt),
        }
        if checkpoint is not None:
            runtime["checkpoint"] = Path(checkpoint).name
            self.metadata["last_checkpoint"] = runtime
        self.metadata["h4_runtime"] = runtime
        if checkpoint is not None:
            destination = self.params / f"{Path(checkpoint).stem}.json"
            self._write_json(destination, runtime)
        self._write_json(self.meta_path, self.metadata)

    @staticmethod
    def _write_json(path, value):
        pending = path.with_suffix(".json.tmp")
        pending.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        pending.replace(path)

    def checkpoint(self, path):
        self.write("checkpoint_saved", path)

    def verify_export(self, path):
        if yaml.safe_load(Path(path).read_text(encoding="utf-8")) != self.initial_deploy:
            raise ValueError("Final deployment configuration differs from the H4 initial deployment contract")
        self.write("export_verified")
