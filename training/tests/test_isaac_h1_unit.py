"""CPU regressions for Isaac Lab config construction and the process boundary."""

import ast
from copy import deepcopy
from dataclasses import dataclass, field, make_dataclass
import os
from pathlib import Path
import subprocess
import sys
from textwrap import dedent
from types import SimpleNamespace as NS

import pytest

from g1_locomotion.contracts import COMMAND_MAX, COMMAND_MAX_V2
from test_estimator_unit import class_cfg, rough_env_for_test

TRAINING = Path(__file__).resolve().parents[1]
PACKAGE = TRAINING / "g1_locomotion"


def _factory(value):
    # Isaac Lab 的工厂返回原始默认值，父类 post-init 才深拷贝。
    return field(default_factory=lambda: value)


def test_isaac_config_inheritance_and_instance_isolation():
    class Parent:
        def __post_init__(self):
            for name, value in vars(self).items():
                setattr(self, name, deepcopy(value))

    def parent(name, **defaults):
        return make_dataclass(name, [(key, object, _factory(value)) for key, value in defaults.items()], bases=(Parent,))

    def configclass(cls):
        defaults = {key: value for key, value in vars(cls).items() if not key.startswith("_")}
        cls.__annotations__ = {key: object for key in defaults}
        for key, value in defaults.items():
            setattr(cls, key, _factory(value))
        return dataclass(cls)

    def ranges(limits):
        return NS(**dict(zip(("lin_vel_x", "lin_vel_y", "ang_vel_z"), limits, strict=True)))

    ns = {
        "configclass": configclass,
        "LocomotionSceneCfg": parent("LocomotionSceneCfg", height_scanner=NS(pattern_cfg="legacy", ray_alignment="yaw"),
                                     left_foot_scan=True, right_foot_scan=True),
        "CommandsCfg": parent("CommandsCfg", base_velocity=NS(limit_ranges=ranges(COMMAND_MAX), heading_command=False)),
        "RewardsCfg": parent(
            "RewardsCfg", track_ang_vel_z=NS(weight=0.75, params={"std": 0.5, "command_name": "base_velocity"}),
            base_height=NS(weight=-10.0), upright=NS(weight=-5.0), joint_deviation_hip_roll_yaw=NS(weight=-1.0),
            joint_deviation_waists=NS(weight=-1.0), gait=True, feet_clearance=True, joint_deviation_arms=True,
        ),
        "patterns": NS(GridPatternCfg=NS),
        "curriculums": NS(CurriculumVelocityCommandCfg=NS(Ranges=NS)),
        "COMMAND_MAX_V2": COMMAND_MAX_V2,
        "RewardTermCfg": NS,
        "core": NS(lin_vel_z_l2="lin_vel_z_l2", joint_acc_l2="joint_acc_l2"),
    }
    for file, names in (("rough_env_cfg.py", ("LocomotionV2SceneCfg",)),
                        ("v2_cfgs.py", ("LocomotionAmpV2SceneCfg", "CommandsV2Cfg", "RewardsV2Cfg", "RewardsAmpV2Cfg"))):
        source = PACKAGE / "tasks" / file
        nodes = [class_cfg(source, name) for name in names]
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), "exec"), ns)

    amp = ns["RewardsAmpV2Cfg"]()
    baseline = ns["RewardsV2Cfg"]()
    amp.track_ang_vel_z.params["command_name"] = "changed"
    amp.joint_deviation_waists.weight = -10.0
    assert amp.track_ang_vel_z.weight == 1.25 and amp.track_ang_vel_z.params["std"] == 0.70
    assert amp.gait is amp.feet_clearance is amp.joint_deviation_arms is None
    assert baseline.track_ang_vel_z.params == {"std": 0.70, "command_name": "base_velocity"}
    assert baseline.gait and baseline.joint_deviation_waists.weight == -0.25
    legacy = ns["RewardsCfg"]()
    assert legacy.track_ang_vel_z.params["std"] == 0.5 and legacy.track_ang_vel_z.weight == 0.75
    assert legacy.joint_deviation_waists.weight == -1.0
    assert ns["RewardsAmpV2Cfg"]().joint_deviation_waists.weight == -0.1

    scene = ns["LocomotionV2SceneCfg"]()
    assert scene.height_scanner.pattern_cfg == NS(size=(1.0, 0.8), resolution=0.1, ordering="xy")
    assert scene.height_scanner.ray_alignment == "yaw"
    scene.height_scanner.pattern_cfg.ordering = "yx"
    assert ns["LocomotionV2SceneCfg"]().height_scanner.pattern_cfg.ordering == "xy"
    assert ns["LocomotionSceneCfg"]().height_scanner.pattern_cfg == "legacy"
    assert ns["LocomotionAmpV2SceneCfg"]().left_foot_scan is None
    assert ns["LocomotionV2SceneCfg"]().left_foot_scan is True

    commands = ns["CommandsV2Cfg"]()
    assert commands.base_velocity.limit_ranges == ranges(COMMAND_MAX_V2)
    assert not commands.base_velocity.heading_command
    commands.base_velocity.limit_ranges.lin_vel_x = (0, 0)
    assert ns["CommandsV2Cfg"]().base_velocity.limit_ranges == ranges(COMMAND_MAX_V2)
    assert ns["CommandsCfg"]().base_velocity.limit_ranges == ranges(COMMAND_MAX)

    template = NS(terrain=NS(physics_material=None), contact_forces=NS(), height_scanner=NS(),
                  left_foot_scan=None, right_foot_scan=None)
    rough_env_for_test(template).scene.height_scanner.update_period = 1.0
    assert not hasattr(template.height_scanner, "update_period")
    assert rough_env_for_test(template).scene.height_scanner.update_period == 0.02


def test_no_isaac_config_value_reads_on_classes():
    invalid = []
    for path in PACKAGE.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if (isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load) and isinstance(node.value, ast.Name)
                    and node.value.id.endswith("Cfg") and node.attr[0].islower()):
                invalid.append(f"{path.name}:{node.lineno} {ast.unparse(node)}")
    assert invalid == []


@pytest.fixture
def worker(tmp_path):
    script = tmp_path / "sim_worker.py"
    script.write_text(dedent("""\
        import argparse
        import os
        import sys
        from types import SimpleNamespace as NS
        from g1_locomotion.utils.isaac_process import isaac_session, parse_args, run_supervised

        def close_app():
            print('closing app')
            if mode in ('failure_fast_exit', 'close_fast_exit', 'cleanup_fast_exit'):
                os._exit(0)
            if mode == 'close_signal':
                import resource
                import signal
                resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
                os.kill(os.getpid(), signal.SIGSEGV)
            if mode in ('failure', 'app_cleanup_failure'):
                raise LookupError('app cleanup failed')

        class AppLauncher:
            def __init__(self, args, *, fast_shutdown):
                assert fast_shutdown is True
                if mode == 'launch_fast_exit':
                    os._exit(0)
                self.app = NS(close=close_app)

        def close_env():
            print('closing env')
            if mode in ('failure', 'cleanup_failure', 'cleanup_fast_exit'):
                raise ValueError('env cleanup failed')

        def main():
            if parse_args(argparse.ArgumentParser()) is None:
                return
            with isaac_session(NS()) as on_close:
                on_close(close_env)
                if mode in ('failure', 'failure_fast_exit'):
                    raise RuntimeError('training failed')
                print('finished export')

        mode = os.environ['G1_TEST_WORKER_MODE']
        sys.modules['isaaclab.app'] = NS(AppLauncher=AppLauncher)
        raise SystemExit(run_supervised(main))
    """))

    def run(mode, *args):
        env = {**os.environ, "PYTHONPATH": str(TRAINING), "G1_TEST_WORKER_MODE": mode}
        env.pop("_G1_ISAAC_COMPLETION_FILE", None)
        return subprocess.run([sys.executable, str(script), *args], env=env, capture_output=True, text=True, timeout=15)

    return run


def test_isaac_supervisor_success_and_help(worker):
    success = worker("normal")
    assert success.returncode == 0 and not success.stderr
    assert success.stdout.splitlines() == ["finished export", "closing env", "ISAAC WORK COMPLETED; closing Kit", "closing app"]
    help_result = worker("normal", "--help")
    assert help_result.returncode == 0 and "usage:" in help_result.stdout
    assert "closing app" not in help_result.stdout


@pytest.mark.parametrize("mode", ["launch_fast_exit", "failure_fast_exit", "cleanup_fast_exit"])
def test_isaac_supervisor_rejects_fake_success(worker, mode):
    result = worker(mode)
    assert result.returncode == 1
    assert "status 0 before completion" in result.stderr
    if mode == "failure_fast_exit":
        assert "Traceback (most recent call last)" in result.stderr
        assert "RuntimeError: training failed" in result.stderr


@pytest.mark.parametrize("mode, primary", [("failure", "RuntimeError: training failed"),
                                             ("cleanup_failure", "ValueError: env cleanup failed")])
def test_isaac_cleanup_keeps_primary_error(worker, mode, primary):
    result = worker(mode)
    assert result.returncode == 1 and "Traceback (most recent call last)" in result.stderr
    assert "ValueError: env cleanup failed" in result.stderr
    if mode == "failure":
        assert "LookupError: app cleanup failed" in result.stderr
    assert result.stderr.strip().endswith(primary)
    assert result.stdout.splitlines()[-3:] == ["closing env", "ISAAC WORK FAILED; closing Kit", "closing app"]


def test_h2_accepts_successful_fast_shutdown(worker):
    result = worker("close_fast_exit")
    assert result.returncode == 0
    assert "ISAAC WORK COMPLETED" in result.stdout


def test_h2_rejects_sigsegv_after_completion(worker):
    result = worker("close_signal")
    assert result.returncode == 139
    assert "ISAAC WORK COMPLETED" in result.stdout


def test_h2_rejects_app_cleanup_failure(worker):
    result = worker("app_cleanup_failure")
    assert result.returncode == 1
    assert "LookupError: app cleanup failed" in result.stderr
