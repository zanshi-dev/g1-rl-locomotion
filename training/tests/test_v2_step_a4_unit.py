import ast
import hashlib
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import pytest

from g1_locomotion.contracts import VERIFIED_G1_URDF_SHA256
from g1_locomotion.tasks.agent_cfg import (
    RoughAmpDebugV2RunnerCfg,
    RoughAmpFullV2RunnerCfg,
    RoughAmpNoSymV2RunnerCfg,
    RoughBaselineV2RunnerCfg,
    default_amp_motion_dir,
)

REPO = Path(__file__).resolve().parents[2]
TASKS = REPO / "training/g1_locomotion/tasks"
TRAIN = REPO / "training/scripts/train.py"


def _classes(path):
    return {node.name: node for node in ast.parse(path.read_text()).body if isinstance(node, ast.ClassDef)}


def _fields(cls):
    fields = {}
    for node in cls.body:
        if isinstance(node, ast.Assign):
            fields[node.targets[0].id] = node.value
        elif isinstance(node, ast.AnnAssign):
            fields[node.target.id] = node.value
    return fields


def _kwargs(call):
    return {arg.arg: arg.value for arg in call.keywords}


def test_amp_task_registrations():
    expected = {
        "AmpFull": ("v2_cfgs:RoughAmpV2EnvCfg", "RoughAmpFullV2RunnerCfg"),
        "AmpNoSym": ("v2_cfgs:RoughAmpV2EnvCfg", "RoughAmpNoSymV2RunnerCfg"),
        "AmpDebug": ("v2_cfgs:RoughAmpDebugV2EnvCfg", "RoughAmpDebugV2RunnerCfg"),
    }
    tree = ast.parse((TASKS / "__init__.py").read_text())
    registry = next(node.value for node in tree.body if isinstance(node, ast.Assign) and node.targets[0].id == "TASKS")
    declared = ast.literal_eval(registry)
    for variant, (env, runner) in expected.items():
        assert declared[variant] == (env, runner)
        spec = gym.spec(f"G1-Locomotion-Rough-{variant}-v0")
        assert spec.kwargs == {
            "env_cfg_entry_point": f"g1_locomotion.tasks.{env}",
            "rsl_rl_cfg_entry_point": f"g1_locomotion.tasks.agent_cfg:{runner}",
        }


def test_amp_observation_preserves_joint_and_body_order():
    classes = _classes(TASKS / "v2_cfgs.py")
    obs = _fields(classes["AmpObsCfg"])
    assert set(obs) == {"concatenate_terms", "enable_corruption", "amp_state"}
    assert ast.literal_eval(obs["concatenate_terms"]) is True
    assert ast.literal_eval(obs["enable_corruption"]) is False
    term = _kwargs(obs["amp_state"])
    assert ast.unparse(term["func"]) == "observations.amp_state_77"
    params = {ast.literal_eval(key): val for key, val in zip(term["params"].keys, term["params"].values, strict=True)}
    for key, names, order in (("asset_cfg", "joint_names", "POLICY_JOINT_NAMES"),
                              ("key_body_cfg", "body_names", "AMP_KEY_BODIES")):
        cfg = params[key]
        assert ast.unparse(cfg.func) == "SceneEntityCfg"
        assert ast.literal_eval(cfg.args[0]) == "robot"
        assert ast.literal_eval(_kwargs(cfg)["preserve_order"]) is True
        assert ast.unparse(_kwargs(cfg)[names]) == f"list({order})"
    assert ast.unparse(params["sensor_cfg"]) == "SceneEntityCfg('height_scanner')"
    assert classes["AmpObservationsV2Cfg"].bases[0].id == "ObservationsV2Cfg"
    assert ast.unparse(_fields(classes["AmpObservationsV2Cfg"])["amp"]) == "AmpObsCfg()"


def test_amp_scene_has_no_foot_rays_and_keeps_height_scanner():
    classes = _classes(TASKS / "v2_cfgs.py")
    scene = classes["LocomotionAmpV2SceneCfg"]
    assert scene.bases[0].id == "LocomotionV2SceneCfg"
    assert {name: ast.literal_eval(value) for name, value in _fields(scene).items()} == {
        "left_foot_scan": None, "right_foot_scan": None,
    }
    amp_env = _fields(classes["RoughAmpV2EnvCfg"])
    assert classes["RoughAmpV2EnvCfg"].bases[0].id == "RoughBaselineV2EnvCfg"
    assert ast.unparse(amp_env["scene"].func) == "LocomotionAmpV2SceneCfg"
    assert ast.unparse(_kwargs(amp_env["scene"])["robot"].func) == "G1_EXPLICIT_V2_CFG.replace"
    assert ast.unparse(amp_env["observations"]) == "AmpObservationsV2Cfg()"
    assert ast.unparse(amp_env["rewards"]) == "RewardsAmpV2Cfg()"
    debug_env = classes["RoughAmpDebugV2EnvCfg"]
    assert debug_env.bases[0].id == "RoughAmpV2EnvCfg"
    assert "self.scene.num_envs = 64" in ast.unparse(debug_env)

    rough = _classes(TASKS / "rough_env_cfg.py")["RoughEnvCfg"]
    init = next(node for node in rough.body if isinstance(node, ast.FunctionDef) and node.name == "__post_init__")
    ns = {}
    exec(compile(ast.Module(body=[init], type_ignores=[]), str(TASKS / "rough_env_cfg.py"), "exec"), ns)
    scene = SimpleNamespace(terrain=SimpleNamespace(physics_material=None), contact_forces=SimpleNamespace(),
                            height_scanner=SimpleNamespace(), left_foot_scan=None, right_foot_scan=None)
    ns["__post_init__"](SimpleNamespace(scene=scene, sim=SimpleNamespace(physx=SimpleNamespace())))
    assert scene.height_scanner.update_period == 0.02
    assert scene.contact_forces.update_period == 0.005


def test_amp_rewards_remove_manual_gait_and_keep_tracking_and_safety():
    classes = _classes(TASKS / "v2_cfgs.py")
    assert classes["RewardsAmpV2Cfg"].bases[0].id == "RewardsV2Cfg"
    assert classes["RewardsV2Cfg"].bases[0].id == "RewardsCfg"
    amp = _fields(classes["RewardsAmpV2Cfg"])
    baseline = _fields(classes["RewardsV2Cfg"])
    rough = _fields(_classes(TASKS / "rough_env_cfg.py")["RewardsCfg"])
    assert all(ast.literal_eval(amp[key]) is None for key in ("gait", "feet_clearance", "joint_deviation_arms"))
    inherited = ("track_lin_vel_xy", "track_ang_vel_z", "alive", "energy", "action_rate", "joint_limits",
                 "feet_slide", "undesired_contacts")
    assert all(key in rough and key not in amp for key in inherited)
    assert set(inherited) & set(baseline) == {"track_ang_vel_z"}
    assert ast.literal_eval(_kwargs(rough["track_lin_vel_xy"])["weight"]) == 1.5
    yaw = _kwargs(baseline["track_ang_vel_z"])
    assert ast.literal_eval(yaw["weight"]) == 1.25
    assert next(ast.literal_eval(v) for k, v in zip(yaw["params"].keys, yaw["params"].values, strict=True)
                if isinstance(k, ast.Constant) and k.value == "std") == 0.70
    for key, weight in {"base_height": -1.0, "base_linear_velocity": -1.0, "upright": -2.5,
                        "joint_deviation_hip_roll_yaw": -0.1, "joint_deviation_waists": -0.1,
                        "joint_acc": -2.5e-7}.items():
        assert ast.literal_eval(_kwargs(amp[key])["weight"]) == weight
    assert ast.unparse(_kwargs(amp["base_linear_velocity"])["func"]) == "core.lin_vel_z_l2"
    assert ast.unparse(_kwargs(amp["joint_acc"])["func"]) == "core.joint_acc_l2"


def test_amp_runner_presets_differ_only_by_declared_variables():
    baseline = RoughBaselineV2RunnerCfg().to_dict()
    full = RoughAmpFullV2RunnerCfg().to_dict()
    no_sym = RoughAmpNoSymV2RunnerCfg().to_dict()
    debug = RoughAmpDebugV2RunnerCfg().to_dict()
    assert baseline["max_iterations"] == full["max_iterations"] == 3500
    assert baseline["algorithm"]["symmetry_cfg"] == full["algorithm"]["symmetry_cfg"] == {
        "use_data_augmentation": True, "use_mirror_loss": True, "mirror_loss_coeff": 0.5,
    }
    assert full["algorithm"]["class_name"] == "EstimatorAmpPPO"
    assert full["algorithm"]["amp_cfg"] == {
        "motion_dir": default_amp_motion_dir(), "style_weight": 1.5, "gp_weight": 10.0, "disc_lr": 1e-4,
        "disc_hidden_dims": (512, 256), "disc_updates": 2, "disc_batch_size": 2048, "replay_capacity": 200_000,
        "step_dt": 0.02, "use_amp_symmetry": True, "disc_max_grad_norm": 5.0,
    }
    assert no_sym["algorithm"].pop("symmetry_cfg") is None
    assert no_sym["algorithm"]["amp_cfg"].pop("use_amp_symmetry") is False
    assert debug["max_iterations"] == 20
    assert debug["algorithm"]["amp_cfg"]["disc_batch_size"] == 64
    assert debug["algorithm"]["amp_cfg"]["replay_capacity"] == 4096
    debug["max_iterations"] = 3500
    debug["algorithm"]["amp_cfg"].update(disc_batch_size=2048, replay_capacity=200_000)
    assert debug == full
    full["algorithm"].pop("symmetry_cfg")
    full["algorithm"]["amp_cfg"].pop("use_amp_symmetry")
    assert no_sym == full


def test_amp_motion_directory_env_override(monkeypatch, tmp_path):
    monkeypatch.delenv("G1_AMP_MOTION_DIR", raising=False)
    assert Path(default_amp_motion_dir()) == REPO / "logs/motion/lafan1_gmr/50hz_v2"
    monkeypatch.setenv("G1_AMP_MOTION_DIR", str(tmp_path))
    assert RoughAmpFullV2RunnerCfg().algorithm["amp_cfg"]["motion_dir"] == str(tmp_path)


@pytest.fixture
def train():
    spec = importlib.util.spec_from_file_location("g1_train_script", TRAIN)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_train_motion_preflight(train, tmp_path):
    agent = RoughAmpFullV2RunnerCfg()
    agent.algorithm["amp_cfg"]["motion_dir"] = ""
    with pytest.raises(FileNotFoundError, match="unset"):
        train._preflight_amp_motion(agent)
    with pytest.raises(FileNotFoundError, match=r"no \.npz files.*missing"):
        train._preflight_amp_motion(agent, tmp_path / "missing")
    with pytest.raises(FileNotFoundError, match=r"no \.npz files"):
        train._preflight_amp_motion(agent, tmp_path)
    (tmp_path / "directory.npz").mkdir()
    with pytest.raises(FileNotFoundError, match=r"no \.npz files"):
        train._preflight_amp_motion(agent, tmp_path)
    (tmp_path / "clip.npz").touch()
    train._preflight_amp_motion(agent, tmp_path)
    assert agent.algorithm["amp_cfg"]["motion_dir"] == str(tmp_path)
    train._preflight_amp_motion(agent, "")
    baseline = RoughBaselineV2RunnerCfg()
    train._preflight_amp_motion(baseline, tmp_path / "missing")
    assert "amp_cfg" not in baseline.algorithm


def test_train_urdf_preflight(train, monkeypatch, tmp_path):
    path = tmp_path / "g1_29dof.urdf"
    with pytest.raises(FileNotFoundError, match="URDF missing"):
        train._preflight_urdf(path, verify_hash=True, allow_unverified=True)
    data = b'<robot name="fixture"/>'
    path.write_bytes(data)
    assert train.VERIFIED_G1_URDF_SHA256 == VERIFIED_G1_URDF_SHA256
    with pytest.raises(ValueError, match=f"SHA-256 mismatch.*{VERIFIED_G1_URDF_SHA256}"):
        train._preflight_urdf(path, verify_hash=True)
    train._preflight_urdf(path, verify_hash=True, allow_unverified=True)
    train._preflight_urdf(path)
    monkeypatch.setattr(train, "VERIFIED_G1_URDF_SHA256", hashlib.sha256(data).hexdigest())
    train._preflight_urdf(path, verify_hash=True)
    path.write_bytes(data + b"\n")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        train._preflight_urdf(path, verify_hash=True)
