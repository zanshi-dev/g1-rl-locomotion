"""CPU contracts for H4. Isaac manager classes are represented by explicit fixtures."""

import ast
from collections import deque
from copy import deepcopy
import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import gymnasium
import pytest
import torch

from g1_locomotion.contracts import COMMAND_AXES, COMMAND_MAX_V2, COMMAND_START
from g1_locomotion.mdp.h4_support import SUPPORT, SupportWindow
from g1_locomotion.tasks.agent_cfg import RoughAmpFullV2RunnerCfg, RoughAmpH4RunnerCfg
from g1_locomotion.utils.h4_metadata import effective_config

PACKAGE = Path(__file__).resolve().parents[1] / "g1_locomotion"


def _configclass(cls):
    def init(self, **overrides):
        for base in reversed(cls.__mro__):
            for name, value in tuple(vars(base).items()):
                if not name.startswith("_") and (name in getattr(base, "__annotations__", {})
                                                  or not callable(value)):
                    setattr(self, name, deepcopy(value))
        vars(self).update(overrides)
        if hasattr(self, "__post_init__"):
            self.__post_init__()
    cls.__init__ = init
    if not hasattr(cls, "__post_init__"):
        cls.__post_init__ = lambda self: None
    return cls


def _module(monkeypatch, name, **members):
    module = ModuleType(name)
    vars(module).update(members)
    monkeypatch.setitem(sys.modules, name, module)
    return module


def _classes(path, names, scope):
    tree = ast.parse(path.read_text())
    nodes = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), scope)
    return tuple(scope[name] for name in names)


def _load(monkeypatch, name):
    spec = importlib.util.spec_from_file_location("g1_locomotion." + name,
                                                 PACKAGE / (name.replace(".", "/") + ".py"))
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


class CommandBase:
    def __init__(self, cfg, env):
        self.cfg, self._env, self.robot = cfg, env, env.scene["robot"]
        self.num_envs, self.device = env.num_envs, env.device
        self.vel_command_b = torch.zeros((self.num_envs, 3))
        self.time_left = torch.zeros(self.num_envs)
        self.is_standing_env = torch.zeros(self.num_envs, dtype=torch.bool)

    @property
    def command(self):
        return self.vel_command_b

    def _resample(self, ids):
        assert not isinstance(ids, slice)
        self.time_left[ids] = torch.rand(len(ids)) * 5 + 5
        self._resample_command(ids)

    def _update_metrics(self):
        return None


class TermBase:
    def __init__(self, cfg, env):
        self.cfg, self._env = cfg, env


class EnvBase:
    def step(self, action):
        self.common_step_counter += 1
        if self.reset_terminated.any():
            self._reset_idx(self.reset_terminated.nonzero().flatten())
        self.command_manager.get_term("base_velocity")._update_metrics()
        return action

    def _reset_idx(self, ids):
        self.scene["robot"].data.root_lin_vel_b[ids] = 0.


@pytest.fixture
def config(monkeypatch):
    def entity(name, **kw):
        return SimpleNamespace(name=name, **kw)

    class UniformCfg:
        Ranges = SimpleNamespace

    _module(monkeypatch, "isaaclab")
    _module(monkeypatch, "isaaclab.envs", mdp=SimpleNamespace(UniformVelocityCommand=CommandBase,
                                                           UniformVelocityCommandCfg=UniformCfg),
            ManagerBasedRLEnv=EnvBase)
    _module(monkeypatch, "isaaclab.utils", configclass=_configclass)
    _module(monkeypatch, "isaaclab.managers", ManagerTermBase=TermBase, RewardTermCfg=SimpleNamespace,
            SceneEntityCfg=entity)
    curriculum = _load(monkeypatch, "mdp.curriculums")
    mock_core = SimpleNamespace(**{name: (lambda: None) for name in ("is_alive", "action_rate_l2", "joint_pos_limits",
                                                                    "joint_deviation_l1", "undesired_contacts")})
    def quat_apply(q, x):
        from g1_locomotion.mdp.amp_state import quat_apply_inverse_wxyz
        return quat_apply_inverse_wxyz(torch.cat((q[:, :1], -q[:, 1:]), dim=-1), x)

    def quat_apply_yaw(q, x):
        w, a, b, c = q.unbind(-1)
        yaw = torch.atan2(2 * (w*c + a*b), 1 - 2 * (b*b + c*c))
        half = yaw / 2
        z = torch.zeros_like(half)
        return quat_apply(torch.stack((half.cos(), z, z, half.sin()), dim=-1), x)

    _module(monkeypatch, "isaaclab.utils.math", quat_apply_inverse=lambda q, x: x,
            quat_apply=quat_apply, quat_apply_yaw=quat_apply_yaw)
    production_events = _load(monkeypatch, "mdp.events")
    h4_events = _load(monkeypatch, "mdp.h4_events")
    _module(monkeypatch, "g1_locomotion.mdp.observations", FOOT_NAMES=("left_ankle_roll_link", "right_ankle_roll_link"),
            feet_contact=lambda env: None, pelvis_height_over_ground=lambda env: None)
    rewards = _load(monkeypatch, "mdp.rewards")
    rough, = _classes(PACKAGE / "tasks/rough_env_cfg.py", ("RewardsCfg",),
                      dict(configclass=_configclass, RewardTermCfg=SimpleNamespace, core=mock_core,
                           rewards=rewards, SceneEntityCfg=entity, feet_cfg=lambda: entity("robot")))
    _classes(PACKAGE / "tasks/v2_cfgs.py", ("RewardsV2Cfg", "RewardsAmpV2Cfg"), vars(
        _module(monkeypatch, "g1_locomotion.tasks._fixture_rewards", configclass=_configclass, RewardsCfg=rough)))
    h3_reward = sys.modules["g1_locomotion.tasks._fixture_rewards"].RewardsAmpV2Cfg

    @_configclass
    class RoughAmpV2EnvCfg:
        rewards: h3_reward = h3_reward()
        # Unrelated sections are deliberately shared fixture values, not fake Isaac resolution.
        observations = ("policy", "critic", "estimator_gt", "amp")
        actions = ("JointPositionAction",)
        events: SimpleNamespace = SimpleNamespace(push=SimpleNamespace(
            func=production_events.push_velocity, mode="interval", interval_range_s=(6.,10.),
            params={"asset_cfg":entity("robot")}))


    _module(monkeypatch, "g1_locomotion.tasks.v2_cfgs", RewardsAmpV2Cfg=h3_reward,
            RoughAmpV2EnvCfg=RoughAmpV2EnvCfg)
    cmd = _load(monkeypatch, "mdp.h4_commands")
    h4 = _load(monkeypatch, "tasks.h4_cfgs")
    return SimpleNamespace(h4=h4, cmd=cmd, h3=RoughAmpV2EnvCfg, curriculum=curriculum, rewards=rewards,
                           events=production_events, h4_events=h4_events)


def _env(n):
    return SimpleNamespace(num_envs=n, device="cpu", step_dt=.02, common_step_counter=0,
                           cfg=SimpleNamespace(curriculum=SimpleNamespace(terrain_levels=object())),
                           scene={"robot": SimpleNamespace(data=SimpleNamespace(
                               root_lin_vel_b=torch.zeros(n, 3), root_ang_vel_b=torch.zeros(n, 3)))},
                           reset_terminated=torch.zeros(n, dtype=torch.bool),
                           reset_time_outs=torch.zeros(n, dtype=torch.bool))


def test_task_config_isolation_and_manager_parameters(config):
    h4 = config.h4
    a, b = h4.RoughAmpH4NoSupportEnvCfg(), h4.RoughAmpH4EnvCfg()
    assert isinstance(b, config.h3)
    ca, cb = (effective_config(env.rewards.__dict__.__getitem__, env.commands.base_velocity, RoughAmpH4RunnerCfg())
              for env in (a, b))
    assert ca["support_alternation"]["weight"] == 0 and cb["support_alternation"]["weight"] == .25
    ca["support_alternation"]["weight"] = .25
    assert ca == cb
    assert cb["tracking"] == {name: {"std": std, "weight": weight} for name, (std, weight) in
                               zip(h4.H4_TRACKING, ((.50,1.25),(.35,1.25),(.70,.90),(.55,.90)), strict=True)}
    assert cb["support_alternation"]["foot_names"] == ["left_ankle_roll_link", "right_ankle_roll_link"]
    assert b.rewards.support_alternation.params["sensor_cfg"].preserve_order
    assert b.rewards.track_lin_vel_xy.func is config.rewards.track_lin_vel_xy
    assert b.rewards.track_ang_vel_z.func is config.rewards.track_ang_vel_z
    b.commands.base_velocity.ranges.lin_vel_x = (-.1, .1)
    assert a.commands.base_velocity.ranges.lin_vel_x == COMMAND_START[0]
    for k, v in (("upright", -2.5), ("energy", -2e-5), ("action_rate", -.05), ("feet_slide", -.2)):
        assert getattr(a.rewards, k).weight == getattr(b.rewards, k).weight == getattr(config.h3().rewards, k).weight == v
    h3 = config.h3().rewards
    assert (h3.track_lin_vel_xy.weight, h3.track_ang_vel_z.weight) == (1.5, 1.25)
    assert not hasattr(h3, "support_alternation")
    for variant in ("AmpH4", "AmpH4NoSupport"):
        spec = gymnasium.spec(f"G1-Locomotion-Rough-{variant}-v0")
        assert spec.kwargs["rsl_rl_cfg_entry_point"].endswith(":RoughAmpH4RunnerCfg")
    for variant in ("AmpFull", "AmpNoSym", "BaselineV2", "AmpDebug"):
        assert gymnasium.spec(f"G1-Locomotion-Rough-{variant}-v0").entry_point == "isaaclab.envs:ManagerBasedRLEnv"


def test_runner_only_changes_style():
    before = RoughAmpFullV2RunnerCfg().to_dict()
    after = RoughAmpH4RunnerCfg().to_dict()
    assert before["algorithm"]["amp_cfg"]["style_weight"] == 2.5
    assert after["algorithm"]["amp_cfg"]["style_weight"] == 1.5
    before["algorithm"]["amp_cfg"]["style_weight"] = 1.5
    assert before == after


def test_tracking_symmetry_full_score_and_single_terrain_side_effect(config):
    env = _env(3)
    env.command_manager = SimpleNamespace(get_command=lambda name: torch.tensor([[.3,-.2,.5],[-.3,.2,-.5],[0.,0.,0.]]))
    robot = env.scene["robot"].data
    robot.root_lin_vel_b[:2] = torch.tensor([[.1,-.3,1.],[-.1,.3,-1.]])
    robot.root_ang_vel_b[:, 2] = torch.tensor([.2,-.2,0.])
    rates = []
    for name in config.h4.H4_TRACKING:
        term = getattr(config.h4.H4RewardsCfg(), name)
        value = term.func(env, **term.params)
        assert value[0] == value[1] and value[2] == 1.
        rates.append(value * term.weight)
    assert torch.stack(rates).sum(dim=0)[2].item() == pytest.approx(4.3)
    assert (torch.stack(rates).sum(dim=0)[2] * env.step_dt).item() == pytest.approx(.086)
    assert env.ep_path_len.tolist() == pytest.approx([.02 * (0.1**2 + 0.3**2)**.5] * 2 + [0.])
    assert env.ep_cmd_dist.tolist() == pytest.approx([.02 * (0.3**2 + 0.2**2)**.5] * 2 + [0.])


@pytest.mark.parametrize("weights", [(1.5, 1.25), (1.25, .9)])
def test_course_score_uses_only_normalized_wide_kernel(config, weights):
    env = _env(2)
    elapsed = torch.tensor([2., 12.])
    expected = torch.tensor([.62, .81])
    names = ("track_lin_vel_xy", "track_ang_vel_z")
    sums = {k: elapsed * expected * w for k, w in zip(names, weights, strict=True)}
    sums["track_lin_vel_xy_narrow"] = torch.full((2,), -1000.)
    env.reward_manager = SimpleNamespace(_episode_sums=sums,
                                         get_term_cfg=lambda name: SimpleNamespace(weight=weights[names.index(name)]))
    for name in names:
        torch.testing.assert_close(config.curriculum._tracking_score(env, torch.arange(2), elapsed, name), expected)


def _sampler(config, n, use_support=True):
    env = _env(n)
    cfg = (config.h4.RoughAmpH4EnvCfg if use_support else config.h4.RoughAmpH4NoSupportEnvCfg)()
    return config.cmd.StructuredVelocityCommand(cfg.commands.base_velocity, env)


def test_sampling_distribution_and_standing_postprocess(config):
    c = _sampler(config, 120_000)
    torch.manual_seed(42)
    c._resample(slice(None))
    c._update_command()
    freq = c.category.bincount(minlength=6) / c.num_envs
    torch.testing.assert_close(freq, torch.tensor(config.cmd.PROBABILITIES), atol=.01, rtol=0)
    assert torch.equal(c.is_standing_env, c.category == 0)
    assert torch.count_nonzero(c.command[c.is_standing_env]) == 0
    for cls, axis in ((1, 0), (2, 0), (3, 1), (4, 2)):
        rows = c.command[c.category == cls]
        assert torch.count_nonzero(rows[:, [i for i in range(3) if i != axis]]) == 0
        assert rows[:, axis].abs().min() >= config.cmd.MINIMUM[axis]
        if cls >= 3:
            assert abs((rows[:, axis] > 0.).float().mean() - .5) <= .01
        else:
            assert ((rows[:, axis] > 0) == (cls == 1)).all()
    assert ((c.time_left >= 5) & (c.time_left <= 10)).all()
    print("seed=42 draws=120000 frequencies=", freq.tolist())


def test_sampler_actual_course_limits_and_local_update(config):
    c = _sampler(config, 2048)
    c._resample(slice(None))
    ids = torch.arange(0, c.num_envs, 2)
    before = c.command.clone()
    before_serial = c.resample_serial.clone()
    c.cfg.ranges.lin_vel_x = (-.04, .06)
    c.cfg.ranges.lin_vel_y = (0., .03)
    c.cfg.ranges.ang_vel_z = (-.10, .07)
    c._resample(ids)
    c._update_command()
    after = c.command[ids]
    assert torch.equal(c.command[1::2], before[1::2])
    assert torch.equal(c.resample_serial[1::2], before_serial[1::2])
    assert torch.equal(c.resample_serial[ids], before_serial[ids] + 1)
    for i, axis in enumerate(COMMAND_AXES):
        low, high = getattr(c.cfg.ranges, axis)
        assert (after[:, i] >= low - 1e-7).all() and (after[:, i] <= high + 1e-7).all()
        assert getattr(c.cfg.limit_ranges, axis) == COMMAND_MAX_V2[i]
    assert (after[c.category[ids] == 1, 0] == .06).all()
    assert (after[c.category[ids] == 2, 0] == -.04).all()
    assert set(after[c.category[ids] == 3, 1].unique().tolist()) == {0., torch.tensor(.03).item()}


def test_ab_random_stream_matches_when_support_runs(config):
    snapshots = []
    for enabled in (False, True):
        c = _sampler(config, 57, enabled)
        window = SupportWindow(57, "cpu", **SUPPORT)
        torch.manual_seed(93)
        result = []
        for tick in range(1, 81):
            c._resample(torch.arange(tick % 3, 57, 3))
            c._update_command()
            if enabled:
                window.advance(tick, torch.ones(57, 2) * 35, c.command, c.command, c.pure_axis(), c.resample_serial)
            result.append((c.command.clone(), c.category.clone(), c.resample_serial.clone(), torch.get_rng_state()))
        snapshots.append(result)
    assert all(torch.equal(a, b) for left, right in zip(*snapshots) for a, b in zip(left, right))


def test_direction_logging_before_asynchronous_reset(config):
    env = config.h4.H4LocomotionEnv()
    vars(env).update(vars(_env(3)))
    c = config.cmd.StructuredVelocityCommand(config.h4.H4CommandsCfg().base_velocity, env)
    env.command_manager = SimpleNamespace(get_term=lambda _: c)
    c.command[:] = torch.tensor([[.5,0,0], [0,0,-.5], [0.,0.,0.]])
    env.scene["robot"].data.root_lin_vel_b[:, 0] = .25
    env.scene["robot"].data.root_ang_vel_b[:, 2] = -.2
    env.reset_terminated[0] = True
    env.reset_time_outs[1] = True
    assert env.step("action") == "action"
    stats = c.direction_stats
    assert stats[1, 0:4].tolist() == [1.,0.,1.,0.]
    assert stats[6, 0:4].tolist() == [1.,1.,1.,1.]
    assert stats[1, 4:7].tolist() == [1.,0.,0.]
    assert stats[6, 4:7].tolist() == [0.,0.,1.]
    assert stats[1, 7] == .5
    assert stats[6, 9] == pytest.approx(.4)
    assert stats[0, 4:7].sum() == 0.
    assert stats[:, 0].sum() == 3.


class NaiveSupport:
    """Independent per-environment dequeue reference used only by CPU verification."""

    def __init__(self):
        self.reset()
        self.key = None

    def reset(self):
        self.feet = [False, False]
        self.run = [0, 0]
        self.history = deque(maxlen=40)

    def step(self, force, velocity, cmd, pure, serial):
        key = (cmd, serial)
        if key != self.key:
            self.reset()
            self.key = key
        for i in range(2):
            force_n = max(force[i], 0.)
            self.feet[i] = (force_n > 5. if self.feet[i] else force_n >= 20.)
        self.run = [self.run[i] + 1 if self.feet[i] and not self.feet[1-i] else 0 for i in range(2)]
        active = [i for i, value in enumerate(cmd) if value != 0]
        correct = pure and len(active) == 1
        ratio = velocity[active[0]] / cmd[active[0]] if correct else 0.
        self.history.append((self.run[0] >= 3 and correct, self.run[1] >= 3 and correct, ratio))
        left, right, progress = map(sum, zip(*self.history))
        return min(1., 2 * min(left, right) / 40 / .20) * max(0., min(1., progress / 40 / .50))


def _score(state, step, f, v=(.3,0,0), cmd=(.3,0,0), pure=True, serial=1):
    return state.advance(step, torch.tensor([f]), torch.tensor([v]), torch.tensor([cmd]),
                         torch.tensor([pure]), torch.tensor([serial])).item()


def test_support_hysteresis_and_debounce():
    state = SupportWindow(1, "cpu", **SUPPORT)
    for tick, (force, contact, count) in enumerate(((19.99, False, 0), (20., True, 1),
                                                    (5.01, True, 2), (5., False, 0),
                                                    (19.99, False, 0), (20., True, 1),
                                                    (6., True, 2), (18., True, 3)), 1):
        assert _score(state, tick, (force, -2.)) == 0.
        assert state.contacts[0, 0] == contact
        assert state.consecutive[0, 0] == count
        assert state.total[0, 0] == (count >= 3)


@pytest.mark.parametrize("pattern", [[(30.,30.)], [(30.,30.)]*7+[(0.,0.)]*3, [(40.,0.)],
                                      [(40.,0.)]*2+[(0.,40.)]*2])
def test_support_rejects_double_support_hopping_and_short_or_single_side(pattern):
    state = SupportWindow(1, "cpu", **SUPPORT)
    assert not any(_score(state, tick, pattern[tick % len(pattern)]) for tick in range(1, 121))


@pytest.mark.parametrize("command,velocity,pure,expected", [
    ((.3,0,0),(.3,0,0),True,1.), ((-.3,0,0),(-.3,0,0),True,1.),
    ((0,.3,0),(0,.15,0),True,1.), ((0,-.3,0),(0,-.15,0),True,1.),
    ((0,0,.5),(0,0,.25),True,1.), ((0,0,-.5),(0,0,-.25),True,1.),
    ((-.3,0,0),(.1,0,0),True,0.), ((0,0,.5),(0,0,-.5),True,0.),
    ((0,0,0),(0,0,0),False,0.), ((.5,0,.5),(.5,0,.5),False,0.),
    ((.3,0,0),(.3,0,0),False,0.),
])
def test_support_motion_contract(command, velocity, pure, expected):
    states = [SupportWindow(1, "cpu", **SUPPORT) for _ in range(2)]
    for tick in range(1, 81):
        f = (50., 0.) if ((tick-1)//10) % 2 == 0 else (0., 50.)
        scores = [_score(state, tick, f if i == 0 else f[::-1], velocity, command, pure)
                  for i, state in enumerate(states)]
        assert scores[0] == scores[1]
    assert scores[0] == pytest.approx(expected)
    assert scores[0] * .25 * .02 == pytest.approx(expected * .005)


def test_signed_mean_precedes_clipping_and_startup_divisor():
    state = SupportWindow(1, "cpu", **SUPPORT)
    for step in range(1, 7):
        f = (40.,0.) if step <= 3 else (0.,40.)
        score = _score(state, step, f)
    assert score == pytest.approx((2 / 40 / .20) * (6 / 40 / .50))
    for step in range(7, 41):
        f = (40.,0.) if step % 12 < 6 else (0.,40.)
        # Final history contains six +1 and thirty-four -1 observations.
        score = _score(state, step, f, v=(-.3,0.,0.))
    assert score == 0.


def test_support_manager_local_reset_same_value_resample_and_external_switch(config):
    env = _env(3)
    cmd = _sampler(config, 3)
    env.command_manager = SimpleNamespace(get_term=lambda _: cmd)
    env.scene["contact_forces"] = SimpleNamespace(data=SimpleNamespace(net_forces_w=torch.zeros(3, 3, 3)))
    params = config.h4.H4RewardsCfg().support_alternation.params
    params["sensor_cfg"].body_ids = [2, 0]
    term = config.h4.SupportAlternation(SimpleNamespace(params=params), env)
    cmd.command[:, 0] = .3
    env.scene["robot"].data.root_lin_vel_b[:, 0] = .3
    force = env.scene["contact_forces"].data.net_forces_w
    for i in range(1, 41):
        env.common_step_counter = i
        force[:, [2,0], 2] = torch.tensor([30.,0.] if i % 10 < 5 else [0.,30.])
        term(env, **params)
    assert term.window.score.tolist() == [1.] * 3
    old = term.window.total.clone()
    force.zero_()
    assert term(env, **params).tolist() == [1.] * 3
    torch.testing.assert_close(term.window.total, old)
    term.reset(torch.tensor([0]))
    cmd.resample_serial[1] += 1
    env.common_step_counter += 1
    assert term(env, **params).tolist() == [0.,0.,1.]
    cmd.command[2, 0] = -.3
    env.common_step_counter += 1
    assert term(env, **params).tolist() == [0.,0.,0.]
    assert term.window.age.tolist() == [2,2,1]


def test_ring_against_naive_async_resets_long_run():
    n = 7
    state = SupportWindow(n, "cpu", **SUPPORT)
    samples = [NaiveSupport() for _ in range(n)]
    max_abs = 0.
    gen = torch.Generator().manual_seed(27901)
    serial = torch.zeros(n, dtype=torch.long)
    cmd = torch.tensor([[.31,0,0],[-.27,0,0],[0,.2,0],[0,-.17,0],[0,0,.51],[0,0,0],[.31,.2,0]])
    pure = cmd.count_nonzero(1) == 1
    for k in range(1, 6001):
        if k % 101 == 0:
            who = (k // 101) % n
            state.reset([who])
            samples[who].reset()
        if k % 79 == 0:
            serial[(k // 79 + 3) % n] += 1
        if k % 337 == 0:
            cmd[2].neg_()
        f = torch.where(torch.rand(n, 2, generator=gen) > .35, 24., 2.)
        # Alternating positive episodes make accumulated error directly visible in S×P.
        if (k // 121) % 2:
            f[:, (k // 6) % 2] = 45.
            f[:, 1 - (k // 6) % 2] = 0.
        v = cmd * torch.randn(n, 1, generator=gen).mul_(.5).add_(.35)
        got = state.advance(k, f, v, cmd, pure, serial)
        expected = torch.tensor([ref.step(f[i].tolist(), v[i].tolist(), tuple(cmd[i].tolist()),
                                           pure[i].item(), serial[i].item()) for i, ref in enumerate(samples)])
        max_abs = max(max_abs, (got - expected).abs().max().item())
    print(f"ring vs independent deque: samples={6000*n} max_abs={max_abs:.9g}")
    assert max_abs <= 1e-4
