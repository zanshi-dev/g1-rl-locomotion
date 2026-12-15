"""CPU regression for the frozen PhysX velocity-write contract."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from g1_locomotion.mdp.amp_state import build_amp_state_77
from test_h4_cpu import config  # noqa: F401 - shared Isaac CPU contract fixture

VELOCITY_ATOL = 1e-5
ANGULAR_ATOL = 1e-6
NEIGHBOR_ATOL = 1e-6
ASSET = SimpleNamespace(name="robot")


def pose(rng, count):
    roll, pitch, yaw = rng.uniform([-np.pi, -1.42, -np.pi], [np.pi, 1.42, np.pi], (count, 3)).T
    cr, cp, cy = np.cos(np.stack((roll, pitch, yaw)) / 2)
    sr, sp, sy = np.sin(np.stack((roll, pitch, yaw)) / 2)
    quat = np.column_stack((cr*cp*cy + sr*sp*sy, sr*cp*cy - cr*sp*sy,
                            cr*sp*cy + sr*cp*sy, cr*cp*sy - sr*sp*cy))
    # 独立参考使用 Rz @ Ry @ Rx，不调用生产四元数旋转。
    c, p, y = np.cos((roll, pitch, yaw))
    s, q, z = np.sin((roll, pitch, yaw))
    zero, one = np.zeros(count), np.ones(count)
    roll_m = np.stack((one,zero,zero,zero,c,-s,zero,s,c), axis=-1).reshape(-1,3,3)
    pitch_m = np.stack((p,zero,q,zero,one,zero,-q,zero,p), axis=-1).reshape(-1,3,3)
    yaw_m = np.stack((y,-z,zero,z,y,zero,zero,zero,one), axis=-1).reshape(-1,3,3)
    return torch.tensor(quat, dtype=torch.float32), yaw_m @ pitch_m @ roll_m, yaw_m


class AssetFixture:
    """The public Link writer updates both views with one PhysX speed write."""

    def __init__(self, count, warm):
        self.rng = np.random.default_rng(421)
        self.warm = warm
        self.root_link_quat_w = torch.zeros(count, 4)
        self.root_com_vel_w = torch.zeros(count, 6)
        self.body_com_pos_b = torch.zeros(count, 1, 3)
        self.link = torch.zeros(count, 6)
        self.rotation = np.zeros((count, 3, 3))
        self.yaw = np.zeros_like(self.rotation)
        self.has_link = torch.zeros(count, dtype=torch.bool)
        self.link_reads = 0
        self.writes = []
        self.data = self
        self.reset(torch.arange(count))

    def reset(self, ids):
        quat, rotation, yaw = pose(self.rng, len(ids))
        self.root_link_quat_w[ids] = quat
        self.root_com_vel_w[ids] = torch.tensor(self.rng.uniform(-2., 2., (len(ids), 6)), dtype=torch.float32)
        self.body_com_pos_b[ids, 0] = torch.tensor(self.rng.uniform(-.3, .3, (len(ids), 3)), dtype=torch.float32)
        self.rotation[ids.numpy()], self.yaw[ids.numpy()] = rotation, yaw
        self.has_link[ids] = self.warm
        self.link[ids] = -17.  # 热缓存故意保留旧帧，推扰目标不能依赖它。

    def offset(self, ids):
        return np.einsum("nij,nj->ni", self.rotation[ids.numpy()], self.body_com_pos_b[ids, 0].numpy())

    @property
    def root_link_vel_w(self):
        self.link_reads += 1
        stale = (~self.has_link).nonzero().flatten()
        values = self.root_com_vel_w[stale].clone()
        values[:, :3] -= torch.tensor(np.cross(values[:, 3:].numpy(), self.offset(stale)), dtype=values.dtype)
        self.link[stale] = values
        self.has_link[stale] = True
        return self.link

    @property
    def root_vel_w(self):
        return self.root_com_vel_w

    @property
    def root_quat_w(self):
        return self.root_link_quat_w

    def write_root_link_velocity_to_sim(self, target, env_ids):
        ids = torch.as_tensor(env_ids)
        self.writes.append(("link", ids.clone()))
        com = target.clone()
        com[:, :3] += torch.tensor(np.cross(target[:, 3:].numpy(), self.offset(ids)), dtype=com.dtype)
        self.root_com_vel_w[ids] = com
        self.link[ids] = target
        self.has_link[ids] = True

    def write_root_velocity_to_sim(self, target, env_ids):
        self.writes.append(("com", torch.as_tensor(env_ids).clone()))
        self.root_com_vel_w[env_ids] = target


def environment(count, warm):
    return SimpleNamespace(num_envs=count, device="cpu", scene={"robot": AssetFixture(count,warm)})


def amp(asset, ids):
    link = asset.root_link_vel_w[ids]
    n = len(ids)
    zeros = torch.zeros(n,29)
    return build_amp_state_77(zeros,zeros,torch.zeros(n,3),asset.root_link_quat_w[ids],
                              link[:, :3],link[:, 3:],torch.zeros(n,4,3))


def magnitude(a, b):
    return float(np.max(np.abs(np.asarray(a) - np.asarray(b)), initial=0.))


def push_once(config, env, ids):
    asset = env.scene["robot"]
    selected = torch.arange(env.num_envs) if ids is None else ids
    neighbor = torch.arange(env.num_envs)[~torch.isin(torch.arange(env.num_envs), selected)]
    before = asset.root_com_vel_w.clone()
    link_before, valid_before = asset.link.clone(), asset.has_link.clone()
    reads_before = asset.link_reads
    writes_before = len(asset.writes)
    dr = config.events.dr_buffer_v2(env)
    dr_before = dr.clone()
    config.h4_events.push_velocity_h4(env, ids, ASSET)
    assert asset.link_reads == reads_before
    assert len(asset.writes) == writes_before + 1
    method, affected = asset.writes[-1]
    assert method == "link" and torch.equal(affected, selected)
    torch.testing.assert_close(asset.link[neighbor], link_before[neighbor], atol=NEIGHBOR_ATOL, rtol=0)
    assert torch.equal(asset.has_link[neighbor], valid_before[neighbor])
    torch.testing.assert_close(dr[neighbor], dr_before[neighbor], atol=0, rtol=0)
    torch.testing.assert_close(dr[selected, :7], dr_before[selected, :7], atol=0, rtol=0)
    torch.testing.assert_close(dr[selected, 10:], dr_before[selected, 10:], atol=0, rtol=0)
    delta = dr[selected,7:10].numpy()
    assert np.max(np.abs(delta)) <= .5 and np.all(delta[:,2] == 0)

    # 用旋转矩阵和刚体速度关系计算 CoM、Link 及局部 AMP 的独立真值。
    expected = before[selected].numpy().astype(np.float64)
    expected[:,:3] += np.einsum("nij,nj->ni",asset.yaw[selected.numpy()],delta)
    link = expected[:,:3] - np.cross(expected[:,3:],asset.offset(selected))
    R = asset.rotation[selected.numpy()].transpose(0,2,1)
    state = amp(asset,selected)
    result = {
        "com_m_s": magnitude(asset.root_com_vel_w[selected,:3].numpy(), expected[:,:3]),
        "link_m_s": magnitude(asset.link[selected,:3].numpy(), link),
        "amp_70_73_m_s": magnitude(state[:,70:73].numpy(), np.einsum("nij,nj->ni",R,link)),
        "world_angular_rad_s": max(magnitude(asset.root_com_vel_w[selected,3:].numpy(), expected[:,3:]),
                                   magnitude(asset.link[selected,3:].numpy(), expected[:,3:])),
        "amp_73_76_rad_s": magnitude(state[:,73:76].numpy(),np.einsum("nij,nj->ni",R,expected[:,3:])),
        "neighbor_com_m_s": magnitude(asset.root_com_vel_w[neighbor,:3].numpy(),before[neighbor,:3].numpy()),
        "neighbor_angular_rad_s": magnitude(asset.root_com_vel_w[neighbor,3:].numpy(),before[neighbor,3:].numpy()),
        "com_vertical_m_s": magnitude(asset.root_com_vel_w[selected,2].numpy(),before[selected,2].numpy()),
    }
    for key,value in result.items():
        atol = NEIGHBOR_ATOL if key=="neighbor_com_m_s" else ANGULAR_ATOL if key.endswith("rad_s") else VELOCITY_ATOL
        assert value <= atol, (key,value)
    return result


@pytest.mark.parametrize("warm",[False,True],ids=["cold","warm_stale"])
def test_random_pose_continuous_push_local_reset(config,warm):
    env = environment(257,warm)
    ids = torch.tensor([241, 17, 0, 72, 2])
    results = {"all_envs":push_once(config,env,None),
               "subset_first":push_once(config,env,ids),
               "subset_consecutive":push_once(config,env,ids)}
    env.scene["robot"].reset(ids)
    results["first_amp_after_local_reset"] = push_once(config,env,ids)
    print("VELOCITY_REGRESSION",json.dumps({"cache":"warm_stale" if warm else "cold",
                                             "num_envs":257,"measurements":results}))


def test_rng_and_distribution_match_legacy(config):
    sequences = []
    for method in (config.events.push_velocity,config.h4_events.push_velocity_h4):
        env = environment(257, False)
        torch.manual_seed(33542)
        sequence = []
        for ids in (None,torch.tensor([19,2]),torch.tensor([25,70,4]),None):
            method(env,ids,ASSET)
            sequence.append((env.g1_dr_parameters[:,7:10].clone(),torch.get_rng_state()))
        sequences.append(sequence)
    assert all(torch.equal(x,y) for a,b in zip(*sequences,strict=True) for x,y in zip(a,b,strict=True))


def test_h3_h4_push_configuration_isolation(config):
    h3 = config.h3()
    b = config.h4.RoughAmpH4EnvCfg()
    a = config.h4.RoughAmpH4NoSupportEnvCfg()
    assert h3.events.push.func is config.events.push_velocity
    assert a.events.push.func is b.events.push.func is config.h4_events.push_velocity_h4
    for e in (a,b):
        assert e.events.push is not h3.events.push
        assert (e.events.push.mode,e.events.push.interval_range_s,e.events.push.params) == (
            h3.events.push.mode,h3.events.push.interval_range_s,h3.events.push.params)
    b.events.push.interval_range_s = (7.,8.)
    assert a.events.push.interval_range_s == h3.events.push.interval_range_s == (6.,10.)
    assert config.h3().events.push.func is config.events.push_velocity
