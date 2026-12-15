"""Check grouped telemetry and ensure it is observational with respect to sampling."""

import pytest
import torch

from g1_locomotion.contracts import COMMAND_AXES
from g1_locomotion.utils.h4_metadata import direction_exposure
from test_h4_cpu import _sampler, config  # noqa: F401 - reuses the H4 CPU manager fixture


def test_mixed_rmse_weights_samples_and_keeps_zero_axes(config):
    command = _sampler(config, 4)
    env = command._env
    command.command[:] = torch.tensor([[.5, 1e-30, 0.], [.5, 0., .3], [-.5, 0., 0.], [0., 0., 0.]])
    linear = command.robot.data.root_lin_vel_b
    angular = command.robot.data.root_ang_vel_b
    linear[:2] = torch.tensor([[.5, .3, 0.], [-.5, .4, 0.]])
    linear[2, 0] = -.25
    angular[1, 2] = .1
    env.common_step_counter = 1
    env.reset_time_outs[0] = True
    command.record_completed_step()
    command.record_completed_step()
    env.reset_time_outs[:] = False
    command.command[0] = 0.
    linear[1, :2] = torch.tensor([3.5, 0.])
    for step in (2, 3):
        env.common_step_counter = step
        command.record_completed_step()

    values = direction_exposure(command, env.step_dt)
    mixed = values["mixed"]
    assert mixed["samples"] == 4 and mixed["effective_s"] == pytest.approx(.08)
    assert mixed["completed_episodes_at_this_direction"] == 1
    assert mixed["mixed_axis_samples"] == dict.fromkeys(COMMAND_AXES, 4)
    assert mixed["mixed_axis_effective_s"] == pytest.approx(dict.fromkeys(COMMAND_AXES, .08))
    assert mixed["mixed_axis_rmse"] == pytest.approx(dict(zip(COMMAND_AXES, ((19./4)**.5, .25, .03**.5))))
    assert all(v is None for v in mixed["pure_axis_signed_completion"].values())
    assert values["vx_neg"]["pure_axis_signed_completion"] == dict(zip(COMMAND_AXES, (.5, None, None)))
    assert all(v is None for v in values["stand"]["mixed_axis_rmse"].values())


def test_telemetry_does_not_advance_rng_or_change_the_command(config):
    outputs = []
    for active in (False, True):
        command = _sampler(config, 64)
        torch.manual_seed(137)
        trace = []
        for tick in range(1, 41):
            command._resample(torch.arange(tick % 3, 64, 3))
            command._update_command()
            command._env.common_step_counter = tick
            if active:
                command.record_completed_step()
            trace.append((command.command.clone(), command.resample_serial.clone(),
                          command.category.clone(), torch.get_rng_state()))
        if active:
            values = direction_exposure(command, .02)
            assert sum(row["samples"] for row in values.values()) == 64 * 40
            assert sum(row["effective_s"] for row in values.values()) == pytest.approx(51.2)
        outputs.append(trace)
    assert all(torch.equal(a,b) for left,right in zip(*outputs) for a,b in zip(left,right))
