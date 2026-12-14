"""Receive timestamps must preserve age and survive host wall-clock adjustment."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from piperx_teleop.robot import PiperX


def adapter():
    robot = PiperX.__new__(PiperX)
    robot.clock_offset = 100-1_700_000_000
    return robot


def test_fresh_feedback_uses_current_clock_mapping_after_windows_clock_adjustment():
    robot = adapter()
    stamp = robot._stamp(NS(timestamp=1_700_000_030-.025), 'tcp', (100., 1_700_000_030.))
    assert stamp == pytest.approx(99.975)


@pytest.mark.parametrize('age', [.005, .15, 1.99])
def test_conversion_does_not_renew_the_source_timestamp(age):
    stamp = adapter()._stamp(NS(timestamp=1_700_000_000-age), 'joint_12', (100., 1_700_000_000.))
    assert 100-stamp == pytest.approx(age, abs=1e-6)


def test_startup_zero_timestamp_and_stale_feedback_are_retryable_but_not_accepted():
    for timestamp, message in [(0., 'not received'), (1_700_000_000-3, 'stale by 3.000s')]:
        with pytest.raises(TimeoutError, match=message):
            adapter()._stamp(NS(timestamp=timestamp), 'tcp', (100., 1_700_000_000.))


@pytest.mark.parametrize('timestamp', [np.nan, np.inf, -1., 1_700_000_000+.1, 1_700_000_000_000.])
def test_invalid_or_future_timestamps_fail_without_reinterpreting_units(timestamp):
    with pytest.raises(RuntimeError, match='CAN gripper'):
        adapter()._stamp(NS(timestamp=timestamp), 'gripper', (100., 1_700_000_000.))
