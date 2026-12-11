import numpy as np

from dexdemo.simulation.wa37_supported_release import OPEN_THUMB, check


def test_support_is_required_before_thumb_opens():
    samples = np.zeros((2400, 11))
    samples[:, 0] = np.arange(2400)*.001
    samples[:, 1] = .2
    assert check(samples, np.zeros(3))["success"]
    samples[OPEN_THUMB-2, 1] = 0.
    assert check(samples, np.zeros(3))["failures"] == ["SupportBeforeReleaseMissing"]
