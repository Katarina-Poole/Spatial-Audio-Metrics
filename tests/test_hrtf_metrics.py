import numpy as np
import pytest
from spatialaudiometrics import hrtf_metrics as hm


@pytest.mark.parametrize("samples", [511, 512])
@pytest.mark.parametrize("fs", [48000, np.float64(48000)])
def test_maxiacce_impulse_delays(samples, fs):
    # At the three locations the left ear is synchronous, 8 samples late, then 8 early.
    hrir = np.zeros((3, 2, samples))
    center = samples // 2
    hrir[:, 0, center] = 1
    hrir[0, 1, center] = 1
    hrir[1, 1, center - 8] = 1
    hrir[2, 1, center + 8] = 1

    seconds, delays, _ = hm.itd_estimator_maxiacce(hrir, fs)

    np.testing.assert_array_equal(delays, [0, 8, -8])
    np.testing.assert_allclose(seconds, [0, 8 / fs, -8 / fs])
