from pathlib import Path

import numpy as np
import pytest

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
ICE = EXAMPLES / "TemperatureLog[3_52_03_PM][10_8_2026] - Atmosphere to Ice Water.txt"
BODY = EXAMPLES / "TemperatureLog[3_45_00_PM][10_8_2026] - Atmosphere to Body.txt"


def synthetic_step(
    tau=4.0,
    Ti=20.0,
    Tf=80.0,
    t0=10.3,
    dt=0.2,
    duration=60.0,
    sigma=0.05,
    seed=0,
):
    """A first-order step response sampled every dt with Gaussian noise."""
    rng = np.random.default_rng(seed)
    t = np.arange(0.0, duration, dt)
    T = Tf + (Ti - Tf) * np.exp(-np.maximum(t - t0, 0.0) / tau)
    return t, T + rng.normal(0.0, sigma, t.size)


@pytest.fixture
def ice_path():
    return ICE


@pytest.fixture
def body_path():
    return BODY
