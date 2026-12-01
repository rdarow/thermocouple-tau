import numpy as np
import pytest

from thermocouple_tau.model import (
    RISE_FRACTION_ONE_TAU,
    error_fraction,
    fraction_complete,
    step_response,
    time_to_reach,
)


def test_step_response_shape_and_limits():
    t = np.array([-1.0, 0.0, 2.0, 1e6])
    T = step_response(t, Ti=20.0, Tf=100.0, tau=2.0, t0=0.0)
    assert T[0] == 20.0  # before the step the sensor still reads Ti
    assert T[1] == 20.0
    assert T[2] == pytest.approx(20.0 + 80.0 * RISE_FRACTION_ONE_TAU)
    assert T[3] == pytest.approx(100.0)


def test_figliola_first_order_response_table():
    """Figliola & Beasley first-order step response: % of step covered after n tau."""
    expected = {1: 63.2, 2: 86.5, 3: 95.0, 4: 98.2, 5: 99.3}
    for n, pct in expected.items():
        assert 100 * fraction_complete(n) == pytest.approx(pct, abs=0.05)


def test_error_fraction_is_exponential():
    t = np.linspace(0, 10, 11)
    T = step_response(t, 50.0, 0.0, 3.0)
    np.testing.assert_allclose(error_fraction(T, 50.0, 0.0), np.exp(-t / 3.0))


def test_time_to_reach_inverts_step_response():
    T = float(step_response(7.5, 25.0, 200.0, 2.5))
    assert time_to_reach(T, 25.0, 200.0, 2.5) == pytest.approx(7.5)


@pytest.mark.parametrize("T", [200.0, 250.0, 0.0])
def test_time_to_reach_rejects_unreachable(T):
    with pytest.raises(ValueError):
        time_to_reach(T, 25.0, 200.0, 1.0)


def test_invalid_tau():
    with pytest.raises(ValueError):
        step_response([0.0], 0.0, 1.0, 0.0)
