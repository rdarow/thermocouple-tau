import numpy as np
import pytest
from conftest import synthetic_step

from thermocouple_tau.fitting import analyse, detect_step, estimate_noise, fit_log_linear, rise_time_632
from thermocouple_tau.model import step_response


def test_noise_free_recovery_all_methods():
    t, T = synthetic_step(sigma=0.0)
    T = np.round(T, 6)
    a = analyse(t, T)
    assert a.nls.tau == pytest.approx(4.0, rel=1e-4)
    assert a.nls.t0 == pytest.approx(10.3, abs=1e-3)
    assert a.nls.Ti == pytest.approx(20.0, abs=1e-4)
    assert a.nls.Tf == pytest.approx(80.0, abs=1e-4)
    assert a.log_fit.tau == pytest.approx(4.0, rel=0.02)
    assert a.rise_632.tau == pytest.approx(4.0, rel=0.02)


@pytest.mark.parametrize("Ti,Tf", [(20.0, 80.0), (70.0, 32.0)])
def test_noisy_recovery_heating_and_cooling(Ti, Tf):
    t, T = synthetic_step(Ti=Ti, Tf=Tf, sigma=0.1, seed=3)
    a = analyse(t, T)
    lo, hi = a.nls.tau_ci
    assert lo < 4.0 < hi
    assert a.nls.tau == pytest.approx(4.0, rel=0.05)
    assert a.log_fit.ci_low < 4.0 < a.log_fit.ci_high
    assert a.step.direction == np.sign(Tf - Ti)
    assert a.warnings == []


def test_confidence_interval_coverage():
    """Over many noisy records, the 95 % NLS interval should contain the true tau ~95 % of the time."""
    hits = 0
    trials = 200
    for seed in range(trials):
        t, T = synthetic_step(tau=3.0, sigma=0.3, dt=0.25, duration=40.0, seed=seed)
        lo, hi = analyse(t, T).nls.tau_ci
        hits += lo < 3.0 < hi
    assert 0.90 <= hits / trials <= 0.99


def test_detect_step_location():
    t, T = synthetic_step(t0=10.3, dt=0.2, sigma=0.02)
    s = detect_step(t, T)
    assert t[s.i_before] <= 10.3 < t[s.i_before + 1]


def test_detect_step_rejects_flat_and_short_records():
    with pytest.raises(ValueError):
        detect_step(np.arange(10.0), np.ones(10))
    with pytest.raises(ValueError):
        detect_step(np.arange(4.0), np.array([0.0, 0.0, 1.0, 1.0]))
    with pytest.raises(ValueError):  # step in the last sample: no post-step data
        detect_step(np.arange(8.0), np.array([0, 0, 0, 0, 0, 0, 0, 5.0]))


def test_estimate_noise_quantisation_floor():
    sigma, q = estimate_noise(np.full(20, 67.1))
    assert sigma == 0.0 and q == 0.0
    sigma, q = estimate_noise(np.array([67.1, 67.1, 67.2, 67.2, 67.1, 67.1]))
    assert q == pytest.approx(0.1)
    assert sigma >= 0.1 / np.sqrt(12)


def test_ln_fit_needs_three_points():
    t = np.arange(6.0)
    T = np.array([0.0, 0.0, 10.0, 10.0, 10.0, 10.0])
    assert fit_log_linear(t, T, 0.0, 10.0, 2, noise_sigma=0.01) is None


def test_rise_time_632_interpolation():
    t = np.arange(0.0, 20.0, 1.0)
    T = step_response(t, 0.0, 100.0, 5.0, t0=2.0)
    # linear interpolation of a convex curve slightly overestimates
    assert rise_time_632(t, T, 0.0, 100.0, 2.0, 3) == pytest.approx(5.0, abs=0.1)


def test_undersampled_record_is_flagged():
    t, T = synthetic_step(tau=0.5, dt=1.0, sigma=0.05)
    a = analyse(t, T)
    assert any(w.startswith("UNDERSAMPLED") for w in a.warnings)


def test_two_time_constant_response_is_flagged():
    """A fast + slow response (like a probe whose stem also conducts) is not first-order."""
    t = np.arange(0.0, 80.0, 0.5)
    dtp = np.maximum(t - 10.0, 0.0)
    T = 20.0 + 40.0 * (1 - np.exp(-dtp / 1.0)) + 20.0 * (1 - np.exp(-dtp / 15.0))
    a = analyse(t, T + np.random.default_rng(1).normal(0, 0.05, t.size))
    joined = " ".join(a.warnings)
    assert "SYSTEMATIC RESIDUALS" in joined or "METHODS DISAGREE" in joined


def test_unsettled_record_is_flagged():
    t, T = synthetic_step(tau=30.0, duration=60.0, sigma=0.05)
    a = analyse(t, T)
    assert any(w.startswith("NOT SETTLED") for w in a.warnings)


def test_fit_end_limits_window():
    t, T = synthetic_step(sigma=0.05)
    a = analyse(t, T, fit_end_s=25.0)
    start, stop = a.nls.window
    assert t[stop - 1] <= t[a.step.i_before] + 25.0
    assert a.nls.tau == pytest.approx(4.0, rel=0.05)
