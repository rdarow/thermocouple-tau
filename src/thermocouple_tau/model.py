"""First-order (single time constant) step-response model.

A thermocouple junction that responds to a step change of its surroundings from
``Ti`` to ``Tf`` at time ``t0`` behaves like a first-order system when it can be treated
as lumped (Bi < 0.1). This is Figliola & Beasley, *Theory and Design for Mechanical
Measurements*, ch. 3 "First-order systems", and Incropera et al., *Fundamentals of
Heat and Mass Transfer*, §5.1–5.2 (lumped capacitance):

    tau * dT/dt + T = Tf                                    (governing ODE)

    T(t) = Tf + (Ti - Tf) * exp(-(t - t0) / tau),  t >= t0  (step response)

The *error fraction* (Figliola & Beasley) is

    Gamma(t) = (T(t) - Tf) / (Ti - Tf) = exp(-(t - t0) / tau)

so ``ln Gamma`` is a straight line in ``t`` with slope ``-1/tau``. After one time
constant the sensor has covered ``1 - e^-1 = 63.2 %`` of the step.
"""

from __future__ import annotations

import numpy as np

#: Fraction of a step covered after one time constant, 1 - e^-1.
RISE_FRACTION_ONE_TAU = 1.0 - np.exp(-1.0)


def step_response(t, Ti: float, Tf: float, tau: float, t0: float = 0.0) -> np.ndarray:
    """Evaluate the first-order step response.

    Returns ``Ti`` for ``t < t0`` and ``Tf + (Ti - Tf) exp(-(t - t0)/tau)`` afterwards.

    Args:
        t: Times (s), scalar or array.
        Ti: Initial (pre-step) temperature.
        Tf: Final temperature of the surroundings.
        tau: Time constant (s), > 0.
        t0: Time at which the step is applied (s).
    """
    if tau <= 0:
        raise ValueError("tau must be positive")
    t = np.asarray(t, dtype=float)
    dt = np.maximum(t - t0, 0.0)
    return Tf + (Ti - Tf) * np.exp(-dt / tau)


def error_fraction(T, Ti: float, Tf: float) -> np.ndarray:
    """Error fraction Gamma = (T - Tf) / (Ti - Tf) (Figliola & Beasley, first-order step)."""
    if Ti == Tf:
        raise ValueError("Ti and Tf must differ")
    return (np.asarray(T, dtype=float) - Tf) / (Ti - Tf)


def fraction_complete(t_over_tau) -> np.ndarray:
    """Fraction of the step covered after ``t/tau`` time constants, 1 - exp(-t/tau).

    1 tau -> 63.2 %, 2 tau -> 86.5 %, 3 tau -> 95.0 %, 5 tau -> 99.3 %.
    """
    return 1.0 - np.exp(-np.asarray(t_over_tau, dtype=float))


def time_to_reach(T: float, Ti: float, Tf: float, tau: float) -> float:
    """Time after the step for the sensor to read ``T``: t = tau * ln((Ti - Tf)/(T - Tf)).

    This is the inverse of :func:`step_response` (Incropera Eq. for lumped
    capacitance, used in Example 5.1 part 2).
    """
    if tau <= 0:
        raise ValueError("tau must be positive")
    if Ti == Tf or T == Tf or not (min(Ti, Tf) <= T <= max(Ti, Tf)):
        raise ValueError("T must lie between Ti and Tf (and not equal Tf, which takes infinite time)")
    return float(tau * np.log((Ti - Tf) / (T - Tf)))
