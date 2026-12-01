"""Lumped capacitance, checked against Incropera Example 5.1.

Incropera, DeWitt, Bergman & Lavine, *Fundamentals of Heat and Mass Transfer*,
Example 5.1: a thermocouple junction modelled as a sphere (k = 20 W/m K,
c = 400 J/kg K, rho = 8500 kg/m^3) in a gas stream with h = 400 W/m^2 K.

Published answers:
  * junction diameter for a 1 s time constant: D = 0.706 mm
  * Biot number: Bi = 2.35e-3 (so the lumped method applies)
  * time to reach 199 C from 25 C in a 200 C gas stream: t = 5.2 s (about 5 tau)
"""

import math

import pytest

from thermocouple_tau.lumped import (
    MATERIALS,
    biot_number,
    characteristic_length,
    h_from_tau,
    lumped_analysis,
    tau_from_h,
)
from thermocouple_tau.model import time_to_reach

EX = MATERIALS["incropera-ex5.1"]


def test_incropera_example_5_1_diameter():
    # tau = rho c (D/6) / h  ->  D = 6 h tau / (rho c)
    D = 6 * 400.0 * 1.0 / (EX.rho * EX.cp)
    assert D * 1e3 == pytest.approx(0.706, abs=0.0005)
    assert tau_from_h(400.0, EX.rho, EX.cp, characteristic_length("sphere", D)) == pytest.approx(1.0)


def test_incropera_example_5_1_biot():
    Lc = characteristic_length("sphere", 0.706e-3)
    assert biot_number(400.0, Lc, EX.k) == pytest.approx(2.35e-3, rel=0.01)


def test_incropera_example_5_1_time_to_199C():
    t = time_to_reach(199.0, Ti=25.0, Tf=200.0, tau=1.0)
    assert t == pytest.approx(5.2, abs=0.05)


def test_incropera_example_5_1_reverse_h_from_tau():
    """Going the way this tool does (tau -> h) recovers the textbook h = 400 W/m^2 K."""
    r = lumped_analysis(1.0, EX, "sphere", 0.706e-3)
    assert r.h == pytest.approx(400.0, rel=1e-3)
    assert r.lumped_valid


def test_characteristic_lengths():
    assert characteristic_length("sphere", 6.0) == 1.0
    assert characteristic_length("cylinder", 4.0) == 1.0
    with pytest.raises(ValueError):
        characteristic_length("cube", 1.0)
    with pytest.raises(ValueError):
        characteristic_length("sphere", 0.0)


def test_h_interval_inverts_tau_interval():
    r = lumped_analysis(2.0, EX, "sphere", 1e-3, tau_low=1.5, tau_high=2.5)
    Lc = 1e-3 / 6
    assert r.h_low == pytest.approx(h_from_tau(2.5, EX.rho, EX.cp, Lc))
    assert r.h_high == pytest.approx(h_from_tau(1.5, EX.rho, EX.cp, Lc))
    assert r.h_low < r.h < r.h_high


def test_unbounded_tau_interval_maps_to_zero_h():
    r = lumped_analysis(2.0, EX, "sphere", 1e-3, tau_low=0.0, tau_high=math.inf)
    assert r.h_low == 0.0 and math.isinf(r.h_high)


def test_large_probe_in_water_fails_biot_check():
    # 6 mm stainless sheath, tau = 1 s -> h ~ 5.7e3 W/m^2 K, Bi ~ 0.57
    r = lumped_analysis(1.0, MATERIALS["ss304"], "cylinder", 6e-3)
    assert r.biot > 0.1
    assert not r.lumped_valid
