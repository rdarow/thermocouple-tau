"""Lumped-capacitance link between time constant and convection coefficient.

Incropera et al., *Fundamentals of Heat and Mass Transfer*, §5.1–5.2. An energy
balance on a solid whose internal temperature is uniform gives a first-order
response with thermal time constant

    tau = rho * c * V / (h * A_s)

so a measured ``tau`` implies an average convection coefficient

    h = rho * c * V / (A_s * tau) = rho * c * L_c / tau,     L_c = V / A_s.

The assumption is valid when the Biot number is small:

    Bi = h * L_c / k < 0.1

Characteristic length ``L_c = V/A_s``:

* sphere (thermocouple bead) of diameter D: L_c = D/6
* long cylinder (wire or sheathed probe, end area neglected) of diameter D: L_c = D/4
"""

from __future__ import annotations

from dataclasses import dataclass

BIOT_LIMIT = 0.1


@dataclass(frozen=True)
class Material:
    """Junction/probe thermophysical properties (SI units, near 300 K)."""

    name: str
    rho: float  # density, kg/m^3
    cp: float  # specific heat, J/(kg K)
    k: float  # thermal conductivity, W/(m K)
    source: str


#: Property presets. Values at ~300 K. Check them against your own references before
#: trusting a result; thermocouple alloys vary between manufacturers.
MATERIALS: dict[str, Material] = {
    m.name: m
    for m in (
        Material(
            "type-k-approx",
            8700.0,
            450.0,
            25.0,
            "Approximate mean of chromel and alumel vendor data; replace with measured values",
        ),
        Material("copper", 8933.0, 385.0, 401.0, "Incropera Table A.1, pure copper, 300 K"),
        Material("constantan", 8920.0, 384.0, 23.0, "Incropera Table A.1, constantan, 300 K"),
        Material("nichrome", 8400.0, 420.0, 12.0, "Incropera Table A.1, nichrome (80Ni-20Cr), 300 K"),
        Material("ss304", 7900.0, 477.0, 14.9, "Incropera Table A.1, AISI 304 stainless steel, 300 K"),
        Material("incropera-ex5.1", 8500.0, 400.0, 20.0, "Incropera Example 5.1 thermocouple junction"),
    )
}

SHAPES = ("sphere", "cylinder")


def characteristic_length(shape: str, diameter_m: float) -> float:
    """Return L_c = V/A_s for a sphere (D/6) or long cylinder (D/4) of diameter ``diameter_m``."""
    if diameter_m <= 0:
        raise ValueError("diameter must be positive")
    if shape == "sphere":
        return diameter_m / 6.0
    if shape == "cylinder":
        return diameter_m / 4.0
    raise ValueError(f"unknown shape {shape!r}; choose from {SHAPES}")


def h_from_tau(tau_s: float, rho: float, cp: float, Lc_m: float) -> float:
    """Convection coefficient implied by a time constant, h = rho c L_c / tau (W/m^2 K)."""
    if tau_s <= 0:
        raise ValueError("tau must be positive")
    return rho * cp * Lc_m / tau_s


def tau_from_h(h: float, rho: float, cp: float, Lc_m: float) -> float:
    """Time constant for a given convection coefficient, tau = rho c L_c / h (s)."""
    if h <= 0:
        raise ValueError("h must be positive")
    return rho * cp * Lc_m / h


def biot_number(h: float, Lc_m: float, k: float) -> float:
    """Biot number Bi = h L_c / k."""
    return h * Lc_m / k


@dataclass(frozen=True)
class LumpedResult:
    """Convection coefficient (with interval) and Biot check for a measured tau."""

    h: float
    h_low: float
    h_high: float
    biot: float
    Lc_m: float
    material: Material
    shape: str
    diameter_m: float

    @property
    def lumped_valid(self) -> bool:
        """True when Bi < 0.1 (Incropera §5.2): the lumped/first-order model is self-consistent."""
        return self.biot < BIOT_LIMIT


def lumped_analysis(
    tau_s: float,
    material: Material,
    shape: str,
    diameter_m: float,
    tau_low: float | None = None,
    tau_high: float | None = None,
) -> LumpedResult:
    """Convert a time constant (and optional interval) into h and Bi.

    Because h is inversely proportional to tau, the interval maps as
    ``[h(tau_high), h(tau_low)]``. The Biot number is evaluated at the central h;
    the interval on h does not include uncertainty in the properties or the diameter.
    """
    Lc = characteristic_length(shape, diameter_m)
    h = h_from_tau(tau_s, material.rho, material.cp, Lc)
    nan, inf = float("nan"), float("inf")
    if tau_high is None:
        h_low = nan
    else:
        h_low = 0.0 if tau_high == inf else h_from_tau(tau_high, material.rho, material.cp, Lc)
    if tau_low is None:
        h_high = nan
    else:
        h_high = inf if tau_low <= 0 else h_from_tau(tau_low, material.rho, material.cp, Lc)
    return LumpedResult(
        h=h,
        h_low=h_low,
        h_high=h_high,
        biot=biot_number(h, Lc, material.k),
        Lc_m=Lc,
        material=material,
        shape=shape,
        diameter_m=diameter_m,
    )
