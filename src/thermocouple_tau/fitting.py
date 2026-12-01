"""Estimate a first-order time constant from a step-response record.

Three independent estimates are produced, following the methods in Figliola &
Beasley, *Theory and Design for Mechanical Measurements*, ch. 3 (first-order step
response):

1. **Linearised (ln) fit.** With the error fraction
   ``Gamma = (T - Tf)/(Ti - Tf) = exp(-(t - t0)/tau)``, ordinary least squares on
   ``ln Gamma = a + b t`` gives ``tau = -1/b``. Only the part of the transient that is
   clearly outside the noise band around ``Tf`` is used: once ``T`` approaches ``Tf``,
   ``ln Gamma`` is dominated by noise.
2. **Nonlinear least squares (NLS).** Fit
   ``T(t) = Ti`` for ``t < t0`` and ``Tf + (Ti - Tf) exp(-(t - t0)/tau)`` afterwards,
   with ``Ti, Tf, tau, t0`` all free. ``t0`` is limited to the interval between the
   last pre-step and the first post-step sample. This is the primary estimate.
   Errors are additive and of constant variance in temperature, which is the
   natural noise model for a thermocouple reader.
3. **63.2 % check.** The time after ``t0`` for the reading to cover
   ``1 - e^-1 = 63.2 %`` of the step, interpolated linearly between samples.

Confidence intervals come from the linearised covariance ``s^2 (J^T J)^-1`` with a
Student-t quantile on ``n - p`` degrees of freedom. These intervals assume
independent residuals. If the data are not truly first-order, the residuals are
correlated and the interval is too narrow. The lag-1 residual autocorrelation is
reported so this can be checked.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import optimize, stats

from .model import RISE_FRACTION_ONE_TAU

#: |tau_ln - tau_nls| / tau_nls above this triggers a model-adequacy warning.
METHOD_DISAGREEMENT_LIMIT = 0.25
#: Lag-1 residual autocorrelation above this suggests a systematic misfit.
RESIDUAL_AUTOCORR_LIMIT = 0.5
#: Minimum number of samples wanted within the first three time constants.
MIN_SAMPLES_IN_3TAU = 5


@dataclass(frozen=True)
class StepLocation:
    """Where the step happens in the record.

    ``i_before`` is the index of the last sample before the step, so the step
    happens between ``time_s[i_before]`` and ``time_s[i_before + 1]``.
    """

    i_before: int
    direction: float  # +1 for a heating step, -1 for a cooling step
    noise_sigma: float
    resolution: float


@dataclass(frozen=True)
class TauEstimate:
    """A time-constant estimate with a two-sided confidence interval."""

    method: str
    tau: float
    ci_low: float
    ci_high: float
    n_points: int
    note: str = ""
    intercept: float = float("nan")  # ln-linear only: ln Gamma = intercept - t/tau


@dataclass(frozen=True)
class NLSFit:
    """Nonlinear least-squares fit of the full step-response model."""

    Ti: float
    Tf: float
    tau: float
    t0: float
    tau_se: float
    tau_ci: tuple[float, float]
    rms_residual: float
    residual_lag1_autocorr: float
    n_points: int
    dof: int
    t0_at_bound: bool
    window: tuple[int, int]  # [start, stop) sample indices used


@dataclass
class Analysis:
    """Everything the analysis found for one record."""

    step: StepLocation
    Ti_baseline: float
    Tf_settled: float
    nls: NLSFit
    log_fit: TauEstimate | None
    rise_632: TauEstimate | None
    median_dt: float
    confidence: float
    warnings: list[str] = field(default_factory=list)

    @property
    def tau(self) -> float:
        """Primary estimate: the nonlinear least-squares time constant."""
        return self.nls.tau


def estimate_noise(T: np.ndarray) -> tuple[float, float]:
    """Estimate (sigma, resolution) of a reading from a quiet segment.

    Uses successive differences, ``sigma = std(diff(T))/sqrt(2)``, which removes a
    slow linear drift. The result is limited below by the quantisation noise
    ``q/sqrt(12)``, where the display resolution ``q`` is the smallest non-zero step
    seen in the segment.
    """
    T = np.asarray(T, dtype=float)
    d = np.diff(T)
    nz = np.abs(d[np.abs(d) > 1e-12])
    q = float(np.min(nz)) if nz.size else 0.0
    sigma = float(np.std(d, ddof=1) / np.sqrt(2.0)) if d.size >= 2 else 0.0
    return max(sigma, q / np.sqrt(12.0)), q


def detect_step(t: np.ndarray, T: np.ndarray, noise_k: float = 4.0) -> StepLocation:
    """Find the step: the largest single-sample change, moved back past any earlier
    same-sign changes that are larger than ``noise_k`` times the baseline noise.
    """
    T = np.asarray(T, dtype=float)
    if T.size < 5:
        raise ValueError("need at least 5 samples to locate a step")
    d = np.diff(T)
    m = int(np.argmax(np.abs(d)))
    direction = float(np.sign(d[m]))
    if direction == 0:
        raise ValueError("record is constant; no step to fit")
    # Noise from samples strictly before the largest jump; T[m] may already be moving.
    sigma, q = estimate_noise(T[:m] if m >= 3 else T)
    threshold = max(noise_k * sigma, 1.5 * q)
    k = m
    while k > 0 and direction * d[k - 1] > threshold:
        k -= 1
    if k < 1:
        raise ValueError("need at least two pre-step samples to establish the initial temperature")
    if T.size - (k + 1) < 3:
        raise ValueError("need at least three post-step samples")
    return StepLocation(i_before=k, direction=direction, noise_sigma=sigma, resolution=q)


def _t_quantile(confidence: float, dof: int) -> float:
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1")
    return float(stats.t.ppf(0.5 + confidence / 2.0, max(dof, 1)))


def fit_log_linear(
    t: np.ndarray,
    T: np.ndarray,
    Ti: float,
    Tf: float,
    i_first: int,
    noise_sigma: float,
    gamma_min: float = 0.02,
    gamma_max: float = 0.98,
    confidence: float = 0.95,
) -> TauEstimate | None:
    """Linearised fit of ``ln Gamma`` against ``t`` (Figliola & Beasley, first-order step).

    Uses samples from ``i_first`` up to the first one whose error fraction drops to
    ``gamma_min`` or whose distance from ``Tf`` falls inside ``3 * noise_sigma``.
    Points with ``Gamma >= gamma_max`` (not yet moving) are skipped.

    The fit is *weighted* least squares. Taking the log stretches the noise: with
    constant noise ``sigma`` on ``T``, ``Var[ln Gamma] ~ sigma^2 / (T - Tf)^2``. So
    each point gets weight ``w = (T - Tf)^2``. Unweighted OLS would let the noisy
    low-Gamma tail dominate. The CI on the slope ``b`` is mapped through ``tau = -1/b``,
    so it is asymmetric. It ignores the uncertainty in ``Tf``. Returns ``None`` if
    fewer than three usable points remain.
    """
    t = np.asarray(t, dtype=float)
    T = np.asarray(T, dtype=float)
    gamma = (T - Tf) / (Ti - Tf)
    keep: list[int] = []
    for i in range(i_first, t.size):
        if gamma[i] <= gamma_min or abs(T[i] - Tf) <= 3.0 * noise_sigma:
            break
        if gamma[i] < gamma_max:
            keep.append(i)
    if len(keep) < 3:
        return None
    idx = np.array(keep)
    x, y = t[idx], np.log(gamma[idx])
    sw = np.abs(T[idx] - Tf)  # sqrt of the weights
    A = np.column_stack([np.ones_like(x), x])
    coef, *_ = np.linalg.lstsq(A * sw[:, None], y * sw, rcond=None)
    b = float(coef[1])
    if b >= 0:
        return None
    n = idx.size
    resid_w = (y - A @ coef) * sw
    dof = n - 2
    s2 = float(resid_w @ resid_w / dof) if dof > 0 else 0.0
    Aw = A * sw[:, None]
    cov = s2 * np.linalg.pinv(Aw.T @ Aw)
    se_b = float(np.sqrt(cov[1, 1])) if dof > 0 else np.inf
    tq = _t_quantile(confidence, dof)
    b_lo, b_hi = b - tq * se_b, b + tq * se_b  # b_lo is more negative
    tau = -1.0 / b
    ci_low = float(-1.0 / b_lo)
    ci_high = float(-1.0 / b_hi) if b_hi < 0 else float("inf")
    return TauEstimate(
        "ln-linear",
        tau,
        ci_low,
        ci_high,
        n,
        note=f"samples {idx[0]}..{idx[-1]}, Gamma {gamma[idx[0]]:.3f}..{gamma[idx[-1]]:.3f}",
        intercept=float(coef[0]),
    )


def _model_and_jac(p: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    Ti, Tf, tau, t0 = p
    after = t >= t0
    dt = np.where(after, t - t0, 0.0)
    e = np.exp(-dt / tau)
    y = Tf + (Ti - Tf) * e
    J = np.zeros((t.size, 4))
    J[:, 0] = e
    J[:, 1] = 1.0 - e
    J[:, 2] = np.where(after, (Ti - Tf) * e * dt / tau**2, 0.0)
    J[:, 3] = np.where(after, (Ti - Tf) * e / tau, 0.0)
    return y, J


def fit_nonlinear(
    t: np.ndarray,
    T: np.ndarray,
    step: StepLocation,
    Ti0: float,
    Tf0: float,
    tau0: float,
    n_baseline: int = 10,
    fit_end_s: float | None = None,
    confidence: float = 0.95,
) -> NLSFit:
    """Nonlinear least-squares fit of the step response with free Ti, Tf, tau and t0.

    The window holds up to ``n_baseline`` pre-step samples (so slow drift long
    before the step is ignored) and every post-step sample up to
    ``t0 + fit_end_s`` (or the end of the record).
    """
    t = np.asarray(t, dtype=float)
    T = np.asarray(T, dtype=float)
    k = step.i_before
    start = max(0, k - n_baseline + 1)
    stop = t.size
    if fit_end_s is not None:
        stop = int(np.searchsorted(t, t[k] + fit_end_s, side="right"))
        stop = max(stop, k + 4)
    tw, Tw = t[start:stop], T[start:stop]

    lo_t0, hi_t0 = t[k], t[k + 1]
    if hi_t0 <= lo_t0:  # duplicate timestamps: give the optimiser a sliver of room
        hi_t0 = lo_t0 + 1e-6
    span = tw[-1] - tw[0]
    tau_max = 10.0 * max(span, 1e-6)
    tau_start = float(np.clip(tau0, 1e-3 * max(span, 1e-6), 0.5 * tau_max))
    x0 = np.array([Ti0, Tf0, tau_start, 0.5 * (lo_t0 + hi_t0)])
    lower = np.array([-np.inf, -np.inf, 1e-9, lo_t0])
    upper = np.array([np.inf, np.inf, tau_max, hi_t0])

    def resid(p: np.ndarray) -> np.ndarray:
        return _model_and_jac(p, tw)[0] - Tw

    def jac(p: np.ndarray) -> np.ndarray:
        return _model_and_jac(p, tw)[1]

    sol = optimize.least_squares(resid, x0, jac=jac, bounds=(lower, upper), method="trf", x_scale="jac")
    p = sol.x
    r = sol.fun
    n = tw.size
    t0_at_bound = bool(sol.active_mask[3] != 0 or np.isclose(p[3], lo_t0) or np.isclose(p[3], hi_t0))
    free = [0, 1, 2] if t0_at_bound else [0, 1, 2, 3]
    dof = n - len(free)
    if dof <= 0:
        raise ValueError("not enough samples in the fit window for a confidence interval")
    s2 = float(r @ r / dof)
    J = jac(p)[:, free]
    cov = s2 * np.linalg.pinv(J.T @ J)
    tau_se = float(np.sqrt(max(cov[2, 2], 0.0)))
    tq = _t_quantile(confidence, dof)

    post = r[tw >= p[3]]
    lag1 = float(np.sum(post[1:] * post[:-1]) / np.sum(post**2)) if post.size > 2 and np.any(post) else 0.0

    return NLSFit(
        Ti=float(p[0]),
        Tf=float(p[1]),
        tau=float(p[2]),
        t0=float(p[3]),
        tau_se=tau_se,
        tau_ci=(float(p[2] - tq * tau_se), float(p[2] + tq * tau_se)),
        rms_residual=float(np.sqrt(np.mean(r**2))),
        residual_lag1_autocorr=lag1,
        n_points=n,
        dof=dof,
        t0_at_bound=t0_at_bound,
        window=(start, stop),
    )


def rise_time_632(t: np.ndarray, T: np.ndarray, Ti: float, Tf: float, t0: float, i_first: int) -> float | None:
    """Time after ``t0`` for the reading to cover 63.2 % of the step (Figliola & Beasley).

    Linear interpolation between the two samples either side of the 63.2 % level.
    Returns ``None`` if the record never gets there.
    """
    t = np.asarray(t, dtype=float)
    T = np.asarray(T, dtype=float)
    target = Ti + RISE_FRACTION_ONE_TAU * (Tf - Ti)
    sgn = np.sign(Tf - Ti)
    for j in range(i_first, t.size):
        if sgn * (T[j] - target) >= 0:
            if j == 0:
                return None
            ta, tb, ya, yb = t[j - 1], t[j], T[j - 1], T[j]
            # The sample before the step reads Ti at time t0, not at t[j-1].
            if ta < t0:
                ta, ya = t0, Ti
            tc = tb if yb == ya else ta + (target - ya) * (tb - ta) / (yb - ya)
            return float(tc - t0)
    return None


def analyse(
    t: np.ndarray,
    T: np.ndarray,
    n_baseline: int = 10,
    n_final: int = 10,
    fit_end_s: float | None = None,
    confidence: float = 0.95,
) -> Analysis:
    """Run step detection, the ln fit, NLS and the 63.2 % check, and collect warnings.

    Args:
        t: Sample times (s).
        T: Temperatures.
        n_baseline: Pre-step samples used to establish Ti.
        n_final: Samples at the end of the window used to establish Tf for the ln fit.
        fit_end_s: Only fit data up to this many seconds after the step.
        confidence: Two-sided confidence level for the intervals (e.g. 0.95).
    """
    t = np.asarray(t, dtype=float)
    T = np.asarray(T, dtype=float)
    step = detect_step(t, T)
    k = step.i_before
    stop = t.size if fit_end_s is None else max(int(np.searchsorted(t, t[k] + fit_end_s, side="right")), k + 4)

    Ti0 = float(np.mean(T[max(0, k - n_baseline + 1) : k + 1]))
    tail = T[max(k + 1, stop - n_final) : stop]
    Tf0 = float(np.mean(tail))

    log_fit = fit_log_linear(t[:stop], T[:stop], Ti0, Tf0, k + 1, step.noise_sigma, confidence=confidence)

    # Starting value for tau: 63.2 % crossing measured from the midpoint of the step interval.
    t0_guess = 0.5 * (t[k] + t[k + 1])
    tau_guess = rise_time_632(t[:stop], T[:stop], Ti0, Tf0, t0_guess, k + 1)
    if log_fit is not None:
        tau_guess = log_fit.tau
    if tau_guess is None or not tau_guess > 0:
        tau_guess = 0.2 * (t[stop - 1] - t[k])

    nls = fit_nonlinear(t, T, step, Ti0, Tf0, tau_guess, n_baseline, fit_end_s, confidence)

    t63 = rise_time_632(t[:stop], T[:stop], nls.Ti, nls.Tf, nls.t0, k + 1)
    dts = np.diff(t[max(0, k - n_baseline + 1) : stop])
    median_dt = float(np.median(dts[dts > 0])) if np.any(dts > 0) else float("nan")
    rise = None
    if t63 is not None:
        rise = TauEstimate(
            "63.2% rise",
            t63,
            max(t63 - median_dt / 2, 0.0),
            t63 + median_dt / 2,
            2,
            note="interval is +/- half the sample spacing (timing resolution), not statistical",
        )

    analysis = Analysis(step, Ti0, Tf0, nls, log_fit, rise, median_dt, confidence)
    analysis.warnings.extend(_diagnose(analysis, t[:stop], T[:stop]))
    return analysis


def _diagnose(a: Analysis, t: np.ndarray, T: np.ndarray) -> list[str]:
    """Warnings that tell the user when the numbers should not be trusted."""
    w: list[str] = []
    tau, dt = a.nls.tau, a.median_dt
    n_3tau = int(np.sum((t > a.nls.t0) & (t <= a.nls.t0 + 3 * tau)))
    if n_3tau < MIN_SAMPLES_IN_3TAU:
        w.append(
            f"UNDERSAMPLED: only {n_3tau} sample(s) within 3*tau of the step (sample spacing {dt:.3g} s, "
            f"tau {tau:.3g} s). tau is poorly resolved; log faster (aim for dt <= tau/5)."
        )
    if a.log_fit is None:
        w.append("ln-linear fit not possible: fewer than 3 samples between the step and the noise band.")
    else:
        rel = abs(a.log_fit.tau - tau) / tau
        if rel > METHOD_DISAGREEMENT_LIMIT:
            w.append(
                f"METHODS DISAGREE: ln-linear tau differs from NLS tau by {rel:.0%}. "
                "The response is probably not a single first-order exponential."
            )
    if a.nls.residual_lag1_autocorr > RESIDUAL_AUTOCORR_LIMIT:
        w.append(
            f"SYSTEMATIC RESIDUALS: lag-1 autocorrelation {a.nls.residual_lag1_autocorr:.2f}. "
            "The model misses structure in the data, so the confidence interval is too narrow."
        )
    if a.nls.t0_at_bound:
        w.append("Step time t0 hit a sample boundary; its uncertainty is not propagated into tau's CI.")
    # Is the record still settling at the end?
    post = np.flatnonzero(t > a.nls.t0)
    n_tail = max(5, post.size // 5)
    if post.size >= 5:
        tail = post[-n_tail:]
        slope = np.polyfit(t[tail], T[tail], 1)[0]
        drift = abs(slope) * (t[tail[-1]] - t[tail[0]])
        allowed = max(3 * a.step.noise_sigma, 0.02 * abs(a.nls.Tf - a.nls.Ti))
        if drift > allowed:
            w.append(
                f"NOT SETTLED: reading still drifting {drift:.3g} over the final {n_tail} samples; "
                "Tf (and therefore tau) may be biased. Record longer."
            )
    return w
