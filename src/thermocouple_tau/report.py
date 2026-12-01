"""Human-readable and JSON reports of an analysis."""

from __future__ import annotations

import math
from typing import Any

from .fitting import Analysis, TauEstimate
from .logfile import TemperatureLog
from .lumped import BIOT_LIMIT, LumpedResult


def _fmt_ci(lo: float, hi: float) -> str:
    hi_s = "inf" if math.isinf(hi) else f"{hi:.3g}"
    return f"[{lo:.3g}, {hi_s}]"


def _est_line(e: TauEstimate | None, label: str) -> str:
    if e is None:
        return f"  {label:<22} n/a"
    return f"  {label:<22} tau = {e.tau:7.3g} s   {_fmt_ci(e.ci_low, e.ci_high)} s   ({e.note})"


def format_report(log: TemperatureLog, a: Analysis, lumped: LumpedResult | None = None) -> str:
    """Plain-text report for the terminal."""
    u = log.units
    n = a.nls
    pct = round(a.confidence * 100)
    kind = "heating" if a.step.direction > 0 else "cooling"
    lines = [
        f"Thermocouple time-constant analysis: {log.source or '(in-memory data)'}",
        f"  samples: {log.time_s.size} over {log.time_s[-1]:.4g} s (median spacing {a.median_dt:.3g} s)"
        + (f", logger start {log.start:%Y-%m-%d %H:%M:%S}" if log.start else ""),
        f"  step: {kind}, between t = {log.time_s[a.step.i_before]:.4g} s and "
        f"{log.time_s[a.step.i_before + 1]:.4g} s; reading noise sigma ~ {a.step.noise_sigma:.2g} {u}",
        "",
        f"Nonlinear least squares (primary), {pct}% CI:",
        f"  tau = {n.tau:.3g} s  {_fmt_ci(*n.tau_ci)} s   (SE {n.tau_se:.2g} s, {n.dof} dof)",
        f"  Ti  = {n.Ti:.4g} {u}   Tf = {n.Tf:.4g} {u}   t0 = {n.t0:.4g} s",
        f"  rms residual {n.rms_residual:.3g} {u}, lag-1 residual autocorrelation {n.residual_lag1_autocorr:.2f}",
        "",
        "Cross-checks:",
        _est_line(a.log_fit, "ln-linear fit:"),
        _est_line(a.rise_632, "63.2% rise:"),
    ]
    if lumped is not None:
        m = lumped.material
        h_ci = _fmt_ci(lumped.h_low, lumped.h_high)
        ok = "OK, lumped model valid" if lumped.lumped_valid else "INVALID: lumped model does not apply"
        lines += [
            "",
            f"Lumped capacitance ({lumped.shape}, D = {lumped.diameter_m * 1e3:.3g} mm, material {m.name}: "
            f"rho={m.rho:g} kg/m3, c={m.cp:g} J/kg-K, k={m.k:g} W/m-K):",
            f"  Lc = V/A = {lumped.Lc_m * 1e3:.3g} mm",
            f"  h  = rho c Lc / tau = {lumped.h:.4g} W/m2-K   {h_ci} (from tau CI only)",
            f"  Bi = h Lc / k = {lumped.biot:.3g}   ({ok}; limit {BIOT_LIMIT})",
        ]
    if a.warnings:
        lines += ["", "Warnings:"] + [f"  ! {w}" for w in a.warnings]
    else:
        lines += ["", "No warnings: the data are consistent with a first-order response."]
    return "\n".join(lines)


def _clean(x: Any) -> Any:
    if isinstance(x, float) and (math.isinf(x) or math.isnan(x)):
        return None
    return x


def to_dict(log: TemperatureLog, a: Analysis, lumped: LumpedResult | None = None) -> dict[str, Any]:
    """JSON-serialisable summary (infinite/NaN bounds become ``null``)."""

    def est(e: TauEstimate | None) -> dict[str, Any] | None:
        if e is None:
            return None
        return {"tau_s": e.tau, "ci_s": [_clean(e.ci_low), _clean(e.ci_high)], "n_points": e.n_points, "note": e.note}

    n = a.nls
    out: dict[str, Any] = {
        "source": log.source,
        "units": log.units,
        "n_samples": int(log.time_s.size),
        "median_dt_s": a.median_dt,
        "confidence": a.confidence,
        "nls": {
            "tau_s": n.tau,
            "ci_s": [_clean(v) for v in n.tau_ci],
            "se_s": n.tau_se,
            "Ti": n.Ti,
            "Tf": n.Tf,
            "t0_s": n.t0,
            "rms_residual": n.rms_residual,
            "residual_lag1_autocorr": n.residual_lag1_autocorr,
            "dof": n.dof,
        },
        "ln_linear": est(a.log_fit),
        "rise_632": est(a.rise_632),
        "warnings": list(a.warnings),
    }
    if lumped is not None:
        out["lumped"] = {
            "material": lumped.material.name,
            "shape": lumped.shape,
            "diameter_m": lumped.diameter_m,
            "Lc_m": lumped.Lc_m,
            "h_W_m2K": lumped.h,
            "h_ci_W_m2K": [_clean(lumped.h_low), _clean(lumped.h_high)],
            "biot": lumped.biot,
            "lumped_valid": lumped.lumped_valid,
        }
    return out
