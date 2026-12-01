"""Optional diagnostic plot (needs the ``plot`` extra: ``matplotlib``)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .fitting import Analysis
from .logfile import TemperatureLog
from .model import RISE_FRACTION_ONE_TAU, step_response


def plot_analysis(log: TemperatureLog, a: Analysis, path: str | Path) -> None:
    """Save the data with the NLS fit (left) and ln(Gamma) against time (right)."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise RuntimeError("plotting needs matplotlib: install with the 'plot' extra") from exc

    t, T, n = log.time_s, log.temperature, a.nls
    tt = np.linspace(t[0], t[-1], 2000)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))

    ax1.plot(t, T, "o", ms=3, label="data")
    ax1.plot(tt, step_response(tt, n.Ti, n.Tf, n.tau, n.t0), "-", label=f"NLS fit, tau = {n.tau:.3g} s")
    ax1.axhline(n.Ti + RISE_FRACTION_ONE_TAU * (n.Tf - n.Ti), ls=":", c="gray", label="63.2 % level")
    ax1.axvline(n.t0, ls="--", c="gray", lw=0.8)
    ax1.set_xlabel("t (s)")
    ax1.set_ylabel(f"T ({log.units})")
    ax1.legend()
    ax1.set_title(Path(log.source).name or "step response", fontsize=9)

    # Right panel: Gamma from the baseline Ti and settled Tf, the same definitions the ln fit uses.
    post = t > n.t0
    gamma = (T[post] - a.Tf_settled) / (a.Ti_baseline - a.Tf_settled)
    ok = gamma > 0
    ax2.plot(t[post][ok], np.log(gamma[ok]), "o", ms=3, label="ln Gamma (data)")
    tp = np.linspace(n.t0, t[-1], 200)
    ax2.plot(tp, -(tp - n.t0) / n.tau, "-", label=f"slope -1/tau_NLS ({n.tau:.3g} s)")
    if a.log_fit is not None:
        ax2.plot(tp, a.log_fit.intercept - tp / a.log_fit.tau, "--", label=f"ln-fit, tau = {a.log_fit.tau:.3g} s")
    ax2.set_ylim(max(-8.0, ax2.get_ylim()[0]), 0.5)
    ax2.set_xlabel("t (s)")
    ax2.set_ylabel("ln Gamma = ln[(T - Tf)/(Ti - Tf)]  (baseline Ti, settled Tf)")
    ax2.legend()

    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
