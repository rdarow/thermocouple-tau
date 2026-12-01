"""Command-line interface: ``python -m thermocouple_tau {fit,lumped,materials}``."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence

from .fitting import analyse
from .logfile import load_log
from .lumped import MATERIALS, SHAPES, Material, lumped_analysis
from .report import format_report, to_dict


def _add_material_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("probe geometry and properties (for h and Bi)")
    g.add_argument("--diameter-mm", type=float, help="bead/probe diameter in mm (enables the h and Bi calculation)")
    g.add_argument("--shape", choices=SHAPES, default="sphere", help="sphere: Lc=D/6 (bead); cylinder: Lc=D/4")
    g.add_argument("--material", choices=sorted(MATERIALS), default="type-k-approx", help="property preset")
    g.add_argument("--rho", type=float, help="override density, kg/m^3")
    g.add_argument("--cp", type=float, help="override specific heat, J/(kg K)")
    g.add_argument("--k", type=float, help="override thermal conductivity, W/(m K)")


def _material(args: argparse.Namespace) -> Material:
    base = MATERIALS[args.material]
    if args.rho is None and args.cp is None and args.k is None:
        return base
    return Material(
        name=f"{base.name} (overridden)",
        rho=args.rho if args.rho is not None else base.rho,
        cp=args.cp if args.cp is not None else base.cp,
        k=args.k if args.k is not None else base.k,
        source="user override",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m thermocouple_tau",
        description="Fit first-order step responses to thermocouple logs (Figliola & Beasley ch. 3; "
        "Incropera ch. 5 lumped capacitance).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    fit = sub.add_parser("fit", help="fit a step response in a temperature log")
    fit.add_argument("logfile", help="logger export (.txt) or two-column time_s,temperature file")
    fit.add_argument("--units", help="temperature unit label (overrides the file's header)")
    fit.add_argument("--confidence", type=float, default=0.95, help="two-sided CI level (default 0.95)")
    fit.add_argument("--n-baseline", type=int, default=10, help="pre-step samples used for Ti (default 10)")
    fit.add_argument("--n-final", type=int, default=10, help="final samples used for Tf in the ln fit (default 10)")
    fit.add_argument("--fit-end", type=float, help="only use data up to this many seconds after the step")
    fit.add_argument("--json", action="store_true", help="print JSON instead of the text report")
    fit.add_argument("--plot", metavar="PNG", help="save a diagnostic plot (needs matplotlib)")
    _add_material_args(fit)

    lump = sub.add_parser("lumped", help="convert a known time constant to h and Bi")
    lump.add_argument("--tau", type=float, required=True, help="time constant, s")
    _add_material_args(lump)

    sub.add_parser("materials", help="list property presets")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "materials":
            for m in MATERIALS.values():
                print(f"{m.name:<16} rho={m.rho:<7g} cp={m.cp:<5g} k={m.k:<5g}  {m.source}")
            return 0

        if args.command == "lumped":
            if args.diameter_mm is None:
                parser.error("lumped needs --diameter-mm")
            r = lumped_analysis(args.tau, _material(args), args.shape, args.diameter_mm * 1e-3)
            valid = "valid" if r.lumped_valid else "INVALID (Bi >= 0.1)"
            print(f"Lc = {r.Lc_m * 1e3:.4g} mm  h = {r.h:.4g} W/m2-K  Bi = {r.biot:.3g}  lumped model {valid}")
            return 0

        if not 0 < args.confidence < 1:
            parser.error("--confidence must be between 0 and 1")
        log = load_log(args.logfile, units=args.units)
        a = analyse(
            log.time_s,
            log.temperature,
            n_baseline=args.n_baseline,
            n_final=args.n_final,
            fit_end_s=args.fit_end,
            confidence=args.confidence,
        )
        lumped = None
        if args.diameter_mm is not None:
            lo, hi = a.nls.tau_ci
            lumped = lumped_analysis(a.tau, _material(args), args.shape, args.diameter_mm * 1e-3, lo, hi)
        if args.json:
            print(json.dumps(to_dict(log, a, lumped), indent=2))
        else:
            print(format_report(log, a, lumped))
        if args.plot:
            from .plotting import plot_analysis

            plot_analysis(log, a, args.plot)
            print(f"\nplot saved to {args.plot}", file=sys.stderr)
        return 0
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
