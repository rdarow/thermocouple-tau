"""Thermocouple Time-Constant Lab.

Fit first-order step responses to thermocouple logs, report the time constant
with a confidence interval, and convert it to the convection coefficient it
implies through lumped capacitance (with a Biot-number check).

References:
    R. S. Figliola & D. E. Beasley, *Theory and Design for Mechanical
    Measurements*, ch. 3 (first-order system step response).
    F. P. Incropera, D. P. DeWitt et al., *Fundamentals of Heat and Mass
    Transfer*, ch. 5 §5.1–5.2 (lumped capacitance, Biot number, Example 5.1).
"""

from .fitting import Analysis, analyse
from .logfile import TemperatureLog, load_log
from .lumped import MATERIALS, LumpedResult, Material, lumped_analysis
from .model import error_fraction, fraction_complete, step_response, time_to_reach

__all__ = [
    "MATERIALS",
    "Analysis",
    "LumpedResult",
    "Material",
    "TemperatureLog",
    "analyse",
    "error_fraction",
    "fraction_complete",
    "load_log",
    "lumped_analysis",
    "step_response",
    "time_to_reach",
]

__version__ = "0.1.0"
