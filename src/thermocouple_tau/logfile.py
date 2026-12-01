"""Read temperature logs into time/temperature arrays.

Two formats are supported:

1. **Handheld thermocouple logger export** (the ME 345W Lab 2 format), e.g.::

       Start Time:<TAB>10/8/2026 3:52:03 PM
       Units:<TAB>Deg F
       Thermocouple:<TAB>K
       Device:<TAB>0x01598AEF
       Description:<TAB>

       Time<TAB>Temp
       3:52:03 PM<TAB>67.1
       3:52:04 PM<TAB>67.1

   Timestamps are wall-clock times with 1 s resolution. The logger sometimes
   skips a label (e.g. ``3:52:35`` followed by ``3:52:37``), so the real
   timestamps are used and the sample interval is never assumed to be constant.
   Times that pass midnight are handled.

2. **Plain two-column numeric data** (``time_s, temperature``), separated by commas,
   tabs or whitespace, with optional non-numeric header lines before the data.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

_UNIT_ALIASES = {
    "deg f": "°F",
    "degf": "°F",
    "f": "°F",
    "deg c": "°C",
    "degc": "°C",
    "c": "°C",
    "k": "K",
    "kelvin": "K",
}

_SECONDS_PER_DAY = 86_400.0


@dataclass(frozen=True)
class TemperatureLog:
    """A temperature record.

    Attributes:
        time_s: Sample times in seconds, relative to the first sample (non-decreasing).
        temperature: Temperatures, in ``units``.
        units: Temperature unit label (``"°F"``, ``"°C"``, ``"K"`` or as given).
        start: Logger start time, if the file header has one.
        metadata: Header key/value pairs as written in the file.
        source: Path or description of where the data came from.
    """

    time_s: np.ndarray
    temperature: np.ndarray
    units: str = "?"
    start: datetime | None = None
    metadata: dict[str, str] = field(default_factory=dict)
    source: str = ""

    def __post_init__(self) -> None:
        t = np.asarray(self.time_s, dtype=float)
        y = np.asarray(self.temperature, dtype=float)
        if t.ndim != 1 or t.shape != y.shape:
            raise ValueError("time and temperature must be 1-D arrays of equal length")
        if t.size < 2:
            raise ValueError("a log needs at least two samples")
        if not (np.all(np.isfinite(t)) and np.all(np.isfinite(y))):
            raise ValueError("log contains non-finite values")
        if np.any(np.diff(t) < 0):
            raise ValueError("sample times must be non-decreasing")
        object.__setattr__(self, "time_s", t)
        object.__setattr__(self, "temperature", y)


def normalise_units(label: str) -> str:
    """Map a logger unit label such as ``'Deg F'`` to ``'°F'``; unknown labels pass through."""
    key = label.strip().lower()
    return _UNIT_ALIASES.get(key, label.strip() or "?")


def _parse_clock(text: str, lineno: int) -> float:
    """Return seconds since midnight for a ``'3:52:03 PM'`` style (or 24 h) timestamp."""
    text = text.strip()
    for fmt in ("%I:%M:%S %p", "%H:%M:%S", "%I:%M:%S.%f %p", "%H:%M:%S.%f"):
        try:
            tm = datetime.strptime(text, fmt)
        except ValueError:
            continue
        return tm.hour * 3600 + tm.minute * 60 + tm.second + tm.microsecond * 1e-6
    raise ValueError(f"line {lineno}: cannot parse time {text!r}")


def _unwrap_midnight(clock_s: np.ndarray) -> np.ndarray:
    """Turn seconds-since-midnight into elapsed seconds, adding a day at each rollover."""
    jumps = np.diff(clock_s)
    rollover = np.concatenate([[0.0], np.cumsum(np.where(jumps < -_SECONDS_PER_DAY / 2, _SECONDS_PER_DAY, 0.0))])
    elapsed = clock_s + rollover
    return elapsed - elapsed[0]


def parse_logger_text(text: str, source: str = "") -> TemperatureLog:
    """Parse the handheld-logger export format (see module docstring)."""
    lines = text.splitlines()
    metadata: dict[str, str] = {}
    i = 0
    # Header: "Key:<TAB>Value" lines, then blank lines, then the "Time<TAB>Temp" row.
    while i < len(lines):
        line = lines[i].strip("﻿")
        i += 1
        if not line.strip():
            continue
        cells = [c.strip() for c in line.split("\t")]
        if cells[0].lower() == "time":
            break
        if ":" in cells[0] and cells[0].endswith(":"):
            metadata[cells[0][:-1]] = cells[1] if len(cells) > 1 else ""
        else:
            raise ValueError(f"line {i}: unexpected header line {line!r}")
    else:
        raise ValueError("no 'Time<TAB>Temp' header row found")

    clock: list[float] = []
    temps: list[float] = []
    for lineno, line in enumerate(lines[i:], start=i + 1):
        if not line.strip():
            continue
        cells = [c.strip() for c in line.split("\t")]
        if len(cells) < 2:
            raise ValueError(f"line {lineno}: expected 'time<TAB>temperature', got {line!r}")
        clock.append(_parse_clock(cells[0], lineno))
        try:
            temps.append(float(cells[1]))
        except ValueError:
            raise ValueError(f"line {lineno}: cannot parse temperature {cells[1]!r}") from None

    if len(clock) < 2:
        raise ValueError("log has fewer than two data rows")

    start = None
    if "Start Time" in metadata:
        try:
            start = datetime.strptime(metadata["Start Time"], "%m/%d/%Y %I:%M:%S %p")
        except ValueError:
            start = None

    return TemperatureLog(
        time_s=_unwrap_midnight(np.array(clock)),
        temperature=np.array(temps),
        units=normalise_units(metadata.get("Units", "?")),
        start=start,
        metadata=metadata,
        source=source,
    )


_SPLIT = re.compile(r"[,\t; ]+")


def parse_numeric_text(text: str, source: str = "", units: str = "?") -> TemperatureLog:
    """Parse two numeric columns ``time_s, temperature`` (header lines allowed before data)."""
    t: list[float] = []
    y: list[float] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip().strip("﻿")
        if not stripped or stripped.startswith("#"):
            continue
        cells = [c for c in _SPLIT.split(stripped) if c]
        try:
            a, b = float(cells[0]), float(cells[1])
        except (ValueError, IndexError):
            if t:
                raise ValueError(f"line {lineno}: expected two numbers, got {line!r}") from None
            continue  # still in the header
        t.append(a)
        y.append(b)
    if len(t) < 2:
        raise ValueError("no numeric time/temperature data found")
    tt = np.array(t)
    return TemperatureLog(time_s=tt - tt[0], temperature=np.array(y), units=units, source=source)


def load_log(path: str | Path, units: str | None = None) -> TemperatureLog:
    """Load a temperature log from ``path``, detecting the format automatically.

    Args:
        path: File to read.
        units: Override the temperature unit label (needed for plain numeric files,
            which carry no unit information).
    """
    p = Path(path)
    text = p.read_text(encoding="utf-8-sig", errors="replace")
    first = next((ln for ln in text.splitlines() if ln.strip()), "")
    if first.lower().startswith("start time") or first.lower().startswith("time\t"):
        log = parse_logger_text(text, source=str(p))
    else:
        log = parse_numeric_text(text, source=str(p))
    if units is not None:
        log = TemperatureLog(log.time_s, log.temperature, normalise_units(units), log.start, log.metadata, log.source)
    return log
