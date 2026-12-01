"""End-to-end checks on the CLI and on Robert's real ME 345W Lab 2 logs."""

import json
import subprocess
import sys

import pytest
from conftest import BODY, ICE

from thermocouple_tau.cli import main
from thermocouple_tau.fitting import analyse
from thermocouple_tau.logfile import load_log


def test_ice_water_regression():
    """Sub-second response logged at 1 Hz: the fit works but must report that it is undersampled."""
    log = load_log(ICE)
    a = analyse(log.time_s, log.temperature)
    assert a.step.direction == -1
    assert 0.3 < a.tau < 1.0
    lo, hi = a.nls.tau_ci
    assert lo < a.tau < hi
    assert a.rise_632.tau == pytest.approx(a.tau, abs=0.5)
    assert a.nls.Tf == pytest.approx(30.6, abs=0.3)
    assert any(w.startswith("UNDERSAMPLED") for w in a.warnings)


def test_body_regression():
    """Hand contact gives a fast jump then a slow creep; the tool must say it is not first-order."""
    log = load_log(BODY)
    a = analyse(log.time_s, log.temperature)
    assert a.step.direction == 1
    assert 1.0 < a.tau < 5.0
    assert any("SYSTEMATIC RESIDUALS" in w or "METHODS DISAGREE" in w for w in a.warnings)


def test_cli_text_report(capsys):
    assert main(["fit", str(ICE), "--diameter-mm", "1.5"]) == 0
    out = capsys.readouterr().out
    assert "Nonlinear least squares" in out
    assert "Bi = h Lc / k" in out
    assert "UNDERSAMPLED" in out


def test_cli_json(capsys):
    assert main(["fit", str(BODY), "--json", "--diameter-mm", "1.0", "--material", "copper"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["units"] == "°F"
    assert data["lumped"]["material"] == "copper"
    lo, hi = data["nls"]["ci_s"]
    assert lo < data["nls"]["tau_s"] < hi


def test_cli_lumped_incropera_example(capsys):
    assert main(["lumped", "--tau", "1", "--diameter-mm", "0.706", "--material", "incropera-ex5.1"]) == 0
    out = capsys.readouterr().out
    assert "h = 400" in out and "Bi = 0.00235" in out


def test_cli_property_override(capsys):
    assert main(["lumped", "--tau", "1", "--diameter-mm", "0.706", "--rho", "8500", "--cp", "400", "--k", "20"]) == 0
    assert "h = 400" in capsys.readouterr().out


def test_cli_materials(capsys):
    assert main(["materials"]) == 0
    assert "copper" in capsys.readouterr().out


def test_cli_missing_file(capsys):
    assert main(["fit", "does-not-exist.txt"]) == 1
    assert "error:" in capsys.readouterr().err


def test_python_dash_m_entry_point():
    proc = subprocess.run(
        [sys.executable, "-m", "thermocouple_tau", "fit", str(ICE)], capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, proc.stderr
    assert "tau =" in proc.stdout


def test_plot(tmp_path):
    pytest.importorskip("matplotlib")
    out = tmp_path / "fit.png"
    assert main(["fit", str(ICE), "--plot", str(out)]) == 0
    assert out.stat().st_size > 10_000
