from datetime import datetime

import numpy as np
import pytest

from thermocouple_tau.logfile import load_log, normalise_units, parse_logger_text, parse_numeric_text

HEADER = "Start Time:\t1/2/2026 11:59:58 PM\r\nUnits:\tDeg C\r\nThermocouple:\tK\r\nDevice:\t0x1\r\nDescription:\t\r\n\r\n\r\nTime\tTemp\r\n"


def test_real_ice_water_log(ice_path):
    log = load_log(ice_path)
    assert log.units == "°F"
    assert log.metadata["Thermocouple"] == "K"
    assert log.start == datetime(2026, 10, 8, 15, 52, 3)
    assert log.time_s.size == 82
    assert log.temperature[0] == 67.1 and log.temperature[-1] == 30.5
    # 3:52:36 PM is missing from the file: real timestamps must be kept.
    gaps = np.diff(log.time_s)
    assert set(gaps) == {1.0, 2.0}
    assert log.time_s[-1] == 82.0


def test_real_body_log(body_path):
    log = load_log(body_path)
    assert log.time_s.size == 79
    assert log.temperature.max() == 92.7
    assert log.time_s[-1] == 79.0  # 3:45:00 -> 3:46:19 PM


def test_midnight_rollover_and_crlf():
    text = HEADER + "11:59:58 PM\t20.0\r\n11:59:59 PM\t20.1\r\n12:00:00 AM\t20.2\r\n12:00:01 AM\t20.3"
    log = parse_logger_text(text)
    np.testing.assert_allclose(log.time_s, [0, 1, 2, 3])
    assert log.units == "°C"


def test_malformed_row_reports_line_number():
    with pytest.raises(ValueError, match="line 10"):
        parse_logger_text(HEADER + "11:59:58 PM\t20.0\r\n11:59:59 PM\tERR\r\n")


def test_missing_table_header():
    with pytest.raises(ValueError):
        parse_logger_text("Start Time:\t1/2/2026 1:00:00 PM\nUnits:\tDeg F\n")


def test_numeric_csv(tmp_path):
    p = tmp_path / "run.csv"
    p.write_text("time_s,temp_C\n5.0,20.0\n5.5,20.0\n6.0,25.0\n")
    log = load_log(p, units="degC")
    np.testing.assert_allclose(log.time_s, [0.0, 0.5, 1.0])
    assert log.units == "°C"


def test_numeric_rejects_garbage_after_data():
    with pytest.raises(ValueError, match="line 3"):
        parse_numeric_text("0 1\n1 2\nfoo bar\n")


def test_units_normalisation():
    assert normalise_units("Deg F") == "°F"
    assert normalise_units(" deg c ") == "°C"
    assert normalise_units("Rankine") == "Rankine"
