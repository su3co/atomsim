"""Spacecraft instrument design examples, sampled at their normal CPU entry points."""
from pathlib import Path
import sys
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"examples"))


def test_vibration_accelerometer():
    """Target from the design brief; front-end data from TI OPA140, SBOS498,
    https://www.ti.com/lit/ds/symlink/opa140.pdf ."""
    pytest.importorskip("scipy")
    pytest.importorskip("electronsim")
    import design_accelerometer as acc
    length,nominal,samples = acc.design(device="cpu",draws=8)
    assert nominal["passes"] and all(row["passes"] for row in samples)
    x,f,mass = acc.mechanics(length,acc.WIDTH,acc.WIDTH,"cpu")
    k = 4*169e9*acc.T*(acc.WIDTH/length)**3
    beam_mass = 4*2329*acc.T*acc.WIDTH*length
    assert x == pytest.approx((mass+beam_mass/2)*acc.G0/k,rel=.001)
    assert f == pytest.approx(np.sqrt(k/(mass+13*beam_mass/35))/(2*np.pi),rel=.002)


def test_compensated_pressure_between_trim_points():
    pytest.importorskip("electronsim")
    import design_pressure_bridge as pressure
    trim = pressure.calibration("cpu")
    for t,p,error in [(-35.,92000.,-1.),(57.,12000.,1.),(118.,64000.,1.)]:
        reading = pressure.indicated(p,t,error,trim,"cpu")
        assert abs(reading-p)<.01*pressure.FULL_SCALE


def test_gyro_budget():
    """Sensonor (2019), STIM210 datasheet TS1545 rev. 19, performance table."""
    from spacecraft_gyro_budget import budget
    estimate,rows = budget(device="cpu")
    assert estimate == pytest.approx(rows[0][0],rel=.06)
    assert rows[0][0]>rows[0][1] and rows[1][0]<rows[1][1]
