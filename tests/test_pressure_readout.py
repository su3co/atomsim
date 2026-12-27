"""Zhang et al. (2018), Design, Fabrication, and Implementation of an Array-Type
MEMS Piezoresistive Intelligent Pressure Sensor System, doi:10.3390/mi9030104.
Finite-area stress weighting (Eq. 6), Hooge noise (Eq. 10), measured 20 °C slopes (Fig. 16).
"""
import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"examples"))
import pressure_readout as sensor


def test_finite_gauge_bridge_plate_theory():
    pytest.importorskip("electronsim")
    rows = sensor.pressure_figures(device="cpu")
    _,value,ref,_ = rows[0]
    assert value == pytest.approx(ref,rel=.05)
    a,t,d = sensor.SIDE,sensor.H,sensor.DEPTH
    # The finite-area solution tends to the independent 0.308 edge formula.
    point = sensor.finite_gauge_reference(a,t,d,a/10000,a/10000,None)
    assert point == pytest.approx(sensor.plate_reference(a,t,d),rel=.01)
    assert rows[-1][1] < rows[-5][1]
    assert [r[2] for r in sensor.published()] == [4.8,1.9]


def test_stop_capacitance_and_pressure_nonlinearity():
    pytest.importorskip("electronsim")
    c0,v0,_ = sensor.capacitive(0.,device="cpu")
    c,v,w = sensor.capacitive(2500.,device="cpu")
    assert w == pytest.approx(.25e-6,rel=1e-6)
    assert c0 < c < sensor.EPS*sensor.SIDE**2*3.9/(.1e-6)
    assert v/v0 == pytest.approx(c/c0,rel=1e-4)
    assert np.isfinite(sensor.finite_pressure("cpu"))


def test_deposited_nitride_pressure_bridge():
    """Ni et al., Monolithic Composite Sensor (2013), doi:10.3390/s130101085, Fig. 5(a)."""
    pytest.importorskip("electronsim")
    from measured_pressure_bridge import sensitivity
    prediction = sensitivity(device="cpu")
    assert prediction == pytest.approx(49., rel=.20)
    assert sensitivity(stress=0., device="cpu") > prediction


def test_measured_shear_coefficient():
    """J. Richter (2008), Piezoresistivity in Microsystems, abstract and Ch. 5.
    https://backend.orbit.dtu.dk/ws/portalfiles/portal/4982303/jacob_richter.pdf
    """
    row, = sensor.am.validate(device="cpu",case="doped-bridge",verbose=False)
    assert row["reference"] == pytest.approx(118e-11,abs=1e-16)
    assert 0 < row["error"] < .10
