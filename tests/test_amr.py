import atomsim as am
import pytest
import numpy as np


def test_flipping_removes_static_bridge_offset():
    es=pytest.importorskip("electronsim")
    strip=dict(size=[770e-6,20e-6,50e-9],ms=8e5,induced_field=600.,r0=1700.,
               delta_r=25.,carrier_density=8.5e28,strips_per_arm=16,hooge=.016)
    bridge=dict(supply=3.,temperature=295.,noise_frequency=1.,mismatch=[.002,0,0,0])
    r=am.amr(strip,bridge,[[0,1e-5,0],[-.02,0,0],[0,1e-5,0]],device="cpu")
    arms=np.array(r.arms)[[0,2]]
    tr=es.Circuit(am.circuits.amr_netlist(arms,3.)).tran(2e-6,.002)
    raw=np.interp([.00125,.00175],tr.time,tr["v(out)"])
    np.testing.assert_allclose(raw,-100*r.bridge_voltage[[0,2]],rtol=1e-5)
    assert abs(raw.mean())>abs(np.diff(raw)[0])
