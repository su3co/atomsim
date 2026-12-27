"""Thermoelectric transport, detector and scene regressions.

Burns et al. (1993), NIST Monograph 175, doi:10.6028/NIST.MONO.175.
Goupil et al. (2011), Thermodynamics of Thermoelectric Phenomena and
Applications, doi:10.3390/e13081481. Liang et al. (2021), Design and
Fabrication of a Low-Cost Thermopile Infrared Detector, doi:10.3390/mi12091134.
"""
from pathlib import Path
import sys

import numpy as np
import pytest
import atomsim as am

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"examples"))
import thermopile_horizon as ir

L,A = 100e-6,1e-10


def rod(s,second=None):
    a = np.sqrt(A)
    mat = am.Material("a",density=2400.,heat_capacity=700.,conductivity=5e4,thermal_conductivity=3.,seebeck=s)
    m = am.Model(cell=[L/20,a,a])
    m.add(am.Box([0,0,0],[L,a,a]),mat)
    if second is not None:
        m.add(am.Box([L,0,0],[2*L,a,a]),mat.copy(name="b",seebeck=second))
    return m


def face(x):
    return am.where(x=x)


def test_thermocouple_integral_and_reference_table():
    # Local quadratic of ITS-90 reference EMF at 0,20,40 °C, held out at
    # 60 °C. Only the difference of absolute coefficients enters open circuit.
    s0,slope = 1.612e-3/40,(1.612-2*.790)*1e-3/20**2
    m = rod([0.,0.],[s0,slope])
    terms = [am.Terminal("ref",face(0)),am.Terminal("out",face(2*L),floating=True)]
    bcs = [am.FixedTemperature(face(x),temp) for x,temp in [(0,273.15),(L,333.15),(2*L,273.15)]]
    result = am.thermoelectric(m,terms,bcs,device="cpu")
    integral = s0*60+slope*(40**2-20**2)/2
    assert result.terminal_voltage[1] == pytest.approx(integral,rel=1e-9)
    assert result.terminal_voltage[1] == pytest.approx(2.468e-3,rel=.002)
    assert max(abs(result.currents)) < 1e-13


def test_thomson_kelvin_and_energy():
    slope = .4e-6
    m = rod([150e-6,slope])
    terms = [am.Terminal("cold",face(0),.03),am.Terminal("hot",face(L))]
    result = am.thermoelectric(m,terms,[am.FixedTemperature(face(0),300.),am.FixedTemperature(face(L),320.)],device="cpu")
    current = result.currents[0]
    exchange = np.sum(result.thomson_heat)*L*A/len(result.thomson_heat)
    assert exchange == pytest.approx(-current*slope*(320.**2-300.**2)/2,rel=.001)
    # Spatially averaged Pi J agrees with the Kelvin relation at the cell centers.
    temp = result.temperature[:,0,0]
    avg = (temp[:-1]+temp[1:])/2
    estimate = avg*(150e-6+slope*(avg-293.15))*current/A
    np.testing.assert_allclose(result.peltier_flux[:,0,0,0],estimate,rtol=.001)
    assert abs(result.heat_reaction.sum()+result.power)<1e-9*result.power
    assert all(row["passed"] for row in am.validate(device="cpu",case="thermoelectric-leg",verbose=False))


def test_peltier_heat_at_a_material_junction():
    # Isothermal series legs. Reversing voltage cancels the even Joule term.
    # A heat sink at the junction supplies I*(Pi_right-Pi_left).
    m = rod([125e-6,0.],[-75e-6,0.])
    def solve(voltage):
        return am.thermoelectric(m,[am.Terminal("a",face(0),voltage),am.Terminal("b",face(2*L))],
                                 [am.FixedTemperature(am.Region(),300.)],initial=300.,device="cpu")
    pos,neg = solve(.01),solve(-.01)
    mid = pos.node_index([L,0,0])[0]
    odd = (pos.heat_reaction[mid]-neg.heat_reaction[mid]).sum()/2
    assert odd == pytest.approx(pos.currents[0]*300.*(-200e-6),rel=1e-10)


def test_transient_storage_and_floating_histories():
    m = rod([75e-6,0])
    terms = [am.Terminal("cold",face(0),.015),am.Terminal("hot",face(L))]
    dt = 1e-6
    r = am.thermoelectric(m,terms,[],initial=300.,dt=dt,steps=4,device="cpu")
    stored = 2400.*700*A*np.trapezoid(r.temperature[:,0,0]-300.,r.x)
    supplied = dt*np.sum(r.voltage_history*r.current_history)
    assert stored == pytest.approx(supplied,rel=3e-8)
    np.testing.assert_allclose(r.time,dt*np.arange(1,5))
    assert np.ptp(r.temperature)>0.01


def test_radial_thermopile_and_crossing():
    pytest.importorskip("electronsim")
    vacuum,air = [ir.membrane(p,device="cpu") for p in (0.,101325.)]
    assert vacuum["responsivity"]>air["responsivity"] and vacuum["tau"]>air["tau"]
    assert air["johnson"] == pytest.approx(np.sqrt(4*ir.KB*ir.T0*air["resistance"]),rel=1e-8)
    assert [r[2] for r in ir.published(air)][:3] == [34.2,26.9,1.02e8]
    _,v,noisy,slow,_ = ir.crossing(air,2.)
    assert v[-1]>0 and np.std(v-noisy)>0
    assert 0<slow<ir.crossing(air,30.)[3]


def test_foote_vacuum_pixel():
    """Foote, Jones & Caillat, 2000, Micromachined thermoelectric sensors,
    Fig. 4 and Table 1, https://patents.google.com/patent/US6046398A/en .
    """
    from measured_thermopile_strip import detector, detectivity, stack_absorption
    hot, optical = detector(device="cpu")
    assert hot == pytest.approx(2230, rel=.20)
    assert optical == pytest.approx(1100, rel=.20)
    # A resistive sheet at Z0/2 absorbs half the normally incident power.
    alpha, emission = stack_absorption(376.730313/2, 300., gray=True)
    assert alpha == pytest.approx(.5)
    assert 0 < emission <= 2
    pytest.importorskip("electronsim")
    assert detectivity(optical) == pytest.approx(1.4e9, rel=.20)


def test_distributed_strip_heat_balance_and_absorber():
    """Foote, Jones & Caillat (2000), US6046398A, Table 1, absorptivity 0.5."""
    from measured_thermopile_strip import detector, stack_absorption
    heated, optical = detector(device="cpu")
    reference = detector(fin="distributed",device="cpu")
    assert heated == pytest.approx(reference[0],rel=.015)
    assert optical == pytest.approx(reference[1],rel=.001)
    assert stack_absorption(180.,300.)[0] == pytest.approx(.5,rel=.15)


def test_limb_cone_and_spectral_response():
    """Jalink, Davis & Dodgen (1972), NASA TN D-6616, Fig. 5.
    Cataldo & Wollack (2020), NASA/TM-20205007162, Table 1.
    """
    import four_detector_horizon as horizon
    row, = am.validate(device="cpu", case="limb-radiance", verbose=False)
    assert row["passed"]
    angles = np.array([[0., np.pi]])
    flux = am.optics.limb_radiance(6371., 600., angles, .01, [0., 70.], [5., 0.])
    np.testing.assert_allclose(flux, [[5., 0.]])
    apparent = horizon.fixed_head([400., 590., 600., 610., 800.])
    assert np.isnan(apparent[[0, 4]]).all()
    assert apparent[1] < .25 < apparent[3]
    assert apparent[2] == pytest.approx(.25)
    with pytest.raises(RuntimeError, match="increasing heights"):
        am.optics.limb_radiance(6371., 600., angles, .01, [70., 0.], [0., 5.])
    absorptance = horizon.film(np.array([14., 15., 16.25]))
    assert np.all((absorptance > 0) & (absorptance < 1))
    assert np.ptp(absorptance) > .01


def test_four_channel_attitude_and_detector_averaging():
    """One-axis signal geometry of the MAI-SES IR Earth sensor, product sheet.
    https://satcatalog.s3.amazonaws.com/components/25/SatCatalog_-_Adcole_Maryland_Aerospace_-_AI-SES_IR_Earth_Sensor_-_Datasheet.pdf
    """
    pytest.importorskip("electronsim")
    import four_detector_horizon as horizon
    detector = ir.membrane(1000., device="cpu")
    efficiency = horizon.band_efficiency()
    references = [horizon.observe(600., s, detector, efficiency) for s in ("standard", "summer", "winter")]
    standard, summer, winter = references
    earth, space, left, right = standard["voltages"]
    assert earth > left > right > space
    assert abs(standard["bias"]) < 1e-6
    assert summer["bias"] < 0 < winter["bias"]
    assert all(row["rejected"] == 0 for row in references)
    longer = horizon.observe(600., "standard", detector, efficiency, seconds=4.)
    assert longer["sd"] == pytest.approx(standard["sd"]/2, rel=.05)
