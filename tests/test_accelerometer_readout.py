"""Li et al. (2024), A Micromachined Silicon-on-Glass Accelerometer with an
Optimized Comb Finger Gap Arrangement, doi:10.3390/mi15091173, Eqs. 1–10 and Table 4.
"""
import sys
from pathlib import Path
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"examples"))
import accelerometer_readout as acc


def test_carrier_sensitivity_resonance_and_noise():
    pytest.importorskip("electronsim")
    rom = acc.structure(device="cpu")
    rows = acc.figures(rom)
    for _,value,ref,_ in rows[:3]:
        assert value == pytest.approx(ref,rel=.02)
    assert abs(acc.demodulate(rom,1)-acc.demodulate(rom,0)) == pytest.approx(rows[0][1],rel=.02)
    values = {name:value for name,value,_,_ in rows}
    assert values["travel at 4000 g"] == pytest.approx(acc.STOP/acc.U)
    assert values["reaction at 4000 g"] > 0
    assert values["in-plane transverse response"] < 1e-4
    assert values["sensitivity at 323.15 K"] > values["sensitivity at 273.15 K"]


def test_literature_comparison_uses_measured_references():
    frequency,sensitivity = acc.published()
    assert (frequency[2],sensitivity[2]) == (2050.,5.4)
    assert frequency[1]>0 and sensitivity[1]>0


def test_perforated_array_and_etched_sidewalls():
    """Matsui et al., A sub-micron-gap SOI capacitive accelerometer array utilizing
    size effect (2015), Figs. 7–9. https://engineering.purdue.edu/oxidemems/conferences/transducers2015/PDFs/Papers/556_5028.pdf
    Spring profile: Matsui and Tsuchiya (2016), Kyoto report F-15-KT-0094, Fig. 3b.
    """
    import numpy as np
    import measured_accelerometer_array as array

    rect = array.spring_section(np.array([.3, .3]))
    assert rect["iz"] == pytest.approx(5*.3**3*1e-24/12, rel=1e-12, abs=0)
    assert rect["iy"] == pytest.approx(.3*5**3*1e-24/12, rel=1e-12, abs=0)
    depth = np.linspace(0, 1, 4001)
    near, far = (np.interp(depth, np.linspace(0, 1, len(gap)), gap)
                 for gap in (array.NEAR_GAP, array.FAR_GAP))
    gradient = array.EPS*5*25*200*np.trapezoid(16/near**2-15/far**2, depth)
    assert array.capacitance_gradient(True) == pytest.approx(gradient, rel=1e-6)

    frequency, slope = array.figures(device="cpu")
    assert slope == pytest.approx(.99, rel=.2)
    # Single-mode consistency of the separately assembled static and modal studies.
    modal_slope = array.G*array.capacitance_gradient(True)*1e15/(2*np.pi*frequency*1000)**2
    assert slope == pytest.approx(modal_slope, rel=.01)
    etched_frequency, etched_slope = array.figures(profiled_spring=True, device="cpu")
    assert etched_frequency < frequency
    assert etched_slope > slope
    filled_frequency, _ = array.figures(perforated=False, device="cpu")
    assert filled_frequency < frequency


def test_array_vented_gas_against_uniform_strip_solution():
    """Bao and Yang, Squeeze film air damping in MEMS (2007), linear Reynolds strip."""
    import numpy as np
    import measured_accelerometer_array as array

    gap = .6e-6
    height = array.HEIGHT*array.UM
    w = 2*np.pi*60e3
    q = np.sqrt(1j*w*12*1.81e-5/(101325*gap**2))
    sealed = 101325*25e-6*height/gap
    for closed_bottom in (False, True):
        u = q*height if closed_bottom else q*height/2
        analytic = sealed*(1-np.tanh(u)/u)
        simulated = array.gas_stiffness([.6, .6], 60e3, closed_bottom=closed_bottom)
        assert simulated.real == pytest.approx(analytic.real, rel=.002)
        assert simulated.imag == pytest.approx(analytic.imag, rel=.002)
