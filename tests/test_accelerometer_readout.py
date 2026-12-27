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
