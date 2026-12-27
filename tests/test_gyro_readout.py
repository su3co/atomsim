"""Gyroscope physics gates and the overlapping white-rate Allan estimator."""
import sys
from pathlib import Path

import numpy as np
import pytest

import atomsim as am

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"examples"))
import gyroscope_readout as gyro


def test_structural_quadrature_and_perfect_rate():
    pytest.importorskip("electronsim")
    ideal = gyro.structure(False,device="cpu")[1]
    s = gyro.characterize(ideal)
    scale,thermal = gyro.perfect_reference(ideal,s["frequency"])
    assert abs(s["scale"]) == pytest.approx(scale,rel=0.02)
    assert s["mechanical"] == pytest.approx(thermal,rel=0.02)
    flawed = gyro.structure(True,device="cpu")[1]
    a = gyro.characterize(flawed)
    assert abs(flawed.planar["stiffness"][1][0])>1
    assert a["quadrature"] == pytest.approx(a["quadrature_reference"],rel=0.05)
    tune = gyro.matching(ideal)
    matched = gyro.characterize(ideal,tune=tune)
    assert abs(matched["scale"])>abs(s["scale"])
    assert gyro.bandwidth(ideal,matched["frequency"],tune)<gyro.bandwidth(ideal,s["frequency"],0)


def test_white_rate_allan_slope_and_level():
    # IEEE Std 952-2020, Annex C, doi:10.1109/IEEESTD.2021.9353434.
    # For a one-sided white-rate spectrum the level is
    # sigma_A(tau) = ASD / sqrt(2 tau). With independent samples of
    # variance 1 the expectation of Allan variance at m is exactly 1/m.
    rng = np.random.default_rng(73)
    y = rng.normal(size=262144)
    factors = 2**np.arange(9)
    tau,a,n = am.inertial.allan_deviation(y,64.,factors)
    assert abs(np.polyfit(np.log(tau),np.log(a),1)[0]+0.5)<0.012
    for m,av,count in zip(factors,a*a,n):
        h = np.repeat([-1.,1.],m)/m
        cov = np.correlate(h,h,"full")[2*m-1:]
        # Gaussian Cov(D_i^2,D_j^2)=2 Cov(D_i,D_j)^2, with 1/2 in AVAR.
        variance = (count*cov[0]**2+2*np.dot(count-np.arange(1,len(cov)),cov[1:]**2))/(2*count**2)
        assert abs(av-1/m)<3.3*np.sqrt(variance)


def test_allan_reference_implementation():
    ref = pytest.importorskip("allantools")
    y = np.random.default_rng(73).normal(size=65536)
    tau,a,n = am.inertial.allan_deviation(y,64.,2**np.arange(9))
    t,b,_,nn = ref.oadev(y,rate=64.,data_type="freq",taus=tau)
    np.testing.assert_allclose([t,b],[tau,a],rtol=1e-10)
    np.testing.assert_equal(nn,n)


def test_published_device_noise_and_sensitivity():
    # S. E. Alper, Y. Temiz and T. Akin (2008), A Compact Angular Rate Sensor
    # System Using a Fully Decoupled Silicon-on-Glass MEMS Gyroscope, Table II
    # and Sec. IV. https://users.metu.edu.tr/tayfuna/papers/akin_j23_jmems_gyro_sog.pdf
    es = pytest.importorskip("electronsim")
    if not hasattr(es.Circuit,"transient_noise"):
        pytest.skip("needs electronsim with transient_noise")
    raw,system,record,mech,electronic = gyro.published()
    assert 0 < mech < electronic
    assert abs(raw/224.-1)<0.1
    assert all(np.isfinite(v) and v>0 for v in (system,record["arw"],record["instability"]))


def test_birdbath_pair_and_angular_gain():
    """Woo et al. (2014), Whole-angle-mode micromachined fused-silica birdbath
    resonator gyroscope, https://engineering.purdue.edu/oxidemems/conferences/mems2014/PDFs/Papers/006_0714.pdf .
    """
    from measured_birdbath_gyroscope import electrode_angle, solve
    frequency, gain = solve(device="cpu")
    assert frequency == pytest.approx((10.454+10.464)/2, rel=.05)
    assert gain == pytest.approx(.27, rel=.20)
    for angle in (-.7, .3):
        assert electrode_angle(angle) == pytest.approx(angle, abs=1e-8)


def test_shell_frequency_split_and_circuit():
    """Ring and hemisphere references: Wei et al. (2019), doi:10.3390/s19071690.
    Turntable reference: Woo et al. (2014), MEMS 2014, pp. 20–23 (source URL in test above).
    """
    from measured_birdbath_gyroscope import shell, pickup
    plus = shell(thickness_error=.001,device="cpu")
    minus = shell(thickness_error=-.001,device="cpu")
    assert np.allclose(plus["frequencies"],minus["frequencies"][::-1])
    assert plus["angular_gain"] < 0
    pytest.importorskip("electronsim")
    angle,signal = pickup(.18,plus["frequency"])
    assert angle == pytest.approx(.18,abs=1e-8) and signal>0
