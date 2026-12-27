import numpy as np
import pytest
import atomsim as am


def test_loaded_search_coil_against_ac_circuit():
    es=pytest.importorskip("electronsim")
    coil=dict(area=1.,resistance=200.,inductance=.5,capacitance=1e-9,load=2000.,
              temperature=295.,voltage_noise=1e-9,current_noise=0.)
    r=am.search_coil(coil,[300.],device="cpu")
    ckt=es.Circuit("V1 p 0 ac 1\nR1 p a 200\nL1 a b .5\nR2 b 0 2000\nC1 b 0 1n")
    v=ckt.ac("lin",1,300.,300.)["v(b)"][0]
    re,im=r.transfer[0]
    assert re+1j*im == pytest.approx(2j*np.pi*300*v)


def test_head_projects_axes_and_clips_at_converter_rails():
    strip=dict(size=[770e-6,20e-6,50e-9],ms=8e5,induced_field=600.,r0=1700.,
               delta_r=25.,carrier_density=8.5e28,strips_per_arm=16,hooge=.016)
    bridge=dict(supply=5.,temperature=293.15,noise_frequency=1.)
    head=dict(sensitive_axes=[[0,0,-1],[1,0,0],[0,1,0]],easy_axes=[[1,0,0],[0,1,0],[0,0,1]],
              gains=[1000.]*3,gain_tc=[0.]*3,offsets=[0.,0.,3.],offset_tc=[0.]*3,
              adc_span=4.,bits=16,sample_rate=100.,adc_rms=0.,input_noise=0.)
    r=am.magnetic_head(strip,bridge,head,[[0,0,1e-5]],device="cpu")
    assert r.sample_voltage[0][0] == pytest.approx(-1e-5*r.scale[0],abs=4/65536)
    assert abs(r.sample_voltage[0][1])<=2/65536
    assert r.codes[0][2]==65535


def test_uniaxial_reduction_matches_static_cell_flux():
    model=am.Model(cell=.001)
    law=dict(permeability=100.)
    model.add(am.Box([-.0005]*3,[.0005]*3),am.Material("core",magnetic=law))
    w=dict(paths=[am.magnetics.circle([0,0,0],.002)],wire_radius=.0001,turns=5)
    static=am.magnetostatic(model,windings=[dict(w,current=.001)],applied=[0,0,2],device="cpu")
    dynamic=am.wound_core(model,[w],[0,0,1],drive=dict(law=law,time=[0.,1.],
        signals=[[0.],[.001]],resistance=[None],external=[[0,0,0],[0,0,2]]),device="cpu")
    np.testing.assert_allclose(dynamic.flux_linkage[-1],static.flux_linkage,rtol=1e-8)
