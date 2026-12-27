import numpy as np
import pytest
import atomsim as am


def cube(law):
    model = am.Model(cell=1)
    model.add(am.Box([-.5]*3, [.5]*3), am.Material("sample", magnetic=law))
    return model


def test_constitutive_tensor_and_bias():
    mu = np.array([[5.,1.,0.],[1.,3.,0.],[0.,0.,4.]])
    br = np.array([0.,0.,1e-6])
    field = np.array([2.,1.,0.])
    model = cube(dict(permeability=mu.tolist(), remanence=br.tolist()))
    r = am.magnetostatic(model, applied=field, device="cpu")
    mu0 = 4*np.pi*1e-7
    expected = np.linalg.solve((mu+2*np.eye(3))/3,field-br/(3*mu0))
    np.testing.assert_allclose(r.H.squeeze(),expected,rtol=1e-10)
    np.testing.assert_allclose(r.B.squeeze(),mu0*mu@expected+br,rtol=1e-10)


def test_winding_flux_derivative_and_energy():
    model = cube(dict(curve={"type":"tanh","ms":2.,"h_scale":1.}))
    w = dict(paths=[am.magnetics.circle([0,0,0],2)], wire_radius=.02, turns=8)
    def evaluate(i):
        return am.magnetostatic(model,windings=[dict(w,current=i)],device="cpu")
    r, lo, hi = [evaluate(i) for i in [1.,.9999,1.0001]]
    assert r.incremental_inductance[0][0] == pytest.approx((hi.flux_linkage[0]-lo.flux_linkage[0])/.0002)
    assert r.flux_linkage[0] == pytest.approx((hi.coenergy-lo.coenergy)/.0002)
    assert r.energy+r.coenergy == pytest.approx(r.flux_linkage[0])
    assert r.inductance[0][0] > r.incremental_inductance[0][0]


def test_tabulated_saturation_and_air():
    model = cube(dict(curve={"type":"table","bh":[[0,0],[1,2e-5]]}))
    r = am.magnetostatic(model,applied=[0,0,100],device="cpu")
    assert r.M.squeeze()[2] == pytest.approx(2e-5/(4*np.pi*1e-7)-1)
    empty = {"grid":{k:[-.01,.01] for k in "xyz"},"bodies":[]}
    for paths in [am.magnetics.solenoid([0,0,0],1,1,4),am.magnetics.toroid([0,0,0],1,2,.2,8)]:
        r = am.magnetostatic(empty,windings=[dict(paths=paths,wire_radius=.001,current=1)],device="cpu")
        assert r.energy == pytest.approx(r.inductance[0][0]/2)


def test_closed_core_and_reciprocal_ports_on_rectilinear_grid():
    # University Physics II, Ling et al., section 12.6, Eq. 12.27,
    # https://openstax.org/books/university-physics-volume-2/pages/12-6-solenoids-and-toroids
    x = np.linspace(-5, 5, 41).tolist()
    model = dict(grid=dict(x=x, y=x, z=[-.5, -.15, .5]),
                 materials={"ring": {"magnetic": {"permeability": 100000.}}},
                 bodies=[dict(am.Cylinder([0, 0], 4.5, [-.5, .5], inner_radius=3), material="ring")])
    w = dict(paths=am.magnetics.toroid([0, 0, 0], 2.95, 4.55, 1.1, 80), wire_radius=.025, current=.5)
    args = dict(applied=[0, 0, 0], windings=[w], device="cpu")
    result = am.magnetostatic(model, **args)
    air = am.magnetostatic(dict(grid={a: [-5, 5] for a in "xyz"}, bodies=[]), **args)
    exact = 2e-7*80**2*99999*np.log(1.5)
    assert result.inductance[0][0]-air.inductance[0][0] == pytest.approx(exact, rel=.02)
    assert result.flux_linkage[0] == pytest.approx(.5*result.inductance[0][0], rel=1e-7)
    assert result.coenergy == pytest.approx(.25*result.flux_linkage[0], rel=1e-7)
