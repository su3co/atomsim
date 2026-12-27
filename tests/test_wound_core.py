import numpy as np
import pytest
import atomsim as am


def ring_and_winding():
    ring = dict(inner_radius=.008,outer_radius=.01,height=.001,sectors=4)
    w = dict(paths=am.magnetics.toroid([0,0,0],.007,.011,.002,16),wire_radius=50e-6)
    return ring,w


def test_rl_step_and_flux_driven_saturation():
    ring,w = ring_and_winding()
    model=am.wound_ring(ring,[w],device="cpu").core_rom
    f = np.asarray(model["coupling"])[:,0]
    # Symmetrically excited sectors carry the same circulating M.
    np.testing.assert_allclose(f,f[0],rtol=2e-13)
    gamma=4e-7*np.pi*np.dot(f,model["volumes"])
    la=model["air_inductance"][0][0]
    inductance=la+gamma*9*f[0]
    time=np.linspace(0,3*inductance,501)
    params=dict(time=time.tolist(),signals=[[1.]]*len(time),resistance=[1.],law=dict(permeability=10.))
    r=am.wound_ring(ring,[w],drive=params,device="cpu")
    np.testing.assert_allclose(r.currents[:,0],1-np.exp(-time/inductance),atol=.0012)

    # Hand integration: prescribed sine voltage integrates to flux linkage.
    # Independent inverse differential J-A solution in the effective field
    # coordinate. No fitted amplitude or winding constant.
    scipy=pytest.importorskip("scipy.integrate")
    fit=dict(ms=2e5,a=20.,k=8.,alpha=1e-5,c=.2)
    time=np.linspace(0,1e-3,1001)
    voltage=.05*np.sin(2*np.pi*1000*time)
    params.update(time=time.tolist(),signals=voltage[:,None].tolist(),resistance=[0.],law=fit)
    r=am.wound_ring(ring,[w],drive=params,device="cpu")
    q=fit["alpha"]-f[0]*gamma/la
    def derivative(t,y):
        he,irr=y
        x=he/fit["a"]
        if abs(x)<1e-3:
            an=fit["ms"]*x*(1/3-x*x/45)
            slope=fit["ms"]/fit["a"]*(1/3-x*x/15)
        else:
            an=fit["ms"]*(1/np.tanh(x)-1/x)
            slope=fit["ms"]/fit["a"]*(1/x**2-(1/np.sinh(min(abs(x),300)))**2)
        voltage=.05*np.sin(2*np.pi*1000*t)
        pin=max(0.,(an-irr)*np.sign(f[0]*voltage)/fit["k"])
        dhe=f[0]*voltage/la/(1-q*(fit["c"]*slope+(1-fit["c"])*pin))
        return [dhe,pin*dhe]
    he,irr=scipy.solve_ivp(derivative,[0,time[-1]],[0.,0.],t_eval=time,rtol=1e-8,atol=1e-7).y
    x=he[1:]/fit["a"]
    m=fit["c"]*fit["ms"]*(1/np.tanh(x)-1/x)+(1-fit["c"])*irr[1:]
    peak=np.max(np.abs((he[1:]-fit["alpha"]*m)/f[0]))
    assert peak == pytest.approx(np.max(np.abs(r.currents[:,0])),rel=.005)


def test_direct_and_inverse_local_history():
    law=dict(ms=1e5,a=5.,k=4.,alpha=0.,c=.2)
    h=np.sin(np.linspace(0,5*np.pi,701))*15
    r=am.magnetic_history(law,h,device="cpu")
    inverse=am.magnetic_history(law,r.B,flux_driven=True,device="cpu")
    np.testing.assert_allclose(inverse.H,h,atol=.002)


def test_field_matrix_in_electronsim():
    es=pytest.importorskip("electronsim")
    model=am.Model(cell=.001)
    model.add(am.Box([-.0005]*3,[.0005]*3),am.Material("core",magnetic={"permeability":10.}))
    paths=[dict(paths=[am.magnetics.circle([0,0,z],.001)],wire_radius=30e-6,turns=n)
           for z,n in [(0,10),(.0002,5)]]
    r=am.magnetostatic(model,windings=paths,device="cpu")
    net=am.circuits.magnetic_netlist(r,{"permeability":10.})
    inductance=np.asarray(r.inductance)
    tau=inductance[0,0]
    ckt=es.Circuit(net+f"\nV1 in 0 pulse(0 1 0 {tau/1000} {tau/1000} 1 2)\nR1 in p 1\nX1 p 0 out 0 0 0 0 wound_core\nR2 out 0 1e9\n")
    tr=ckt.tran(tau/100,4*tau,uic=True)
    assert -np.interp(tau,tr.time,tr["i(v1)"]) == pytest.approx(1-np.exp(-1),abs=.002)
    valid=(tr.time>tau/10)&(tr.time<tau)
    np.testing.assert_allclose(tr["v(out)"][valid]/tr["v(p)"][valid],inductance[1,0]/tau,rtol=1e-4)


def test_memory_circuit_matches_ring_trace():
    es=pytest.importorskip("electronsim")
    ring,w=ring_and_winding()
    rom=am.wound_ring(ring,[w],device="cpu")
    law=dict(ms=2e5,a=20.,k=8.,alpha=1e-5,c=.2)
    net=am.circuits.magnetic_netlist(rom,law)
    circuit=es.Circuit(net+"\nVdrive in 0 sin(0 .05 1000)\nR1 in p .1\nX1 p 0 0 0 0 wound_core\n")
    tr=circuit.tran(.5e-6,.002,uic=True)
    assert tr.time[-1] == pytest.approx(.002)
    t=np.linspace(0,.002,4001)
    v=.05*np.sin(2*np.pi*1000*t)
    result=am.wound_ring(ring,[w],drive=dict(law=law,time=t.tolist(),signals=v[:,None].tolist(),resistance=[.1]),device="cpu")
    err=np.max(np.abs(result.currents[:,0]+np.interp(t,tr.time,tr["i(vdrive)"])))
    assert err < .02*np.max(np.abs(result.currents[:,0]))


# Zhang, Zhang & Li (2023), Materials 16, 2850, Table 1. The numerical
# reference below integrates the classical equations independently of Rust.
FOLDED = dict(ms=8.76e5, a=4.94, k=4.99, c=.17, alpha=2.37e-5)


def independent_branches(law, peak, flux=False):
    """Explicit midpoint integration in He, stopping on the first source crossing."""
    import math
    ms, a, k, c, alpha = (law[key] for key in ("ms", "a", "k", "c", "alpha"))
    mu0 = 4e-7*np.pi
    feedback = alpha - int(flux)
    def an(x):
        x /= a
        return ms*(x*(1/3-x*x/45) if abs(x) < .001 else 1/math.tanh(x)-1/x)
    he = irr = source = 0.
    branches = []
    for target in [peak, -peak]*3 + [peak]:
        target = target/mu0 if flux else target
        sign = np.sign(target-source)
        step = sign*min(a,k)/500
        segment = [(source, irr*(1-c)+c*an(he))]
        while sign*(target-source) > 0:
            pin = max(0., sign*(an(he)-irr)/k)
            middle = max(0., sign*(an(he+step/2)-(irr+step*pin/2))/k)
            irr_next = irr + step*middle
            m = c*an(he+step)+(1-c)*irr_next
            end = he+step-feedback*m
            if sign*(end-target) >= 0:
                f = (target-(he-feedback*segment[-1][1]))/(end-(he-feedback*segment[-1][1]))
                he += f*step
                irr += f*(irr_next-irr)
                segment.append((target, c*an(he)+(1-c)*irr))
                source = target
                break
            he += step
            irr = irr_next
            source += sign*max(0., sign*(end-source))
            segment.append((source,m))
        branches.append(np.asarray(segment))
    s, m = np.concatenate(branches[-2:]).T
    return (s-m, s*mu0) if flux else (s, (s+m)*mu0)


def loop_metrics(h,b):
    def intercept(x,y):
        i = np.flatnonzero(np.diff(np.signbit(x)))
        return np.mean(np.abs(y[i]-x[i]*np.diff(y)[i]/np.diff(x)[i]))
    return np.array([intercept(b,h),intercept(h,b),abs(np.sum((h[1:]+h[:-1])*np.diff(b)/2))])


@pytest.mark.parametrize("law,peak", [(FOLDED,20.5), (dict(FOLDED,a=40.,k=20.),120.)])
@pytest.mark.parametrize("flux", [False,True])
def test_first_crossing_against_independent_march(law,peak,flux):
    peak = .85 if flux else peak
    h,b = independent_branches(law,peak,flux)
    reference = loop_metrics(h,b)
    for n in (500,2000):
        phase = np.arange(4*n+1)/n
        values = peak*np.sin(2*np.pi*phase)
        result = am.magnetic_history(law,values,flux_driven=flux,resolve_jumps=True,device="cpu")
        i = result.path_indices[-n-1]
        np.testing.assert_allclose(loop_metrics(result.path_H[i:],result.path_B[i:]),reference,rtol=.005)
        np.testing.assert_allclose(result.path_H[result.path_indices],result.H,atol=1e-7)
        np.testing.assert_allclose(result.path_B[result.path_indices],result.B,atol=1e-11)
        if not flux:
            inv=am.magnetic_history(law,result.B,flux_driven=True,device="cpu")
            np.testing.assert_allclose(inv.H,values,atol=.003*law["a"])


def test_folded_winding_and_its_subcircuit():
    es=pytest.importorskip("electronsim")
    ring,w=ring_and_winding()
    rom=am.wound_ring(ring,[w],device="cpu")
    coupling=rom.core_rom["coupling"][0][0]
    n=4000
    time=np.arange(4*n+1)/n
    current=20.5*np.sin(2*np.pi*time)/coupling
    drive=dict(law=FOLDED,signals=current[:,None].tolist(),time=time.tolist(),resistance=[None])
    wound=am.wound_ring(ring,[w],drive=drive,device="cpu")
    local=am.magnetic_history(FOLDED,coupling*current,resolve_jumps=True,device="cpu")
    np.testing.assert_allclose(wound.magnetization[:,0],local.M,atol=1.)
    idx=local.path_indices[-n-1]
    reference=loop_metrics(local.path_H[idx:],local.path_B[idx:])
    for tau in [1e-6,2e-7]:
        deck=am.circuits.magnetic_netlist(rom,FOLDED,branch_time=tau)
        deck+=f"\nItest 0 p sin(0 {20.5/coupling:.16g} 1)\nXc p 0 0 0 0 wound_core\nRdc p 0 1e15\n"
        tr=es.Circuit(deck).tran(1/n,4.,uic=True)
        assert tr.time[-1]==pytest.approx(4.)
        last=tr.time>=3.
        h=20.5*np.sin(2*np.pi*tr.time[last])
        m=FOLDED["ms"]*tr["v(xc.m0)"][last]
        np.testing.assert_allclose(loop_metrics(h,(h+m)*4e-7*np.pi),reference,rtol=.005)

    # Prescribing a voltage fixes the integral of linkage. Feed the host
    # backward difference the exact interval-mean cosine voltage.
    gamma=4e-7*np.pi*coupling*sum(rom.core_rom["volumes"])
    peak_linkage=.85/(4e-7*np.pi)*gamma
    t=np.arange(3*n+1)/n
    voltage=np.r_[0.,peak_linkage*np.diff(np.sin(2*np.pi*t))*n]
    drive.update(signals=voltage[:,None].tolist(),time=t.tolist(),resistance=[0.])
    wound=am.wound_ring(ring,[w],drive=drive,device="cpu")
    deck=am.circuits.magnetic_netlist(rom,FOLDED,branch_time=2e-7)
    deck+=f"\nVdrive p 0 sin(0 {2*np.pi*peak_linkage} 1 0 0 90)\nXc p 0 0 0 0 wound_core\n"
    tr=es.Circuit(deck).tran(1/n,3.,uic=True)
    assert tr.time[-1]==pytest.approx(3.)
    currents=wound.currents[-n:,0]
    np.testing.assert_allclose(-np.interp(t[-n:],tr.time,tr["i(vdrive)"]),currents,atol=.005*np.max(abs(currents)))


def test_angular_pole_energy_converges_to_continuous_cosine_mode():
    # For M(theta)=cos(theta), charge is A sin(theta) dtheta. The first
    # Fourier coefficient of the Coulomb kernel gives D without sector faces.
    ri,ro,height=.0098,.00989,.003175
    radial,weights=np.polynomial.legendre.leggauss(10)
    radii=ri+(ro-ri)*(radial+1)/2
    u,wu=np.polynomial.legendre.leggauss(96)
    t=(u+1)/2
    angle=np.pi*t**2
    kernel=np.zeros_like(t)
    for r,wr in zip(radii,weights/2):
        for s,ws in zip(radii,weights/2):
            dist=np.sqrt((r-s)**2+4*r*s*np.sin(angle/2)**2)
            kernel+=wr*ws*2/height*(np.arcsinh(height/dist)-height/(np.hypot(height,dist)+dist))
    integral=2*np.sum(wu*np.pi*t*np.cos(angle)*kernel)
    expected=(ro-ri)*height/(4*np.pi*((ro+ri)/2))*integral
    winding=dict(paths=[am.magnetics.rectangle([0,0,0],[.03,0,0],[0,.03,0])],wire_radius=1e-4)
    for n in (32,64):
        ring=dict(inner_radius=ri,outer_radius=ro,height=height,sectors=n)
        rom=am.wound_ring(ring,[winding],device="cpu").core_rom
        m=np.array(rom["tangents"])[:,0]
        factor=m@np.asarray(rom["demag"])@m/(m@m)
        assert factor==pytest.approx(expected,rel=.01)
