"""A four-implant diaphragm bridge and a dielectric-insulated touch capacitor."""
from functools import lru_cache

import numpy as np
from numpy.polynomial import Legendre

import atomsim as am
from _common import device, table
from gyroscope import lines

U, SIDE, H, DEPTH = 1e-6, 400e-6, 2e-6, .12e-6
L, W, N, RHO = 4e-6, 2e-6, 1e18, 4e-4
E, NU, PI44 = 170e9,.28,138.1e-11
KB, EPS = 1.380649e-23,8.8541878128e-12
GAIN, VS, ALPHA = 10.,1.,4e-6


def edges(a):
    return [am.Fixed(am.where(**{axis:pos})) for axis in ("x","y") for pos in (0.,a)]


def diaphragm(device="cpu",p=10.):
    # Current flows along [110] (x) in all four separate implanted strips.
    # Opposite rims have equal sign. The ordering connects them diagonally.
    mid, rim = SIDE/2,3*U
    locations = [(rim,mid),(mid,rim),(mid,SIDE-rim),(SIDE-rim,mid)]
    mat = am.Material("plate",young=E,poisson=NU,density=2329.)
    tensor = am.materials.library("p_si_110")["piezoresistive"]
    implanted = mat.copy(name="implant",conductivity=1/RHO,piezoresistive=tensor)
    m = am.Model(cell=SIDE/30)
    m.add(am.Box([0,0,0],[SIDE,SIDE,H]),mat)
    terminals, xs, ys = [], [0,SIDE], [0,SIDE]
    for i,(x,y) in enumerate(locations):
        x0,x1,y0,y1 = x-L/2,x+L/2,y-W/2,y+W/2
        m.add(am.Box([x0,y0,H-DEPTH],[x1,y1,H]),implanted)
        for j,xx in enumerate([x0,x1]):
            terminals.append(am.Terminal(f"r{i}_{j}",am.where(x=xx,y=(y0,y1),z=(H-DEPTH,H)),1.-j))
        xs.extend([x0,x,x1])
        ys.extend([y0,y1])
    m.set_grid(lines(xs,SIDE/45),lines(ys,SIDE/45),[0,DEPTH,H/2,H-DEPTH,H])
    r = am.piezoresistive(m,edges(SIDE),[am.Pressure(am.where(z=H),"z+",p)],terminals,device=device)
    unloaded = 1/np.abs(r.currents_unloaded[::2])
    return unloaded,(r.currents_unloaded[::2]/r.currents[::2]-1)/p


def bridge(r0,piezo,pressure,temp=300.,mismatch=0.):
    import electronsim as es
    # Uniform TCR cancels under voltage excitation. The first arm additionally
    # has a stated differential TCR of 20 ppm/K in the mismatched example.
    r = r0*(1+.001*(temp-300))*(1+pressure*piezo*am.materials.p_silicon_factor(N,temp))
    r[0] *= 1+mismatch*(1+.02*(temp-300))
    net = am.circuits.pressure_bridge_netlist(r,VS,GAIN,temp)
    return es.Circuit(net)


def plate_reference(a,t,depth,temp=300.):
    # Clamped square, midpoint of the edge, implant centroid below top face.
    stress = .308*(a/t)**2*(1-NU)*(1-depth/t)
    return PI44*am.materials.p_silicon_factor(N,temp)*stress/2


@lru_cache
def clamped_plate_polynomial(order):
    """Uniform load on [-1,1]². Integrate the clamped Kirchhoff energy exactly."""
    shape = Legendre([1])-Legendre.basis(1)**2
    basis = [shape**2*Legendre.basis(2*i) for i in range(order)]
    q,weights = np.polynomial.legendre.leggauss(2*order+5)
    def gram(d,e):
        left = np.array([p.deriv(d)(q) for p in basis])
        right = np.array([p.deriv(e)(q) for p in basis])
        return (left*weights)@right.T
    # For clamped fields integration by parts converts both mixed terms
    # to the integral of w_xy*v_xy, independent of Poisson ratio.
    mass,bend,slope = gram(0,0),gram(2,2),gram(1,1)
    stiffness = np.kron(bend,mass)+np.kron(mass,bend)+2*np.kron(slope,slope)
    force = np.array([p(q)@weights for p in basis])
    return basis,np.linalg.solve(stiffness,np.kron(force,force)).reshape(order,order)


def finite_gauge_reference(a,t,depth,length,width,rim,temp=300.,order=6):
    # Average the two principal-stress differences over radial and tangential
    # resistors. The rectangular averages of each polynomial are analytic.
    basis,coeff = clamped_plate_polynomial(order)
    def mean(d,center,extent):
        lo,hi = 2*(center+np.array([-.5,.5])*extent)/a-1
        prim = [p.deriv(d).integ() for p in basis]
        return np.array([(p(hi)-p(lo))/(hi-lo) for p in prim])
    def difference(radial,tangent):
        center = radial/2 if rim is None else rim
        return (mean(2,center,radial)@coeff@mean(0,a/2,tangent)
               -mean(0,center,radial)@coeff@mean(2,a/2,tangent))
    curvature = (difference(length,width)+difference(width,length))/2
    # E z/(1+nu) * curvature, with w = p*(a/2)^4/D times the polynomial.
    return PI44*am.materials.p_silicon_factor(N,temp)/2*6*(1-NU)*(1-depth/t)*(a/(2*t))**2*curvature


def pressure_figures(device="cpu"):
    r0,piezo = diaphragm(device)
    def output(p,t=300.,m=0.):
        return bridge(r0,piezo,p,t,m).op()["v(out)"]
    sensitivity = abs(output(10)-output(-10))/(20*GAIN*VS)
    n = bridge(r0,piezo,0.).noise("v(out)","vexc","lin",1,10,10)
    johnson = np.sqrt(sum(n[f"onoise({name}:thermal)"][0] for name in ("ra","rb","rc","rd")))/GAIN
    amplifier = np.sqrt(max(0.,n["onoise"][0]/GAIN**2-johnson**2))
    # Four independent arm fluctuations, each converted by |dV/dlnR|=Vs/4.
    flicker = VS*np.sqrt(ALPHA/(N*1e6*L*W*DEPTH))/2
    resolution = np.sqrt((johnson**2+amplifier**2)*990+flicker**2*np.log(100))/sensitivity/VS
    rows = [("bridge sensitivity",sensitivity*1e8,finite_gauge_reference(SIDE,H,DEPTH,L,W,3*U)*1e8,"mV/V/bar"),
            ("point gauge at the clamped edge",plate_reference(SIDE,H,DEPTH)*1e8,None,"mV/V/bar"),
            ("Johnson noise of four arms",johnson,None,"V/sqrt(Hz)"),("amplifier resistor noise",amplifier,None,"V/sqrt(Hz)"),
            ("Hooge noise at 1 Hz",flicker,None,"V/sqrt(Hz)"),("resolution, 10 to 1000 Hz",resolution,None,"Pa rms")]
    for t in (273.,300.,323.):
        z = output(0,t,.001)
        rows.extend([(f"amplified offset at {t:g} K",z,None,"V"),
                     (f"sensitivity at {t:g} K",abs(output(10,t,.001)-z)/10/GAIN*1e8,None,"mV/V/bar")])
    return rows


def deformed(p,device,stop=None,gauges=False, thickness=H):
    # One quarter of the diaphragm, symmetry planes at x=y=0.
    a = SIDE/2
    m = am.Model(cell=[a/12,a/12,thickness/2])
    m.add(am.Box([0,0,0],[a,a,thickness]),am.Material("plate",young=E,poisson=NU,density=2329.))
    if gauges:
        # Resolve both footprints in the quarter model, including their depths.
        marks = [0,L/2,W/2,a-3*U-L/2,a-3*U-W/2,a-3*U+W/2,a-3*U+L/2,a]
        coords = lines(marks,a/16)
        m.set_grid(coords,coords,[0,DEPTH,thickness/2,thickness-DEPTH,thickness])
    fixed = [am.Fixed(am.where(x=a)),am.Fixed(am.where(y=a)),am.Fixed(am.where(x=0),"x"),am.Fixed(am.where(y=0),"y")]
    stops = [] if stop is None else [am.Stop(am.where(z=0),"z-",stop)]
    return am.nonlinear(m,fixed,[am.Pressure(am.where(z=thickness),"z+",p)],large=True,steps=4,stops=stops,device=device)


def capacitive(p,device):
    import electronsim as es
    gap,oxide,er,cf = .25*U,.1*U,3.9,2e-12
    r = deformed(p,device,gap)
    # Four-node Gauss quadrature on the bilinear displacement of each face.
    w = -r.displacement[:,:,0,2]
    c = 0.
    for q in (.5-.5/np.sqrt(3),.5+.5/np.sqrt(3)):
        for s in (.5-.5/np.sqrt(3),.5+.5/np.sqrt(3)):
            wq = (1-q)*((1-s)*w[:-1,:-1]+s*w[:-1,1:])+q*((1-s)*w[1:,:-1]+s*w[1:,1:])
            area = np.diff(r.x)[:,None]*np.diff(r.y)
            c += EPS*np.sum(area/(np.maximum(0.,gap-wq)+oxide/er))
    net = f"""* Pressure capacitance-to-voltage readout
Vd drive 0 ac 0.01
Cs drive sense {c}
Ea out 0 0 sense 1e7
Cf out sense {cf}
Rf out sense 10g
"""
    v = abs(es.Circuit(net).ac("lin",1,1e5,1e5)["v(out)"][0])
    return c,v,w.max()


def finite_pressure(device):
    low,high = 10.,2500.
    import electronsim as es
    def response(p):
        r = deformed(p,device,gauges=True)
        x,y = r.centers[:,:,0,:2].transpose(2,0,1)
        areas = np.diff(r.x)[:,None]*np.diff(r.y)
        a = SIDE/2
        radial = (abs(x-(a-3*U))<L/2)&(y<W/2)
        tangent = (abs(y-(a-3*U))<W/2)&(x<L/2)
        pi = np.asarray(am.materials.library("p_si_110")["piezoresistive"])[0]
        local = (r.stress[:,:,-1]@pi)*am.materials.p_silicon_factor(N,300.)
        changes = [np.average(local[m],weights=areas[m]) for m in (radial,tangent,tangent,radial)]
        resistance = RHO*L/(W*DEPTH)*(1+np.array(changes))
        return es.Circuit(am.circuits.pressure_bridge_netlist(resistance,VS,GAIN)).op()["v(out)"]
    return 100*(response(high)/high/(response(low)/low)-1)


def published():
    # Zhang et al. (2018), 900 and 650 um diaphragms, depth 1 um.
    return [(f"{side} um diaphragm, estimated bridge scale",finite_gauge_reference(side*U,20*U,U,150*U,10*U,None,293.)*1e8,
             measured,"mV/V/bar") for side,measured in ((900,4.8),(650,1.9))]


if __name__=="__main__":
    dev = device()
    table("Diaphragm bridge",pressure_figures(dev))
    table("Finite-strain response", [("bridge output at 2.5 kPa vs small-signal slope",finite_pressure(dev),None,"% FS")])
    for p in (0.,1000.,2500.):
        c,v,w = capacitive(p,dev)
        print(f"{p:7.0f} Pa  {w/U:.5f} um  {c*1e12:.5f} pF  {v:.6f} V")
    table("Array sensor comparison at 20 C",published())
