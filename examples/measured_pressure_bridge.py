"""The 60 by 360 µm nitride diaphragm of Ni et al. (2013), doi:10.3390/s130101085."""
import numpy as np

import atomsim as am
from _common import device, table

UM = 1e-6
# Table 1 and process steps (c), (e). Chu et al. measured 64.6 GPa in thermal oxide.
YOUNG = np.array([224., 160., 64.6, 224.])*1e9
POISSON = np.array([.23, .23, .17, .23])
THICKNESS = np.array([1.2, .6, .4, .2])*UM


def meanders(y_shift=0., turn=4.):
    """Return horizontal and vertical portions in µm. The outer gauges cross the rim."""
    gauges = []
    for x0, y0 in [(-3.4, 54), (22., 126), (22., 206), (47.4, 278)]:
        y0 += y_shift
        pitch = 4+turn
        rails = [(x0, y0+pitch*j, x0+16, y0+pitch*j+4) for j in range(4)]
        links = []
        for j in range(3):
            x = x0 if j%2 else x0+12
            links.append((x, y0+pitch*j+4, x+4, y0+pitch*j+pitch))
        gauges.append((rails, links))
    return gauges


def gauge_stress(forces, moments):
    """Invert laminate resultants at cells carrying the complete gauge stack."""
    plane = YOUNG/(1-POISSON**2)
    q = plane[:,None,None]*np.array([[[1, nu], [nu, 1]] for nu in POISSON])
    top = np.cumsum(THICKNESS)
    centre = top - THICKNESS/2
    z0 = np.average(centre, weights=THICKNESS*plane)
    z = np.r_[0., top]-z0
    a,b,d = [np.einsum("i,ijk->jk", np.diff(z**n)/n, q) for n in (1,2,3)]
    resultant = np.concatenate([forces[...,:2], moments[...,:2]], axis=-1)
    strain = resultant @ np.linalg.inv(np.block([[a,b],[b,d]])).T
    return (strain[...,:2]+(centre[1]-z0)*strain[...,2:]) @ q[1].T


def sensitivity(stress=100e6, step=3., device="cpu", *, oxide_stress=0., poly_stress=0.,
                cap_stress=None, y_shift=0., turn=4., pi_long=1.56e-10, pi_cross=-.44e-10):
    """Small-signal bridge mV/MPa under 3.3 V excitation."""
    if device not in ("auto", "cpu"):
        raise ValueError("the layered plate study runs on the CPU")
    import electronsim as es
    gauges = meanders(y_shift,turn)
    rects = np.array([r for gauge in gauges for group in gauge for r in group])
    def lines(length, edges):
        return np.unique(np.clip(np.r_[np.arange(0, length, step), edges, length], 0, length))*UM
    x = lines(60, rects[:,[0,2]].ravel())
    y = lines(360, rects[:,[1,3]].ravel())
    plate = am.Plate(x,y).clamp_edges()
    regions = rects.reshape(-1,2,2)*UM
    for i,name in enumerate(["base nitride","gauge","oxide","cap nitride"]):
        film = am.Material(name, young=YOUNG[i], poisson=POISSON[i],
                           residual_stress=[stress,poly_stress,oxide_stress,stress if cap_stress is None else cap_stress][i])
        plate.layer(film, THICKNESS[i], regions=regions if i in (1,2) else ())
    result = plate.static([plate.pressure(1.)], prestress=[am.ResidualStress()])
    sigma = gauge_stress(result.forces, result.moments)
    xx = (x[1:]+x[:-1])[:,None]/(2*UM)
    yy = (y[1:]+y[:-1])[None,:]/(2*UM)
    area = np.diff(x)[:,None]*np.diff(y)[None,:]/UM**2
    change = []
    for gauge in gauges:
        fractional = 0.
        for j,rectangles in enumerate(gauge):
            local = pi_long*sigma[...,j]+pi_cross*sigma[...,1-j]
            for x0,y0,x1,y1 in rectangles:
                active = (xx>x0)&(xx<x1)&(yy>y0)&(yy<y1)
                # Each square is 100 ohms. Outside the rim its incremental stress is zero.
                fractional += (area[active]*local[active]).sum()/4**2*100/2000
        change.append(fractional)
    change = np.asarray(change)
    def output(p):
        arms = 2000*(1+p*change)
        op = es.Circuit(am.circuits.pressure_bridge_netlist(arms,3.3)).op()
        return op["v(right)"]-op["v(left)"]
    return abs(output(1000.)-output(-1000.))/2000*1e9


if __name__ == "__main__":
    dev = device()
    table("Ni et al. absolute-pressure bridge", [
        ("layered, measured tensile stress", sensitivity(device=dev), 49., "mV/MPa"),
        ("same stack, released film tension", sensitivity(stress=0., device=dev), None, "mV/MPa")])
