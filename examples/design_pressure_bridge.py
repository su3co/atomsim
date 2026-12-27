"""One-bar absolute diaphragm with temperature-dependent bridge trim."""
from functools import lru_cache

import numpy as np
import atomsim as am
from _common import device
from pressure_readout import deformed, DEPTH, GAIN, L, N, RHO, SIDE, U, W

FULL_SCALE = 1e5


@lru_cache
def resistive_change(pressure, dev):
    """Average the top-layer stress over two radial and two tangential implants."""
    if pressure == 0:
        return np.zeros(4)
    r = deformed(pressure,dev,gauges=True,thickness=12*U)
    x,y = r.centers[:,:,0,:2].transpose(2,0,1)
    area = np.diff(r.x)[:,None]*np.diff(r.y)
    radial = (abs(x-(SIDE/2-3*U))<L/2)&(y<W/2)
    tangent = (abs(y-(SIDE/2-3*U))<W/2)&(x<L/2)
    coeff = am.materials.library("p_si_110")["piezoresistive"][0]
    change = r.stress[:,:,-1]@coeff
    return np.array([np.average(change[m],weights=area[m]) for m in (radial,tangent,tangent,radial)])


def bridge(pressure, celsius, device):
    r = RHO*L/(W*DEPTH)*(1+.001*(celsius-25))*(1+resistive_change(pressure,device)
                                        *am.materials.p_silicon_factor(N,celsius+273.15))
    r[0] *= 1.001+20e-6*(celsius-25)
    return am.circuits.pressure_bridge_netlist(r,3.3,GAIN,celsius+273.15)


def calibration(dev):
    import electronsim as es
    # Trim from unloaded and full-scale measurements at three chamber settings.
    temps = np.array([-40.,42.5,125.])
    v = np.array([[es.Circuit(bridge(p,t,dev)).op()["v(out)"] for p in [0.,FULL_SCALE]] for t in temps])
    def polynomial(values):
        a,b,c = np.polynomial.polynomial.polyfit((temps-25)/100,values,2)
        return f"({a:.13g}+({b:.13g})*v(t)+({c:.13g})*v(t)*v(t))"
    return polynomial(v[:,0]),polynomial(v[:,1]-v[:,0])


def indicated(pressure,celsius,thermometer_error,trim,dev):
    """The behavioral trim circuit reads the amplifier and a thermometer pin."""
    import electronsim as es
    offset,span = trim
    net = bridge(pressure,celsius,dev)+f"""
Vtherm t 0 {(celsius+thermometer_error-25)/100}
Btrim indicated 0 V = (v(out)-{offset})/{span}
"""
    return es.Circuit(net).op()["v(indicated)"]*FULL_SCALE


def sweep(device="cpu", print_rows=False):
    trim = calibration(device)
    worst = 0.
    for t in np.linspace(-40.,125.,17):
        errors = [indicated(p,t,dt,trim,device)-p for p in np.linspace(0,FULL_SCALE,9) for dt in (-1.,0.,1.)]
        worst = max(worst,max(abs(e) for e in errors))
        if print_rows:
            print(f"{t:7.2f} C   {min(errors):8.2f} to {max(errors):8.2f} Pa")
    return worst/FULL_SCALE


if __name__=="__main__":
    fraction = sweep(device(),True)
    print(f"Worst error {100*fraction:.4f}% FS against 1% FS, 0 to 1 bar absolute")
