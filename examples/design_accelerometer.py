"""A 16 g vibration accelerometer, designed for a 1 kHz measurement band."""
import numpy as np
import atomsim as am
from _common import device
from accelerometer_readout import G0, KB, EPS

UM = 1e-6
T, SIDE, WIDTH, GAP = 25*UM, 700*UM, 5*UM, 3.5*UM
N, OVERLAP = 48, 95*UM
CARRIER, VOLTS, CF, RF = 50e3, 1., 2e-12, 1e9
TEMP, PRESSURE = 300., 1.
MIN_WIDTH, MIN_GAP = 3*UM, 2*UM
# TI OPA140 section 6.7. Use its typical white densities at the carrier.
# The summing node carries the amplifier's own input capacitance (10 pF differential and
# 7 pF common-mode in the same table) plus an assumed 3 pF of pad and trace.
EN, IN, GBW, CIN = 5.1e-9, .8e-15, 11e6, 20e-12


def mechanics(length, width, bottom, device):
    if device not in ("cpu","auto"):
        raise ValueError("the frame study runs on the CPU")
    silicon = am.Material("silicon beams",young=169e9,poisson=.22,density=2329.)
    frame = am.Frame(silicon,shear=False)
    mass = 2329*T*(SIDE**2+N*OVERLAP*6*UM)
    center = frame.node(0,0)
    frame.mass(center,mass)
    frame.fix(center,"yzabc")
    # Centroidal second moment about z integrates w(z)^3/12 exactly.
    iz = T*(width+bottom)*(width**2+bottom**2)/48
    section = dict(area=T*(width+bottom)/2, iz=iz, iy=T**3*(width+bottom)/24, j=4*iz)
    for sx in (-1,1):
        for sy in (-1,1):
            anchor = frame.node(sx*SIDE/2,sy*(SIDE/2+length))
            tip = frame.node(sx*SIDE/2,sy*SIDE/2)
            frame.fix(anchor)
            frame.line(anchor,tip,4,section=section)
            frame.link(center,tip)
    xg = frame.static([am.Acceleration([G0,0,0])]).displacement[center,0]
    f = frame.modal(1).frequencies[0]
    return abs(xg), f, mass


def evaluate(length, dw=0., dg=0., angle=0., device="cpu"):
    import electronsim as es
    from scipy.optimize import brentq
    width, gap = WIDTH+dw, GAP+dg
    taper = 2*T*np.tan(np.deg2rad(angle))
    bottom, lower_gap = width+taper, gap-taper
    xg,f,mass = mechanics(length,width,bottom,device)
    # Integral of 1/g(z) for a linear sidewall. Its gradient is 1/(g_top*g_bottom).
    def cap(x):
        top = gap-x
        factor = 1/top if taper==0 else -np.log1p(-taper/top)/taper
        return EPS*N*OVERLAP*T*factor
    def circuit(g):
        return es.Circuit(f"""Vplus plus 0 ac {VOLTS}
Eminus minus 0 plus 0 -1
Cplus plus sense {cap(g*xg)}
Cminus minus sense {cap(-g*xg)}
Cin sense 0 {CIN}
Eop raw 0 0 sense 1e5
Rdom raw out 1
Cdom out 0 {1/(2*np.pi*GBW/1e5)}
Cfb out sense {CF}
Rfb out sense {RF}""")
    # Buffer the dominant pole from the feedback load (1 ohm versus MΩ).
    def read(g):
        return circuit(g).ac("lin",1,CARRIER,CARRIER)["v(out)"][0]
    gain = abs(read(.01)-read(-.01))/.02
    peak = abs(read(16.)-read(-16.))/2 if 16*xg<min(gap,lower_gap) else np.inf
    noise = circuit(0).noise("v(out)","vplus","lin",1,CARRIER,CARRIER)
    # Both signal and amplifier noise see the same finite loop-gain reduction.
    ideal = VOLTS*2*EPS*N*OVERLAP*T*xg/(gap*lower_gap)/CF
    reduction = gain/ideal
    noise_gain = 1+(2*cap(0)+CIN)/CF
    front_end = np.sqrt(2*(noise["onoise(rfb:thermal)"][0] +
                 reduction**2*((EN*noise_gain)**2+(IN/(2*np.pi*CARRIER*CF))**2)))/gain
    # Low-squeeze-number upper bound with end leakage neglected (long strips).
    kn = 68e-9*101325/(PRESSURE*min(gap,lower_gap))
    mu = 1.81e-5/(1+9.638*kn**1.159)
    gas = 2*N*mu*OVERLAP*T**3/min(gap,lower_gap)**3
    damping = 2*np.pi*f*mass/150 + gas  # assumed intrinsic Q=150
    brownian = np.sqrt(4*KB*TEMP*damping)/mass/G0
    q = 2*np.pi*f*mass/damping
    def response(hz):
        mech = 1/abs(1-(hz/f)**2+1j*hz/(f*q))
        return mech/np.sqrt(1+(hz/1100.)**8)
    freq = np.geomspace(100,5*f,120)
    edge = np.flatnonzero(response(freq)<1/np.sqrt(2))[0]
    bw = brentq(lambda hz: response(hz)-1/np.sqrt(2),freq[edge-1],freq[edge])
    stop = min(2.1*UM,.8*min(gap,lower_gap))
    total = np.hypot(brownian,front_end)*1e6
    return dict(resonance=f,scale=gain,noise=total,brownian=brownian*1e6,electronics=front_end*1e6,
                bandwidth=bw,range=stop/xg,nonlinearity=100*(peak/(16*gain)-1),
                passes=total<50 and bw>=1000 and 16*xg<stop and peak<2.
                    and min(width,bottom)>=MIN_WIDTH and min(gap,lower_gap)>=MIN_GAP)


def design(device="cpu", draws=128):
    from scipy.optimize import brentq
    # The longest spring giving at most 12% gap travel at 16 g maximises scale.
    length = brentq(lambda l: mechanics(l*UM,WIDTH,WIDTH,device)[0]*16/GAP-.12,100.,1200.)*UM
    nominal = evaluate(length,device=device)
    rng = np.random.default_rng(36)
    samples = [evaluate(length,dw*UM,dg*UM,angle,device)
               for dw,dg,angle in rng.normal(0,[.12,.10,.12],(draws,3))]
    return length,nominal,samples


if __name__=="__main__":
    length,nominal,samples = design(device())
    print(f"Spring length {length/UM:.2f} um at 25 um layer thickness, 1 Pa")
    for name,unit in [("resonance","Hz"),("scale","V/g"),("noise","ug/sqrt(Hz)"),
                     ("brownian","ug/sqrt(Hz)"),("electronics","ug/sqrt(Hz)"),("bandwidth","Hz"),
                     ("range","g to stop"),("nonlinearity","% FS")]:
        lo,hi = np.quantile([s[name] for s in samples],[.05,.95])
        print(f"{name:14s} {nominal[name]:.6g} {unit}, 5–95% [{lo:.6g}, {hi:.6g}]")
    print(f"Simulated yield {sum(s['passes'] for s in samples)}/{len(samples)}")
