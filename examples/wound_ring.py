"""Stable and folded material histories, measured loops and a wound-core circuit."""
import argparse
import numpy as np
import atomsim as am

# Zhang, Zhang & Li (2023), Materials 16, 2850, Table 1, CC BY 4.0.
FIT = dict(ms=8.76e5, a=4.94, k=4.99, c=.17, alpha=2.37e-5)


def metrics(h, b):
    """Two signed crossings and the area of a sampled periodic loop."""
    def crossings(x, y):
        i = np.flatnonzero(x[:-1]*x[1:] < 0)
        return np.mean(np.abs(y[i] - x[i]*(y[i+1]-y[i])/(x[i+1]-x[i])))
    return crossings(b,h), crossings(h+1e-14,b), abs(np.sum((h[1:]+h[:-1])*np.diff(b)/2))


def circuit_geometry(device):
    ring = dict(inner_radius=.008,outer_radius=.010,height=.001,sectors=8)
    def winding(n, shift, radius):
        paths = am.magnetics.toroid([0,0,0],.0078-radius,.0102+radius,.0014+2*radius,n)
        rot = np.array([[np.cos(shift),-np.sin(shift),0],[np.sin(shift),np.cos(shift),0],[0,0,1]])
        return dict(paths=[(np.asarray(p)@rot.T).tolist() for p in paths],wire_radius=4e-5)
    windings = [winding(32,0,0),winding(16,np.pi/32,.0001)]
    rom = am.wound_ring(ring,windings,device=device)
    return ring,windings,rom


def run(device):
    def cycle(law, peak, steps=2000):
        t=np.arange(4*steps+1)/steps
        r=am.magnetic_history(law,peak*np.sin(2*np.pi*t),resolve_jumps=True,device=device)
        start=r.path_indices[-steps-1]
        return r.path_H[start:],r.path_B[start:]

    for peak in (16.,18.,20.5,23.):
        h,b=cycle(FIT,peak)
        hc,br,loss=metrics(h,b)
        print(f"Zhang Table 1 at {peak:g} A/m: Hc {hc:.5g} A/m, Br {br:.5g} T, Btip {b.max():.5g} T, loss {loss:.5g} J/m3")
    print("Fig. 7 static fit: measured/simulated Hc about 1.6/1.7 A/m, Br about 0.72 T, Btip about 1.09 T at 16 A/m")
    print("Fig. 2 at 1 kHz: Hc about 2.5 A/m, Br 0.79 T, area 10.2 +/- 0.4 J/m3; text 5.1 A/m spans both intercepts")
    for n in (500,2000,20000):
        hc,br,area=metrics(*cycle(FIT,20.5,n))
        print(f"Resolved loop at {n} samples/cycle: {hc:.7g} A/m, {br:.7g} T, {area:.7g} J/m3")

    # Pop & Caltun (2011), Acta Physica Polonica A 120, 491, Table I.
    # Fig. 1 normalizes H by its peak. The measured coercive half-width
    # and Table I estimate the horizontal scale independently of the fit.
    ferrite=dict(ms=414800.,a=33661.,k=18964.,c=.00009,alpha=.176)
    h,b=cycle(ferrite,760000.)
    m=b/(4e-7*np.pi)-h
    hc,mr,_=metrics(h,m)
    print(f"CoFe2O4 sample 1: M=0 at {hc:.6g} A/m vs 18480; Mr {mr:.6g} vs 174100 A/m")
    print(f"Ferrite tip {m.max()/ferrite['ms']:.4f} Ms vs about 0.90, loss {metrics(h,b)[2]:.5g} vs about 35000 J/m3")

    # Wang et al. (2009), COMPEL 28, 493, Tables IV and V.
    steel=dict(ms=1497000.,a=474.6,k=138.7,c=.374,alpha=.0009081)
    h,b=cycle(steel,394.4)
    m=b/(4e-7*np.pi)-h
    start=np.argmin(h)
    for field,measured in [(245.,685600.),(313.3,805000.),(394.4,913900.)]:
        # Ascending branch from its negative tip to the next positive tip.
        hh=np.r_[h[start:],h[:np.argmax(h)+1]]
        mm=np.r_[m[start:],m[:np.argmax(h)+1]]
        computed=np.interp(field,hh,mm)
        print(f"Transformer at {field:g} A/m: {computed:.7g} vs {measured:g} A/m ({100*(computed/measured-1):+.2f}%)")
    for freq in (1e3,1e4,1e5):
        tape=am.tape_loss(20e-6,1.2e-6,3e4,freq,.2,device=device)
        print(f"Assumed 20 um tape at {freq:g} Hz: skin depth {1e6*tape.skin_depth:.3g} um, classical loss {tape.loss_density:.3g} W/m3")
    ring,windings,rom=circuit_geometry(device)
    law=dict(permeability=10.)
    time=np.linspace(0,50e-6,501)
    drive=dict(law=law,time=time.tolist(),signals=[[1.,0.]]*len(time),resistance=[1.,None])
    result=am.wound_ring(ring,windings,drive=drive,device=device)
    print(f"1 V/1 ohm linear step at 50 us: {result.currents[-1,0]:.7g} A")
    return rom


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device",default="cpu")
    parser.add_argument("--netlist")
    args=parser.parse_args()
    rom=run(args.device)
    if args.netlist:
        from pathlib import Path
        Path(args.netlist).write_text(am.circuits.magnetic_netlist(rom,FIT) +
            "\nVdrive in 0 sin(0 0.1 1000)\nRd in p 1\nXcore p 0 out 0 0 0 0 wound_core\nRload out 0 1meg\n.tran 1u 3m\n.end\n")
