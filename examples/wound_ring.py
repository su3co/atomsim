"""A measured nanocrystalline loop, thin-tape loss and a wound-core circuit."""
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
    steps = 2000
    t = np.arange(4*steps+1)/steps
    h = 20.5*np.sin(2*np.pi*t)
    result = am.magnetic_history(FIT,h,device=device)
    hc,br,loss = metrics(result.H[-steps-1:],result.B[-steps-1:])
    print(f"Zhang FE-N, Hpk=20.5 A/m: Hc={hc:.4g} A/m, Br={br:.4g} T, loop area={loss:.4g} J/m3")
    print("Fig. 2 (1 kHz, outer loop): about 2.52 A/m, 0.79 T and 10.9 J/m3")
    print("Text: 5.1 A/m and 0.67 x 1.1 T")
    for peak in (18.,23.):
        sweep=am.magnetic_history(FIT,h*(peak/20.5),device=device)
        sh,sb,sl=metrics(sweep.H[-steps-1:],sweep.B[-steps-1:])
        print(f"Hpk {peak:g} A/m: Hc {sh:.4g}, Br {sb:.4g}, loss {sl:.4g}")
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
