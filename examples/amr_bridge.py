"""Permalloy bridge compared with the KMZ 1020 A, including switched readout."""
import argparse
from pathlib import Path
import numpy as np
import atomsim as am

MU0 = 4e-7*np.pi
STRIP = dict(size=[770e-6,20e-6,50e-9],ms=8e5,induced_field=600.,r0=1700.*(1-.0152/2),
             delta_r=1700.*.0152,carrier_density=17e28,strips_per_arm=16,hooge=.016)
BRIDGE = dict(supply=5.,temperature=293.15,noise_frequency=1.)


def run(device, netlist=None):
    import electronsim as es
    def solve(b, strip=STRIP, bridge=BRIDGE, **kw):
        return am.amr(strip,bridge,b,device=device,**kw)
    def slope(strip=STRIP, easy=0.):
        r=solve([[easy,-MU0,0.],[easy,MU0,0.]],strip)
        return np.diff(r.bridge_voltage)[0]/(2*BRIDGE['supply'])
    s=slope()
    zero=solve([[0,0,0]])
    print('Demagnetizing factors',zero.demag_factors,'Hk A/m',zero.anisotropy_field)
    print(f"Sensitivity {s*1e6:.5g} vs measured 3.31 (mV/V)/(kA/m), error {100*(s*1e6/3.31-1):+.2f}%")
    b=np.arange(1,2001)*1e-6
    trace=solve(np.column_stack((b*0,b,b*0)))
    stop=np.flatnonzero(abs(trace.bridge_voltage/(BRIDGE['supply']*s*b/MU0)-1)>.01)
    print(f"Symmetric 1% range +/-{b[stop[0]-1]*1e6:.0f} uT on 1 uT grid")
    for easy in [-50e-6,50e-6]:
        print(f"Cross-field {easy*1e6:g} uT along easy axis, sensitivity change {100*(slope(easy=easy)/s-1):+.3f}%")
    gain=BRIDGE['supply']*s/MU0
    print("Johnson and flicker at 1 Hz, nT/sqrt(Hz)",zero.johnson_noise[0]*1e9/gain,zero.flicker_noise[0]*1e9/gain)
    for thick in [20e-9,35e-9,50e-9]:
        print(f"Film {thick*1e9:g} nm: {1e6*slope(dict(STRIP,size=[770e-6,20e-6,thick])):.4f} (mV/V)/(kA/m)")
    # Fig. 7(a), 5 V bridge, readings from the two curves (about 1 mV).
    h=np.array([-1810,-1500,-1000,-500,0,500,1000,1500,1810])
    fields=np.column_stack([0*h,MU0*h,0*h])
    observed=[[ -27.1,-24.3,-17.,-8.3,0.,8.2,15.1,19.8,21.2],
              [20.9,19.5,14.9,8.,0.,-9.2,-17.9,-25.,-26.3]]
    for label,strip in [('shape and assumed intrinsic field',STRIP),
                        ('published total H0',dict(STRIP,total_field=600.))]:
        print(f"{label}: slope {1e6*slope(strip):.3f} (mV/V)/(kA/m)")
        for reset,measured in enumerate(observed):
            v=solve(fields,strip,dict(BRIDGE,reversed=bool(reset))).bridge_voltage*1e3
            print(f"{'reset' if reset else 'set'} at {h} A/m: {np.round(v,1)} vs {measured} mV")
    for ms in [0.75e6,0.86e6]:
        print(f"Ms {ms:g} A/m: {1e6*slope(dict(STRIP,ms=ms)):.4f} (mV/V)/(kA/m)")
    print("470 um strip length:",1e6*slope(dict(STRIP,size=[470e-6,20e-6,50e-9])))
    # Lithographic strap model: parallel active runs with remote returns.
    um=1e-6
    flip_paths=[am.magnetics.rectangle([x+600*um,0,10*um],[1200*um,0,0],[0,1000*um,0])
                for x in np.linspace(-360,360,13)*um]
    offset_path=am.magnetics.rectangle([0,500*um,10*um],[1400*um,0,0],[0,1000*um,0])
    straps=[dict(paths=p,wire_radius=4*um) for p in (flip_paths,[offset_path])]
    factors=np.asarray(solve([[0,0,0]],straps=straps).strap_field)
    print('Mean strap field per ampere (mT/A), flip and offset',factors*1e3)
    pulse=1.5*MU0*zero.anisotropy_field/factors[0,0]
    b=[[0.,25e-6,0.]]*4
    r=solve(b,bridge=dict(BRIDGE,mismatch=[.001,0,0,0]),straps=straps,
            currents=[[pulse,0],[0,0],[-pulse,0],[0,0]])
    deck=am.circuits.amr_netlist(np.asarray(r.arms)[[1,3]],BRIDGE['supply'])
    if netlist:
        Path(netlist).write_text(deck+".tran 1u 4m\n.end\n")
    tr=es.Circuit(deck).tran(1e-6,.004)
    sample=[.00325,.00375]
    raw=np.interp(sample,tr.time,tr['v(out)'])
    demod=np.interp(sample,tr.time,tr['v(demod)']).mean()
    print(f"Flip pulse {abs(pulse):.5g} A, amplified offset {raw.mean()*1e3:.5g} mV, demodulated {demod*1e3:.5g} mV = {demod/(100*gain)*1e6:.5g} uT")
    return r,tr


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device',default='cpu')
    p.add_argument('--netlist')
    args=p.parse_args()
    run(args.device,args.netlist)
