"""Six-wrap 2714A fluxgate and a compensation winding on the same head."""
import argparse
from pathlib import Path
import numpy as np
import atomsim as am

MU0 = 4e-7*np.pi
FREQUENCY = 1086.
# The authors report Bs, permeability and wire sizes. k and c are estimates.
MS = .57/MU0
LAW = dict(ms=MS, a=MS/(3e5), k=8., c=.2, alpha=0.)


def geometry(span=.015, width=.026, sections=12, height=.008):
    ring=dict(inner_radius=.0098, outer_radius=.0098+6*15e-6,height=.003175,sectors=sections)
    drive=dict(paths=am.magnetics.toroid([0,0,0],.00735,.01005,.0048,126),wire_radius=.00015)
    def packed(n, xspan, ysize, zsize, radius):
        # Five winding packs. Each carries an equal integer number of turns.
        paths=[am.magnetics.rectangle([xspan*x,0,0],[0,ysize,0],[0,0,zsize])
               for x in (np.arange(5)+.5)/5-.5]
        return dict(paths=paths,wire_radius=radius,turns=n//5)
    pickup=packed(575,span,width,height,.0001)
    feedback=packed(100,.022,.034,.016,.00012)
    return ring,[drive,pickup,feedback]


def run(device,netlist=None):
    ring,windings=geometry()
    def study(fields, *, model=ring, coils=windings, law=LAW, **kwargs):
        return am.fluxgate(model,coils,law,fields=fields,frequency=FREQUENCY,
                           peak=kwargs.pop("peak",.031),device=device,**kwargs)
    def harmonic(result):
        re,im=result.pickup_spectrum[:,2,:].T
        return re+1j*im
    b=np.r_[[-1e-7,0.,1e-7],np.array([1,2,5,10,25,50,100,125])*1e-6]
    trace=study(b)
    y=harmonic(trace)
    slope=(y[2]-y[0])/(b[2]-b[0])
    phase=np.angle(slope)
    project=lambda value: np.real(value*np.exp(-1j*phase))
    print(f"Open pickup {abs(slope):.6g} V/T peak, phase {np.degrees(phase):.3f} deg; saturation {trace.saturation_fraction[1]:.6f} Ms")
    for j in range(3,len(b)):
        print(f"Field {b[j]*1e6:6.1f} uT: {project(y[j]-y[1])*1e3:10.5f} mV; deviation {100*(project(y[j]-y[1])/abs(slope)/b[j]-1):.4f}%")
    di=1e-5
    feedback=(harmonic(study([0],feedback_current=di))[0]-harmonic(study([0],feedback_current=-di))[0])/(2*di)
    coil_constant=project(feedback)/abs(slope)
    # Resistance uses actual wire length, irrespective of the grouping for field quadrature.
    pickup=windings[1]
    length=pickup['turns']*sum(np.linalg.norm(np.diff(path,axis=0),axis=1).sum() for path in pickup['paths'])
    resistance=1.724e-8*length/(np.pi*pickup['wire_radius']**2)
    rom=am.wound_ring(ring,windings,device=device)
    read=am.circuits.fluxgate_readout(rom,LAW,FREQUENCY,.031,phase,resistance,coil_constant,abs(slope),device=device)
    print(f"Pickup {resistance:.4f} ohm, tuned C {read['capacitance']*1e9:.5g} nF; tuned slope {read['tuned_slope']:.6g} V/T peak")
    print("Tuned deviation (%):",np.round(100*np.array(read["tuned_errors"]),3),"at uT",read["tuned_levels"]*1e6)
    print(f"Feedback {coil_constant*1e3:.5g} mT/A, scale {read['scale']*1e-6:.6g} V/uT, range +/-{read['range']*1e6:.4g} uT; bandwidth {read['bandwidth']:.4g} Hz")
    print(f"Closed-loop nonlinearity across +/-60 uT: {read['linearity']*100:.5g}% FS")
    print("Noise pT/sqrt(Hz): winding %.4g, amplifier %.4g, core inputs 5 / 2, total at 1 Hz %.4g and white %.4g" %
          (read['winding_noise']*1e12,read['amp_noise']*1e12,read['noise_1hz']*1e12,read['noise_white']*1e12))
    for name,tr in [('drive imbalance 0.5%',study([0],imbalance=.005)),('0.5 mT first cycle',study([0],shock=.0005))]:
        print(f"{name}: offset {1e9*project(harmonic(tr)[0]-y[1])/abs(slope):.5g} nT")
    shifted=dict(windings[0],paths=[(np.asarray(p)+[0,.0001,0]).tolist() for p in windings[0]["paths"]])
    stray=harmonic(study([0],coils=[shifted,*windings[1:]],imbalance=.005))[0]
    print(f"Drive offset with 0.10 mm miscentring and 0.5% imbalance: {1e9*project(stray-y[1])/abs(slope):.5g} nT")
    hot=[*windings[:2],am.magnetics.expanded_winding(windings[2],294.15,47e-6)]
    fb_hot=(harmonic(study([0],coils=hot,feedback_current=di))[0]-harmonic(study([0],coils=hot,feedback_current=-di))[0])/(2*di)
    print(f"Former-only feedback scale coefficient {1e6*(project(feedback)/project(fb_hot)-1):.4g} ppm/K; offset drift input 0.17 nT/K")
    for what,opts in [('18 mm pickup span',dict(coils=geometry(span=.018)[1])),
                      ('12 mm pickup span',dict(coils=geometry(span=.012)[1])),
                      ('22 mm pickup width',dict(coils=geometry(width=.022)[1])),
                      ('32 mm pickup width',dict(coils=geometry(width=.032)[1])),
                      ('6 mm pickup height',dict(coils=geometry(height=.006)[1])),
                      ('12 mm pickup height',dict(coils=geometry(height=.012)[1])),
                      ('interdomain coupling 2e-6',dict(law=dict(LAW,alpha=2e-6))),
                      ('pinning 4 A/m',dict(law=dict(LAW,k=4.))),('pinning 12 A/m',dict(law=dict(LAW,k=12.))),
                      ('reversible fraction 0.05',dict(law=dict(LAW,c=.05))),('reversible fraction 0.4',dict(law=dict(LAW,c=.4))),
                      ('31 mA RMS',dict(peak=.031*2**.5))]:
        v=harmonic(study([-1e-7,1e-7],**opts))
        print(f"{what}: {abs(v[1]-v[0])/2e-7:.6g} V/T open peak")
    print(f"Tuned slope {read['tuned_slope']/np.sqrt(2):.5g} V/T RMS vs reported 241 V/T; tuned noise {read['tuned_noise']*1e12:.4g} vs reported 463 pT/sqrt(Hz)")
    if netlist:
        Path(netlist).write_text(read['netlist'])
    return trace,read


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device",default="cpu")
    parser.add_argument("--netlist")
    parser.add_argument("--output",help="save last-cycle pickup volts and harmonic spectrum to NPZ")
    args=parser.parse_args()
    trace,_=run(args.device,args.netlist)
    if args.output:
        n=trace.pickup.shape[1]
        np.savez(args.output,time=np.arange(n)/(n*FREQUENCY),pickup=trace.pickup,
                 frequency=np.arange(n//2+1)*FREQUENCY,spectrum=trace.pickup_spectrum,
                 field=np.asarray(trace.study["excitation"]["fields"]))
