"""Capacitive Lorentz-force resonator compared with Thompson and Horsley."""
import argparse
import numpy as np
import atomsim as am
from gyroscope import lines

UM=1e-6


def reduce(device, spring_length, current):
    t=10*UM  # Assumed silicon thickness.
    length=1120*UM
    width=6.8e-9/(2330.*t*length)
    half=width/2
    end=length/2+spring_length
    model=am.Model(cell=50*UM)
    si=am.materials.library('silicon')
    def box(name,x1,x2,y1,y2):
        model.add(am.Box([x1,y1,0],[x2,y2,t]),si if name=='silicon' else si.copy(name=name))
    box('silicon',-half,half,-length/2,length/2)
    xs=[-half,half,0.]; ys=[-end,end,-length/2,length/2,-200*UM,200*UM]
    for side in [-1,1]:
        a,b=sorted([side*half,side*(half-6*UM)])
        xs.extend([a,b])
        box('silicon',a,b,-end,-length/2)
        box('silicon',a,b,length/2,end)
        a,b=sorted([side*(half+10*UM),side*(half+16*UM)])
        box('plus' if side==1 else 'minus',a,b,-200*UM,200*UM)
        xs.extend([a,b,side*(half+5*UM),side*(half+25*UM)])
    model.set_grid(lines(xs,50*UM),lines(ys,55*UM),np.array([-5,0,5,10,15])*UM)
    fixed=[am.Fixed(am.where(y=v)) for v in [-end,end]]
    fixed += [am.Fixed(am.where(material=n)) for n in ['plus','minus']]
    terminals=[am.Terminal(n,am.where(material=n)) for n in ['silicon','plus','minus']]
    # Use the reported effective current length after the force on the folded returns.
    lorentz=dict(paths=[[[0,-435*UM,t/2],[0,435*UM,t/2]]],direction=[0,0,1],current=current,
                 temperature=293.15,q=48.8,pickup=[0,1,2])
    return am.rom(model,fixed,terminals,n_modes=4,lorentz=lorentz,device=device)


def run(device):
    for l,current,bias,reference in [(300.,.0026,12.5,.0314),
                                     (300.*2**(1/3),.0013,7.5,.00968),
                                     (300.*2**(1/3),.0026,12.5,.0314)]:
        r=reduce(device,l*UM,current)
        c=np.asarray(r.lorentz['capacitance_per_tesla'])
        mode=np.argmax(np.linalg.norm(c,axis=1))
        f=r.frequencies[mode]
        dcap=32*np.linalg.norm(c[mode])
        noise=r.lorentz['brownian_field'][mode]
        # One sideband of an AC field: half the DC carrier conversion gain.
        # RMS output relative to peak field adds a further 1/sqrt(2).
        cs=-32*r.capacitance[0][1]
        sensitivity=bias*dcap/(17.2e-12+cs)/(2*np.sqrt(2))
        print(f"Equivalent guide length {l:.3f} um, current {current*1e3:g} mA peak, in-plane mode {mode+1}: {f:.4f} Hz vs 8468 Hz ({100*(f/8468-1):+.2f}%)")
        print(f"Capacitance {cs*1e15:.4f} fF per side vs 150 fF, carrier slope {dcap*1e15:.4f} fF/T")
        print(f"Brownian field {noise*1e9:.4f} nT/sqrt(Hz), published high-current estimate 155; single sideband {sensitivity*1e3:.4f} mVrms/Tpeak vs measured {reference*1e3:g} ({100*(sensitivity/reference-1):+.2f}%)")
        # Independent lumped diagnostic using the paper's nominal C, gap,
        # stiffness and Q. Include both the near and far finger gaps.
        g1,g2=10*UM,29*UM
        x_per_b=48.8*current*870*UM/19.5
        cap_slope=2*150e-15*(1/g1-1/g2)*x_per_b
        nominal=bias*cap_slope/(17.2e-12+150e-15)/(2*np.sqrt(2))
        ratio=8459./f
        detuning=1/np.hypot(48.8*(1-ratio**2),ratio)
        measured_ratio=8459./8468.
        source_detuning=1/np.hypot(48.8*(1-measured_ratio**2),measured_ratio)
        ac_ratio=8459./8478.
        ac_detuning=1/np.hypot(48.8*(1-ac_ratio**2),ac_ratio)
        print(f"Source two-gap lumped slope {cap_slope*1e15:.3f} fF/T, {nominal*1e3:.3f} mV/T at resonance; carrier factor {source_detuning:.4f} with the vibrometer's 8468 Hz, {ac_detuning:.4f} with the AC fit's 8478 Hz")
        print(f"Driving the approximated mode at 8459 Hz gives {sensitivity*detuning*1e3:.3f} mV/T; if the high mover bias were +10 V the electrode difference would be 7.5 V")
    return r


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device',default='cpu')
    run(p.parse_args().device)
