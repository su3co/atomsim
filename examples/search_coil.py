"""Kang et al.'s 200 mm search-coil rod with loaded amplifier noise."""
import argparse
import numpy as np
import atomsim as am

MU0=4*np.pi*1e-7


def run(device):
    diameter=.00635
    radius=(.0085+.012)/4
    paths=am.magnetics.solenoid([0,0,0],radius,.15,60,segments=24)
    w=dict(paths=paths,turns=200,wire_radius=.000127/2)
    for n,nz,pad in [(4,51,0),(8,81,4),(12,129,6)]:
        grid={axis:((np.arange(-pad,count+pad+1)/count-.5)*length).tolist()
              for axis,length,count in zip("xyz",[diameter,diameter,.2],[n,n,nz])}
        model=dict(grid=grid,bodies=[dict(am.Cylinder([0,0],diameter/2,[-.1,.1]),material="rod")],
                   materials={"rod":{"magnetic":{"permeability":400000.}}})
        r=am.magnetostatic(model,applied=[0,0,1],windings=[w],device=device)
        rod=r.magnetic_bodies['rod']
        mu_app=400000./399999.*rod['moment'][2]/rod['volume']
        area=r.incremental_area[0][2]
        inductance=r.incremental_inductance[0][0]
        print(f"{n} x {n} x {nz} rod: mean B/(mu0 Happ) {mu_app:.5g}, {area:.6g} m2-turn, {inductance:.5g} H")
    resistance=1.724e-8*(12000*2*np.pi*radius)/(np.pi*w['wire_radius']**2)
    capacitance=1/((2*np.pi*23700)**2*.096)
    print(f"Apparent permeability (volume mean) {mu_app:.5g}, area-turns {area:.6g} m2, coil R {resistance:.5g} ohm L {inductance:.5g} H C {capacitance*1e12:.5g} pF")
    print(f"Unloaded resonance {1/(2*np.pi*np.sqrt(inductance*capacitance)):.4g} vs measured 2600 Hz")
    frequencies=np.array([10.,100.,500.,1000.,10000.,20000.])
    measured=np.array([.20,.014,.013,.014,.015,.019])
    coil=dict(area=area,inductance=inductance,resistance=resistance,capacitance=capacitance,
              load=2400.,temperature=293.15,voltage_noise=1.1e-9,current_noise=1.7e-12)
    def budget(coil):
        return am.search_coil(coil,frequencies,device=device)
    result=budget(coil)
    # TI specifies both inputs at 10 Hz as well as at 1 kHz.
    low=budget(dict(coil,voltage_noise=2e-9,current_noise=3.2e-12))
    noise=np.array(result.noise_density,copy=True)
    noise[0]=low.noise_density[0]
    spreads=[""," +/- 0.019"," +/- 0.013"," +/- 0.014"," +/- 0.015",""]
    for f,z,n,ref,spread in zip(frequencies,result.transfer,noise,measured,spreads):
        print(f"{f:6.0f} Hz  {np.linalg.norm(z):.5g} V/T, {1e12*n:.5g} vs {ref:g}{spread} pT/sqrt(Hz), {100*(n*1e12/ref-1):+.2f}%")
    for label,change in [('measured R',dict(resistance=534.)),('half C',dict(capacitance=capacitance/2)),
                         ('open load',dict(load=1e12)),('zero preamp noise',dict(current_noise=0.,voltage_noise=0.)),
                         ('winding thermal only',dict(load=1e20,current_noise=0.,voltage_noise=0.))]:
        print(f"{label}: 1 kHz {budget(dict(coil,**change)).noise_density[3]*1e12:.5g} pT/sqrt(Hz)")
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device',default='cpu')
    run(p.parse_args().device)
