"""Three-axis AMR head design for ±60 µT, 1 nT/√Hz, 1 degree and 150 mW."""
import argparse
import numpy as np
from scipy.optimize import least_squares, brentq
import atomsim as am
from amr_bridge import STRIP, BRIDGE

# Four strip groups per arm, two series pairs in parallel, maintain arm R.
FILM=dict(STRIP,strips_per_arm=64)
ANGLES=np.array([[.25,-.12],[-.32,.18],[.21,.14]])
SPAN=5.
RATE=400.  # Complete set/reset measurements per second.
RNG=np.random.default_rng(4767)


def directions(angles):
    rows=np.eye(3)
    for i,(a,b) in enumerate(np.deg2rad(np.reshape(angles,(3,2)))):
        rows[i,(i+1)%3]=np.tan(a)
        rows[i,(i+2)%3]=np.tan(b)
    return rows/np.linalg.norm(rows,axis=1)[:,None]


HEAD=dict(sensitive_axes=directions(ANGLES).tolist(),easy_axes=np.roll(np.eye(3),-1,axis=0).tolist(),
          gains=[1800.,1806.,1790.],gain_tc=[-600e-6,-650e-6,-550e-6],
          offsets=[.002,-.0015,.0007],offset_tc=[4e-6,-3e-6,5e-6],
          bits=16,adc_span=SPAN,sample_rate=RATE,input_noise=3e-9,
          adc_rms=SPAN/(2*np.sqrt(2))*10**(-93/20))


def observe(vectors,temp,device):
    resistance_ratio=1+.0025*(temp-20)
    strip=dict(FILM,r0=FILM['r0']*resistance_ratio,delta_r=FILM['delta_r']*resistance_ratio)
    return am.magnetic_head(strip,dict(BRIDGE,temperature=temp+273.15),HEAD,vectors,device=device)


def sphere(n):
    v=RNG.normal(size=(n,3))
    return v/np.linalg.norm(v,axis=1)[:,None]


def calibrate(b,volts):
    # Three scales V/uT, six mounting angles in degrees and three offsets in V.
    def residual(p):
        return (b@directions(p[3:9]).T*p[:3]+p[9:]-volts).ravel()
    return least_squares(residual,np.r_[[.02]*3,np.zeros(9)],x_scale="jac").x


def recover(v,p):
    return np.linalg.solve(directions(p[3:9]),((v-p[9:])/p[:3]).T).T


def distortion(known,recovered):
    error=np.linalg.norm(recovered-known,axis=1)*1000
    angle=np.rad2deg(np.arctan2(np.linalg.norm(np.cross(recovered,known),axis=1),
                               np.sum(recovered*known,axis=1)))
    return np.sqrt(np.mean(error**2)),np.max(error),np.max(angle)


def disturbance(distance,device):
    # Complete 5 cm square torquer winding, 100 turns, 0.8 A: 0.20 A m².
    winding=dict(paths=[am.magnetics.rectangle([0,0,0],[.05,0,0],[0,.05,0])],
                 wire_radius=.0002,turns=100,current=.8)
    grid={a:[d-.001,d+.001] for a,d in zip('xyz',[0,0,distance])}
    r=am.magnetostatic(dict(grid=grid,bodies=[]),windings=[winding],device=device)
    return np.linalg.norm(r.B.squeeze())


def run(device):
    axes=directions(ANGLES)
    errors=np.degrees(np.arcsin((axes@axes.T)[np.triu_indices(3,1)]))
    print("Precalibration pairwise departures from 90 degrees:",np.round(-errors,5))
    # IGRF-14, 2025 degree-one magnetic equator and pole at 400 km.
    equator=np.linalg.norm([-29350.,-1410.3,4545.5])*(6371.2/6771.2)**3/1000
    btrain=sphere(200)*50
    btest=sphere(500)*np.linspace(equator,2*equator,500)[:,None]
    print(f"400 km degree-one field {equator:.3f} to {2*equator:.3f} uT")
    cal=calibrate(btrain,np.array(observe(btrain*1e-6,20,device).sample_voltage))
    print('20 C fit (V/uT, deg, V):',np.array2string(cal,precision=8,separator=', '))
    worst_noise=0.
    for temp in [-40,20,85]:
        r=observe(btest*1e-6,temp,device)
        v=np.asarray(r.sample_voltage)
        local=calibrate(btrain,np.array(observe(btrain*1e-6,temp,device).sample_voltage))
        print(f"{temp:+} C V/uT {r.scale*1e-6}, offsets mV {r.offset_voltage*1e3}, noise nT/sqrt(Hz) {r.noise_density*1e9}")
        for name,p in [('20 C calibration',cal),('temperature calibration',local)]:
            rms,peak,angle=distortion(btest,recover(v,p))
            print(f"  {name}: {rms:.3f} nT vector RMS, {peak:.3f} nT max, {angle:.6f} deg max")
        # Axial extremes and all corners prove readout fits the converter.
        corners=np.array(np.meshgrid(*[[-60.,60.]]*3)).reshape(3,-1).T
        rails=observe(corners*1e-6,temp,device).codes
        print("  ADC extreme corner codes",np.min(rails),np.max(rails))
        assert np.min(rails)>0 and np.max(rails)<65535
        worst_noise=max(worst_noise,np.max(r.noise_density))
    # Physical, demodulated cross-field effect using sensor x and its easy axis.
    def diff(cross):
        # Read the continuous bridge here to resolve the small effect beneath one LSB.
        local=[[cross,30e-6,0.],[cross,-30e-6,0.]]
        vp=am.amr(FILM,BRIDGE,local,device=device).bridge_voltage
        vm=am.amr(FILM,dict(BRIDGE,reversed=True),local,device=device).bridge_voltage
        return np.diff(vp-vm)[0]
    print(f"Demodulated sensitivity shift from 60 uT along easy axis: {(diff(60e-6)/diff(0)-1)*1e6:.3f} ppm")
    b=disturbance(.5,device)
    quiet=np.min(observe([[0,0,0]],-40,device).noise_density)  # 1 Hz equivalent bandwidth
    boom=brentq(lambda d:disturbance(d,device)-quiet,.5,15)
    print(f"0.2 A m² torquer at 0.5 m: {b*1e9:.3f} nT, minimum axial spacing {boom:.3f} m for {quiet*1e9:.4f} nT rms")
    # 5 V bridge supply, cold gives the highest bridge current. Driver energy
    # includes all twelve two-ohm straps, 2 us pulses at +/-1 A, 2 per pair.
    pbridge=3*25/((FILM['r0']+FILM['delta_r']/2)*.85)
    pstrap=12*2.*1.**2*2e-6*2*RATE
    power=(pbridge+pstrap+3*.008+3*.0007+.015)/.90
    print(f"Cold input power {power*1e3:.2f} mW (bridges {pbridge*1e3:.2f}, straps {pstrap*1e3:.2f}, amplifiers 24, ADC 2.1, control/ref 15, 90% conversion)")
    assert worst_noise<1e-9 and np.max(abs(errors))<1 and power<.150
    return cal


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device',default='cpu')
    run(p.parse_args().device)
