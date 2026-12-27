"""A radial thermopile membrane and its output during an infrared horizon crossing."""
import argparse
from functools import lru_cache

import numpy as np
import atomsim as am
from _common import table

U, KB, SIGMA, T0 = 1e-6,1.380649e-23,5.670374419e-8,298.15
RADIUS, HOT, PAIRS = 600*U,70*U,90
AREA, ETA = np.pi*RADIUS**2,.8
# Effective strip width and Al thickness are process assumptions. Poly-Si
# thickness and hot-junction circle are from Liang et al. (2021).
WIDTH = 4*U
THICK = np.array([.8,.5])*U
K_LEG = np.array([30.,237.])
RHO_E = np.array([6.55,.03])*1e-6
SEEBECK = np.array([105.76,-1.66])*1e-6
VOL_CP = np.array([2329*700,2700*900])
FS, FOV, APERTURE, TRANSMISSION = 1000.,2.,.025,.65


@lru_cache
def electrical(device):
    # Unfold a series pair at its hot junction. One brick cross-section;
    # rescale conductivities for actual strip areas to preserve G and R.
    length = RADIUS-HOT
    area = WIDTH*THICK[0]
    m = am.Model(cell=[length/8,WIDTH,THICK[0]])
    for i,name in enumerate(("poly","al")):
        scale = WIDTH*THICK[i]/area
        leg = am.Material(name,conductivity=scale/RHO_E[i],seebeck=[SEEBECK[i],0],
                          thermal_conductivity=scale*K_LEG[i],density=2300.,heat_capacity=700.)
        m.add(am.Box([i*length,0,0],[(i+1)*length,WIDTH,THICK[0]]),leg)
    m.set_grid(np.linspace(0,2*length,17),[0,WIDTH],[0,THICK[0]])
    cold,hot,end = [am.where(x=v) for v in (0.,length,2*length)]
    bcs = [am.FixedTemperature(cold,T0),am.FixedTemperature(end,T0),am.FixedTemperature(hot,T0+1)]
    ref = am.Terminal("reference",cold)
    oc = am.thermoelectric(m,[ref,am.Terminal("output",end,floating=True)],bcs,initial=T0,device=device)
    test = am.thermoelectric(m,[ref,am.Terminal("output",end,.001)],
                             [am.FixedTemperature(am.Region(),T0)],initial=T0,device=device)
    return PAIRS*abs(oc.terminal_voltage[1]), PAIRS*.001/test.currents[1]


def membrane(pressure,device="cpu",rings=60):
    """Axisymmetric radial finite volumes, linearized at the frame temperature."""
    if pressure<0:
        raise ValueError("package pressure must be nonnegative")
    seebeck,resistance = electrical(device)
    edges = np.linspace(0,RADIUS,rings+1)
    r = (edges[1:]+edges[:-1])/2
    dr = RADIUS/rings
    area = np.pi*np.diff(edges**2)
    # A 1.6 um oxide and 0.4 um nitride film make a continuous diaphragm.
    sheet_k = 1.6*U*1.4 + .4*U*3
    sheet_c = 1.6*U*2200*730 + .4*U*3100*700
    legs = (edges[1:]>=HOT)*PAIRS
    g = (2*np.pi*edges[1:]*sheet_k+legs*WIDTH*np.dot(THICK,K_LEG))/dr
    g[-1] *= 2  # prescribed frame is half a cell from the last center
    cap = area*sheet_c+(r>=HOT)*PAIRS*dr*WIDTH*np.dot(THICK,VOL_CP)
    # Nitrogen temperature-jump model with full accommodation at each face.
    # Both sides see isothermal walls 200 um away at T0.
    hgas = .026*pressure/(200*U*pressure + 4*68e-9*101325.)
    hrad = 4*ETA*SIGMA*T0**3
    stiffness = np.diag(g+np.r_[0,g[:-1]]+2*(hgas+hrad)*area)
    stiffness -= np.diag(g[:-1],1)+np.diag(g[:-1],-1)
    root = np.sqrt(cap)
    rate,vec = np.linalg.eigh(stiffness/np.outer(root,root))
    modes = vec/root[:,None]
    pickup = np.array([np.interp(HOT,r,col) for col in modes.T])
    heat = (ETA*area/AREA)@modes
    weights = seebeck*pickup*heat/rate
    rv = sum(weights)
    # Time at which the hot-junction step reaches 1-1/e of its final value.
    lo,hi = 0.,12/rate[0]
    for _ in range(48):
        mid = (lo+hi)/2
        if weights@np.exp(-rate*mid)>rv/np.e:
            lo = mid
        else:
            hi = mid
    import electronsim as es
    # Output voltage noise of the thermopile resistance measured by a buffer.
    net = f"Vref source 0 ac 1\nRlegs source signal {resistance}\nEin out 0 signal 0 1\n.temp {T0-273.15}"
    noise = es.Circuit(net).noise("v(out)","vref","lin",1,1,1)
    johnson = np.sqrt(noise["onoise(rlegs:thermal)"][0])
    fluct = np.sqrt(4*KB*T0**2*np.sum(pickup**2/rate))*seebeck
    nep = np.hypot(johnson,fluct)/rv
    return dict(rate=rate,weights=weights,pickup=seebeck*pickup,responsivity=rv,tau=(lo+hi)/2,
                resistance=resistance,johnson=johnson,fluctuation=fluct,nep=nep,detectivity=100*np.sqrt(AREA)/nep)


def band_radiance(temperature):
    h,c = 6.62607015e-34,299792458.
    wavelength = np.linspace(14*U,16.25*U,501)
    radiance = 2*h*c*c/wavelength**5/np.expm1(h*c/(wavelength*KB*temperature))
    return np.trapezoid(radiance,wavelength)


def crossing(detector,speed,seed=17):
    """Rectangular angular field with a straight limb, sampled at 1 kHz."""
    if speed<=0:
        raise ValueError("sweep speed must be positive")
    angle = np.deg2rad(FOV)/2
    solid_angle = 4*np.arctan(np.tan(angle)**2/np.sqrt(1+2*np.tan(angle)**2))
    power = (band_radiance(220.)-band_radiance(3.))*np.pi*(APERTURE/2)**2*solid_angle*TRANSMISSION
    margin = FOV/(2*speed)+8*detector["tau"]+.05
    t = np.arange(-np.ceil(margin*FS),np.ceil(margin*FS)+1)/FS
    fill = np.clip(.5+(t-.5/FS)*speed/FOV,0,1)
    decay = np.exp(-detector["rate"]/FS)
    drive = -np.expm1(-detector["rate"]/FS)*detector["weights"]*power
    thermal_sd = np.sqrt(KB*T0**2*(1-decay**2))
    rng = np.random.default_rng(seed)
    modal = np.zeros(len(decay))
    thermal = rng.normal(0,np.sqrt(KB)*T0,len(decay))
    clean,noisy = np.empty(len(t)),np.empty(len(t))
    for i,f in enumerate(fill):
        modal = modal*decay+drive*f
        thermal = thermal*decay+thermal_sd*rng.normal(size=len(decay))
        clean[i] = modal.sum()
        noisy[i] = clean[i]+detector["pickup"]@thermal+detector["johnson"]*np.sqrt(FS/2)*rng.normal()
    threshold = power*detector["responsivity"]/2
    def error(y):
        j = np.flatnonzero((y[:-1]<threshold)&(y[1:]>=threshold))[0]
        return speed*(t[j]+(threshold-y[j])/(y[j+1]-y[j])/FS)
    return t,clean,noisy,error(clean),error(noisy)


def published(d):
    return [("voltage responsivity",d["responsivity"],34.2,"V/W"),("time to 63.2%",1e3*d["tau"],26.9,"ms"),
            ("specific detectivity",d["detectivity"],1.02e8,"Jones"),("series resistance",d["resistance"]/1e3,199.3,"kOhm")]


def run(device="cpu",plot=None):
    print("Package Pa    V/W      ms      kOhm   Johnson nV/rtHz   NEP nW/rtHz    D* Jones")
    for p in (0.,10.,1000.,101325.):
        d = membrane(p,device)
        print(f"{p:9g} {d['responsivity']:8.3f} {d['tau']*1000:8.3f} {d['resistance']/1000:8.2f} "
              f"{d['johnson']*1e9:12.3f} {d['nep']*1e9:12.4f} {d['detectivity']:12.4g}")
    table("Circular polysilicon/aluminum detector in nitrogen",published(d))
    d = membrane(1000.,device)
    print(f"CO2-band radiance at 220 K: {band_radiance(220.):.5f} W/(m2 sr)")
    traces = []
    for rate in (2.,10.,30.):
        t,clean,noisy,lag,error = crossing(d,rate)
        print(f"{rate:g} deg/s: noiseless {lag:.4f} deg, sampled {error:.4f} deg, plateau {clean[-1]*1e6:.3f} uV")
        samples = [crossing(d,rate,seed)[-1] for seed in range(64)]
        print(f"  64 sampled crossings: mean {np.mean(samples):.4f} deg, standard deviation {np.std(samples,ddof=1):.4f} deg")
        traces.append((rate,t,clean,noisy))
    if plot:
        import matplotlib.pyplot as plt
        fig,axes = plt.subplots(1,2,figsize=(9,3.6),layout="constrained")
        for rate,t,clean,noisy in traces:
            axes[0].plot(t*rate,clean*1e6,label=f"{rate:g}°/s")
        rate,t,clean,noisy = traces[1]
        axes[1].plot(t*rate,noisy*1e6,lw=.7,color="#738596",label="sampled")
        axes[1].plot(t*rate,clean*1e6,color="#175680",label="mean")
        for ax in axes:
            ax.set(xlabel="Angle from geometric limb (degrees)",ylabel="Detector output (µV)",xlim=(-2,3))
            ax.axvline(0,color=".65",lw=.7)
            ax.legend()
        fig.savefig(plot)
        plt.close(fig)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device",default="cpu")
    parser.add_argument("--plot")
    args = parser.parse_args()
    run(args.device,args.plot)
