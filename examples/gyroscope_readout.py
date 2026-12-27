"""A packaged rate gyroscope with automatic drive control and I/Q detection."""
import numpy as np

import atomsim as am
import gyroscope as layout

KB = 1.380649e-23
UM = 1e-6
BIAS = 5.0
CF = 0.2e-12
RF = 1e10
SWING = 0.1*UM


def structure(imperfect, device="cpu"):
    spring_error, gap_error = (-0.3*UM, 0.015*UM) if imperfect else (0., 0.)
    si = am.materials.library("silicon", tc_stiffness=[-60e-6, 0.0], loss_factor=0.001)
    model = layout.gyroscope(20*UM, 8.34*UM, spring_error=spring_error, gap_error=gap_error, silicon=si)
    half = layout.LE/2
    films = []
    for axis in ("x", "y"):
        other = "y" if axis=="x" else "x"
        for sign in (-1, 1):
            side = "+" if sign==1 else "-"
            gap = layout.G + (gap_error if axis=="y" and sign==1 else 0.0)
            region = am.where(**{axis: sign*layout.A/2, other: (-half,half)}, material=si.name)
            films.append(am.SqueezeFilm(region, axis+side, gap))
    under = am.where(x=(-layout.A/2,layout.A/2), y=(-layout.A/2,layout.A/2), z=0, material=si.name)
    rom = layout.reduce(model, device=device, temperature=298.15, pressure=1000., pressures=[100.,1000.,10000.],
                        planar=am.where(x=0,y=0,material=si.name), film=films, slide=[am.SlideFilm(under, "z-", 4*UM)], thermoelastic=True)
    return model, rom


def center_shapes(rom):
    return np.asarray(rom.planar["pickup"])


def carrier_net(rom, rate=0., tune=0., temp=298.15):
    sub = am.circuits.rom_netlist(rom, name="gyro")
    # Both sense electrodes sit at the tuning potential; keep their amplifier
    # inputs and outputs referenced to it so the feedback resistors carry no DC.
    return sub + f"""
Vm tm 0 {BIAS}
Vd dp 0 ac 1
Ed dn 0 dp 0 -1
Vt tune 0 {-tune}
Ep op tune tune sp 1e7
Cp op sp {CF}
Rp op sp {RF}
En on tune tune sn 1e7
Cn on sn {CF}
Rn on sn {RF}
Eo out 0 op on 1
Vw wz 0 {rate}
X1 tm tm dp dn sp sn 0 0 wz gyro tdev={temp}
"""


def mode_stiffness(rom, temp):
    env = rom.loss_budget
    tc = np.array([m["tcf"] for m in env["modes"]])
    return np.asarray(rom.meta["lambda"])*(1+tc*(temp-env["temperature"]))**2


def normalized_output(rom, sweep, stiffness):
    modal = np.array([sweep[f"v(x1.d{i})"]/k for i,k in enumerate(stiffness)])
    x, y = center_shapes(rom) @ modal
    return sweep["v(out)"]*SWING/x, x, y


def locked_frequency(rom, tune, temp):
    """Steady-state PLL condition: the drive velocity is in phase with force."""
    import electronsim as es
    ckt = es.Circuit(carrier_net(rom, tune=tune, temp=temp))
    k = mode_stiffness(rom, temp)
    f0 = np.sqrt(k[0])/(2*np.pi)
    sweep = ckt.ac("lin", 501, f0*0.97, f0*1.005)
    _, x, _ = normalized_output(rom, sweep, k)
    peak = np.argmax(abs(x))
    # Bracket the quadrature crossing nearest the amplitude maximum.
    flips = np.flatnonzero(np.signbit(x.real[1:])!=np.signbit(x.real[:-1]))
    if not len(flips):
        raise ValueError("drive resonance lies outside the PLL capture range")
    i = flips[np.argmin(abs(flips-peak))]
    lo, hi = sweep.frequency[i:i+2]
    for _ in range(24):
        mid = (lo+hi)/2
        probe = ckt.ac("lin",1,mid,mid)
        if np.signbit(normalized_output(rom,probe,k)[1][0].real)==np.signbit(x[i].real):
            lo = mid
        else:
            hi = mid
    return (lo+hi)/2


def response(rom, rate, fd, tune=0., temp=298.15):
    import electronsim as es
    sweep = es.Circuit(carrier_net(rom, rate, tune, temp)).ac("lin",1,fd,fd)
    out, x, y = normalized_output(rom, sweep, mode_stiffness(rom,temp))
    return out[0], x[0], y[0]


def axes(rom, tune, temp):
    # Stiffness and velocity coupling in displacement coordinates at the mass centre.
    h = center_shapes(rom)
    transform = np.linalg.inv(h)
    v = np.array([BIAS, BIAS, 0., 0., -tune, -tune])
    s = 1+rom.loss_budget["expansion"]*(temp-rom.loss_budget["temperature"])
    softening = 0.5*np.einsum("j,ijk,k->i",v,rom.d2capacitance,v)/s
    k = np.asarray(rom.planar["stiffness"]) + transform.T @ np.diag(mode_stiffness(rom,temp)-rom.meta["lambda"]-softening) @ transform
    mass = np.asarray(rom.planar["mass"])
    return k,mass,rom.planar["coriolis_z"]


def characterize(rom, tune=0., temp=298.15, full_scale=100.):
    import electronsim as es
    fd = locked_frequency(rom,tune,temp)
    w = 2*np.pi*fd
    zero, x, _ = response(rom,0.,fd,tune,temp)
    pos = response(rom,1.,fd,tune,temp)[0]
    neg = response(rom,-1.,fd,tune,temp)[0]
    scale = (pos-neg)/2
    rates = np.radians(np.linspace(-full_scale,full_scale,11))
    readings = np.array([((response(rom,r,fd,tune,temp)[0]-zero)/scale).real for r in rates])
    err = max(abs(readings-rates))/rates[-1]
    ckt = es.Circuit(carrier_net(rom,0.,tune,temp))
    noise = ckt.noise("v(out)","vd","lin",1,fd,fd)
    mpsd = sum(noise[f"onoise(x1.r{i}:thermal)"][0] for i in range(2))
    mech = np.sqrt(2*mpsd)/abs(scale)
    electronics = np.sqrt(2*max(0.,noise["onoise"][0]-mpsd))/abs(scale)
    k,m,g = axes(rom,tune,temp)
    qrate = (k[1,0]-w*w*m[1,0])/(2*w*g)
    return dict(frequency=fd, scale=scale, zero=zero, quadrature=(zero/scale).imag, bias=(zero/scale).real,
                quadrature_reference=qrate, nonlinear=err, mechanical=mech, electronics=electronics,
                drive_voltage=SWING/abs(x))


def oscillator(rom, rate, fd, scale, voltage, temp=298.15, cutoff=100.):
    """Self oscillator, energy detector, amplitude servo and two synchronous detectors."""
    import electronsim as es
    h = center_shapes(rom)[0]/SWING
    k = mode_stiffness(rom,temp)
    w = 2*np.pi*fd
    sig = np.sign((1j*response(rom,0,fd,temp=temp)[1]).real)
    x = "+".join(f"({a/b:.12e})*v(x1.d{i})" for i,(a,b) in enumerate(zip(h,k)))
    vel = "+".join(f"({a/w:.12e})*i(x1.v{i}q)" for i,a in enumerate(h))
    cs, sn = np.cos(np.angle(scale)), np.sin(np.angle(scale))
    base = carrier_net(rom,rate,temp=temp).replace("Vd dp 0 ac 1","")
    # A short start-up burst precedes free oscillation. The controller senses
    # the two quadrature components of motion. Its integral trims the gain.
    net = base + front_end_noise() + f"""
Bx mon 0 V = {x}
Bv vel 0 V = {vel}
Be err 0 V = 1-v(mon)*v(mon)-v(vel)*v(vel)
Bint 0 ctrl I = 25*v(err)
Cint ctrl 0 1
Rleak ctrl 0 1g
Bdrive dp 0 V = {sig*voltage:.12e}*limit(1+0.8*v(err)+v(ctrl),0,5)*v(vel)+if(time<{0.001},0.25*sin({w:.12e}*time),0)
Br mixr 0 V = v(flicker)+2*v(out)*(({cs:.12e})*v(mon)+({sn:.12e})*v(vel))
Bq mixq 0 V = 2*v(out)*(({cs:.12e})*v(vel)-({sn:.12e})*v(mon))
Rlr mixr rate 1k
Clr rate 0 {1/(2*np.pi*cutoff*1e3):.12e}
Rlq mixq quad 1k
Clq quad 0 {1/(2*np.pi*cutoff*1e3):.12e}
"""
    return es.Circuit(net), net


def bandwidth(rom, fd, tune, temp=298.15, cutoff=None):
    """Two-sideband rate response of a synchronously demodulated carrier."""
    w = 2*np.pi*fd
    k,m,_ = axes(rom,tune,temp)
    inv = np.linalg.inv(center_shapes(rom))
    b = []
    for row in rom.loss_budget["modes"]:
        j = rom.loss_budget["pressures"].index(rom.loss_budget["pressure"])
        b.append(row["damping"][j]*np.exp(row["tc_damping"][j]*(temp-rom.loss_budget["temperature"])))
    damping = (inv.T@np.diag(b)@inv)[1,1]
    def tf(v):
        return 1/(k[1,1]-m[1,1]*v*v+1j*damping*v)
    offset = np.geomspace(0.001,fd/2,3500)
    side = 2*np.pi*offset
    gain = abs((tf(w+side)/tf(w)+np.conj(tf(w-side)/tf(w)))/2)
    if cutoff is not None:
        gain /= np.sqrt(1+(offset/cutoff)**2)
    select = np.flatnonzero(gain <= 1/np.sqrt(2))
    i = select[0]
    return float(np.interp(1/np.sqrt(2),gain[i-1:i+1][::-1],offset[i-1:i+1][::-1]))


def matching(rom):
    # Symmetric sense tuning on a perfect mask. A common voltage changes the
    # squared natural frequencies in proportion to the measured C curvature.
    def split(tune):
        k,m,_ = axes(rom,tune,298.15)
        return k[1,1]/m[1,1]-k[0,0]/m[0,0]
    lo,hi = 0.,1.
    while split(hi)*split(lo) > 0:
        hi *= 2
        if hi>1e3:
            raise ValueError("sense tuning cannot close this split")
    for _ in range(50):
        mid = (lo+hi)/2
        if split(mid)*split(lo)>0:
            lo=mid
        else:
            hi=mid
    return (lo+hi)/2


def front_end_noise():
    # Equivalent input pair of the post-demodulation amplifier. Matched DC
    # junction currents cancel. Shot noise and 1/f current noise are independent.
    return """
Vplus bp 0 0.45
Vminus bn 0 0.45
Dplus bp 0 inputpair
Dminus bn 0 inputpair
.model inputpair d(is=1e-14 kf=1e-15 af=1)
Hplus fl1 0 Vplus 2000
Hminus flicker fl1 Vminus -2000
"""


def noise_record(scale, mechanical, electronics, duration=512., fs=128., seed=41):
    """Baseband noise after carrier translation; include readout amplifier flicker."""
    import electronsim as es
    # The two independent white sources have the one-sided densities found
    # at the carrier, including both translated sidebands.
    white1 = abs(scale)*mechanical
    white2 = abs(scale)*electronics
    net = front_end_noise() + f"""
Rm nm 0 1k
Re ne 0 1k
Bsum vraw 0 V = {white1/np.sqrt(4*KB*300.15*1e3):.12e}*v(nm)+{white2/np.sqrt(4*KB*300.15*1e3):.12e}*v(ne)+v(flicker)
Rlp vraw out 1k
Clp out 0 {1/(2*np.pi*100.*1e3):.12e}
"""
    ckt = es.Circuit(net)
    if not hasattr(ckt,"transient_noise"):
        raise RuntimeError("the Allan record needs electronsim with transient_noise")
    rec = ckt.transient_noise(1/fs,duration,seed=seed,fmin=1/duration,fmax=fs/2)
    rate = np.degrees(rec["v(out)"][1:]/abs(scale))
    factors = np.unique(np.geomspace(1,len(rate)//24,42).astype(int))
    tau,adev,count = am.inertial.allan_deviation(rate,fs,factors)
    # Fit the -1/2 branch and the subsequent zero-slope branch. A minimum
    # outside a plateau does not identify bias instability.
    slope = np.diff(np.log(adev))/np.diff(np.log(tau))
    white = (tau[:-1]>=0.05)&(tau[:-1]<=1)&(abs(slope+0.5)<0.12)
    flat = (tau[:-1]>=1)&(abs(slope)<0.12)
    arw = 60*np.median(adev[:-1][white]*np.sqrt(tau[:-1][white])) if white.any() else None
    bias = 3600*np.median(adev[:-1][flat])/np.sqrt(2*np.log(2)/np.pi) if flat.any() else None
    return dict(rate=rate,tau=tau,adev=adev,count=count,arw=arw,instability=bias,fs=fs)


def perfect_reference(rom,fd,temp=298.15):
    w = 2*np.pi*fd
    k,_,_ = axes(rom,0.,temp)
    # Sense mode transfer in mass-normalized coordinates and differential pickoff.
    h = center_shapes(rom)
    g = abs(rom.coriolis[1][0][2])
    velocity = w*SWING/abs(h[0,0])
    sense = rom.loss_budget["modes"][1]
    b = np.sqrt(rom.meta["lambda"][1])/sense["q"]
    c1 = np.asarray(rom.dcapacitance)[1]
    charge = BIAS*abs(sum(c1[4,j]-c1[5,j] for j in (0,1)))
    gain = charge*w/abs(1/RF+1j*w*CF)
    den = abs(k[1,1]*h[1,1]**2-w*w+1j*w*b)
    return gain*2*g*velocity/den, np.sqrt(8*KB*temp*b)/(2*g*velocity)


def published():
    """Alper, Temiz & Akin (2008), Table II and section IV, near-match operation."""
    import electronsim as es
    mass = 2329*4.6e-3*4.2e-3*100e-6*0.25  # estimated moving silicon fraction
    fd,fs = 4065.,4265.
    qd,qs = 9611.,7284.
    bias,swing = 30.,10e-6
    root = np.sqrt(mass)
    n = 5
    c,dc,d2 = np.zeros((n,n)),np.zeros((2,n,n)),np.zeros((2,n,n))
    for j in range(1,n):
        axis = int(j>=3)
        sign = 1 if j%2 else -1
        cap = (1.2e-12,9.1e-12)[axis]
        # The drive comb changes overlap; the sense fingers close their gaps.
        length = (50e-6,5.6e-6)[axis]
        pair = np.eye(n)[0]-np.eye(n)[j]
        element = np.outer(pair,pair)*cap
        c += element
        dc[axis] += element*sign/(root*length)
        if axis:
            d2[axis] += 2*element/(mass*length**2)
    biased = (2*np.pi*np.array([fd,fs]))**2
    lam = biased+0.5*bias*bias*d2[:,0,0]
    coriolis = np.zeros((2,2,3))
    coriolis[1,0,2],coriolis[0,1,2] = 1.,-1.
    model = {"lambda":lam,"frequencies":np.sqrt(lam)/(2*np.pi),"terminals":["m","dp","dn","sp","sn"],"capacitance":c,
             "dcapacitance":dc,"d2capacitance":d2,"coriolis":coriolis,"participation":[[root,0,0],[0,root,0]]}
    # Measured linewidths refer to the biased frequencies.
    sub = am.circuits.rom_netlist(model,q=np.sqrt(lam/biased)*[qd,qs])
    def bench(rate):
        return es.Circuit(sub+f"""
Vm tm 0 {bias}
Vd dp 0 ac 1
Ed dn 0 dp 0 -1
Ep op 0 0 sp 1e7
En on 0 0 sn 1e7
Rp op sp 1meg
Rn on sn 1meg
Cp op sp 100f
Cn on sn 100f
Eo out 0 op on 1
Vw wz 0 {rate}
X1 tm dp dn sp sn 0 0 wz mems
""")
    zero = bench(0)
    ac = bench(1).ac("lin",1,fd,fd)
    x = ac["v(x1.d0)"][0]/(lam[0]*root)
    scale = abs(ac["v(out)"][0])*swing/abs(x)
    noise = zero.noise("v(out)","vd","lin",1,fd,fd)
    mech = np.sqrt(2*noise["onoise(x1.r1:thermal)"][0])/scale
    elec = np.sqrt(2*max(0.,noise["onoise"][0]-noise["onoise(x1.r1:thermal)"][0]))/scale
    record = noise_record(scale,mech,elec)
    return scale*np.pi/180*1e6/np.sqrt(2),scale*np.pi/180*1e3,record,mech,elec


def closed_readout(rom, calibration, rate, duration=0.20):
    ckt,_ = oscillator(rom,rate,calibration["frequency"],calibration["scale"],calibration["drive_voltage"])
    dt = 1/(96*calibration["frequency"])
    tr = ckt.tran(dt,duration,tmax=dt,uic=True)
    x = tr["v(mon)"]
    t = tr.time
    i = np.flatnonzero((x[:-1]<=0)&(x[1:]>0))[-201:]
    if len(i)<201:
        raise ValueError("drive oscillator failed to sustain 200 cycles")
    crossings = t[i]-x[i]*(t[i+1]-t[i])/(x[i+1]-x[i])
    start,stop = crossings[0],crossings[-1]
    keep = (t>start)&(t<stop)
    def mean(signal):
        y = np.r_[np.interp(start,t,signal),signal[keep],np.interp(stop,t,signal)]
        return np.trapezoid(y,np.r_[start,t[keep],stop])/(stop-start)
    return tr,mean(tr["v(rate)"]),mean(tr["v(quad)"]),np.sqrt(2*mean(x*x))


def run(device="cpu", plot=None):
    from _common import table
    perfect = structure(False,device)[1]
    flawed = structure(True,device)[1]
    p,a = characterize(perfect),characterize(flawed)
    tune = matching(perfect)
    matched = characterize(perfect,tune=tune)
    refs = perfect_reference(perfect,p["frequency"])
    rows = [
        ("ideal scale factor",abs(p["scale"]),refs[0],"V/(rad/s)"),
        ("ideal thermal motion",p["mechanical"],refs[1],"rad/s/rtHz"),
        ("imperfect frequency split",np.diff(flawed.frequencies)[0],None,"Hz"),
        ("structural stiffness coupling",flawed.planar["stiffness"][1][0],None,"N/m"),
        ("sense capacitance imbalance",(flawed.capacitance[0][4]-flawed.capacitance[0][5])*1e15,None,"fF"),
        ("quadrature equivalent rate",np.degrees(a["quadrature"]),np.degrees(a["quadrature_reference"]),"deg/s"),
        ("in-phase zero rate",np.degrees(a["bias"]),None,"deg/s"),
        ("nonlinearity over +/-100 deg/s (carrier linearization)",a["nonlinear"]*1e6,None,"ppm FS"),
        ("thermal motion",np.degrees(a["mechanical"]),None,"deg/s/rtHz"),
        ("charge amplifier noise",np.degrees(a["electronics"]),None,"deg/s/rtHz"),
        ("white ARW (one-sided density / sqrt(2))",60*np.degrees(np.hypot(a["mechanical"],a["electronics"]))/np.sqrt(2),None,"deg/rt h"),
        ("sense tuning beyond the 5 V polarization",tune,None,"V"),
        ("scale gain at match",abs(matched["scale"]/p["scale"]),None,""),
        ("untuned mechanical demodulation bandwidth",bandwidth(perfect,p["frequency"],0),None,"Hz"),
        ("matched mechanical demodulation bandwidth",bandwidth(perfect,matched["frequency"],tune),None,"Hz")]
    for temp in (273.15,298.15,323.15):
        measurement = characterize(flawed,temp=temp)
        phase = np.angle(a["scale"])
        for tracking in (False,True):
            angle = np.angle(measurement["scale"]) if tracking else phase
            sf = (measurement["scale"]*np.exp(-1j*angle)).real
            zr = (measurement["zero"]*np.exp(-1j*angle)).real
            label = ("tracked" if tracking else "held")+f" at {temp:g} K"
            rows += [(label+" scale",sf,None,"V/(rad/s)"),(label+" offset",np.degrees(zr/sf),None,"deg/s")]
    tr,rate,_,amp = closed_readout(perfect,p,1.)
    rows += [("self-oscillator swing / set point",amp,1.,""),
             ("demodulated constant rate after settling",rate/abs(p["scale"]),1.,"rad/s"),
             ("untuned bandwidth with output filter",bandwidth(perfect,p["frequency"],0,cutoff=100),None,"Hz"),
             ("matched bandwidth with output filter",bandwidth(perfect,matched["frequency"],tune,cutoff=100),None,"Hz")]
    # Fit terminal gain and offset to the full nonlinear oscillator at both
    # ends. Report the largest interior departure from this straight line.
    rates = np.radians([-100.,-50.,0.,50.,100.])
    volts = np.array([closed_readout(flawed,a,r)[1] for r in rates])
    gain = (volts[-1]-volts[0])/(rates[-1]-rates[0])
    departure = volts-(volts[0]+gain*(rates-rates[0]))
    rows += [("full nonlinear readout scale",gain,None,"V/(rad/s)"),
             ("full nonlinear readout departure over +/-100 deg/s",1e6*max(abs(departure))/abs(gain*rates[-1]),None,"ppm FS")]
    rec = noise_record(a["scale"],a["mechanical"],a["electronics"])
    for key,unit in (("arw","deg/rt h"),("instability","deg/h")):
        if rec[key] is not None:
            rows.append(("Allan "+key,rec[key],None,unit))
    raw,system,reference,_,_ = published()
    rows += [("published device raw RMS sensitivity",raw,224.,"uV/(deg/s)"),
             ("published device output with unity post gain",system,22.2,"mV/(deg/s)")]
    if reference["arw"] is not None:
        rows.append(("published device Allan ARW (reported upper bound)",reference["arw"],0.115,"deg/rt h"))
    if reference["instability"] is not None:
        rows.append(("published device bias instability",reference["instability"],14.3,"deg/h"))
    table("Vibratory gyroscope",rows)
    print("Averaging time (s), overlapping Allan deviation (deg/s)")
    for t,sigma in zip(rec["tau"],rec["adev"]):
        print(f"{t:10.5g} {sigma:12.6g}")
    if plot:
        import matplotlib.pyplot as plt
        fig,ax = plt.subplots(1,2,figsize=(9,3.5),layout="constrained")
        ax[0].plot(tr.time[::80]*1e3,tr["v(rate)"][::80]/abs(p["scale"]))
        ax[0].set(xlabel="Time (ms)",ylabel="Indicated rate (rad/s)")
        ax[1].loglog(rec["tau"],rec["adev"],".-")
        ax[1].set(xlabel="Averaging time (s)",ylabel="Allan deviation (deg/s)")
        fig.savefig(plot)
        plt.close(fig)
    return rows


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--device",default="cpu")
    parser.add_argument("--plot")
    args = parser.parse_args()
    run(args.device,args.plot)
