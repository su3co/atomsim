"""One-axis static Earth sensor with Earth, space and two limb thermopiles."""
import numpy as np
import atomsim as am
from thermopile_horizon import membrane, RADIUS, T0, ETA, KB
from _common import device

# Jalink, Davis & Dodgen (1972), NASA TN D-6616, Fig. 5. Approximate
# graphical readings, in W/(m² sr) integrated over 14.0–16.3 µm.
HEIGHT = np.array([-25,0,10,15,20,25,30,35,40,45,50,55,60,65,70])
RADIANCE = {
    "standard": [5.28,5.32,5.37,5.40,5.31,4.98,4.23,3.32,2.48,1.54,.87,.43,.21,.06,0],
    "summer": [6.89,6.92,7.,7.07,7.02,6.59,5.98,5.10,3.91,2.55,1.36,.70,.31,.11,0],
    "winter": [4.26,4.31,4.35,4.28,4.02,3.64,3.15,2.08,1.40,.88,.53,.28,.15,.04,0],
}
# Jenoptik, Featured optic products (2019), p. 91, coated Ge window.
FILTER_WAVE = np.arange(14.,16.26,.125)
TRANSMISSION = .01*np.array([51,72,81,82,81,79,77,75,76,76,74,69,60,57,57,58,59,54,46])
EARTH, FOCAL, PUPIL = 6371., .0254, .90*.0127  # km; focal length and clear diameter in m


def film(wave):
    """Independent cubic approximations of the 300 K dielectric functions.
    Fit to Cataldo & Wollack, NASA/TM-20205007162, Table 1 over 13.8–16.43 µm.
    Front to back: 0.4 µm passivation nitride and 1.6 µm support oxide.
    """
    wave = np.asarray(wave)
    if np.any((wave<14.)|(wave>16.3)):
        raise ValueError("absorber fit is for the 14–16.3 µm band")
    x = wave-15.
    poly = np.polynomial.polynomial.polyval
    nitride = poly(x,[9.02286,-1.24354,.30421,-.06493])+1j*poly(x,[1.36878,-.44205,.38255,-.11599])
    oxide = poly(x,[2.49037,-.32638,.03766,-.00378])+1j*poly(x,[.33447,.08105,.02480,-.01624])
    return am.optics.film_absorptance(wave*1e-6,[(np.sqrt(nitride),.4e-6),(np.sqrt(oxide),1.6e-6)])


def band_efficiency():
    # The profiles give band-integrated radiance. Use a common 220 K spectral
    # shape only to apportion it within that band. Keep the denominator over
    # the publication band when truncating the instrument band at 16.25 µm.
    def spectrum(w):
        return w**-5/np.expm1(14387.769/(220*w))
    w = np.linspace(14,16.25,301)
    full = np.linspace(14,16.3,301)
    window = np.interp(w,FILTER_WAVE,TRANSMISSION)
    surface_r = ((2.4-1)/(2.4+1))**2  # assumed ZnSe index, first-pass rays
    return (1-surface_r)**2*np.trapezoid(spectrum(w)*film(w)*window,w)/np.trapezoid(spectrum(full),full)


def channels(altitude, tilt, season, conversion, mount_altitude=None):
    """Integrate over each circular acceptance cone with equal solid-angle weights."""
    if altitude<=70:
        raise ValueError("observer must be above the tabulated atmosphere")
    orbit = altitude if mount_altitude is None else mount_altitude
    boresight = np.arcsin((EARTH+35)/(EARTH+orbit))
    cant = np.deg2rad(np.asarray(tilt)[...,None]+np.array([-7.,7.,-.35,.35]))+boresight
    half = np.arctan(RADIUS/FOCAL)
    radiance = am.optics.limb_radiance(EARTH,altitude,cant,half,HEIGHT,RADIANCE[season])
    etendue = np.pi*(PUPIL/2)**2*(2*np.pi*(1-np.cos(half)))
    return radiance*etendue*conversion


def ratio(v):
    earth,space,left,right = np.moveaxis(v,-1,0)
    return ((left+right)/2-space)/(earth-space)


def calibrated_angle(voltages, curve, grid):
    return np.interp(ratio(voltages), curve[::-1], grid[::-1], left=np.nan, right=np.nan)


def fixed_head(altitudes, mount_altitude=600., tilt=.25):
    """Apparent tilt using the same physical mount and the same calibration."""
    grid = np.linspace(-1.7, 1.7, 341)
    calibration = ratio(channels(mount_altitude, grid, "standard", 1.))
    return np.array([calibrated_angle(channels(h, tilt, "standard", 1., mount_altitude),
                                      calibration, grid) for h in altitudes])


def observe(altitude,season,detector,efficiency,tilt=.25,seconds=1.,seed=404):
    # Remove the original gray input factor from V/W, then apply the film.
    conversion = detector["responsivity"]/ETA*efficiency
    grid = np.linspace(-1.7,1.7,341)
    curve = ratio(channels(altitude,grid,"standard",conversion))
    if np.any(np.diff(curve)>=0):
        raise ValueError("calibration is not invertible across this field")
    ideal = channels(altitude,tilt,season,conversion)
    # Variance of a finite average of each stationary thermal OU mode.
    x = seconds*detector["rate"]
    variance = KB*T0**2*np.sum(detector["pickup"]**2*2*(x+np.expm1(-x))/x**2)
    noise = np.sqrt(variance+detector["johnson"]**2/(2*seconds))
    noisy = ideal+np.random.default_rng(seed).normal(0,noise,(2048,4))
    err = calibrated_angle(noisy,curve,grid)-tilt
    return dict(bias=float(calibrated_angle(ideal,curve,grid)-tilt),rms=np.sqrt(np.nanmean(err**2)),sd=np.nanstd(err,ddof=1),
                rejected=np.sum(~np.isfinite(err)),voltages=ideal,noise=noise)


if __name__=="__main__":
    dev = device()
    d = membrane(1000.,device=dev)
    eff = band_efficiency()
    print(f"Circular field {2*np.rad2deg(np.arctan(RADIUS/FOCAL)):.3f} deg; band efficiency {eff:.4f}")
    print("Altitude km  profile   bias deg   noise SD deg   RMS deg   outside/2048")
    for h in (400.,600.,800.):
        for season in RADIANCE:
            r = observe(h,season,d,eff)
            print(f"{h:8.0f}  {season:8}  {r['bias']:+.4f}       {r['sd']:.4f}     {r['rms']:.4f}       {r['rejected']}")
    r = observe(600,"standard",d,eff)
    print("Earth, space, two limb channels (uV):", np.round(r["voltages"]*1e6,4))
    print(f"One-second noise per channel {r['noise']*1e9:.2f} nV rms")
    print("Same fixed 600 km mount and lookup, true tilt +0.25 deg (standard atmosphere)")
    heights = (400.,590.,600.,610.,800.)
    for h, angle in zip(heights, fixed_head(heights)):
        result = f"{angle-.25:+.4f} deg" if np.isfinite(angle) else "outside calibration"
        print(f"{h:.0f} km: {result}")
    print("Commercial CubeSense Earth accuracy comparison: 1 degree (NASA Small Spacecraft Technology, table 5-8)")
