"""Foote, Jones and Caillat's 75 µm-pitch strip, US 6,046,398 Fig. 4 and Table 1."""
from pathlib import Path

import numpy as np

from _common import device, table


def stack_absorption(sheet_ohms, temp, gray=False):
    """Blackbody absorptance and the two hemispherical emission derivatives.

    Foote deposited the Pt on the back of the nitride. The source here faces
    the nitride. A film transfer matrix and a sheet-current jump set R and T.
    Outside the ellipsometry band the gray sheet supplies the continuation.
    """
    wavelength = np.geomspace(.4, 500., 1800)
    source = 14387.769/(1000.*wavelength)
    thermal = 14387.769/(temp*wavelength)
    spectrum = wavelength**-5/np.expm1(source)
    derivative = wavelength**-5/np.expm1(thermal)*thermal/(-np.expm1(-thermal))
    def average(a, weights):
        return np.trapezoid(a*weights,wavelength)/np.trapezoid(weights,wavelength)

    tab = np.loadtxt(Path(__file__).with_name("data")/"kischkat_silicon_nitride.txt")
    measured = (wavelength>=tab[0,0]) & (wavelength<=tab[-1,0])
    n = np.interp(wavelength,tab[:,0],tab[:,1])-1j*np.interp(wavelength,tab[:,0],tab[:,2])
    sheet = 376.730313/sheet_ohms
    def absorb(mu, p, film_first):
        kz = np.sqrt(n*n-1+mu*mu)
        phase = np.where(measured & (not gray), 2*np.pi*.630*kz/wavelength, 0.)
        adm, air = (n*n/kz, 1/mu) if p else (kz,mu)
        c, s = np.cos(phase), 1j*np.sin(phase)
        a,b,g,d = c, s/adm, s*adm, c
        if film_first:
            a,g = a+b*sheet, g+d*sheet
        else:
            g,d = g+sheet*a, d+sheet*b
        den = air*a+air*air*b+g+air*d
        r = (air*a+air*air*b-g-air*d)/den
        return 1-abs(r)**2-abs(2*air/den)**2

    alpha = average(absorb(1.,False,True),spectrum)
    emission = 0.
    nodes, weights = np.polynomial.legendre.leggauss(12)
    for mu,weight in zip((nodes+1)/2,weights/2):
        for p in (True,False):
            for front in (True,False):
                emission += mu*weight*average(absorb(mu,p,front),derivative)
    return alpha, emission


def detector(radiating=True, sheet_ohms=180., gray=False, device="cpu"):
    """Room-temperature vacuum response per watt of junction heat or incident IR."""
    if device not in ("auto","cpu"):
        raise ValueError("this thermal network uses the CPU")
    # Fig. 4, hot-junction separation ~1 mm on the 1.5 mm scale.
    length, width, pitch, leg = np.array([1500.,71.,75.,250.])*1e-6
    line_area = 3e-6*1e-6
    pairs, rho, temp = 11, 2.7e-5, 300.
    # Foote et al. use this empirical total Lorenz number for the tellurides.
    k_te = 6e-8*temp/rho
    # In-plane k measurements: Zink & Hellman (LPCVD) and Stojanovic et al. (PECVD).
    nitride = width*(130e-9*3.0 + 500e-9*2.1)
    axial = nitride + pairs*line_area*k_te
    alpha, emission = stack_absorption(sheet_ohms,temp,gray=gray)
    h = 4*5.670374419e-8*temp**3*emission if radiating else 0.
    # Each composite end is a fin, T=0 (relative to bath) at the substrate.
    # The conductive Au interconnect on the central section ties the two hot ends.
    # With uniform illumination the fin sources return heat to the hot node.
    middle = length-2*leg
    if h:
        wave = np.sqrt(h*width/axial)
        conductance = 2*axial*wave/np.tanh(wave*leg) + h*width*middle
        active_length = middle + 2*np.tanh(wave*leg/2)/wave
    else:
        conductance = 2*axial/leg
        active_length = middle + leg
    electrical = pairs*300e-6/conductance
    optical = electrical*alpha*width/pitch*active_length/length
    return electrical, optical


def detectivity(responsivity, resistance=40000.):
    """Johnson-limited D* using Foote's independently measured series resistance."""
    import electronsim as es
    net = f"Vref in 0 ac 1\nRstrip in out {resistance}\n.temp 26.85"
    spectrum = es.Circuit(net).noise("v(out)","vref","lin",1,1,1)
    voltage_noise = np.sqrt(spectrum["onoise(rstrip:thermal)"][0])
    return responsivity*100*np.sqrt(1500e-6*75e-6)/voltage_noise


if __name__ == "__main__":
    dev = device()
    heated, incident = detector(device=dev)
    gray = detector(gray=True, device=dev)
    lossless = detector(radiating=False, device=dev)
    table("Foote et al. segmented thermopile strip in vacuum", [
        ("junction heating",heated,2230.,"V/W"),
        ("1000 K blackbody, nitride and Pt",incident,1100.,"V/W"),
        ("Johnson-limited specific detectivity",detectivity(incident),1.4e9,"Jones"),
        ("same geometry, bare Pt sheet optics",gray[1],None,"V/W"),
        ("same heater, radiative loss removed",lossless[0],None,"V/W"),
        ("same irradiance, radiative loss removed",lossless[1],None,"V/W")])
