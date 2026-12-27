"""Foote, Jones and Caillat's 75 µm-pitch strip, US 6,046,398 Fig. 4 and Table 1."""
from pathlib import Path

import numpy as np
import atomsim as am

from _common import device, table


def absorptance(wavelength, sheet_ohms=180., cosine=1., polarization="s", front=True, gray=False):
    """Foote's nitride and platinum on the example wavelength grid in µm."""
    tab = np.loadtxt(Path(__file__).with_name("data")/"kischkat_silicon_nitride.txt")
    measured = (wavelength>=tab[0,0]) & (wavelength<=tab[-1,0])
    nk = np.interp(wavelength,tab[:,0],tab[:,1])+1j*np.interp(wavelength,tab[:,0],tab[:,2])
    nk = np.where(measured & (not gray),nk,1.)
    sheet = 376.730313/sheet_ohms
    return am.optics.film_absorptance(wavelength*1e-6, [(nk,.630e-6)],
                [0.,sheet] if front else [sheet,0.], cosine, polarization)


def optical_weights(sheet_ohms, temp, gray=False, front=True):
    wavelength = np.geomspace(.4, 500., 1800)
    source = 14387.769/(1000.*wavelength)
    thermal = 14387.769/(temp*wavelength)
    spectrum = wavelength**-5/np.expm1(source)
    derivative = wavelength**-5/np.expm1(thermal)*thermal/(-np.expm1(-thermal))
    def average(a, weights):
        return np.trapezoid(a*weights,wavelength)/np.trapezoid(weights,wavelength)

    def absorb(mu,p,face):
        return absorptance(wavelength,sheet_ohms,mu,"p" if p else "s",face,gray)

    alpha = average(absorb(1.,False,front),spectrum)
    emission = np.zeros(2)
    nodes, weights = np.polynomial.legendre.leggauss(12)
    for mu,weight in zip((nodes+1)/2,weights/2):
        for p in (True,False):
            for front in (True,False):
                emission[int(front)] += mu*weight*average(absorb(mu,p,front),derivative)
    return alpha, emission


def stack_absorption(sheet_ohms, temp, gray=False):
    alpha, emissivity = optical_weights(sheet_ohms,temp,gray)
    return alpha, sum(emissivity)


def detector(radiating=True, sheet_ohms=180., gray=False, device="cpu", leg=250e-6,
             conductivities=(3.,2.1), front=True, cells=48, fin=False, centre_sheet=0., temp=300., power=1e-9):
    """Small-signal, steady open-circuit V/W, electrical heating and uniform IR.

    One homogenized series pair spans the strip. Its cross-section preserves
    the parallel thermal conductance of the eleven lines at each end and
    the membrane. Open-circuit voltage adds over eleven series pairs.
    """
    length, width, pitch, depth, pairs = 1500e-6,71e-6,75e-6,1e-6,11
    rho = 2.7e-5
    if temp <= 0 or power <= 0:
        raise ValueError("use positive bath temperature and absorbed test power")
    line_area = 3e-12
    nitride = width*np.dot([130e-9,500e-9],conductivities)
    axial = nitride + pairs*line_area*6e-8*temp/rho
    alpha, emission = optical_weights(sheet_ohms,temp,gray,front)
    middle = length-2*leg
    if not 0 < leg < length/2:
        raise ValueError("legs must leave a central membrane")
    h = 4*5.670374419e-8*temp**3*sum(emission) if radiating else 0.
    if fin is True:
        # Independent isothermal-centre limit used in the earlier comparison.
        wave = np.sqrt(h*width/axial)
        conductance = (2*axial*wave/np.tanh(wave*leg)+h*width*middle if h else 2*axial/leg)
        active = middle+(2*np.tanh(wave*leg/2)/wave if h else leg)
        heater = pairs*300e-6/conductance
        return heater, heater*alpha*width/pitch*active/length

    if fin == "distributed":
        # Reciprocity with heat deposited at the junction. The measured
        # junction temperature from uniform heating integrates that field.
        m_end = np.sqrt(h*width/axial)
        central = nitride+width*centre_sheet
        m_mid = np.sqrt(h*width/central)
        if h:
            conductance = 2*(axial*m_end/np.tanh(m_end*leg)+central*m_mid*np.tanh(m_mid*middle/2))
            active = 2*(np.tanh(m_end*leg/2)/m_end + np.tanh(m_mid*middle/2)/m_mid)
        else:
            conductance, active = 2*axial/leg, middle+leg
        heater = pairs*300e-6/conductance
        return heater, heater*alpha*width/pitch*active/length

    area = width*depth
    x = np.unique(np.r_[np.linspace(0,leg,cells+1), np.linspace(leg,length-leg,2*cells+1),
                        np.linspace(length-leg,length,cells+1)])
    m = am.Model(cell=[leg/cells,width,depth])
    for i,(a,b,ka,seebeck) in enumerate([(0,leg,axial,150e-6),(leg,length-leg,nitride+width*centre_sheet,0.),
                                           (length-leg,length,axial,-150e-6)]):
        # The two effective end legs carry opposite thermopower. Electrical
        # conductivity does not affect the 1-D open-circuit Seebeck voltage.
        mat = am.Material(f"segment{i}",thermal_conductivity=ka/area,
                          conductivity=line_area/(rho*area),seebeck=[seebeck,0.])
        m.add(am.Box([a,0,0],[b,width,depth]),mat)
    m.set_grid(x,[0,width],[0,depth])
    ends = [am.where(x=v) for v in (0.,length)]
    terminals = [am.Terminal("ref",ends[0]),am.Terminal("out",ends[1],floating=True)]
    bath = [am.FixedTemperature(end,temp) for end in ends]
    if radiating:
        bath += [am.Radiation(am.Region(),face,temp,float(eps)) for face,eps in zip(("z-","z+"),emission)]
    # Small applied power keeps radiation in its linear range.
    def voltage(loads):
        r = am.thermoelectric(m,terminals,bath+loads,initial=temp,device=device)
        return pairs*abs(r.terminal_voltage[1])/power
    dx = leg/cells
    heater = [am.HeatFlux(am.where(x=span),"z+",power/(2*dx*width))
              for span in ((leg-dx,leg),(length-leg,length-leg+dx))]
    optical = am.HeatFlux(am.Region(),"z+",alpha*power/(length*pitch))
    return voltage(heater),voltage([optical])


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
        ("isothermal-centre fin check, heater",detector(fin=True,device=dev)[0],None,"V/W"),
        ("isothermal-centre fin check, IR",detector(fin=True,device=dev)[1],None,"V/W"),
        ("same geometry, bare Pt sheet optics",gray[1],None,"V/W"),
        ("same heater, radiative loss removed",lossless[0],None,"V/W"),
        ("same irradiance, radiative loss removed",lossless[1],None,"V/W")])
