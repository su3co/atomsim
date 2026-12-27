"""Flux-feedback search coils of Jannet et al. (2021) and Coillot et al. (2015)."""
import argparse
import numpy as np
import atomsim as am


def field_model(length, shaft, tip, winding_length, radius, turns, packs, wire, secondary,
                cap_depth, resolution, device, collectors=True):
    """The two end pieces occupy the last cap_depth at each end of the shaft."""
    rim = tip / 2
    radial = np.unique(np.r_[np.linspace(0, shaft / 2, resolution + 1),
                             np.linspace(shaft / 2, rim, resolution + 1),
                             rim * np.array([1.3, 2., 3., 5.])])
    middle = length / 2 - cap_depth
    axial = np.unique(np.r_[np.linspace(0, middle, 4 * resolution + 1), length / 2,
                            length / 2 + rim * np.array([.3, 1., 2., 4.])])
    def symmetric(positive):
        return np.r_[-positive[:0:-1], positive].tolist()
    bodies = [dict(am.Cylinder([0, 0], shaft/2, [-middle, middle]), material="ferrite")]
    for ends in ([-length/2, -middle], [middle, length/2]):
        bodies.append(dict(am.Cylinder([0, 0], rim if collectors else shaft/2, ends), material="ferrite"))
    model = dict(grid=dict(x=symmetric(radial), y=symmetric(radial), z=symmetric(axial)),
                 bodies=bodies, materials={"ferrite": {"magnetic": {"permeability": 2301.}}})
    def winding(r, n, multiplicity):
        paths = am.magnetics.solenoid([0, 0, 0], r, winding_length, n, segments=24)
        return dict(paths=paths, turns=multiplicity, wire_radius=wire/2)
    coils = [winding(radius, packs, turns//packs),
             winding(2*radius - shaft/2 + wire, secondary, 1)]
    result = am.magnetostatic(model, applied=[0, 0, 1], windings=coils, device=device)
    return np.asarray(result.incremental_area)[:, 2], np.asarray(result.incremental_inductance)


def published_noise(f, turns=2350, section=np.pi*.002**2, mu=420., r=48., l=.306, m=.003,
                    c=150e-12, rfb=1e4, gain=10**(50.7/20), en=3.3e-9, inoise=20e-15):
    """Coillot et al. (2015), Eqs. 24-32 with a real permeability, in T/sqrt(Hz)."""
    w = 2*np.pi*f
    thermal = 4*1.380649e-23*300.
    passive = (1-l*c*w**2)**2
    numerator = passive + (c*w*r)**2
    z2 = ((r+(m*w)**2/rfb)**2 + (l*w)**2)/(passive + ((r+(m*w)**2/rfb)*c*w + gain*m*w/rfb)**2)
    psd = gain**2*(thermal*r + (en**2 + z2*inoise**2)*numerator) + thermal*rfb*(w*m*gain/rfb)**2
    return np.sqrt(psd)/(turns*section*gain*mu*w)


def run(device, resolution=6, cap_depth=.002):
    for flight in (True, False):
        if flight:
            name = "Solar Orbiter"
            length, shaft, tip, span = .100, .005, .016, .079
            wire, insulated, sheet, layers = 80e-6, 95e-6, 45e-6, 16
            i = np.arange(1, layers+1)
            primary_d = shaft + (2*i-1)*insulated + 2*(i-1)*sheet
            wire_length = np.pi * np.sum(831*primary_d + 9*(primary_d+insulated))
            turns, packs, secondary = (831+9)*layers, 32, 29
            radius = wire_length/(2*np.pi*turns)
            resistance = 3.401 * wire_length
            dielectric = sheet + insulated - wire
            capacitance = (np.pi*8.8541878128e-12*3.4*span*(layers-1)
                           *(shaft+layers*wire+(layers-1)*dielectric)/(dielectric*layers**2))
            print(f"Winding OD {(shaft+2*layers*(insulated+sheet))*1e3:.3f} mm, turns {turns}")
            gain_db, post_db, r_feedback, en, inoise = 50., 30., 15000., 0., 0.
            freqs = [100., 500., 1000., 2000.]
        else:
            name = "MAGIC2"
            length, shaft, tip, span = .120, .004, .014, .100
            wire, pitch, layers = .00012, .000145, 4
            turns, packs, secondary = 2350, 25, 24
            radius = shaft/2 + layers*pitch/2
            resistance = 1.7e-8*turns*2*np.pi*radius/(np.pi*(wire/2)**2)
            capacitance = 150e-12
            gain_db, post_db, r_feedback, en, inoise = 50.7, 0., 10000., 3.3e-9, 20e-15
            freqs = [1500., 5000., 10000., 20000., 30000.]
        area, inductance = field_model(length, shaft, tip, span, radius, turns, packs, wire,
                                      secondary, cap_depth, resolution, device)
        mu = area[0]/(turns*np.pi*(shaft/2)**2)
        fb = dict(gain=10**(gain_db/20), area=area[1], resistance=r_feedback,
                  inductance=inductance[1, 1], mutual=inductance[0, 1])
        coil = dict(area=area[0], resistance=resistance, inductance=inductance[0, 0],
                    capacitance=capacitance, feedback=fb, temperature=300., load=1e20,
                    voltage_noise=en, current_noise=inoise)
        print(f"{name}: R {resistance:.5g} ohm, L {inductance[0,0]:.5g} H, C {capacitance*1e12:.5g} pF,"
              f" f0 {1/(2*np.pi*np.sqrt(inductance[0,0]*capacitance)):.5g} Hz, winding mu {mu:.5g},"
              f" area {area[0]:.5g} m2, M {fb['mutual']:.5g} H, Lfb {fb['inductance']:.5g} H")
        if flight:
            bare, _ = field_model(length, shaft, tip, span, radius, turns, packs, wire,
                                  secondary, cap_depth, resolution, device, collectors=False)
            print(f"  Effective area with / without end collectors {area[0]/bare[0]:.5g}")
            flat = 20*np.log10(area[0]*r_feedback/fb["mutual"]*1e-9)
            formula = 20*np.log10(r_feedback*length/(4e-7*np.pi*secondary)*1e-9)
            print(f"  First-stage gain in the flat band {flat:.2f} dBV/nT,"
                  f" published formula with unit correction {formula:.2f} dBV/nT")
        alternatives = {"geometry": coil, "double series R": dict(coil, resistance=2*resistance)}
        if flight:
            alternatives["measured primary RLC"] = dict(coil, resistance=1107., inductance=10.95,
                                                         capacitance=48e-12, feedback=dict(fb,
                    mutual=fb["mutual"]*np.sqrt(10.95/inductance[0, 0])))
        else:
            alternatives["paper lumped estimates"] = dict(coil, resistance=48., inductance=.306,
                area=turns*np.pi*(shaft/2)**2*420., feedback=dict(fb, mutual=.003,
                    inductance=fb["inductance"]*(.003/fb["mutual"])**2*inductance[0, 0]/.306))
        for label, circuit in alternatives.items():
            result = am.search_coil(circuit, freqs, device=device)
            gain = 20*np.log10(np.linalg.norm(result.transfer, axis=1)*1e-9) + post_db
            for freq, db, noise in zip(freqs, gain, result.noise_density):
                print(f"  {label:23s} {freq:6.0f} Hz {db:8.3f} dBV/nT {noise*1e15:9.3f} fT/sqrt(Hz)")
        if not flight:
            for freq, noise in zip(freqs, published_noise(np.array(freqs))):
                print(f"  {'paper Eqs. 24-32':23s} {freq:6.0f} Hz {'':14s} {noise*1e15:9.3f} fT/sqrt(Hz)")
            # Input voltage noise read from the paper's Fig. 5 at three frequencies.
            lumped = alternatives["paper lumped estimates"]
            for freq, measured in ((1500., 5.9e-9), (5000., 4.3e-9), (10000., 3.45e-9)):
                for label, circuit in (("geometry", coil), ("paper lumped estimates", lumped)):
                    noise = am.search_coil(dict(circuit, voltage_noise=measured), [freq],
                                           device=device).noise_density[0]
                    print(f"  {label:23s} {freq:6.0f} Hz with {measured*1e9:.2f} nV/sqrt(Hz)"
                          f" {noise*1e15:9.3f} fT/sqrt(Hz)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--resolution", type=int, default=6)
    parser.add_argument("--cap-mm", type=float, default=2.)
    args = parser.parse_args()
    run(args.device, args.resolution, args.cap_mm*.001)
