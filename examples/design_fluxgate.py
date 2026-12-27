"""Select three small-satellite fluxgate axes under full-field bus and mass budgets."""
import argparse
from itertools import product

import numpy as np
import atomsim as am
from fluxgate import LAW


FREQUENCY = 1086.
FULL_FIELD = 60e-6


def geometry(radius, drive_turns, pickup_turns, feedback_turns, sectors):
    thickness, width = 6*15e-6, .003175
    ring = dict(inner_radius=radius, outer_radius=radius+thickness, height=width, sectors=sectors)
    paths = am.magnetics.toroid([0, 0, 0], radius-.00055, radius+thickness+.00055,
                                width+.001, drive_turns)
    drive = dict(paths=paths, wire_radius=.000075)
    def rectangular(turns, span, wire, pitch, inside_width, inside_height):
        layers = int(np.ceil(turns / np.floor(span/pitch)))
        build = layers*pitch
        paths = [am.magnetics.rectangle([span*((i+.5)/10-.5), 0, 0],
                    [0, inside_width+build, 0], [0, 0, inside_height+build]) for i in range(10)]
        return dict(paths=paths, turns=turns//10, wire_radius=wire/2), 2*build
    inside_width, inside_height = 2*(radius+thickness)+.002, width+.002
    pickup, build = rectangular(pickup_turns, 1.4*radius, .00012, .00014, inside_width, inside_height)
    feedback, _ = rectangular(feedback_turns, 2*radius, .00018, .00021,
                              inside_width+build+.0005, inside_height+build+.0005)
    return ring, [drive, pickup, feedback]


def evaluate(radius, drive_turns, pickup_turns, feedback_turns, peak, device, sectors=12, samples=256, law=LAW):
    ring, windings = geometry(radius, drive_turns, pickup_turns, feedback_turns, sectors)
    def acquire(fields, compensation=0.):
        r = am.fluxgate(ring, windings, law, fields=fields, feedback_current=compensation,
                        peak=peak, frequency=FREQUENCY, samples=samples, device=device)
        return r.pickup_spectrum[:, 2, :] @ [1., 1j], min(r.saturation_fraction)
    volts, saturation = acquire([-1e-7, 1e-7])
    slope = (volts[1]-volts[0])/2e-7
    plus, _ = acquire([0.], 1e-5)
    minus, _ = acquire([0.], -1e-5)
    constant = ((plus[0]-minus[0])/(2e-5*slope)).real

    time = np.arange(4*samples+1)/(samples*FREQUENCY)
    current = peak*np.sin(2*np.pi*time*FREQUENCY)
    signals = np.column_stack((current, current*0, current*0))
    drive = dict(law=law, time=time.tolist(), signals=signals.tolist(), resistance=[None]*3)
    rom = am.wound_ring(ring, windings, drive=drive, device=device)
    copper_volume, resistance = [], []
    for w in windings:
        length = sum(np.linalg.norm(np.diff(p, axis=0), axis=1).sum() for p in w['paths'])
        length *= w.get('turns', 1)
        section = np.pi*w['wire_radius']**2
        copper_volume.append(length*section)
        resistance.append(1.724e-8*length/section)
    core_volume = sum(rom.core_rom['volumes'])
    mass = .030 + 3*(7590*core_volume + 8960*sum(copper_volume))
    current_mid = (current[-samples-1:-1]+current[-samples:])/2
    # Integrate I d(linkage) around the settled cycle, excluding winding copper.
    core_loss = FREQUENCY*np.sum(current_mid*np.diff(rom.flux_linkage[-samples-1:, 0]))
    drive_voltage = rom.voltages[-samples:, 0] + current[-samples:]*resistance[0]
    # Classical sheet loss follows the mean squared induction derivative. Use
    # the package sinusoid as the normalization for the actual sector waveform.
    unit = am.tape_loss(15e-6, 1.42e-6, 1e5, FREQUENCY, 1., device=device)
    dM = np.diff(rom.magnetization[-samples-1:], axis=0)*samples*FREQUENCY
    # In the circulating mode B is dominated by mu0*M.
    eddy = unit.loss_density*core_volume*np.mean((4e-7*np.pi*dM)**2)/(2*(np.pi*FREQUENCY)**2)
    drive_watts = (peak**2*resistance[0]/2 + core_loss + eddy)/.70
    required_current = FULL_FIELD/abs(constant)
    field_range = abs(constant)*2.25/(100+resistance[2])
    # Three OPA211s at 5 V, plus a fixed allocation for drivers, conversion and logic.
    idle_watts = 3*.0036*5 + .060 + 3*drive_watts
    watts = idle_watts + 3*2.5*required_current
    winding, amp = am.circuits.fluxgate_pickup_noise(resistance[1], rom.core_rom['air_inductance'][1][1],
                                                        FREQUENCY, abs(slope))
    control_noise = np.hypot(25e-9, np.sqrt(4*1.380649e-23*293.15*100))
    control_field = control_noise*abs(constant)/100
    noise = np.linalg.norm([winding, amp, control_field])
    return dict(radius=radius, nd=drive_turns, npick=pickup_turns, nf=feedback_turns, peak=peak,
                slope=slope, saturation=saturation, constant=constant, field_range=field_range,
                mass=mass, watts=watts, idle=idle_watts, noise=noise, core_loss=core_loss, eddy=eddy,
                drive_v=max(abs(drive_voltage)), copper=resistance, rom=rom, control=control_field)


def meets_requirements(row):
    return (row['noise'] <= 5e-12 and row['saturation'] >= .96 and row['field_range'] >= FULL_FIELD
            and row['watts'] <= .350 and row['mass'] <= .065 and row['drive_v'] <= 2.25)


def run(device):
    print("r_mm Nd Np Nf Ipk_mA  slope_V/T  min_M/Ms  range_uT  ASD_pT  full_mW  g")
    candidates = []
    for args in product([.006, .008, .010], [96, 144], [350, 600], [60, 120], [.018, .036]):
        row = evaluate(*args, device)
        print("%4.0f %3d %3d %3d %5.0f %10.3f %9.4f %9.2f %8.3f %8.2f %7.3f" %
              (1000*row['radius'],row['nd'],row['npick'],row['nf'],1000*row['peak'],
               abs(row['slope']),row['saturation'],1e6*row['field_range'],1e12*row['noise'],
               1000*row['watts'],1000*row['mass']))
        if meets_requirements(row):
            candidates.append((row['mass'], row['watts'], args))
    for _, _, args in sorted(candidates):
        head = evaluate(*args, device, sectors=24, samples=512)
        if not meets_requirements(head):
            continue
        # A fitted dynamic loop for this core is unavailable. Retain the first
        # mass-ranked design that passes both bracketing pinning assumptions.
        corners = [evaluate(*args, device, sectors=24, samples=512, law=dict(LAW, k=k))
                   for k in (4., 12.)]
        print(f"Refined {args}: noise at k=4,8,12 A/m "
              f"{corners[0]['noise']*1e12:.3f}, {head['noise']*1e12:.3f}, "
              f"{corners[1]['noise']*1e12:.3f} pT/sqrt(Hz)")
        if all(meets_requirements(trial) for trial in corners):
            break
    else:
        print("No candidate meets all requirements after refinement.")
        return
    print(f"{len(candidates)} candidates pass the screening grid. Selected {args}.")
    for key in ('saturation','constant','field_range','mass','watts','idle','noise','control',
                'core_loss','eddy','drive_v','copper'):
        print(f"{key} {np.asarray(head[key])}")
    circuit = am.circuits.fluxgate_readout(head['rom'], LAW, FREQUENCY, head['peak'],
        np.angle(head['slope']), head['copper'][1], head['constant'], abs(head['slope']),
        samples_per_period=512, device=device)
    print(f"Closed-loop circuit: {circuit['scale']*1e-6:.6f} V/uT, "
          f"{circuit['bandwidth']:.3f} Hz, {100*circuit['linearity']:.3f}% FS at +/-60 uT,"
          f" pickup and amplifier {circuit['electronics_noise']*1e12:.3f} pT/sqrt(Hz)")

    allowance = np.sqrt((5e-12)**2-head['noise']**2)
    print(f"Remaining independent noise allowance {allowance*1e12:.3f} pT/sqrt(Hz)")
    for k, trial in zip((4., 12.), corners):
        print(f"Assumed pinning {k:g} A/m: {trial['noise']*1e12:.3f} pT/sqrt(Hz), "
              f"{trial['saturation']:.4f} min M/Ms")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    run(parser.parse_args().device)
