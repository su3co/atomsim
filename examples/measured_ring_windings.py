"""Winding measurements on a laminated fluxgate and drive field of a PCB ring.

Yağlıdere and Güneş (2017), Calculation of Fluxgate Sensor Parameters,
Tables 1–3, Eqs. 3–4. All dimensional quantities below are in SI.
"""
import argparse
import numpy as np
import atomsim as am


def run(device, sectors=64):
    ring = dict(inner_radius=.00881/2, outer_radius=.01217/2,
                height=4*.0003, sectors=sectors)
    drive_wire = .00020
    drive = dict(wire_radius=drive_wire/2, paths=am.magnetics.toroid(
        [0, 0, 0], (.00770-drive_wire)/2, (.01365+drive_wire)/2,
        .00280+drive_wire, 102))
    pickup_wire = .0004
    x = .01510*((np.arange(36)+.5)/36-.5)
    pickup = dict(wire_radius=pickup_wire/2, paths=[
        am.magnetics.rectangle([pos, 0, 0], [0, .020+pickup_wire, 0], [0, 0, .005+pickup_wire])
        for pos in x])
    coils = [drive, pickup]
    for coil, name, ohm_per_m in zip(coils, ['drive', 'pickup'], [.5383, .1689]):
        length = .200 + sum(np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
                            for path in coil['paths'])
        print(f"{name} resistance including leads: {length*ohm_per_m:.5g} ohm"
              f" (without leads {(length-.200)*ohm_per_m:.5g})")

    def inductance(port):
        current = np.zeros(2)
        current[port] = .0001
        study = dict(law=dict(permeability=19610.), time=[0., .01],
                     resistance=[None, None], signals=[[0., 0.], current.tolist()])
        result = am.wound_ring(ring, coils, drive=study, device=device)
        return (result.flux_linkage[-1, port]/current[port],
                result.core_rom['air_inductance'][port][port])

    drive_l, _ = inductance(0)
    pickup_l, air_l = inductance(1)
    print(f"drive inductance (permeability inferred from this measurement): {1e3*drive_l:.5g} mH")
    print(f"pickup inductance: air {1e6*air_l:.5g}, assembled {1e6*pickup_l:.5g} uH")

    # The annular reduction restricts magnetization to the tangent. In
    # the field study the four laminations form one isotropic annulus.
    for n in [20, 32]:
        grid = dict(x=np.linspace(-.006085, .006085, n+1).tolist(),
                    y=np.linspace(-.006085, .006085, n+1).tolist(),
                    z=np.linspace(-.0006, .0006, 5).tolist())
        body = am.Cylinder([0, 0], ring['outer_radius'], [-.0006, .0006],
                           inner_radius=ring['inner_radius'])
        model = dict(grid=grid, materials={'core': {'magnetic': {'permeability': 19610.}}},
                     bodies=[dict(body, material='core')])
        field = am.magnetostatic(model, applied=[0, 0, 0], windings=[pickup], device=device)
        print(f"pickup with isotropic core, {n} cells across: {1e6*field.inductance[0][0]:.5g} uH")

    # In a complete annulus, the circumferentially averaged drive H depends
    # only on enclosed ampere-turns. Via placement affects the local ripple.
    pcb = dict(inner_radius=.0035, outer_radius=.005, height=22e-6, sectors=sectors)
    exact = 40/(np.pi*(pcb['inner_radius']+pcb['outer_radius']))
    for clearance in [.0003, .0008]:
        paths = am.magnetics.toroid([0, 0, 0], pcb['inner_radius']-clearance,
                                    pcb['outer_radius']+clearance, pcb['height']+2*clearance, 40)
        port = am.wound_ring(pcb, [dict(paths=paths, wire_radius=10e-6)], device=device)
        mean_field = np.mean(port.core_rom['coupling'])
        print(f"PCB drive, {1e3*clearance:.1f} mm contour clearance: {mean_field:.3f} A/m/A,"
              f" Amperian mean {exact:.3f}, published 1450 (Tipek et al., section II)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--sectors", type=int, default=64)
    args = parser.parse_args()
    run(args.device, args.sectors)
