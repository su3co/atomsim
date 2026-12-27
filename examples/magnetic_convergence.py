"""Refine magnetic bodies, the exterior air mesh and a toroidal winding."""
import argparse
import time

import numpy as np
import atomsim as am


def measure(shape, aspect, n, nz, padding, device, exterior_scale=6., chi=None):
    half = np.array([1., 1., aspect])
    axes = [(np.arange(-padding, count+padding+1)*2/count-1)*rad
            for count, rad in zip([n, n, nz], half)]
    body = am.Sphere([0, 0, 0], 1) if shape == "sphere" else am.Cylinder([0, 0], 1, [-aspect, aspect])
    if chi is None:
        chi = 10000. if shape == "rod" and aspect == 10 else 100000.
    model = {"grid": {k: x.tolist() for k, x in zip("xyz", axes)},
             "materials": {"core": {"magnetic": {"permeability": chi+1}}},
             "bodies": [dict(body, material="core")]}
    result = am.magnetostatic(model, applied=[0, 0, 1], exterior_scale=exterior_scale, device=device)
    weights = result.fill
    middle = weights.shape[2]//2
    hz = result.H[..., 2]
    mz = result.M[..., 2]
    plane = weights[:, :, middle]
    nf = (1-np.average(hz[:, :, middle], weights=plane))/np.average(mz[:, :, middle], weights=plane)
    core = result.magnetic_bodies["core"]
    mean_h = core["moment"][2]/(chi*core["volume"])
    return mean_h, core["moment"][2], core["demagnetizing_factor"], nf


def ring(n, nz, mu, gap, turns, device):
    x = np.linspace(-5, 5, n+1).tolist()
    z = np.linspace(-.5, .5, nz+1).tolist()
    bodies = [dict(am.Cylinder([0, 0], 4.5, [-.5, .5], inner_radius=3.), material="core")]
    if gap:
        bodies.append(dict(am.Box([0, -gap/2, -.5], [5, gap/2, .5]), material="void"))
    model = dict(grid=dict(x=x, y=x, z=z), bodies=bodies,
                 materials={"core": {"magnetic": {"permeability": mu}}})
    winding = dict(paths=am.magnetics.toroid([0, 0, 0], 2.95, 4.55, 1.1, turns), wire_radius=.025)
    args = dict(applied=[0, 0, 0], windings=[winding], device=device)
    air = am.magnetostatic(dict(grid={a: [-5, 5] for a in "xyz"}, bodies=[]), **args)
    start = time.perf_counter()
    result = am.magnetostatic(model, **args)
    added = result.inductance[0][0]-air.inductance[0][0]
    cells = np.count_nonzero(result.fill)
    return added, cells, time.perf_counter()-start


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--rings", action="store_true", help="run the gapped-ring convergence reference")
    parser.add_argument("--rods", action="store_true", help="refine both published rod benchmarks and their surrounding air")
    args = parser.parse_args()
    if args.rings:
        print("xy z mu gap filled_cells added_inductance_H seconds")
        for mu in [10., 1000., 100000.]:
            for n, nz in [(40, 2), (60, 4), (60, 6), (80, 8), (120, 12)] + ([(160, 16)] if mu == 100000. else []):
                added, cells, seconds = ring(n, nz, mu, .5, 80, args.device)
                print(n, nz, mu, .5, cells, f"{added:.9g}", f"{seconds:.2f}", flush=True)
    elif args.rods:
        print("rod L/D transverse axial air_cells mean_Hz(A/m) moment(A m²) Nm Nmid")
        for aspect in [10, 50]:
            for n, nz, pad in [(10, 101, 4), (12, 129, 8), (16, 161, 8), (20, 201, 10)]:
                values = measure("rod", aspect, n, nz, pad, args.device)
                print("rod", aspect, n, nz, pad, *["%.8g" % x for x in values], flush=True)
        # The later two-dimensional table has no entry at χ = 100,000
        # for this aspect ratio. Also compare at its tabulated χ = 999.
        for chi in [100000., 999., 1e8]:
            values = measure("rod", 50, 24, 241, 12, args.device, chi=chi)
            print(f"rod 50 24 241 12 (chi={chi:g})", *["%.8g" % x for x in values], flush=True)
    else:
        print("shape L/D transverse axial exterior_spans mean_Hz(A/m) moment(A m²) Nm Nmid")
        for shape, aspect in [("sphere", 1), ("rod", 10), ("rod", 50)]:
            grids = [(12, 12), (24, 24), (32, 32)] if shape == "sphere" else [(4, 51), (8, 63), (10, 101)]
            for n, nz in grids:
                for extent in ([6., 12.] if (n, nz) == grids[-1] else [6.]):
                    values = measure(shape, aspect, n, nz, 0, args.device, extent)
                    print(shape, aspect, n, nz, extent, *["%.8g" % x for x in values], flush=True)
