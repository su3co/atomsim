"""Studies: the analyses atomsim runs on a model.

Each function takes a `Model` (or its spec), runs in the Rust core on the
requested device and returns a `Result`. Devices: `"cpu"`, `"cuda:N"`, or
`"auto"`, which uses a GPU only for models large enough to gain from it
(static and modal studies from about 300 000 nodes, long transient runs).
With `device="spec"` a function runs nothing and returns the study file
(`Spec`) that the command-line program runs.
"""

from __future__ import annotations

import json

from . import _core
from .model import Model, Region
from .result import Result


# --- constraints, loads, terminals -----------------------------------------

def Fixed(region=None, dofs="xyz", value=(0.0, 0.0, 0.0)):
    """Hold the displacement components `dofs` of the nodes of a region (the
    whole model when no region is given) at `value`."""
    return {"region": region or Region(), "dofs": dofs, "value": [float(v) for v in value]}


def Force(region, force):
    """A total force (N) spread evenly over the nodes of a region."""
    return {"type": "force", "region": region, "force": [float(v) for v in force]}


def Pressure(region, face, pressure):
    """A pressure (Pa) on the free faces of the solid facing `face` ("z+",
    "x-", ...) whose centres lie in the region; positive pushes into the solid."""
    return {"type": "pressure", "region": region, "face": face, "pressure": float(pressure)}


def Acceleration(accel):
    """A uniform acceleration field (m/s^2), e.g. gravity (0, 0, -9.81)."""
    return {"type": "acceleration", "accel": [float(v) for v in accel]}


def Thermal(delta_t):
    """A uniform temperature change (K) from the stress-free state."""
    return {"type": "thermal", "delta_t": float(delta_t)}


def ResidualStress():
    """The residual stresses of the materials."""
    return {"type": "residual_stress"}


def Terminal(name, region, voltage=0.0, floating=False):
    """An electrode: the nodes of a region at one potential (driven at
    `voltage`, or floating with zero net charge)."""
    return {"name": name, "region": region, "voltage": float(voltage), "floating": bool(floating)}


def SqueezeFilm(region, face, gap, pressure=101325.0, viscosity=1.81e-5, mean_free_path=68e-9, perforation=None):
    """The gas film between the faces of the structure facing `face` (in
    the region) and a fixed wall at distance `gap`. `perforation` (a
    `Perforation`) lets the film leak through holes that are not in the
    mesh."""
    return {"region": region, "face": face, "gap": float(gap), "pressure": float(pressure), "viscosity": float(viscosity), "mean_free_path": float(mean_free_path),
            "perforation": perforation}


def Perforation(pitch, radius, thickness):
    """Round holes of `radius` on a square lattice of `pitch` through a
    plate of `thickness`, as a property of the film under the plate: each
    hole drains the cell around it."""
    return {"pitch": float(pitch), "radius": float(radius), "thickness": float(thickness)}


def SlideFilm(region, face, gap=None, pressure=101325.0, viscosity=1.81e-5, density=1.204, mean_free_path=68e-9):
    """The gas sheared by the faces of the structure facing `face` (in the
    region) as they slide along themselves: over a fixed wall at distance
    `gap`, or in the open (`gap=None`). `density` and `mean_free_path` are
    those of the gas at one atmosphere."""
    return {"region": region, "face": face, "gap": None if gap is None else float(gap), "pressure": float(pressure), "viscosity": float(viscosity), "density": float(density),
            "mean_free_path": float(mean_free_path)}


def _probes(probes):
    return [{"name": k, "region": v} for k, v in (probes or {}).items()]


# --- running ----------------------------------------------------------------

class Spec(dict):
    """A study with its model, `{"model": ..., "study": ...}`: the file that
    `atomsim run` and the programs that run atomsim take. Every study
    function returns one instead of running when called with
    `device="spec"`:

        am.modal(model, fixed, n_modes=4, device="spec").save("beam.json")
    """

    def save(self, path):
        """Write the specification as JSON; returns the path."""
        with open(path, "w") as f:
            json.dump(self, f, indent=1)
        return path

    def run(self, device="auto"):
        """Run it on a device."""
        return run(self["model"], self["study"], device)


def run(model, study, device="auto"):
    """Run a study (a dict as in the JSON specification) on a model. With
    `device="spec"` nothing is run and the specification is returned."""
    spec = {"model": model.spec() if isinstance(model, Model) else model, "study": study}
    if device == "spec":
        return Spec(spec)
    meta, arrays = _core.run(json.dumps(spec), device)
    return Result(json.loads(meta), dict(arrays), study)


def run_many(specs, hosts=("local",), device="auto"):
    """Run many studies, shared out among machines: a sweep of a parameter,
    of a load or of a frequency band, each study with its own model.

    `specs` are studies made with `device="spec"`; `hosts` are the machines,
    each given one study at a time as it becomes free: `"local"` is this
    one, any other name is reached with ssh and needs atomsim installed
    there (`"local", "local"` runs two at a time here). `device` is the
    device on each machine. Returns the results in the order of `specs`.

        specs = [am.modal(plate(t), fixed, device="spec") for t in thicknesses]
        results = am.run_many(specs, hosts=["local", "lab-a", "lab-b"])

    `ATOMSIM_SSH` (default `ssh -o BatchMode=yes`) is the command that
    reaches a machine and `ATOMSIM_WORKER` (default `atomsim`) the atomsim
    command there, as for a `HOST:DEVICE` device."""
    import io
    import os
    import queue
    import shlex
    import subprocess
    import tarfile
    import tempfile
    import threading

    specs = list(specs)
    hosts = list(hosts)
    if not hosts:
        raise ValueError("run_many needs at least one host")
    jobs = queue.Queue()
    for i, spec in enumerate(specs):
        if not (isinstance(spec, dict) and "study" in spec):
            raise ValueError("run_many takes studies made with device=\"spec\"")
        jobs.put((i, spec))
    results, errors = [None] * len(specs), []
    ssh = shlex.split(os.environ.get("ATOMSIM_SSH", "ssh -o BatchMode=yes"))
    atomsim = os.environ.get("ATOMSIM_WORKER", "atomsim")

    def remote(host, spec):
        # the study goes in on standard input and the folder of results comes back as a tar stream
        # (under sh, whatever the login shell of that machine is)
        script = ('d=$(mktemp -d) && cat > "$d/study.json" && ' + atomsim + ' run "$d/study.json" --device ' + shlex.quote(device) +
                  ' --out "$d/out" >&2 && tar -C "$d/out" --exclude fields.vtk -cf - . ; code=$?; rm -rf "$d"; exit $code')
        done = subprocess.run([*ssh, host, "sh -c " + shlex.quote(script)], input=json.dumps(spec).encode(), capture_output=True)
        if done.returncode != 0:
            raise RuntimeError(f"the study on {host} failed: {done.stderr.decode(errors='replace').strip()[-2000:]}")
        with tempfile.TemporaryDirectory() as folder:
            with tarfile.open(fileobj=io.BytesIO(done.stdout)) as tar:
                _unpack_results(tar, folder)
            return Result.load(folder, spec["study"])

    def work(host):
        while not errors:
            try:
                i, spec = jobs.get_nowait()
            except queue.Empty:
                return
            try:
                results[i] = run(spec.get("model", {}), spec["study"], device) if host == "local" else remote(host, spec)
            except Exception as e:  # the first failure ends the sweep
                errors.append(e)

    threads = [threading.Thread(target=work, args=(h,)) for h in hosts]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise errors[0]
    return results


def _unpack_results(tar, folder):
    """Unpack the tar stream of a folder of results (`meta.json` and `.npy`
    files) into `folder`. Where tarfile has its filters (Python 3.12, and
    3.8 to 3.11 from the patch releases of June 2023) the "data" filter
    checks the members; before them only plain files and folders whose names
    stay inside `folder` are written, their bytes copied, and anything else
    (a link, a device, an absolute name, a name through "..") is refused."""
    import os
    import shutil
    import tarfile

    if hasattr(tarfile, "data_filter"):
        tar.extractall(folder, filter="data")
        return
    for member in tar.getmembers():
        name = os.path.normpath(member.name)
        if (not (member.isfile() or member.isdir()) or os.path.isabs(name) or os.path.splitdrive(name)[0]
                or name == os.pardir or name.startswith(os.pardir + os.sep)):
            raise RuntimeError(f"the results hold {member.name!r}, which is not a plain file inside their folder")
        target = os.path.join(folder, name)
        if member.isdir():
            os.makedirs(target, exist_ok=True)
            continue
        os.makedirs(os.path.dirname(target), exist_ok=True)
        with tar.extractfile(member) as source, open(target, "wb") as out:
            shutil.copyfileobj(source, out)


def Connector(region, name="", point=None, fixed="", force=(0.0, 0.0, 0.0), moment=(0.0, 0.0, 0.0), mass=0.0, inertia=(0.0, 0.0, 0.0)):
    """The nodes of a region as one rigid body: a proof mass that does not
    deform, a face that stays plane, the pad a torque acts on.

    The body has three displacements of its reference `point` (the centre
    of its nodes unless given) and three small rotations about it, named
    `x y z` and `a b c`; `fixed` holds some of them. `force` and `moment`
    act on the reference point; `mass` and `inertia` add to those of the
    material. The result has `connector_motion` (six numbers per body)."""
    return {"region": region, "name": name, "point": None if point is None else [float(v) for v in point], "fixed": fixed, "force": [float(v) for v in force],
            "moment": [float(v) for v in moment], "mass": float(mass), "inertia": [float(v) for v in inertia]}


def Joint(a, b, at, free=""):
    """A joint between the connectors number `a` and `b`, at the point `at`:
    the relative motions in `free` stay free and the rest are tied. `"c"` is
    a hinge about z, `"x"` a slider along x, `"abc"` a ball, `""` a weld."""
    return {"a": int(a), "b": int(b), "at": [float(v) for v in at], "free": free}


def static(model, fixed, loads=(), method="auto", tol=1e-8, max_iter=100000, connectors=(), joints=(), preconditioner="multigrid", device="auto"):
    """Static equilibrium. Returns displacement, stress, von Mises stress,
    reactions and strain energy. `method`: "direct" (sparse factorisation on
    the CPU), "iterative" (matrix-free conjugate gradients on the device) or
    "auto" (direct for a small model on a CPU; iterative on a GPU, and for a
    model of 300 000 nodes or more on any device). The iterative method is
    preconditioned with a multigrid cycle (`preconditioner="multigrid"`: tens
    of iterations whatever the size and the slenderness of the structure) or
    with the diagonal (`"jacobi"`). With `connectors` (and `joints` between
    them) regions move as rigid bodies; the study is then solved directly."""
    return run(model, {"type": "static", "fixed": fixed, "loads": list(loads), "method": method, "preconditioner": preconditioner, "tol": tol, "max_iter": max_iter,
                       "connectors": list(connectors), "joints": list(joints)}, device)


def modal(model, fixed=(), n_modes=6, shift_hz=None, prestress=(), method="auto", tol=1e-8, max_iter=100000,
          thermoelastic=False, temperature=293.15, film=None, slide=(), pml=None, rotation=None, connectors=(), joints=(), preconditioner="multigrid", device="auto"):
    """Eigenfrequencies and mode shapes (unit modal mass).

    `method`: "direct" (shift-invert Lanczos on a sparse factorisation, on
    the CPU), "iterative" (the block eigen-solver on the device, without a
    factorisation of the stiffness; `preconditioner` "multigrid" or
    "jacobi") or "auto" (direct on a CPU, iterative on a GPU).

    `prestress` is a list of static loads (residual stress, temperature,
    forces) whose stress stiffens or softens the modes. `thermoelastic`,
    `film` (a `SqueezeFilm`), `slide` (a list of `SlideFilm`) and `pml`
    (absorbing layers, a `Pml`) add the quality factors of those losses.

    `rotation` (rad/s, three components) gives in `rotating_frequencies` the
    frequencies seen in a frame turning at that rate: the Coriolis force
    splits degenerate pairs and the centrifugal force softens the modes.
    """
    study = {"type": "modal", "fixed": list(fixed), "n_modes": n_modes, "shift_hz": shift_hz, "prestress": list(prestress), "method": method, "preconditioner": preconditioner,
             "tol": tol, "max_iter": max_iter, "thermoelastic": thermoelastic, "temperature": temperature, "film": film, "slide": list(slide), "pml": pml,
             "rotation": None if rotation is None else [float(v) for v in rotation], "connectors": list(connectors), "joints": list(joints)}
    return run(model, study, device)


def harmonic(model, fixed, loads, freqs, alpha=0.0, beta=0.0, n_modes=None, q=None, probes=None, fields=(), pml=None, connectors=(), joints=(), device="auto"):
    """Frequency response to harmonic loads at `freqs` (Hz): the complex
    displacement at each probe (`probes`: name -> region; arrays `probe_<name>`
    of shape (frequencies, 3)). Solved directly with the material loss factors
    and Rayleigh damping (`alpha`, `beta`), or by superposition of `n_modes`
    modes with quality factor `q`. With `pml` (a `Pml`) the grid ends in
    absorbing layers: elastic waves that reach them leave, as into a support
    without end (direct solution)."""
    study = {"type": "harmonic", "fixed": fixed, "loads": loads, "freqs": [float(f) for f in freqs], "damping": {"alpha": alpha, "beta": beta},
             "n_modes": n_modes, "q": q, "probes": _probes(probes), "fields": list(fields), "pml": pml, "connectors": list(connectors), "joints": list(joints)}
    return run(model, study, device)


def transient(model, fixed, loads, signal, steps=0, duration=None, cfl=0.9, dt=None, absorbing=None, probes=None, snapshots=(), method="explicit", alpha=0.0, beta=0.0,
              device="auto"):
    """Time-domain response: `loads` scaled in time by `signal`, a dict such
    as `{"type": "tone_burst", "freq": 20e6, "cycles": 5}` (also `step`,
    `sine`, `gaussian`, `ricker`, `samples`).

    `method="explicit"` (the default) steps with central differences on the
    device, below the stability limit of the mesh (`cfl` times it, or `dt`):
    the method for waves. `absorbing` damps waves at the outer faces:
    `{"thickness": [[lo, hi]] * 3, "peak": rate}`.

    `method="implicit"` is the Newmark scheme with a direct solver on the
    CPU: any time step `dt`, so a slow motion (a step response, a shock) does
    not pay for the fastest wave of the mesh. `alpha` and `beta` are its
    Rayleigh damping (`C = alpha M + beta K`)."""
    study = {"type": "transient", "fixed": fixed, "loads": loads, "signal": signal, "steps": steps, "duration": duration, "cfl": cfl, "dt": dt,
             "absorbing": absorbing, "probes": _probes(probes), "snapshots": list(snapshots), "method": method, "damping": {"alpha": alpha, "beta": beta}}
    return run(model, study, device)


def electrostatics(model, terminals, domain=None, device="auto"):
    """Potential, field, charges, energy and the capacitance matrix between
    the terminals. `domain` limits the region where the field is solved."""
    return run(model, {"type": "electrostatics", "terminals": terminals, "domain": domain or Region()}, device)


def pull_in(model, fixed, terminals, travel, domain=None, steps=30, control=None, loads=(), device="auto"):
    """Pull-in of an electrostatic actuator. The terminal voltages are a
    pattern (for example 1 V on the actuation electrode); the result gives
    the factor on it (`voltage_factor`) at which the equilibrium is lost, and
    the equilibrium curve. `travel` is the largest displacement to explore
    (a good choice: 60 % of the gap)."""
    study = {"type": "pull_in", "fixed": fixed, "terminals": terminals, "domain": domain or Region(), "travel": travel, "steps": steps, "control": control, "loads": list(loads)}
    return run(model, study, device)


def bias(model, fixed, terminals, scales, domain=None, n_modes=0, motional=None, q=None, loads=(), stops=(), contacts=(), device="auto"):
    """Equilibrium at each factor of `scales` on the terminal voltages:
    displacement, capacitance matrix and, with `n_modes`, the modes softened
    by the field. `motional=(mode, terminal)` adds the equivalent circuit
    (Rm, Lm, Cm, C0) of that mode seen from that terminal, with quality
    factor `q`.

    With `stops` (`Stop`) or `contacts` (`Contact`) the structure may come
    to rest: each factor then starts from the state of the one before, so a
    list that rises and falls follows a switch through pull-in, onto its
    stop and back to its release (the rows have `touching` and
    `contact_force`). The stop must leave air between the electrodes."""
    study = {"type": "bias", "fixed": fixed, "terminals": terminals, "domain": domain or Region(), "scales": [float(s) for s in scales], "n_modes": n_modes,
             "motional": list(motional) if motional else None, "q": q, "loads": list(loads), "stops": list(stops), "contacts": list(contacts)}
    return run(model, study, device)


def fatigue(model, fixed, loads, steady=(), ratio=-1.0, blocks=(), target=1e6, device="auto"):
    """How long the structure lasts under a load that repeats.

    `loads` is the cycling load at its peak; it swings between that and
    `ratio` times it (-1: fully reversed; 0: from nothing to the peak), on
    top of the `steady` loads (a residual stress, a temperature). Materials
    with a stress-life curve, `fatigue={"coefficient", "exponent",
    "ultimate", "limit"}`, give the cycles to failure of each element
    (`life`), the damage per cycle, and the `safety` factor on the stress
    for the life `target`. `blocks` is a history of `{"factor", "cycles"}`
    whose damage adds up (Miner's rule); `life` then counts passes through
    the history.

    Materials with `weibull={"modulus", "scale", "reference"}` give the
    `failure_probability` of the structure under the peak load: the weakest
    link over its volume."""
    study = {"type": "fatigue", "fixed": fixed, "loads": list(loads), "steady": list(steady), "ratio": ratio, "blocks": [dict(b) for b in blocks], "target": target}
    return run(model, study, device)


def Stop(region, face, gap):
    """A rigid wall parallel to the faces of the structure facing `face` (in
    the region), `gap` beyond them: the faces cannot pass it."""
    return {"region": region, "face": face, "gap": float(gap)}


def Contact(axis, region=None, offset=0.0):
    """Faces of the structure that look at each other across a gap along
    `axis` ("x", "y" or "z") and may close it. `offset` keeps them that far
    apart when they touch (a stop bump, roughness)."""
    return {"axis": axis, "region": region or Region(), "offset": float(offset)}


def nonlinear(model, fixed, loads=(), large=False, steps=1, factors=None, dt=None, stops=(), contacts=(), probes=None, n_modes=0, tol=None, device="auto"):
    """Nonlinear statics.

    `large=True` takes the displacements as finite (membranes and beams
    that stiffen as they deflect, parts that turn far). Materials bring
    their own behaviour: `plasticity={"yield_stress", "hardening",
    "kinematic"}`, `hyperelastic={"c10", "c01", "c20", "c30", "bulk"}` (with
    `large`), `viscoelastic=[[share, time], ...]` and `creep={"coefficient",
    "exponent", "activation"}` (both with `dt`, the time of each step).
    `stops` (`Stop`) are rigid walls and `contacts` (`Contact`) faces of the
    structure that may meet.

    The loads and the prescribed displacements of `fixed` arrive in `steps`
    equal parts, or follow `factors` (one equilibrium per factor: load,
    unload, reverse). Returns for each step the motion of the probes
    (`probe_<name>`), the total `reaction`, the `contact_force`; and the
    last `displacement`, `stress`, `plastic_strain` and, with `n_modes`,
    the modes about the last state."""
    study = {"type": "nonlinear", "fixed": fixed, "loads": list(loads), "large": large, "steps": steps, "factors": [] if factors is None else [float(v) for v in factors], "dt": dt,
             "stops": list(stops), "contacts": list(contacts), "probes": _probes(probes), "n_modes": n_modes, "tol": tol}
    return run(model, study, device)


def bias_response(model, fixed, terminals, freqs, terminal, scale=1.0, n_modes=6, q=1000.0, domain=None, loads=(), probes=None, device="auto"):
    """The response of a biased electrostatic device to a small voltage on
    one terminal (its name or index), at `freqs` (Hz).

    The terminals are held at their voltages times `scale` (the bias); the
    structure takes its equilibrium; then the equations are linearised about
    it in the basis of `n_modes` modes, each with the quality factor `q`.
    The field softens and couples the modes and couples each to the
    terminal. Returns the `admittance` (complex), the motion of each probe
    per volt (`probe_<name>`, complex, one row per frequency), the
    `capacitance` at the bias, the `transduction` factor of each mode and
    the `frequencies` with the field in place."""
    names = [t["name"] for t in terminals]
    index = names.index(terminal) if isinstance(terminal, str) else int(terminal)
    study = {"type": "bias_response", "fixed": fixed, "terminals": terminals, "domain": domain or Region(), "scale": scale, "terminal": index, "freqs": [float(f) for f in freqs],
             "n_modes": n_modes, "q": q, "loads": list(loads), "probes": _probes(probes)}
    return run(model, study, device)


def electrostriction(model, fixed, terminals, domain=None, loads=(), device="auto"):
    """The strain a dielectric takes in its own field: the field of the
    terminals, then the static deformation. A material with
    `electrostriction=[M11, M12]` (m^2/V^2) strains by `M11 E^2` along the
    field and `M12 E^2` across it. The strain goes with the square of the
    voltage: a tone at `f` drives the structure at `2 f`."""
    return run(model, {"type": "electrostriction", "fixed": fixed, "terminals": terminals, "domain": domain or Region(), "loads": list(loads)}, device)


def ferroelectric(model, terminals, scales, domain=None, fixed=(), probes=None, device="auto"):
    """A ferroelectric through a voltage history: at each step the terminals
    are at their voltages times `scales[step]`, and the polarization of a
    material with `ferroelectric={"saturation", "remanent", "coercive"}`
    follows its hysteresis loop from where the step before left it.

    Returns `charges` (one row per step, one column per terminal: the loop
    of charge against voltage), the `mean_polarization` and the last
    `polarization` field. With `fixed`, and `strain=[Q11, Q12]` in the
    material, the motion made by the strain `Q P^2` of the polarization is
    solved at each step: `probe_<name>` (the butterfly loop) and the last
    `displacement`."""
    study = {"type": "ferroelectric", "terminals": terminals, "domain": domain or Region(), "scales": [float(v) for v in scales], "fixed": list(fixed), "probes": _probes(probes)}
    return run(model, study, device)


def piezoresistive(model, fixed, loads, terminals, probes=None, device="auto"):
    """Piezoresistors: the structure under its loads, then the current
    between the terminals with the resistivity that the stress leaves in
    the conductors that have `piezoresistive` coefficients (`"p_silicon"`,
    `"n_silicon"`, and both along <110>, in the library).

    Returns `resistance`, `resistance_unloaded`, their relative difference
    `resistance_change`, the currents, and for each probe the potential
    with and without the load (`probe_<name>`: the output of a bridge is a
    difference of two probes)."""
    return run(model, {"type": "piezoresistive", "fixed": fixed, "loads": list(loads), "terminals": terminals, "probes": _probes(probes)}, device)


def rom(model, fixed, terminals, n_modes=6, domain=None, step=0.02, device="auto", *,
        temperature=None, pressure=None, film=(), slide=(), thermoelastic=False, pml=None, pressures=None, expansion=None, losses=False, planar=None, lorentz=None):
    """A reduced-order model for a circuit simulator: the first `n_modes`
    modes (`frequencies`, `lambda`), their Coriolis couplings
    (`coriolis[i][j]`, a vector: a rotation rate W adds the force
    `2 W . coriolis[i][j] dq_j/dt` to mode i), their participation in rigid
    translations (`participation[i]`: an acceleration a adds `-a .
    participation[i]`), and the capacitance matrix of the terminals with
    its first and second derivatives along each mode (`capacitance`,
    `dcapacitance[mode]`, `d2capacitance[mode]`). The modal coordinates
    have unit modal mass. `acceleration_capacitance[i][j][axis]` gives
    zero-bias static F/(m/s²) in the retained modes (None for an unstable
    or unrestrained mode). `atomsim.circuits.rom_netlist` turns the result
    into a SPICE subcircuit.

    Pass `losses=True` or supply an environment argument to project the
    losses onto these same modes. The input layout is at 293.15 K. Specify
    package temperature in K, pressure in Pa, squeeze and slide films on
    selected faces, thermoelastic damping and an optional anchor PML.
    `pressures` gives the knots of the circuit's pressure sweep. The default
    spans three decades below the operating pressure to at least one atm.
    `expansion` sets a common linear dilation for a heterogeneous stack.
    Each entry of `loss_budget["modes"]` lists the individual and combined Q
    (None for zero loss), fractional frequency slope per K, and damping
    rates with their local temperature coefficients at the pressure knots.
    A `planar` pickup region projects the full stiffness and mass onto x
    and y translations there, using the first two modes as a basis.
    A `lorentz` block supplies oriented current paths, field direction,
    drive current, Q, temperature and three pickup terminal indices. Its
    output includes generalized forces, resonant differential capacitance
    per tesla and the Brownian equivalent field at each retained mode."""
    study = {"type": "rom", "fixed": fixed, "terminals": terminals, "domain": domain or Region(), "n_modes": n_modes, "step": step}
    if lorentz is not None:
        study["lorentz"] = lorentz
    if planar is not None:
        study["planar"] = planar
    films = [film] if isinstance(film, dict) else list(film or ())
    slides = [slide] if isinstance(slide, dict) else list(slide or ())
    if losses or films or slides or thermoelastic or pml or any(v is not None for v in (temperature, pressure, pressures, expansion)):
        if pressure is None:
            values = {f["pressure"] for f in films + slides}
            if len(values) > 1:
                raise ValueError("give a common package pressure for films at different pressures")
            pressure = next(iter(values), 101325.0)
        if temperature is None:
            temperature = model.temperature if isinstance(model, Model) else model.get("temperature")
        if pressures is None:
            if films or slides:
                import numpy as np
                if pressure <= 0:
                    raise ValueError("package pressure must be positive")
                pressures = np.geomspace(pressure * 1e-3, max(pressure, 101325.0), 25)
            else:
                pressures = ()
        study["environment"] = {"temperature": 293.15 if temperature is None else float(temperature),
                                "pressure": float(pressure), "pressures": list(pressures), "expansion": expansion,
                                "film": films, "slide": slides, "thermoelastic": thermoelastic, "pml": pml}
    return run(model, study, device)


def piezo_static(model, terminals, fixed=(), loads=(), device="auto"):
    """Static piezoelectric response: actuation by the terminal voltages,
    sensing of the loads (charges, open-circuit voltages of floating
    terminals)."""
    return run(model, {"type": "piezo", "analysis": "static", "fixed": list(fixed), "terminals": terminals, "loads": list(loads)}, device)


def piezo_modal(model, terminals, fixed=(), n_modes=6, port=0, shift_hz=None, device="auto"):
    """Resonances (all terminals shorted) and anti-resonances (terminal
    `port` open) of a piezoelectric resonator, and the effective coupling
    `k2_eff` of each resonance."""
    return run(model, {"type": "piezo", "analysis": "modal", "fixed": list(fixed), "terminals": terminals, "n_modes": n_modes, "port": port, "shift_hz": shift_hz}, device)


def piezo_admittance(model, terminals, freqs, fixed=(), port=0, alpha=0.0, beta=0.0, probes=None, fields=(), device="auto"):
    """Electrical admittance (S) at terminal `port` over `freqs` (Hz): one
    volt on the port, the other driven terminals at 0 V. The same solution
    holds the motion: `probes` returns the displacement amplitude of regions
    per volt (`probe_<name>`, complex, one row per frequency), `fields` the
    whole displacement field at the chosen frequency indices
    (`displacement_<i>`)."""
    study = {"type": "piezo", "analysis": "admittance", "fixed": list(fixed), "terminals": terminals, "port": port, "freqs": [float(f) for f in freqs], "damping": {"alpha": alpha, "beta": beta},
             "probes": _probes(probes), "fields": list(fields)}
    return run(model, study, device)


def piezo_harmonic(model, terminals, freqs, fixed=(), port=0, alpha=0.0, beta=0.0, probes=None, fields=(), device="auto"):
    """Frequency response of a piezoelectric device to one volt on terminal
    `port`: the displacement amplitudes at `probes`, the displacement fields
    at the frequency indices `fields`, and the admittance. (The study of
    `piezo_admittance` under the name of what an actuator asks for.)"""
    return piezo_admittance(model, terminals, freqs, fixed, port, alpha, beta, probes, fields, device)


def piezo_transient(model, terminals, signal, dt, steps=0, duration=None, volts=1.0, fixed=(), port=0, alpha=0.0, beta=0.0, probes=None, snapshots=(), device="auto"):
    """Response in time to a voltage on terminal `port`: `volts` times the
    shape `signal`, a dict as in `transient` (`{"type": "tone_burst",
    "freq": 2e3, "cycles": 5}`, `step`, `sine`, `gaussian`, `ricker`, or
    `{"type": "samples", "values": [...]}` for any waveform). The other
    driven terminals stay at 0 V. The Newmark scheme with a direct solver on
    the CPU: any time step `dt`; `alpha` and `beta` are the Rayleigh damping
    of the structure (`C = alpha M + beta K`). Returns `time`, `voltage`,
    `charge` (C on the port; its slope is the current), the displacement of
    each probe in time, the fields after the steps in `snapshots` and the
    last field."""
    study = {"type": "piezo", "analysis": "transient", "fixed": list(fixed), "terminals": terminals, "port": port, "signal": dict(signal), "volts": volts, "dt": dt, "steps": steps,
             "duration": duration, "damping": {"alpha": alpha, "beta": beta}, "probes": _probes(probes), "snapshots": list(snapshots)}
    return run(model, study, device)


def FixedTemperature(region, value=0.0):
    """Boundary condition of a thermal study: the nodes of a region held at
    a temperature."""
    return {"type": "temperature", "region": region, "value": value}


def HeatFlux(region, face, flux):
    """Heat flux (W/m^2) into the body through its free faces facing `face`
    ("x-", "x+", ...) in a region."""
    return {"type": "flux", "region": region, "face": face, "flux": flux}


def Convection(region, face, h, ambient=0.0):
    """Convection `h (T - ambient)` on free faces, `h` in W/m^2/K."""
    return {"type": "convection", "region": region, "face": face, "h": h, "ambient": ambient}


def Radiation(region, face, ambient=0.0, emissivity=None):
    """Radiation `emissivity sigma (T^4 - T_ambient^4)` from free faces to
    surroundings at `ambient`. Without `emissivity` each face takes that of
    its material."""
    return {"type": "radiation", "region": region, "face": face, "ambient": ambient, "emissivity": emissivity}


def HeatSource(region, power_density):
    """Heat generated in the elements of a region (W/m^3)."""
    return {"type": "source", "region": region, "power_density": power_density}


def Opening(region, face, pressure=0.0):
    """Flow condition: an opening at the edge of the grid, the faces of the
    fluid that face `face`, at a pressure (Pa)."""
    return {"type": "pressure", "region": region, "face": face, "value": float(pressure)}


def WallVelocity(region, velocity):
    """Flow condition: the velocity (m/s) of the fluid on the nodes of a
    region: a wall that slides, an inlet with a given flow."""
    return {"type": "velocity", "region": region, "value": [float(v) for v in velocity]}


def SlipWall(region, face):
    """Flow condition: a plane of symmetry at the edge of the grid, which
    the fluid slides along."""
    return {"type": "slip", "region": region, "face": face}


def flow(model, bcs, fixed=(), loads=(), two_way=False, heat=(), device="auto"):
    """Slow viscous flow through the fluid of the model (Stokes flow, the
    regime of microchannels), the forces it puts on the structure, and the
    heat it carries.

    Walls are wherever the fluid meets anything else, or the edge of the
    grid; `bcs` are `Opening`, `WallVelocity` and `SlipWall`. Returns the
    `velocity` and `pressure`, the `flow_rates` out of each opening, the
    `force` on every wall node and its sum on the structure (`wall_force`).

    With `fixed` the structure is solved under those forces (`displacement`,
    stress); with `two_way` the deformed channel changes the flow, to and
    fro until they agree. With `heat` (thermal conditions) the temperature
    is solved with the heat that the flow carries, in the fluid and in the
    solids around it."""
    study = {"type": "flow", "bcs": list(bcs), "fixed": list(fixed), "loads": list(loads), "two_way": two_way, "heat": list(heat)}
    return run(model, study, device)


def thermoviscous(model, freqs, bcs, probes=None, fields=(), device="auto"):
    """Sound in the gas of the model with its viscosity and heat conduction
    in full: the linearised Navier-Stokes equations for velocity, pressure
    and temperature at each frequency. Walls hold the gas still and at
    their own temperature, so the viscous and thermal boundary layers form
    on them as they do, in a cavity of any shape.

    `bcs` are those of `flow`: `Opening` (the sound pressure there),
    `WallVelocity` (a piston), `SlipWall` (a plane of symmetry). Returns the
    volume velocity out of each opening (`rates`, complex, one row per
    frequency), the pressure of each probe, and at the frequency indices in
    `fields` the `pressure_<i>`, `temperature_<i>` and `velocity_<i>`. The
    grid must resolve the boundary layers, `sqrt(2 mu / (rho w))` thick,
    where they matter; in a gap of even section the `narrow` fluid of
    `acoustic_harmonic` gives the same without a grid across it."""
    study = {"type": "thermoviscous", "freqs": [float(f) for f in freqs], "bcs": list(bcs), "probes": _probes(probes), "fields": list(fields)}
    return run(model, study, device)


def thermal(model, bcs, dt=None, steps=0, probes=None, initial=0.0, reference=None, velocity=None, device="auto"):
    """Temperature field: steady, or transient from the uniform temperature
    `initial` with time step `dt`.

    `bcs` is a list of `FixedTemperature`, `HeatFlux`, `Convection`,
    `Radiation` and `HeatSource` (dicts with `type` one of `temperature`,
    `flux`, `convection`, `radiation`, `source`).

    Temperatures are rises above 293.15 K, where the material properties are
    given; `reference=0` makes them kelvin (`reference` is the absolute
    temperature of the study's zero). Radiation, a thermal conductivity with
    a temperature coefficient and a material with a `phase_change` make the
    problem nonlinear: it is solved by Newton's method, in time by backward
    Euler steps. With a material that melts the result has the
    `liquid_fraction` at the end.

    `velocity` (steady state): the material moves through the grid at that
    velocity and carries its heat along; for the heat carried by a flow in
    channels see `flow`."""
    return run(model, {"type": "thermal", "bcs": bcs, "dt": dt, "steps": steps, "probes": _probes(probes), "initial": initial, "reference": reference,
                       "velocity": None if velocity is None else [float(v) for v in velocity]}, device)


def thermoelectric(model, terminals, bcs, dt=None, steps=1, initial=293.15, device="auto"):
    """Solve electric and heat transport with absolute temperatures in K.

    Material `seebeck=[S0, slope]` specifies V/K at 293.15 K and V/K².
    A floating electrode is equipotential with zero total current. Other
    electrodes prescribe voltage. Joule and Thomson fields are in W/m³,
    Peltier heat flux in W/m² and prescribed-temperature reactions in W
    (positive into the body). A time step requests backward Euler and returns
    the history of each terminal voltage and current.
    """
    return run(model, {"type":"thermoelectric","terminals":list(terminals),"bcs":list(bcs),
                       "dt":dt,"steps":steps,"initial":initial},device)


def joule(model, terminals, bcs, fixed=(), reference=None, device="auto"):
    """Thermal actuator chain: current between the terminals, Joule heat,
    temperature and, with `fixed`, thermal expansion and stress. Where a
    resistivity has a temperature coefficient (`tc_resistivity`), current
    and temperature are solved together. `reference` as in `thermal`."""
    return run(model, {"type": "joule", "terminals": terminals, "bcs": bcs, "fixed": list(fixed), "reference": reference}, device)


def acoustic_modal(model, n_modes=6, bcs=(), device="auto"):
    """Eigenmodes of the fluid of the model with rigid walls."""
    return run(model, {"type": "acoustic", "analysis": "modal", "n_modes": n_modes, "bcs": list(bcs)}, device)


def SoundRadiation(region, face):
    """Acoustic condition: plane waves leave through the free faces of the
    fluid facing `face` (the impedance `rho c`)."""
    return {"type": "radiation", "region": region, "face": face}


def Impedance(region, face, z):
    """Acoustic condition: a wall of specific impedance `z` (Pa s/m)."""
    return {"type": "impedance", "region": region, "face": face, "z": z}


def FixedPressure(region, value=0.0):
    """Acoustic condition: the pressure on the nodes of a region (0: a
    pressure release)."""
    return {"type": "pressure", "region": region, "value": value}


def WallAcceleration(region, face, accel):
    """Acoustic condition: a wall that accelerates into the fluid with the
    amplitude `accel` (m/s^2); for a velocity `v` at the angular frequency
    `w` that is `w v`, a quarter period ahead."""
    return {"type": "acceleration", "region": region, "face": face, "accel": accel}


def Pml(x=(0.0, 0.0), y=(0.0, 0.0), z=(0.0, 0.0), strength=6.0):
    """Absorbing layers at the outer faces of the grid: the thickness (m) at
    the low and the high face of each axis. Waves that enter a layer decay
    without reflection, as into open space. Give a layer half a wavelength
    and eight cells or more."""
    return {"thickness": [[float(v) for v in x], [float(v) for v in y], [float(v) for v in z]], "strength": strength}


def FarField(surface, points, baffle=None):
    """The pressure at `points` outside the grid, by the Helmholtz-Kirchhoff
    integral over the faces of the box `surface` (a region inside the fluid
    around every source and body). `baffle=("z", 0.0)`: the box rests on a
    rigid plane there, which is taken as an infinite baffle."""
    return {"surface": surface, "points": [[float(v) for v in p] for p in points], "baffle": None if baffle is None else [baffle[0], float(baffle[1])]}


def acoustic_harmonic(model, freqs, bcs=(), structure=False, fixed=(), loads=(), alpha=0.0, beta=0.0, probes=None, fields=(), pml=None, flow=None, far_field=None, device="auto"):
    """Pressure response of the fluid at `freqs` (Hz), alone or coupled to
    the structure (`structure=True` with its constraints and loads).

    `bcs`: `SoundRadiation`, `Impedance`, `FixedPressure`,
    `WallAcceleration` (dicts with `type` one of `radiation`, `impedance`,
    `pressure`, `acceleration`). `pml` (a `Pml`) closes the grid with
    absorbing layers; `flow` is a uniform mean flow of the fluid (m/s);
    `far_field` (a `FarField`) adds `far_pressure`, the pressure at points
    outside the grid (one row per frequency).

    Fluids with a `narrow` section or a `porous` frame take the complex
    density and compressibility of their boundary layers or pores."""
    study = {"type": "acoustic", "analysis": "harmonic", "freqs": [float(f) for f in freqs], "bcs": list(bcs), "structure": structure, "fixed": list(fixed), "loads": list(loads),
             "damping": {"alpha": alpha, "beta": beta}, "probes": _probes(probes), "fields": list(fields), "pml": pml, "flow": None if flow is None else [float(v) for v in flow],
             "far_field": far_field}
    return run(model, study, device)


def acoustic_transient(model, signal, dt, steps=0, duration=None, bcs=(), probes=None, snapshots=(), device="auto"):
    """The pressure in time from rest: the accelerating walls of `bcs`
    follow `signal` (a signal of the transient study), radiating and
    impedance walls take sound out. Newmark's rule, any time step; bring a
    tone in over a few periods (`{"type": "sine", "freq": f, "ramp": 2}`),
    since an abrupt start leaves the shortest waves of the grid ringing.
    Returns `time`, the pressure of each probe, the fields after the steps
    in `snapshots` (`pressure_<step>`) and the last field."""
    study = {"type": "acoustic", "analysis": "transient", "signal": dict(signal), "dt": dt, "steps": steps, "duration": duration, "bcs": list(bcs), "probes": _probes(probes),
             "snapshots": list(snapshots)}
    return run(model, study, device)


def RaySource(origin, count=0, directions=(), axis=None, half_angle=None):
    """Where rays start: `count` rays spread evenly over all directions, or
    over the cone around `axis` with `half_angle` (degrees); or explicit
    `directions`. The rays of a source share one watt."""
    return {"origin": [float(v) for v in origin], "count": int(count), "directions": [[float(v) for v in d] for d in directions],
            "axis": None if axis is None else [float(v) for v in axis], "half_angle": half_angle}


def Receiver(center, radius):
    """A sphere that records the rays passing through it."""
    return {"center": [float(v) for v in center], "radius": float(radius)}


def ray_acoustics(model, sources, max_time, receivers=(), absorption=0.0, speed_gradient=None, min_power=1e-6, paths=False, device="auto"):
    """Sound as rays through the fluids of the model, for spaces many
    wavelengths across. A ray is refracted between two fluids, reflected by
    everything else (each reflection takes the fraction `absorption` of its
    power) and bent by `speed_gradient`: the fraction per metre by which the
    speed of sound rises along x, y and z.

    Returns for each ray its end, time, remaining power and reflections;
    for each passage through a receiver the `arrival_time`, `arrival_power`,
    `arrival_ray` and `arrival_receiver`; and `intensity`, the sound
    intensity (W/m^2) at each receiver for sources of one watt. With
    `paths=True` also `path_points`, `path_times` and `path_start` (ray `i`
    owns the points `path_start[i]` to `path_start[i + 1]`)."""
    study = {"type": "rays", "sources": list(sources), "receivers": list(receivers), "max_time": max_time, "absorption": absorption,
             "speed_gradient": None if speed_gradient is None else [float(v) for v in speed_gradient], "min_power": min_power, "paths": paths}
    return run(model, study, device)


def validate(device="auto", case=None, verbose=True):
    """Run the validation cases on a device. Returns a list of
    dicts (name, unit, value, reference, error, passed)."""
    rows = [dict(name=n, unit=u, value=v, reference=r, error=e, passed=p) for n, u, v, r, e, p in _core.validate(device, case)]
    if verbose:
        for r in rows:
            print(f"{r['name'] + (' [' + r['unit'] + ']' if r['unit'] else ''):<62} {r['value']:>14.6e} {r['reference']:>14.6e} {100 * r['error']:>8.3f}%  {'ok' if r['passed'] else 'FAILED'}")
    return rows


# everything defined here is part of the package: studies, loads, boundary conditions
def _standalone_model():
    return {"grid": {"x": [], "y": [], "z": []}, "bodies": []}


def search_coil(coil, frequencies, *, device="cpu"):
    """Complex V/T and equivalent field noise for a loaded induction coil.

    Optional coil["feedback"] describes an opposing winding driven by the amplifier:
    gain (V/V), resistance (total series ohms), inductance and mutual (H), and
    area (signed effective square metres times turns). Transfer then refers to
    the amplifier output. Noise density is always in T/sqrt(Hz).
    """
    return run(_standalone_model(), dict(type="search_coil", coil=coil, frequencies=list(frequencies)), device)


def magnetic_head(strip, bridge, head, fields, *, device="cpu"):
    """Three oriented, synchronously flipped AMR axes and a midscale-biased ADC."""
    return run(_standalone_model(), dict(type="magnetic_head", strip=strip, bridge=bridge, head=head,
                                         fields=[list(b) for b in fields]), device)


def amr(strip, bridge, fields, *, straps=(), currents=(), device="cpu"):
    """Follow the magnetization minimum of an in-plane barber-pole strip bridge.

    Supply applied B in tesla in field-history order, strip dimensions in metres
    (length x, width y, thickness z), and optional strap currents in amperes.
    """
    return run(_standalone_model(), dict(type="amr",strip=strip,bridge=bridge,fields=[list(b) for b in fields],
                                         straps=list(straps),currents=[list(i) for i in currents]),device)


def fluxgate(ring, windings, law, *, fields, frequency, peak, samples=256, periods=4,
             imbalance=0., shock=0., feedback_current=0., device="cpu"):
    """Current-driven ring, open pickup, dc external field along x (T).

    Spectrum is [field, harmonic, real/imaginary] in peak volts, relative to cosine.
    Imbalance changes the amplitudes of the two drive half-waves. Shock applies an
    additional field for the first period. The last full period is returned.
    """
    excitation = dict(fields=list(fields), frequency=frequency, peak=peak, samples=samples, periods=periods,
                      imbalance=imbalance, shock=shock, feedback_current=feedback_current)
    return run(_standalone_model(),dict(type="fluxgate",ring=ring,windings=list(windings),
                                        law=law,excitation=excitation),device)


def magnetic_history(law, values, *, flux_driven=False, resolve_jumps=False, device="cpu"):
    """Local scalar Jiles–Atherton history from H (A/m) or prescribed B (T)."""
    return run(_standalone_model(), dict(type="magnetic_history", law=law, values=list(values), flux_driven=flux_driven, resolve_jumps=resolve_jumps), device)


def tape_loss(thickness, resistivity, mu_r, frequency, peak_b, *, device="cpu"):
    """Sinusoidal thin-sheet classical loss (W/m³) and linear skin depth (m)."""
    return run(_standalone_model(), dict(type="tape_loss", thickness=thickness, resistivity=resistivity, mu_r=mu_r,
                        frequency=frequency, peak_b=peak_b), device)


def wound_core(model, windings, direction, *, drive=None, device="cpu"):
    """Uniaxial material history at each magnetic grid cell, coupled to all windings."""
    return run(model, dict(type="wound_core", direction=list(direction), windings=list(windings), drive=drive), device)


def wound_ring(ring, windings, *, drive=None, device="cpu"):
    """Open-space annular sector reduction, optionally stepped with prescribed winding currents or voltages."""
    return run(_standalone_model(), dict(type="wound_ring", ring=ring, windings=list(windings), drive=drive), device)


def magnetostatic(model, *, applied=(0., 0., 0.), windings=(), axis=(0., 0., 1.), exterior_scale=6., device="cpu"):
    """Open-space static H (A/m), B (T) and M (A/m) averaged over grid cells.

    Each winding gives oriented paths (m), wire_radius (m), turns and current (A).
    Axis selects the component used for each body's magnetometric factor.
    exterior_scale sets the graded air extent in multiples of the largest grid span.
    """
    return run(model, {"type": "magnetostatic", "applied": list(applied), "windings": list(windings),
                       "axis": list(axis), "exterior_scale": exterior_scale}, device)


__all__ = sorted(name for name, value in list(globals().items()) if not name.startswith("_") and callable(value) and getattr(value, "__module__", None) == __name__)
