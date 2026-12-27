"""Matsui et al., Transducers 2015, eqs. (2–5) and Figs. 6–9."""
import numpy as np

import atomsim as am
from _common import device, table

UM = 1e-6
FINGERS = 16
HEIGHT = 5.0  # µm
RHO = 2329.0  # kg/m³, crystalline silicon
G = 9.80665
EPS = 8.8541878128e-12

# Nine equally spaced depths, from top to bottom. Scale bars in source figures.
# Conference paper Fig. 7b, two adjacent near and far gaps, 38 pixels/µm.
NEAR_GAP = np.array([16, 22.5, 24, 24.5, 24.5, 24.5, 25, 24.5, 26])/38
FAR_GAP = np.array([42, 48, 50.5, 50.5, 51, 51, 51, 52, 55])/38
# Process report F-15-KT-0094 Fig. 3b, two adjacent spring legs, 41 pixels/µm.
SPRING_WIDTH = np.array([17, 8.5, 7.5, 7, 7.5, 7, 7, 7, 6])/41


def rotor_area(perforated, slot_scale=1., backbone_width=20.):
    """Area in µm² of the backbone, both finger banks and the release slots."""
    backbone = 71 * backbone_width
    fingers = 2 * FINGERS * 25 * 1.8
    slots = 6 * 7 * 10.2 * .8 * slot_scale if perforated else 0.
    return backbone + fingers - slots


def spring_section(width):
    """Integrate the area and centroidal inertias of a symmetric tapered section."""
    # Three-point Gauss integration on each linear portion is exact through degree 5.
    u, weights = np.polynomial.legendre.leggauss(3)
    dz = HEIGHT * UM / (len(width) - 1)
    z = dz * (np.arange(len(width)-1)[:, None] + (u+1)/2)
    w = UM * (width[:-1, None] + np.diff(width)[:, None] * (u+1)/2)
    da = weights * dz/2 * w
    area = da.sum()
    centroid = (z * da).sum()/area
    iz = (w**2 * da).sum()/12
    # Torsion is decoupled from the in-plane mode. Use the narrow-strip limit.
    return dict(area=area, iy=((z-centroid)**2 * da).sum(), iz=iz, j=4*iz)


def capacitance_gradient(profiled, gap_offset=0.):
    """Array differential dC/dx in F/m, using the sidewalls in eq. (2)."""
    def mean_inverse_square(width):
        # Integral over normalized depth when the gap interpolates linearly.
        return np.mean(1/(width[:-1] * width[1:]))
    near = mean_inverse_square(NEAR_GAP+gap_offset) if profiled else 1/.5**2
    far = mean_inverse_square(FAR_GAP+gap_offset) if profiled else 1/1.2**2
    return 100 * 2 * EPS * HEIGHT * 25 * (FINGERS*near - (FINGERS-1)*far)


def gas_stiffness(gap, frequency, closed_bottom=False, cells=64):
    """Complex single-face stiffness (N/m) of an air-filled finger gap at 20 °C."""
    # Linear isothermal Reynolds equation through the device depth. No end leakage
    # along the 25 µm finger. Top is open. Bottom vents into the released cavity.
    ambient, viscosity = 101325., 1.81e-5
    omega = 2*np.pi*frequency
    edges = np.linspace(0, 1, cells+1)
    centres = (edges[1:]+edges[:-1])/2
    depths = np.linspace(0, 1, len(gap))
    dz = HEIGHT*UM/cells
    faces = np.interp(edges, depths, gap)*UM
    widths = np.interp(centres, depths, gap)*UM
    conductance = ambient*faces**3/(12*viscosity*dz**2)
    # The boundary faces are half a cell away from the adjacent pressure unknowns.
    conductance[0] *= 2
    conductance[-1] *= 0 if closed_bottom else 2
    off_diag = -conductance[1:-1]
    operator = (np.diag(conductance[:-1] + conductance[1:] + 1j*omega*widths)
                + np.diag(off_diag, 1) + np.diag(off_diag, -1))
    pressure_per_metre = np.linalg.solve(operator, np.full(cells, 1j*omega*ambient))
    return 25*UM*dz*pressure_per_metre.sum()


def figures(perforated=True, profiled_gap=True, profiled_spring=False, device="cpu", *, slot_scale=1.,
            gap_offset=0., width_offset=0., return_span=1.4, backbone_width=20.):
    """Return the in-plane pole in kHz and the quasistatic array slope in fF/g."""
    if device not in ("auto", "cpu"):
        raise ValueError("this frame study uses the CPU")
    # E along <110>. Poisson's ratio does not enter the in-plane bending problem.
    silicon = am.Material("device silicon", young=169e9, density=RHO, poisson=.22)
    frame = am.Frame(silicon, shear=False)
    mass = rotor_area(perforated,slot_scale,backbone_width) * HEIGHT * UM**3 * RHO
    centre = frame.node(0, 0)
    frame.mass(centre, mass)
    # Reflection symmetry decouples translation along x from other rotor DOFs.
    frame.fix(centre, "yzabc")
    width = SPRING_WIDTH if profiled_spring else np.array([.3, .3])
    section = spring_section(width+width_offset)
    for sx in (-1, 1):
        for sy in (-1, 1):
            x = sx * 35.5
            pts = [(x+sx*return_span, sy*10), (x+sx*return_span, sy*35), (x, sy*35), (x, sy*10)]
            nodes = [frame.node(px*UM, py*UM) for px, py in pts]
            for start, end in zip(nodes, nodes[1:]):
                frame.line(start, end, 6, section=section)
            frame.fix(nodes[0])
            frame.link(centre, nodes[-1])
    displacement = frame.static([am.Acceleration([G, 0, 0])]).displacement[centre, 0]
    frequency = frame.modal(1).frequencies[0]
    return frequency/1000, abs(displacement) * capacitance_gradient(profiled_gap,gap_offset) * 1e15


if __name__ == "__main__":
    dev = device()
    rows = []
    for name, settings, measured in [
        ("etched gaps, reported spring width", {}, (60., .99)),
        ("mask gaps", dict(profiled_gap=False), (None, None)),
        ("SEM spring section", dict(profiled_spring=True), (None, None)),
        ("filled slots", dict(perforated=False), (None, None)),
    ]:
        frequency, sensitivity = figures(device=dev, **settings)
        rows.extend([(name+" resonance", frequency, measured[0], "kHz"),
                     (name+" array slope", sensitivity, measured[1], "fF/g")])
    # Consistency check only: substitute the reported peak in the single-mode limit.
    conditional = G / (2*np.pi*60e3)**2 * capacitance_gradient(True) * 1e15
    rows.append(("array slope conditional on measured peak", conditional, .99, "fF/g"))
    rotor_mass = rotor_area(True)*HEIGHT*UM**3*RHO
    pole, _ = figures(device=dev)
    missing_stiffness = rotor_mass*(2*np.pi*1000)**2*(60**2-pole**2)
    rows.append(("rotor stiffness increment to 60 kHz", missing_stiffness, None, "N/m"))
    for closed, name in [(False, "vented bottom"), (True, "closed bottom")]:
        near = gas_stiffness(NEAR_GAP, 60000, closed_bottom=closed)
        far = gas_stiffness(FAR_GAP, 60000, closed_bottom=closed)
        film = 2*(FINGERS*near + (FINGERS-1)*far)
        rows.append((name+" gas storage at 60 kHz", film.real, None, "N/m"))
    table("Matsui et al. 10 by 10 accelerometer array at 20 °C", rows)
