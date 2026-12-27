"""Whole-angle birdbath gyroscope of Woo et al., MEMS 2014 (pp. 20–23)."""
import numpy as np
import atomsim as am
from _common import device, table

MM = 1e-3
# Fused silica, room temperature. Heraeus, Fused Quartz and Fused Silica for Optical Applications.
E, NU, RHO = 72e9, .16, 2200.


def shell(section_count=36, thickness_gradient=.038, thickness_error=0., device="cpu", shape_power=1., clamp_stations=1):
    inner, outer, height = .5*MM, 2.5*MM, 1.55*MM
    angle = np.linspace(0,np.pi,2*section_count+1)
    half = (outer-inner)/2
    radius = inner + half*(1-np.cos(angle))
    z = -height*np.sin(angle)**shape_power
    thickness = .070*MM + thickness_gradient*z
    normal = np.column_stack((height*shape_power*np.cos(angle),half*np.sin(angle)**(2-shape_power)))
    normal /= np.linalg.norm(normal,axis=1)[:,None]
    mid = np.column_stack((radius,z))
    points = (mid[:,None,:]+np.array([-.5,0,.5])[None,:,None]*
              (thickness[:,None]*normal)[:,None,:])
    return am.harmonic_shell(points, young=E, poisson=NU, density=RHO, fixed=range(3*clamp_stations),
                             thickness_error=thickness_error, device=device)


def solve(section_count=36, thickness_gradient=.038, device="cpu"):
    pair = shell(section_count,thickness_gradient,device=device)
    return pair["frequency"]/1000, abs(pair["angular_gain"])


def sector_charge(angle, arc=17., amplitude=1e-9):
    """Reconstruct the standing-wave azimuth from circumferential sense charge.

    A unit bias, nanometre rim amplitude and common height normalize the
    signal. The angle ratio is independent of these three scale factors.
    """
    azimuth = np.arange(16)*2*np.pi/16
    half_width = np.deg2rad(arc/2)  # estimated active arc in Woo, Fig. 3
    gap, radius = 13.2e-6, 2.5e-3
    theta, weights = np.polynomial.legendre.leggauss(8)
    phase = azimuth[:,None]+half_width*theta
    # Differential capacitance per metre of active wall, for each finite arc.
    travel = amplitude*np.cos(2*(phase-angle))
    charge = 8.8541878128e-12*radius*half_width*((travel/(gap*(gap-travel)))@weights)
    return azimuth,charge


def electrode_angle(angle):
    azimuth,charge = sector_charge(angle)
    cosine = charge@np.cos(2*azimuth)
    sine = charge@np.sin(2*azimuth)
    return np.arctan2(sine,cosine)/2


def pickup(angle, frequency, arc=17., height=70e-6, bias=1., *, amplitude=1e-9,
           feedback=0.2e-12, bleed=1e9, open_loop_gain=1e6):
    """AC electrode current = j omega Vbias delta-C, into sixteen charge amplifiers."""
    import electronsim as es
    azimuth, per_height = sector_charge(angle, arc, amplitude)
    lines = []
    for i,dq in enumerate(per_height*height*bias):
        lines.append(f"I{i} 0 s{i} ac {2*np.pi*frequency*abs(dq)} {90 if dq>=0 else -90}")
        lines.append(am.circuits.charge_amplifier(str(i), f"s{i}", f"o{i}", feedback, bleed, open_loop_gain))
    ac = es.Circuit("\n".join(lines)).ac("lin",1,frequency,frequency)
    v = np.array([-ac[f"v(o{i})"][0].real for i in range(len(azimuth))])
    return np.arctan2(v@np.sin(2*azimuth), v@np.cos(2*azimuth))/2, np.max(abs(v))


if __name__ == "__main__":
    dev = device()
    pair = shell(thickness_error=.001, device=dev)
    hz, g = pair["frequency"], abs(pair["angular_gain"])
    body = np.deg2rad(10.)
    angle, peak = pickup(g*body, hz)
    table("Woo et al. whole-angle birdbath gyroscope",[
        ("wineglass pair centre",hz/1000,(10.454+10.464)/2,"kHz"),
        ("standing-wave angle per body angle",angle/body,.27,"rad/rad"),
        ("split, assumed 0.1% fourth-harmonic thickness error",abs(np.diff(pair["frequencies"])[0]),10.,"Hz"),
        ("largest sector amplifier output",peak*1e6,None,"uV")])
