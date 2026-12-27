"""Whole-angle birdbath gyroscope of Woo et al., MEMS 2014 (pp. 20–23)."""
import numpy as np
from _common import device, table

MM = 1e-3
# Fused silica, room temperature. Heraeus, Properties of Quartz Glass.
E, NU, RHO = 72e9, .16, 2200.


def quadratic(x):
    return np.array([x*(x-1)/2, 1-x*x, x*(x+1)/2]), np.array([x-.5,-2*x,x+.5])


def solve(section_count=36, thickness_gradient=.038, device="cpu"):
    """Solve the three-dimensional n=2 cylindrical elasticity Fourier component.

    Biquadratic solids follow the meridian and resolve the wall through its
    thickness. U,W multiply cos(2 phi), V multiplies sin(2 phi).
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import eigsh
    if device not in ('auto','cpu'):
        raise ValueError("the meridional elasticity study uses the CPU")
    inner, outer, height = .5*MM, 2.5*MM, 1.55*MM
    angle = np.linspace(0,np.pi,2*section_count+1)
    half = (outer-inner)/2
    radius = inner + half*(1-np.cos(angle))
    z = -height*np.sin(angle)
    thickness = .070*MM + thickness_gradient*z
    normal = np.column_stack((height*np.cos(angle),half*np.sin(angle)))
    normal /= np.linalg.norm(normal,axis=1)[:,None]
    mid = np.column_stack((radius,z))
    points = (mid[:,None,:]+np.array([-.5,0,.5])[None,:,None]*
              (thickness[:,None]*normal)[:,None,:]).reshape(-1,2)
    shear = E/(2*(1+NU))
    lame = E*NU/((1+NU)*(1-2*NU))
    elastic = np.diag([2*shear]*3+[shear]*3)
    elastic[:3,:3] += lame
    xi, wi = np.polynomial.legendre.leggauss(3)
    rows, cols, stiffness, mass, cross = [], [], [], [], []
    for i in range(section_count):
        nodes = np.arange(6*i,6*i+9)
        dofs = (3*nodes[:,None]+np.arange(3)).ravel()
        rows.extend(np.repeat(dofs,27))
        cols.extend(np.tile(dofs,27))
        ke,me,ce = np.zeros((3,27,27))
        for x,wx in zip(xi,wi):
            nx,dx = quadratic(x)
            for y,wy in zip(xi,wi):
                ny,dy = quadratic(y)
                n = np.outer(nx,ny).ravel()
                local = np.array([np.outer(dx,ny).ravel(),np.outer(nx,dy).ravel()])
                jac = local@points[nodes]
                dr,dz = np.linalg.solve(jac,local)
                r = n@points[nodes,0]
                volume = wx*wy*abs(np.linalg.det(jac))*np.pi*r
                b = np.zeros((6,27))
                b[0,0::3] = dr
                b[1,0::3], b[1,1::3] = n/r, 2*n/r
                b[2,2::3] = dz
                b[3,0::3], b[3,1::3] = -2*n/r, dr-n/r
                b[4,1::3], b[4,2::3] = dz, -2*n/r
                b[5,0::3], b[5,2::3] = dz, dr
                ke += (b.T@elastic@b)*volume
                nodal_mass = RHO*np.outer(n,n)*volume
                for axis in range(3):
                    me[axis::3,axis::3] += nodal_mass
                ce[0::3,1::3] += nodal_mass
        stiffness.extend(ke.ravel())
        mass.extend(me.ravel())
        cross.extend(ce.ravel())
    def supported(data):
        matrix = coo_matrix((data,(rows,cols)),shape=(3*len(points),)*2).tocsr()
        return matrix[9:,9:]
    k,m,c = (supported(a) for a in (stiffness,mass,cross))
    freq2, modes = eigsh(k, k=1, M=m, sigma=0., v0=np.ones(k.shape[0]))
    v = modes[:,0]
    gain = abs(v@(c@v))/(v@(m@v))
    return np.sqrt(freq2[0])/(2*np.pi*1000), gain


def electrode_angle(angle):
    """Reconstruct the standing-wave azimuth from circumferential sense charge.

    A unit bias, nanometre rim amplitude and common height normalize the
    signal. The angle ratio is independent of these three scale factors.
    """
    azimuth = np.arange(16)*2*np.pi/16
    half_width = np.deg2rad(8.5)  # estimated active arc in Woo, Fig. 3
    gap, radius = 13.2e-6, 2.5e-3
    theta, weights = np.polynomial.legendre.leggauss(8)
    phase = azimuth[:,None]+half_width*theta
    # Differential capacitance per metre of active wall, for each finite arc.
    travel = 1e-9*np.cos(2*(phase-angle))
    charge = 8.8541878128e-12*radius*half_width*((travel/(gap*(gap-travel)))@weights)
    cosine = charge@np.cos(2*azimuth)
    sine = charge@np.sin(2*azimuth)
    return np.arctan2(sine,cosine)/2


if __name__ == "__main__":
    f,g = solve(device=device())
    body = np.deg2rad(10.)
    measured_angle = electrode_angle(g*body)-electrode_angle(0.)
    table("Woo et al. whole-angle birdbath gyroscope",[
        ("wineglass pair centre",f,(10.454+10.464)/2,"kHz"),
        ("standing-wave angle per body angle",measured_angle/body,.27,"rad/rad")])
