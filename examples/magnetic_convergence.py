"""Refine a sphere and long rods independently of the surrounding air grid."""
import argparse
import numpy as np
import atomsim as am


def measure(shape, aspect, n, nz, padding, device):
    half = np.array([1., 1., aspect])
    counts = [n,n,nz]
    axes = [(np.arange(-padding, count+padding+1)*2/count-1)*rad
            for count,rad in zip(counts, half)]
    if shape == "sphere":
        body = am.Sphere([0,0,0], 1)
    else:
        body = am.Cylinder([0,0], 1, [-aspect,aspect])
    model = {"grid": {k: x.tolist() for k,x in zip("xyz",axes)},
             "materials": {"core": {"magnetic": {"permeability": 100001.}}},
             "bodies": [dict(body, material="core")]}
    result = am.magnetostatic(model, applied=[0,0,1], device=device)
    solid = result.fill >= 0.5
    middle = solid.shape[2]//2
    hz = result.H[...,2]
    mz = result.M[...,2]
    plane = solid[:,:,middle]
    nf = (1-hz[:,:,middle][plane].mean())/mz[:,:,middle][plane].mean()
    body = result.magnetic_bodies["core"]
    return hz[solid].mean(), body["moment"][2], body["demagnetizing_factor"], nf


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    print("shape  L/D  transverse axial air_cells  mean_Hz(A/m)  moment(A m²)  Nm  Nmid")
    for shape,aspect in [("sphere",1), ("rod",10), ("rod",50)]:
        for n,nz in ([(6,6),(8,8),(10,10)] if shape=="sphere" else [(4,15),(4,51),(4,85)]):
            for padding in [0,2]:
                print(shape,aspect,n,nz,padding,*["%.8g" % x for x in
                      measure(shape,aspect,n,nz,padding,args.device)],flush=True)
