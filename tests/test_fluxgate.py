import numpy as np
import atomsim as am


def test_fluxgate_parity_and_spectrum():
    ring=dict(inner_radius=.009,outer_radius=.0091,height=.002,sectors=8)
    coils=[am.magnetics.toroid([0,0,0],.008,.010,.003,32)]
    for radius in [.014,.016]:
        coils.append([am.magnetics.rectangle([0,0,0],[0,2*radius,0],[0,0,radius/3])])
    w=[dict(paths=p,wire_radius=.0001) for p in coils]
    law=dict(ms=4e5,a=2.,k=2.,alpha=0.,c=.2)
    r=am.fluxgate(ring,w,law,fields=[-1e-6,0,1e-6],frequency=1000,peak=.2,device="cpu")
    z=np.fft.rfft(r.pickup,axis=1)*2/r.pickup.shape[1]
    v=r.pickup_spectrum
    np.testing.assert_allclose(v[:,2,0]+1j*v[:,2,1],z[:,2],atol=1e-15)
    assert abs(z[1,2]) < 1e-5*abs(z[0,2])
    np.testing.assert_allclose(z[0,2],-z[2,2],rtol=5e-5)
    assert min(r.saturation_fraction)>.97
