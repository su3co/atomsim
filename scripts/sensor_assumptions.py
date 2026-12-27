"""Recompute the one-at-a-time variations in the four measured-device pages."""
from pathlib import Path
import sys

import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"examples"))
import measured_birdbath_gyroscope as gyro
import measured_thermopile_strip as strip
import measured_pressure_bridge as bridge
import measured_accelerometer_array as array


def sweep(function, arguments):
    for name, variants in arguments.items():
        for value in variants:
            result = function(device="cpu",**{name:value})
            print(name,value,np.round(result,5))


if __name__ == "__main__":
    def shell(device,**kw):
        r = gyro.shell(device=device,**kw)
        return r["frequency"]/1000, abs(r["angular_gain"])
    sweep(shell, dict(thickness_gradient=(0.,.03,.04),shape_power=(.85,1.15),clamp_stations=(1,3)))
    def readout(device, **kw):
        ang, peak = gyro.pickup(np.deg2rad(2.558), 10769., **kw)
        return np.rad2deg(ang), peak*1e6
    sweep(readout, dict(arc=(14.,17.,20.), height=(35e-6,105e-6), amplitude=(.5e-9,2e-9),
                        bias=(.5,2.), feedback=(.1e-12,.4e-12), bleed=(.5e9,2e9),
                        open_loop_gain=(1e4,1e6)))
    sweep(strip.detector,dict(conductivities=((1.6,2.1),(13.,2.1),(3.,1.6),(3.,13.)),
          sheet_ohms=(160.,200.),leg=(225e-6,275e-6),front=(False,),centre_sheet=(2e-5,2e-4),
          fin=(True,"distributed"),temp=(290.,310.),power=(.1e-9,10e-9),gray=(True,)))
    sweep(bridge.sensitivity,dict(y_shift=(-24.,24.),turn=(3.,5.),pi_long=(1.25e-10,1.87e-10),
          pi_cross=(-.35e-10,-.53e-10),oxide_stress=(-300e6,-350e6),cap_stress=(0.,200e6),
          poly_stress=(-100e6,100e6)))
    sweep(array.figures,dict(slot_scale=(.8,1.2),gap_offset=(-1/38,1/38),width_offset=(-1/41,1/41),
          return_span=(1.2,1.6),backbone_width=(19.,21.),profiled_spring=(True,)))
