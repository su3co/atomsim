"""Compare a packaged gyro's specified output with a spacecraft rate budget."""
import numpy as np
from atomsim.inertial import allan_deviation
from _common import device


def budget(device="cpu"):
    """Sensonor STIM210, TS1545 rev. 19 (2019), nominal values at 25 °C."""
    if device not in ("auto","cpu"):
        raise ValueError("the sampled-rate calculation runs on the CPU")
    fs, arw = 100., .15
    # Integrated white measurement error of one-second averages. No flicker
    # or temperature error is inferred from this synthetic record.
    rng = np.random.default_rng(66)
    rates = rng.normal(0,arw*np.sqrt(fs)/60,2**18)
    _,deviation,_ = allan_deviation(rates,fs,[int(fs)])
    return float(60*deviation[0]), [(arw,.1,"deg/sqrt(h)"),(.3,10.,"deg/h"),
                                    (262.,50.,"Hz"),(400.,300.,"deg/s")]


if __name__=="__main__":
    estimate, rows = budget(device())
    for name,(value,target,unit) in zip(("angle random walk","bias instability","bandwidth","full scale"),rows):
        print(f"{name:20s} data sheet {value:g}, target {target:g} {unit}")
    print(f"White-record consistency check {estimate:.4f} deg/sqrt(h)")
