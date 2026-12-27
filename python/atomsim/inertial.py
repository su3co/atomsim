"""Statistics of a uniformly sampled inertial sensor output."""
import numpy as np


def allan_deviation(rate, sample_rate, factors=None):
    """Overlapping Allan deviation of rate samples, in the input rate units.

    Return averaging times (seconds), deviations and the number of overlapping
    differences. The differences at a given averaging time are correlated.
    """
    y = np.asarray(rate, dtype=float)
    if y.ndim != 1 or len(y) < 2 or not np.all(np.isfinite(y)):
        raise ValueError("give at least two finite, uniformly spaced rates")
    if not np.isfinite(sample_rate) or sample_rate <= 0:
        raise ValueError("sample rate must be positive")
    if factors is None:
        factors = 2**np.arange(int(np.log2(len(y)/2))+1)
    m = np.asarray(factors)
    if m.ndim != 1 or not np.issubdtype(m.dtype,np.integer) or np.any((m<1)|(m>len(y)//2)):
        raise ValueError("averaging factors must be positive integers up to half the record")
    # Include the initial phase at sample boundary zero. Removing the mean
    # avoids integrating a large DC offset into every subsequent difference.
    phase = np.r_[0.0, np.cumsum(y-y.mean())]
    dev = []
    for k in m:
        dif = (phase[2*k:]-2*phase[k:-k]+phase[:-2*k])/k
        dev.append(np.sqrt(np.mean(dif*dif)/2))
    return m/sample_rate, np.array(dev), len(y)-2*m+1
