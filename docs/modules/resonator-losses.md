# Resonator losses and thermal motion

A reduced model can use the structure's losses throughout the readout. For a
moving silicon plate above a wall, for example,

```python
under = am.where(z=0, material="silicon")
rom = am.rom(model, fixed, terminals, n_modes=2, device="cpu",
             film=am.SqueezeFilm(under, "z-", 2e-6),
             slide=[am.SlideFilm(under, "z-", 2e-6)],
             temperature=298.15, pressure=1000, thermoelastic=True)
print(rom.loss_budget["modes"][0])
sub = am.circuits.rom_netlist(rom)
```

The squeeze film acts on normal velocity, the slide film on tangential
velocity. Each uses its own gap and selected free faces. Their projected
damping rates add. A material with loss tangent η contributes
`1/Q = φᵀ Kη φ / λ` where the eigenvector has unit modal mass and
`λ = ω₀²`. The thermoelastic term uses the temperature field driven by
modal strain. Anchor radiation requires a meshed support and an absorbing
layer supplied as `pml=`. The budget reports each Q and the reciprocal sum.
A null Q denotes zero contribution. An explicitly supplied `q=` overrides
the projection. A ROM made without environment arguments retains its
historical circuit default of 1000.

## Package pressure and temperature

In the linearized isothermal Reynolds calculation the gas viscosity is
`μ/(1 + 9.638 Kn^1.159)`, with `Kn = mean_free_path/gap`. The frequency
is the elastic mode frequency. The circuit uses the real dissipative part
of the film impedance there. Strong gas springs, correlated modal forces
and changes in mode shape across a resonance require a coupled calculation.
The rectangular plate test uses the independent double sine series from
Blech with the effective viscosity from Veijola and covers 100 Pa to
100 kPa. This checks the published model. Molecular accommodation and
edge venting can differ in an actual package. [Blech, 1983, *On Isothermal Squeeze Films*](https://doi.org/10.1115/1.3254692).
[Veijola et al., 1995, *Equivalent-circuit model of the squeezed gas film in a silicon accelerometer*](https://doi.org/10.1016/0924-4247(95)00995-7).

The subcircuit accepts `pressure` (Pa) and `tdev` (K) on the instance.
Specify the tabulation points using `pressures=`. The exported damping is
interpolated in log damping versus log pressure and held at the end values.
Gas properties refer to 293.15 K. With the specified constant viscosity the
density scales as p/T and the mean free path as √T/p.

At the operating temperature the solver evaluates the material properties,
expands the reference grid and conserves each cell's mass. Uniform dilation
requires a common linear expansion coefficient. Supply the effective
coefficient explicitly for a stack. Thermal mismatch stress requires a
separate prestress analysis. The circuit linearizes each modal frequency
from the stiffness Rayleigh quotient and each log damping rate from two
nearby temperatures with the operating mode shape held fixed. For a uniform
solid this gives `(1/f) df/dT = (TC_E + α)/2` at the reference temperature.
A common dilation by s scales electrode gaps and areas by s and s² and
therefore scales C, dC/dq and d²C/dq² by s, 1 and 1/s. For large
temperature excursions or close mode crossings, repeat the structural
reduction at the desired temperature.

## Noise seen by the circuit

The unit-mass loop has inductance 1 and capacitance 1/ω₀². At damping rate
b the one-sided force spectrum is `4 kB Tdev b`. The displacement spectrum
is that value divided by `(ω₀² − ω²)² + b²ω²`. Multiply by φ² to refer it
to displacement at a point. Integration over positive frequencies gives
`φ² kB Tdev/ω₀²`. [Hauer et al., 2013, *A general procedure for thermomechanical calibration of nano/micro-mechanical resonators*](https://arxiv.org/abs/1305.0557).

Electronsim evaluates resistor noise at its circuit temperature. The loop
uses a real resistor `b Tdev/Tbath` and a controlled voltage that restores
the deterministic damping b. Set the instance parameter `tbath` to the
global SPICE temperature in kelvin if changing `.temp` from 27 °C. Both the
frequency-domain noise and noise in time then use the same physical noise
source. The seeded time-domain example in the tests requires electronsim
with `Circuit.transient_noise`, available in [revision dd9ad99](https://github.com/su3co/electronsim/commit/dd9ad99bd71d04de2ff962dd030ad3918efe0ab1).
Install that revision with `pip install git+https://github.com/su3co/electronsim@dd9ad99bd71d04de2ff962dd030ad3918efe0ab1`.

## Silicon frequency drift

Run `python examples/resonator_noise.py --device cpu`. The example uses a
silicon beam along [110], a scalar stiffness coefficient of −60 ppm/K
and expansion of 2.6 ppm/K. Its computed slope at 25 °C is −28.71 ppm/K.
Jaakkola et al. measured −27.8 ppm/K for the length-extensional mode at
0° on wafer B0.6, boron-doped to 0.6 × 10¹⁹ cm⁻³ (Table II). The
difference is −0.91 ppm/K. The scalar stiffness slope omits the dependence
of the individual elastic constants on doping. The example uses a specified
material loss tangent for its thermal-noise check. [Hopcroft, Nix and Kenny, 2010, *What is the Young's modulus of silicon?*](https://doi.org/10.1109/JMEMS.2009.2039697).
[Jaakkola et al., 2014, *Determination of doping and temperature dependent elastic constants of degenerately doped silicon from MEMS resonators*](https://doi.org/10.1109/TUFFC.2014.3007).
