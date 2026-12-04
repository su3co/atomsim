# Changelog

## 0.1.1

- Piezoelectric devices in time: `piezo_transient` steps the coupled
  equations under a voltage waveform on a terminal (Newmark, any time step)
  and returns the motion, the fields and the charge. `piezo_harmonic` returns
  the motion per volt at each frequency (probes and whole fields) with the
  admittance; `piezo_admittance` takes `probes` and `fields` too.
- Examples: a piezoelectric loudspeaker for the ear (`mems_speaker.py`: the
  flaps, the sound pressure level in the closed ear canal, a tone burst in
  time), a scanning micromirror (`micromirror.py`: torsion, air damping,
  pull-in, a resonant scan in time), a grating light valve
  (`grating_light_valve.py`: the ribbons here, their diffraction orders in
  lightsim's FDTD, the light against the voltage), and the gyroscope run in
  time (drive start-up, then the chip turns). Three of them write an
  animated image of the motion (`--animate`).
- A device string (`vulkan:0`, `metal:0`) names the same GPU for as long as
  the program runs: the driver is asked for its devices once. 0.1.0 asked at
  every call. On an NVIDIA GB10 (arm64 Linux, driver 580) the Vulkan driver
  stops reporting the GPU after about a dozen such requests in one process,
  and `vulkan:0` then named the next device, the software one: the results
  stayed right and the runs became slow. `cuda:0` and `device="auto"`, which
  takes CUDA on that machine, were not affected.

## 0.1.0

The first release: static, modal, frequency-response and transient
mechanics, electrostatics and pull-in, piezoelectricity, heat, acoustics and
damping, reduced-order models as circuits; the CPU, NVIDIA GPUs through CUDA,
AMD, Intel and NVIDIA GPUs through Vulkan, Apple GPUs through Metal; the
Python package with the `atomsim` command.
