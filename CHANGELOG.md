# Changelog

## 0.1.1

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
