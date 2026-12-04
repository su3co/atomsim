"""atomsim: structural mechanics, acoustics and MEMS multiphysics on GPUs.

The solver is written in Rust: brick finite elements on a structured grid,
applied matrix-free on GPUs (kernels compiled from Rust to PTX with NVIDIA
cuda-oxide) and factorised directly on CPUs. This package builds models and
studies and returns results as NumPy arrays.

    import atomsim as am

    model = am.Model(cell=[2.5e-6, 5e-6, 1e-6])
    model.add(am.Box([0, 0, 0], [200e-6, 10e-6, 2e-6]), "polysilicon")
    modes = am.modal(model, fixed=[am.Fixed(am.where(x=0))], n_modes=4)
    print(modes.frequencies)
"""

from ._core import __version__, devices  # noqa: F401
from . import circuits, materials, optics, plot  # noqa: F401
from .materials import Material  # noqa: F401
from .model import Box, Cylinder, Model, Prism, Region, Sphere, where  # noqa: F401
from .result import Result  # noqa: F401
from .studies import (  # noqa: F401
    Acceleration,
    Fixed,
    Force,
    Pressure,
    ResidualStress,
    Spec,
    SqueezeFilm,
    Terminal,
    Thermal,
    acoustic_harmonic,
    acoustic_modal,
    bias,
    rom,
    electrostatics,
    harmonic,
    joule,
    modal,
    piezo_admittance,
    piezo_harmonic,
    piezo_modal,
    piezo_static,
    piezo_transient,
    pull_in,
    run,
    static,
    thermal,
    transient,
    validate,
)

__all__ = [
    "Model", "Box", "Prism", "Cylinder", "Sphere", "Region", "where", "Material", "Result",
    "Fixed", "Force", "Pressure", "Acceleration", "Thermal", "ResidualStress", "Terminal", "SqueezeFilm", "Spec",
    "static", "modal", "harmonic", "transient", "electrostatics", "pull_in", "bias", "rom",
    "piezo_static", "piezo_modal", "piezo_admittance", "piezo_harmonic", "piezo_transient", "thermal", "joule",
    "acoustic_modal", "acoustic_harmonic", "run", "validate", "devices", "materials", "circuits", "optics", "plot", "__version__",
]
