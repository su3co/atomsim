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
from . import circuits, fracture, inertial, magnetics, materials, optics, plot  # noqa: F401
from .materials import Material  # noqa: F401
from .model import Box, Cylinder, Mesh, Model, Prism, Region, Sphere, where  # noqa: F401
from .result import Result  # noqa: F401
from .structures import harmonic_shell, Frame, LineLoad, Multibody, NodeForce, Plate  # noqa: F401
from . import studies as _studies
from .studies import *  # noqa: F401,F403  (every study, load and boundary condition: `studies.__all__`)

__all__ = [
    "Model", "Box", "Prism", "Cylinder", "Sphere", "Mesh", "Region", "where", "Material", "Result", "Frame", "Plate", "Multibody", "NodeForce", "LineLoad",
    "harmonic_shell", "devices", "materials", "circuits", "fracture", "inertial", "magnetics", "optics", "plot", "__version__",
] + _studies.__all__
