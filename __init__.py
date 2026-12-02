"""PyPC package root."""

from importlib import import_module
import sys

from .core import (
    LVC,
    transform_kappa_pTB2DFT,
)
from .io import load_PyPC, save_PyPC
from . import analysis, core, generator, io, utils

__all__ = [
    "LVC",
    "analysis",
    "core",
    "generator",
    "io",
    "load_PyPC",
    "save_PyPC",
    "transform_kappa_pTB2DFT",
    "utils",
]

# Maintain backwards compatibility for legacy imports like `PyPC.PyPC`.
legacy_module_name = __name__ + ".PyPC"
if legacy_module_name not in sys.modules:
    sys.modules[legacy_module_name] = import_module(".core.PyPC", __name__)
