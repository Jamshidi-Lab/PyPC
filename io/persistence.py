"""Persistence utilities for serialising PyPC objects."""

import pickle
from pathlib import Path
from typing import Optional, Union

from PyPC.utils import tprint


class _PyVCHAMCompatUnpickler(pickle.Unpickler):
    """Redirect legacy pyVCHAM module references to the renamed PyPC package."""

    _OLD_PACKAGE = "pyVCHAM"
    _NEW_PACKAGE = "PyPC"
    _EXACT_REDIRECTS = {
        "pyVCHAM": "PyPC",
    }
    _SUFFIX_REDIRECTS = {
        "constants": "PyPC.utils.constants",
        "es_LVC_analysis": "PyPC.io.es_LVC_analysis",
        "heatmap": "PyPC.analysis.heatmap",
        "kappa": "PyPC.generator.kappa_gen",
        "lambda_gen": "PyPC.generator.lambda_gen",
        "operator": "PyPC.io.operator",
        "persistence": "PyPC.io.persistence",
        "scan_J": "PyPC.analysis.scan_J",
        "unitconvertor": "PyPC.utils.unitconvertor",
        "utils": "PyPC.utils.utils",
        "visualization": "PyPC.utils.visualization",
    }

    def find_class(self, module, name):
        module = self._remap_module(module)
        return super().find_class(module, name)

    def _remap_module(self, module: str) -> str:
        """Translate legacy module paths to their modern equivalents."""
        module = self._EXACT_REDIRECTS.get(module, module)

        if module.startswith(f"{self._OLD_PACKAGE}."):
            module = self._redirect_suffix(module, self._OLD_PACKAGE, self._NEW_PACKAGE)
        elif module.startswith(f"{self._NEW_PACKAGE}."):
            module = self._redirect_suffix(module, self._NEW_PACKAGE, self._NEW_PACKAGE)

        return module

    def _redirect_suffix(self, module: str, src_pkg: str, dest_pkg: str) -> str:
        prefix, suffix = module.split(".", 1)
        target = self._SUFFIX_REDIRECTS.get(suffix)
        if target:
            return target
        if prefix != dest_pkg:
            return module.replace(src_pkg, dest_pkg, 1)
        return module


def _resolve_path(filename: str, target: Optional[Union[str, Path]]) -> Path:
    """Build output path, respecting optional directory or filename override."""
    if target:
        target_path = Path(target)
        if target_path.suffix:  # treat as explicit filename
            return target_path.expanduser()
        return (target_path / filename).expanduser()
    return Path(filename)


def save_PyPC(PyPC_obj, path: Optional[Union[str, Path]] = None):
    """Serialise a PyPC object to disk."""
    file_name = f"PyPC_{PyPC_obj.ase_obj.get_chemical_formula()}_LVC_obj_{PyPC_obj.package_name}.pkl"
    target_path = _resolve_path(file_name, path)

    with target_path.open("wb") as file:
        pickle.dump(PyPC_obj, file)

    tprint("--> PyPC job saved successfully.")


def load_PyPC(path: Union[str, Path]):
    """Load a PyPC object from a pickle file."""
    load_path = Path(path)
    with load_path.open("rb") as file:
        try:
            PyPC_obj = pickle.load(file)
        except ModuleNotFoundError as exc:
            # Allow loading of pickles created before the pyVCHAM -> PyPC renaming.
            if exc.name and exc.name.startswith("pyVCHAM"):
                file.seek(0)
                PyPC_obj = _PyVCHAMCompatUnpickler(file).load()
            else:
                raise

    tprint(
        f"--> PyPC job loaded successfully for {PyPC_obj.ase_obj.get_chemical_formula()} "
        f"electronic structure calculation with {PyPC_obj.package_name}."
    )
    return PyPC_obj
