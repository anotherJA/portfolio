"""Vérifie l'environnement sans rien simuler : python check_env.py"""
import importlib
import sys

missing = []
for name in ["numpy", "scipy", "matplotlib", "mpi4py", "petsc4py", "basix", "ufl", "gmsh", "dolfinx"]:
    try:
        mod = importlib.import_module(name)
        print(f"{name:12s} {getattr(mod, '__version__', '?')}")
    except ImportError as err:
        missing.append(name)
        print(f"{name:12s} MANQUANT ({err})")
if missing:
    sys.exit("paquets manquants : " + ", ".join(missing))

import dolfinx
from petsc4py import PETSc
import dolfinx.fem.petsc  # noqa: F401
assert tuple(int(x) for x in dolfinx.__version__.split(".")[:2]) >= (0, 10), "il faut dolfinx >= 0.10"
assert PETSc.Sys.hasExternalPackage("mumps"), "PETSc sans MUMPS"
# tous les modules du projet doivent s'importer
for name in [p.stem for p in __import__("pathlib").Path(__file__).parent.glob("*.py") if p.stem != "check_env"]:
    importlib.import_module(name)
print("environnement OK")
