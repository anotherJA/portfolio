"""
Maillage de la section (quart pour O et X, moitié pour D) : triangles P1 de gmsh, fins près du pôle de contact, plus gros loin
(voir layout.py pour la géométrie et la taille des mailles). Étiquettes de bord :
TAG_ARC (surface libre, où le contact est détecté), TAG_YSYM (y = 0), TAG_XSYM (x = 0).
"""
import gmsh
from mpi4py import MPI
from dolfinx import io

import layout
from layout import TAG_ARC, TAG_YSYM, TAG_XSYM  # noqa: F401  (ré-exportés)


def create_oring_mesh(geom):
    """Renvoie (domain, facet_tags). Le maillage est construit en série (COMM_SELF)."""
    layout.build_gmsh_model(geom)
    out = io.gmsh.model_to_mesh(gmsh.model, MPI.COMM_SELF, 0, gdim=2)
    domain, facet_tags = out[0], out[2]
    gmsh.finalize()
    return domain, facet_tags
