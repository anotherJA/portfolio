"""
Espaces et conditions aux limites.

Inconnue mixte w = (u_hat, p_hat) sans dimension : u = R0 u_hat (m), p = mu0 p_hat (Pa).
  u_hat : P2 vectoriel,  p_hat : P1 (élément de Taylor-Hood, stable pour l'incompressibilité)
Conditions aux limites (homogènes, vérifiées dès le départ par w = 0) :
  x = 0 : u_x = 0     (symétrie de la section)
  y = 0 : u_y = 0     (symétrie entre les deux plaques)
Les variables internes de la viscoélasticité vivent en des points de quadrature (même règle que dx).
"""
import numpy as np
import basix
import basix.ufl
from dolfinx import fem, default_scalar_type

from mesh_generation import TAG_YSYM, TAG_XSYM


def interpolation_points(space):
    p = space.element.interpolation_points
    return p() if callable(p) else p


def setup_function_spaces(domain, facet_tags):
    cell = domain.basix_cell()
    elem_u = basix.ufl.element("Lagrange", cell, 2, shape=(2,))
    elem_p = basix.ufl.element("Lagrange", cell, 1)
    W = fem.functionspace(domain, basix.ufl.mixed_element([elem_u, elem_p]))
    fdim = domain.topology.dim - 1
    zero = fem.Constant(domain, default_scalar_type(0.0))
    bcs = []
    for comp, tag in ((0, TAG_XSYM), (1, TAG_YSYM)):
        sub = W.sub(0).sub(comp)
        dofs = fem.locate_dofs_topological(sub, fdim, facet_tags.find(tag))
        bcs.append(fem.dirichletbc(zero, dofs, sub))
    return W, bcs


def quadrature_space(domain, degree, shape):
    """Espace de points de quadrature : une valeur (tenseur) par point de Gauss de la règle de dx."""
    elem = basix.ufl.quadrature_element(domain.basix_cell(), value_shape=shape, scheme="default", degree=degree)
    return fem.functionspace(domain, elem)


def quadrature_points(domain, degree):
    celltype = getattr(basix.CellType, domain.topology.cell_type.name)
    pts, wts = basix.make_quadrature(celltype, degree)
    return pts, len(wts)


def local_cells(domain):
    n = domain.topology.index_map(domain.topology.dim).size_local
    return np.arange(n, dtype=np.int32)


def eval_to_array(func, expression, domain, cells, npts):
    """Évalue l'expression aux points de quadrature et la range dans le vecteur de `func`, dans l'ordre des dofs de `func`
    (qui n'est pas supposé suivre l'ordre des cellules). Renvoie un vecteur de même taille que func.x.array."""
    dm = func.function_space.dofmap
    bs = dm.bs
    per_cell = dm.list.shape[1]
    vals = expression.eval(domain, cells).reshape(len(cells), per_cell, bs)
    out = np.zeros_like(func.x.array).reshape(-1, bs)
    out[dm.list[cells].ravel()] = vals.reshape(-1, bs)
    return out.reshape(-1)


def cell_means(expression, domain, cells, npts):
    """Moyenne sur les points de quadrature d'une expression scalaire : un nombre par cellule (ordre des cellules)."""
    return expression.eval(domain, cells).reshape(len(cells), npts).mean(axis=1)
