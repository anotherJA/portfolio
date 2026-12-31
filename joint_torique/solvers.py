"""
Newton avec recherche linéaire pour le problème mixte (u, p), LU MUMPS en série.

Critère d'arrêt : décrément de Newton |r . dx| <= tol_energy * E_ref (E_ref = mu0 R0^2), grandeur d'énergie
homogène quelle que soit l'échelle des inconnues (déplacement sans dimension, pression sans dimension).
La recherche linéaire porte sur la norme du résidu (retour en arrière jusqu'à 1/64).
"""
import numpy as np
from petsc4py import PETSc
from dolfinx import fem
import dolfinx.fem.petsc  # noqa: F401


class NewtonSolver:
    def __init__(self, residual, tangent, x, bcs=(), e_ref=1.0, admissible=None):
        self.L = fem.form(residual)
        self.a = fem.form(tangent)
        self.x, self.bcs, self.e_ref = x, list(bcs), e_ref
        self.comm = x.function_space.mesh.comm
        self.admissible = admissible or (lambda: True)   # refuse une configuration dont une maille est retournée

    def residual(self):
        b = fem.petsc.assemble_vector(self.L)
        b.ghostUpdate(addv=PETSc.InsertMode.ADD_VALUES, mode=PETSc.ScatterMode.REVERSE)
        fem.petsc.set_bc(b, self.bcs)          # valeur imposée nulle : résidu nul sur les degrés bloqués
        b.ghostUpdate(addv=PETSc.InsertMode.INSERT, mode=PETSc.ScatterMode.FORWARD)
        out = b.array.copy()
        b.destroy()
        return out

    def direction(self, r):
        A = fem.petsc.assemble_matrix(self.a, bcs=self.bcs)
        A.assemble()
        ksp = PETSc.KSP().create(self.comm)
        ksp.setOperators(A)
        ksp.setType("preonly")
        ksp.getPC().setType("lu")
        ksp.getPC().setFactorSolverType("mumps")
        b = A.createVecRight()
        b.array[:] = -r
        dx = A.createVecRight()
        ksp.solve(b, dx)
        out = dx.array.copy()
        for v in (b, dx, ksp, A):
            v.destroy()
        return out

    def predict(self):
        """Un pas linéaire complet (prédicteur). Renvoie False si la configuration obtenue n'est pas admissible."""
        dx = self.direction(self.residual())
        if not np.all(np.isfinite(dx)):
            return False
        self.x.x.array[:] += dx
        self.x.x.scatter_forward()
        return self.admissible()

    def solve(self, tol_energy=1e-10, max_iter=30, line_search=True, stall=None):
        """Renvoie (itérations, convergé). Le champ x est modifié en place ; en cas d'échec il est restauré."""
        # line_search=False : second essai sans exiger la baisse du résidu (contact qui change d'un coup)
        self.info = ""                                     # cause de l'échec, pour le message d'erreur
        # stall=(tol_residu, tol_energie) : un Newton qui stagne tout près de l'équilibre est accepté (self.stalled)
        self.stalled = False
        x0 = self.x.x.array.copy()
        r = self.residual()
        merit = np.linalg.norm(r)
        for it in range(1, max_iter + 1):
            dx = self.direction(r)
            if not np.all(np.isfinite(dx)):
                self.info = f"matrice singulière à l'itération {it}"
                self._restore(x0)
                return it, False
            decrement = abs(float(r @ dx))
            x_old = self.x.x.array.copy()
            alpha = 1.0
            while True:
                self.x.x.array[:] = x_old + alpha * dx
                self.x.x.scatter_forward()
                r_new = self.residual()
                new_merit = np.linalg.norm(r_new)
                if np.isfinite(new_merit) and self.admissible() and (not line_search or new_merit < (1.0 - 1e-4 * alpha) * merit or decrement <= tol_energy * self.e_ref):
                    break
                alpha *= 0.5
                if alpha < 1.0 / 64:
                    break
            if not np.isfinite(new_merit) or not self.admissible():
                self.info = f"maille retournée (det F sous min_jacobian) à l'itération {it}"
                self._restore(x0)
                return it, False
            if decrement <= tol_energy * self.e_ref:
                return it, True
            if line_search and alpha < 1.0 / 64 and new_merit >= merit:
                if stall and merit <= stall[0] * self.e_ref and decrement <= stall[1] * self.e_ref:
                    self.x.x.array[:] = x_old
                    self.x.x.scatter_forward()
                    self.stalled = True
                    return it, True
                self.info = f"recherche linéaire bloquée à l'itération {it}, |r| = {merit:.2e}, décrément {decrement:.2e}"
                self._restore(x0)
                return it, False
            r, merit = r_new, new_merit
        self.info = f"{max_iter} itérations sans converger, |r| = {merit:.2e}, décrément {decrement:.2e}"
        self._restore(x0)
        return max_iter, False

    def _restore(self, x0):
        self.x.x.array[:] = x0
        self.x.x.scatter_forward()
