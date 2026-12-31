"""
Modèle du joint : hyperélasticité néo-hookéenne quasi incompressible + viscoélasticité de Simo
(série de Prony sur la contrainte isochore) + contact par pénalisation avec des plans rigides.

Déformation plane : F = [[F2, 0], [0, 1]] (F_zz = 1). Pression p > 0 en traction (p_contact = -p près du contact).

Potentiel incrémental du pas n -> n+1 (dt = t_{n+1} - t_n), unknown w = (u_hat, p_hat), u = R0 u_hat, p = mu0 p_hat :

  Pi = int [ A_eff psi_iso(F) + H : E(u) + p (J - 1) - p^2 / (2 kappa) ] dV
       + int_Gamma (eps_N / 2) <g_top>_-^2 |F t| dS0   [+ paroi de gorge]

  psi_iso = mu0/2 (J^(-2/3) tr C - 3),   S0 = 2 d psi_iso / dC = mu0 J^(-2/3) (I - tr(C)/3 C^-1)

Viscoélasticité (Simo) : Qdot_i + Q_i / tau_i = g_i S0dot,  S_iso = S0 - sum g_i S0 + sum Q_i.
Intégration exponentielle exacte pour S0 linéaire sur le pas :
  Q_i^{n+1} = beta_i Q_i^n + a_i (S0^{n+1} - S0^n),  beta_i = exp(-dt/tau_i),  a_i = g_i (1 - beta_i) tau_i / dt
  => S_iso^{n+1} = A_eff S0^{n+1} + H,  A_eff = 1 - sum g_i + sum a_i,  H = sum (beta_i Q_i^n - a_i S0^n)
H et A_eff sont connus au début du pas : la dérivée de Pi donne bien la contrainte (A_eff S0 + H) + p J C^-1,
et la matrice tangente est celle de Pi (dérivation automatique).
"""
import numpy as np
import ufl
from dolfinx import fem, default_scalar_type

from fem_utils import quadrature_space, quadrature_points, local_cells, eval_to_array
from layout import TAG_ARC


class OringModel:
    def __init__(self, domain, W, facet_tags, geom, mat, exp):
        self.domain, self.W = domain, W
        self.R0, self.mu0, self.kappa = geom["R0"], mat["mu0"], mat["kappa"]
        self.g = np.array(mat["prony_g"], dtype=float)
        self.tau = np.array(mat["prony_tau"], dtype=float)
        assert len(self.g) == len(self.tau) and self.g.sum() < 1.0
        self.n_prony = len(self.g)
        self.eps_N = mat["pen_factor"] * mat["mu0"] / geom["R0"]
        # longueur de lissage du contact (m) : contact_smoothing * lc_fine ; 0 : pénalisation brute
        self.delta = mat.get("contact_smoothing", 0.01) * geom["lc_fine"]
        self.q = exp["quad_degree"]
        const = lambda v: fem.Constant(domain, default_scalar_type(v))   # noqa: E731
        self.Y = const(geom["R0"])                      # position de la plaque supérieure (m)
        self.active_shift = const(0.0)                  # prédicteur : ensemble de contact gelé (voir set_plate)
        self.W_wall = geom["groove_half_width"]
        # D : le fond de gorge (y = -R0) retient aussi le congé ; la face plate reste traitée par u_y = 0
        self.y_floor = -geom["R0"] if geom["profile"] == "D" else None
        self.beta = [const(1.0) for _ in range(self.n_prony)]
        self.a = [const(0.0) for _ in range(self.n_prony)]
        self.A_eff = const(1.0)
        self.w = fem.Function(W, name="w")

        # variables internes : Q_i et S0 au pas précédent, un tenseur 2x2 par point de quadrature
        self.WQ = quadrature_space(domain, self.q, (2, 2))
        self.Q = [fem.Function(self.WQ, name=f"Q{i}") for i in range(self.n_prony)]
        self.S0_old = fem.Function(self.WQ, name="S0_old")
        self.S0_new = fem.Function(self.WQ, name="S0_new")
        self.cells = local_cells(domain)
        self.qpts, self.npts = quadrature_points(domain, self.q)

        self._build_forms(facet_tags, exp)
        self.set_dt(1.0)

    # ------------------------------------------------------------------ cinématique et lois
    def _kinematics(self):
        u_hat, p_hat = ufl.split(self.w)
        u, p = self.R0 * u_hat, self.mu0 * p_hat
        F2 = ufl.Identity(2) + ufl.grad(u)
        J = ufl.det(F2)
        F3 = ufl.as_matrix([[F2[0, 0], F2[0, 1], 0.0], [F2[1, 0], F2[1, 1], 0.0], [0.0, 0.0, 1.0]])
        C3 = F3.T * F3
        return u, p, F2, J, C3

    def _build_forms(self, facet_tags, exp):
        domain = self.domain
        u, p, F2, J, C3 = self._kinematics()
        I3, mu0 = ufl.Identity(3), self.mu0
        Cinv = ufl.inv(C3)
        trC = ufl.tr(C3)
        S0_3 = mu0 * J ** (-2.0 / 3.0) * (I3 - trC / 3.0 * Cinv)
        S0 = ufl.as_matrix([[S0_3[0, 0], S0_3[0, 1]], [S0_3[1, 0], S0_3[1, 1]]])
        psi = 0.5 * mu0 * (J ** (-2.0 / 3.0) * trC - 3.0)
        E2 = 0.5 * (F2.T * F2 - ufl.Identity(2))
        H = ufl.as_matrix([[0.0, 0.0], [0.0, 0.0]])
        for i in range(self.n_prony):
            H = H + self.beta[i] * self.Q[i] - self.a[i] * self.S0_old
        self.S0_expr, self.J_expr, self.F2_expr, self.p_expr = S0, J, F2, p
        self.S_iso = self.A_eff * S0 + H
        self.cinv2 = ufl.as_matrix([[Cinv[0, 0], Cinv[0, 1]], [Cinv[1, 0], Cinv[1, 1]]])

        dx = ufl.Measure("dx", domain=domain, metadata={"quadrature_degree": self.q})
        dsc = ufl.Measure("ds", domain=domain, subdomain_data=facet_tags, subdomain_id=TAG_ARC,
                          metadata={"quadrature_degree": exp["contact_quad"]})
        Pi = (self.A_eff * psi + ufl.inner(H, E2) + p * (J - 1.0) - p ** 2 / (2.0 * self.kappa)) * dx

        X = ufl.SpatialCoordinate(domain)
        n0 = ufl.FacetNormal(domain)
        t0 = ufl.as_vector([-n0[1], n0[0]])
        Ft = F2 * t0
        stretch = ufl.sqrt(ufl.dot(Ft, Ft))            # |F t| : longueur courante / longueur de référence
        self.gap_top = self.Y - (X[1] + u[1])
        self.x_cur = X[0] + u[0]
        self.y_cur = X[1] + u[1]
        # Pénétration lissée : d(g) = (-g + sqrt(g^2 + delta^2)) / 2, au lieu de max(-g, 0). La raideur du contact
        # passe alors progressivement de 0 à eps_N sur une bande de largeur ~ delta, ce qui évite que Newton hésite
        # entre "touche" et "ne touche pas" au bord du contact.
        def neg(g, shift=None):
            hard = lambda s: ufl.conditional(ufl.lt(g + s, 0.0), g, 0.0)          # noqa: E731
            soft = 0.5 * (g - ufl.sqrt(g ** 2 + self.delta ** 2)) if self.delta > 0 else hard(0.0)
            if shift is None:
                return soft
            # prédicteur (shift > 0) : ensemble de contact gelé, celui du pas précédent
            return ufl.conditional(ufl.gt(shift, 0.0), hard(shift), soft)

        contact = 0.5 * self.eps_N * neg(self.gap_top, self.active_shift) ** 2 * stretch * dsc
        pressure_force = -self.eps_N * neg(self.gap_top) * stretch * dsc    # force verticale sur une plaque, quart de section
        if self.W_wall is not None:
            gap_wall = self.W_wall - (X[0] + u[0])
            contact = contact + 0.5 * self.eps_N * neg(gap_wall) ** 2 * stretch * dsc
        if self.y_floor is not None:
            gap_floor = (X[1] + u[1]) - self.y_floor
            contact = contact + 0.5 * self.eps_N * neg(gap_floor) ** 2 * stretch * dsc
        self.Pi = Pi + contact
        v, dw = ufl.TestFunction(self.W), ufl.TrialFunction(self.W)
        self.residual = ufl.derivative(self.Pi, self.w, v)
        self.tangent = ufl.derivative(self.residual, self.w, dw)
        self.force_form = fem.form(pressure_force)
        self.area_form = fem.form(J * dx)
        self.area0_form = fem.form(fem.Constant(domain, default_scalar_type(1.0)) * dx)
        self.energy_form = fem.form(Pi)
        self.S0_eval = fem.Expression(S0, self.qpts)
        corners = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.5, 0.0], [0.0, 0.5], [0.5, 0.5]])
        self.J_eval = fem.Expression(J, np.vstack([self.qpts, corners]))
        self.X_eval = fem.Expression(X, self.qpts)

        # contrainte de Cauchy dans le plan et cisaillement maximal, pour les figures
        # Après update_states(), Q_i et S0_old sont à l'instant courant : la contrainte isochore est alors
        # (1 - sum g) S0 + sum Q_i (S_iso ci-dessus, qui sert au pas suivant, ajouterait un facteur beta_i).
        S_post = (1.0 - float(self.g.sum())) * S0
        for i in range(self.n_prony):
            S_post = S_post + self.Q[i]
        S_plane = S_post + p * J * self.cinv2
        sigma = F2 * S_plane * F2.T / J
        self.sigma_expr = sigma
        self.tau_max = 0.5 * ufl.sqrt((sigma[0, 0] - sigma[1, 1]) ** 2 + 4.0 * sigma[0, 1] ** 2)
        self.pressure_compression = -p
        self.contact_stress_y = -sigma[1, 1]          # compression > 0, pour la face plate du D

    # ------------------------------------------------------------------ pas de temps
    def set_dt(self, dt):
        """Fixe beta_i, a_i, A_eff pour le pas de durée dt (les formes ne sont pas recompilées)."""
        a_sum = 0.0
        for i in range(self.n_prony):
            b = float(np.exp(-dt / self.tau[i]))
            ai = self.g[i] * (1.0 - b) * self.tau[i] / dt
            self.beta[i].value, self.a[i].value = b, ai
            a_sum += ai
        self.A_eff.value = 1.0 - self.g.sum() + a_sum
        self.dt = dt

    def set_plate(self, y_top):
        self.Y.value = y_top

    def min_jacobian(self):
        """Plus petit det F aux points de Gauss, sommets et milieux d'arêtes : <= 0 signale une maille retournée."""
        return float(self.J_eval.eval(self.domain, self.cells).min())

    def jacobian_range(self):
        """(min, max) de det F aux points de Gauss ; doit rester très proche de 1 (quasi incompressible)."""
        J = self.J_eval.eval(self.domain, self.cells)[:, :self.npts]
        return float(J.min()), float(J.max())

    def worst_jacobian_point(self):
        """Position de référence (mm) du point de Gauss où |det F - 1| est le plus grand."""
        dev = np.abs(self.J_eval.eval(self.domain, self.cells)[:, :self.npts] - 1.0)
        X = self.X_eval.eval(self.domain, self.cells).reshape(len(self.cells), self.npts, 2)
        c, q = np.unravel_index(np.argmax(dev), dev.shape)
        return 1e3 * X[c, q]

    def update_states(self):
        """Après un pas convergé : Q_i et S0 passent au pas suivant."""
        s_new = eval_to_array(self.S0_new, self.S0_eval, self.domain, self.cells, self.npts)
        s_old = self.S0_old.x.array
        for i in range(self.n_prony):
            q = self.Q[i].x.array
            q[:] = self.beta[i].value * q + self.a[i].value * (s_new - s_old)
        self.S0_old.x.array[:] = s_new

    def snapshot_states(self):
        return [q.x.array.copy() for q in self.Q] + [self.S0_old.x.array.copy()]

    def restore_states(self, saved):
        for q, a in zip(self.Q + [self.S0_old], saved):
            q.x.array[:] = a

    # ------------------------------------------------------------------ grandeurs globales
    def contact_force_per_plate(self):
        """Force verticale sur une plaque (N par mètre de joint), demi-section x symétrie = 2 x quart."""
        return 2.0 * self.domain.comm.allreduce(fem.assemble_scalar(self.force_form), op=_sum())

    def area_ratio(self):
        c = self.domain.comm
        return c.allreduce(fem.assemble_scalar(self.area_form), op=_sum()) / \
            c.allreduce(fem.assemble_scalar(self.area0_form), op=_sum())

    def energy_ref(self):
        return self.mu0 * self.R0 ** 2


def _sum():
    from mpi4py import MPI
    return MPI.SUM
