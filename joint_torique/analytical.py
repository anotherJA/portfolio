"""
Références analytiques (numpy seul).

Contact de Hertz, déformation plane, cylindre de rayon R sur un plan rigide, force F par unité de longueur :
    a = sqrt(4 F R / (pi E*)),   p0 = 2 F / (pi a),   p(x) = p0 sqrt(1 - (x/a)^2),   E* = E / (1 - nu^2)
Incompressible : E = 3 mu, nu = 1/2, E* = 4 mu.
Remarque : en 2D le rapprochement de Hertz n'est pas défini (logarithme divergent) ; on compare donc a et p0 à F.

Relaxation : un échelon de déformation donne G(t)/G(0) = 1 - sum g_i (1 - exp(-t / tau_i)) pour le modèle de Simo.
"""
import numpy as np


def estar(mu, nu=0.5):
    E = 2.0 * mu * (1.0 + nu)
    return E / (1.0 - nu ** 2)


def hertz(F, R, mu, nu=0.5):
    Es = estar(mu, nu)
    a = np.sqrt(4.0 * F * R / (np.pi * Es))
    return a, 2.0 * F / (np.pi * a)


def hertz_profile(x, a, p0):
    x = np.asarray(x, float)
    return p0 * np.sqrt(np.clip(1.0 - (x / a) ** 2, 0.0, None))


def relaxation_factor(t, g, tau):
    t = np.asarray(t, float)
    out = np.ones_like(t)
    for gi, ti in zip(g, tau):
        out = out - gi * (1.0 - np.exp(-t / ti))
    return out


def equilibrium_ratio(g):
    return 1.0 - float(np.sum(g))


def geometric_contact_halfwidth(R, squeeze):
    """Largeur de contact d'un cylindre rigide pénétrant un plan : a = R sqrt(1 - (1 - squeeze)^2) (borne supérieure)."""
    return R * np.sqrt(1.0 - (1.0 - squeeze) ** 2)


# ------------------------------------------------------------------ miroir numpy du modèle de Simo (test de l'algorithme)
def s0_neo(F3, mu):
    """Seconde contrainte de Piola-Kirchhoff isochore, néo-hookéen : mu J^(-2/3) (I - tr(C)/3 C^-1)."""
    C = F3.T @ F3
    J = np.linalg.det(F3)
    return mu * J ** (-2.0 / 3.0) * (np.eye(3) - np.trace(C) / 3.0 * np.linalg.inv(C))


def psi_neo(F3, mu):
    C = F3.T @ F3
    J = np.linalg.det(F3)
    return 0.5 * mu * (J ** (-2.0 / 3.0) * np.trace(C) - 3.0)


def prony_step(Q, s0_old, s0_new, dt, g, tau):
    """Mise à jour des Q_i ; renvoie (Q_new, S_iso) avec S_iso = S0 - sum g S0 + sum Q_new."""
    Qn, S = [], (1.0 - np.sum(g)) * s0_new
    for Qi, gi, ti in zip(Q, g, tau):
        b = np.exp(-dt / ti)
        q = b * Qi + gi * (1.0 - b) * (ti / dt) * (s0_new - s0_old)
        Qn.append(q)
        S = S + q
    return Qn, S


def convolution_reference(t, strain_rate, g, tau, t_support, n_sub=4000):
    """Contrainte linéaire (G * gamma_dot)(t) ; le taux de déformation est nul au-delà de t_support
    (référence de l'algorithme de Prony)."""
    out = []
    for t_now in t:
        tk = min(t_now, t_support)
        s = np.linspace(0.0, tk, n_sub + 1)
        sm = 0.5 * (s[1:] + s[:-1])
        out.append(np.sum(relaxation_factor(t_now - sm, g, tau) * strain_rate(sm)) * (tk / n_sub))
    return np.array(out)
