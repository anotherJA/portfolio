"""Grandeurs de contact tirées des valeurs nodales sur l'arc (numpy seul, testable sans dolfinx)."""
import numpy as np


def contact_profile(x_cur, gap, eps_N):
    """x_cur : abscisses courantes des nœuds de l'arc ; gap : écart à la plaque (négatif = pénétration).
    Renvoie (x trié, pression de contact >= 0, demi-largeur a, pression maximale)."""
    order = np.argsort(x_cur)
    x, g = np.asarray(x_cur)[order], np.asarray(gap)[order]
    p = eps_N * np.maximum(-g, 0.0)
    inside = np.where(g < 0.0)[0]
    if len(inside) == 0:
        return x, p, 0.0, 0.0
    a = sum(right - left for left, right in contact_intervals(x, g))
    return x, p, float(a), float(p.max())


def contact_intervals(x, gap):
    """Intervalles [gauche, droite] où l'écart est négatif (x trié), bords interpolés linéairement."""
    x, g = np.asarray(x, float), np.asarray(gap, float)

    def zero(i, j):
        return x[i] + (x[j] - x[i]) * g[i] / (g[i] - g[j])

    out, left = [], None
    for i in range(len(x)):
        if g[i] < 0.0 and left is None:
            left = x[0] if i == 0 else zero(i - 1, i)
        elif g[i] >= 0.0 and left is not None:
            out.append((float(left), float(zero(i - 1, i))))
            left = None
    if left is not None:
        out.append((float(left), float(x[-1])))
    return out


def count_lines(x, gap, tol):
    """Nombre de lignes de contact sur la section entière : un intervalle qui touche x = 0 compte pour une,
    les autres pour deux (image par symétrie)."""
    order = np.argsort(x)
    return sum(1 if left <= tol else 2 for left, _ in contact_intervals(np.asarray(x)[order], np.asarray(gap)[order]))


def top_mask(X0, profile):
    """Nœuds de la surface libre susceptibles de toucher la plaque supérieure (X0 : coordonnées de référence)."""
    X0 = np.asarray(X0)
    if profile == "D":
        return X0[:, 1] >= 0.0
    if profile == "X":
        return X0[:, 1] >= X0[:, 0] - 1e-12
    return np.ones(len(X0), dtype=bool)


def first_crossing(t, margin, level=1.0):
    """Premier instant où la marge p_contact / p_fluide passe sous `level` (interpolation en log t) ; inf si jamais."""
    t, m = np.asarray(t, float), np.asarray(margin, float)
    below = np.where(m < level)[0]
    if len(below) == 0:
        return np.inf
    j = below[0]
    if j == 0:
        return float(t[0])
    f = (m[j - 1] - level) / (m[j - 1] - m[j])
    return float(np.exp(np.log(max(t[j - 1], 1e-12)) + f * (np.log(t[j]) - np.log(max(t[j - 1], 1e-12)))))


def relative_error(num, ref):
    return abs(num - ref) / abs(ref)
