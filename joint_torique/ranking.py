"""
Classement des géométries (numpy seul). Règle :
  1. critère éliminatoire : étanche en fin de maintien (marge p_étanche / p_fluide >= coefficient de sécurité) ;
  2. parmi les étanches : cisaillement maximal le plus faible, puis effort de montage le plus faible ;
  3. les non étanches sont rangés après, par marge décroissante.
"""


def rank(rows, safety):
    """rows : dictionnaires avec margin_end, tau_max0, force0. Renvoie une copie triée avec 'rang' et 'etanche'."""
    out = [dict(r, etanche=bool(r["margin_end"] >= safety)) for r in rows]
    out.sort(key=lambda r: (0, r["tau_max0"], r["force0"]) if r["etanche"] else (1, -r["margin_end"], 0.0))
    for i, r in enumerate(out, 1):
        r["rang"] = i
    return out
