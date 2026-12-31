"""
Paramètres du cas "écrasement d'un joint torique". Unités SI (temps en secondes).
Seul fichier à éditer pour un calcul. Les valeurs sont ILLUSTRATIVES (ordre de grandeur
d'un NBR de dureté 60 à 70 Shore A, section 3,53 mm), pas des mesures.

Section du joint (disque de rayon R0) en déformation plane, écrasée entre deux plans rigides.
Par symétrie on ne maille que le quart x >= 0, y >= 0 : le plan y = 0 est le plan de symétrie
entre les deux plaques, le plan x = 0 celui de la section. Hyperélasticité néo-hookéenne quasi
incompressible, viscoélasticité de Simo (série de Prony), contact par pénalisation.
"""
from copy import deepcopy

geom_prop = {
    "profile": "O",           # section : "O" (rond), "D", "X" (quatre lobes) ; voir layout.py
    "equal_area": True,       # D et X réduits (homothétie) pour avoir l'aire du joint rond, pi R0^2
    "R0": 1.765e-3,           # rayon du joint rond (m) : cordon de 3,53 mm ; fixe l'aire commune
    "squeeze": 0.20,          # écrasement relatif à la hauteur 2 R0, le même pour les trois profils
    "d_fillet": 0.15,         # D : congé des deux coins de la face plate, en unités de R0
    "x_lobe_radius": 0.42,    # X : rayon des lobes, en unités de R0
    "x_valley": 0.20,         # X : profondeur du creux au milieu de chaque côté, en unités de R0
    "groove_half_width": None,  # demi-largeur de la gorge (m) ; None : pas de paroi latérale
    "lc_fine": 3.5e-5,        # taille de maille près du contact (m)
    "lc_coarse": 1.5e-4,      # taille de maille loin du contact (m)
    "zone_factor": 1.7,       # zone fine : rayon zone_factor * R0 * sqrt(2 squeeze), au plus R0
    "transition": 0.4e-3,     # largeur de la transition fin -> grossier (m)
}

mat_prop = {
    "mu0": 2.5e6,             # module de cisaillement instantané (Pa) ; E0 ~ 3 mu0
    "kappa": 1.0e9,           # module de compression (Pa) ; kappa / mu0 grand : quasi incompressible
    "prony_g": [0.08, 0.10, 0.07, 0.05],   # poids relatifs g_i ; mu_infini = mu0 (1 - somme g_i)
    "prony_tau": [10.0, 1.0e3, 1.0e5, 1.0e7],   # temps de relaxation tau_i (s)
    "pen_factor": 1.0e3,      # raideur de pénalité = pen_factor * mu0 / R0 (Pa/m)
    "p_fluid": 2.0e6,         # pression du fluide à retenir (Pa)
    "safety": 1.0,            # il faut p_contact >= safety * p_fluid
}

experiment_prop = {
    "t_ramp": 0.1,            # durée de la mise en compression (s)
    "n_ramp": 20,             # nombre minimal de pas pendant la mise en compression
    "plate_step": 0.2,        # descente maximale de la plaque par pas, en unités de lc_fine (évite le repli de mailles)
    "t_end": 3.15e7,          # fin du maintien (s) : 1 an
    "dt_hold0": 0.05,         # premier pas du maintien (s)
    "dt_grow": 1.4,           # croissance du pas pendant le maintien
    "quad_degree": 4,         # intégration dans le volume (et points des variables internes)
    "contact_quad": 6,        # intégration sur le bord (contact)
    "tol_energy": 1e-10,      # Newton : |résidu . incrément| <= tol_energy * mu0 R0^2 (décrément de Newton)
    "max_iter": 30,
    "min_jacobian": 0.05,     # une itération où det F descend sous ce seuil (maille presque retournée) est refusée
    "jacobian_tol": 0.2,      # un pas convergé où |det F - 1| dépasse ce seuil (mailles repliées) est repris plus petit
    "stall_residual": 1e-5,   # pas accepté malgré tout si Newton stagne avec |r| <= stall_residual * mu0 R0^2
    "stall_energy": 1e-8,     # et un décrément <= stall_energy * mu0 R0^2 (critère normal : tol_energy)
    "dt_min_frac": 1e-3,      # reprise de pas : dt peut descendre à dt * dt_min_frac
    "contact_threshold": 1e-3,  # un nœud est en contact si sa pression dépasse ce rapport au maximum
    "snapshot_times": [1.0e3, 1.0e5, 3.15e7],   # instants (s) des champs sauvegardés, en plus de la fin de la compression
}


def default_case():
    """Copie indépendante des paramètres (pour les balayages et la validation)."""
    return deepcopy(geom_prop), deepcopy(mat_prop), deepcopy(experiment_prop)
