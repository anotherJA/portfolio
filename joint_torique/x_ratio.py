"""
Optimisation de la section en X à quantité de matière constante.
    SCRIPT=x_ratio.py sbatch --time=08:00:00 submit_serial.sh
À placer dans le dossier du code.

Variables : profondeur du creux (x_valley) et rayon des lobes (x_lobe_radius).
Objectif  : durée d'étanchéité en service. Au regard : effort de montage et cisaillement maximal.

Seule la mise en compression est calculée. Le vieillissement étant uniforme et l'écrasement constant,
    marge(t) = marge au montage * R(t),
avec R(t) ajustée sur la relaxation mesurée d'un EPDM à 125 °C (Zaghdoudi et al. 2019, 2020),
transposée à la température de service par superposition temps-température.

Étape 1 : grille au même écrasement relatif que dans parameters.py.
Étape 2 : les N_BEST meilleures formes sont recalculées à la même hauteur de gorge que le joint rond.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from parameters import default_case
from layout import sized
from main import make_output_dir
from simulation import run_simulation
from postprocessing import save_history

VALLEYS = (0.10, 0.15, 0.20, 0.25, 0.30)
RADII = (0.34, 0.42, 0.50)
N_BEST = 3
MESH_FACTORS = (1.0, 1.15, 0.9, 1.3)

# --- Vieillissement : temps en jours à 125 °C
PRONY_G = np.array([0.0042, 0.0153, 0.0239, 0.0258])
PRONY_TAU = np.array([1e-4, 1e-3, 1e-2, 1e-1])
A1, TAU1, TAU2 = 0.12 / 0.97, 3.8, 291.0
SHIFT = {75: 1.0, 100: 5.5, 125: 39.0}          # facteurs de décalage de l'article (référence 75 °C)
T_SERVICE = 75
T_MEASURED = 166.0                              # fin de la mesure à 125 °C (jours)
YEAR = 365.25


def relaxation(t125):
    """Force restante après t125 jours à 125 °C."""
    t = np.asarray(t125, float)[..., None]
    physical = 1.0 - (PRONY_G * (1.0 - np.exp(-t / PRONY_TAU))).sum(-1)
    chemical = A1 * np.exp(-t[..., 0] / TAU1) + (1.0 - A1) * np.exp(-t[..., 0] / TAU2)
    return physical * chemical


def margin_after(m0, years, temperature=T_SERVICE):
    return float(m0 * relaxation(years * YEAR * SHIFT[temperature] / SHIFT[125]))


def lifetime(m0, temperature=T_SERVICE):
    """(durée d'étanchéité en années, True si elle dépasse la plage mesurée)."""
    t125 = np.logspace(-6, 4, 100001)
    leak = t125[m0 * relaxation(t125) < 1.0]
    first = leak[0] if leak.size else np.inf
    return float(first * SHIFT[125] / SHIFT[temperature] / YEAR), bool(first > T_MEASURED)


# --- Géométries
def length_ratio(geom):
    """L_max / L_min : centre -> sommet d'un lobe (diagonale) sur centre -> fond du creux."""
    rl, d = geom["x_lobe_radius"], geom["x_valley"]
    return (np.sqrt(2.0) * (1.0 - rl) + rl) / (1.0 - d)


def run_case(out, mode, profile, valley=None, radius=None):
    label = f"{mode}_{profile}" + ("" if valley is None else f"_creux{valley:.2f}_lobe{radius:.2f}")
    for factor in MESH_FACTORS:
        geom, mat, exp = default_case()
        geom["profile"] = profile
        if valley is not None:
            geom["x_valley"], geom["x_lobe_radius"] = valley, radius
        if mode == "gorge":
            gap = 2.0 * geom["R0"] * (1.0 - geom["squeeze"])       # hauteur de gorge du joint rond
            geom["squeeze"] = 1.0 - gap / (2.0 * sized(geom)["R0"])
        geom["lc_fine"] *= factor
        exp.update(t_end=exp["t_ramp"], snapshot_times=[])          # mise en compression seule
        print(f"--- {label} : écrasement {100 * geom['squeeze']:.1f} %", flush=True)
        try:
            res = run_simulation(geom, mat, exp, verbose=False, snapshots=False)
        except (RuntimeError, AssertionError) as err:
            print(f"ÉCHEC {label} : {err}", flush=True)
            continue
        (out / label).mkdir(exist_ok=True)
        save_history(res["history"], out / label)
        h = res["history"]
        m0 = float(h["margin"][-1])
        years, beyond = lifetime(m0)
        row = dict(mode=mode, profil=profile, x_valley=valley or 0.0, x_lobe=radius or 0.0,
                   ratio=1.0 if valley is None else length_ratio(geom), squeeze=geom["squeeze"],
                   marge_montage=m0, marge_1an=margin_after(m0, 1.0), duree_ans=years,
                   hors_mesure=beyond, force=float(h["force"][-1]), tau_max=float(h["tau_max"][-1]),
                   lignes=res["summary"]["n_lines"], J_min=float(h["J_min"].min()),
                   J_max=float(h["J_max"].max()), lc=geom["lc_fine"])
        print(f"    L_max/L_min = {row['ratio']:.2f}  marge 1 an = {row['marge_1an']:.2f}  "
              f"durée = {years:.1f} ans  F0 = {row['force']:.0f} N/m  tau_max = {row['tau_max'] / 1e6:.2f} MPa",
              flush=True)
        return row
    return None


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(rows[0]) + "\n")
        for row in rows:
            f.write(",".join(str(v) for v in row.values()) + "\n")


def plot(out, rows):
    ref = next((r for r in rows if r["profil"] == "O"), None)
    grid = [r for r in rows if r["profil"] == "X" and r["mode"] == "ecrasement"]
    groove = [r for r in rows if r["mode"] == "gorge"]
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.6), layout="constrained")
    panels = (("ratio", 1.0, "$L_{max}/L_{min}$"), ("force", 1e-3, "effort de montage (kN/m)"),
              ("tau_max", 1e-6, "cisaillement maximal (MPa)"))
    for a, (key, scale, label) in zip(ax, panels):
        for radius, marker in zip(RADII, "os^"):
            sel = [r for r in grid if r["x_lobe"] == radius]
            a.plot([r[key] * scale for r in sel], [r["duree_ans"] for r in sel],
                   marker + ("-" if key == "ratio" else ""), label=f"lobe {radius:.2f}")
        a.plot([r[key] * scale for r in groove], [r["duree_ans"] for r in groove], "kx", label="même gorge")
        if ref:
            a.plot(ref[key] * scale, ref["duree_ans"], "k*", ms=11, label="rond")
        a.set_xlabel(label)
        a.set_ylabel(f"durée d'étanchéité à {T_SERVICE} °C (ans)")
        a.set_yscale("log")
    ax[0].legend(fontsize=8)
    fig.savefig(out / "x_ratio.png", dpi=200)
    plt.close(fig)


def main():
    out = make_output_dir()
    rows = []

    def add(row):
        if row:
            rows.append(row)
            write_csv(out / "x_ratio.csv", rows)        # réécrit à chaque cas : rien n'est perdu

    add(run_case(out, "ecrasement", "O"))
    for radius in RADII:
        for valley in VALLEYS:
            add(run_case(out, "ecrasement", "X", valley, radius))
    best = sorted((r for r in rows if r["profil"] == "X"), key=lambda r: -r["marge_montage"])[:N_BEST]
    for r in best:
        add(run_case(out, "gorge", "X", r["x_valley"], r["x_lobe"]))
    if rows:
        plot(out, rows)
    print(f"Résultats dans {out}", flush=True)


if __name__ == "__main__":
    main()
