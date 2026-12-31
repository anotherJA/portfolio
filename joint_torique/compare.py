"""
Comparaison des trois géométries avant fabrication : même aire de section, même écrasement relatif, même matière, même pression.
    python compare.py                         # les trois calculs puis le classement
    SCRIPT=compare.py sbatch submit_serial.sh
Sorties dans results/<date>/joint_torique_n/ : un dossier par profil, classement.csv, comparaison.png, resultats.tex
(copié aussi dans note/ : recompiler la note remplit son tableau).
"""
import shutil
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from parameters import default_case
from layout import PROFILES
from main import make_output_dir
from ranking import rank
from simulation import run_simulation
from postprocessing import save_history, plot_fields, plot_contact_profiles, plot_final, export_snapshots

MESH_FACTORS = (1.0, 1.15, 0.9, 1.3)      # essais successifs sur lc_fine pour une section qui bloque
NAMES = {"O": "Rond (O)", "D": "En D", "X": "En X"}
KEYS = ["rang", "profil", "etanche", "margin_end", "p_max0", "p_bottom_end", "p_seal_end", "tau_max0", "force0",
        "a_end", "height", "area", "n_lines", "p_max_ratio_end", "area_ratio_max_err", "failures", "lc_fine"]


def write_table(rows, path):
    lines = [r"\begin{tabular}{@{}clccccccc@{}}", r"\toprule",
             r"Rang & Section & Haut. (mm) & Étanche & Marge finale & $\tau_{\max}$ (MPa) & $F_0$ (N/m) & Lignes & $p(\mathrm{fin})/p_0$ \\",
             r"\midrule"]
    for r in rows:
        lines.append(f"{r['rang']} & {NAMES[r['profil']]} & {r['height'] * 1e3:.2f} & {'oui' if r['etanche'] else 'non'} & {r['margin_end']:.2f} & "
                     f"{r['tau_max0'] / 1e6:.2f} & {r['force0']:.0f} & {r['n_lines']} & {r['p_max_ratio_end']:.3f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    out = make_output_dir()
    rows, curves, finals = [], {}, []
    for name in PROFILES:
        # Une section qui bloque est retentée avec une maille de contact un peu différente (le blocage vient
        # d'un nœud au bord du contact) ; la taille utilisée est notée dans classement.csv.
        res = None
        for factor in MESH_FACTORS:
            geom, mat, exp = default_case()
            geom["profile"] = name
            geom["lc_fine"] *= factor
            print(f"--- {NAMES[name]} (maille {geom['lc_fine'] * 1e6:.1f} um)", flush=True)
            try:
                res = run_simulation(geom, mat, exp)
                break
            except RuntimeError as err:
                print(f"ÉCHEC {NAMES[name]} : {err}", flush=True)
        if res is None:                                # une section qui bloque ne doit pas perdre les autres
            continue
        d = out / name
        d.mkdir()
        save_history(res["history"], d)
        plot_fields(res["snapshots"], d)
        plot_contact_profiles(res["snapshots"], mat, d)
        export_snapshots(res["snapshots"], d)
        plot_final([(NAMES[name], res["snapshots"])], d / "joint_final.png")
        finals.append((NAMES[name], res["snapshots"]))
        rows.append({"profil": name, "lc_fine": geom["lc_fine"], **res["summary"]})
        curves[name] = res["history"]
    if not rows:
        raise SystemExit("Aucune section calculée jusqu'au bout.")
    plot_final(finals, out / "joints_final.png")
    rows = rank(rows, mat["safety"])
    with open(out / "classement.csv", "w", encoding="utf-8") as f:
        f.write(",".join(KEYS) + "\n")
        for r in rows:
            f.write(",".join(str(r[k]) for k in KEYS) + "\n")

    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.2))
    for name, h in curves.items():
        hold = h["t"] >= exp["t_ramp"] * (1 - 1e-9)
        ax[0].semilogx(h["t"][hold], h["margin"][hold], label=NAMES[name])
        ax[1].semilogx(h["t"][hold], h["tau_max"][hold] / 1e6, label=NAMES[name])
    ax[0].axhline(mat["safety"], color="C3", ls="--")
    ax[0].set_ylabel("marge $p_{étanche}/p_{fluide}$")
    ax[1].set_ylabel("cisaillement maximal (MPa)")
    for a in ax:
        a.set_xlabel("temps (s)")
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "comparaison.png", dpi=200)

    write_table(rows, out / "resultats.tex")
    shutil.copy(out / "resultats.tex", Path(__file__).resolve().parent / "note" / "resultats.tex")
    for r in rows:
        print(f"{r['rang']}. {NAMES[r['profil']]:10s} étanche : {r['etanche']}  marge {r['margin_end']:.2f}  "
              f"tau_max {r['tau_max0'] / 1e6:.2f} MPa  F0 {r['force0']:.0f} N/m")
    print(f"Résultats dans {out}")


if __name__ == "__main__":
    main()
