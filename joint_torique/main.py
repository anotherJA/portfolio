"""Un calcul avec les valeurs de parameters.py."""
import os
import shutil
from datetime import date
from pathlib import Path

from parameters import default_case
from simulation import run_simulation
from postprocessing import save_history, plot_curves, plot_fields, plot_contact_profiles, export_snapshots, plot_final
import analytical as an


def make_output_dir(root=None):
    root = Path(root) if root else Path(__file__).resolve().parent / "results"
    NAME = Path(__file__).resolve().parent.name      # nom du projet dans le dossier de résultats
    base = root / date.today().isoformat()
    n = 1
    while (base / f"{NAME}_{n}").exists():
        n += 1
    out = base / f"{NAME}_{n}"
    out.mkdir(parents=True)
    shutil.copy(Path(__file__).with_name("parameters.py"), out / "parameters.py")
    job = os.environ.get("SLURM_JOB_ID")
    if job:                                          # submit_serial.sh y range ensuite les logs du job
        Path(__file__).with_name(f".run_dir_{job}").write_text(str(out))
    return out


def print_references(geom, mat):
    g = mat["prony_g"]
    mu_inf = mat["mu0"] * an.equilibrium_ratio(g)
    print(f"module de cisaillement instantané / d'équilibre : {mat['mu0'] / 1e6:.3f} / {mu_inf / 1e6:.3f} MPa")
    print(f"rapport de relaxation d'équilibre 1 - sum g      : {an.equilibrium_ratio(g):.3f}")
    print(f"raideur de pénalité                              : {mat['pen_factor'] * mat['mu0'] / geom['R0']:.3e} Pa/m")
    print(f"largeur de contact géométrique (borne haute)     : {an.geometric_contact_halfwidth(geom['R0'], geom['squeeze']) * 1e3:.3f} mm")


def main():
    geom, mat, exp = default_case()
    out = make_output_dir()
    print_references(geom, mat)
    result = run_simulation(geom, mat, exp)
    save_history(result["history"], out)
    plot_curves(result["history"], geom, mat, exp, out)
    plot_fields(result["snapshots"], out)
    plot_contact_profiles(result["snapshots"], mat, out)
    export_snapshots(result["snapshots"], out)
    plot_final([(f"Section {geom['profile']}", result["snapshots"])], out / "joint_final.png")
    print("Bilan :", {k: (round(v, 6) if isinstance(v, float) else v) for k, v in result["summary"].items()})
    print(f"Résultats dans {out}")


if __name__ == "__main__":
    main()
