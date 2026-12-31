"""
Carte d'étanchéité : écrasement x module x intensité de la relaxation (somme des g_i multipliée par `relax`).
    python main_sweep.py                 # tout en série
    python main_sweep.py --case 3        # un cas (tableau SLURM)
    python main_sweep.py --collect       # tableau et figure finale
"""
import argparse
import itertools
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SQUEEZES = [0.10, 0.15, 0.20, 0.25, 0.30]
MU0S = [1.5e6, 2.0e6, 3.0e6]                   # module de cisaillement instantané (Pa)
RELAX = [0.5, 1.0, 1.5]                        # multiplicateur des poids g_i (caoutchouc plus ou moins relaxant)
CASES = list(itertools.product(SQUEEZES, MU0S, RELAX))
KEYS = ["squeeze", "mu0", "relax", "force0", "p_max0", "force_end", "p_max_end", "p_max_ratio_end", "a_end",
        "margin_end", "t_leak", "area_ratio_max_err", "steps", "failures"]


def run_case(i, out):
    from parameters import default_case
    from simulation import run_simulation
    from postprocessing import save_history
    s, mu0, relax = CASES[i]
    geom, mat, exp = default_case()
    geom["squeeze"], geom["profile"], mat["mu0"] = s, "O", mu0
    mat["prony_g"] = [relax * g for g in mat["prony_g"]]
    assert sum(mat["prony_g"]) < 1.0
    res = run_simulation(geom, mat, exp, verbose=False, snapshots=False)
    d = out / f"case_{i:02d}"
    d.mkdir(parents=True, exist_ok=True)
    save_history(res["history"], d)
    row = {"mu0": mu0, "relax": relax, **res["summary"]}
    np.savetxt(d / "summary.csv", [[row[k] for k in KEYS]], delimiter=",", header=",".join(KEYS), comments="")


def collect(out):
    from parameters import default_case
    geom, mat, exp = default_case()
    rows = []
    for i in range(len(CASES)):
        f = out / f"case_{i:02d}" / "summary.csv"
        if f.exists():
            rows.append(np.atleast_1d(np.genfromtxt(f, delimiter=",", skip_header=1)))
        else:
            print(f"cas {i} manquant")
    if not rows:
        return
    rows = np.array(rows)
    np.savetxt(out / "table.csv", rows, delimiter=",", comments="", header=",".join(KEYS))
    col = {k: rows[:, j] for j, k in enumerate(KEYS)}
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
    for mu0 in MU0S:
        sel = (col["mu0"] == mu0) & (col["relax"] == 1.0)
        ax[0].plot(col["squeeze"][sel] * 100, col["p_max0"][sel] / 1e6, "o-", label=f"$\\mu_0$ = {mu0 / 1e6:g} MPa")
    ax[0].axhline(mat["safety"] * mat["p_fluid"] / 1e6, color="C3", ls="--", label="pression à retenir")
    ax[0].set_xlabel("écrasement (%)")
    ax[0].set_ylabel("$p_{max}$ de contact en fin de rampe (MPa)")
    ax[0].legend(fontsize=8)
    for relax in RELAX:
        sel = (col["mu0"] == mat["mu0"]) & (col["relax"] == relax)
        ax[1].plot(col["squeeze"][sel] * 100, col["p_max_ratio_end"][sel], "o-", label=f"relax x {relax:g}")
    ax[1].set_xlabel("écrasement (%)")
    ax[1].set_ylabel("$p_{max}$(fin) / $p_{max}$(0)")
    ax[1].legend(fontsize=8)
    for relax in RELAX:
        sel = (col["mu0"] == mat["mu0"]) & (col["relax"] == relax)
        ax[2].plot(col["squeeze"][sel] * 100, col["margin_end"][sel], "o-", label=f"relax x {relax:g}")
    ax[2].axhline(mat["safety"], color="C3", ls="--")
    ax[2].set_xlabel("écrasement (%)")
    ax[2].set_ylabel("marge finale $p_{max}/p_{fluide}$")
    ax[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "carte.png", dpi=200)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", type=int)
    ap.add_argument("--collect", action="store_true")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "results" / "sweep"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.case is not None:
        run_case(args.case, out)
    elif args.collect:
        collect(out)
    else:
        for i in range(len(CASES)):
            print(f"cas {i + 1}/{len(CASES)} : {CASES[i]}", flush=True)
            run_case(i, out)
        collect(out)
