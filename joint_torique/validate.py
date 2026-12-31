"""
Validations. Usage : python validate.py [prony] [hertz] [relaxation]   (sans argument : les trois)

  prony       : algorithme de Simo (numpy seul, sans dolfinx) contre la convolution exacte, cisaillement simple.
  hertz       : écrasements faibles, matériau purement élastique : demi-largeur a et pression p0 du calcul contre Hertz
                (F lue sur le calcul). L'écart doit décroître avec l'écrasement.
  relaxation  : maintien à écrasement fixé : F(t)/F(fin de rampe) contre 1 - sum g_i (1 - exp(-(t - t_r/2)/tau_i)).
Un fichier validation.csv par essai est écrit dans results/validation/.
"""
import sys
from pathlib import Path
import numpy as np

from parameters import default_case
import analytical as an

OUT = Path(__file__).resolve().parent / "results" / "validation"


def check_prony():
    mu, g, tau = 2e6, [0.1, 0.1, 0.08], [1e2, 1e4, 1e6]
    gam0, tr = 1e-3, 1.0
    ts = np.concatenate([np.linspace(0, tr, 11)[1:], tr + np.geomspace(0.1, 1e8, 60)])
    Q, s_old, tp, res = [np.zeros((3, 3))] * 3, np.zeros((3, 3)), 0.0, []
    for t in ts:
        F = np.eye(3)
        F[0, 1] = gam0 * min(t, tr) / tr
        s = an.s0_neo(F, mu)
        Q, S = an.prony_step(Q, s_old, s, t - tp, g, tau)
        res.append(S[0, 1])
        s_old, tp = s, t
    ref = an.convolution_reference(ts, lambda s: np.where(s < tr, gam0 / tr, 0.0), g, tau, tr) * mu
    err = np.max(np.abs(np.array(res) - ref) / np.abs(ref))
    print(f"[prony] écart relatif maximal à la convolution : {err:.2e}  {'OK' if err < 1e-3 else 'ÉCHEC'}")
    return err < 1e-3


def check_hertz(squeezes=(0.005, 0.01, 0.02, 0.04)):
    from simulation import run_simulation
    rows = []
    for s in squeezes:
        geom, mat, exp = default_case()
        geom["squeeze"], geom["profile"] = s, "O"
        geom["lc_fine"] = 1.5e-5 if s < 0.01 else 2.5e-5
        mat["prony_g"], mat["prony_tau"] = [], []                 # élastique : pas de temps physique
        exp.update(t_ramp=1.0, n_ramp=10, t_end=1.0, snapshot_times=[])
        res = run_simulation(geom, mat, exp, verbose=False, snapshots=False)
        h = res["history"]
        F, a_num, p_num = h["force"][-1], h["a"][-1], h["p_max"][-1]
        a_h, p_h = an.hertz(F, geom["R0"], mat["mu0"])
        rows.append((s, F, a_num, a_h, p_num, p_h))
        print(f"[hertz] écrasement {s:5.3f} : F = {F:.4g} N/m  a/a_Hertz = {a_num / a_h:.3f}  "
              f"p_max/p0_Hertz = {p_num / p_h:.3f}", flush=True)
    rows = np.array(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savetxt(OUT / "hertz.csv", rows, delimiter=",", header="squeeze,F,a_num,a_hertz,pmax_num,p0_hertz", comments="")
    err_a = np.abs(rows[:, 2] / rows[:, 3] - 1.0)
    ok = err_a[0] < 0.10 and np.all(np.diff(err_a) > -0.02)
    print(f"[hertz] écart sur a au plus faible écrasement : {100 * err_a[0]:.1f} %  "
          f"(attendu < 10 % et croissant avec l'écrasement)  {'OK' if ok else 'À EXAMINER'}")
    return ok


def check_relaxation():
    from simulation import run_simulation
    geom, mat, exp = default_case()
    geom["squeeze"], geom["profile"] = 0.15, "O"
    exp.update(t_end=1.0e9, snapshot_times=[])
    res = run_simulation(geom, mat, exp, verbose=False, snapshots=False)
    h = res["history"]
    hold = h["t"] > exp["t_ramp"] * (1 + 1e-9)
    th = h["t"][hold] - exp["t_ramp"] / 2.0
    pred = an.relaxation_factor(th, mat["prony_g"], mat["prony_tau"])
    err_F = np.max(np.abs(h["force_rel"][hold] - pred) / pred)
    err_p = np.max(np.abs(h["p_max_rel"][hold] - pred) / pred)
    err_area = np.max(np.abs(h["area_ratio"] - 1.0))
    OUT.mkdir(parents=True, exist_ok=True)
    np.savetxt(OUT / "relaxation.csv", np.column_stack([h["t"][hold], h["force_rel"][hold], h["p_max_rel"][hold], pred]),
               delimiter=",", header="t,force_rel,pmax_rel,prediction", comments="")
    ok = err_F < 0.03
    print(f"[relaxation] F(fin)/F(0) = {h['force_rel'][-1]:.4f}  (équilibre 1 - sum g = {an.equilibrium_ratio(mat['prony_g']):.4f})")
    print(f"[relaxation] écart relatif maximal : force {100 * err_F:.2f} %, pression max {100 * err_p:.2f} %, "
          f"variation d'aire {err_area:.1e}  {'OK' if ok else 'À EXAMINER'}")
    return ok


if __name__ == "__main__":
    which = sys.argv[1:] or ["prony", "hertz", "relaxation"]
    checks = {"prony": check_prony, "hertz": check_hertz, "relaxation": check_relaxation}
    results = {k: checks[k]() for k in which}
    print("Bilan :", results)
