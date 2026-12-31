"""
Pourquoi le X bloque-t-il vers 19,3 % ? Quatre variantes, mise en compression à 20 %.
    SCRIPT=diag_contact.py sbatch submit_serial.sh
Si le point de blocage ne bouge pas, la cause est physique ou géométrique ; s'il bouge ou disparaît, elle est numérique.
"""
from parameters import default_case
from simulation import run_simulation

VARIANTS = (
    ("seuils de stagnation x10 et x100", {}, {}, {"stall_residual": 1e-4, "stall_energy": 1e-6}),
    ("pénalité 3e2", {}, {"pen_factor": 3e2}, {}),
    ("maillage 35 um", {"lc_fine": 3.5e-5}, {}, {}),
    ("12 points de contact", {}, {}, {"contact_quad": 12}),
)

for label, g, m, e in VARIANTS:
    print(f"--- {label}", flush=True)
    geom, mat, exp = default_case()
    geom.update(profile="X", squeeze=0.20, **g)
    mat.update(m)
    exp.update(t_end=exp["t_ramp"], snapshot_times=[], **e)
    try:
        res = run_simulation(geom, mat, exp, verbose=False, snapshots=False)
    except RuntimeError as err:
        print(f"{label} : {err}", flush=True)
        continue
    h, s = res["history"], res["summary"]
    print(f"{label} : PASSE  p_max = {h['p_max'][-1] / 1e6:.3f} MPa  a = {h['a'][-1] * 1e3:.3f} mm  "
          f"tau_max = {h['tau_max'][-1] / 1e6:.2f} MPa  lignes max = {int(h['n_lines'].max())}  "
          f"det F = [{h['J_min'].min():.3f}, {h['J_max'].max():.3f}]  stagnation = {s['stalled_steps']}", flush=True)
