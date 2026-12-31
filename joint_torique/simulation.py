"""
Écrasement d'un joint torique : mise en compression puis maintien (relaxation).

  1. rampe : la plaque descend de R0 à R0 (1 - squeeze) en t_ramp, n_ramp pas égaux ;
  2. maintien : plaque immobile jusqu'à t_end, pas qui croît géométriquement (dt_grow) ;
     la viscoélasticité (spectre de relaxation étalé en décades) fixe les échelles de temps.
Un pas qui ne converge pas est repris avec dt / 2 (états internes restaurés).
Après chaque pas : force sur la plaque, pression maximale de contact, demi-largeur, marge d'étanchéité p_max / p_fluide.
"""
import numpy as np
from dolfinx import fem
import dolfinx.fem.petsc  # noqa: F401

from mesh_generation import create_oring_mesh, TAG_ARC
from layout import plate_travel, section_area, sized
from fem_utils import setup_function_spaces, interpolation_points, cell_means
from constitutive import OringModel
from solvers import NewtonSolver
import metrics as mt

HISTORY_KEYS = ["t", "dt", "squeeze", "force", "p_max", "a", "p_mean", "margin", "force_rel", "p_max_rel",
                "area_ratio", "newton_its", "p_bottom", "p_seal", "tau_max", "n_lines", "J_min", "J_max", "stalled", "p_fillet"]


class ContactProbe:
    """Valeurs nodales de l'écart et de la position sur l'arc (sommets P1)."""

    def __init__(self, domain, facet_tags, model, geom):
        self.profile_name, self.R0 = geom["profile"], geom["R0"]
        self.S1 = fem.functionspace(domain, ("Lagrange", 1))
        fdim = domain.topology.dim - 1
        self.dofs = fem.locate_dofs_topological(self.S1, fdim, facet_tags.find(TAG_ARC))
        pts = interpolation_points(self.S1)
        self.gap_expr = fem.Expression(model.gap_top, pts)
        self.x_expr = fem.Expression(model.x_cur, pts)
        self.gap, self.xc = fem.Function(self.S1), fem.Function(self.S1)
        self.model = model
        self.y_expr = fem.Expression(model.y_cur, pts)
        self.yc, self.p_fillet = fem.Function(self.S1), 0.0
        X0 = self.S1.tabulate_dof_coordinates()[:, :2]
        self.top = self.dofs[mt.top_mask(X0[self.dofs], self.profile_name)]
        self.bot = self.dofs[X0[self.dofs, 1] < 0.0]                     # D : congé du bas, retenu par le fond de gorge
        # cisaillement maximal et, pour le D, contrainte sous la face plate (moyennes par maille)
        self.tau_expr = fem.Expression(model.tau_max, model.qpts)
        self.syy_expr = fem.Expression(model.contact_stress_y, model.qpts)
        on_flat = np.abs(X0[:, 1] + self.R0) < 1e-9 * self.R0
        self.flat_cells = np.where(on_flat[self.S1.dofmap.list[model.cells]].sum(axis=1) >= 2)[0]

    def profile(self):
        self.gap.interpolate(self.gap_expr)
        self.xc.interpolate(self.x_expr)
        return mt.contact_profile(self.xc.x.array[self.top], self.gap.x.array[self.top], self.model.eps_N)

    def n_lines(self):
        return mt.count_lines(self.xc.x.array[self.top], self.gap.x.array[self.top], 1e-3 * self.R0)

    def cell_field(self, expr):
        m = self.model
        return cell_means(expr, m.domain, m.cells, m.npts)

    def bottom_pressure(self, p_top):
        """O et X : égale à celle du haut par symétrie. D : maximum entre la face plate (-sigma_yy des mailles)
        et le congé appuyé sur le fond de gorge (pression de pénalité aux nœuds)."""
        if self.profile_name != "D":
            return p_top
        self.yc.interpolate(self.y_expr)
        depth = self.model.y_floor - self.yc.x.array[self.bot]
        self.p_fillet = float(self.model.eps_N * max(depth.max(), 0.0))
        return max(float(self.cell_field(self.syy_expr)[self.flat_cells].max()), self.p_fillet)


def build_problem(geom, mat, exp):
    domain, ftags = create_oring_mesh(geom)
    W, bcs = setup_function_spaces(domain, ftags)
    model = OringModel(domain, W, ftags, geom, mat, exp)
    solver = NewtonSolver(model.residual, model.tangent, model.w, bcs, e_ref=model.energy_ref(),
                          admissible=lambda: model.min_jacobian() > exp["min_jacobian"])
    probe = ContactProbe(domain, ftags, model, geom)
    return domain, ftags, model, solver, probe




def run_simulation(geom, mat, exp, verbose=True, snapshots=True, monitor=None):
    geom = sized(geom)
    domain, ftags, model, solver, probe = build_problem(geom, mat, exp)
    R0, s_target = geom["R0"], geom["squeeze"]
    t_ramp, t_end = exp["t_ramp"], exp["t_end"]
    history = {k: [] for k in HISTORY_KEYS}
    snaps = []
    wanted = sorted(exp["snapshot_times"])
    ref = {"F": None, "p": None}

    travel = plate_travel(geom["profile"])

    def plate_at(t):
        return R0 * (1.0 - travel * s_target * min(t / t_ramp, 1.0))

    reason = [""]                                      # cause du dernier pas refusé (message d'erreur)

    def attempt(t_old, dt, allow_stall=False):
        model.set_dt(dt)
        y_old, y_new = plate_at(t_old), plate_at(t_old + dt)
        w_save, st_save = model.w.x.array.copy(), model.snapshot_states()
        model.set_plate(y_new)
        ok = True
        if t_old > 0.0 and y_new < y_old:              # prédicteur : la zone déjà en contact suit la plaque
            model.active_shift.value = y_old - y_new
            ok = solver.predict()
            model.active_shift.value = 0.0
        its = 1
        if ok:
            stall = (exp["stall_residual"], exp["stall_energy"]) if allow_stall else None
            its, ok = solver.solve(exp["tol_energy"], exp["max_iter"], stall=stall)
            if not ok:                                 # second essai sans recherche linéaire
                first = solver.info
                its, ok = solver.solve(exp["tol_energy"], exp["max_iter"], line_search=False)
                if not ok:
                    solver.info = f"{first} ; sans recherche linéaire : {solver.info}"
        if ok:                                         # équilibre parasite : mailles repliées, det F loin de 1
            j_min, j_max = model.jacobian_range()
            ok = max(1.0 - j_min, j_max - 1.0) <= exp["jacobian_tol"]
            if not ok:
                x_bad, y_bad = model.worst_jacobian_point()
                reason[0] = (f"det F entre {j_min:.3f} et {j_max:.3f}, hors tolérance jacobian_tol, "
                             f"pire point x = {x_bad:.3f} mm, y = {y_bad:.3f} mm")
                if monitor:                            # état refusé : il montre où la section se déforme mal
                    monitor(t_old + dt, model, probe, rejected=True)
        else:
            reason[0] = f"Newton n'a pas convergé : {solver.info or 'prédicteur refusé (maille retournée)'}"
        if not ok:
            model.w.x.array[:] = w_save
            model.w.x.scatter_forward()
            model.restore_states(st_save)
            return its, False
        model.update_states()
        return its, True

    def describe_state(t):
        """État au dernier pas accepté, affiché avant d'abandonner."""
        model.set_plate(plate_at(t))
        probe.profile()
        xc, gap = probe.xc.x.array[probe.top], probe.gap.x.array[probe.top]
        order = np.argsort(xc)
        zones = ", ".join(f"{1e3 * a:.3f}-{1e3 * b:.3f}" for a, b in mt.contact_intervals(xc[order], gap[order]))
        j_min, j_max = model.jacobian_range()
        print(f"  dernier état accepté : écrasement {(1.0 - plate_at(t) / R0) / travel:.4f}, contact x (mm) : {zones}, "
              f"det F entre {j_min:.3f} et {j_max:.3f}", flush=True)
        free = gap[order] >= 0.0                       # nœuds pas encore en contact : lesquels sont près de toucher ?
        if free.any():
            i = np.where(free)[0][np.argmin(gap[order][free])]
            print(f"  nœud libre le plus proche de la plaque : x = {1e3 * xc[order][i]:.3f} mm, écart {1e6 * gap[order][i]:.2f} um ; "
                  f"écart au milieu (x = {1e3 * xc[order][0]:.3f} mm) : {1e6 * gap[order][0]:.2f} um", flush=True)

    def record(t, dt, its):
        x, p, a, p_max = probe.profile()
        F = model.contact_force_per_plate()
        j_min, j_max = model.jacobian_range()
        p_bottom = probe.bottom_pressure(p_max)
        p_seal = min(p_max, p_bottom)
        if ref["F"] is None and t >= t_ramp * (1.0 - 1e-9):
            ref["F"], ref["p"] = F, p_max
        vals = dict(t=t, dt=dt, squeeze=(1.0 - model.Y.value / R0) / travel, force=F, p_max=p_max, a=a,
                    p_mean=F / (2.0 * a) if a > 0 else 0.0, margin=p_seal / mat["p_fluid"],
                    force_rel=F / ref["F"] if ref["F"] else np.nan,
                    p_max_rel=p_max / ref["p"] if ref["p"] else np.nan,
                    area_ratio=model.area_ratio(), newton_its=its, p_bottom=p_bottom, p_seal=p_seal,
                    tau_max=float(probe.cell_field(probe.tau_expr).max()), n_lines=probe.n_lines(),
                    J_min=j_min, J_max=j_max, stalled=int(solver.stalled), p_fillet=probe.p_fillet)
        for k in HISTORY_KEYS:
            history[k].append(vals[k])
        if monitor:                                    # observation de chaque pas accepté (x_evolution.py)
            monitor(t, model, probe, rejected=False, p_max=p_max, n_lines=vals["n_lines"])
        return x, p

    t, failures, steps = 0.0, 0, 0
    course = R0 * travel * s_target
    n_ramp = max(exp["n_ramp"], int(np.ceil(course / (exp["plate_step"] * geom["lc_fine"]))))
    dt_ramp = t_ramp / n_ramp
    dt = dt_ramp
    # --- rampe
    while t < t_ramp * (1.0 - 1e-12):
        trial = min(dt, t_ramp - t)
        while True:
            # tolérance de stagnation : seulement après deux divisions du pas
            its, ok = attempt(t, trial, allow_stall=trial <= 0.26 * dt_ramp)
            if ok:
                break
            failures += 1
            trial *= 0.5
            if trial < dt_ramp * exp["dt_min_frac"]:
                describe_state(t)
                raise RuntimeError(f"Newton diverge pendant la rampe à t = {t:.3g} s ({reason[0]})")
        t += trial
        steps += 1
        record(t, trial, its)
        dt = min(dt_ramp, 1.5 * trial if its <= 6 else trial)      # le pas réussi sert de point de départ au suivant
    if snapshots:
        snaps.append(("fin de rampe", t, take_snapshot(model, domain, probe)))
    if verbose:
        print(f"fin de rampe : F = {history['force'][-1]:.4g} N/m, p_max = {history['p_max'][-1] / 1e6:.3f} MPa, "
              f"a = {history['a'][-1] * 1e3:.3f} mm", flush=True)
    # --- maintien
    dt = exp["dt_hold0"]
    grow = exp["dt_grow"]
    while t < t_end * (1.0 - 1e-12):
        trial = min(dt, t_end - t)
        while True:
            its, ok = attempt(t, trial)
            if ok:
                break
            failures += 1
            trial *= 0.5
            if trial < dt * exp["dt_min_frac"]:
                raise RuntimeError(f"Newton diverge pendant le maintien à t = {t:.3g} s ({reason[0]})")
        t += trial
        steps += 1
        record(t, trial, its)
        dt = trial * grow if (its <= 6 and trial >= dt * 0.999) else trial
        if snapshots and wanted and t >= wanted[0] * (1.0 - 1e-12):
            snaps.append((f"t = {t:.3g} s", t, take_snapshot(model, domain, probe)))
            while wanted and t >= wanted[0] * (1.0 - 1e-12):
                wanted.pop(0)
        if verbose and steps % 10 == 0:
            print(f"t = {t:10.4g} s  F = {history['force'][-1]:.4g} N/m  p_max = {history['p_max'][-1] / 1e6:.3f} MPa  "
                  f"({its} it.)", flush=True)

    hist = {k: np.array(v) for k, v in history.items()}
    t_leak = mt.first_crossing(hist["t"], hist["p_seal"] / (mat["safety"] * mat["p_fluid"]))
    summary = {"squeeze": s_target, "force0": float(ref["F"]), "p_max0": float(ref["p"]),
               "force_end": float(hist["force"][-1]), "p_max_end": float(hist["p_max"][-1]),
               "p_max_ratio_end": float(hist["p_max"][-1] / ref["p"]), "a_end": float(hist["a"][-1]),
               "margin_end": float(hist["margin"][-1]), "t_leak": t_leak,
               "area_ratio_max_err": float(np.abs(hist["area_ratio"] - 1.0).max()),
               "steps": steps, "failures": failures, "stalled_steps": int(hist["stalled"].sum()),
               "p_bottom_end": float(hist["p_bottom"][-1]), "p_seal_end": float(hist["p_seal"][-1]),
               "tau_max0": float(hist["tau_max"].max()), "n_lines": int(hist["n_lines"][-1]),
               "height": 2.0 * R0, "area": section_area(geom)}
    return {"history": hist, "summary": summary, "snapshots": snaps, "model": model, "probe": probe}


def take_snapshot(model, domain, probe):
    """Champs P1 pour les figures : position courante, pression (compression > 0), cisaillement maximal, profil de contact."""
    S1 = probe.S1
    pts = interpolation_points(S1)
    fields = {}
    for name, expr in (("x", model.x_cur), ("y", model.y_cur), ("pressure", model.pressure_compression)):
        f = fem.Function(S1)
        f.interpolate(fem.Expression(expr, pts))
        fields[name] = f.x.array.copy()
    # le cisaillement dépend des variables internes (points de quadrature) : valeur moyenne par cellule
    fields["tau_max"] = cell_means(fem.Expression(model.tau_max, model.qpts), domain, model.cells, model.npts)
    fields["X0"] = S1.tabulate_dof_coordinates()[:, :2].copy()
    fields["cells"] = S1.dofmap.list.copy()
    x, p, a, p_max = probe.profile()
    fields["contact"] = (x, p, a, p_max)
    fields["half_only"] = probe.profile_name == "D"          # D : une seule symétrie pour les figures
    return fields
