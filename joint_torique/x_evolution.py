"""
Évolution de la section en X pendant la mise en compression à 25 %, pour voir où et quand le calcul bloque.
    SCRIPT=x_evolution.py sbatch submit_serial.sh
Une autre taille de maille : python x_evolution.py 31.5   (en um ; 35 par défaut)
Un creux moins profond sans toucher à parameters.py : X_VALLEY=0.15 SCRIPT=x_evolution.py sbatch submit_serial.sh
Sorties dans le dossier de résultats : evolution.gif, etapes.png (section entière), creux.png (zoom sur le creux
de côté, avec les mailles), courbes.png et evolution.npz (tous les pas). Couleur : det F - 1, proche de 0 si correct.
"""
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from PIL import Image
from dolfinx import fem

from parameters import default_case
from layout import sized, x_profile_data
from main import make_output_dir
from simulation import run_simulation
from fem_utils import interpolation_points

SQUEEZE = 0.25
lc_um = float(sys.argv[1]) if len(sys.argv) > 1 else 35.0

geom, mat, exp = default_case()
geom.update(profile="X", squeeze=SQUEEZE, lc_fine=lc_um * 1e-6, zone_factor=1.7)
exp.update(t_end=exp["t_ramp"], snapshot_times=[])         # mise en compression seule
geom["x_valley"] = float(os.environ.get("X_VALLEY", geom["x_valley"]))
R = sized(geom)["R0"]
valley = x_profile_data(sized(geom))[2]                    # abscisse du fond du creux de côté (y = 0)
out = make_output_dir()
frames, cache = [], {}


def monitor(t, model, probe, rejected=False, p_max=np.nan, n_lines=np.nan):
    if not cache:
        pts = interpolation_points(probe.S1)
        cache["x"], cache["y"] = fem.Function(probe.S1), fem.Function(probe.S1)
        cache["ex"], cache["ey"] = fem.Expression(model.x_cur, pts), fem.Expression(model.y_cur, pts)
        cache["cells"] = probe.S1.dofmap.list.copy()
        cache["X0"] = probe.S1.tabulate_dof_coordinates()[:, :2].copy()
    cache["x"].interpolate(cache["ex"])
    cache["y"].interpolate(cache["ey"])
    J = model.J_eval.eval(model.domain, model.cells)[:, :model.npts]
    dev = J[np.arange(len(J)), np.abs(J - 1.0).argmax(axis=1)] - 1.0      # le plus grand écart de chaque maille
    frames.append(dict(squeeze=SQUEEZE * t / exp["t_ramp"], rejected=rejected, p_max=p_max, n_lines=n_lines,
                       x=cache["x"].x.array.copy(), y=cache["y"].x.array.copy(), dev=dev))


message = "calcul terminé jusqu'à 25 %"
try:
    run_simulation(geom, mat, exp, verbose=False, snapshots=False, monitor=monitor)
except RuntimeError as err:                                # le blocage attendu : on trace quand même
    message = str(err)
print(f"X, creux {geom['x_valley']}, maille {lc_um} um : {message}", flush=True)

cells, X0 = cache["cells"], cache["X0"]
ok = [f for f in frames if not f["rejected"]]
bad = [f for f in frames if f["rejected"]][-1:]            # dernier état refusé, s'il y en a un
np.savez_compressed(out / "evolution.npz", cells=cells, X0=X0, message=message,
                    **{k: np.array([f[k] for f in ok + bad])
                       for k in ("squeeze", "rejected", "p_max", "n_lines", "x", "y", "dev")})


def draw(ax, f, zoom=False):
    quadrants = ((1, 1), (1, -1)) if zoom else ((1, 1), (-1, 1), (1, -1), (-1, -1))
    xy = np.c_[f["x"], f["y"]][cells] * 1e3
    col = PolyCollection(np.concatenate([xy * [sx, sy] for sx, sy in quadrants]),
                         array=np.tile(f["dev"], len(quadrants)), cmap="RdBu_r", clim=(-0.2, 0.2),
                         edgecolors="0.35" if zoom else "face", linewidths=0.3)
    ax.add_collection(col)
    plate = R * (1.0 - f["squeeze"]) * 1e3
    for s in (1, -1):
        ax.axhline(s * plate, color="0.2", lw=1.5)
    if zoom:
        h = valley * 1e3
        ax.set_xlim(h - 0.35, h + 0.35)
        ax.set_ylim(-0.35, 0.35)
    else:
        ax.set_xlim(-1.25 * R * 1e3, 1.25 * R * 1e3)
        ax.set_ylim(-1.05 * R * 1e3, 1.05 * R * 1e3)
    ax.set_aspect("equal")
    ax.set_title(f"écrasement {100 * f['squeeze']:.2f} %" + (" (pas refusé)" if f["rejected"] else ""), fontsize=9)
    return col


def sheet(selection, path, zoom):
    fig, axes = plt.subplots(2, 3, figsize=(12, 8.5), layout="constrained")
    for ax in axes.flat:
        ax.axis("off")
    for ax, f in zip(axes.flat, selection):
        ax.axis("on")
        col = draw(ax, f, zoom)
    fig.colorbar(col, ax=axes, shrink=0.7, label="det F - 1")
    fig.savefig(path, dpi=170)
    plt.close(fig)


def nearest(squeeze):
    return min(ok, key=lambda f: abs(f["squeeze"] - squeeze))


# section entière : quelques niveaux, puis la fin ; creux : les derniers pas
sheet([nearest(s) for s in (0.08, 0.14, 0.18, 0.20)] + [ok[-1]] + bad, out / "etapes.png", zoom=False)
sheet([ok[max(len(ok) - k, 0)] for k in (25, 12, 6, 3, 1)] + bad, out / "creux.png", zoom=True)

s = [100 * f["squeeze"] for f in ok]
bottom = np.argmin(np.hypot(X0[:, 0] - valley, X0[:, 1]))  # nœud du fond du creux de côté
fig, ax = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
ax[0, 0].plot(s, [f["dev"].min() for f in ok], label="min")
ax[0, 0].plot(s, [f["dev"].max() for f in ok], label="max")
ax[0, 0].set_ylabel("det F - 1")
ax[0, 0].legend()
ax[0, 1].plot(s, [1e3 * (f["x"].max() - f["x"][bottom]) for f in ok])
ax[0, 1].set_ylabel("profondeur du creux de côté (mm)")
ax[1, 0].plot(s, [f["p_max"] / 1e6 for f in ok])
ax[1, 0].set_ylabel("p_max (MPa)")
ax[1, 1].plot(s, [f["n_lines"] for f in ok])
ax[1, 1].set_ylabel("lignes de contact")
for a in ax.flat:
    a.set_xlabel("écrasement (%)")
fig.savefig(out / "courbes.png", dpi=170)
plt.close(fig)

images = []
for f in ok[::max(1, len(ok) // 40)] + [ok[-1]] + bad:
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.3), layout="constrained")
    draw(axes[0], f)
    col = draw(axes[1], f, zoom=True)
    fig.colorbar(col, ax=axes, shrink=0.7, label="det F - 1")
    fig.canvas.draw()
    images.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()))
    plt.close(fig)
images[0].save(out / "evolution.gif", save_all=True, append_images=images[1:],
               duration=[200] * (len(images) - 1) + [2500], loop=0)

print(f"fond du creux : x = {valley * 1e3:.3f} mm ; dernier pas accepté {s[-1]:.2f} %, "
      f"det F - 1 entre {ok[-1]['dev'].min():+.3f} et {ok[-1]['dev'].max():+.3f}")
print(f"Résultats dans {out}", flush=True)
