"""Sorties : history.csv, courbes (force, pression, largeur, marge d'étanchéité), champs et profils de contact."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri

import analytical as an


def save_history(history, out):
    keys = list(history)
    np.savetxt(os.path.join(out, "history.csv"), np.column_stack([history[k] for k in keys]),
               delimiter=",", header=",".join(keys), comments="")


def plot_curves(history, geom, mat, exp, out):
    t = np.maximum(history["t"], 1e-3)
    hold = history["t"] >= exp["t_ramp"] * (1 - 1e-9)
    th = history["t"][hold] - exp["t_ramp"] / 2.0          # temps effectif de relaxation (rampe courte)
    fig, ax = plt.subplots(2, 2, figsize=(10.5, 7.2))
    a = ax[0, 0]
    a.semilogx(t[hold], history["force_rel"][hold], label="force sur la plaque")
    a.semilogx(t[hold], history["p_max_rel"][hold], "--", label="pression maximale de contact")
    if len(mat["prony_g"]):
        a.semilogx(t[hold], an.relaxation_factor(np.maximum(th, 0.0), mat["prony_g"], mat["prony_tau"]), "k:",
                   label="$1-\\sum g_i(1-e^{-t/\\tau_i})$")
        a.axhline(an.equilibrium_ratio(mat["prony_g"]), color="gray", lw=0.7)
    a.set_xlabel("temps (s)")
    a.set_ylabel("valeur / valeur en fin de rampe")
    a.legend(fontsize=8)
    a = ax[0, 1]
    a.semilogx(t[hold], history["p_max"][hold] / 1e6, label="$p_{max}$ de contact")
    a.semilogx(t[hold], history["p_mean"][hold] / 1e6, "--", label="$p_{moy}=F/2a$")
    a.axhline(mat["safety"] * mat["p_fluid"] / 1e6, color="C3", label="pression à retenir")
    a.set_xlabel("temps (s)")
    a.set_ylabel("pression (MPa)")
    a.legend(fontsize=8)
    a = ax[1, 0]
    a.semilogx(t[hold], history["a"][hold] * 1e3)
    a.set_xlabel("temps (s)")
    a.set_ylabel("demi-largeur de contact a (mm)")
    a = ax[1, 1]
    a.semilogx(t[hold], history["margin"][hold])
    a.axhline(mat["safety"], color="C3", lw=0.8)
    a.set_xlabel("temps (s)")
    a.set_ylabel("$p_{max}/p_{fluide}$ (étanche si > coefficient de sécurité)")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "courbes.png"), dpi=200)
    plt.close(fig)


def _full_section(fields, key):
    """Les quatre quadrants (symétries x -> -x, y -> -y) pour dessiner la section entière."""
    x, y, v = fields["x"], fields["y"], fields[key]
    tri = fields["cells"]
    parts = []
    for sx in (1, -1):
        for sy in ((1,) if fields.get("half_only") else (1, -1)):
            parts.append(mtri.Triangulation(sx * x, sy * y, tri if sx * sy > 0 else tri[:, ::-1]))
    return parts, v


def plot_fields(snapshots, out):
    n = len(snapshots)
    fig, ax = plt.subplots(2, n, figsize=(3.6 * n, 6.6), squeeze=False)
    for j, (label, t, f) in enumerate(snapshots):
        for i, (key, title, cmap) in enumerate((("pressure", "pression hydrostatique (MPa)", "viridis"),
                                              ("tau_max", "cisaillement max. (MPa)", "magma"))):
            a = ax[i, j]
            parts, v = _full_section(f, key)
            for tr in parts:
                if key == "tau_max":                       # une valeur par cellule
                    im = a.tripcolor(tr, facecolors=v / 1e6, cmap=cmap, vmin=0.0)
                else:
                    im = a.tripcolor(tr, v / 1e6, shading="gouraud", cmap=cmap)
            fig.colorbar(im, ax=a, shrink=0.8)
            a.set_aspect("equal")
            a.set_title(f"{label}\n{title}", fontsize=8)
            a.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "champs.png"), dpi=200)
    plt.close(fig)


def plot_contact_profiles(snapshots, mat, out, mu_inf=None):
    fig, a = plt.subplots(figsize=(6.5, 4.2))
    for label, t, f in snapshots:
        x, p, half, p_max = f["contact"]
        sel = p > 0
        a.plot(x[sel] * 1e3, p[sel] / 1e6, ".", ms=3, label=label)
    a.axhline(mat["safety"] * mat["p_fluid"] / 1e6, color="C3", ls="--", label="pression à retenir")
    a.set_xlabel("x (mm)")
    a.set_ylabel("pression de contact (MPa)")
    a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "profils_contact.png"), dpi=200)
    plt.close(fig)


def plot_final(sections, path):
    """Joint déformé au dernier instant, section entière entre ses plaques. sections : [(titre, snapshots), ...].
    Une colonne par section, mêmes échelles de couleur : pression hydrostatique en haut, cisaillement en bas."""
    rows = (("pressure", "pression hydrostatique (MPa)", "viridis"), ("tau_max", "cisaillement max. (MPa)", "magma"))
    last = [(title, snaps[-1]) for title, snaps in sections]
    fig, ax = plt.subplots(2, len(last), figsize=(4.6 * len(last) + 1.2, 8.0), squeeze=False, layout="constrained")
    for i, (key, label, cmap) in enumerate(rows):
        vmax = max(f[key].max() for _, (_, _, f) in last) / 1e6
        vmin = 0.0 if key == "tau_max" else min(f[key].min() for _, (_, _, f) in last) / 1e6
        for j, (title, (_, t, f)) in enumerate(last):
            a = ax[i, j]
            parts, v = _full_section(f, key)
            for tr in parts:
                if key == "tau_max":
                    im = a.tripcolor(tr, facecolors=v / 1e6, cmap=cmap, vmin=vmin, vmax=vmax)
                else:
                    im = a.tripcolor(tr, v / 1e6, shading="gouraud", cmap=cmap, vmin=vmin, vmax=vmax)
            top = f["y"].max()
            bottom = f["X0"][:, 1].min() if f.get("half_only") else -top      # D : fond de gorge à sa cote d'origine
            half = 1.15 * f["x"].max()
            for y in (top, bottom):                        # les deux plaques
                a.plot([-half, half], [y, y], color="0.25", lw=2)
            a.set_aspect("equal")
            a.axis("off")
            a.set_title(f"{title}, t = {t:.3g} s" if i == 0 else title, fontsize=10)
        fig.colorbar(im, ax=list(ax[i]), shrink=0.8, label=label)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def export_snapshots(snapshots, out):
    arrays = {}
    for k, (label, t, f) in enumerate(snapshots):
        for name in ("x", "y", "pressure", "tau_max", "cells", "X0"):
            arrays[f"s{k}_{name}"] = f[name]
        arrays[f"s{k}_t"] = np.array(t)
    np.savez_compressed(os.path.join(out, "snapshots.npz"), **arrays)
