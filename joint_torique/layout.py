"""
Géométrie et maillage gmsh de la section (sans dolfinx : sert au maillage, aux figures, aux tests).
Trois profils. Avec equal_area, ils ont tous l'aire du disque de rayon R0 (voir sized) ; D et X sont alors un peu
moins hauts et moins larges que le rond. R désigne ci-dessous la demi-hauteur (= demi-largeur) du profil.

  "O" : disque. Quart x >= 0, y >= 0 (deux symétries).
  "D" : demi-disque au-dessus, rectangle à face plate au-dessous (coins arrondis). Moitié x >= 0 :
        la face plate y = -R0 repose sur le fond (u_y = 0, étiquette TAG_YSYM), une seule plaque mobile en haut.
  "X" : quatre lobes reliés par des creux (arcs tangents). Quart x >= 0, y >= 0.

Étiquettes : TAG_ARC (surface libre, où le contact est détecté), TAG_YSYM (u_y = 0), TAG_XSYM (u_x = 0).
"""
import numpy as np
import gmsh

TAG_ARC, TAG_YSYM, TAG_XSYM, TAG_SURFACE = 1, 2, 3, 10
PROFILES = ("O", "D", "X")


def plate_travel(profile):
    """Course de la plaque mobile en unités de R0 * squeeze (D : une seule face bouge)."""
    return 2.0 if profile == "D" else 1.0


def x_profile_data(geom):
    """X : centre des lobes (c, c), rayon rl, hauteur du creux h, rayon rc de l'arc concave, point de tangence T."""
    R = geom["R0"]
    rl, depth = geom["x_lobe_radius"] * R, geom["x_valley"] * R
    c, h = R - rl, R - depth                       # sommet du lobe à y = R
    A = h - c
    assert rl > A, "creux trop peu profond pour ce rayon de lobe (réduire x_valley ou augmenter x_lobe_radius)"
    rc = (c ** 2 + A ** 2 - rl ** 2) / (2.0 * (rl - A))
    assert rc > 0, "lobes trop gros pour ce creux"
    v = np.array([-c, h + rc - c])
    T = np.array([c, c]) + rl * v / np.linalg.norm(v)
    return c, rl, h, rc, T


def _arc(center, radius, start, end, n=400):
    """Points de l'arc le plus court de `start` à `end`."""
    a0 = np.arctan2(start[1] - center[1], start[0] - center[0])
    a1 = np.arctan2(end[1] - center[1], end[0] - center[0])
    t = a0 + ((a1 - a0 + np.pi) % (2.0 * np.pi) - np.pi) * np.linspace(0.0, 1.0, n)
    return np.c_[center[0] + radius * np.cos(t), center[1] + radius * np.sin(t)]


def outline(geom):
    """Contour fermé de la section entière (polyligne fine), pour l'aire et les schémas."""
    R, profile = geom["R0"], geom["profile"]
    if profile == "O":
        t = np.linspace(0.0, 2.0 * np.pi, 1600, endpoint=False)
        return R * np.c_[np.cos(t), np.sin(t)]
    if profile == "D":
        r = geom["d_fillet"] * R
        half = np.vstack([_arc((R - r, -R + r), r, (R - r, -R), (R, -R + r)),
                          _arc((0.0, 0.0), R, (R, 0.0), (0.0, R))])
        return np.vstack([half, half[::-1] * [-1, 1]])
    c, rl, h, rc, T = x_profile_data(geom)
    diag = np.array([c, c]) + rl / np.sqrt(2.0)
    quarter = np.vstack([_arc((h + rc, 0.0), rc, (h, 0.0), T[::-1]), _arc((c, c), rl, T[::-1], diag),
                         _arc((c, c), rl, diag, T), _arc((0.0, h + rc), rc, T, (0.0, h))])
    return np.vstack([quarter, quarter[::-1] * [-1, 1], quarter * [-1, -1], quarter[::-1] * [1, -1]])


def section_area(geom):
    x, y = outline(geom).T
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def sized(geom):
    """Copie de geom dont R0 est la demi-hauteur réelle du profil (aire = pi R0^2 du rond si equal_area).
    À appeler une fois, avant le maillage ; un second appel ne change rien."""
    out = dict(geom)
    if out["equal_area"]:
        out["R0"] = geom["R0"] * float(np.sqrt(np.pi * geom["R0"] ** 2 / section_area(geom)))
        out["equal_area"] = False
    return out


def fine_zone_radius(geom):
    return min(geom["zone_factor"] * geom["R0"] * np.sqrt(2.0 * geom["squeeze"]), geom["R0"])


def _profile_O(occ, R, geom):
    p0, p1, p2 = occ.addPoint(0, 0, 0), occ.addPoint(R, 0, 0), occ.addPoint(0, R, 0)
    l0, l1, l2 = occ.addLine(p0, p1), occ.addCircleArc(p1, p0, p2), occ.addLine(p2, p0)
    refine = [p2] + ([p1] if geom["groove_half_width"] is not None else [])
    return [l0, l1, l2], [l1], [l0], [l2], refine


def _profile_D(occ, R, geom):
    r = geom["d_fillet"] * R
    P = occ.addPoint
    o, a, b = P(0, 0, 0), P(0, -R, 0), P(R - r, -R, 0)
    cf, c, d, e = P(R - r, -R + r, 0), P(R, -R + r, 0), P(R, 0, 0), P(0, R, 0)
    bottom = occ.addLine(a, b)
    fillet = occ.addCircleArc(b, cf, c)
    side = occ.addLine(c, d)
    top = occ.addCircleArc(d, o, e)
    axis = occ.addLine(e, a)
    refine = [e] + ([d] if geom["groove_half_width"] is not None else [])
    return [bottom, fillet, side, top, axis], [fillet, side, top], [bottom], [axis], refine


def _profile_X(occ, R, geom):
    c, rl, h, rc, T = x_profile_data(geom)
    P = occ.addPoint
    o, p1, p2 = P(0, 0, 0), P(h, 0, 0), P(0, h, 0)
    lobe = P(c, c, 0)
    tip = P(c, R, 0)
    T1, T2 = P(T[0], T[1], 0), P(T[1], T[0], 0)
    diag = P(c + rl / np.sqrt(2), c + rl / np.sqrt(2), 0)
    side_c, top_c = P(h + rc, 0, 0), P(0, h + rc, 0)
    l0 = occ.addLine(o, p1)
    arcs = [occ.addCircleArc(p1, side_c, T2), occ.addCircleArc(T2, lobe, diag),
            occ.addCircleArc(diag, lobe, T1), occ.addCircleArc(T1, top_c, p2)]
    l2 = occ.addLine(p2, o)
    return [l0, *arcs, l2], arcs, [l0], [l2], [tip]


def build_gmsh_model(geom):
    """Crée le modèle gmsh maillé (triangles P1). L'appelant le convertit puis appelle gmsh.finalize()."""
    assert not geom["equal_area"], "appeler geom = sized(geom) avant de mailler"
    R, profile = geom["R0"], geom["profile"]
    assert profile in PROFILES, f"profil inconnu : {profile}"
    if not gmsh.isInitialized():
        gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add(f"joint_{profile}")
    occ = gmsh.model.occ
    loop, free, uy, ux, refine = {"O": _profile_O, "D": _profile_D, "X": _profile_X}[profile](occ, R, geom)
    surface = occ.addPlaneSurface([occ.addCurveLoop(loop)])
    occ.synchronize()
    gmsh.model.addPhysicalGroup(1, free, tag=TAG_ARC)
    gmsh.model.addPhysicalGroup(1, uy, tag=TAG_YSYM)
    gmsh.model.addPhysicalGroup(1, ux, tag=TAG_XSYM)
    gmsh.model.addPhysicalGroup(2, [surface], tag=TAG_SURFACE)

    field = gmsh.model.mesh.field

    def threshold(dist, size_min, dist_min):
        thr = field.add("Threshold")
        field.setNumber(thr, "InField", dist)
        field.setNumber(thr, "SizeMin", size_min)
        field.setNumber(thr, "SizeMax", geom["lc_coarse"])
        field.setNumber(thr, "DistMin", dist_min)
        field.setNumber(thr, "DistMax", dist_min + geom["transition"])
        return thr

    dist = field.add("Distance")
    field.setNumbers(dist, "PointsList", refine)
    sizes = [threshold(dist, geom["lc_fine"], fine_zone_radius(geom))]
    if profile == "D":                             # face plate : sa pression est lue dans les mailles voisines
        flat = field.add("Distance")
        field.setNumbers(flat, "CurvesList", uy)
        field.setNumber(flat, "Sampling", 200)
        sizes.append(threshold(flat, 3.0 * geom["lc_fine"], 0.05 * R))
    mini = field.add("Min")
    field.setNumbers(mini, "FieldsList", sizes)
    field.setAsBackgroundMesh(mini)
    for name in ("Mesh.MeshSizeExtendFromBoundary", "Mesh.MeshSizeFromPoints", "Mesh.MeshSizeFromCurvature"):
        gmsh.option.setNumber(name, 0)
    gmsh.model.mesh.generate(2)
    return gmsh.model


def extract_mesh():
    """(points (n, 2), triangles (m, 3), arc_nodes) du modèle courant, indices 0-based."""
    tags, coords, _ = gmsh.model.mesh.getNodes()
    order = np.argsort(tags)
    pts = coords.reshape(-1, 3)[order][:, :2]
    _, _, nodes = gmsh.model.mesh.getElements(2)
    used = np.unique(np.asarray(nodes[0]))                     # écarte les points de construction (centres d'arcs)
    keep = np.isin(np.asarray(tags)[order], used)
    order, pts = order[keep], pts[keep]
    index = {int(t): i for i, t in enumerate(np.asarray(tags)[order])}
    tris = np.array([[index[int(n)] for n in tri] for tri in np.asarray(nodes[0]).reshape(-1, 3)])
    arc_tags, _ = gmsh.model.mesh.getNodesForPhysicalGroup(1, TAG_ARC)
    return pts, tris, np.array([index[int(t)] for t in arc_tags])
