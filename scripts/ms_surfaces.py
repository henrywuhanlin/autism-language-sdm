"""Cortical-surface panels of Figures 2-5: panel A of Figures 2, 4 and 5, and Figure 3A.

Rendering (surface_renderer.py): the HCP S1200 32k fs_LR inflated surface, white gyri and light-grey sulci, one soft
light with a small specular highlight, Gouraud-shaded triangles, orthographic views on a common mm scale, each map shown
as 2 x 2 views (lateral above medial, left and right; Figure 3A adds the view from above). Projection: for every vertex,
ten points from the white to the pial surface; the vertex is shown where any point falls in a significant voxel
(nearest voxel of the thresholded map) and takes the mean |SDM-Z| of those points (trilinear), floored at the map's
weakest significant value; positive and negative effects are projected separately and shown as signed SDM-Z. A face is
painted when at least two of its vertices are shown.

Colours and maps are those of the slice figures (ms_figures.py, whose SURFACES this script reads): signed SDM-Z on
RdBu, red positive and blue negative, one symmetric range per map, the C1 and C2 maps of a figure on one range with one
colour bar under both. Each figure has three columns: autistic (C1), non-autistic (C2), autistic vs non-autistic.

Labels: each labelled region is shown in the one view in which most of its vertices are visible (for clusters above
2,000 voxels, the cluster's vertices within 10 mm of the labelled maximum), and a thin light-grey line runs from the
label band under that row of views to the peak: the visible vertex nearest the labelled maximum within the AAL3 region
that names it. Lines run straight down or, where labels are crowded, are broken into vertical and horizontal segments
(no oblique lines). Labels omit the hemisphere, which the L/R header gives. In Figure 3A the superior and middle frontal
labels go to the view from above, beside the tile. A region with no cortical vertex (subcortical or cerebellar
clusters) is not on the surface; the script prints which. Ventral views are not shown. Subcortical and cerebellar
clusters appear in the slices (Figure 2B, Supplementary Figures S1-S3).

Usage: python scripts/ms_surfaces.py
       -> figures/panels/Fig02A_surfaces, Fig03A_between_surfaces, Fig04A_modality, Fig05A_age (.png, .tiff)
"""
import io
import itertools
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import surface_renderer as SR  # noqa: E402
from ms_figures import (BIG, CBAR_CX_IN, CBAR_FS, CBAR_GAP_IN, CBAR_H_IN, CBAR_TICK, CBAR_TITLE,  # noqa: E402
                        CBAR_TITLE_DY, CBAR_W_IN, CMAP, LOCAL_MM, MAXIMA, OUT, SURFACES, label_at, load, save,
                        shared_range)
import matplotlib.pyplot as plt  # noqa: E402
import nibabel as nb  # noqa: E402
from matplotlib import cm  # noqa: E402
from scipy import ndimage  # noqa: E402

from config import EXTERNAL  # noqa: E402

TONE = (1.0, 0.86, 0.80)      # grey of the gyri, grey of the sulci, ambient light
FIGW, MARGIN, CELL_GAP, TILE_GAP = 7.0, 0.08 * 7.0, 0.15, 0.03
NCOL = 3
CELL_W = (FIGW - 2 * MARGIN - (NCOL - 1) * CELL_GAP) / NCOL
TILE_W = (CELL_W - TILE_GAP) / 2
RENDER_PX = int(round(TILE_W * 300 * 2))       # tiles rendered at twice the printed resolution, filtered by imshow
FS_TITLE, FS_SMALL, FS_LAB = 7.5, 7.5, 7.0
TITLE_COLOR = "#404040"
# heights (in): column titles, L/R header, label tier, space above and below the tiers, colour bar with its title, bottom
TITLE_H, SUBHDR_H, TIER_H, BAND_TOP, BAND_BOT, BAR_H, BOTTOM = 0.19, 0.14, 0.12, 0.05, 0.03, 0.30, 0.05
# Label tiers as each row needs them. fanout() is the fallback for a cell whose labels do not fit in five tiers: each
# line then turns at one of ROUTE_LEVELS just below the views and runs horizontally to its label.
ROUTE_LEVELS = (0.015, 0.037, 0.059)
LW_LEAD = 0.5
LEAD_COLOR = "#b0b0b0"        # light-grey lines and grey labels on the surfaces
LABEL_COLOR = "#7a7a7a"
LAB_GAP = 0.05
NONCORTICAL = {"CAU", "PUT", "PAL", "THA", "AMYG", "NAcc", "VTA", "SN", "RN", "LC", "DR", "MR"}
ROWS = (("lateral", (("left", "lateral"), ("right", "lateral"))), ("medial", (("left", "medial"), ("right", "medial"))))
# The view from above (Figure 3A, which takes the superior and middle frontal labels from the lateral view): looking
# down, anterior up, the left hemisphere on the left, the two hemispheres DORSAL_GAP mm apart; one tile centred in the
# cell, on the mm scale of the other views.
_DOWN, _ANT = np.array([0, 0, -1.]), np.array([0, 1., 0])
CAM = {**SR.CAM, ("left", "dorsal"): (_DOWN, _ANT), ("right", "dorsal"): (_DOWN, _ANT)}
DORSAL_GAP = 4.0
DORSAL_SHIFT = {"left": -DORSAL_GAP / 2, "right": DORSAL_GAP / 2}
ROWS_DORSAL = ROWS + (("dorsal", (("both", "dorsal"),)),)
DORSAL_LABELS = {"L SFG", "R SFG", "L MFG"}
# The dorsal view's labels sit beside the tile at the height of their peaks, with horizontal leaders: left-hemisphere
# labels on the left, right on the right, at least SIDE_SEP apart; the L/R names go under the tile. SIDE_SEP clears the
# 7-pt capitals (0.07 in), so the MFG and SFG labels (0.10 in apart) keep straight leaders.
SIDE_ROWS, SIDE_SEP, SIDE_GAP, SIDE_BAND = {"dorsal"}, 0.09, 0.05, 0.15


# ---------------------------------------------------------------- projection and rendering
def project(surf, img, hemi, floor):
    """Per-vertex value: mean of the in-cluster ribbon samples of `img` (|z| >= 0 inside, 0 outside)."""
    pts = surf.ribbon(hemi)
    inside = SR.sample(img, pts, 0) > 0
    z = SR.sample(img, pts, 1)
    n_in = inside.sum(1)
    zmean = (z * inside).sum(1) / np.maximum(n_in, 1)
    return np.where(n_in > 0, np.maximum(zmean, floor), 0.0)


def shade(surf, hemi, view, layers, dx=0.0):
    """Lighting and shading of one view, with one overlay per (texture, (lo, hi), colour map): the projected triangles,
    their vertex colours and depths (screen x shifted by dx mm). Lambert diffuse light plus a Blinn-Phong highlight per
    vertex; the base grey comes from curvature; an overlay face takes one colour from the mean of its shown vertices, so
    that cluster edges stay crisp, but keeps the per-vertex lighting."""
    c, f = surf.disp[hemi], surf.faces[hemi]
    fwd, up = CAM[(hemi, view)]
    right = np.cross(fwd, up)
    sx, sy, depth = c @ right + dx, c @ up, c @ fwd
    light = -fwd + 0.35 * up - 0.25 * right
    light /= np.linalg.norm(light)
    half = light - fwd
    half /= np.linalg.norm(half)
    gy, su, amb = TONE
    n = surf.vnorm[hemi]
    diffuse = np.clip(n @ light, 0, 1)
    spec = SR.SPECULAR * np.clip(n @ half, 0, 1) ** 28
    vshade = amb + (1 - amb) * diffuse
    w = 1 / (1 + np.exp(-surf.curv[hemi] / 0.06))
    vgrey = (gy - (gy - su) * w) * vshade + spec
    cols = np.repeat(vgrey[f][:, :, None], 3, axis=2)
    for tex, (lo, hi), cmap in layers:
        tv = tex[f]
        onv = tv != 0          # signed textures are negative where the effect is
        on = onv.mean(1) >= 0.5
        fv = (tv * onv).sum(1) / np.maximum(onv.sum(1), 1)
        fc = cmap(np.clip((fv - lo) / max(hi - lo, 1e-6), 0, 1))[:, :3]
        lit = ((1 - SR.OVERLAY_SHADE) + SR.OVERLAY_SHADE * vshade[f])[:, :, None] + 0.6 * spec[f][:, :, None]
        cols[on] = (fc[:, None, :] * lit)[on]
    cols = np.concatenate([np.clip(cols, 0, 1), np.ones(cols.shape[:2] + (1,))], axis=2)
    return np.stack([sx[f], sy[f]], axis=-1), cols, depth[f].mean(1)


def render(surf, hemi, view, layers):
    """One tile (hemi "both": the dorsal view of both hemispheres, layers then per hemisphere); triangles painted far
    to near."""
    if hemi == "both":
        parts = [shade(surf, h, view, layers[h], DORSAL_SHIFT[h]) for h in ("left", "right")]
        tris, cols, depth = (np.concatenate([p_[i] for p_ in parts]) for i in range(3))
        x0, x1, y0, y1 = dorsal_window(surf)
        px_w = int(round(RENDER_PX * (x1 - x0) / surf.win_size[0]))
    else:
        tris, cols, depth = shade(surf, hemi, view, layers)
        x0, x1, y0, y1 = surf.window(hemi, view)
        px_w = RENDER_PX
    order = np.argsort(-depth)
    tris = tris[order]
    px_h = int(round(px_w * (y1 - y0) / (x1 - x0)))
    fig = plt.figure(figsize=(px_w / 100, px_h / 100), dpi=100, facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_facecolor("white")
    ax.add_collection(SR.GouraudMesh(tris, cols[order]))
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal")
    ax.axis("off")
    buf = io.BytesIO()
    fig.savefig(buf, dpi=100, facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return np.array(Image.open(buf).convert("RGB"))


_VIS = {}
_AAL, _REG = {}, {}


def aal_region(an, hyp, xyz):
    """The AAL3 region that names a labelled maximum: the first (largest) entry of its AAL3 composition."""
    m = MAXIMA[(MAXIMA.analysis == an) & (MAXIMA["map"] == hyp) & (MAXIMA.x == xyz[0]) &
               (MAXIMA.y == xyz[1]) & (MAXIMA.z == xyz[2])]
    comp = str(m.iloc[0]["aal3"]) if len(m) else ""
    return comp.split(" ")[0] if comp and comp[0].isalpha() and "_" in comp.split(" ")[0] else None


def in_region(surf, h, region):
    """Vertices of the HCP-MMP1 parcels whose cortical ribbon lies mostly in the AAL3 region. Deciding by surface
    parcel keeps the two banks of a sulcus apart: the frontoparietal operculum and the superior temporal plane face
    each other across the lateral fissure and both reach superior temporal voxels in the volume."""
    if (h, region) not in _REG:
        if not _AAL:     # read here: importing the labelling modules would change the figure fonts
            d = EXTERNAL / "AAL3"
            img = nb.load(str(d / "AAL3v1_1mm.nii.gz"))
            val = {ln.split()[1]: int(ln.split()[0]) for ln in (d / "AAL3v1_1mm.nii.txt").read_text().splitlines()
                   if len(ln.split()) >= 2}
            _AAL.update(lab=np.asarray(img.dataobj).astype(int), inv=np.linalg.inv(img.affine), val=val)
            # HCP-MMP1 on the 32k fs_LR surface (CAB-NP release; cortical keys are the 360 Glasser parcels)
            cif = nb.load(str(EXTERNAL / "cab_np" / "source" /
                              "CortexSubcortex_ColeAnticevic_NetPartition_wSubcorGSR_parcels_LR.dlabel.nii"))
            data = np.asarray(cif.dataobj)[0].astype(int)
            for name, sl, bm in cif.header.get_axis(1).iter_structures():
                hh = {"CIFTI_STRUCTURE_CORTEX_LEFT": "left", "CIFTI_STRUCTURE_CORTEX_RIGHT": "right"}.get(name)
                if hh:
                    par = np.zeros(32492, int)
                    par[bm.vertex] = data[sl]
                    _AAL["parcel_" + hh] = par
        if "region_" + h not in _AAL:      # each parcel's majority AAL3 region over its vertices' ribbon points
            pts = surf.ribbon(h)
            ii = np.rint(nb.affines.apply_affine(_AAL["inv"], pts.reshape(-1, 3))).astype(int)
            ok = np.all((ii >= 0) & (ii < np.array(_AAL["lab"].shape)), axis=1)
            v = np.zeros(len(ii), int)
            v[ok] = _AAL["lab"][ii[ok, 0], ii[ok, 1], ii[ok, 2]]
            v = v.reshape(pts.shape[:2])
            par = _AAL["parcel_" + h]
            reg = np.zeros(len(par), int)
            for k in np.unique(par[par > 0]):
                vals = v[par == k].ravel()
                vals = vals[vals > 0]
                if len(vals):
                    reg[par == k] = np.bincount(vals).argmax()
            _AAL["region_" + h] = reg
        _REG[(h, region)] = _AAL["region_" + h] == _AAL["val"].get(region, -1)
    return _REG[(h, region)]


def dorsal_window(surf):
    """(x0, x1, y0, y1) in mm of the dorsal tile: both hemispheres, shifted apart, with the renderer's padding."""
    xs = [v for h in ("left", "right") for v in (surf.disp[h][:, 0].min() + DORSAL_SHIFT[h],
                                                  surf.disp[h][:, 0].max() + DORSAL_SHIFT[h])]
    ys = [v for h in ("left", "right") for v in (surf.disp[h][:, 1].min(), surf.disp[h][:, 1].max())]
    return min(xs) - SR.WIN_PAD, max(xs) + SR.WIN_PAD, min(ys) - SR.WIN_PAD, max(ys) + SR.WIN_PAD


def visible(surf, hemi, view, binmm=2.5, tol=3.0):
    """A z-buffer on a 2.5-mm screen grid: vertices not hidden behind another part of the surface in this view (screen
    x of the dorsal view shifted as in its tile)."""
    if (hemi, view) not in _VIS:
        c = surf.disp[hemi]
        fwd, up = CAM[(hemi, view)]
        right = np.cross(fwd, up)
        sx, sy, d = c @ right + (DORSAL_SHIFT[hemi] if view == "dorsal" else 0.0), c @ up, c @ fwd
        key = np.floor((sx - sx.min()) / binmm).astype(int) * 100000 + np.floor((sy - sy.min()) / binmm).astype(int)
        u, inv = np.unique(key, return_inverse=True)
        dmin = np.full(len(u), np.inf)
        np.minimum.at(dmin, inv, d)
        _VIS[(hemi, view)] = (d <= dmin[inv] + tol, sx, sy)
    return _VIS[(hemi, view)]


# ---------------------------------------------------------------- one panel
def panel(surf, title, an, hyp, labels, M=None, rows=ROWS):
    """The tiles of one map and its labels (name, view and peak in mm); M: the colour range (None: the map's own)."""
    aff, p, n = load(an, hyp)
    out = dict(title=title, M=None, labels=[])
    if not ((p > 0).any() or (n > 0).any()):      # no cluster: the bare surface
        out["tiles"] = {(h, v): render(surf, h, v, {"left": [], "right": []} if h == "both" else [])
                        for _, row in rows for h, v in row}
        return out
    rp = (float(p[p > 0].min()), float(p.max())) if (p > 0).any() else None
    rn = (float(n[n > 0].min()), float(n.max())) if (n > 0).any() else None
    img = lambda a: nb.Nifti1Image(np.where(a > 0, a, 0.0).astype(np.float32), aff)  # noqa: E731
    M = M or float(max(p.max(), n.max()))
    out["M"] = M
    tex = {h: [((project(surf, img(p), h, rp[0]) if rp else 0) - (project(surf, img(n), h, rn[0]) if rn else 0),
                (-M, M), CMAP)] for h in ("left", "right")}
    out["tiles"] = {(h, v): render(surf, h, v, tex if h == "both" else tex[h]) for _, row in rows for h, v in row}
    dorsal = any(v == "dorsal" for _, row in rows for _h, v in row)
    # labels: the region round each labelled maximum, in the view where most of it is visible; a small cluster carries
    # one label (its first listed maximum)
    seen = set()
    for xyz in labels:
        ijk = tuple(np.round(np.linalg.inv(aff) @ np.r_[xyz, 1])[:3].astype(int))
        sign = 1 if p[ijk] != 0 else -1
        lab, _ = ndimage.label((p if sign > 0 else n) != 0, structure=np.ones((3, 3, 3)))
        k = lab[ijk]
        big = (lab == k).sum() > BIG
        if not big and (sign, k) in seen:
            continue
        seen.add((sign, k))
        name = label_at(an, hyp, xyz)
        views = ("dorsal",) if dorsal and name in DORSAL_LABELS else ("lateral", "medial")
        best = None
        for h in (("left",) if xyz[0] < 0 else ("right",) if xyz[0] > 0 else ("left", "right")):
            pts = surf.ribbon(h)
            ii = np.rint(nb.affines.apply_affine(np.linalg.inv(aff), pts.reshape(-1, 3))).astype(int)
            ok = np.all((ii >= 0) & (ii < np.array(lab.shape)), axis=1)
            v = np.zeros(len(ii), int)
            v[ok] = lab[ii[ok, 0], ii[ok, 1], ii[ok, 2]]
            member = (v.reshape(pts.shape[:2]) == k).any(1)
            if big:
                mid = (surf.white[h] + surf.pial[h]) / 2
                member &= np.linalg.norm(mid - np.array(xyz), axis=1) <= LOCAL_MM
            for view in views:
                vis, sx, sy = visible(surf, h, view)
                m = member & vis
                if m.sum() and (best is None or m.sum() > best[0]):
                    # the line ends at the visible vertex nearest the maximum within the region that names it
                    region = aal_region(an, hyp, xyz)
                    cand = m & in_region(surf, h, region) if region else m
                    if not cand.any():
                        cand = m
                    mid = (surf.white[h] + surf.pial[h]) / 2
                    j = np.argmin(np.linalg.norm(mid[cand] - np.array(xyz), axis=1))
                    best = (int(m.sum()), h, view, (sx[cand][j], sy[cand][j]))
        if name.split()[-1].split(" ")[0] in NONCORTICAL or any(t in name for t in ("CB ", "vermis")):
            print(f"  {title}: {name} {xyz} is subcortical or cerebellar; not on the surface")
            continue
        if best is None:
            print(f"  {title}: {name} {xyz} has no visible cortical vertex; not on the surface")
            continue
        _, h, view, (cx, cy) = best
        nm = name[2:] if name[:2] in ("L ", "R ") else name
        out["labels"].append(dict(name=nm, hemi=h, view=view, cx=cx, cy=cy))
    return out


# ---------------------------------------------------------------- figure
LEAD_CLEAR, MIN_SEP = 0.02, 0.065
# A line that would need a tiny sideways step stays straight, as long as it keeps HARD_SEP from its neighbour; a step
# that is needed is at least JOG_MIN wide.
JOG_SKIP, HARD_SEP, JOG_MIN = 0.025, 0.025, 0.05
# A peak lying right above another labelled peak of the same view (within NEAR_X across, more than BELOW_MIN higher)
# takes a short horizontal step at its own height into the nearest column that keeps MIN_SEP from every lower peak
# and line, then drops straight down, so that no line passes another peak.
NEAR_X, BELOW_MIN, STEP_MAX = 0.05, 0.08, 0.30
ANCH = (("c", 0.0), ("l3", 0.5), ("r3", 0.5), ("l", 1.0), ("r", 1.0))


def place(items, lo, hi, maxT=5, quiet=False):
    """Exhaustive search: the fewest tiers, then the fewest off-centre labels. A label may sit centred on its leader,
    a third of the way in, or near either end; no two labels of a tier touch, and no leader runs through a label of a
    higher tier. Returns (tiers, [(item, tier, x0)])."""
    items = sorted(items, key=lambda d: d["lx"])
    n = len(items)
    if n == 0:
        return 0, []

    def ext(d, a):
        w, x = d["w"], d["lx"]
        off = {"c": w / 2, "l3": w / 3, "r3": 2 * w / 3, "l": 0.03, "r": w - 0.03}[a]
        return x - off, x - off + w

    for T_ in range(1, maxT + 1):
        best = [None, np.inf]

        def dfs(i, placed, cost):
            if cost >= best[1]:
                return
            if i == n:
                best[0], best[1] = list(placed), cost
                return
            d = items[i]
            for t in range(T_):
                for a, ca in ANCH:
                    x0, x1 = ext(d, a)
                    if x0 < lo or x1 > hi:
                        continue
                    ok = True
                    for e, te, y0, y1 in placed:
                        if te == t and x0 < y1 + LAB_GAP and y0 < x1 + LAB_GAP:
                            ok = False
                            break
                        if te < t and y0 - LEAD_CLEAR < d["lx"] < y1 + LEAD_CLEAR:
                            ok = False
                            break
                        if te > t and x0 - LEAD_CLEAR < e["lx"] < x1 + LEAD_CLEAR:
                            ok = False
                            break
                    if ok:
                        placed.append((d, t, x0, x1))
                        dfs(i + 1, placed, cost + ca + 0.3 * t)
                        placed.pop()
        dfs(0, [], 0.0)
        if best[0] is not None:
            return T_, [(d, t, x0) for d, t, x0, _ in best[0]]
    if not quiet:
        print(f"  PROBLEM: labels {[d['name'] for d in items]} could not be placed in {maxT} tiers")
    return 0, []


def solve_1d(desired, widths, lo, hi, gap):
    """Left edges for labels kept in order, as near their desired centres as the gaps allow (blocks of touching
    labels centred on the mean of their desired centres, clamped to [lo, hi]); None if they cannot fit."""
    blocks = [[i] for i in range(len(desired))]

    def layout(b):
        total = sum(widths[i] for i in b) + gap * (len(b) - 1)
        start = min(max(np.mean([desired[i] for i in b]) - total / 2, lo), hi - total)
        xs, x = [], start
        for i in b:
            xs.append(x)
            x += widths[i] + gap
        return start, start + total, xs

    merged = True
    while merged:
        merged = False
        for k in range(len(blocks) - 1):
            if layout(blocks[k])[1] + gap > layout(blocks[k + 1])[0]:
                blocks[k] += blocks.pop(k + 1)
                merged = True
                break
    out = [None] * len(desired)
    for b in blocks:
        s0, s1, xs = layout(b)
        if s1 - s0 > hi - lo + 1e-9:
            return None
        for i, x in zip(b, xs):
            out[i] = x
    return out


def fanout(items, lo, hi, ntiers):
    """Labels spread sideways when they do not fit on their own lines: for every assignment of tiers, labels keep
    the order of their lines within a tier; a line turns at one of ROUTE_LEVELS and runs horizontally to its label,
    with levels chosen so that no horizontal run crosses another line. Fewest crossings, then the shortest
    horizontal runs. Returns [(item, tier, x0)] and sets item["attach"] and item["level"]."""
    items = sorted(items, key=lambda d: d["lx"])
    n = len(items)
    best = None
    for ts in itertools.product(range(ntiers), repeat=n):
        x0 = [None] * n
        ok = True
        for t in range(ntiers):
            idx = [i for i in range(n) if ts[i] == t]
            pos = solve_1d([items[i]["lx"] for i in idx], [items[i]["w"] for i in idx], lo, hi, LAB_GAP)
            if pos is None:
                ok = False
                break
            for i, x in zip(idx, pos):
                x0[i] = x
        if not ok:
            continue
        att = []
        for i, d in enumerate(items):
            a = min(max(d["lx"], x0[i] + 0.02), x0[i] + d["w"] - 0.02)
            if 0 < abs(a - d["lx"]) < JOG_MIN:          # no tiny runs: reach at least JOG_MIN into the label
                a = d["lx"] + np.sign(a - d["lx"]) * min(JOG_MIN, d["w"] - 0.02)
                a = min(max(a, x0[i] + 0.01), x0[i] + d["w"] - 0.01)
            att.append(a)
        bad = 0
        for i in range(n):                 # a lower-tier line may not run through an upper-tier label
            for j in range(n):
                if ts[j] < ts[i] and x0[j] - LEAD_CLEAR < att[i] < x0[j] + items[j]["w"] + LEAD_CLEAR:
                    bad += 1
        runs = [i for i in range(n) if abs(att[i] - items[i]["lx"]) > 1e-6]
        best_lv, best_bad = None, None
        for lv in itertools.product(range(len(ROUTE_LEVELS)), repeat=len(runs)):
            L = dict(zip(runs, lv))
            k = 0
            for i in runs:
                a0, a1 = sorted((items[i]["lx"], att[i]))
                for j in range(n):
                    if j == i:
                        continue
                    if a0 < items[j]["lx"] < a1:          # j's line above its turn (or all of it) crosses i's run
                        if j not in L or L[i] <= L[j]:
                            k += 1
                    if j in L and a0 < att[j] < a1 and L[i] >= L[j]:   # j's line below its turn
                        k += 1
            if best_bad is None or k < best_bad:
                best_lv, best_bad = L, k
            if k == 0:
                break
        cost = 100 * (bad + best_bad) + sum(abs(att[i] - items[i]["lx"]) for i in range(n)) + 0.2 * sum(ts)
        if best is None or cost < best[0]:
            best = (cost, ts, x0, att, best_lv, bad + best_bad)
    if best is None:
        print(f"  PROBLEM: labels {[d['name'] for d in items]} do not fit in {ntiers} tiers even spread out")
        return []
    _, ts, x0, att, L, nbad = best
    if nbad:
        print(f"  PROBLEM: spread labels {[d['name'] for d in items]} leave {nbad} crossing(s)")
    for i, d in enumerate(items):
        d["attach"], d["level"] = att[i], L.get(i)
    return [(d, ts[i], x0[i]) for i, d in enumerate(items)]


def side_labels(ov, items, x_left, x_right, y0):
    """Labels beside a tile at the height of their peaks (y0: the tile's bottom, in inches), each with a horizontal
    leader; a label moved to keep SIDE_SEP from its neighbour is reached by a vertical step just outside the tile."""
    for side in ("left", "right"):
        its = sorted([d for d in items if d["hemi"] == side], key=lambda d: d["cy"])
        ys = [d["cy"] for d in its]
        for _ in range(50):
            for i in range(len(ys) - 1):
                if ys[i + 1] - ys[i] < SIDE_SEP:
                    mid = (ys[i] + ys[i + 1]) / 2
                    ys[i], ys[i + 1] = mid - SIDE_SEP / 2, mid + SIDE_SEP / 2
        sgn = -1 if side == "left" else 1
        edge = x_left if side == "left" else x_right
        for d, yl in zip(its, ys):
            cx, cy, ylab = d["cx"], y0 + d["cy"], y0 + yl
            xe, xk = edge + sgn * (SIDE_GAP - 0.015), edge + sgn * 0.015
            xs, ys_ = ([cx, xe], [cy, cy]) if abs(ylab - cy) < 1e-6 else ([cx, xk, xk, xe], [cy, cy, ylab, ylab])
            ov.plot(xs, ys_, color=LEAD_COLOR, lw=LW_LEAD, zorder=11, solid_capstyle="round", solid_joinstyle="miter")
            ov.text(edge + sgn * SIDE_GAP, ylab, d["name"], fontsize=FS_LAB, ha="right" if side == "left" else "left",
                    va="center", zorder=12, color=LABEL_COLOR)


def compose(name, panels, surf, rows=ROWS):
    tile_h = TILE_W * surf.aspect
    ncol = len(panels)          # cells centred on the page
    start = (FIGW - (ncol * CELL_W + (ncol - 1) * CELL_GAP)) / 2
    cell_x = [start + ci * (CELL_W + CELL_GAP) for ci in range(ncol)]
    if ncol == 3:   # the slice figures centre their colour bar here (ms_figures.py)
        assert abs(cell_x[2] + CELL_W / 2 - CBAR_CX_IN) < 1e-9

    def tiles_of(rowname, views, ci):
        """(hemi, view, x, width, height, window) of each tile of a row in cell ci, in inches and mm."""
        if rowname == "dorsal":
            win = dorsal_window(surf)
            tw = TILE_W * (win[1] - win[0]) / surf.win_size[0]
            return [("both", "dorsal", cell_x[ci] + (CELL_W - tw) / 2, tw, tw * (win[3] - win[2]) / (win[1] - win[0]),
                     win)]
        return [(h, v, cell_x[ci] + k * (TILE_W + TILE_GAP), TILE_W, tile_h, surf.window(h, v))
                for k, (h, v) in enumerate(views)]

    row_h = {rowname: max(t[4] for t in tiles_of(rowname, views, 0)) for rowname, views in rows}
    meas = plt.figure(figsize=(FIGW, 2), dpi=300)
    width = lambda t: meas.text(0, 0, t, fontsize=FS_LAB).get_window_extent(meas.canvas.get_renderer()).width / 300  # noqa: E731
    # peaks, leaders and label tiers per (row, cell), in inches; y relative to the bottom of the row's tiles
    plan, tiers = {}, {}
    for rowname, views in rows:
        for ci, pn in enumerate(panels):
            items = []
            for h, v, tx, tw, th, (x0, x1, y0, y1) in tiles_of(rowname, views, ci):
                for c in pn["labels"]:
                    if c["view"] != v or (h != "both" and c["hemi"] != h):
                        continue
                    cx = tx + (c["cx"] - x0) / (x1 - x0) * tw
                    cy = (c["cy"] - y0) / (y1 - y0) * th
                    items.append(dict(name=c["name"], cx=cx, cy=cy, lx=cx, w=width(c["name"]), view=(h, v), exit=False,
                                      hemi=c["hemi"]))
                here = sorted([d for d in items if d["view"] == (h, v)], key=lambda d: d["cy"])   # lowest first
                for j, d in enumerate(here):
                    d["col"] = d["cx"]
                    lower = [o for o in here[:j] if o["cy"] < d["cy"] - BELOW_MIN]
                    if not any(abs(o["cx"] - d["cx"]) < NEAR_X or abs(o["col"] - d["cx"]) < HARD_SEP for o in lower):
                        continue
                    for s_ in sorted(np.r_[np.arange(JOG_MIN, STEP_MAX, 0.005), -np.arange(JOG_MIN, STEP_MAX, 0.005)],
                                     key=abs):
                        xe = d["cx"] + s_
                        if not tx <= xe <= tx + tw:
                            continue
                        if any(abs(o["cx"] - xe) < MIN_SEP or abs(o["col"] - xe) < MIN_SEP for o in lower):
                            continue
                        if any(o is not d and min(d["cx"], xe) <= o["cx"] <= max(d["cx"], xe)
                               and abs(o["cy"] - d["cy"]) < 0.04 for o in here):
                            continue
                        d["col"] = d["lx"] = xe
                        d["exit"] = True
                        break
            if rowname in SIDE_ROWS:                    # labels beside the tile (side_labels), no tiers
                plan[(rowname, ci)] = (items, "side")
                tiers[rowname] = 0
                continue
            items.sort(key=lambda d: d["lx"])
            for a_, b_ in zip(items, items[1:]):       # two drops in one cell keep MIN_SEP apart
                gap = b_["lx"] - a_["lx"]
                if gap >= MIN_SEP:
                    continue
                need = a_["lx"] + MIN_SEP - b_["lx"]
                if need < JOG_SKIP and gap >= HARD_SEP:
                    continue                            # straight, slightly closer than MIN_SEP
                b_["lx"] = b_["lx"] + max(need, JOG_MIN)
            T_, placed = place(items, cell_x[ci], cell_x[ci] + CELL_W, quiet=True)
            if items and not T_:     # fallback: spread labels may use half of the gap beside the cell, or the margin
                lo = cell_x[ci] - CELL_GAP / 2
                hi = cell_x[ci] + CELL_W + (CELL_GAP / 2 if ci < ncol - 1 else MARGIN - 0.10)
                placed = fanout(items, lo, hi, 2)
                T_ = 2
            plan[(rowname, ci)] = (items, placed)
            tiers[rowname] = max(tiers.get(rowname, 1), T_)
    plt.close(meas)
    if not any(pn["labels"] for pn in panels):     # a figure without labels keeps no label tiers
        tiers = {r: 0 for r in tiers}
    band = {r: SIDE_BAND if r in SIDE_ROWS else BAND_TOP + tiers[r] * TIER_H + BAND_BOT for r in tiers}
    nbars = 1 if any(pn["M"] is not None for pn in panels) else 0
    FIGH = TITLE_H + SUBHDR_H + sum(row_h[r] + band[r] for r, _ in rows) + nbars * BAR_H + BOTTOM
    fig = plt.figure(figsize=(FIGW, FIGH), facecolor="white")
    X = lambda i: i / FIGW  # noqa: E731
    Y = lambda i: i / FIGH  # noqa: E731
    ov = fig.add_axes([0, 0, 1, 1])
    ov.set_xlim(0, FIGW)
    ov.set_ylim(0, FIGH)
    ov.axis("off")
    ov.set_zorder(10)
    ov.patch.set_alpha(0)
    grey = "#555555"
    y = FIGH
    for ci, pn in enumerate(panels):    # column headings without panel letters, centred
        head = pn["title"].split(": ", 1)[-1]
        ov.text(cell_x[ci] + CELL_W / 2, y - TITLE_H + 0.05, head, fontsize=FS_TITLE, fontweight="bold", ha="center",
                va="bottom", color=TITLE_COLOR)
    y -= TITLE_H
    for ci in range(ncol):
        for k, lab in enumerate(("L", "R")):
            ov.text(cell_x[ci] + k * (TILE_W + TILE_GAP) + TILE_W / 2, y - SUBHDR_H + 0.03, lab, color=grey,
                    fontsize=FS_SMALL, ha="center", va="bottom")
    y -= SUBHDR_H
    for rowname, views in rows:
        y -= row_h[rowname]
        ov.text(cell_x[0] - 0.10, y + row_h[rowname] / 2, rowname, color=grey, fontsize=FS_SMALL, rotation=90,
                ha="center", va="center")
        for ci, pn in enumerate(panels):
            for h, v, tx, tw, th, _w in tiles_of(rowname, views, ci):
                ax = fig.add_axes([X(tx), Y(y), X(tw), Y(th)])
                ax.imshow(pn["tiles"][(h, v)], interpolation="antialiased")
                ax.axis("off")
                if h == "both":     # the hemispheres of the view from above, named under the tile
                    for lab, hh in (("L", "left"), ("R", "right")):
                        mm = (surf.disp[hh][:, 0].min() + surf.disp[hh][:, 0].max()) / 2 + DORSAL_SHIFT[hh]
                        ov.text(tx + (mm - _w[0]) / (_w[1] - _w[0]) * tw, y - 0.07, lab, color=grey,
                                fontsize=FS_SMALL, ha="center", va="center")
            items, placed = plan[(rowname, ci)]
            if placed == "side":
                (_h, _v, tx, tw, th, _w), = tiles_of(rowname, views, ci)
                side_labels(ov, items, tx, tx + tw, y)
                continue
            for d, t, x0 in placed:
                cx, cy = d["cx"], y + d["cy"]
                ylab = y - BAND_TOP - (t + 0.5) * TIER_H
                if d.get("level") is not None:  # spread label: down, along at its routing level, down
                    col, yk = d["lx"], y - ROUTE_LEVELS[d["level"]]
                    xs = ([cx, col] if d["exit"] else [cx]) + [col, d["attach"], d["attach"]]
                    ys = ([cy, cy] if d["exit"] else [cy]) + [yk, yk, ylab + 0.05]
                elif d.get("attach") is not None and d["exit"]:
                    xs, ys = [cx, d["lx"], d["lx"]], [cy, cy, ylab + 0.05]
                elif d["exit"]:                 # above another peak: a step at the peak's height, then down
                    col, yk = d["col"], y - BAND_TOP / 2
                    xs, ys = [cx, col, col, d["lx"], d["lx"]], [cy, cy, yk, yk, ylab + 0.05]
                elif abs(d["lx"] - cx) > 1e-6:  # crowded: down from the peak, sideways below the views, down
                    yk = y - BAND_TOP / 2
                    xs, ys = [cx, cx, d["lx"], d["lx"]], [cy, yk, yk, ylab + 0.05]
                else:                           # straight down
                    xs, ys = [cx, cx], [cy, ylab + 0.05]
                ov.plot(xs, ys, color=LEAD_COLOR, lw=LW_LEAD, zorder=11, solid_capstyle="round",
                        solid_joinstyle="miter")
                ov.text(x0, ylab, d["name"], fontsize=FS_LAB, ha="left", va="center", zorder=12, color=LABEL_COLOR)
        y -= band[rowname]
    # colour bars: -M to +M, white at 0, one under C1 and C2 together when they share the range; the captions say what
    # the colours mean
    shared = (len(panels) >= 2 and panels[0]["M"] is not None and panels[1]["M"] is not None
              and panels[0]["M"] == panels[1]["M"])
    for ci, pn in enumerate(panels):
        if shared and ci == 1:
            continue
        if pn["M"] is None:
            ov.text(cell_x[ci] + CELL_W / 2, y - 0.08, "No significant cluster", color=grey, fontsize=FS_SMALL,
                    style="italic", ha="center", va="center")
            continue
        M = pn["M"]
        mid = (cell_x[0] + cell_x[1] + CELL_W) / 2 if (shared and ci == 0) else cell_x[ci] + CELL_W / 2
        bw, bx = CBAR_W_IN, mid - CBAR_W_IN / 2
        cax = fig.add_axes([X(bx), Y(y - 0.08 - CBAR_H_IN / 2), X(bw), Y(CBAR_H_IN)])
        cb = fig.colorbar(cm.ScalarMappable(cmap=CMAP, norm=plt.Normalize(-M, M)), cax=cax, orientation="horizontal")
        cb.outline.set_edgecolor("black")
        cb.outline.set_linewidth(0.5)
        cb.set_ticks([0])
        cb.set_ticklabels([])
        cb.ax.tick_params(length=CBAR_TICK[0], width=CBAR_TICK[1])
        ov.text(bx - CBAR_GAP_IN, y - 0.08, f"−{M:.2f}", fontsize=CBAR_FS, ha="right", va="center")
        ov.text(bx + bw + CBAR_GAP_IN, y - 0.08, f"{M:.2f}", fontsize=CBAR_FS, ha="left", va="center")
        ov.text(bx + bw / 2, y - 0.08 - CBAR_H_IN / 2 - CBAR_TITLE_DY, CBAR_TITLE, fontsize=CBAR_FS, ha="center",
                va="top")
    save(fig, OUT / name)
    plt.close(fig)
    print(f"wrote {name}.png/.tiff ({FIGW:.2f} x {FIGH:.2f} in; label tiers {tiers})")


def main():
    surf = SR.Surf()
    # panel A of Figures 2 (no labels; Figure 2B carries them), 4 and 5
    for name, key, with_labels in (("Fig02A_surfaces", "intercept", False), ("Fig04A_modality", "modality", True),
                                   ("Fig05A_age", "age", True)):
        spec = SURFACES[key]
        print(name)
        Mw = shared_range(spec)       # C1 and C2 on one colour range
        panels = [panel(surf, t, an, hyp, labels if with_labels else [], M=Mw if an in ("C1", "C2") else None)
                  for t, an, hyp, labels in spec]
        compose(f"panels/{name}", panels, surf)
    # Figure 3A: the between-group intercept map with its labels, and the view from above
    print("Fig03A_between_surfaces")
    t, an, hyp, labels = SURFACES["intercept"][2]
    compose("panels/Fig03A_between_surfaces", [panel(surf, t, an, hyp, labels, rows=ROWS_DORSAL)], surf,
            rows=ROWS_DORSAL)


if __name__ == "__main__":
    main()
