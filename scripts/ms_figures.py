"""Axial-slice figures (Supplementary Figures S1-S3 and S5, panel B of Figure 2) and the panel specifications of the
surface figures (SURFACES, read by ms_surfaces.py).

Maps: SDM-PSI's thresholded maps of the linear model (TFCE FWE p < .05, at least 10 voxels); the `_neg` map holds
|SDM-Z| of the negative effects, and the figures show the signed map. Level maps (Supplementary Figure S5): voxels with
uncorrected p < .001 in clusters of at least 10 voxels (descriptive).

Colours: matplotlib's RdBu (dark blue - white - dark red) on signed SDM-Z, with a symmetric range per panel (white at
0). Red is positive: activation for language in the within-group maps (C1 autistic, C2 non-autistic), autistic >
non-autistic in the between-group maps, higher for spoken than written language in the modality maps, rising with age
in the age maps; blue is negative. The C1 and C2 maps of one figure share one range, the larger of the two, and so do
the four level maps. One colour bar per panel, from -M to +M with a tick at 0, titled SDM-Z; its size is that of the
surface figures' bars (ms_surfaces.py), and it is centred under their third column.

Rendering: the MNI152 1-mm template (nilearn) as underlay, sharpened by unsharp masking and remapped so that its
intensity percentiles inside the brain mask follow a fixed curve (REF_CURVE); tiles rendered over black by nilearn and
composited onto white through the brain silhouette; one crop for all tiles of all figures; 7.00-in width, each slice
row inset 8% from either edge, the slice position above each slice (Figure 2B: in the caption), 300 dpi PNG and LZW
TIFF.

Labels: the abbreviations of results/paper/maxima.csv (ms_labels.py) at the listed coordinate, which must be a local
maximum of the map, so a label cannot drift from the tables. Labels sit under the slice row in two tiers, each with a
thin dark-grey line to the labelled maximum on its slice (the cluster voxel nearest to it in the plane). The
within-group intercept clusters span much of the perisylvian cortex, so in clusters above BIG voxels the labels mark
the main local maxima. For a small cluster whose straight drop would cross other map voxels, the line leaves the peak
sideways and runs down outside the brain.

Usage: python scripts/ms_figures.py
       -> figures/FigS1_main_slices, FigS2_modality_slices, FigS3_age_slices, FigS5_between_levels_slices and
          figures/panels/Fig02B_between_slices (.png, .tiff)
"""
import io
import itertools
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import nibabel as nb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import cm  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from nilearn import datasets, plotting  # noqa: E402
from nilearn.image import resample_to_img  # noqa: E402
from PIL import Image  # noqa: E402
from scipy import ndimage  # noqa: E402
from scipy.ndimage import gaussian_filter  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import FIGS as OUT, LEVEL_RUN, PAPER, RUN  # noqa: E402

THR = "z_tfceCorrected_p_0.05000_10"
DPI = 300
CMAP = plt.get_cmap("RdBu_r")
FLAT_WHITE = LinearSegmentedColormap.from_list("flat_white", ["#FFFFFF", "#FFFFFF"])
# threshold of the level maps, as in sdm_level_maps.py (not imported: its plot settings would change these figures'
# fonts)
LEVEL_P, LEVEL_K = 0.001, 10

# ---------------------------------------------------------------- figure specifications
# panel: (title, analysis, hypothesis, slices (z, mm), [(labelled maximum = a local maximum in maxima.csv, its slice)],
#         colour bar under the row); analysis "levels/between": the level fits of the between-group meta-analysis.
# One row of six slices per panel, chosen so that every labelled cluster keeps a slice. Supplementary Figure S1 shows
# the within-group maps; the between-group intercept map is Figure 2B.
_C12_INT = [-12, -2, 8, 18, 30, 50]
_C12_MOD = [-32, -12, -4, 4, 14, 52]
_C12_AGE = [-38, -30, -22, -14, -6, 2]
_LEV = [-18, -10, -2, 8, 16, 44]  # z = 8 shows the small pediatric cluster in left mid STG
SLICES = {
    "FigS1_main_slices": [
        ("A: Autistic", "C1", "intercept", _C12_INT,
         [((-62, -30, 0), -2), ((52, -28, 10), 8), ((-50, 22, 22), 18), ((34, -58, 50), 50), ((-8, 14, 58), 50)],
         True),
        ("B: Non-autistic", "C2", "intercept", _C12_INT,
         [((48, 8, -12), -12), ((60, -16, -10), -12), ((-60, -40, -2), -2), ((48, -24, 16), 18), ((-54, 18, 18), 18),
          ((-6, 58, 22), 30), ((2, 4, 64), 50)], True),
    ],
    "FigS2_modality_slices": [
        ("A: Autistic", "C1", "modality", _C12_MOD,
         [((-38, 14, -32), -32), ((46, -12, 14), 14), ((-42, -32, 12), 14)], True),
        ("B: Non-autistic", "C2", "modality", _C12_MOD,
         [((60, -12, -12), -12), ((-64, -18, 0), -4), ((6, 24, 52), 52)], True),
        ("C: Autistic vs non-autistic", "between", "modality", [-4, 2, 8, 14, 24, 30],
         [((-50, -8, 2), 2), ((-2, -40, 24), 24)], True),
    ],
    "FigS3_age_slices": [
        ("A: Autistic", "C1", "age", _C12_AGE,
         [((-30, -52, -30), -30), ((-38, 16, -32), -30), ((62, 0, -14), -14), ((-30, 24, 2), 2)], True),
        ("B: Non-autistic", "C2", "age", _C12_AGE, [((14, -66, -38), -38)], True),
        ("C: Autistic vs non-autistic", "between", "age", [-10, -4, 0, 6, 34, 40],
         [((58, -8, 0), 0), ((14, -78, 40), 40)], True),
    ],
    # the between-group level maps (marginal means), without labels
    "FigS5_between_levels_slices": [
        ("A: Spoken language", "levels/between", "spoken", _LEV, [], True),
        ("B: Written language", "levels/between", "written", _LEV, [], True),
        ("C: Pediatric samples (12.8 years)", "levels/between", "pediatric", _LEV, [], True),
        ("D: Adult samples (26.9 years)", "levels/between", "adult", _LEV, [], True),
    ],
    # Figure 2B: the between-group intercept map on two rows of six slices, with one colour bar under the second row.
    # No title: ms_composite_figures.py adds the panel letters.
    "panels/Fig02B_between_slices": [
        ("", "between", "intercept", [-22, -10, -2, 4, 8, 14],
         [((42, 10, -20), -22), ((60, -42, -10), -10), ((-50, -34, 0), -2), ((-50, 30, 4), 4), ((-14, 12, 6), 8),
          ((10, 12, 8), 8), ((-58, -16, 12), 14)], False),
        ("", "between", "intercept", [20, 28, 36, 44, 52, 60],
         [((30, 50, 20), 20), ((-44, 26, 42), 44), ((16, -74, 44), 44), ((-22, 6, 54), 52), ((-4, 6, 60), 60)],
         True),
    ],
}
# Surface panels (ms_surfaces.py): (title, analysis, hypothesis, labelled maxima). Labels: one local maximum per
# cluster, and further local maxima in the large between-group intercept cluster. Panel A of Figure 2 carries no labels
# (Figure 2B does); the between-group intercept labels are drawn on the surfaces of Figure 3A.
SURFACES = {
    "intercept": [
        ("A: Autistic", "C1", "intercept", []),
        ("B: Non-autistic", "C2", "intercept", []),
        ("C: Autistic vs non-autistic", "between", "intercept",
         [(42, 10, -20), (60, -42, -10), (-50, -34, 0), (-50, 30, 4), (-58, -16, 12), (-14, 12, 6), (10, 12, 8),
          (30, 50, 20), (-44, 26, 42), (16, -74, 44), (-22, 6, 54), (-4, 6, 60)]),
    ],
    "modality": [
        ("A: Autistic", "C1", "modality", [(46, -12, 14), (-42, -32, 12), (-38, 14, -32)]),
        ("B: Non-autistic", "C2", "modality", [(60, -12, -12), (-64, -18, 0), (6, 24, 52)]),
        ("C: Autistic vs non-autistic", "between", "modality", [(-50, -8, 2), (-2, -40, 24)]),
    ],
    "age": [
        ("A: Autistic", "C1", "age", [(-30, -52, -30), (-38, 16, -32), (62, 0, -14), (-30, 24, 2)]),
        ("B: Non-autistic", "C2", "age", [(14, -66, -38)]),
        ("C: Autistic vs non-autistic", "between", "age", [(58, -8, 0), (14, -78, 40)]),
    ],
}
BIG = 2000          # clusters above this many voxels are labelled at local maxima
LOCAL_MM = 10.0     # the part of a big cluster round a local maximum that the label refers to

# ---------------------------------------------------------------- underlay
REF_CURVE = np.array([40.3, 40.3, 54.4, 66.8, 75.4, 82.3, 88.8, 93.0, 97.2, 101.4, 103.3, 107.6, 111.5, 115.4, 117.0,
                      121.0, 123.6, 126.2, 128.9, 131.5, 132.8, 136.5, 137.8, 140.1, 142.5, 143.8, 145.4, 148.0, 149.6,
                      151.1, 153.8, 155.3, 155.3, 156.8, 158.5, 160.0, 161.6, 161.6, 163.3, 164.8, 167.5, 167.5, 168.0,
                      170.5, 171.2, 171.2, 171.7, 172.3, 174.8, 176.5, 176.5, 177.9, 178.2, 180.7, 181.0, 182.4, 184.8,
                      186.2, 187.7, 190.0, 191.5, 192.8, 195.3, 197.7, 199.1, 200.5, 204.4, 205.7, 208.2, 209.5, 212.4,
                      214.8, 216.2, 218.0, 220.4, 220.8, 222.4, 225.6, 227.3, 227.9, 229.6, 231.2, 231.7, 234.4, 235.1,
                      236.7, 237.2, 238.3, 238.9, 241.6, 242.2, 242.2, 243.9, 246.5, 248.1, 250.8, 250.9, 252.1, 253.3,
                      253.8, 255.0])


def underlay():
    """The MNI152 template, sharpened and remapped to REF_CURVE (percentiles 0-100 inside the brain mask), and its
    brain silhouette."""
    bg = datasets.load_mni152_template(resolution=1)
    mk = datasets.load_mni152_brain_mask(resolution=1)
    m = resample_to_img(mk, bg, interpolation="nearest", force_resample=True, copy_header=True).get_fdata() > 0
    raw = np.asarray(bg.get_fdata()).astype(float)
    d = raw + 0.6 * (raw - gaussian_filter(raw, 1.5))
    src = np.percentile(d[m], np.arange(0, 101))
    d2 = np.interp(d, src, REF_CURVE, left=0, right=255)
    d2[~m] = 0
    return nb.Nifti1Image(d2, bg.affine), nb.Nifti1Image(np.where(d2 > 0, 255.0, 0.0), bg.affine)


BG, SIL = (underlay() if __name__ == "__main__" else (None, None))


def render(img, rng, cmap, z, bg=BG):
    """One axial tile over black with the overlay `img` on the colour range rng = (lo, hi), and the mm -> pixel mapping
    of its slicer axes."""
    lo, hi = rng
    f = plt.figure(figsize=(3, 3), dpi=DPI, facecolor="black")
    ax = f.add_axes([0, 0, 1, 1])
    ax.set_facecolor("black")
    d = plotting.plot_stat_map(img, bg_img=bg, display_mode="z", cut_coords=[z], axes=ax,
                               threshold=1e-3 if lo < 0 else lo - 1e-3,
                               vmin=lo, vmax=max(hi, lo + 1e-3), cmap=cmap, colorbar=False, black_bg=True,
                               annotate=False, draw_cross=False, symmetric_cbar=False, dim=0)
    f.canvas.draw()
    sax = list(d.axes.values())[0].ax
    bb = sax.get_window_extent()
    (x0, x1), (y0, y1) = sax.get_xlim(), sax.get_ylim()
    H = f.get_size_inches()[1] * DPI
    mp = (bb.width / (x1 - x0), bb.x0 - x0 * bb.width / (x1 - x0),
          -bb.height / (y1 - y0), H - bb.y0 + y0 * bb.height / (y1 - y0))   # px = a*x + b ; py = c*y + e
    buf = io.BytesIO()
    f.savefig(buf, dpi=DPI, facecolor="black")
    plt.close(f)
    buf.seek(0)
    return np.array(Image.open(buf).convert("RGB")).astype(np.float64), mp


_ALPHA = {}


def alpha_at(z):
    """Opacity of the brain on slice z: the silhouette rendered like a tile."""
    if z not in _ALPHA:
        sil, _ = render(SIL, (1.0, 255.0), FLAT_WHITE, z, bg=SIL)
        _ALPHA[z] = np.clip(sil.max(axis=2) / 255.0, 0.0, 1.0)[..., None]
    return _ALPHA[z]


def to_white(tile, z):
    """A tile rendered over black, composited onto white outside the brain."""
    drawn = (tile.max(axis=2) > 0)[..., None].astype(np.float64)
    a = np.maximum(alpha_at(z), drawn)
    return np.clip(tile + (1.0 - a) * 255.0, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- maps and labels
def threshold(onem_p, p, k=10):
    """Voxels with p < `p` (from a 1 - p map) in 26-connected clusters of >= k voxels."""
    lab, _ = ndimage.label(onem_p >= 1 - p, structure=np.ones((3, 3, 3)))
    sizes = np.bincount(lab.ravel())
    keep = np.flatnonzero(sizes >= k)
    return np.isin(lab, keep[keep > 0])


def load(an, hyp):
    """(affine, positive map, negative map), both |SDM-Z|: the thresholded maps of a hypothesis of the linear model,
    or (an = "levels/<analysis>") of a level fit, thresholded here as in sdm_level_maps.py (uncorrected voxel
    p < LEVEL_P from SDM-PSI's uncorrected p maps, clusters of at least LEVEL_K voxels)."""
    if an.startswith("levels/"):
        d = LEVEL_RUN / an.split("/")[1] / f"analysis_{hyp}"
        z = nb.load(str(d / f"{hyp}_z.nii.gz"))
        zd = z.get_fdata()
        u, un = (nb.load(str(d / f"uncorrp{x}.nii.gz")).get_fdata() for x in ("", "_neg"))
        return (z.affine, np.where(threshold(u, LEVEL_P, LEVEL_K), zd, 0.0),
                np.where(threshold(un, LEVEL_P, LEVEL_K), -zd, 0.0))
    d = RUN / an / f"analysis_{hyp}"
    pos = nb.load(str(d / f"{hyp}_{THR}.nii.gz"))
    neg = nb.load(str(d / f"{hyp}_{THR}_neg.nii.gz"))
    return pos.affine, pos.get_fdata(), neg.get_fdata()


MAXIMA = pd.read_csv(PAPER / "maxima.csv", dtype={"cluster": str})


def label_at(an, hyp, xyz):
    m = MAXIMA[(MAXIMA.analysis == an) & (MAXIMA["map"] == hyp) & (MAXIMA.x == xyz[0]) &
               (MAXIMA.y == xyz[1]) & (MAXIMA.z == xyz[2])]
    assert len(m) == 1, f"{an} {hyp}: {xyz} is not a local maximum in maxima.csv"
    return m.iloc[0]["abbr"]


def region_points(aff, p, n, xyz, z):
    """MNI x, y of the voxels on slice z of the cluster containing the maximum xyz (all of them if the cluster is small,
    else those within LOCAL_MM of the maximum in the plane), and whether the cluster is big."""
    ijk = tuple(np.round(np.linalg.inv(aff) @ np.r_[xyz, 1])[:3].astype(int))
    sign = 1 if p[ijk] != 0 else -1
    lab, _ = ndimage.label((p if sign > 0 else n) != 0, structure=np.ones((3, 3, 3)))
    k = lab[ijk]
    assert k, f"{xyz} is not in a cluster"
    vox = np.argwhere(lab == k)
    w = (aff @ np.c_[vox, np.ones(len(vox))].T).T[:, :3]
    sl = w[np.abs(w[:, 2] - z) < 1.01]
    big = len(vox) > BIG
    if big:
        sl = sl[np.hypot(sl[:, 0] - xyz[0], sl[:, 1] - xyz[1]) <= LOCAL_MM]
    assert len(sl), f"cluster at {xyz} has no voxel on z = {z}" + (" near the maximum" if big else "")
    return sl[:, :2], big


# ---------------------------------------------------------------- layout
FIGW = 7.0
LEFT, SPAN = 0.08, 0.84
TITLE_H, TITLE_GAP = 0.18, 0.05
LABEL_BAND, BAR_LINE, GAP, HEADER, BOTTOM = 0.27, 0.36, 0.10, 0.03, 0.12   # BAR_LINE holds the bar and its title
# One colour-bar size for every brain figure, slices and surfaces alike (ms_surfaces.py imports these): bar 1.10 x
# 0.04 in, end values in 7.5 pt, 0.03 in from the bar, one tick at zero; the title under the bar, its top
# CBAR_TITLE_DY in below the bar.
CBAR_W_IN, CBAR_H_IN, CBAR_FS, CBAR_GAP_IN, CBAR_TICK = 1.10, 0.04, 7.5, 0.03, (2.0, 0.4)
CBAR_TITLE, CBAR_TITLE_DY = "SDM-$Z$", 0.045
ZLAB_H, FS_ZLAB = 0.11, 6.5    # the slice position above each slice
NO_ZLAB = {"panels/Fig02B_between_slices"}   # slice positions in the caption
# The slice figures centre their bar under the third column of the surface figures, so that Figure 2B's bar lines up
# with the right-hand bar of 2A; ms_surfaces.py checks that its column centre equals this value.
_SM, _SG = 0.08 * 7.0, 0.15
_SW = (7.0 - 2 * _SM - 2 * _SG) / 3
CBAR_CX_IN = _SM + 2 * (_SW + _SG) + _SW / 2
FS_TITLE, FS_LAB = 10.0, 8.0
LW_LEAD = 0.6
LEAD_COLOR = "#404040"
LABEL_COLOR = "black"


def is_shared(an):
    return an.split("/")[-1] in ("C1", "C2") or an.startswith("levels/")


def shared_range(panels):
    """The C1 and C2 maps of one figure share one symmetric colour range, the larger of the two; so do the level
    maps."""
    ms = []
    for _t, an, hyp, *_ in panels:
        if is_shared(an):
            _, p, n = load(an, hyp)
            ms.append(float(max(p.max(), n.max())))
    return max(ms) if ms else None


def build(panels):
    """Maps and black tiles of one figure; each panel carries its colour range M (None: no bar under the row)."""
    tiles, maps = {}, []
    M_within = shared_range(panels)
    for title, an, hyp, cuts, labels, bar in panels:
        aff, p, n = load(an, hyp)
        M = M_within if is_shared(an) else float(max(p.max(), n.max()))
        img = nb.Nifti1Image((np.where(p > 0, p, 0.0) - np.where(n > 0, n, 0.0)).astype(np.float32), aff)
        maps.append((title, an, hyp, cuts, labels, aff, p, n, M if bar else None))
        for z in cuts:
            tiles[(title, z)] = render(img, (-M, M), CMAP, z)
    return maps, tiles


def save(fig, stem, dpi=DPI):
    """PNG (no software tag) and LZW TIFF."""
    Path(stem).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(f"{stem}.png", dpi=dpi, facecolor="white", metadata={"Software": None})
    fig.savefig(f"{stem}.tiff", dpi=dpi, facecolor="white", format="tiff", pil_kwargs={"compression": "tiff_lzw"})


def compose(name, maps, tiles, crop):
    (cy0, cy1, cx0, cx1) = crop
    th_px, tw_px = cy1 - cy0, cx1 - cx0
    W = int(round(FIGW * DPI))
    NT = max(len(m[3]) for m in maps)          # tiles per row
    bw = SPAN / (NT + 0.2 * (NT - 1))          # tile width; gaps of a fifth of it
    gx = 0.20 * bw
    fs_lab = FS_LAB if NT <= 5 else FS_LAB - 1
    TX = [(LEFT + i * (bw + gx)) * W for i in range(NT)]
    TW = bw * W
    s = TW / tw_px                     # tile pixel -> figure pixel
    TH = th_px * s
    title_h = int(round((TITLE_H + TITLE_GAP) * DPI))
    # an untitled row continues the panel above it (Figure 2B on two rows): little space above it, and a row without
    # its own colour bar keeps no bar line; the slice positions take ZLAB_H inches between the title (or the row above)
    # and the tiles
    zh = 0.0 if name in NO_ZLAB else ZLAB_H
    th_r = [title_h + int(round(zh * DPI)) if m[0] else int(round((0.04 + zh) * DPI)) for m in maps]
    bl_r = [BAR_LINE if m[8] is not None else 0.0 for m in maps]
    gp_r = [GAP if m[8] is not None else 0.0 for m in maps]
    # label band per row: none for a row without labels on its slices
    lband = [LABEL_BAND if any(z in m[3] for _x, z in m[4]) else 0.06 for m in maps]
    NH = int(round(HEADER * DPI + sum(t + TH + (lb + bl + gp) * DPI for t, lb, bl, gp in zip(th_r, lband, bl_r, gp_r))
                   - gp_r[-1] * DPI + BOTTOM * DPI))
    fig = plt.figure(figsize=(W / DPI, NH / DPI), dpi=DPI, facecolor="white")
    ov = fig.add_axes([0, 0, 1, 1])
    ov.set_xlim(0, W)
    ov.set_ylim(NH, 0)
    ov.axis("off")
    ov.set_zorder(10)
    ov.patch.set_alpha(0)
    problems = []
    y = HEADER * DPI
    for (title, an, hyp, cuts, labels, aff, p, n, M), lb, th, bl, gp in zip(maps, lband, th_r, bl_r, gp_r):
        ov.text(LEFT * W, y + TITLE_H * DPI, title, fontsize=FS_TITLE, fontweight="bold", ha="left", va="bottom")
        y_tile = y + th
        timgs = {i: tiles[(title, z)][0][cy0:cy1, cx0:cx1] for i, z in enumerate(cuts)}
        for i, z in enumerate(cuts):
            ax = fig.add_axes([TX[i] / W, 1 - (y_tile + TH) / NH, TW / W, TH / NH])
            ax.imshow(timgs[i])
            ax.axis("off")
            if zh:
                ov.text(TX[i] + TW / 2, y_tile - 0.015 * DPI, f"$z$ = {z}".replace("-", "−"), ha="center",
                        va="bottom", fontsize=FS_ZLAB, color="#555555", zorder=12)
        tile_bottom = y_tile + TH

        def coloured(i, x, y_from):
            """True if the column at figure x crosses map pixels of tile i below figure y_from (grey underlay
            pixels have R = G = B)."""
            tx = int(round((x - TX[i]) / s))
            ty = int(round((y_from - y_tile) / s))
            img = timgs[i]
            if tx < 0 or tx >= img.shape[1]:
                return False
            col = img[max(ty, 0):, max(tx - 4, 0):tx + 5].astype(int)
            return bool(((col.max(2) - col.min(2)) > 25).any())

        def brain_edge(i, y_fig, side):
            """Figure x just outside the brain on the row y_fig of tile i, on the given side."""
            row = timgs[i][int(round((y_fig - y_tile) / s))].astype(int)
            inside = np.where(row.min(1) < 245)[0]
            px = (inside.min() if side < 0 else inside.max()) if len(inside) else (0 if side < 0 else len(row) - 1)
            return TX[i] + px * s + side * 8

        allabs = []
        for xyz, z in labels:
            i = cuts.index(z)
            a, b, c, e = tiles[(title, z)][1]
            pts, big = region_points(aff, p, n, xyz, z)
            px = TX[i] + (a * pts[:, 0] + b - cx0) * s
            py = y_tile + (c * pts[:, 1] + e - cy0) * s
            vox_px = abs(a) * 2 * s
            cx, cy = (px.min() + px.max()) / 2, (py.min() + py.max()) / 2
            r = max(np.hypot(px - cx, py - cy).max() + 0.6 * vox_px, 9.0) + 5    # region extent (routing only)
            j = int(np.argmin(np.hypot(pts[:, 0] - xyz[0], pts[:, 1] - xyz[1])))
            pkx, pky = px[j], py[j]          # the peak on this slice: the line ends here
            name_ = label_at(an, hyp, xyz)
            t = ov.text(0, 0, name_, fontsize=fs_lab)
            fig.canvas.draw()
            w = t.get_window_extent().width
            t.remove()
            d = dict(name=name_, cx=cx, cy=cy, r=r, pkx=pkx, pky=pky, c=i, w=w, ha="center", lx=pkx, exit=None)
            if not big and coloured(i, pkx, cy + r + 2):
                side = -1 if pkx < TX[i] + TW / 2 else 1
                d["exit"] = d["lx"] = brain_edge(i, pky, side)
            allabs.append(d)
        # two straight lines on one slice that would run on top of each other: the upper peak's line leaves it
        # sideways and runs down outside the brain
        for i in range(NT):
            straight = sorted([d for d in allabs if d["c"] == i and d["exit"] is None], key=lambda d: d["pky"])
            for k, d in enumerate(straight):
                if any(abs(o["lx"] - d["lx"]) < 20 for o in straight[k + 1:]):
                    side = -1 if d["pkx"] < TX[i] + TW / 2 else 1
                    d["exit"] = d["lx"] = brain_edge(i, d["pky"], side)
        for i in range(NT):
            labs = sorted([d for d in allabs if d["c"] == i], key=lambda d: d["lx"])
            for a_, b_ in zip(labs, labs[1:]):
                if b_["lx"] - a_["lx"] < (a_["w"] + b_["w"]) / 2 + 12:
                    a_["ha"], b_["ha"] = "right", "left"
        for d in allabs:
            d["x0"] = d["lx"] - (d["w"] if d["ha"] == "right" else d["w"] / 2 if d["ha"] == "center" else 0)
            d["x1"] = d["x0"] + d["w"]
            d["tier"] = 0
        allabs.sort(key=lambda d: d["x0"])

        def conflicts(ts):
            """Labels of one tier that touch, and lines that cross a label of a higher tier (nearer the slice)."""
            k = 0
            for a_, ta in zip(allabs, ts):
                for b_, tb in zip(allabs, ts):
                    if a_ is b_:
                        continue
                    if ta == tb and a_["x0"] < b_["x1"] + 24 and b_["x0"] < a_["x1"] + 24:
                        k += 1
                    if tb < ta and b_["x0"] - 4 < a_["lx"] < b_["x1"] + 4:
                        k += 1
            return k

        # every assignment of the two tiers (at most a few hundred per row): fewest conflicts, then fewest labels
        # on the lower tier
        best = min(itertools.product((0, 1), repeat=len(allabs)), key=lambda ts: (conflicts(ts), sum(ts)))
        for d, t_ in zip(allabs, best):
            d["tier"] = t_
        tiers = [tile_bottom + LABEL_BAND * DPI * 0.50, tile_bottom + LABEL_BAND * DPI * 0.95]
        for d in allabs:
            ylab = tiers[d["tier"]]
            if d["exit"] is not None:
                xs, ys = [d["pkx"], d["exit"], d["exit"]], [d["pky"], d["pky"], ylab - 15]
            else:
                xs, ys = [d["pkx"], d["pkx"]], [d["pky"], ylab - 15]
            ov.plot(xs, ys, color=LEAD_COLOR, lw=LW_LEAD, solid_capstyle="round", solid_joinstyle="round", zorder=11)
            ov.text(d["lx"], ylab, d["name"], ha=d["ha"], va="center", fontsize=fs_lab, zorder=12, color=LABEL_COLOR)
            for o in allabs:
                if o is not d and o["tier"] < d["tier"] and o["x0"] - 4 < d["lx"] < o["x1"] + 4:
                    problems.append(f"{title}: leader of {d['name']} crosses label {o['name']}")
                if o is not d and o["tier"] == d["tier"] and d["x0"] < o["x1"] + 10 and o["x0"] < d["x1"] + 10:
                    problems.append(f"{title}: labels {d['name']} and {o['name']} touch")
        # the colour bar on its own line under the labels: -M to +M, white at 0; the captions say what the colours mean
        if M is not None:
            ybar = tile_bottom + (lb + BAR_LINE * 0.6) * DPI
            x0 = (CBAR_CX_IN - CBAR_W_IN / 2) / FIGW
            x1 = x0 + CBAR_W_IN / FIGW
            hpx = CBAR_H_IN * DPI
            cax = fig.add_axes([x0, 1 - (ybar + hpx / 2) / NH, CBAR_W_IN / FIGW, hpx / NH])
            cb = fig.colorbar(cm.ScalarMappable(cmap=CMAP, norm=plt.Normalize(-M, M)), cax=cax,
                              orientation="horizontal")
            cb.outline.set_edgecolor("black")
            cb.outline.set_linewidth(0.5)
            cb.set_ticks([0])
            cb.set_ticklabels([])
            cb.ax.tick_params(length=CBAR_TICK[0], width=CBAR_TICK[1])
            g = CBAR_GAP_IN * DPI
            ov.text(x0 * W - g, ybar, f"−{M:.2f}", ha="right", va="center", fontsize=CBAR_FS, zorder=12)
            ov.text(x1 * W + g, ybar, f"{M:.2f}", ha="left", va="center", fontsize=CBAR_FS, zorder=12)
            ov.text((x0 + x1) / 2 * W, ybar + hpx / 2 + CBAR_TITLE_DY * DPI, CBAR_TITLE, ha="center", va="top",
                    fontsize=CBAR_FS, zorder=12)
        y = tile_bottom + (lb + bl + gp) * DPI
    save(fig, OUT / name)
    plt.close(fig)
    for pr in problems:
        print("PROBLEM:", pr)
    print(f"wrote {name}.png/.tiff ({W / DPI:.2f} x {NH / DPI:.2f} in)")


def main():
    built = {k: build(v) for k, v in SLICES.items()}
    # one crop for every tile of every figure: the lit extent of the black renders, plus a few pixels
    L = lambda a: np.array(Image.fromarray(a.astype(np.uint8)).convert("L"))  # noqa: E731
    lit = [t for _, tiles in built.values() for (t, _) in tiles.values() if L(t).max() > 12]
    y0 = min(np.where(L(a) > 12)[0].min() for a in lit)
    y1 = max(np.where(L(a) > 12)[0].max() for a in lit)
    x0 = min(np.where(L(a) > 12)[1].min() for a in lit)
    x1 = max(np.where(L(a) > 12)[1].max() for a in lit)
    crop = (max(y0 - 4, 0), y1 + 5, max(x0 - 4, 0), x1 + 5)
    for k, (maps, tiles) in built.items():
        white = {key: (to_white(t, key[1]), mp) for key, (t, mp) in tiles.items()}
        compose(k, maps, white, crop)


if __name__ == "__main__":
    main()
