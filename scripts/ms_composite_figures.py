"""Figures 2-5 as composites of panels.

- Figure 2 (intercept): A, the surfaces of the three meta-analyses without region labels (panels/Fig02A_surfaces,
  ms_surfaces.py); B, the between-group map on two rows of six labelled axial slices (panels/Fig02B_between_slices,
  ms_figures.py).
- Figure 3 (the group difference and its evidence): A, the between-group surfaces with labels and the view from above
  (panels/Fig03A_between_surfaces); B, for each between-group intercept cluster, the studies with a reported peak in it
  (filled circle) or within 10 mm of it (open circle; results/paper/clusters.csv), coloured by the sign of their
  nearest peak (red: autistic > non-autistic; blue: non-autistic > autistic), with strips for each study's age group
  (adult: mean age >= 18 years) and modality (spoken: proportion of spoken contrasts >= 0.5) from
  sdm_input/between/sdm_table.txt.
- Figures 4 (modality) and 5 (age): A, the surfaces with labels; B, the effect the model predicts at both levels at
  every cluster peak, with 95% CI (results/levels/marginal_means.csv): blue for written language or the pediatric mean
  age, red for spoken language or the adult mean age, both on one line.

Red and blue are the ends of the maps' RdBu scale.

Usage: python scripts/ms_composite_figures.py   (after ms_figures.py and ms_surfaces.py)
       -> figures/Fig02_intercept, Fig03_group_difference, Fig04_modality, Fig05_age (.png, .tiff)
"""
import io
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.transforms import ScaledTranslation  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import FIGS, LEVEL_RESULTS, PAPER, SDM_INPUT  # noqa: E402

PANELS = FIGS / "panels"
INK, INK2, GRID = "#1a1a1a", "#555555", "#e4e4e4"
TITLE_COLOR = "#404040"     # column titles in dark grey, as on the surfaces
LET_PAD = 48                # px (300 dpi) above each stacked panel: every element of a panel lies below its letter
# The surface figures' cell geometry (ms_surfaces.py): panel B's columns are centred under panel A's
FIGW, MARGIN, CELL_GAP = 7.0, 0.08 * 7.0, 0.15
CELL_W = (FIGW - 2 * MARGIN - 2 * CELL_GAP) / 3
CELL_CX = [MARGIN + CELL_W / 2 + ci * (CELL_W + CELL_GAP) for ci in range(3)]
RED, BLUE = "#b2182b", "#2166ac"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7})


def img(path):
    return np.asarray(Image.open(path).convert("RGB"))


def save(fig, name):
    """PNG (no software tag) and LZW TIFF at 300 dpi."""
    fig.savefig(FIGS / f"{name}.png", dpi=300, facecolor="white", metadata={"Software": None})
    fig.savefig(FIGS / f"{name}.tiff", dpi=300, facecolor="white", format="tiff",
                pil_kwargs={"compression": "tiff_lzw"})
    w, h = fig.get_size_inches()
    plt.close(fig)
    print(f"wrote {name}.png/.tiff ({w:.2f} x {h:.2f} in)")


def stack(parts, name, letters=("A", "B")):
    """Stack panel images (arrays at 300 dpi, 7 in wide) with bold panel letters at their top left."""
    w = max(p.shape[1] for p in parts)
    H = sum(p.shape[0] + LET_PAD for p in parts)
    fig = plt.figure(figsize=(w / 300, H / 300), dpi=300)
    y = H
    for p, let in zip(parts, letters):
        fig.text(0.008, (y - 4) / H, let, fontsize=11, fontweight="bold", va="top", ha="left", color=INK)
        y -= LET_PAD
        ax = fig.add_axes([0, (y - p.shape[0]) / H, p.shape[1] / w, p.shape[0] / H])
        ax.imshow(p)
        ax.axis("off")
        y -= p.shape[0]
    save(fig, name)


# ------------------------------------------------------------------ predicted effects at the cluster peaks
MOD = {"modality": (("written", "Written"), ("spoken", "Spoken")),
       "age": (("pediatric", "Pediatric mean age"), ("adult", "Adult mean age"))}
AXW = 1.35      # width of each panel-B axis (in), centred under its panel-A column
COLS = (("C1", "Autistic"), ("C2", "Non-autistic"), ("between", "Autistic vs non-autistic"))


def peaks_panel(mod):
    """Panel B of Figures 4 and 5: the predicted g at both levels of a moderator at every cluster peak, one column per
    meta-analysis, labelled with the clusters' abbreviations."""
    M = pd.read_csv(LEVEL_RESULTS / "marginal_means.csv", dtype={"cluster": str})
    C = pd.read_csv(PAPER / "clusters.csv", dtype={"cluster": str})
    abbr = {(a, m, c.lstrip("+")): ab for a, m, c, ab in zip(C.analysis, C["map"], C.cluster, C.abbr)}
    (l0, t0), (l1, t1) = MOD[mod]
    d_all = M[M.moderator == mod]
    lo = d_all[[f"{l0}_lo", f"{l1}_lo"]].min().min()
    hi = d_all[[f"{l0}_hi", f"{l1}_hi"]].max().max()
    nmax = d_all.groupby("analysis").size().max()
    fig = plt.figure(figsize=(FIGW, 0.88 + 0.22 * nmax), dpi=300)
    fh = fig.get_size_inches()[1]
    bottom, top = 0.52 / fh, 1 - 0.24 / fh      # the key below the axes
    for ci, (an, head) in enumerate(COLS):
        ax = fig.add_axes([(CELL_CX[ci] - AXW / 2) / FIGW, bottom, AXW / FIGW, top - bottom])
        d = d_all[d_all.analysis == an].reset_index(drop=True)
        ax.set_xlim(np.floor(lo * 4) / 4, np.ceil(hi * 4) / 4)
        ax.set_ylim(nmax - 0.5, -0.5)
        ax.axvline(0, color=INK2, lw=0.6, zorder=1)
        ax.xaxis.grid(True, color=GRID, lw=0.5, zorder=0)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.spines["bottom"].set_color(INK2)
        ax.set_xticks(np.arange(np.ceil(lo * 2) / 2, hi + 0.01, 0.5))
        ax.tick_params(axis="x", length=2, labelsize=6.5, colors=INK2, labelcolor=INK)
        ax.tick_params(axis="y", length=0, labelsize=6.8)
        ax.set_xlabel("Hedges’ $g$" + (" (autistic − non-autistic)" if an == "between" else ""), fontsize=6.5,
                      labelpad=1)
        ax.set_title(head, fontsize=7.5, fontweight="bold", color=TITLE_COLOR, pad=3)
        if d.empty:
            ax.set_yticks([])
            continue
        for i, r in d.iterrows():
            for lv, col in ((l0, BLUE), (l1, RED)):
                ax.plot([r[f"{lv}_lo"], r[f"{lv}_hi"]], [i, i], color=col, lw=1.0, alpha=0.85, zorder=3,
                        solid_capstyle="butt")
            for lv, col in ((l0, BLUE), (l1, RED)):
                ax.plot(r[f"{lv}_g"], i, "o", ms=4.4, color=col, mec="white", mew=0.6, zorder=4)
        ax.set_yticks(range(len(d)))
        ax.set_yticklabels([abbr.get((an, mod, str(c).lstrip("+")), c) for c in d["cluster"]])
    fig.legend(handles=[Line2D([], [], marker="o", ls="-", lw=1.0, color=BLUE, ms=4.4, mec="white", label=t0),
                        Line2D([], [], marker="o", ls="-", lw=1.0, color=RED, ms=4.4, mec="white", label=t1)],
               loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=2, frameon=False, fontsize=6.8,
               handlelength=1.6, columnspacing=2.0, borderaxespad=0.2)
    buf = io.BytesIO()
    fig.savefig(buf, dpi=300, facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return img(buf)


# ------------------------------------------------------------------ Figure 3: the group difference and its evidence
def parse_near(s):
    """{study: (sign of its nearest peak, distance in mm)} from a clusters.csv `studies_near` entry."""
    out = {}
    for part in str(s).split("; "):
        m = re.match(r"(.+?) \((t = (-?[\d.]+)|[pn]), (\d+) mm\)", part)
        if not m:
            continue
        sign = (1 if float(m.group(3)) > 0 else -1) if m.group(3) else (1 if m.group(2) == "p" else -1)
        out[m.group(1).replace(" ", "_")] = (sign, int(m.group(4)))
    return out


def short(study):
    """Column name: first author and year; a merged sample (two reports) by the report published first, with a dagger."""
    p = study.split("_")
    reports = [(p[i], p[i + 1]) for i in range(0, len(p) - 1, 2)]
    name, year = min(reports, key=lambda r: (r[1], r[0]))
    return {"DoyleThomas": "Doyle-Thomas", "ScottVanZeeland": "Scott-Van Zeeland"}.get(name, name) + f" {year}" + \
        ("†" if len(reports) > 1 else "")


def figure3():
    C = pd.read_csv(PAPER / "clusters.csv", dtype={"cluster": str})
    B = C[(C.analysis == "between") & (C["map"] == "intercept")].copy()
    B["order"] = B.cluster.map(lambda c: (0 if c.startswith("-") else 1, int(c[1:])))
    B = B.sort_values("order")
    T = pd.read_csv(SDM_INPUT / "between" / "sdm_table.txt", sep="\t").set_index("study")
    near = {r.cluster: parse_near(r.studies_near) for r in B.itertuples()}
    studies = sorted({s for d in near.values() for s in d},
                     key=lambda s: (T.loc[s, "age"] >= 18, T.loc[s, "modality"] < 0.5, s))
    # A: the between-group surfaces with the view from above, cropped round its cell (row names included), at its
    # native scale so that its colour bar keeps the common size
    f3 = img(PANELS / "Fig03A_between_surfaces.png")
    cx0 = (FIGW - CELL_W) / 2
    surf = f3[:, int((cx0 - 0.22) * 300):int((cx0 + CELL_W + 0.10) * 300)]
    H_in = (surf.shape[0] + LET_PAD) / 300 + 0.22     # room for the key under the colour bar
    fig = plt.figure(figsize=(FIGW, H_in), dpi=300)
    W_, H_ = FIGW * 300, H_in * 300
    axA = fig.add_axes([0.0, 1 - (LET_PAD + surf.shape[0]) / H_, surf.shape[1] / W_, surf.shape[0] / H_])
    axA.imshow(surf)
    axA.axis("off")
    fig.text(0.008, 1 - 4 / H_, "A", fontsize=11, fontweight="bold", va="top", color=INK)
    xb = surf.shape[1] / W_ + 0.012          # panel B starts right of A; its letter left of all its elements
    axB = fig.add_axes([xb + 1.22 / FIGW, 1.62 / H_in, 0.99 - xb - 1.22 / FIGW, 1 - (LET_PAD + 40) / H_ - 1.62 / H_in])
    for i, r in enumerate(B.itertuples()):
        for j, s in enumerate(studies):
            if s in near[r.cluster]:
                sign, mm = near[r.cluster][s]
                col = RED if sign > 0 else BLUE
                axB.plot(j, i, "o", ms=5.2, mfc=col if mm == 0 else "white", mec=col, mew=1.0)
    axB.set_xlim(-0.6, len(studies) - 0.4)
    axB.set_ylim(len(B) - 0.5, -2.2)
    axB.set_yticks(range(len(B)))
    axB.set_yticklabels([f"{r.abbr}  ({r.volume_mm3:,} mm³)" for r in B.itertuples()], fontsize=6.5)
    for k, r in enumerate(B.itertuples()):
        axB.get_yticklabels()[k].set_color(BLUE if r.cluster.startswith("-") else RED)
    axB.set_xticks(range(len(studies)))
    axB.set_xticklabels([short(s) for s in studies], rotation=90, fontsize=6)
    axB.tick_params(length=0)
    for sp in axB.spines.values():
        sp.set_visible(False)
    axB.set_xticks(np.arange(-0.5, len(studies)), minor=True)
    axB.set_yticks(np.arange(-0.5, len(B)), minor=True)
    axB.grid(which="minor", color="#ececec", lw=0.5)
    for j, s in enumerate(studies):
        axB.add_patch(plt.Rectangle((j - 0.45, -2.0), 0.9, 0.6, lw=0,
                                    color="#3d3d3d" if T.loc[s, "age"] >= 18 else "#bdbdbd"))
        axB.add_patch(plt.Rectangle((j - 0.45, -1.3), 0.9, 0.6, lw=0,
                                    color="#3d3d3d" if T.loc[s, "modality"] >= 0.5 else "#bdbdbd"))
    # strip keys: each label with a small square of its shade to its right, the squares of the two rows in two
    # columns and the labels right-aligned to them
    keys = ((-1.7, (("Pediatric", "#bdbdbd"), ("Adult", "#3d3d3d"))), (-1.0, (("Written", "#bdbdbd"), ("Spoken", "#3d3d3d"))))
    rend = fig.canvas.get_renderer()

    def wpt(t):     # text width in points
        tt = fig.text(0, 0, t, fontsize=6.2)
        w = tt.get_window_extent(rend).width * 72 / fig.dpi
        tt.remove()
        return w

    SQ, GAP, COLGAP, X0 = 5.5, 2.0, 7.0, -0.75    # square and gaps in points; X0, the keys' right end (data x)
    w2 = max(wpt(k[1][1][0]) for k in keys)
    xs2 = -SQ / 2                                  # square centres, in points from X0
    xs1 = xs2 - SQ / 2 - GAP - w2 - COLGAP - SQ / 2
    for yk, pair in keys:
        for (lab, col), xs in zip(pair, (xs1, xs2)):
            axB.plot([X0], [yk], marker="s", ms=SQ, color=col, mec="none", clip_on=False,
                     transform=axB.transData + ScaledTranslation(xs / 72, 0, fig.dpi_scale_trans))
            axB.text(X0, yk, lab, ha="right", va="center", fontsize=6.2, color=INK2, clip_on=False,
                     transform=axB.transData + ScaledTranslation((xs - SQ / 2 - GAP) / 72, 0, fig.dpi_scale_trans))
    fig.text(xb, 1 - 4 / H_, "B", fontsize=11, fontweight="bold", va="top", color=INK)
    fig.legend(handles=[Line2D([], [], marker="o", ls="none", mfc=BLUE, mec=BLUE, label="peak in cluster: autistic reduction"),
                        Line2D([], [], marker="o", ls="none", mfc="white", mec=BLUE, label="within 10 mm: autistic reduction"),
                        Line2D([], [], marker="o", ls="none", mfc=RED, mec=RED, label="peak in cluster: autistic increase"),
                        Line2D([], [], marker="o", ls="none", mfc="white", mec=RED, label="within 10 mm: autistic increase")],
               loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=4, frameon=False, fontsize=6.2, handletextpad=0.3,
               columnspacing=1.0)
    save(fig, "Fig03_group_difference")


def main():
    stack([img(PANELS / "Fig02A_surfaces.png"), img(PANELS / "Fig02B_between_slices.png")], "Fig02_intercept")
    figure3()
    stack([img(PANELS / "Fig04A_modality.png"), peaks_panel("modality")], "Fig04_modality")
    stack([img(PANELS / "Fig05A_age.png"), peaks_panel("age")], "Fig05_age")


if __name__ == "__main__":
    main()
