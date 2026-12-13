"""Supplementary Figure S4: funnel plots at the intercept peaks of the three meta-analyses.

Per-study g at the peak (SDM-PSI's 50 imputations combined by Rubin's rules) against its standard error, with the
pseudo 95% region round the pooled g; marker style from sdm_report.style (filled blue: a study with a reported peak
within 10 mm; open blue: a study with peaks farther away; open grey: a null study). Read from sdm_report.py's
results/sdm/<analysis>/peak_stats.csv and study_effects.csv, intercept peaks only; each panel gives the Egger-type test
and the excess-significance test of its peak. Panels in rows of four: C1 and C2 share the first row when they fit, the
between-group peaks start a new row. The legend is in the figure caption. Saved with a tight bounding box (0.1-in
padding).

Usage: python scripts/ms_funnels.py   -> figures/FigS4_funnels.{png,tiff}
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import FIGS as OUT, SDM_RESULTS  # noqa: E402
from sdm_report import INK2, plt, style  # noqa: E402

NAME = "FigS4_funnels"
ROWS = [("C1", "A: Autistic (C1)"), ("C2", "B: Non-autistic (C2)"), ("between", "C: Autistic vs non-autistic")]
NCOL = 4


def main():
    data = []
    for an, title in ROWS:
        ps = pd.read_csv(SDM_RESULTS / an / "peak_stats.csv")
        st = pd.read_csv(SDM_RESULTS / an / "study_effects.csv")
        data.append((title, ps[ps["map"] == "intercept"].reset_index(drop=True), st[st["map"] == "intercept"]))
    place, r, c = [], 0, 0
    for i, (title, ps, st) in enumerate(data):
        if (i == 2 or c + len(ps) > NCOL) and c:
            r, c = r + 1, 0
        for j in range(len(ps)):
            if c == NCOL:
                r, c = r + 1, 0
            place.append((i, j, r, c))
            c += 1
    nrow = r + 1
    fig, axes = plt.subplots(nrow, NCOL, figsize=(7.0, 1.85 * nrow), squeeze=False)
    used = set()
    for i, j, r, c in place:
        title, ps, st = data[i]
        ax = axes[r, c]
        used.add((r, c))
        pk = ps.iloc[j]
        d = st[st["peak"] == pk["peak"]]
        smax = d["se"].max() * 1.08
        s = np.linspace(0, smax, 50)
        ax.fill_betweenx(s, pk["g"] - 1.96 * s, pk["g"] + 1.96 * s, color="#f0efec", lw=0)
        ax.axvline(pk["g"], color=INK2, lw=0.8)
        ax.axvline(0, color=INK2, lw=0.6, ls=(0, (2, 3)))
        for q in d.itertuples():
            col, mfc = style(q)
            ax.plot(q.g, q.se, "o", ms=3.5, mfc=mfc, mec=col, mew=0.9, ls="none", zorder=3 if q.near else 2)
        ax.set_ylim(smax, 0)
        ax.set_xlabel("Hedges' g", fontsize=7)
        if c == 0:
            ax.set_ylabel("Standard error", fontsize=7)
        peak = pk["peak"].replace(",", ", ").replace("-", "−")
        ax.set_title(f"{peak}\nEgger p = {pk['egger_p']:.2f}\nexcess sig. p = {pk['excess_sig_p']:.2f}",
                     fontsize=6.5, loc="left")
        ax.tick_params(labelsize=6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        if j == 0:
            ax.annotate(title, xy=(0, 1), xycoords="axes fraction", xytext=(-26, 40), textcoords="offset points",
                        fontsize=9, fontweight="bold", ha="left", va="bottom")
    for r in range(nrow):
        for c in range(NCOL):
            if (r, c) not in used:
                axes[r, c].axis("off")
    fig.tight_layout(h_pad=1.2, w_pad=1.2)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{NAME}.png", dpi=300, facecolor="white", bbox_inches="tight", metadata={"Software": None})
    fig.savefig(OUT / f"{NAME}.tiff", dpi=300, facecolor="white", bbox_inches="tight", format="tiff",
                pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)
    print(f"wrote {NAME}.png/.tiff")


if __name__ == "__main__":
    main()
