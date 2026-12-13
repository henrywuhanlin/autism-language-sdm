"""Figure 1, PRISMA 2020 flow diagram (Times, square boxes, 0.9-pt lines, grey phase bands), with the second column
PRISMA 2020 uses for records from other sources (here, previous syntheses).

Counts:
- Search records (identified, removed before screening, screened) are those of the search log.
- Full texts: 55 from the database search and the 8 reports found only through previous syntheses (data/reports.csv,
  record_source). Records excluded at title and abstract = screened - database full texts.
- Exclusions, inclusions, samples, participants and SDM counts come from data/reports.csv and
  results/paper/study_summary.json (scripts/ms_study_table.py).

Usage: python scripts/ms_prisma.py   -> figures/Fig01_PRISMA.{png,tiff,pdf}
"""
import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import DATA, FIGS as OUT, PAPER  # noqa: E402

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "pdf.fonttype": 42})

IDENTIFIED = dict(total=3727, wos=1091, pubmed=1352, scopus=1284)
REMOVED = dict(doi=1117, manual=227, abstract=49, english=32)
SCREENED = 2302
PREV_NEW = 8
# primary exclusion reasons as worded in the figure (data/reports.csv -> figure text)
REASON = {"not fMRI/PET": "Not fMRI or PET", "no language task": "No language task",
          "no eligible contrast": "No eligible contrast",
          "activation only pooled across groups": "Activation only pooled\nacross groups",
          "results only in regions of interest or masks": "Results only in regions\nof interest or masks",
          "no coordinates": "No coordinates", "participants scanned asleep": "Participants scanned asleep",
          "no mean age reported": "No mean age reported",
          "group difference in one direction only": "Group difference in\none direction only"}   # criteria 1-7 order
ORDER = list(dict.fromkeys(REASON.values()))
# figure files without software or date metadata
META = {"png": {"Software": None}, "pdf": {"Creator": None, "Producer": None, "CreationDate": None}}


def main():
    x = pd.read_csv(DATA / "reports.csv", dtype=str, keep_default_na=False)
    x["route"] = x.record_source.map(lambda s: "previous synthesis" if s == "previous synthesis" else "database")
    S = json.loads((PAPER / "study_summary.json").read_text())
    db, pr = x[x.route == "database"], x[x.route == "previous synthesis"]
    assert len(pr) == PREV_NEW
    assert SCREENED == IDENTIFIED["total"] - sum(REMOVED.values())
    exc = {k: Counter(REASON[r] for r in d.loc[d.status == "excluded", "exclusion_reason"]) for k, d in (("db", db), ("pr", pr))}

    W, H = 7.0, 7.4
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    def box(x0, y0, w, h, txt, align="center", fs=7.6):
        ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle="square,pad=0", lw=0.9, ec="black", fc="white"))
        ax.text(x0 + (w / 2 if align == "center" else 1.2), y0 + h / 2, txt, ha="center" if align == "center" else "left",
                va="center", fontsize=fs, linespacing=1.45)

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", lw=0.9, color="black", shrinkA=0, shrinkB=0))

    def band(y0, y1, txt):
        ax.plot([4.0, 4.0], [y0, y1], lw=0.9, color="0.45")
        ax.text(1.8, (y0 + y1) / 2, txt, rotation=90, ha="center", va="center", fontsize=9, fontweight="bold")

    # reasons indented under their heading
    IND = "    "

    def sub(*items):
        return "\n".join(IND + line for it in items for line in it.split("\n"))

    def reasons(c):
        return sub(*(f"{r} ($n$ = {c[r]})" for r in ORDER if c.get(r)))

    A, AW = 6.5, 19      # database flow
    B, BW = 27.5, 22.5   # database exclusions
    C, CW = 53.0, 19     # previous syntheses flow
    D, DW = 74.5, 25     # previous-synthesis exclusions
    ax.text(A, 98.6, "Identification via databases", fontsize=8.5, fontweight="bold", va="center")
    ax.text(C, 98.6, "Identification via previous syntheses", fontsize=8.5, fontweight="bold", va="center")
    band(80.5, 97, "Identification")
    band(41.5, 78.5, "Screening")
    band(3, 39.5, "Included")

    box(A, 82, AW, 15, f"Records identified\nfrom databases\n($n$ = {IDENTIFIED['total']:,})\nWeb of Science ($n$ = {IDENTIFIED['wos']:,})\n"
        f"PubMed ($n$ = {IDENTIFIED['pubmed']:,})\nScopus ($n$ = {IDENTIFIED['scopus']:,})", fs=7.2)
    box(B, 82, BW, 15, "Records removed before\nscreening\n" +
        sub(f"Duplicate by DOI or\nPubMed ID ($n$ = {REMOVED['doi']:,})", f"Duplicate on manual\ncheck ($n$ = {REMOVED['manual']})",
            f"No abstract ($n$ = {REMOVED['abstract']})", f"Not in English ($n$ = {REMOVED['english']})"), align="left", fs=7.0)
    box(C, 82, CW, 15, f"Reports identified\nfrom previous\nsyntheses and not\nfound by the database\nsearch ($n$ = {PREV_NEW})",
        fs=7.2)
    arrow(A + AW / 2, 82, A + AW / 2, 77)
    arrow(A + AW, 89.5, B, 89.5)

    box(A, 68.5, AW, 8.5, f"Records screened\nat title and abstract\n($n$ = {SCREENED:,})", fs=7.2)
    box(B, 68.5, BW, 8.5, f"Records excluded at\ntitle and abstract\n($n$ = {SCREENED - len(db):,})", align="left", fs=7.0)
    arrow(A + AW / 2, 68.5, A + AW / 2, 63.5)
    arrow(A + AW, 72.75, B, 72.75)
    arrow(C + CW / 2, 82, C + CW / 2, 63.5)

    nex_db, nex_pr = int((db.status == "excluded").sum()), int((pr.status == "excluded").sum())
    box(A, 55, AW, 8.5, f"Reports assessed\nfor eligibility in\nfull text ($n$ = {len(db)})", fs=7.2)
    box(B, 42.5, BW, 21, f"Reports excluded ($n$ = {nex_db})\n" + reasons(exc["db"]), align="left", fs=6.8)
    box(C, 55, CW, 8.5, f"Reports assessed\nfor eligibility in\nfull text ($n$ = {len(pr)})", fs=7.2)
    box(D, 51, DW, 12.5, f"Reports excluded ($n$ = {nex_pr})\n" + reasons(exc["pr"]), align="left", fs=6.8)
    arrow(A + AW, 59.25, B, 59.25)
    arrow(C + CW, 59.25, D, 59.25)
    arrow(A + AW / 2, 55, A + AW / 2, 37)
    arrow(C + CW / 2, 55, C + CW / 2, 37)

    n_inc = int((x.status == "included").sum())
    assert n_inc == S["papers"]
    box(A, 24, C + CW - A, 13, f"Studies included ($n$ = {n_inc}; database search {int((db.status == 'included').sum())}, "
        f"previous syntheses {int((pr.status == 'included').sum())})\n"
        f"{S['samples']} samples · {S['fmri']} fMRI and {S['pet']} PET\n"
        f"{S['n_autistic']} autistic and {S['n_comparison']} non-autistic participants")
    arrow((A + C + CW) / 2, 24, (A + C + CW) / 2, 19)
    peaks = S["C1"]["peaks"] + S["C2"]["peaks"] + S["between"]["peaks"]
    box(A, 4, C + CW - A, 15, "Studies entering the SDM-PSI meta-analyses\n"
        f"Autistic, language > control: {S['C1']['studies']}\nNon-autistic, language > control: {S['C2']['studies']}\n"
        f"Autistic vs non-autistic: {S['between']['studies']} ({S['between']['with_peaks']} with peaks, {S['between']['null']} null)\n"
        f"{peaks:,} peak coordinates")

    OUT.mkdir(parents=True, exist_ok=True)
    for ext, dpi in (("png", 300), ("tiff", 600), ("pdf", None)):
        fig.savefig(OUT / f"Fig01_PRISMA.{ext}", dpi=dpi, facecolor="white", bbox_inches="tight", pad_inches=0.05,
                    **({"format": "tiff", "pil_kwargs": {"compression": "tiff_lzw"}} if ext == "tiff" else
                       {"metadata": META[ext]}))
    print("database:", len(db), dict(exc["db"]), "| previous syntheses:", len(pr), dict(exc["pr"]), "| included", n_inc)


if __name__ == "__main__":
    main()
