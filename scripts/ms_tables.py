"""Tables of the paper as Markdown ([[TABLE|caption ... ]] blocks), written from the result and data files so that no
number is typed by hand.

- Table 1: included studies (results/paper/table1_studies.csv, scripts/ms_study_table.py).
- Table 2: within-group clusters; Table 3: between-group clusters (results/paper/clusters.csv, scripts/ms_results.py).
- Supplementary Table S1: reports excluded at full text (data/reports.csv); Table S1b: reports found only through
  previous syntheses (data/previous_syntheses.csv); Table S2: marginal means at the moderator peaks
  (results/levels/marginal_means.csv, scripts/sdm_level_maps.py).

Usage: python scripts/ms_tables.py   -> tables/*.md
"""
import re
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import DATA, LEVEL_RESULTS, MODEL, PAPER as RES, TABLES as OUT  # noqa: E402

MAPS = ["intercept"] + MODEL

CITE = {  # in-text citation of each included report (APA 7; initials where first authors share a surname)
    "Muller 1999": "R.-A. Müller et al., 1999", "Harris 2006": "Harris et al., 2006", "Kana 2006": "Kana et al., 2006",
    "Wang 2006": "Wang et al., 2006", "Gaffrey 2007": "Gaffrey et al., 2007", "Wang 2007": "Wang et al., 2007",
    "Kleinhans 2008": "Kleinhans et al., 2008", "Knaus 2008": "Knaus et al., 2008", "Mason 2008": "Mason et al., 2008",
    "Tesink 2009": "Tesink et al., 2009", "Anderson 2010": "Anderson et al., 2010", "Groen 2010": "Groen et al., 2010",
    "Hesling 2010": "Hesling et al., 2010", "Scott-Van Zeeland 2010": "Scott-Van Zeeland et al., 2010",
    "Catarino 2011": "Catarino et al., 2011", "Mizuno 2011": "Mizuno et al., 2011", "Tesink 2011": "Tesink et al., 2011",
    "Eigsti 2012": "Eigsti et al., 2012", "Hubbard 2012": "Hubbard et al., 2012", "Kana 2012": "Kana & Wadsworth, 2012",
    "Lai 2012": "Lai et al., 2012", "Shen 2012": "Shen et al., 2012", "Doyle-Thomas 2013": "Doyle-Thomas et al., 2013",
    "Gebauer 2014": "Gebauer et al., 2014", "Han 2014": "Han et al., 2014", "Moseley 2015": "Moseley et al., 2015",
    "Chen 2016": "Chen et al., 2016", "Murdaugh 2016": "Murdaugh et al., 2016", "Schelinski 2016": "Schelinski et al., 2016",
    "Chouinard 2017": "Chouinard et al., 2017", "Kana 2017": "Kana et al., 2017", "Knaus 2017": "Knaus et al., 2017",
    "Green 2018": "Green et al., 2018", "Kim 2018": "Kim et al., 2018", "Tietze 2019": "Tietze et al., 2019",
    "Hernandez 2020": "Hernandez et al., 2020", "Fan 2021": "Fan et al., 2021", "Lin 2021": "I.-F. Lin et al., 2021",
    "Graves 2022": "Graves et al., 2022", "Leipold 2023": "Leipold et al., 2023", "O'Brien 2023": "O’Brien et al., 2023",
    "Schelinski 2023": "Schelinski & von Kriegstein, 2023", "Ross 2024": "Ross et al., 2024",
    "Lin 2025": "H.-T. Lin et al., 2025", "McCabe 2025": "McCabe et al., 2025",
}
CITE_EXCLUDED = {  # in-text citation of each report excluded at full text (Supplementary Tables S1, S1b)
    "Just 2004": "Just et al., 2004", "Redcay 2008": "Redcay & Courchesne, 2008", "Knaus 2010": "Knaus et al., 2010",
    "Colich 2012": "Colich et al., 2012", "Eyler 2012": "Eyler et al., 2012", "Watanabe 2012": "Watanabe et al., 2012",
    "Kenworthy 2013": "Kenworthy et al., 2013", "Lo 2013": "Lo et al., 2013", "Moseley 2013": "Moseley et al., 2013",
    "Radulescu 2013": "Radulescu et al., 2013", "Moseley 2014": "Moseley et al., 2014", "Verly 2014": "Verly et al., 2014",
    "Jochaut 2015": "Jochaut et al., 2015", "Sharda 2015": "Sharda et al., 2015", "Eigsti 2016": "Eigsti et al., 2016",
    "Bednarz 2017": "Bednarz et al., 2017", "Wong 2019": "Wong et al., 2019", "Xu 2025": "Xu et al., 2025",
}
MERGED_MARK = {"M_3035_1550": "†", "M_108_370": "‡", "M_822_808": "§", "M_1554_1563": "¶"}
# abbreviations of the cluster labels (scripts/ms_labels.py); the note of Tables 2 and 3 defines only those in use
ABBR = [("IFG", "inferior frontal gyrus"), ("pt", "pars triangularis"), ("po", "pars opercularis"),
        ("porb", "pars orbitalis"), ("STG", None), ("MTG", "middle temporal gyrus"), ("TP", "temporal pole"),
        ("INS", "insula"), ("RolOp", "Rolandic operculum"), ("PreCG", "precentral gyrus"),
        ("MFG", "middle frontal gyrus"), ("SFG", "superior frontal gyrus"), ("mSFG", "medial superior frontal gyrus"),
        ("SMA", "supplementary motor area"), ("SMG", "supramarginal gyrus"), ("ANG", "angular gyrus"),
        ("PCC", "posterior cingulate cortex"), ("PCUN", "precuneus"), ("CUN", "cuneus"),
        ("pgACC", "pregenual anterior cingulate cortex"), ("HIP", "hippocampus"), ("CAU", "caudate nucleus"),
        ("CB", "cerebellum")]


def abbr_note(C):
    tokens = {t for a in C["abbr"] for t in re.split(r"[\s()]+", str(a)) if t}
    out = []
    for k, v in ABBR:
        if k == "STG":
            if any(re.fullmatch(r"[amp]ST[GS]", t) for t in tokens):
                out.append("a/m/pSTG and a/m/pSTS = anterior/mid/posterior superior temporal gyrus and sulcus")
        elif k in tokens:
            out.append(f"{k} = {v}")
    unknown = sorted(t for t in tokens if t not in {k for k, _ in ABBR} | {"L", "R", "VI", "VIII", "crus", "I"}
                     and not re.fullmatch(r"[amp]ST[GS]", t))
    assert not unknown, f"undefined abbreviations: {unknown}"
    return "; ".join(out)


def f(v, k=2):
    t = f"{v:.{k}f}"
    return (t[1:] if t.startswith("-") and float(t) == 0 else t).replace("-", "−")   # no "−0.000"


def xyz(r):
    return ", ".join(str(v).replace("-", "−") for v in (r.x, r.y, r.z))


def pf(p):
    # 1,000 permutations: the smallest p is 0.001, so it is printed as such, never "< 0.001"
    return f"{p:.3f}"


def h1(v):
    """One decimal, rounding half up from the printed value (24.45 -> 24.5), not Python's binary rounding."""
    return str(Decimal(str(v)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def table1():
    T = pd.read_csv(RES / "table1_studies.csv")
    rows = []
    for r in T.itertuples():
        mark = MERGED_MARK.get(r.unit, "")
        age = f"{h1(r.age_autistic)} / {h1(r.age_comparison)}"
        an = [a.strip() for a in r.analyses.split(",")]
        cell = lambda k: "✓" if k in an else ""  # noqa: E731
        bg = "Null" if "between (null)" in an else cell("between")
        rows.append(f"| {CITE[r.paper]}{mark} | {r.n_autistic} / {r.n_comparison} | {age} | {r.input.capitalize()} | "
                    f"{cell('C1')} | {cell('C2')} | {bg} |")
    cap = ("**Table 1.** Characteristics of included studies. *n* and mean age (years) are shown as autistic / "
           "non-autistic. Studies whose participants overlap, as the studies state, enter each meta-analysis as one "
           "sample: "
           "† Tesink et al. (2009, 2011), one experiment; ‡ Gaffrey et al. (2007) and Shen et al. (2012), the latter "
           "including the ten autistic participants of the former; § Chen et al. (2016) and Fan et al. "
           "(2021), which share fewer than 40% of each group; ¶ Graves et al. (2022) and McCabe et al. (2025), from the "
           "same scanning sessions. Fan et al. (2021) report two age subgroups; their *n* "
           "are summed and their mean ages weighted by *n*. For Lai et al. (2012), 21 controls entered the non-autistic "
           "meta-analysis and the group test compared 12 age-matched controls with the 12 autistic participants scanned "
           "while alert; the autistic map included sedated participants and was not entered.")
    body = "\n".join(["| Study | *n* | Mean age | Modality | Autistic | Non-autistic | Between-group |",
                      "|---|---|---|---|---|---|---|"] + rows)
    return f"[[TABLE|{cap}\n\n{body}]]\n"


MAPNAME = {"intercept": "Intercept", "modality": "Modality", "age": "Age"}


def cluster_rows(C, an, maps):
    rows = []
    for m in maps:
        d = C[(C.analysis == an) & (C["map"] == m)]
        if d.empty:
            rows.append(f"| {MAPNAME[m]} | No significant cluster | | | | | | | |")
            continue
        for r in d.itertuples():
            lo, hi = r.g - 1.96 * r.se, r.g + 1.96 * r.se
            k = 3 if m == "age" else 2
            rows.append(f"| {MAPNAME[m]} | {r.direction} | {r.abbr} | {xyz(r)} | {r.voxels:,} ({r.volume_mm3:,}) "
                        f"| {f(r.sdm_z)} | {f(r.g, k)} [{f(lo, k)}, {f(hi, k)}] | {pf(r.p_tfce_fwe)} | {r.i2_pct:.1f} |")
    return rows


HEAD = ("| Map | Direction | Peak region | Peak MNI | Voxels (mm³) | SDM-*Z* | *g* or coefficient [95% CI] | *p*~FWE~ | I² (%) |",
        "|---|---|---|---|---|---|---|---|---|")
# Table notes: the same sentences in Tables 2 and 3
NOTE_HEAD = ("TFCE family-wise-error *p* < 0.05 (1,000 permutations), at least 10 voxels on a 2-mm grid. Values are at "
             "the cluster peak (largest |SDM-*Z*|). ")
NOTE_EFFECT = ("For the intercept, the effect is Hedges' *g*; for the moderators, it is the coefficient: the difference "
               "in *g* between spoken and written language (modality) or the change in *g* per year of mean age (age). ")


def table_between(C):
    rows = cluster_rows(C, "between", MAPS)
    cap = ("**Table 3.** Clusters of the between-group meta-analysis. Positive values: autistic > non-autistic, or a "
           "moderator shifting the difference toward autistic > non-autistic. " + NOTE_HEAD + NOTE_EFFECT +
           "I² is at the peak. " + abbr_note(C[C.analysis == "between"]) + ".")
    return f"[[TABLE|{cap}\n\n" + "\n".join(list(HEAD) + rows) + "]]\n"


def table_within(C):
    rows = []
    for an, name in (("C1", "Autistic"), ("C2", "Non-autistic")):
        rows.append(f"| **{name}** | | | | | | | | |")
        rows += cluster_rows(C, an, MAPS)
    cap = ("**Table 2.** Clusters of the within-group meta-analyses. " + NOTE_HEAD + NOTE_EFFECT + "I² is at the peak. " +
           abbr_note(C[C.analysis.isin(["C1", "C2"])]) + ".")
    return f"[[TABLE|{cap}\n\n" + "\n".join(list(HEAD) + rows) + "]]\n"


MOD_ORDER = {"intercept": 0, "modality": 1, "age": 2}


def mod_sorted(D, an_col, mod_col):
    """Rows in moderator order (intercept, modality, age) within each analysis, analyses as they appear."""
    first = {a: i for i, a in enumerate(dict.fromkeys(D[an_col]))}
    return (D.assign(_a=D[an_col].map(first), _m=D[mod_col].map(MOD_ORDER))
             .sort_values(["_a", "_m"], kind="stable").drop(columns=["_a", "_m"]))


def tableS1():
    rep = pd.read_csv(DATA / "reports.csv", dtype=str, keep_default_na=False)
    x = rep[rep.status == "excluded"].sort_values(["year", "first_author"])
    rows = [f"| {CITE_EXCLUDED[f'{r.first_author} {r.year}']} | "
            f"{'Database' if 'database' in r.record_source else 'Previous syntheses'} | "
            f"{(r.exclusion_reason[0].upper() + r.exclusion_reason[1:]).replace('fMRI/PET', 'fMRI or PET')} |"
            for r in x.itertuples()]   # Figure 1 wording
    cap = ("**Supplementary Table S1.** Reports excluded at full-text screening, with the primary reason (the first that "
           "applied, in the order of Figure 1) and the source of the record.")
    body = "\n".join(["| Report | Source | Primary reason |", "|---|---|---|"] + rows)
    return f"[[TABLE|{cap}\n\n{body}]]\n"


def tableS1b():
    D = pd.read_csv(DATA / "previous_syntheses.csv", dtype=str, keep_default_na=False)
    D = D[D["found_by_database_search"] == "no"].sort_values("report")   # reports the database search missed
    rows = [f"| {CITE.get(r.report) or CITE_EXCLUDED[r.report]} | "
            f"{'Included' if r.status == 'included' else 'Excluded'} | "
            f"{'; '.join(re.sub(r' (\d{4})$', r' et al., \1', s) for s in r.syntheses.split('; '))} |"
            for r in D.itertuples()]
    cap = ("**Supplementary Table S1b.** The eight reports found only through previous syntheses, with the syntheses that "
           "include or cite each.")
    body = "\n".join(["| Report | Status | Syntheses that include or cite it |", "|---|---|---|"] + rows)
    return f"[[TABLE|{cap}\n\n{body}]]\n"


AN_ORDER = {"C1": 0, "C2": 1, "between": 2}   # autistic, non-autistic, group difference


def tableS2(C):
    """Marginal means at the moderator peaks (results/levels/marginal_means.csv, scripts/sdm_level_maps.py)."""
    M = pd.read_csv(LEVEL_RESULTS / "marginal_means.csv", dtype={"cluster": str})
    M = mod_sorted(M.iloc[M["analysis"].map(AN_ORDER).argsort(kind="stable")], "analysis", "moderator")
    lab = {(r.analysis, r[2], r.cluster.lstrip("+")): r.abbr for r in C.itertuples()}
    group = {"between": "Autistic vs non-autistic", "C1": "Autistic", "C2": "Non-autistic"}
    rows = []
    for r in M.itertuples():
        mod = r.moderator
        k = 3 if mod == "age" else 2
        cl = str(r.cluster).lstrip("+")
        ab = lab.get((r.analysis, mod, cl), r.label)
        def ci(lv):
            return f"{f(getattr(r, lv + '_g'))} [{f(getattr(r, lv + '_lo'))}, {f(getattr(r, lv + '_hi'))}]"
        lv = lambda t: re.sub(r"Pediatric \(age ([\d.]+)\)", r"Pediatric (\1 years)", re.sub(r"Adult \(age ([\d.]+)\)", r"Adult (\1 years)", t))  # noqa: E731
        rows.append(f"| {group[r.analysis]} | {mod.capitalize()} | {ab} | {xyz(r)} | {f(r.coef, k)} | "
                    f"{lv(r.level1_label)} | {ci(r.level1)} | {lv(r.level0_label)} | {ci(r.level0)} |")
    cap = ("**Supplementary Table S2.** Marginal means at the peak of every moderator cluster: the effect (Hedges' *g*, "
           "with 95% CI) that the model predicts at each level of the moderator, with age at its mean for the two "
           "modalities and modality at its mean for the two ages. Age levels are the mean ages of the pediatric (under "
           "18 years) and the adult samples of each meta-analysis. In the between-group rows, *g* is the autistic − "
           "non-autistic difference. The coefficient is that of the moderator map: per year for age, otherwise the "
           "difference between the levels.")
    body = "\n".join(["| Meta-analysis | Moderator | Peak region | Peak MNI | Coefficient | Level | *g* [95% CI] | Level | *g* [95% CI] |",
                      "|---|---|---|---|---|---|---|---|---|"] + rows)
    return f"[[TABLE|{cap}\n\n{body}]]\n"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    C = pd.read_csv(RES / "clusters.csv", dtype={"cluster": str})
    for name, txt in (("TableS1", tableS1()), ("TableS1b", tableS1b()), ("Table1", table1()),
                      ("Table3", table_between(C)), ("Table2", table_within(C)), ("TableS2", tableS2(C))):
        (OUT / f"{name}.md").write_text(txt.replace("'", "’"))   # typographic apostrophes (no code in tables)
        print(name, len(txt.splitlines()), "lines")


if __name__ == "__main__":
    main()
