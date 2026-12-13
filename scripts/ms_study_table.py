"""Table 1 (included studies) and the numbers of Section 3.1.

Sources: data/reports.csv (the 45 included reports), data/samples.csv (samples per report), data/contrasts.csv (n and
mean age per contrast, in years, with subgroup ages combined; the meta-analyses each contrast entered) and the SDM
tables of sdm_output/. A report's n is that of its analysed sample (the sum of its subgroups where it reports separate
subgroup samples: Fan 2021), its age the n-weighted mean over subgroups. A report enters an SDM analysis through its
sample unit (merged reports share one unit); a unit counts only if the linear model kept it (all moderators present).

Writes results/paper/: table1_studies.csv, study_summary.json.
Usage: python scripts/ms_study_table.py
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import DATA, MODEL, PAPER as OUT, RUN  # noqa: E402

# data/reports.csv keys first authors without punctuation, with initials where two share a surname; the tables use
# the printed surname
AUTHOR = {"DoyleThomas": "Doyle-Thomas", "LinHT": "Lin", "LinIF": "Lin", "OBrien": "O'Brien",
          "ScottVanZeeland": "Scott-Van Zeeland"}


def sdm_name(unit_label):
    """Study name of a unit in the SDM tables (as scripts/build_sdm_inputs.py writes it)."""
    return re.sub(r"[^A-Za-z0-9]+", "_", unit_label).strip("_")


def unit_tables(c):
    """Per analysis: unit -> row of the SDM table (study, n1, n2, modality, age, null)."""
    units = {sdm_name(lab): u for u, lab in c[["unit", "unit_label"]].drop_duplicates().itertuples(index=False)}
    out = {}
    for an in ("C1", "C2", "between"):
        t = pd.read_csv(RUN / an / "sdm_table.txt", sep="\t")
        t["unit"] = t["study"].map(units)
        t = t.dropna(subset=MODEL)  # the linear model's studies
        assert t["unit"].notna().all(), an
        t["null"] = [(RUN / an / f"{s}.no_peaks.txt").exists() for s in t["study"]]
        out[an] = t.set_index("unit")
    return out


def level(v, one, zero):
    if v == 1:
        return one
    if v == 0:
        return zero
    return f"mixed ({v:.2f})"


def main():
    rep = pd.read_csv(DATA / "reports.csv", dtype={"report_id": str})
    inc = rep[rep.status == "included"]
    samples = pd.read_csv(DATA / "samples.csv", dtype={"report_id": str})
    c = pd.read_csv(DATA / "contrasts.csv", dtype={"report_id": str}, keep_default_na=False,
                    na_values={k: [""] for k in ("n_autistic", "n_comparison", "age_autistic", "age_comparison")})
    U = unit_tables(c)
    rows = []
    for p in inc.itertuples():
        pid = p.report_id
        cc = c[c.report_id == pid]
        unit = cc["unit"].iloc[0]
        assert (cc["unit"] == unit).all(), pid
        if samples.loc[samples.report_id == pid, "sample"].nunique() > 1:  # subgroups (Fan 2021): sum n, n-weighted age
            g = cc.drop_duplicates(["n_autistic", "n_comparison", "age_autistic", "age_comparison"])
            na, nc = int(g.n_autistic.sum()), int(g.n_comparison.sum())
            aa = float((g.n_autistic * g.age_autistic).sum() / na)
            ac = float((g.n_comparison * g.age_comparison).sum() / nc)
        else:
            k = cc.n_autistic.idxmax()
            na, nc = int(cc.n_autistic.max()), int(cc.n_comparison.max())
            aa, ac = float(cc.loc[k, "age_autistic"]), float(cc.loc[k, "age_comparison"])
        sdm = cc[cc.used_in != ""]
        analyses = []
        for an, lab in (("C1", "C1"), ("C2", "C2"), ("between", "between")):
            if unit in U[an].index:
                analyses.append(lab + (" (null)" if an == "between" and U[an].loc[unit, "null"] else ""))
        spoken = float((sdm.modality == "spoken").mean())
        rows.append(dict(PaperID=pid, paper=f"{AUTHOR.get(p.first_author, p.first_author)} {p.year}", year=int(p.year),
                         unit=unit, merged=unit.startswith("M_"), imaging=p.imaging, n_autistic=na, n_comparison=nc,
                         age_autistic=aa, age_comparison=ac, input=level(spoken, "spoken", "written"),
                         analyses=", ".join(analyses)))
    T = pd.DataFrame(rows).sort_values(["year", "paper"]).reset_index(drop=True)
    T.to_csv(OUT / "table1_studies.csv", index=False)

    # Section 3.1 numbers
    units = sorted(set(U["C1"].index) | set(U["C2"].index) | set(U["between"].index))
    assert set(units) == set(T.unit), "included reports and SDM units differ"
    nU = c[c.unit.isin(units)].groupby("unit").agg(na=("n_autistic", "max"), nc=("n_comparison", "max"))
    S = dict(papers=len(T), samples=len(units), fmri=int((T.imaging == "fMRI").sum()), pet=int((T.imaging == "PET").sum()),
             years=[int(T.year.min()), int(T.year.max())], n_autistic=int(nU.na.sum()), n_comparison=int(nU.nc.sum()),
             merged={u: sorted(T.loc[T.unit == u, "paper"]) for u in units if u.startswith("M_")})
    for an, t in U.items():
        peaks = 0
        for s in t["study"]:
            f = list((RUN / an).glob(f"{s}.*_mni.txt"))
            peaks += sum(1 for line in f[0].read_text().splitlines() if line.strip()) if f else 0
        S[an] = dict(studies=len(t), with_peaks=int((~t["null"]).sum()), null=int(t["null"].sum()), peaks=peaks,
                     n1=int(t.n1.sum()), n2=int(t.n2.sum()) if "n2" in t else None,
                     age_mean=float(t.age.mean()), age_sd=float(t.age.std()), age_min=float(t.age.min()),
                     age_max=float(t.age.max()), age_median=float(t.age.median()),
                     under18=int((t.age < 18).sum()), age_gap=[float(t.age[t.age < 18].max()), float(t.age[t.age >= 18].min())],
                     spoken=int((t.modality == 1).sum()), written=int((t.modality == 0).sum()),
                     modality_mixed=int(((t.modality > 0) & (t.modality < 1)).sum()),
                     corr=dict(mod_age=float(np.corrcoef(t.modality, t.age)[0, 1])))
    (OUT / "study_summary.json").write_text(json.dumps(S, indent=1))
    print(json.dumps(S, indent=1))


if __name__ == "__main__":
    main()
