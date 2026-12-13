"""SDM-PSI inputs of the three meta-analyses from the coded data.

Reads data/reports.csv, data/contrasts.csv and data/peaks.csv; writes sdm_input/{between,C1,C2}/ with sdm_table.txt
(study, n1[, n2], t_thr, modality, age) and one peak file per study (Study.<software>_mni.txt, lines x,y,z,t, or
Study.no_peaks.txt for a null study).

Rules:
- Units: one per sample; reports of one sample are merged into one unit (data column `unit`). A unit's n is the largest
  n among its contrasts, its age that of the contrast with the largest n.
- Scope: whole-brain contrasts only (scope = whole).
- Within-group meta-analyses (C1 autistic, C2 non-autistic; contrast types C1 and C2): a contrast is usable when it has
  peaks or is a stated null; a unit whose only significant contrasts lack coordinates is left out.
- Between-group meta-analysis: a group test (C3 autistic > non-autistic with C4 non-autistic > autistic) enters when
  both directions are settled (peaks, or a null the report states for that direction); C3 peaks enter with positive t,
  C4 peaks with negative t; a unit with only null tests enters as a null study (no_peaks).
- Statistics: t as printed (sign by direction); Z -> t (df n - 1, or n1 + n2 - 2); F(1, df) -> sqrt(F); no statistic
  or an infinite one -> 'p'/'n' (SDM-PSI estimates the effect from the threshold). Identical coordinates within a unit
  enter once.
- t_thr: from the cluster-forming or voxel-level p (SPM and FSL one-tailed, AFNI and BrainVoyager two-tailed); p = .001
  for voxel-level FWE/FDR correction or an unstated threshold; never above the smallest printed t.
- Moderators: modality (spoken = 1, written = 0) as the proportion of a unit's contributing contrasts; age in years
  (C1 autistic mean, C2 non-autistic mean, between-group the n-weighted mean of both groups).
- Coordinates: coords.py (MNI as printed; Talairach by Lancaster per software, Brett where the report used mni2tal);
  peak files labelled spm_mni / fsl_mni / other_mni by software.

Usage: python scripts/build_sdm_inputs.py
"""
import re
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import coords  # noqa: E402
from config import ANALYSES, DATA, SDM_INPUT as OUT  # noqa: E402


def num(v):
    try:
        x = float(v)
        return x if np.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def norm(s):
    return re.sub(r"\s+", " ", str(s or "")).strip().lower()


def sdm_label(paper):
    return {"spm": "spm_mni", "fsl": "fsl_mni"}.get(coords.software_family(paper["software"]), "other_mni")


def two_tailed(paper):
    s = norm(paper["software"])
    return "afni" in s or "brain voyager" in s or "brainvoyager" in s


def threshold_t(c, paper, df):
    """t_thr for one contrast."""
    corr = norm(c["correction"])
    texts = [norm(c["cluster_forming_p"]), norm(c["voxel_p"])]
    if corr in ("fwe", "fdr"):
        return float(stats.t.isf(0.001, df)), "voxel-level FWE/FDR: p = .001"
    for t in texts:
        if not t or t in ("none", "n/a", "not stated"):
            continue
        m = re.search(r"\bt\s*[>=]\s*(\d+(?:\.\d+)?)", t)
        if m:
            return float(m.group(1)), f"t > {m.group(1)} as stated"
        m = re.search(r"\bz\s*[>=]\s*(\d+(?:\.\d+)?)", t)
        if m:
            p = float(stats.norm.sf(float(m.group(1))))
            return float(stats.t.isf(p, df)), f"z > {m.group(1)} (p = {p:.4f})"
        m = re.search(r"(?<![\d.])(0?\.\d+|\d\.\d+e-\d+)", t)
        if m and float(m.group(1)) < 0.5:
            p = float(m.group(1))
            if two_tailed(paper):
                return float(stats.t.isf(p / 2, df)), f"p = {p:g} two-tailed"
            return float(stats.t.isf(p, df)), f"p = {p:g} one-tailed"
    return float(stats.t.isf(0.001, df)), "not stated: p = .001"


def to_t(p, df, sign):
    """t value for an SDM peak line, or None for p/n."""
    v, kind = num(p["stat"]), str(p["stat_type"] or "").strip()
    if v is None:
        return None
    if kind == "t":
        return sign * abs(v)
    if kind == "Z":
        return sign * float(stats.t.isf(stats.norm.sf(abs(v)), df))
    if kind == "F":
        return sign * float(np.sqrt(abs(v)))
    return None


def load():
    read = lambda f: pd.read_csv(DATA / f, dtype=str, keep_default_na=False)  # noqa: E731
    papers = read("reports.csv").set_index("report_id").to_dict("index")
    peaks = defaultdict(list)
    for p in read("peaks.csv").to_dict("records"):
        paper = papers[p["report_id"]]
        xyz = [num(p[k]) for k in ("x", "y", "z")]
        mni, _ = coords.to_mni(xyz, p["space"], paper["tal2mni_software"] or paper["software"], paper["conversion_stated"])
        mni = np.round(mni, 2)
        assert np.allclose(mni, [float(p[k]) for k in ("x_mni", "y_mni", "z_mni")]), p
        peaks[(p["report_id"], p["contrast"])].append(dict(p=p, mni=mni))
    rows = []
    for c in read("contrasts.csv").to_dict("records"):
        rows.append(dict(pid=c["report_id"], unit=c["unit"], label=c["unit_label"], c=c, paper=papers[c["report_id"]],
                         na=num(c["n_autistic"]), nc=num(c["n_comparison"]), age_a=num(c["age_autistic"]),
                         age_c=num(c["age_comparison"]), mod=c["modality"], peaks=peaks[(c["report_id"], c["contrast"])],
                         use=[]))
    return rows


def main():
    rows = load()
    by_unit, label = defaultdict(list), {}
    for r in rows:
        by_unit[r["unit"]].append(r)
        label[r["unit"]] = r["label"]
    if OUT.exists():
        shutil.rmtree(OUT)
    excluded = defaultdict(list)
    summary = []

    for an in ANALYSES:
        folder = OUT / an
        folder.mkdir(parents=True)
        table = []
        for uid in sorted(by_unit, key=lambda u: label[u]):
            urs = [r for r in by_unit[uid] if r["c"]["scope"] == "whole"]
            if an in ("C1", "C2"):
                rs = [r for r in urs if r["c"]["type"] == an]
                if not rs:
                    continue
                usable = [r for r in rs if r["peaks"] or r["c"]["any_significant_voxel"] == "N"]
                if not usable:
                    excluded[an].append(f"{label[uid]}: significant {an} maps without coordinates only")
                    continue
                if any(r["c"]["any_significant_voxel"] == "Y" and not r["peaks"] for r in rs) and not any(r["peaks"] for r in usable):
                    excluded[an].append(f"{label[uid]}: nulls plus a significant map without coordinates")
                    continue
                n1 = max((r["na"] if an == "C1" else r["nc"]) or 0 for r in usable)
                df = max(n1 - 1, 1)
                sign = {r["c"]["contrast"]: 1 for r in usable}
                age = next((r["age_a"] if an == "C1" else r["age_c"] for r in sorted(usable, key=lambda r: -((r["na"] if an == "C1" else r["nc"]) or 0))), None)
            else:
                tests, settled = defaultdict(dict), []
                for r in urs:
                    if r["c"]["type"] in ("C3", "C4"):
                        key = (r["pid"], r["c"]["experiment"], norm(r["c"]["comparison_group"]),
                               norm(r["c"]["condition_1"]), norm(r["c"]["condition_0"]))
                        tests[key][r["c"]["type"]] = r
                # Pair a lone C3 with a lone C4 of the same experiment, comparison group and condition_1
                # (the two directions of one test sometimes carry slightly different condition_0 text).
                singles = {k: v for k, v in tests.items() if len(v) == 1}
                for k3, v3 in list(singles.items()):
                    if "C3" not in v3 or k3 not in tests:
                        continue
                    for k4, v4 in list(singles.items()):
                        if "C4" in v4 and k4 in tests and k4[:4] == k3[:4]:
                            tests[k3]["C4"] = v4["C4"]
                            del tests[k4]
                            break
                for key, pair in tests.items():
                    def state(r, t):
                        if r is None:
                            return "missing"
                        if r["peaks"]:
                            return "peaks"
                        if r["c"]["any_significant_voxel"] == "N":
                            dirs = norm(r["c"]["directions_tested"])
                            return "null" if dirs in ("both", t.lower()) else "missing"
                        return "no_coordinates"
                    st = [state(pair.get(t), t) for t in ("C3", "C4")]
                    if all(s in ("peaks", "null") for s in st):
                        settled += [pair[t] for t in ("C3", "C4")]
                    else:
                        excluded["between (tests)"].append(f"{label[uid]}: {key[1]} '{key[3][:40]}' C3 {st[0]}, C4 {st[1]}")
                if not settled:
                    if tests:
                        excluded["between"].append(f"{label[uid]}: no group test with both directions settled")
                    continue
                usable = settled
                n1 = max(r["na"] or 0 for r in usable)
                n2 = max(r["nc"] or 0 for r in usable)
                df = max(n1 + n2 - 2, 1)
                sign = {r["c"]["contrast"]: (1 if r["c"]["type"] == "C3" else -1) for r in usable}
                big = max(usable, key=lambda r: (r["na"] or 0) + (r["nc"] or 0))
                age = ((big["na"] * big["age_a"] + big["nc"] * big["age_c"]) / (big["na"] + big["nc"])
                       if big["age_a"] is not None and big["age_c"] is not None and big["na"] and big["nc"] else big["age_a"])
            # peaks, thresholds, moderators
            lines, seen, thr, printed_t = [], set(), [], []
            paper = usable[0]["paper"]
            for r in usable:
                r["use"].append(an)
                thr.append(threshold_t(r["c"], r["paper"], df))
                for p in r["peaks"]:
                    key = tuple(np.round(p["mni"], 1))
                    if key in seen:
                        continue
                    seen.add(key)
                    t = to_t(p["p"], df, sign[r["c"]["contrast"]])
                    x, y, z = p["mni"]
                    if t is None:
                        lines.append(f"{x:.2f},{y:.2f},{z:.2f},{'p' if sign[r['c']['contrast']] > 0 else 'n'}")
                    else:
                        printed_t.append(abs(t))
                        lines.append(f"{x:.2f},{y:.2f},{z:.2f},{t:.3f}")
            t_thr, rule = min(thr)
            if printed_t and min(printed_t) < t_thr:
                t_thr, rule = min(printed_t), f"lowered to smallest printed t ({rule})"
            name = re.sub(r"[^A-Za-z0-9]+", "_", label[uid]).strip("_")
            fn = folder / (f"{name}.no_peaks.txt" if not lines else f"{name}.{sdm_label(paper)}.txt")
            fn.write_text("\n".join(lines) + ("\n" if lines else ""))
            mods = [1.0 if r["mod"] == "spoken" else 0.0 for r in usable]
            row = dict(study=name, n1=int(n1), t_thr=round(t_thr, 3), modality=round(float(np.mean(mods)), 3),
                       age=None if age is None else round(age, 2), n_peaks=len(lines))
            if an == "between":
                row["n2"] = int(n2)
            table.append(row)
        cols = ["study", "n1"] + (["n2"] if an == "between" else []) + ["t_thr", "modality", "age"]
        with open(folder / "sdm_table.txt", "w") as f:
            f.write("\t".join(cols) + "\n")
            for r in table:
                f.write("\t".join("NA" if r[c] is None else str(r[c]) for c in cols) + "\n")
        summary.append(f"{an}: {len(table)} studies, {sum(1 for r in table if r['n_peaks'])} with peaks, "
                       f"{sum(1 for r in table if not r['n_peaks'])} null, {sum(r['n_peaks'] for r in table)} peaks")

    # The contrasts entered must be those data/contrasts.csv lists in used_in.
    for r in rows:
        assert sorted(r["use"]) == sorted(u for u in r["c"]["used_in"].split("; ") if u), (r["pid"], r["c"]["contrast"])
    print("\n".join(summary))
    for an, items in excluded.items():
        print(f"\nLeft out ({an}): " + "; ".join(items))


if __name__ == "__main__":
    main()
