"""Results of the linear model (modality + age) for the paper.

Reads sdm_output/<analysis> (between, C1, C2) and writes results/paper/:
- clusters.csv: one row per cluster of the intercept and moderator maps (TFCE FWE p < .05, >= 10 voxels), labelled
  at the peak with scripts/ms_labels.py (AAL3, HCP-MMP1 deciding the STS); the number of model studies with a reported
  peak in the cluster or within 10 mm of it, and their names.
- maxima.csv: every local maximum (>= 8 mm apart), labelled the same way.
- peak_stats.csv: g, SE, I², Egger and excess-significance tests at the intercept peaks (from
  results/sdm/<analysis>/peak_stats.csv, written by scripts/sdm_report.py from SDM's extract and bias outputs).
- age_slopes_at_between_peaks.csv: the C1 and C2 age slopes, with 95% CI, at the peaks of the between-group age
  clusters, read from the SDM maps (descriptive).
- c1_c2_moderators.csv: the C1 and C2 moderator coefficients side by side at every C1/C2 moderator cluster peak
  (descriptive: a coefficient significant in one group and not the other is not a group difference).

The SE at a voxel is |g / SDM-Z|. The linear model leaves out studies with a missing moderator, so the studies listed
near a cluster are those of the model (studies_dropped lists any left out).

Usage: python scripts/ms_results.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
from atlas_tools import world  # noqa: E402
from config import ANALYSES, MODEL, PAPER as OUT, ROOT, RUN, SDM_RESULTS  # noqa: E402
from ms_labels import Labeller  # noqa: E402
from sdm_report import load_maps, read_peaks  # noqa: E402

HYPS = ["intercept"] + MODEL
NAME = {"intercept": "intercept", "modality": "modality", "age": "age"}
DIRECTION = {
    ("between", "intercept"): ("autistic > non-autistic", "non-autistic > autistic"),
    ("C1", "intercept"): ("activation", "deactivation"), ("C2", "intercept"): ("activation", "deactivation"),
    # the between-group moderators change the group difference, not activation
    ("between", "modality"): ("difference higher for spoken language", "difference higher for written language"),
    ("between", "age"): ("difference rises with age", "difference falls with age"),
    "modality": ("higher for spoken language", "higher for written language"),
    "age": ("increases with age", "decreases with age"),
}
MIN_DIST, NEAR = 8.0, 10.0


def direction(an, hyp, sign):
    d = DIRECTION.get((an, hyp)) or DIRECTION[hyp]
    return d[0 if sign > 0 else 1]


def near_studies(m, aff, peaks):
    """Model studies with a reported peak in the cluster mask m or within NEAR mm: [(study, t, mm)]."""
    dt = ndimage.distance_transform_edt(~m, sampling=np.abs(np.diag(aff)[:3]))
    inv, out = np.linalg.inv(aff), []
    for study, a in sorted(peaks.items()):
        if not len(a):
            continue
        ijk = np.round((inv @ np.c_[a[:, :3], np.ones(len(a))].T).T[:, :3]).astype(int)
        ok = np.all((ijk >= 0) & (ijk < m.shape), axis=1)
        d = np.full(len(a), np.inf)
        d[ok] = dt[tuple(ijk[ok].T)]
        if d.min() <= NEAR:
            i = int(d.argmin())
            out.append((study, a[i, 3], float(d[i])))
    return out


def tfmt(t):
    return ("p" if t > 0 else "n") if np.isinf(t) else f"t = {t:.1f}"


def analyse(an, L):
    run = RUN / an
    table = pd.read_csv(run / "sdm_table.txt", sep="\t")
    used = table.dropna(subset=[c for c in MODEL if c in table])
    dropped = sorted(set(table["study"]) - set(used["study"]))
    peaks = {k: v for k, v in read_peaks(run).items() if k in set(used["study"])}
    C, X, maps = [], [], {}
    for hyp in HYPS:
        M = load_maps(run, hyp)
        maps[hyp] = M
        aff = M["img"].affine
        vox = int(round(abs(np.linalg.det(aff[:3, :3]))))
        for s, sign in (("pos", 1), ("neg", -1)):
            lab, _ = ndimage.label(M[s] != 0, structure=np.ones((3, 3, 3)))
            sizes = np.bincount(lab.ravel())[1:]
            for rank, k in enumerate(np.argsort(-sizes) + 1, 1):
                m = lab == k
                sz = sign * M["z"]
                av = np.where(m, sz, -np.inf)
                cand = np.argwhere(m & (av == ndimage.maximum_filter(av, size=3)))
                cand = cand[np.argsort(-sz[tuple(cand.T)], kind="stable")]
                kept = []
                for c in cand:
                    w = world(aff, c[None])[0]
                    if all(np.linalg.norm(w - q) >= MIN_DIST for q, _ in kept):
                        kept.append((w, tuple(c)))
                cl = f"{'+' if sign > 0 else '-'}{rank}"
                for i, (w, c) in enumerate(kept, 1):
                    lb = L.label(w)
                    X.append(dict(analysis=an, map=NAME[hyp], direction=direction(an, hyp, sign), cluster=cl,
                                  maximum=i, x=int(round(w[0])), y=int(round(w[1])), z=int(round(w[2])),
                                  sdm_z=M["z"][c], g=M["g"][c], se=abs(M["g"][c] / M["z"][c]),
                                  p_tfce_fwe=M[f"p_{s}"][c], i2_pct=M["h_i2"][c], **lb))
                top = X[-len(kept)]
                near = near_studies(m, aff, peaks)
                C.append(dict(analysis=an, map=NAME[hyp], direction=top["direction"], cluster=cl,
                              voxels=int(m.sum()), volume_mm3=int(m.sum()) * vox, x=top["x"], y=top["y"], z=top["z"],
                              sdm_z=top["sdm_z"], g=top["g"], se=top["se"], p_tfce_fwe=top["p_tfce_fwe"],
                              i2_pct=top["i2_pct"], label=top["label"], abbr=top["abbr"], aal3=top["aal3"],
                              hcp=top["hcp"], sts_pct=top["sts_pct"], n_maxima=len(kept),
                              n_studies_near=len(near),
                              studies_near="; ".join(f"{st.replace('_', ' ')} ({tfmt(t)}, {d:.0f} mm)" for st, t, d in near),
                              studies_in_model=len(used), studies_dropped="; ".join(dropped)))
    return C, X, maps, used


def at(M, xyz):
    ijk = np.round(np.linalg.inv(M["img"].affine) @ np.r_[xyz, 1])[:3].astype(int)
    g, z = M["g"][tuple(ijk)], M["z"][tuple(ijk)]
    se = abs(g / z) if z != 0 else np.nan
    return g, se, z


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    L = Labeller()
    C, X, maps, used = [], [], {}, {}
    for an in ANALYSES:
        c, x, maps[an], used[an] = analyse(an, L)
        C += c
        X += x
        print(f"{an}: {len(used[an])} studies in the model; {len(c)} clusters")
    C, X = pd.DataFrame(C), pd.DataFrame(X)
    C.to_csv(OUT / "clusters.csv", index=False)
    X.to_csv(OUT / "maxima.csv", index=False)
    ps = pd.concat([pd.read_csv(SDM_RESULTS / an / "peak_stats.csv") for an in ANALYSES])
    ps = ps[ps["map"] == "intercept"]
    for an in ANALYSES:  # the intercept extracts must use the model's studies
        assert (ps.loc[ps.analysis == an, "studies"] == len(used[an])).all(), an
    ps.to_csv(OUT / "peak_stats.csv", index=False)

    # C1 and C2 age slopes at the between-group age peaks (descriptive)
    rows = []
    for r in C[(C.analysis == "between") & (C["map"] == "age")].itertuples():
        row = dict(cluster=r.cluster, x=r.x, y=r.y, z=r.z, label=r.label, abbr=r.abbr)
        for an in ANALYSES:
            g, se, z = at(maps[an]["age"], (r.x, r.y, r.z))
            row.update({f"{an}_g": g, f"{an}_lo": g - 1.96 * se, f"{an}_hi": g + 1.96 * se, f"{an}_z": z})
        rows.append(row)
    pd.DataFrame(rows).to_csv(OUT / "age_slopes_at_between_peaks.csv", index=False)

    # C1/C2 moderators side by side (descriptive)
    rows = []
    for r in C[C.analysis.isin(["C1", "C2"]) & (C["map"] != "intercept")].itertuples():
        hyp = {v: k for k, v in NAME.items()}[r[2]]
        row = dict(moderator=r[2], found_in=f"{r.analysis} {r.cluster}", direction=r.direction, x=r.x, y=r.y, z=r.z,
                   voxels=r.voxels, p_tfce_fwe=r.p_tfce_fwe, label=r.label, abbr=r.abbr)
        for an in ("C1", "C2"):
            g, se, z = at(maps[an][hyp], (r.x, r.y, r.z))
            row.update({f"{an}_g": g, f"{an}_lo": g - 1.96 * se, f"{an}_hi": g + 1.96 * se})
        rows.append(row)
    pd.DataFrame(rows).to_csv(OUT / "c1_c2_moderators.csv", index=False)
    print(f"-> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
