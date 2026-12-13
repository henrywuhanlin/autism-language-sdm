"""Numbers the text of the paper cites that no table holds.

From sdm_output/ and results/paper/clusters.csv, maxima.csv (scripts/ms_results.py):
- coverage of each within-group intercept map: share of SDM's analysis mask (sdm_mask.nii.gz) that is significant,
  and the left-hemisphere share (x < 0) of it;
- per cluster: the model's studies with a reported peak within 10 mm of the cluster peak (the coordinate), and, for
  the studies near the cluster (clusters.csv), their age group (mean age < 18 or >= 18 years) and modality (spoken
  share >= 0.5 or below);
- per local maximum of the between-group intercept clusters: the studies with a peak within 10 mm of it, so that the
  text can say how many maxima one study accounts for;
- per between-group cluster: its voxels inside the within-group activation maps (the positive C1 and C2 intercept
  maps) and, for a moderator cluster, inside each cluster of the between-group intercept map.

Writes results/paper/text_numbers.json and text_numbers_digest.txt (the digest, also printed).
Usage: python scripts/ms_text_numbers.py
"""
import json
import sys
from pathlib import Path

import nibabel as nb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import ANALYSES, MODEL, PAPER, RUN  # noqa: E402
from sdm_level_maps import cluster_masks  # noqa: E402
from sdm_report import HYP, THR, read_peaks  # noqa: E402

NEAR = 10.0


def model_table(an):
    t = pd.read_csv(RUN / an / "sdm_table.txt", sep="\t").dropna(subset=MODEL)
    return t.set_index("study")


def near_point(peaks, xyz):
    out = []
    for s, a in sorted(peaks.items()):
        if len(a):
            d = np.linalg.norm(a[:, :3] - np.array(xyz, float), axis=1)
            if d.min() <= NEAR:
                i = int(d.argmin())
                out.append(dict(study=s, mm=round(float(d[i]), 1), t=float(a[i, 3])))
    return out


def main():
    C = pd.read_csv(PAPER / "clusters.csv", dtype={"cluster": str})
    X = pd.read_csv(PAPER / "maxima.csv", dtype={"cluster": str})
    out = dict(coverage={}, clusters=[], between_maxima=[], between_overlap=[])
    for an in ("C1", "C2"):
        mask = nb.load(str(RUN / an / "sdm_mask.nii.gz"))
        m = mask.get_fdata() > 0
        pos = nb.load(str(RUN / an / "analysis_intercept" / f"intercept_{THR}.nii.gz")).get_fdata() != 0
        ijk = np.argwhere(pos)
        x = nb.affines.apply_affine(mask.affine, ijk)[:, 0]
        out["coverage"][an] = dict(share_of_mask=float(pos.sum() / m.sum()), left_share=float((x < 0).mean()),
                                   voxels=int(pos.sum()), mask_voxels=int(m.sum()))
    for an in ANALYSES:
        T = model_table(an)
        peaks = {k: v for k, v in read_peaks(RUN / an).items() if k in T.index}
        for r in C[C.analysis == an].itertuples():
            near_names = [s.split(" (")[0].replace(" ", "_") for s in str(r.studies_near).split("; ")
                          if s and s != "nan"]
            ages = [float(T.loc[s, "age"]) for s in near_names if s in T.index]
            mods = [float(T.loc[s, "modality"]) for s in near_names if s in T.index]
            out["clusters"].append(dict(
                analysis=an, map=r[2], cluster=r.cluster, abbr=r.abbr, xyz=[r.x, r.y, r.z], voxels=r.voxels,
                volume_mm3=r.volume_mm3, n_near_cluster=r.n_studies_near,
                near_cluster_under18=sum(a < 18 for a in ages), near_cluster_adult=sum(a >= 18 for a in ages),
                near_cluster_spoken=sum(v >= 0.5 for v in mods), near_cluster_written=sum(v < 0.5 for v in mods),
                near_peak=near_point(peaks, (r.x, r.y, r.z))))
        if an == "between":
            for r in X[(X.analysis == an) & (X["map"] == "intercept")].itertuples():
                out["between_maxima"].append(dict(cluster=r.cluster, maximum=r.maximum, xyz=[r.x, r.y, r.z],
                                                  abbr=r.abbr, sdm_z=r.sdm_z,
                                                  near=[d["study"] for d in near_point(peaks, (r.x, r.y, r.z))]))
    # between-group clusters against the within-group activation maps and the between-group intercept clusters
    act = np.logical_or.reduce([nb.load(str(RUN / an / "analysis_intercept" / f"intercept_{THR}.nii.gz")).get_fdata() != 0
                                for an in ("C1", "C2")])
    maps = {h: cluster_masks(RUN / "between" / f"analysis_{h}" / f"{h}_{THR}.nii.gz",
                             RUN / "between" / f"analysis_{h}" / f"{h}_{THR}_neg.nii.gz") for h in HYP}
    for h in HYP:
        for cl, m in maps[h].items():
            out["between_overlap"].append(dict(
                map=h, cluster=cl, voxels=int(m.sum()), in_within_activation=int((m & act).sum()),
                in_between_intercept=None if h == "intercept" else
                {k: int((m & b).sum()) for k, b in maps["intercept"].items() if (m & b).any()}))
    (PAPER / "text_numbers.json").write_text(json.dumps(out, indent=1))
    # digest
    D = [f"{an} intercept: {c['share_of_mask']:.1%} of the mask, {c['left_share']:.1%} of it left"
         for an, c in out["coverage"].items()]
    for c in out["clusters"]:
        D.append(f"{c['analysis']:8s} {c['map']:10s} {c['cluster']:>3s} {c['abbr']:12s} {c['volume_mm3']:>7,} mm3 "
                 f"near cluster {c['n_near_cluster']:>2} (<18 {c['near_cluster_under18']}, adult {c['near_cluster_adult']}; "
                 f"spoken {c['near_cluster_spoken']}, written {c['near_cluster_written']}); near peak: "
                 + ", ".join(f"{d['study']} ({d['mm']:.0f} mm, t {d['t']:.1f})" for d in c["near_peak"]))
    for cl, g in pd.DataFrame(out["between_maxima"]).groupby("cluster"):
        cnt = pd.Series([s for n in g.near for s in n]).value_counts()
        D.append(f"between intercept {cl}: {len(g)} maxima; studies near most maxima: "
                 + ", ".join(f"{s} {n}" for s, n in cnt.head(4).items()))
    for c in out["between_overlap"]:
        D.append(f"between {c['map']:10s} {c['cluster']:>3s} {c['voxels']:>5} voxels, {c['in_within_activation']:>5} in the "
                 "within-group activation maps" + ("" if c["in_between_intercept"] is None else ", in between intercept: "
                 + (", ".join(f"{k} {v}" for k, v in c["in_between_intercept"].items()) or "none")))
    (PAPER / "text_numbers_digest.txt").write_text("\n".join(D) + "\n")
    print("\n".join(D))


if __name__ == "__main__":
    main()
