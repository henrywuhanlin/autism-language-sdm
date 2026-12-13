"""Level maps and marginal means at the moderator clusters of the linear model.

Follow-up of the significant moderator main effects, in the manner of estimated marginal means. For each moderator
with a TFCE FWE cluster in an analysis, the model's prediction at each level with the other moderator at its sample
mean (level fits: scripts/build_level_inputs.py, sdm_output_levels/):
- whole-brain level maps, thresholded uncorrected at voxel p < .001 and 10 voxels (26-connected), descriptive: SDM-PSI's
  permutations do not accept hypotheses that combine the intercept with a predictor. The maps are thresholded here from
  SDM's uncorrected p maps (uncorrp, uncorrp_neg: 1 - p, one-tailed, equal to the normal p of SDM-Z), not with SDM's
  `threshold` command, which rounds its cutoff 1 - p to three decimals and so tests `uncorrp >= 1.000` for any p below
  .001. The same thresholding at p < .005 must reproduce SDM's own p < .005 maps (run_sdm.sh), which is checked.
- marginal means at every FWE moderator cluster: g and 95% CI of each level at the cluster peak (from the level fits'
  g and variance maps), the mean g of each level over the cluster's voxels (descriptive, no CI), and the moderator
  coefficient with its FWE p from the linear model.
Age levels are predictions at the mean age of the pediatric (< 18) and the adult (>= 18) studies of each analysis.

Reads sdm_output_levels/<analysis>, sdm_input_levels/<analysis>/levels_detail.csv, sdm_output/<analysis> and
results/sdm/<analysis>/clusters.csv (scripts/sdm_report.py); writes results/levels/: level_clusters.csv,
level_maxima.csv (clusters and local maxima of the level maps; p uncorrected) and marginal_means.csv.

Usage: python scripts/sdm_level_maps.py
"""
import sys
from pathlib import Path

import nibabel as nb
import numpy as np
import pandas as pd
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import ANALYSES, LEVEL_RESULTS as OUT, LEVEL_RUN, ROOT, RUN, SDM_INPUT_LEVELS, SDM_RESULTS  # noqa: E402
from atlas_tools import load_atlases  # noqa: E402
from sdm_report import THR, UNC, clusters, load_maps, read_peaks  # noqa: E402

LEVEL_P, LEVEL_K = 0.001, 10  # uncorrected voxel threshold and cluster extent of the level maps
LEVEL_PAIR = {"modality": ("spoken", "written"), "age": ("pediatric", "adult")}


def threshold(onem_p, p, k=10):
    """Voxels with p < `p` (from a 1 - p map) in 26-connected clusters of at least k voxels."""
    lab, n = ndimage.label(onem_p >= 1 - p, structure=np.ones((3, 3, 3)))
    sizes = np.bincount(lab.ravel())
    keep = np.flatnonzero(sizes >= k)
    return np.isin(lab, keep[keep > 0])


def at(path, xyz):
    img = nb.load(str(path))
    ijk = np.round(np.linalg.inv(img.affine) @ np.r_[xyz, 1])[:3].astype(int)
    return float(img.get_fdata()[tuple(ijk)])


def cluster_masks(path_pos, path_neg):
    """Cluster masks keyed as in scripts/sdm_report.py (+1, +2, ... and -1, ... by size, 26-connectivity)."""
    out = {}
    for path, sign in ((path_pos, "+"), (path_neg, "-")):
        lab, n = ndimage.label(nb.load(str(path)).get_fdata() != 0, structure=np.ones((3, 3, 3)))
        sizes = np.bincount(lab.ravel())[1:]
        for rank, k in enumerate(np.argsort(-sizes) + 1, 1):
            out[f"{sign}{rank}"] = lab == k
    return out


def label_of(name, det):
    r = det.set_index("name").loc[name]
    return f"{name.capitalize()} (age {r.level_value:.1f})" if r.moderator == "age" else name.capitalize()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    atlases = load_atlases()
    LC, LX, MM = [], [], []
    for an in ANALYSES:
        run = LEVEL_RUN / an
        det = pd.read_csv(SDM_INPUT_LEVELS / an / "levels_detail.csv")
        peaks = read_peaks(run)
        for name in det["name"]:
            M = load_maps(run, name, UNC)  # SDM's p < .005 maps; replaced below by p < LEVEL_P
            d = run / f"analysis_{name}"
            u, un = (nb.load(str(d / f"uncorrp{sfx}.nii.gz")).get_fdata() for sfx in ("", "_neg"))
            for s, onem_p in (("pos", u), ("neg", un)):
                assert np.array_equal(threshold(onem_p, 0.005), M[s] != 0), f"{an}/{name} {s}: p < .005 differs from SDM"
            pos, neg = threshold(u, LEVEL_P, LEVEL_K), threshold(un, LEVEL_P, LEVEL_K)
            M["pos"], M["neg"] = np.where(pos, M["z"], 0), np.where(neg, -M["z"], 0)
            M["signed"] = M["pos"] - M["neg"]
            rows, mx = clusters(an, name, M, atlases, None, peaks)
            LC += rows
            LX += mx

        # marginal means at the FWE moderator clusters of the linear model
        C = pd.read_csv(SDM_RESULTS / an / "clusters.csv", dtype={"cluster": str})
        for mod, (lv1, lv0) in LEVEL_PAIR.items():
            c = C[C["map"] == mod]
            if c.empty:
                continue
            d = RUN / an / f"analysis_{mod}"
            masks = cluster_masks(d / f"{mod}_{THR}.nii.gz", d / f"{mod}_{THR}_neg.nii.gz")
            for r in c.itertuples():
                xyz = (r.peak_x, r.peak_y, r.peak_z)
                row = dict(analysis=an, moderator=mod, cluster=r.cluster, direction=r.direction, x=r.peak_x,
                           y=r.peak_y, z=r.peak_z, voxels=r.voxels, label=r.label, p_fwe=r.peak_p_tfce_fwe,
                           coef=at(d / f"{mod}_g.nii.gz", xyz))
                for lv in (lv1, lv0):
                    ld = run / f"analysis_{lv}"
                    g, se = at(ld / f"{lv}_g.nii.gz", xyz), np.sqrt(at(ld / f"{lv}_var.nii.gz", xyz))
                    gmap = nb.load(str(ld / f"{lv}_g.nii.gz")).get_fdata()
                    row.update({f"{lv}_g": g, f"{lv}_lo": g - 1.96 * se, f"{lv}_hi": g + 1.96 * se,
                                f"{lv}_cluster_mean_g": float(gmap[masks[r.cluster]].mean())})
                row.update(level1=lv1, level0=lv0, level1_label=label_of(lv1, det), level0_label=label_of(lv0, det))
                MM.append(row)
    LC, LX, MM = pd.DataFrame(LC), pd.DataFrame(LX), pd.DataFrame(MM)
    # level maps are uncorrected: name their p columns accordingly
    LC = LC.rename(columns={"peak_p_tfce_fwe": "peak_p_uncorrected", "min_p_tfce_fwe": "min_p_uncorrected"})
    LX = LX.rename(columns={"p_tfce_fwe": "p_uncorrected"})
    LC.to_csv(OUT / "level_clusters.csv", index=False)
    LX.to_csv(OUT / "level_maxima.csv", index=False)
    MM.to_csv(OUT / "marginal_means.csv", index=False)
    print(f"{len(LC)} level-map clusters, {len(MM)} moderator clusters -> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
