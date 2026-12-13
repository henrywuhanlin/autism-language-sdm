"""SDM-PSI results per meta-analysis: cluster tables, local maxima, peak statistics and per-study effects.

Reads the SDM-PSI output of the linear model (sdm_output/<analysis>, scripts/run_sdm.sh) and writes
results/sdm/<analysis>/: clusters.csv, maxima.csv, peak_stats.csv, study_effects.csv.

Maps: the three hypotheses of the linear model, intercept (the effect at the mean of both moderators, which SDM-PSI
centres), modality (spoken = 1, written = 0) and age (per year). Clusters are the voxels of SDM's thresholded maps
(TFCE FWE p < .05, extent >= 10 voxels, 26-connected), read from the NIfTI files rather than SDM's HTML report, because
the report can come out empty or truncated (SDM aborts at its MRIcron call before flushing it) while the maps are
complete. Cluster sizes are checked against every complete SDM report. SDM's `_neg` maps hold |Z| of negative effects;
the signed map is pos - neg. Peaks come from the SDM-Z map; p is the TFCE FWE p at the voxel (1 - corrp_tfce, or
corrp_tfce_neg). I2 maps are in percent. Local maxima: voxels that are the extreme of their 26-neighbourhood within the
cluster, kept greedily when >= 8 mm from a kept maximum.

Studies near a cluster: studies with a reported peak inside the cluster or within 10 mm of it (SDM's kernel has a
20-mm FWHM). Elsewhere a study's value at a voxel is imputed by SDM-PSI from the pooled estimate, within the bounds set
by the study's threshold, so at a peak only the studies near it carry information of their own; style() marks them in
the funnel plots. Peaks coded `p`/`n` in the peak files (no statistic) are listed as such.

Labels: SDM's own label where its report lists the coordinate (AAL-based, white-matter atlas of Catani et al.), and
the two-atlas label of atlas_tools.two_atlas_label (Harvard-Oxford, HCP-MMP1; 5-mm sphere). The labels of the paper
are those of scripts/ms_labels.py (results/paper/, scripts/ms_results.py).

Peak statistics (intercept peaks, from run_sdm.sh's `extract` and `bias`): g, its variance, SDM-Z, tau2, I2, the
Egger-type test and the excess-significance test. Per-study effects at each peak combine SDM's 50 imputations by
Rubin's rules (mean g; within variance + (1 + 1/m) x between variance).

Usage: python scripts/sdm_report.py [analysis ...]   (default: between C1 C2)
"""
import re
import sys
from pathlib import Path

import nibabel as nb
import numpy as np
import pandas as pd
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
from atlas_tools import load_atlases, two_atlas_label, world  # noqa: E402
from atlas_tools import INK, INK2, plt  # noqa: E402,F401  (plot conventions, for the figure scripts)
from config import ANALYSES, MODEL, ROOT, RUN, SDM_RESULTS  # noqa: E402

THR = "z_tfceCorrected_p_0.05000_10"
UNC = "z_uncorrected_p_0.00500_10"  # level maps (scripts/sdm_level_maps.py): uncorrected, no permutations
HYP = ["intercept"] + MODEL
SIGN = {"between": ("autistic > non-autistic", "non-autistic > autistic"),
        "C1": ("activation", "deactivation"), "C2": ("activation", "deactivation")}
MOD_SIGN = {"modality": ("g higher in spoken studies", "g higher in written studies"),
            "age": ("g increases with age", "g decreases with age")}
MIN_DIST = 8.0
NEAR = 10.0
BLUE, GRAY = "#2a78d6", "#8a8984"


def html_text(path):
    s = Path(path).read_text(errors="ignore")
    s = re.sub(r"<style.*?</style>|<script.*?</script>", "", s, flags=re.S)
    s = re.sub(r"</tr>|<br[^>]*>|</p>|</h\d>", "\n", s)
    s = re.sub(r"</td>|</th>", " | ", s)
    s = re.sub(r"<[^>]+>", "", s)
    return s.replace("&nbsp;", " ").replace("&ge;", ">=").replace("&le;", "<=")


def sdm_report(run, hyp, thr=THR):
    """Cluster sizes and peak labels from SDM's HTML report; None when the report is empty or missing. SDM prints a
    p of 0 (no permutation reached the observed TFCE) as '~0'."""
    p = run / f"analysis_{hyp}" / f"{hyp}_{thr}.htm"
    # SDM aborts at its MRIcron call before flushing the report, which can leave it empty or cut off at a buffer
    # boundary (e.g. 24,576 bytes); only a complete report (ending in </html>) is used for the size check
    if not p.exists() or "</html>" not in p.read_text(errors="ignore")[-400:].lower():
        return None
    txt = html_text(p)
    sizes = [int(m.group(1)) for m in re.finditer(r"^-?\d+,-?\d+,-?\d+ \| -?[\d.]+ \| ~?[\d.]+ \| (\d+) \|", txt, re.M)]
    labels = {tuple(int(v) for v in m.group(1).split(",")): m.group(2).strip()
              for m in re.finditer(r"^(-?\d+,-?\d+,-?\d+) \| -?[\d.]+ \| ~?[\d.]+ \| (?:\d+ \| )?([^|]+)\|", txt, re.M)}
    return dict(sizes=sorted(sizes, reverse=True), labels=labels)


def read_peaks(run):
    """Reported peaks per study: x, y, z, t (+-inf for SDM's `p`/`n` codes, i.e. sign only)."""
    out = {}
    for f in run.glob("*_mni.txt"):
        rows = []
        for line in f.read_text().splitlines():
            v = [x.strip() for x in line.split(",")]
            if len(v) >= 4:
                t = {"p": np.inf, "n": -np.inf}.get(v[3])
                rows.append([float(v[0]), float(v[1]), float(v[2]), float(v[3]) if t is None else t])
        out[f.name.split(".")[0]] = np.array(rows).reshape(-1, 4)
    return out


def tfmt(t):
    return ("p" if t > 0 else "n") if np.isinf(t) else f"t = {t:.1f}"


def near_cluster(m, aff, peaks, sign):
    """Studies with a reported peak in the cluster or within NEAR mm of it: (n with the cluster's sign, text)."""
    dt = ndimage.distance_transform_edt(~m, sampling=np.abs(np.diag(aff)[:3]))
    inv, out, same = np.linalg.inv(aff), [], 0
    for study, a in sorted(peaks.items()):
        if not len(a):
            continue
        ijk = np.round((inv @ np.c_[a[:, :3], np.ones(len(a))].T).T[:, :3]).astype(int)
        ok = np.all((ijk >= 0) & (ijk < m.shape), axis=1)
        d = np.full(len(a), np.inf)
        d[ok] = dt[tuple(ijk[ok].T)]
        if d.min() <= NEAR:
            i = int(d.argmin())
            out.append(f"{study.replace('_', ' ')} ({tfmt(a[i, 3])}, {d[i]:.0f} mm)")
            same += bool(np.any((d <= NEAR) & (np.sign(a[:, 3]) == sign)))
    return same, "; ".join(out)


def load_maps(run, hyp, thr=THR):
    """SDM-Z, g and I2 maps of one hypothesis, its thresholded maps (pos, neg, signed) and voxel p in each direction."""
    d = run / f"analysis_{hyp}"
    img = nb.load(str(d / f"{hyp}_z.nii.gz"))
    out = dict(img=img, z=img.get_fdata())
    for k in ("g", "h_i2"):
        out[k] = nb.load(str(d / f"{hyp}_{k}.nii.gz")).get_fdata()
    out["pos"] = nb.load(str(d / f"{hyp}_{thr}.nii.gz")).get_fdata()
    out["neg"] = nb.load(str(d / f"{hyp}_{thr}_neg.nii.gz")).get_fdata()
    pmap = "corrp_tfce" if thr == THR else "uncorrp"  # both hold 1 - p, one-tailed in each direction
    out["p_pos"] = 1 - nb.load(str(d / f"{pmap}.nii.gz")).get_fdata()
    out["p_neg"] = 1 - nb.load(str(d / f"{pmap}_neg.nii.gz")).get_fdata()
    for s, sign in (("pos", 1), ("neg", -1)):
        m = out[s] != 0
        assert np.allclose(out[s][m], sign * out["z"][m], atol=1e-4), f"{hyp} {s}: thresholded map is not +-Z"
    out["signed"] = out["pos"] - out["neg"]
    return out


def clusters(an, hyp, M, atlases, sdm, peaks):
    """One row per cluster (numbered by size within each direction: +1, +2, ..., -1, ...) and one per local maximum."""
    hcp, ho = atlases
    aff = M["img"].affine
    vox = int(round(abs(np.linalg.det(aff[:3, :3]))))
    rows, maxima = [], []
    for s, sign in (("pos", 1), ("neg", -1)):
        lab, n = ndimage.label(M[s] != 0, structure=np.ones((3, 3, 3)))
        sizes = np.bincount(lab.ravel())[1:]
        for rank, k in enumerate(np.argsort(-sizes) + 1, 1):
            m = lab == k
            sz = sign * M["z"]  # effect in the cluster's direction
            av = np.where(m, sz, -np.inf)
            cand = np.argwhere(m & (av == ndimage.maximum_filter(av, size=3)))
            cand = cand[np.argsort(-sz[tuple(cand.T)], kind="stable")]
            kept = []
            for c in cand:
                w = world(aff, c[None])[0]
                if all(np.linalg.norm(w - q) >= MIN_DIST for q, _ in kept):
                    kept.append((w, tuple(c)))
            xyz = world(aff, np.argwhere(m))
            n_same, near = near_cluster(m, aff, peaks, sign)
            for i, (w, c) in enumerate(kept, 1):
                ho5, _ = ho.at(w, 5)
                hcp5, _ = hcp.at(w, 5)
                key = tuple(int(round(v)) for v in w)
                maxima.append(dict(analysis=an, map=hyp, direction=SIGN[an][0 if sign > 0 else 1] if hyp not in MOD_SIGN
                                   else MOD_SIGN[hyp][0 if sign > 0 else 1], cluster=f"{'+' if sign > 0 else '-'}{rank}",
                                   maximum=i, x=key[0], y=key[1], z=key[2], sdm_z=M["z"][c], g=M["g"][c],
                                   p_tfce_fwe=M[f"p_{s}"][c], i2_pct=M["h_i2"][c],
                                   sdm_label=(sdm or {}).get("labels", {}).get(key, ""),
                                   label=two_atlas_label(ho5, hcp5)))
            top = maxima[-len(kept)]
            rows.append(dict(analysis=an, map=hyp, direction=top["direction"], cluster=top["cluster"],
                             voxels=int(m.sum()), volume_mm3=int(m.sum()) * vox, peak_x=top["x"], peak_y=top["y"],
                             peak_z=top["z"], peak_sdm_z=top["sdm_z"], peak_g=top["g"], peak_p_tfce_fwe=top["p_tfce_fwe"],
                             min_p_tfce_fwe=float(M[f"p_{s}"][m].min()), peak_i2_pct=top["i2_pct"],
                             centroid_x=xyz[:, 0].mean(), centroid_y=xyz[:, 1].mean(), centroid_z=xyz[:, 2].mean(),
                             n_maxima=len(kept), studies_near_same_sign=n_same, studies_near=near,
                             sdm_label=top["sdm_label"], label=top["label"]))
    if sdm is not None:
        mine = sorted((r["voxels"] for r in rows), reverse=True)
        assert mine == sdm["sizes"], f"{hyp}: cluster sizes {mine} differ from SDM's report {sdm['sizes']}"
    return rows, maxima


def peak_stats(run, an, table, nulls, peaks):
    """g, heterogeneity and bias tests at each extracted intercept peak; per-study effects by Rubin's rules."""
    rows, study_rows = [], []
    hyp = "intercept"
    files = sorted((run / f"analysis_{hyp}" / "extracts").glob("extract_*.txt"))
    for f in files:
        name = f.stem.replace("extract_", "")
        peak = tuple(int(v) for v in re.search(r"peak\d+_(-?\d+)_(-?\d+)_(-?\d+)$", name).groups())
        ex = pd.read_csv(f, sep="\t", na_values="NA")
        ex["map"] = ex["map"].str.replace(r"<[^>]+>", "", regex=True).str.replace("&tau;", "tau")
        g = ex[ex["map"] == "Hedges' g"].iloc[0]
        get = lambda k: float(ex.loc[ex["map"] == f"{hyp}_{k}", "estimate"].iloc[0])  # noqa: E731
        bias = html_text(run / f"analysis_{hyp}" / "plots" / f"biastest_{name}.htm")
        b = re.search(r"Bias: (-?[\d.]+), z: (-?[\d.]+), df: (\d+), p: ([\d.]+)", bias)
        es = re.search(r"Excess Significance test.*?p: ([\d.]+)", bias, re.S)
        st = ex[ex["map"].str.contains(r"_I\d{5}$")].copy()
        st["study"] = st["map"].str.replace(r"_I\d{5}$", "", regex=True)
        per = []
        for study, grp in st.groupby("study", sort=False):
            m_ = len(grp)
            gbar = grp["estimate"].mean()
            T = grp["variance"].mean() + (1 + 1 / m_) * grp["estimate"].var(ddof=1)
            a = peaks.get(study, np.zeros((0, 4)))
            dist = float(np.linalg.norm(a[:, :3] - np.array(peak), axis=1).min()) if len(a) else np.nan
            per.append(dict(analysis=an, map=hyp, peak=f"{peak[0]},{peak[1]},{peak[2]}", study=study,
                            g=gbar, se=np.sqrt(T), imputations=m_, null_study=study in nulls,
                            nearest_peak_mm=dist, near=bool(dist <= NEAR)))
        # the linear model leaves out studies with a missing moderator
        used = table.dropna(subset=[c for c in MODEL if c in table])
        assert [r["study"] for r in per] == list(used["study"]), f"{name}: study order differs from sdm_table"
        study_rows += per
        rows.append(dict(analysis=an, map=hyp, peak=f"{peak[0]},{peak[1]},{peak[2]}", g=float(g["estimate"]),
                         se=np.sqrt(float(g["variance"])), sdm_z=float(g["sdm_z"]), tau2=get("tau2"),
                         i2_pct=get("I2"), egger_bias=float(b.group(1)), egger_z=float(b.group(2)),
                         egger_df=int(b.group(3)), egger_p=float(b.group(4)), excess_sig_p=float(es.group(1)),
                         studies=len(per)))
    return pd.DataFrame(rows), pd.DataFrame(study_rows)


def style(r):
    """Marker of a study at a peak in the funnel plots (edge colour, face colour): reported peak within NEAR mm
    (filled blue), peaks elsewhere (open blue), null study (open gray). r: a row of study_effects.csv."""
    if r.null_study:
        return GRAY, "white"
    return (BLUE, BLUE) if r.near else (BLUE, "white")


def main():
    for an in sys.argv[1:] or ANALYSES:
        run = RUN / an
        out = SDM_RESULTS / an
        out.mkdir(parents=True, exist_ok=True)
        table = pd.read_csv(run / "sdm_table.txt", sep="\t")
        nulls = {p.name.split(".")[0] for p in run.glob("*.no_peaks.txt")}
        atlases = load_atlases()
        peaks = read_peaks(run)
        assert set(peaks) | nulls == set(table["study"]), "peak files and sdm_table list different studies"
        C, X = [], []
        for h in HYP:
            rows, mx = clusters(an, h, load_maps(run, h), atlases, sdm_report(run, h), peaks)
            C += rows
            X += mx
        C, X = pd.DataFrame(C), pd.DataFrame(X)
        ps, st = peak_stats(run, an, table, nulls, peaks)
        C.to_csv(out / "clusters.csv", index=False)
        X.to_csv(out / "maxima.csv", index=False)
        ps.to_csv(out / "peak_stats.csv", index=False)
        st.to_csv(out / "study_effects.csv", index=False)
        print(f"{an}: {len(C)} clusters, {len(ps)} extracted peaks -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
