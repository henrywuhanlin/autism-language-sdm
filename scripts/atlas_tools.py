"""Atlases and plot conventions shared by the scripts.

Atlases (third-party files under external/, see external/README.md):
- HCP-MMP1 (Glasser et al., 2016): the 360 cortical parcels on the MNI152NLin6 2-mm grid (config.HCP_VOLUME, written
  by scripts/make_hcp_volume.py), named after the parcel key of the CAB-NP release (Ji et al., 2019; parcels 1-180
  left, 181-360 right, in HCP-MMP1 order).
- Harvard-Oxford cortical atlas, probabilistic, 2 mm (as shipped with SDM-PSI): each voxel takes the most probable of
  its 96 lateralised regions where that probability is at least 25%.

Atlas.at(xyz, radius) returns the composition of a sphere (the share of each parcel among the sphere's labelled
voxels, in percent) and the share of the sphere's voxels that carry a label. two_atlas_label() names a coordinate by
Harvard-Oxford, or by the superior temporal sulcus where HCP-MMP1 places at least half of the sphere in STS parcels.

Plot conventions: matplotlib without a display (Agg), Helvetica Neue (Arial, DejaVu Sans as fallbacks) at 9 pt, text
in INK and axes in INK2; colorbar() draws a horizontal colour bar without an outline.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import nibabel as nb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from config import EXTERNAL, HCP_VOLUME  # noqa: E402

HCP_NAMES = (EXTERNAL / "cab_np" / "source" /
             "CortexSubcortex_ColeAnticevic_NetPartition_wSubcorGSR_parcels_LR_LabelKey.txt")
# Harvard-Oxford cortical atlas as shipped with SDM-PSI (macOS or Linux build)
HO_NAME = "HarvardOxford-cortl-prob-2mm.nii.gz"
HO_DIRS = (EXTERNAL / "SdmPsiGui-osx-v6.23" / "SdmPsiGui.app" / "Contents" / "Resources" / "share",
           EXTERNAL / "SdmPsiGui-linux64-v6.23" / "share")
HO_VOL = next((d / HO_NAME for d in HO_DIRS if (d / HO_NAME).exists()), HO_DIRS[0] / HO_NAME)
HO48 = ["Frontal Pole", "Insular Cortex", "Superior Frontal Gyrus", "Middle Frontal Gyrus", "IFG pars triangularis",
        "IFG pars opercularis", "Precentral Gyrus", "Temporal Pole", "STG anterior", "STG posterior", "MTG anterior",
        "MTG posterior", "MTG temporooccipital", "ITG anterior", "ITG posterior", "ITG temporooccipital",
        "Postcentral Gyrus", "Superior Parietal Lobule", "Supramarginal anterior", "Supramarginal posterior",
        "Angular Gyrus", "Lateral Occipital superior", "Lateral Occipital inferior", "Intracalcarine Cortex",
        "Frontal Medial Cortex", "SMA (juxtapositional lobule)", "Subcallosal Cortex", "Paracingulate Gyrus",
        "Cingulate anterior", "Cingulate posterior", "Precuneus", "Cuneal Cortex", "Frontal Orbital Cortex",
        "Parahippocampal anterior", "Parahippocampal posterior", "Lingual Gyrus", "Temporal Fusiform anterior",
        "Temporal Fusiform posterior", "Temporal Occipital Fusiform", "Occipital Fusiform Gyrus",
        "Frontal Operculum", "Central Opercular Cortex", "Parietal Operculum", "Planum Polare", "Heschl's Gyrus",
        "Planum Temporale", "Supracalcarine Cortex", "Occipital Pole"]
INK, INK2 = "#0b0b0b", "#52514e"
plt.rcParams.update({"font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 9, "axes.titlesize": 10,
                     "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})


def load(path):
    img = nb.load(str(path))
    return img, img.get_fdata()


def world(aff, ijk):
    """MNI coordinates (mm) of voxel indices."""
    return (aff @ np.c_[ijk, np.ones(len(ijk))].T).T[:, :3]


class Atlas:
    def __init__(self, name, img, labels, names):
        self.name, self.aff, self.lab, self.names = name, img.affine, labels, names
        self.inv = np.linalg.inv(img.affine)
        grid = np.indices(labels.shape).reshape(3, -1).T
        self.xyz = world(self.aff, grid).reshape(*labels.shape, 3)

    def at(self, xyz, radius):
        """Composition of the sphere of `radius` mm round xyz: (percent of its labelled voxels per parcel, largest
        first; percent of its voxels that are labelled)."""
        c = np.round(self.inv @ np.r_[xyz, 1])[:3].astype(int)
        r = int(np.ceil(radius / 2)) + 1
        sl = tuple(slice(max(0, c[a] - r), c[a] + r + 1) for a in range(3))
        d = np.linalg.norm(self.xyz[sl] - np.asarray(xyz), axis=-1)
        vals = self.lab[sl][d <= radius]
        lab = vals[vals > 0]
        comp = pd.Series([self.names[int(v)] for v in lab]).value_counts(normalize=True) * 100 if len(lab) else pd.Series(dtype=float)
        return comp, 100 * len(lab) / max(len(vals), 1)


def load_atlases():
    """(HCP-MMP1, Harvard-Oxford) as Atlas objects."""
    img, d = load(HCP_VOLUME)
    d = np.round(d).astype(int)
    tab = pd.read_csv(HCP_NAMES, sep="\t")
    tab = tab[tab.INDEX <= 360]
    names = dict(zip(tab.INDEX, tab.GLASSERLABELNAME.str.replace("_ROI", "", regex=False)))
    missing = sorted(set(np.unique(d)) - {0} - set(names))
    assert not missing, f"HCP-MMP1 values without names: {missing}"
    hcp = Atlas("HCP-MMP1", img, d, names)
    img, p = load(HO_VOL)
    assert p.shape[3] == 96
    lab = np.where(p.max(3) >= 25, p.argmax(3) + 1, 0)
    names = {k + 1: f"{'L' if k % 2 == 0 else 'R'} {HO48[k // 2]}" for k in range(96)}
    ho = Atlas("Harvard-Oxford", img, lab, names)
    # Orientation check: a left superior temporal coordinate must come back left in both atlases.
    for a in (hcp, ho):
        comp, _ = a.at((-58, -20, 4), 5)
        assert comp.index[0].startswith("L"), (a.name, comp.head())
    return hcp, ho


def sulcal(comp):
    """Share (percent) of an HCP-MMP1 composition in STS parcels."""
    return float(comp[[n for n in comp.index if "STS" in n]].sum()) if len(comp) else 0.0


def two_atlas_label(ho, hcp):
    """Label from the Harvard-Oxford and HCP-MMP1 compositions of one sphere: the largest Harvard-Oxford region (or
    HCP-MMP1 parcel where Harvard-Oxford has none); the STS where HCP-MMP1 places >= 50% of the sphere in STS parcels,
    and both named where it places 20-50% there."""
    s = sulcal(hcp)
    gyral = ho.index[0] if len(ho) else (hcp.index[0] if len(hcp) else "unlabelled")
    if s >= 50:
        return f"{gyral[0]} STS (HCP-MMP1 {s:.0f}% sulcal)"
    if s >= 20:
        return f"{gyral} / STS contested ({s:.0f}% sulcal)"
    return gyral


def colorbar(fig, rect, cmap, lo, hi, label):
    cax = fig.add_axes(rect)
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(lo, hi)), cax=cax, orientation="horizontal")
    cb.set_label(label, fontsize=8, color=INK2)
    cb.outline.set_visible(False)
    cax.tick_params(labelsize=8, length=2)
