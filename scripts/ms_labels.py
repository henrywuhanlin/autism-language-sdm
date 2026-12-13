"""Anatomical labels for the paper: AAL3 with HCP-MMP1 deciding the STS.

Rule, per coordinate (MNI, mm):
1. AAL3 (Rolls et al., 2020; AAL3v1, 1-mm volume, external/AAL3/) gives the label: the parcel holding the largest
   share of the labelled voxels of a 5-mm sphere. Where the sphere holds no AAL3 voxel (white matter), the nearest AAL3
   voxel within 10 mm names the region, marked "near ... (d mm)".
2. HCP-MMP1 (Glasser et al., 2016) decides between the superior temporal sulcus and a gyral label: the coordinate is
   named by the STS where at least half of the sphere's HCP-labelled voxels lie in the four STS parcels (STSda, STSdp,
   STSva, STSvp). The share is reported with every label.
3. Superior temporal labels (STG, STS, temporal pole aside) take a long-axis qualifier from y (posterior y <= -30,
   anterior y >= 0, mid otherwise). Coordinates within 2 mm of the midline carry no hemisphere.

`label(xyz)` returns a dict with the full name, the abbreviation used in figures and tables, the AAL3 composition and
the HCP-MMP1 sulcal share.

Usage: python scripts/ms_labels.py   (prints the labels of a few test coordinates)
"""
import sys
from pathlib import Path

import nibabel as nb
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from atlas_tools import Atlas, load_atlases, world  # noqa: E402
from config import EXTERNAL  # noqa: E402

AAL3_VOL = EXTERNAL / "AAL3" / "AAL3v1_1mm.nii.gz"
AAL3_TXT = EXTERNAL / "AAL3" / "AAL3v1_1mm.nii.txt"
RADIUS, NEAREST = 5.0, 10.0
STS_PARCELS = ("STSda", "STSdp", "STSva", "STSvp")

# AAL3 region (hemisphere suffix removed) -> (full name, abbreviation)
AAL3_NAMES = {
    "Precentral": ("precentral gyrus", "PreCG"),
    "Frontal_Sup_2": ("superior frontal gyrus", "SFG"),
    "Frontal_Mid_2": ("middle frontal gyrus", "MFG"),
    "Frontal_Inf_Oper": ("inferior frontal gyrus, pars opercularis", "IFG (po)"),
    "Frontal_Inf_Tri": ("inferior frontal gyrus, pars triangularis", "IFG (pt)"),
    "Frontal_Inf_Orb_2": ("inferior frontal gyrus, pars orbitalis", "IFG (porb)"),
    "Rolandic_Oper": ("Rolandic operculum", "RolOp"),
    "Supp_Motor_Area": ("supplementary motor area", "SMA"),
    "Olfactory": ("olfactory cortex", "OLF"),
    "Frontal_Sup_Medial": ("medial superior frontal gyrus", "mSFG"),
    "Frontal_Med_Orb": ("medial orbitofrontal cortex", "mOFC"),
    "Rectus": ("gyrus rectus", "REC"),
    "OFCmed": ("medial orbital gyrus", "OFCmed"),
    "OFCant": ("anterior orbital gyrus", "OFCant"),
    "OFCpost": ("posterior orbital gyrus", "OFCpost"),
    "OFClat": ("lateral orbital gyrus", "OFClat"),
    "Insula": ("insula", "INS"),
    "Cingulate_Ant": ("anterior cingulate cortex", "ACC"),
    "Cingulate_Mid": ("middle cingulate cortex", "MCC"),
    "Cingulate_Post": ("posterior cingulate cortex", "PCC"),
    "Hippocampus": ("hippocampus", "HIP"),
    "ParaHippocampal": ("parahippocampal gyrus", "PHG"),
    "Amygdala": ("amygdala", "AMYG"),
    "Calcarine": ("calcarine cortex", "CAL"),
    "Cuneus": ("cuneus", "CUN"),
    "Lingual": ("lingual gyrus", "LING"),
    "Occipital_Sup": ("superior occipital gyrus", "SOG"),
    "Occipital_Mid": ("middle occipital gyrus", "MOG"),
    "Occipital_Inf": ("inferior occipital gyrus", "IOG"),
    "Fusiform": ("fusiform gyrus", "FFG"),
    "Postcentral": ("postcentral gyrus", "PoCG"),
    "Parietal_Sup": ("superior parietal lobule", "SPL"),
    "Parietal_Inf": ("inferior parietal lobule", "IPL"),
    "SupraMarginal": ("supramarginal gyrus", "SMG"),
    "Angular": ("angular gyrus", "ANG"),
    "Precuneus": ("precuneus", "PCUN"),
    "Paracentral_Lobule": ("paracentral lobule", "PCL"),
    "Caudate": ("caudate nucleus", "CAU"),
    "Putamen": ("putamen", "PUT"),
    "Pallidum": ("pallidum", "PAL"),
    "Thalamus": ("thalamus", "THA"),
    "Heschl": ("Heschl's gyrus", "HG"),
    "Temporal_Sup": ("superior temporal gyrus", "STG"),
    "Temporal_Pole_Sup": ("temporal pole, superior part", "TP"),
    "Temporal_Mid": ("middle temporal gyrus", "MTG"),
    "Temporal_Pole_Mid": ("temporal pole, middle part", "TP"),
    "Temporal_Inf": ("inferior temporal gyrus", "ITG"),
    "ACC_sub": ("subgenual anterior cingulate cortex", "sgACC"),
    "ACC_pre": ("pregenual anterior cingulate cortex", "pgACC"),
    "ACC_sup": ("supracallosal anterior cingulate cortex", "ACC"),
    "N_Acc": ("nucleus accumbens", "NAcc"),
    "VTA": ("ventral tegmental area", "VTA"),
    "SN_pc": ("substantia nigra, pars compacta", "SN"),
    "SN_pr": ("substantia nigra, pars reticulata", "SN"),
    "Red_N": ("red nucleus", "RN"),
    "LC": ("locus coeruleus", "LC"),
    "Raphe_D": ("dorsal raphe", "DR"),
    "Raphe_M": ("median raphe", "MR"),
}
for _k, _n in [("Crus1", "crus I"), ("Crus2", "crus II"), ("3", "lobule III"), ("4_5", "lobules IV-V"),
               ("6", "lobule VI"), ("7b", "lobule VIIb"), ("8", "lobule VIII"), ("9", "lobule IX"), ("10", "lobule X")]:
    AAL3_NAMES[f"Cerebellum_{_k}"] = (f"cerebellum, {_n}", f"CB {_n.replace('lobules ', '').replace('lobule ', '')}")
for _k, _n in [("1_2", "I-II"), ("3", "III"), ("4_5", "IV-V"), ("6", "VI"), ("7", "VII"), ("8", "VIII"), ("9", "IX"),
               ("10", "X")]:
    AAL3_NAMES[f"Vermis_{_k}"] = (f"cerebellar vermis, lobule {_n}", f"vermis {_n}")
_THAL = {"AV": "anteroventral", "LP": "lateral posterior", "VA": "ventral anterior", "VL": "ventral lateral",
         "VPL": "ventral posterolateral", "IL": "intralaminar", "Re": "reuniens", "MDm": "mediodorsal, medial",
         "MDl": "mediodorsal, lateral", "LGN": "lateral geniculate", "MGN": "medial geniculate",
         "PuI": "pulvinar, inferior", "PuM": "pulvinar, medial", "PuA": "pulvinar, anterior", "PuL": "pulvinar, lateral"}
for _k, _n in _THAL.items():
    AAL3_NAMES[f"Thal_{_k}"] = (f"thalamus ({_n} nucleus)", f"THA ({_k})")

# Long-axis qualifiers of the superior temporal labels
QUAL = {"p": "posterior", "m": "mid", "a": "anterior"}


def qualifier(y):
    return "p" if y <= -30 else ("a" if y >= 0 else "m")


def load_aal3():
    img = nb.load(str(AAL3_VOL))
    lab = np.asarray(img.dataobj).astype(int)
    names = {}
    for line in AAL3_TXT.read_text().splitlines():
        v = line.split()
        if len(v) >= 2:
            names[int(v[0])] = v[1]
    missing = sorted(set(np.unique(lab)) - {0} - set(names))
    assert not missing, f"AAL3 values without names: {missing}"
    return Atlas("AAL3", img, lab, names)


class Labeller:
    def __init__(self):
        self.aal = load_aal3()
        self.hcp, _ = load_atlases()
        m = self.aal.lab > 0
        self.aal_xyz = world(self.aal.aff, np.argwhere(m))
        self.aal_val = self.aal.lab[m]
        # orientation check: a left superior temporal coordinate must come back left
        comp, _ = self.aal.at((-58, -20, 4), RADIUS)
        assert comp.index[0].endswith("_L"), comp.head()

    def label(self, xyz):
        x, y, z = (float(v) for v in xyz)
        comp, _ = self.aal.at((x, y, z), RADIUS)
        hcp, _ = self.hcp.at((x, y, z), RADIUS)
        sts = float(hcp[[n for n in hcp.index if n[2:] in STS_PARCELS]].sum()) if len(hcp) else 0.0
        near = None
        if len(comp):
            top = comp.index[0]
        else:
            d = np.linalg.norm(self.aal_xyz - np.array([x, y, z]), axis=1)
            i = int(d.argmin())
            top = self.aal.names[int(self.aal_val[i])] if d[i] <= NEAREST else None
            near = float(d[i])
        hemi = "" if abs(x) < 2 else ("L" if x < 0 else "R")
        if sts >= 50:
            q = qualifier(y)
            full, abbr = f"{QUAL[q]} superior temporal sulcus", f"{q}STS"
        elif top is None:
            full, abbr = "white matter", "WM"
        else:
            region = top.rsplit("_", 1)[0] if top.endswith(("_L", "_R")) else top
            full, abbr = AAL3_NAMES[region]
            if region == "Temporal_Sup":
                q = qualifier(y)
                full, abbr = f"{QUAL[q]} superior temporal gyrus", f"{q}STG"
            if near is not None:
                full, abbr = f"white matter near the {full} ({near:.0f} mm)", f"{abbr} (WM)"
        side = {"L": "left ", "R": "right ", "": ""}[hemi]
        return dict(label=f"{side}{full}", abbr=f"{hemi} {abbr}".strip(),
                    aal3=", ".join(f"{k} {v:.0f}%" for k, v in comp.head(3).items()) if len(comp) else
                    (f"none within {RADIUS:.0f} mm; nearest {top} ({near:.0f} mm)" if top else "none"),
                    hcp=", ".join(f"{k} {v:.0f}%" for k, v in hcp.head(3).items()) if len(hcp) else "none",
                    sts_pct=sts)


if __name__ == "__main__":
    L = Labeller()
    for c in [(-50, 32, 6), (-60, -32, -2), (42, 10, -18), (58, -10, 0), (-12, 8, 14), (12, -68, -48),
              (-52, -24, 0), (0, -50, 16), (-6, 38, 22)]:
        print(c, L.label(c))
