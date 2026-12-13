"""HCP-MMP1 (Glasser et al., 2016) as a 360-parcel volume on the MNI152NLin6 2-mm grid.

Source: the volumetric HCP-MMP1 of neuroparc (Glasser_space-MNI152NLin6_res-2x2x2.nii.gz, in
external/cab_np/source/), which carries 180 bilateral labels: homologous left and right parcels share an index. The
hemisphere is taken from the sign of the voxel's MNI x coordinate: x < 0 keeps index i (left), x > 0 becomes i + 180
(right), which is the parcel order of the CAB-NP release (Ji et al., 2019; parcels 1-180 left, 181-360 right, in
HCP-MMP1 order) whose parcel key names the parcels (atlas_tools.load_atlases). Voxels on the midline plane (x = 0) have
no hemisphere and stay unlabelled. No resampling: the source, stored x-descending, is flipped along its first axis to
x-ascending storage with the affine adjusted, so the voxels' MNI coordinates do not change (the scripts look parcels
up by coordinate).

Writes config.HCP_VOLUME (int16, 0 = unlabelled), or the path given as argument.
Usage: python scripts/make_hcp_volume.py [output.nii.gz]
"""
import sys
from pathlib import Path

import nibabel as nb
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import EXTERNAL, HCP_VOLUME  # noqa: E402

SOURCE = EXTERNAL / "cab_np" / "source" / "Glasser_space-MNI152NLin6_res-2x2x2.nii.gz"


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else HCP_VOLUME
    src = nb.load(str(SOURCE))
    gd = np.round(np.asarray(src.dataobj)).astype(np.int16)
    aff = src.affine
    assert gd.shape == (91, 109, 91) and gd.max() == 180

    x = (aff[0, 0] * np.arange(gd.shape[0]) + aff[0, 3])[:, None, None] * np.ones_like(gd)
    labelled = gd > 0
    parc = np.zeros(gd.shape, np.int16)
    parc[labelled & (x < 0)] = gd[labelled & (x < 0)]
    parc[labelled & (x > 0)] = gd[labelled & (x > 0)] + 180

    out_aff = aff.copy()
    out_aff[0, 0] = -aff[0, 0]
    out_aff[0, 3] = aff[0, 3] + aff[0, 0] * (gd.shape[0] - 1)
    img = nb.Nifti1Image(np.ascontiguousarray(parc[::-1]).astype(np.int16), out_aff)
    img.header.set_xyzt_units("mm")
    img.header["descrip"] = b"HCP-MMP1 360 parcels, CAB-NP order, MNI152NLin6 2mm"
    out.parent.mkdir(parents=True, exist_ok=True)
    nb.save(img, str(out))
    print(f"{len(np.unique(parc)) - 1} parcels, {int((parc > 0).sum())} voxels "
          f"({int((labelled & (x == 0)).sum())} midline voxels unlabelled) -> {out}")


if __name__ == "__main__":
    main()
