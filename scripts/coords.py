"""Talairach -> MNI conversion of the reported coordinates.

- MNI coordinates are kept as printed.
- Talairach coordinates: if the report states it converted MNI to Talairach with Brett's mni2tal, Brett's inverse
  (tal2mni) recovers the original MNI; otherwise Lancaster's tal2icbm for the normalising software
  (SPM -> tal2icbm_spm, FSL -> tal2icbm_fsl, anything else -> tal2icbm_other).

Lancaster et al. (2007, Hum Brain Mapp 28:1194), MNI -> Talairach matrices, Eqs. 1-3; the conversion applies their
inverse. Brett's transforms as in his mni2tal.m / tal2mni.m (separate matrices above and below the AC plane).
"""
import re

import numpy as np

LANCASTER = {
    "other": [[0.9357, 0.0029, -0.0072, -1.0423],
              [-0.0065, 0.9396, -0.0726, -1.3940],
              [0.0103, 0.0752, 0.8967, 3.6475]],
    "spm": [[0.9254, 0.0024, -0.0118, -1.0207],
            [-0.0048, 0.9316, -0.0871, -1.7667],
            [0.0152, 0.0883, 0.8924, 4.0926]],
    "fsl": [[0.9464, 0.0034, -0.0026, -1.0680],
            [-0.0083, 0.9479, -0.0580, -1.0239],
            [0.0053, 0.0617, 0.9010, 3.1883]],
}
BRETT_UP = np.array([[0.9900, 0, 0], [0, 0.9688, 0.0460], [0, -0.0485, 0.9189]])
BRETT_DOWN = np.array([[0.9900, 0, 0], [0, 0.9688, 0.0420], [0, -0.0485, 0.8390]])


def software_family(software):
    s = str(software or "").lower()
    if "spm" in s:
        return "spm"
    if "fsl" in s:
        return "fsl"
    return "other"


def brett_stated(conversion_stated):
    s = str(conversion_stated or "").lower()
    return "brett" in s or "mni2tal" in s


def lancaster_tal2mni(xyz, family):
    m = np.array(LANCASTER[family])
    return np.linalg.solve(m[:, :3], np.asarray(xyz, float) - m[:, 3])


def brett_tal2mni(xyz):
    xyz = np.asarray(xyz, float)
    return np.linalg.solve(BRETT_DOWN if xyz[2] < 0 else BRETT_UP, xyz)


def space_of(value):
    s = str(value or "").lower()
    if re.search(r"tal", s):
        return "Talairach"
    if "mni" in s or "icbm" in s:
        return "MNI"
    return "unknown"


def to_mni(xyz, space, software=None, conversion_stated=None):
    """Return (MNI coordinate, rule applied)."""
    sp = space_of(space)
    if sp == "MNI":
        return np.asarray(xyz, float), "MNI as printed"
    if sp == "Talairach":
        if brett_stated(conversion_stated):
            return brett_tal2mni(xyz), "Brett tal2mni (paper used mni2tal)"
        fam = software_family(software)
        return lancaster_tal2mni(xyz, fam), f"Lancaster tal2icbm_{fam}"
    return np.asarray(xyz, float), "space unknown: kept as printed"


if __name__ == "__main__":
    # Round trips against the forward matrices.
    for fam in LANCASTER:
        m = np.array(LANCASTER[fam])
        mni = np.array([-48.0, 14.0, 8.0])
        tal = m[:, :3] @ mni + m[:, 3]
        assert np.allclose(lancaster_tal2mni(tal, fam), mni), fam
    for mni in ([40.0, -60.0, 20.0], [30.0, -80.0, -30.0]):
        mni = np.array(mni)
        tal = (BRETT_DOWN if mni[2] < 0 else BRETT_UP) @ mni
        assert np.allclose(brett_tal2mni(tal), mni, atol=0.6), mni
    print("round trips OK")
