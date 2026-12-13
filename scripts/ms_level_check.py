"""Agreement between the level fits and the moderator coefficients.

SDM-PSI imputes the studies' unreported values anew for each fitted hypothesis, so the difference between two level
fits need not equal the moderator coefficient of the model fit. At every moderator peak and at every intercept peak
(and the local maximum the text names), this compares the level difference (spoken - written; adult - pediatric) with
the difference the coefficient implies (the modality coefficient; the age coefficient times the difference between
the two level ages).

Reads sdm_output/, sdm_output_levels/, sdm_input_levels/<analysis>/levels_detail.csv and results/paper/clusters.csv;
writes results/paper/level_check.csv and prints a digest.
Usage: python scripts/ms_level_check.py
"""
import sys
from pathlib import Path

import nibabel as nb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import ANALYSES, LEVEL_RUN, PAPER, RUN, SDM_INPUT_LEVELS  # noqa: E402

PAIRS = {"modality": ("spoken", "written"), "age": ("adult", "pediatric")}
EXTRA = {"between": [(-50, 30, 4)]}   # the IFG local maximum of the between-group reduction (Sections 3.3, 4.1)


def at(path, xyz):
    img = nb.load(str(path))
    ijk = np.round(np.linalg.inv(img.affine) @ np.r_[xyz, 1])[:3].astype(int)
    return float(img.get_fdata()[tuple(ijk)])


def main():
    C = pd.read_csv(PAPER / "clusters.csv", dtype={"cluster": str})
    rows = []
    for an in ANALYSES:
        det = pd.read_csv(SDM_INPUT_LEVELS / an / "levels_detail.csv").set_index("name")
        lv = LEVEL_RUN / an
        pts = [(r[2], r.cluster, r.abbr, (r.x, r.y, r.z)) for r in C[C.analysis == an].itertuples()]
        pts += [("intercept", "max", "", xyz) for xyz in EXTRA.get(an, [])]
        for kind, cl, abbr, xyz in pts:
            for mod, (hi, lo) in PAIRS.items():
                if kind not in ("intercept", mod) or hi not in det.index:
                    continue
                d_level = at(lv / f"analysis_{hi}" / f"{hi}_g.nii.gz", xyz) - at(lv / f"analysis_{lo}" / f"{lo}_g.nii.gz", xyz)
                coef = at(RUN / an / f"analysis_{mod}" / f"{mod}_g.nii.gz", xyz)
                span = det.loc[hi, "level_value"] - det.loc[lo, "level_value"] if mod == "age" else 1.0
                rows.append(dict(analysis=an, peak_of=kind, cluster=cl, abbr=abbr, x=xyz[0], y=xyz[1], z=xyz[2],
                                 moderator=mod, level_difference=d_level, implied_by_coefficient=coef * span,
                                 abs_gap=abs(d_level - coef * span)))
    D = pd.DataFrame(rows)
    D.to_csv(PAPER / "level_check.csv", index=False)
    mp = D[D.peak_of != "intercept"]
    print(f"moderator peaks: max |gap| {mp.abs_gap.max():.3f} "
          f"({mp.loc[mp.abs_gap.idxmax(), ['analysis', 'moderator', 'abbr']].tolist()})")
    print(mp.sort_values("abs_gap", ascending=False).round(3).head(5).to_string(index=False))
    print("\nintercept peaks:")
    print(D[D.peak_of == "intercept"].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
