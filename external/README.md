# Third-party software and atlases

These files are not redistributed here; download them from their sources and place them as listed. The scripts read
them only from this folder (`scripts/config.py`, `EXTERNAL`).

| Path under `external/` | Used by | Source |
|---|---|---|
| `SdmPsiGui-osx-v6.23/` (macOS) or `SdmPsiGui-linux64-v6.23/` (Linux) | `run_sdm.sh`; its `HarvardOxford-cortl-prob-2mm.nii.gz` by `sdm_report.py` | SDM-PSI 6.23, https://www.sdmproject.com (Albajes-Eizagirre et al., 2019) |
| `AAL3/AAL3v1_1mm.nii.gz`, `AAL3/AAL3v1_1mm.nii.txt` | anatomical labels (`ms_labels.py`), surface labels | AAL3v1 (Rolls et al., 2020), https://www.gin.cnrs.fr/en/tools/aal/ |
| `cab_np/source/Glasser_space-MNI152NLin6_res-2x2x2.nii.gz` | input of `make_hcp_volume.py` | volumetric HCP-MMP1 of neuroparc (Lawrence et al., 2021), https://github.com/neurodata/neuroparc (`atlases/label/Human/`) |
| `cab_np/source/CortexSubcortex_ColeAnticevic_NetPartition_wSubcorGSR_parcels_LR.dlabel.nii`, `cab_np/source/CortexSubcortex_ColeAnticevic_NetPartition_wSubcorGSR_parcels_LR_LabelKey.txt` | HCP-MMP1 parcels on the surface and parcel names | CAB-NP release (Ji et al., 2019), https://github.com/ColeLab/ColeAnticevicNetPartition |
| `cab_np/Glasser360_MNI152NLin6_2mm.nii.gz` | HCP-MMP1 labels (`sdm_report.py`, `ms_labels.py`) | written by `python scripts/make_hcp_volume.py` from the neuroparc file above |
| `S1200_32k_fs_LR/S1200.{L,R}.{pial,white,midthickness,inflated}_MSMAll.32k_fs_LR.surf.gii`, `S1200_32k_fs_LR/S1200.sulc_MSMAll.32k_fs_LR.dscalar.nii` | surface figures (`surface_renderer.py`) | HCP S1200 group-average data release (Glasser et al., 2013; Van Essen et al., 2013), https://balsa.wustl.edu, under the HCP data use terms |

SDM-PSI's console program is `sdm_parse` (`SdmPsiGui.app/Contents/Resources/bin/osx/sdm_parse` in the macOS build,
an x86_64 binary that runs under Rosetta on Apple silicon; `bin/linux64/sdm_parse` in the Linux build). On macOS,
clear the download quarantine after unzipping (`xattr -dr com.apple.quarantine SdmPsiGui-osx-v6.23`). For the Linux
build, set `SDM_BIN` to its `sdm_parse` when calling `scripts/run_sdm.sh`.

nilearn downloads the MNI152 template it uses for the slice figures on first use.

Fonts: the figures use DejaVu Sans (shipped with matplotlib), Helvetica Neue (Supplementary Figure S4) and Times New
Roman (Figure 1). Without the latter two, matplotlib falls back to Arial or DejaVu, and those figures differ slightly
from the published ones.
