# Language processing in the autistic brain: data, code and results

Data, analysis code, results and thresholded statistical maps supporting *Language processing in the autistic brain: A
meta-analysis of neuroimaging studies across modalities and age*. This repository holds the coded data of the 45 included
studies, the SDM-PSI inputs of the three meta-analyses and level fits, the TFCE-FWE thresholded statistical maps, the
scripts that produce every number, table and figure of the article and its Supplementary Material, and the resulting
cluster tables, peak statistics and Markdown tables.

## Contents

```
data/                 coded data (CSV) and data dictionary (data/README.md)
sdm_input/            SDM-PSI inputs: C1, C2, between (sdm_table.txt and one peak file per study)
sdm_input_levels/     inputs of the level fits (marginal means)
sdm_maps/             TFCE-FWE thresholded SDM-PSI statistical maps (p < .05, >= 10 voxels)
results/              cluster tables, peak statistics and the numbers reported in the article
tables/               tables of the article and the Supplementary Material (Markdown)
scripts/              all analysis, table and figure scripts
external/             third-party software and atlases to download (external/README.md)
requirements.txt      Python packages
LICENSE.txt           licence terms
```

The meta-analyses are coded `C1` (autistic group, language > control), `C2` (non-autistic group, language > control)
and `between` (signed between-group difference, autistic minus non-autistic).

## Data

`data/` holds the 63 reports assessed in full text and, for the 45 included studies, their samples, tasks, contrasts
and 1,807 peaks (`data/README.md` defines every column). The tables record the values as printed in each report,
with page and table, and the coded variables: contrast type, analysis scope, thresholds, modality, sample sizes and
ages, coordinate space and the MNI coordinates after conversion.

## Analysis and statistical maps

The three meta-analyses were run in SDM-PSI 6.23 (Albajes-Eizagirre et al., 2019). Each study's effect-size map
(Hedges' *g*) was recreated on SDM-PSI's 2-mm gray-matter template (anisotropic kernel, FWHM 20 mm) and imputed 50
times; the imputed maps were combined by random-effects meta-regression with modality (spoken = 1, written = 0) and
age (years) as moderators, main effects only, and the imputations by Rubin's rules. Each hypothesis (intercept,
modality, age) was tested with 1,000 permutations and threshold-free cluster enhancement, thresholded at TFCE FWE
*p* < .05 with at least 10 voxels. The level maps (predicted effect at spoken and written language, and at the mean
ages of the pediatric and adult samples) were fitted without permutations and thresholded at an uncorrected voxel-level
*p* < .001 with at least 10 voxels; they are descriptive.

`sdm_maps/` holds the 18 TFCE-FWE thresholded SDM-Z maps
(`*_z_tfceCorrected_p_0.05000_10.nii.gz` and `*_neg.nii.gz`) across all three meta-analyses (`between`, `C1`, `C2`)
and all three hypotheses (`intercept`, `modality`, `age`). The unthresholded whole-brain maps, level-fit maps,
imputed data sets and permutation files are omitted here; `scripts/run_sdm.sh` regenerates the complete `sdm_output/`
and `sdm_output_levels/` directories from `sdm_input/` and `sdm_input_levels/`. All tables and numeric outputs derived
from the complete maps are included in `results/` and `tables/`.

## Reproducing the results

Requirements: Python 3.12 with the packages in `requirements.txt` (`pip install -r requirements.txt`); SDM-PSI 6.23
and the atlases listed in `external/README.md`. Run every command from the repository root.

1. SDM-PSI inputs from the coded data (both reproduce `sdm_input/` and `sdm_input_levels/` exactly):

   ```
   python scripts/build_sdm_inputs.py
   python scripts/build_level_inputs.py
   ```

2. SDM-PSI (about 11 h per meta-analysis on 14 threads, plus about 3 h per meta-analysis for the level fits):

   ```
   bash scripts/run_sdm.sh sdm_input sdm_output 50 1000 14 between C1 C2
   LEVELS=1 bash scripts/run_sdm.sh sdm_input_levels sdm_output_levels 50 0 14 between C1 C2
   ```

   Permutation tests and imputations are random, so a rerun reproduces the maps up to Monte Carlo error.

3. HCP-MMP1 volume used for the labels (once, after the downloads of `external/README.md`):

   ```
   python scripts/make_hcp_volume.py
   ```

4. Results, tables and figures from the full SDM-PSI outputs (about 2 min; the scripts in dependency order, as listed
   below):

   ```
   bash scripts/run_all.sh
   ```

## Scripts

| Script | Writes |
|---|---|
| `config.py` | paths and settings shared by all scripts |
| `coords.py` | Talairach → MNI conversion (Lancaster et al., 2007; Brett's inverse where a report used mni2tal) |
| `build_sdm_inputs.py` | `sdm_input/`: study table and peak files of each meta-analysis, from `data/` |
| `build_level_inputs.py` | `sdm_input_levels/`: model variables and hypotheses of the level fits |
| `run_sdm.sh` | `sdm_output/`, `sdm_output_levels/`: SDM-PSI preprocessing, imputation, meta-regression, permutations, thresholds, extracts and bias tests |
| `make_hcp_volume.py` | `external/cab_np/Glasser360_MNI152NLin6_2mm.nii.gz`: HCP-MMP1 with left and right parcels |
| `atlas_tools.py` | atlas reading and sphere composition (HCP-MMP1, Harvard-Oxford); plot settings |
| `sdm_report.py` | `results/sdm/<analysis>/`: clusters, local maxima, statistics at each intercept peak (*g*, I², Egger-type and excess-significance tests), per-study effects |
| `sdm_level_maps.py` | `results/levels/`: clusters and maxima of the level maps (voxel *p* < .001, 10 voxels), marginal means at every moderator peak |
| `ms_labels.py` | anatomical labels: AAL3 parcel with the largest share of a 5-mm sphere, HCP-MMP1 deciding the superior temporal sulcus |
| `ms_results.py` | `results/paper/`: clusters, maxima and peak statistics of the article, the autistic and non-autistic age slopes at the between-group age peaks, both groups' moderator coefficients at every within-group moderator peak |
| `ms_study_table.py` | `results/paper/table1_studies.csv`, `study_summary.json`: included studies, samples and the counts of Section 3.1 |
| `ms_text_numbers.py` | `results/paper/text_numbers.json`, `text_numbers_digest.txt`: numbers the text cites that no table holds |
| `ms_level_check.py` | `results/paper/level_check.csv`: agreement of the level fits with the moderator coefficients |
| `ms_tables.py` | `tables/`: Tables 1–3 and Supplementary Tables S1, S1b and S2 |
| `ms_prisma.py` | `figures/Fig01_PRISMA`: PRISMA 2020 flow diagram |
| `ms_figures.py` | `figures/FigS1`–`FigS3`, `FigS5` (slices) and `figures/panels/Fig02B_between_slices` |
| `ms_surfaces.py`, `surface_renderer.py` | `figures/panels/`: surface panels of Figures 2–5 (HCP S1200 inflated fs_LR surface) |
| `ms_composite_figures.py` | `figures/Fig02`–`Fig05`: Figures 2–5 from their panels |
| `ms_funnels.py` | `figures/FigS4_funnels`: funnel plots at the intercept peaks |
| `run_all.sh` | runs `sdm_report.py` to `ms_funnels.py` in order |

## License

Code (`scripts/`): MIT License. Data, SDM-PSI inputs and maps, results and tables: Creative Commons Attribution 4.0
International (CC BY 4.0). Third-party software and atlases (`external/`) keep their own licences. The terms are in
`LICENSE.txt`.

## Citation

If you use these data, maps or code, please cite:

Wu, H., Xiao, B., & He, Q. (2026). Language processing in the autistic brain: A meta-analysis of neuroimaging studies across modalities and age. *arXiv*. https://doi.org/10.48550/arXiv.2611.11927

```bibtex
@misc{wu2026autismlanguage,
  title         = {Language processing in the autistic brain: A meta-analysis of neuroimaging studies across modalities and age},
  author        = {Wu, Hanlin and Xiao, Bei and He, Qingxi},
  year          = {2026},
  eprint        = {2611.11927},
  archivePrefix = {arXiv},
  primaryClass  = {q-bio.NC},
  doi           = {10.48550/arXiv.2611.11927},
  url           = {https://arxiv.org/abs/2611.11927}
}
```
