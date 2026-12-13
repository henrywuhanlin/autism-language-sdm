# Coded data

Six comma-separated tables (UTF-8). Empty cells are missing or not applicable. Free-text cells quote or paraphrase
the report; page numbers are pages of the report's PDF.

Report identifiers (`report_id`) are the record numbers of the search. A *sample unit* (`unit`) is one participant
sample: reports that stated an overlap of their participants are merged into one unit (`M_<report>_<report>`); all
other units are `<report_id>_<sample>`.

Three meta-analyses are coded with short names, used also for the folders of `sdm_input/`, `sdm_maps/` and `sdm_output/`:

| Code | Meta-analysis |
|---|---|
| `C1` | autistic group, language > control |
| `C2` | non-autistic group, language > control |
| `between` | signed between-group difference (autistic minus non-autistic) |

The rows of `contrasts.csv` and `peaks.csv` are in the order in which `scripts/build_sdm_inputs.py` reads them; within
a merged sample unit this order sets the order of the lines in the SDM-PSI peak file.

## reports.csv

The 63 reports assessed in full text (Figure 1; Supplementary Table S1).

| Column | Content |
|---|---|
| `report_id` | record number |
| `first_author`, `year`, `journal`, `doi` | bibliographic data (journal and DOI for the 54 reports that were extracted) |
| `record_source` | `database search`, `previous synthesis`, or `database search and previous synthesis` |
| `status` | `included` (45) or `excluded` (18) |
| `exclusion_reason` | primary reason for exclusion (the first that applied in a fixed order) |
| `extracted` | `yes`: passed screening against eligibility criteria 1–4 and was extracted (54); `no`: excluded at screening |
| `imaging`, `field_strength` | fMRI or PET; scanner field strength |
| `software` | analysis software as reported |
| `reported_space` | coordinate space as reported (`MNI`, `Talairach`, or not stated) |
| `conversion_stated` | any MNI–Talairach conversion the report states |
| `tal2mni_software` | software family used for the Talairach → MNI transform where it differs from `software` |

## samples.csv

One row per group of each sample of each included report (autistic group, then each comparison group).

| Column | Content |
|---|---|
| `report_id`, `sample` | report and sample within the report (`s1`, `s2`, …) |
| `unit`, `unit_label` | sample unit and its label |
| `group`, `group_label` | `autistic` or `comparison`; the report's label for a comparison group where it reports several |
| `n_recruited`, `n_analysed`, `n_female` | numbers of participants |
| `age_mean`, `age_sd`, `age_unit`, `age_range` | age as reported (`age_unit`: years or months) |
| `age_subgroups` | subgroups reported separately (label, n, mean, SD, range) where no overall mean is given |
| `fsiq_mean`, `viq_mean` | mean full-scale and verbal IQ |
| `diagnostic_instruments`, `language_status`, `handedness` | as reported |
| `sleep_or_sedation` | state during scanning, as reported |

## experiments.csv

One row per task (experiment) of each included report.

| Column | Content |
|---|---|
| `report_id`, `experiment`, `sample`, `unit` | identifiers |
| `task_label`, `participant_action`, `stimuli` | the task as described in the report |
| `input_modality`, `response` | channel of the stimuli; response made |
| `production_task` | `Y` for production tasks (fluency, naming, repetition, reading aloud), else `N` |
| `modality` | moderator: `spoken` or `written` (Section 2.2 of the article; fluency-type production is coded by its spoken output) |
| `stimulus_language`, `design` | language of the stimuli; `block`, `event` or `mixed` |

## contrasts.csv

One row per contrast of each included report (395).

| Column | Content |
|---|---|
| `report_id`, `contrast`, `experiment`, `unit`, `unit_label` | identifiers (`contrast`: `<experiment>-<type>-<k>`) |
| `type` | `C1` autistic language > control; `C2` non-autistic language > control; `C3` autistic > non-autistic; `C4` non-autistic > autistic |
| `condition_1`, `condition_0` | the language condition and the control condition |
| `control_type` | `rest/fixation`, `low-level baseline`, `active non-language`, `matched linguistic`, `unclear` |
| `scope` | `whole`: whole-brain analysis; `A`: restricted to a priori regions of interest, small-volume correction or anatomical or network masks; `B`: restricted to a functional mask derived from the same data. Only `whole` contrasts enter the meta-analyses |
| `scope_basis` | the report's description of the analysis volume |
| `voxel_p`, `correction`, `cluster_forming_p`, `extent` | thresholds as reported (`correction`: `FWE`, `FDR`, `cluster` or `none`) |
| `statistic_type`, `df` | statistic of the peak table (`t`, `Z`, `F`, `none`) and its degrees of freedom where printed |
| `comparison_group` | comparison group of the contrast where a report has several |
| `directions_tested` | for group tests: `both` if the report states that both directions were tested, else `unclear` |
| `any_significant_voxel` | `Y` or `N` (a stated null result) |
| `modality` | `spoken` or `written` |
| `n_autistic`, `n_comparison` | participants in the contrast |
| `age_autistic`, `age_comparison` | mean age of each group in years (months converted; *n*-weighted mean of subgroups where only subgroups are reported; for Lai et al., 2012, the non-autistic group map uses all 21 controls of that map) |
| `source_table`, `source_figure`, `source_page` | where the contrast is reported |
| `n_peaks` | peaks with coordinates |
| `used_in` | the meta-analyses the contrast enters (`C1`, `C2`, `between`; empty if none) |

## peaks.csv

One row per peak with coordinates (1,807).

| Column | Content |
|---|---|
| `report_id`, `contrast`, `unit`, `type`, `row` | identifiers; `row` is the order of the peak in the report's table |
| `x`, `y`, `z`, `space` | coordinates and space as entered |
| `x_mni`, `y_mni`, `z_mni`, `conversion` | MNI coordinates and the transform applied (`scripts/coords.py`; Lancaster et al., 2007, for Talairach; coordinates of reports that do not state their space are kept as printed) |
| `stat`, `stat_type` | peak statistic and its type (`t`, `Z`, `F`, `none`) |
| `cluster_size`, `cluster_unit` | cluster size where printed (`voxels` or `mm3`) |
| `region`, `hemisphere` | region and hemisphere as printed |
| `source_table`, `source_page` | table and page of the peak |
| `x_printed`, `y_printed`, `z_printed` | the printed coordinate where the entered one differs from it (see `flipped_x`) |
| `coordinate_as_printed` | the printed coordinate where the report does not print signed numbers (e.g. `58R, 5P, 8S`) |
| `flags` | `sub_peak`: printed as a local maximum of a larger cluster; `no_stat`: no statistic printed; `hemisphere_mismatch`: the printed hemisphere disagrees with the sign of *x*; `flipped_x`: the *x* signs of the report's table are opposite to its hemisphere labels throughout, and the entered *x* follows the labels; `sign`: a sign that is unclear on the printed page; `out_of_brain`: outside the brain after conversion; `centre_of_mass`: a centre of mass, not a peak |
| `peak_note` | remark printed with the peak (e.g. a table footnote) |
| `used_in` | the meta-analyses the peak's contrast enters |

## previous_syntheses.csv

The 18 reports found through previous syntheses: whether the database search also found them, their status, and the
syntheses that include or cite them (the eight not found by the database search are listed in Supplementary Table S1b).

