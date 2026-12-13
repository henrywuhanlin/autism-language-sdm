"""Paths and settings shared by the scripts. Every path is relative to the repository root."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SDM_INPUT = ROOT / "sdm_input"                # SDM-PSI input folders (build_sdm_inputs.py)
SDM_INPUT_LEVELS = ROOT / "sdm_input_levels"  # inputs of the level fits (build_level_inputs.py)
RUN = ROOT / "sdm_output"                     # SDM-PSI output of the linear model (run_sdm.sh)
LEVEL_RUN = ROOT / "sdm_output_levels"        # SDM-PSI output of the level fits (run_sdm.sh, LEVELS=1)
RESULTS = ROOT / "results"
SDM_RESULTS = RESULTS / "sdm"                 # per meta-analysis (sdm_report.py)
LEVEL_RESULTS = RESULTS / "levels"            # level maps and marginal means (sdm_level_maps.py)
PAPER = RESULTS / "paper"                     # numbers of the paper (ms_*.py)
FIGS = ROOT / "figures"
TABLES = ROOT / "tables"
EXTERNAL = ROOT / "external"                  # third-party software and atlases (external/README.md)
HCP_VOLUME = EXTERNAL / "cab_np" / "Glasser360_MNI152NLin6_2mm.nii.gz"  # HCP-MMP1, 360 parcels (make_hcp_volume.py)

ANALYSES = ("between", "C1", "C2")            # between-group, autistic group, non-autistic group
MODEL = ["modality", "age"]                   # moderators of the linear model
