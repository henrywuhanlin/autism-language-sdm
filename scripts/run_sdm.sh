#!/bin/bash
# SDM-PSI 6.23 for the three meta-analyses: C1, C2 (one-sample) and between (two-sample, signed).
# Per meta-analysis: preprocessing; the linear model modality + age (main effects, centred by SDM-PSI) with three
# hypotheses (intercept, modality, age); FWE (TFCE) permutations; thresholds at TFCE p < .05, extent 10 voxels. At
# every significant peak of the intercept map: `extract` (effect size, tau2, I2) and `bias` (Egger-type test, excess
# significance, funnel plot), written to analysis_intercept/extracts and analysis_intercept/plots.
#
# Usage: bash scripts/run_sdm.sh <input dir> <output dir> <imputations> <permutations> <threads> [analyses...]
#   model:  bash scripts/run_sdm.sh sdm_input sdm_output 50 1000 14 between C1 C2
#   levels: LEVELS=1 bash scripts/run_sdm.sh sdm_input_levels sdm_output_levels 50 0 14 between C1 C2
# Each meta-analysis takes about 11 h on 14 threads (each hypothesis about 50 min to fit and 3 h of permutations) and
# about 15 GB of disk; each level fit about 40 min.
#
# SDM_BIN: path to SDM-PSI's console program sdm_parse (default: the macOS build in external/, see
# external/README.md; Linux: external/SdmPsiGui-linux64-v6.23/bin/linux64/sdm_parse).
# Level maps: LEVELS=1 runs, instead of the model hypotheses, one fit per line of <input>/<analysis>/levels.tsv
# (name, model, hypothesis; scripts/build_level_inputs.py), each thresholded UNCORRECTED at voxel p < LEVEL_P
# (default 0.005) and 10 voxels, without permutations (SDM-PSI's perm accepts only an intercept or a single predictor);
# the permutation count is ignored. The final level maps (p < .001, 10 voxels) are thresholded by
# scripts/sdm_level_maps.py from SDM-PSI's uncorrected p maps.
# Resume after an interruption: RESUME=1 with the same arguments. An existing analysis folder is kept (its
# sdm_table.txt must equal the input's) and every step whose output is there is skipped. An interrupted `perm` leaves
# analysis_<h>/fwe/ behind; it is renamed fwe_interrupted_<time> before the step reruns. DRYRUN=1 (with RESUME=1)
# prints the plan and changes nothing.
# Notes: sdm_parse is called directly (SDM-PSI's `sdm` wrapper breaks on spaces in paths); a no-op `open` stops
# SDM-PSI from opening browser tabs; `threshold`, `extract` and `bias` exit with code 134 when SDM-PSI tries to start
# MRIcron, after writing their outputs; mi_lm takes threads as `<vars>,<hyp>,<nimp>,<filter>,<threads>`.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
SDM="${SDM_BIN:-$HERE/../external/SdmPsiGui-osx-v6.23/SdmPsiGui.app/Contents/Resources/bin/osx/sdm_parse}"
[ -x "$SDM" ] || { echo "sdm_parse not found: $SDM (set SDM_BIN)"; exit 1; }
SRC="$(cd "$1" && pwd)"
OUT="$(mkdir -p "$2" && cd "$2" && pwd)"
NIMP=$3; NPERM=$4; THREADS=$5; shift 5
ANALYSES=${@:-between C1 C2}
RESUME=${RESUME:-0}; DRYRUN=${DRYRUN:-0}; LEVELS=${LEVELS:-0}
MODEL=modality+age
HYPS=("intercept 1+0+0" "modality 0+1+0" "age 0+0+1")
BIN="$(mktemp -d)"
printf '#!/bin/sh\necho "[open suppressed] $*"\n' > "$BIN/open"; chmod +x "$BIN/open"
export PATH="$BIN:$PATH"

run() {  # run <dir> <log name> <sdm arguments...>
    local dir="$1" log="$2"; shift 2
    local t0=$(date +%s)
    (cd "$dir" && "$SDM" "$@") > "$dir/$log.log" 2>&1
    local rc=$?
    echo "$(basename "$dir") | $* | exit $rc | $(( $(date +%s) - t0 )) s"
}

step() {  # step <output marking the step done, relative to the analysis folder> <dir> <log name> <sdm arguments...>
    local marker="$1" dir="$2"; shift
    if [ "$RESUME" = 1 ] && [ -e "$dir/$marker" ]; then
        echo "$(basename "$dir") | ${*:3} | skipped: done"
    elif [ "$DRYRUN" = 1 ]; then
        echo "$(basename "$dir") | ${*:3} | would run"
    else
        run "$@"
    fi
}

perm_step() {  # perm_step <dir> <log name> <analysis>
    local dir="$1" log="$2" a="$3"
    if [ "$RESUME" = 1 ] && [ ! -e "$dir/analysis_$a/corrp_tfce.nii.gz" ] && [ -d "$dir/analysis_$a/fwe" ]; then
        if [ "$DRYRUN" = 1 ]; then
            echo "$(basename "$dir") | analysis_$a/fwe from an interrupted perm | would be renamed"
        else
            mv "$dir/analysis_$a/fwe" "$dir/analysis_$a/fwe_interrupted_$(date +%Y%m%d_%H%M)"
        fi
    fi
    step "analysis_$a/corrp_tfce.nii.gz" "$dir" "$log" perm "$a,$NPERM,$THREADS"
}

extras() {  # extras <dir> <analysis>: I2, Egger-type bias test and funnel plot at each significant peak
    local dir="$1" a="$2" m
    for m in "$dir/analysis_$a/masks/"mask_${a}_z_tfceCorrected_p_0.05000_10*_peak*.nii.gz; do
        [ -e "$m" ] || continue
        m="$(basename "$m" .nii.gz)"; m="${m#mask_}"
        step "analysis_$a/extracts/extract_$m.txt" "$dir" "08_extract_$m" extract "$a,$m"
        step "analysis_$a/plots/biastest_$m.htm" "$dir" "09_bias_$m" bias "$a,$m"
    done
}

for an in $ANALYSES; do
    D="$OUT/$an"
    if [ "$RESUME" = 1 ] && [ -d "$D" ]; then
        cmp -s "$SRC/$an/sdm_table.txt" "$D/sdm_table.txt" || { echo "$an | sdm_table.txt differs from the input: not resuming"; exit 1; }
        echo "$an | resuming in the existing folder"
    elif [ "$DRYRUN" = 1 ]; then
        echo "$an | would start from scratch"
    else
        rm -rf "$D"; mkdir -p "$D"; cp "$SRC/$an/"* "$D/"
    fi
    step sdm_maps.txt "$D" 01_pp pp gray_matter,1.0,20,gray_matter,2
    if [ "$LEVELS" = 1 ]; then
        LV=()
        while IFS=$'\t' read -r name model hyp; do [ -n "$name" ] && LV+=("$name|$model|$hyp"); done < "$SRC/$an/levels.tsv"
        for entry in "${LV[@]}"; do
            IFS='|' read -r name model hyp <<< "$entry"
            step "analysis_$name/${name}_z.nii.gz" "$D" "05_$name" "$name=mi_lm" "$model,$hyp,$NIMP,,$THREADS"
            P=${LEVEL_P:-0.005}; PS=$(printf '%.5f' "$P")
            step "analysis_$name/${name}_z_uncorrected_p_${PS}_10.nii.gz" "$D" "07_${name}_thr" threshold "analysis_$name/uncorrp,analysis_$name/${name}_z,$P,10"
        done
        continue
    fi
    for h in "${HYPS[@]}"; do
        set -- $h
        step "analysis_$1/$1_z.nii.gz" "$D" "05_$1" "$1=mi_lm" "$MODEL,$2,$NIMP,,$THREADS"
        perm_step "$D" "06_$1_perm" "$1"
        step "analysis_$1/$1_z_tfceCorrected_p_0.05000_10.nii.gz" "$D" "07_$1_thr" threshold "analysis_$1/corrp_tfce,analysis_$1/$1_z,0.05,10"
        [ "$1" = intercept ] && extras "$D" intercept
    done
done
echo "done"
