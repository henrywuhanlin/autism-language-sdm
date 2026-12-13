"""Inputs for the level maps of the SDM linear model (modality + age).

Description of the moderator effects in the manner of estimated marginal means: for each moderator, one map per level,
predicted by the model with the other moderator at its sample mean:
- spoken, written (modality);
- pediatric, adult (age, continuous): the prediction at the mean age of the pediatric (< 18 years) and of the adult
  (>= 18) studies of that meta-analysis.

SDM-PSI centres every predictor on the mean of the studies in the model, so the prediction at value v of predictor x
is the hypothesis `intercept + (v - mean(x)) x x`. SDM-PSI's permutations accept only an intercept or a single
predictor, so these maps are fitted without permutations and thresholded uncorrected (scripts/run_sdm.sh, LEVELS=1).
Weights are kept positive: written is coded 1 in a reverse-coded copy (written = 1 - modality), and the pediatric age,
which lies below the mean, uses negage = -age. Each such copy refits the same model. Means are over the studies the
model uses.

Reads sdm_input/{between,C1,C2}; writes sdm_input_levels/<analysis>/ with the peak files, sdm_table.txt (original
columns plus written and negage), levels.tsv (name, model, hypothesis) and levels_detail.csv.

Usage: python scripts/build_level_inputs.py
"""
import shutil
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import ANALYSES, MODEL, SDM_INPUT as SRC, SDM_INPUT_LEVELS as OUT  # noqa: E402

ADULT_AGE = 18.0


def fmt(v):
    return str(int(v)) if v in (0.0, 1.0) else f"{v:.4f}".rstrip("0").rstrip(".")


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    report = []
    for an in ANALYSES:
        src, out = SRC / an, OUT / an
        out.mkdir(parents=True)
        for f in src.iterdir():
            if f.name != "sdm_table.txt":
                shutil.copyfile(f, out / f.name)
        raw = pd.read_csv(src / "sdm_table.txt", sep="\t", dtype=str, keep_default_na=False)  # written back verbatim
        t = pd.read_csv(src / "sdm_table.txt", sep="\t")
        new = pd.DataFrame({"written": 1 - t["modality"], "negage": -t["age"]})
        txt = new.apply(lambda c: c.map(lambda v: "NA" if pd.isna(v) else fmt(float(v))))
        pd.concat([raw, txt], axis=1).to_csv(out / "sdm_table.txt", sep="\t", index=False)
        t = pd.concat([t, new], axis=1)
        used = t.dropna(subset=MODEL)

        mean = {c: float(used[c].mean()) for c in ("modality", "age", "written", "negage")}
        ped, adu = used.loc[used["age"] < ADULT_AGE, "age"], used.loc[used["age"] >= ADULT_AGE, "age"]
        # name: (moderator, variable in the model, value of that variable at the level, studies at the level)
        levels = {
            "spoken": ("modality", "modality", 1.0, int((used["modality"] >= 0.5).sum())),
            "written": ("modality", "written", 1.0, int((used["modality"] < 0.5).sum())),
            "pediatric": ("age", "negage", -float(ped.mean()), len(ped)),
            "adult": ("age", "age", float(adu.mean()), len(adu)),
        }
        rows = []
        for name, (mod, var, value, n_at) in levels.items():
            model = [var if m == mod else m for m in MODEL]
            w = [1.0] + [0.0] * len(MODEL)
            w[model.index(var) + 1] = value - mean[var]
            rows.append(dict(name=name, moderator=mod, model="+".join(model), hyp="+".join(fmt(v) for v in w),
                             level_value=round(abs(value), 2), variable_mean=round(mean[var], 4),
                             studies_at_level=n_at, studies_in_model=len(used)))
        L = pd.DataFrame(rows)
        assert (L["hyp"].str.split("+").apply(lambda ws: all(float(x) >= 0 for x in ws))).all(), "negative weight"
        L.to_csv(out / "levels.tsv", sep="\t", index=False, header=False, columns=["name", "model", "hyp"])
        L.to_csv(out / "levels_detail.csv", index=False)
        report.append(f"{an}:\n" + L.drop(columns=["moderator"]).to_string(index=False))
    print("\n\n".join(report))


if __name__ == "__main__":
    main()
