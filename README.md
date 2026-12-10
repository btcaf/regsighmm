# regsighmm

A probabilistic graphical model based on the HMM, with two latent layers: a Markov
chain over genomic regions, which emits COSMIC signatures, which in turn emit the 
observable SBS mutations. The number of regions is chosen by leave-one-chromosome-out
cross-validation with a difference-based one-standard-error rule.


## Install and run

```bash
uv sync
uv run regsighmm configs/patient.yml                          # one model per patient
uv run regsighmm configs/merged.yml                           # one model for the whole cohort
uv run regsighmm --resume outputs/patient/<timestamp>         # resumes interrupted run
uv run regsighmm --aggregate-only outputs/patient/<timestamp> # only performs aggregation of existing fits
```

## Output

All outputs are written to `<run_dir>/`. Note: by "group" we mean either a single patient or
the merged cohort, i.e. a single set of observations we fit the model to.

| Path | Description |
| --- | --- |
| `config.yml` | Configuration with all paths made absolute. |
| `cells/<group>/R<k>/*.json` | Raw per-fit records, one file per job. |
| `cells.csv` | All fits, one row per fit. |
| `cv_by_region.csv` | Per group and R: CV score, SE, and gap to the best R. |
| `selection.csv` | Per group: 1-SE pick and argmax. |
| `groups/<group>/R<k>.yml` | Best-of-restarts full-data parameters for each R. |
| `groups/<group>/decoded.tsv.gz` | Group mutations with their Viterbi region under the selected R. |

## Layout

| file | contents |
|---|---|
| `src/regsighmm/kernels.py` | Numba forward-backward and Viterbi |
| `src/regsighmm/model.py` | `RegSigHMM`: EM, inference, Viterbi, params I/O |
| `src/regsighmm/data.py` | loading mutations and signatures; per-patient / merged groups |
| `src/regsighmm/cv.py` | CV jobs, 1-SE selection |
| `src/regsighmm/run.py` | CLI: parallel fitting, resume, aggregation |
| `data/` | input data, not in git: ICGC BRCA-EU mutations, COSMIC signatures |
