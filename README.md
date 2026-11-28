# Analysis code for the INSPIRE CPB MAP construct-validity audit

This repository contains the code used for the manuscript *A construct-validity audit of threshold-defined physiological exposures: the cardiopulmonary bypass mean arterial pressure case in a public perioperative database*.

The code derives a cardiac-surgery cardiopulmonary bypass (CPB) cohort from INSPIRE v1.4.2, computes mean arterial pressure (MAP) time-weighted average and cumulative time below 55 mmHg, audits the raw value spectrum and threshold behaviour, checks endpoint definitions, and produces the results and figures reported in the manuscript.

## Data

INSPIRE v1.4.2: Lim L, Lee H, Jung CW, et al. *Scientific Data* 2024;11:655. doi:10.1038/s41597-024-03517-4.

The raw dataset is **not** included in this repository. It must be obtained from the source repository under the applicable licence and access conditions. Use of the data is restricted to research; no re-identification and no transfer of identifiable raw records are permitted.

## Contents

| File | Purpose |
|---|---|
| `code/10_extract_cbro2_cpb.py` | Cohort selection and derivation of exposure, outcome and covariate tables |
| `code/11_map_quality_precheck.py` | Availability, artefact rates, rank correlation, cross-classification and kappa |
| `code/12_results_full_analysis.py` | Full analysis, sensitivity analyses and endpoint cross-checks |
| `code/20_export_study_csv_package.py` | Export of the derived CSV dataset and data dictionary |
| `code/30_generate_bmc_figures.py` | Generation of the four manuscript figures |
| `zenodo_deposit.py` | Optional helper to archive a tagged release on Zenodo and print the DOI |
| `CITATION.cff` | Software citation metadata |
| `LICENSE` | MIT licence for the code only |

## Reproduction

The scripts use absolute paths that were valid on the analysis machine. Set `BASE` / input and output paths at the top of each script to the local locations before running.

```bash
python3 code/10_extract_cbro2_cpb.py
python3 code/11_map_quality_precheck.py
python3 code/12_results_full_analysis.py
python3 code/20_export_study_csv_package.py
python3 code/30_generate_bmc_figures.py
```

Requirements: Python 3.13; pandas, numpy, scipy, statsmodels, matplotlib. The random seed is fixed at 20261127 for bootstrap resampling and multiple imputation.

## DOI and archiving

The archived, versioned release will be deposited on Zenodo and linked from a GitHub release. Once deposited, replace the DOI placeholder in `CITATION.cff`, in the manuscript's Data availability statement, and in the cover letter with the assigned DOI (format `10.5281/zenodo.<record-id>`).

Create a Zenodo personal access token with both `deposit:write` and `deposit:actions` scopes (the latter is required to publish). Then create the archive after setting `ZENODO_TOKEN`:

```bash
ZENODO_TOKEN=<token> python3 zenodo_deposit.py --sandbox   # test deposit
ZENODO_TOKEN=<token> python3 zenodo_deposit.py             # production deposit
```

The script prints the published DOI. It does not create a GitHub repository; create and push the repository first, then optionally link it in the Zenodo metadata.

## Citation

Please cite the manuscript, the INSPIRE dataset and this archived software release. The software citation metadata is in `CITATION.cff`.
