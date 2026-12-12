# Finding tuberculosis in children under 5 in rural Vietnam: microsimulation code

Code for the paper "Finding tuberculosis in children under 5 in rural Vietnam: A microsimulation comparing detection designs" (Qingbin Li, University of Sydney).

Repository: https://github.com/qili3613/tb-under5-viet-microsim
Archived version: Zenodo DOI to be added after the first release.

The model simulates children under 5 with tuberculosis (TB) in a hypothetical rural Vietnamese setting parameterised with national estimates. It compares passive case finding with household contact investigation, sentinel screening of admitted children, health worker rounds, private engagement and a combination, using stool Xpert Ultra plus clinical evaluation or the WHO treatment decision algorithm. All results are per 100,000 children under 5 per year.

## Requirements

- Python 3.13 (results were produced with Python 3.13.18 on Linux x86_64)
- numpy 2.5.3, matplotlib 3.11.2, pillow 13.0.0 (see requirements.txt)

```
pip install -r requirements.txt
```

## Reproducing all results

```
python3 run_all.py
```

This runs steps 01 to 15 in order and writes every output to `results/` and the figures to `results/figures/`. With 4 CPU cores the full run takes about 15 to 20 minutes and needs about 2 GB of free disk space for the per-draw files.

To run selected steps only, give their 2-digit prefixes, for example `python3 run_all.py 11 12`. Steps 06 to 15 read the per-draw files written by steps 01 to 05, so run those first.

All random numbers come from NumPy generators seeded from the master seed 20261213, so a rerun gives identical results. Each draw simulates 20,000 children with TB, and there are 1,000 draws.

Optional environment variables:

| Variable | Default | Meaning |
|---|---|---|
| NDRAW | 1000 | Number of probabilistic draws |
| NCHILD | 20000 | Children with TB simulated per draw |
| NPROC | number of CPU cores | Parallel worker processes |
| NBOOT | 1000 | Bootstrap resamples for the PRCC intervals (step 09) |

A quick test run: `NDRAW=20 python3 run_all.py 01 06 08` (results will differ from the paper, which uses the defaults).

## Files

| File | What it does | Paper output |
|---|---|---|
| model.py | The microsimulation: input distributions, calibration to the notification and diagnosis targets, the detection designs, deaths and preventive treatment | All |
| common.py | Paths, settings, parallel map and summary helpers | All |
| 01_main.py | Base case, clinical and algorithm pathways, 1, 2 and 4 rounds a year | Tables 3, 5 and 6, S1 Table, Fig 2 |
| 02_structural_scenarios.py | Structural scenarios, including correlated rounds and beta-PERT inputs | S2 Table Part A, Table 9 |
| 03_targeting_scenarios.py | Sentinel screening at fixed prevalence among screened admissions | Table 7, S3 Table |
| 04_component_scenarios.py | Diagnostic components, household index mix and reach, age strata, stochastic replicates | S2 Table Part B, S5 Table Part D |
| 05_alternative_analyses.py | Contact prevalence 1.2%, clinical specificity 97% and 54%, unreported treatment fixed at 0, 25 and 50%, all draws kept, delay and case fatality scenarios, preventive treatment harm, rural scenario | Table 9, S2 Table Parts C and D, S11 Table |
| 06_paired_differences.py | Paired differences between designs and Monte Carlo standard errors | Table 4, S5 Table Parts B and C |
| 07_calibration.py | Rejected input sets, input distributions before and after calibration, correlations among calibrated inputs, for the base case and for no unreported treatment | S5 Table Part A |
| 08_flow.py | Flow of children through each design | S4 Table |
| 09_prcc.py | Partial rank correlation coefficients with bootstrap 95% intervals and the monotonicity check | Fig 3, S6 Table |
| 10_scenario_summaries.py | Summaries of the component and alternative scenarios and the 30% household cap check | S2 Table, S5 Table Part D |
| 11_costs.py | Cost layer, one-way unit cost analysis and cost excluding preventive treatment | Table 8, S8 Table, S11 Table |
| 12_false_positive_harms.py | Expected drug harms of unnecessary treatment courses | S10 Table |
| 13_unreported_treatment_curve.py | Rank probabilities by share of unreported treatment | S12 Table, S1 Fig |
| 14_reach.py | Reach, number screened per child found first, treatment starts | S13 Table |
| 15_figures.py | Figures | Fig 2, Fig 3, S1 Fig |
| run_all.py | Runs every step in order | |

Fig 1 (model structure) is a diagram and is not produced by the code.

## Outputs kept in the repository

The small summary outputs (text tables and summary JSON files) are kept in `results/`. The large per-draw JSON files (several hundred MB in total) are not kept, because `run_all.py` regenerates them exactly. See `.gitignore`.

## Licence

To be chosen by the author before the first release.

## Citation

Please cite the paper and the Zenodo archive (DOI to be added).
