# Pancreatic RNA Deconvolution

Bayesian reference uncertainty and calibration for held-out pancreatic donors.

## Setup

Python 3.9, a C compiler, and the processed data folder are required. The
optional R comparisons use BayesPrism 2.2.3 (commit 1905205), SimBu 1.12.0,
R 4.5.3, NMF 0.28 and snowfall 1.84-6.3. R dependencies are listed in
`environment-r-explicit.txt`.

Copy the `data/` directory from the accompanying processed-data folder
into this repository.

```sh
python3.9 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

## Main experiments

Run from the repository root. Each fit saves checkpoints and can be resumed.
The count observations and reference panel are prepared before fitting.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1

python src/full_suite.py prepare --name baron_main
python src/full_suite.py fit --name baron_main
python src/full_suite.py prepare --dataset islet48 --name islet48_main --max-donors 24 --seeds 4762 --mixtures 8 --scenarios held_out_donor same_donor model_matched
python src/full_suite.py fit --name islet48_main

python src/refine_sampling.py
python src/refine_sampling.py --draws 200000 --warmup 20000
python src/full_suite.py summarize --name baron_main
python src/full_suite.py summarize --name islet48_main
python src/sbc.py

python src/final_diagnostics.py
python src/run_followup.py prepare
python src/run_followup.py tune
python src/run_followup.py evaluate
python src/refine_followup.py
python src/run_followup.py summarize

python src/run_lognormal.py prepare
python src/run_lognormal.py evaluate
python src/run_lognormal.py simulate
python src/run_lognormal.py prepare --homoskedastic
python src/run_lognormal.py evaluate --homoskedastic

python src/followup_intervals.py
python src/followup_intervals.py summary
python src/plot_followup.py
python src/final_sensitivity.py
python src/weak_prior_sensitivity.py
python src/holdout_validation.py
python src/weak_prior_simulation.py
python src/summarize_final_validation.py
python reports/final/build_figures.py
```

## R and sensitivity comparisons

BayesPrism source: https://github.com/Danko-Lab/BayesPrism/tree/1905205

```sh
python src/export_r_inputs.py
Rscript src/run_bayesprism.R .
Rscript src/run_simbu.R .
python src/import_simbu.py
python src/full_suite.py fit --name simbu
python src/full_suite.py fit --name baron_main --kappa 100 --scenario held_out_donor --limit-mixtures 3
python src/full_suite.py fit --name baron_main --kappa 10000 --scenario held_out_donor --limit-mixtures 3
python src/cross_study.py
python src/full_suite.py fit --name cross_study
python src/full_suite.py prepare --name baron_g100 --genes 100 --seeds 4762 --mixtures 3 --scenarios held_out_donor model_matched
python src/full_suite.py fit --name baron_g100
python src/full_suite.py prepare --name baron_g1000 --genes 1000 --seeds 4762 --mixtures 3 --scenarios held_out_donor model_matched
python src/full_suite.py fit --name baron_g1000
python src/refine_sampling.py
python src/refine_sampling.py --draws 200000 --warmup 20000
python src/analyze_full.py
python src/final_diagnostics.py
python src/plot_followup.py
python src/summarize_final_validation.py
python reports/final/build_figures.py
```

Cached CSV outputs are included. The main result table is
`results/full/followup/final_validation_table.csv`. Prediction tables contain
case IDs, donor, depth, method, truth, estimate, bounds and error metrics.
Sampling diagnostics and model-matched checks are stored alongside results.
All fraction units are selected-gene RNA contributions.

Data: GSE84133 (Baron et al., 2016) and GSE221156 (Bandesh et al., 2026).
