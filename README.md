# Numerical Discretization in Missing-Value Imputation: Reconstruction Error, Data Representation and Computational Efficiency

Experimental code for the comparison of discretization before and after missing-value
imputation on 40 numerical OpenML datasets.

## Installation

The experiments used Windows 11, Python 3.14.0 and single-thread execution.
The manuscript's package versions are listed in `requirements-paper.txt`.
For a portable environment with Python 3.12 or later:

```bash
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Use the reported package versions where available to reproduce the numerical results
as closely as possible.

## Reproduce the experiments

From the repository root, run:

```bash
python -m imputation_benchmark.run prepare
python -m imputation_benchmark.run all_accuracy
python -m imputation_benchmark.run all_timing
python -m imputation_benchmark.analyze
python -m imputation_benchmark.figures
```

Preparation downloads the datasets from OpenML and generates missingness masks.
Dataset IDs and experimental settings are in `design/experiment.json`.
Prepared matrices and the 720 main benchmark masks are checked against the
reference fingerprints in `design/`. No datasets or generated results are
distributed with the code.

Individual experiments can also be run separately:

| Stage | Experiment | Conditions | Evaluation records |
| --- | --- | ---: | ---: |
| `baseline` | Eight continuous imputers; four missingness rates | 2,400 | 19,200 |
| `main` | Continuous, Pre and Post; three strategies and five bin counts | 720 | 178,560 |
| `clipping` | Continuous, Clip-Obs, Clip-Rep and Post | 720 | 184,320 |
| `representatives` | Alternative reconstruction representatives | 720 | 34,560 |
| `input_representation` | Pre-Rep, Pre-Rep-QN and Pre-Rep-QC | 240 | 34,560 |
| `boundary` | Median boundary assignment and nearest-representative control | 720 | 30,960 |
| `diagnostics` | Dataset characteristics | 720 | 720 |
| `timing` | Continuous, Pre and Post timing | 240 | 74,880 |
| `lightgbm` | External versus internal binning | 240 | 3,600 |
| `clipping_timing` | Computational cost of output range restriction | 240 | 4,320 |

For example:

```bash
python -m imputation_benchmark.run main
python -m imputation_benchmark.run clipping
python -m imputation_benchmark.analyze
```

The optional extreme-error diagnostic in Appendix C can be run after preparation:

```bash
python -m imputation_benchmark.analyze --extreme
```

Results are written to `work/` (or to a directory specified with `--work PATH`).
Use the same directory throughout an experiment. Accuracy stages save checkpoints;
use a separate work directory for each timing session. Full runs are required for
the statistical analysis. Numerical results, particularly extreme errors and timing,
may vary with the software and hardware environment.

## Result analysis

The analysis command writes CSV and JSON files to `work/analysis/`, including
reconstruction errors, imputation ranks, bin recovery, error decomposition,
lower bounds, clipping, dataset characteristics and execution times.

The main comparison uses the Friedman test on dataset-level mean NRMSE.
After rejection at the 5% level, the three exact two-sided Wilcoxon signed-rank
tests use the same dataset-level values, with Holm adjustment across the three
comparisons. The results are in:

- `pipeline_friedman.csv`
- `pipeline_pairwise.csv`

The remaining comparisons and dataset associations are descriptive.

## Figures

After the main, clipping and boundary experiments and the analysis command:

```bash
python -m imputation_benchmark.figures
```

The numerical figures are written to `work/figures/`:

| Figure | PDF |
| --- | --- |
| 3: Sensitivity to the number of bins | `f03_granularity.pdf` |
| 4: Sensitivity to quantile boundary assignment | `f05_median_ties.pdf` |

PNG and CSV versions are also produced. Figures 1 and 2 are LaTeX diagrams.

## License

MIT (see `LICENSE`).
