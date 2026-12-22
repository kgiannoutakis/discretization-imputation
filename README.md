# Numerical Discretization in Missing-Value Imputation

This repository contains the experimental code for a study of numerical
discretization before and after missing-value imputation on 40 OpenML
datasets.

The repository contains source code, experiment definitions and reference
fingerprints only. 

## Installation

The experiments reported in the manuscript used Windows 11, Python 3.14.0
and single-thread execution. The package versions reported in the manuscript
are listed in `requirements-paper.txt`. For the closest reproduction, use
the reported software versions whenever they are available for your platform. The file pins the reported versions only, not all transitive
dependencies.

For a portable Python environment (Python 3.12 or later), use:

```bash
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell, instead:
# .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```



## Reproduce the experiments

Run the following commands from the repository root. Access to OpenML is
required for initial preparation. Dataset versions are identified by their
OpenML IDs.

```bash
python -m imputation_benchmark.run prepare
python -m imputation_benchmark.run all_accuracy
python -m imputation_benchmark.run all_timing
python -m imputation_benchmark.analyze
python -m imputation_benchmark.figures
```

A complete run is computationally expensive. Individual experiments can be
executed separately, using the same prepared data and masks:

| Stage | Experiment | Conditions | Evaluation records |
| --- | --- | ---: | ---: |
| `baseline` | Eight continuous imputers; four missingness rates | 2,400 | 19,200 |
| `main` | Continuous, Pre and Post; three strategies and five bin counts | 720 | 178,560 |
| `clipping` | Continuous, Clip-Obs, Clip-Rep and matched Post | 720 | 184,320 |
| `representatives` | Alternative reconstruction representatives | 720 | 34,560 |
| `input_representation` | Pre-Rep, Pre-Rep-QN and Pre-Rep-QC | 240 | 34,560 |
| `boundary` | Median boundary assignment and nearest-representative control | 720 | 30,960 |
| `diagnostics` | Observed-only dataset characteristics | 720 | 720 |
| `timing` | Paired Continuous, Pre and Post timing | 240 | 74,880 |
| `lightgbm` | External versus internal binning | 240 | 3,600 |
| `clipping_timing` | Computational cost of output range restriction | 240 | 4,320 |

For example:

```bash
python -m imputation_benchmark.run main
python -m imputation_benchmark.run clipping
python -m imputation_benchmark.analyze
```

For the optional extreme-error diagnostic in Appendix C, after preparation:

```bash
python -m imputation_benchmark.analyze --extreme
```

This command evaluates the diagnostic configuration and its iteration-limit
variants. The magnitude of extreme errors may vary across numerical
environments.

By default, generated files are written to the  `work/` directory.
All commands accept `--work PATH` for alternative storage. Use the same
directory throughout an experiment. Accuracy stages save checkpoints by
condition and can resume when code, configuration and environment match.
Timing sessions are kept separate, use a different work directory for
each new timing session.




## Result analysis

`imputation_benchmark.analyze` produces CSV tables and JSON audit summaries
from complete, newly generated experiment outputs. These include imputation
ranks, the Friedman omnibus test, paired descriptive comparisons, error
decomposition and lower-bound checks, granularity and bin recovery, clipping,
boundary assignment, input representation, dataset-level associations,
execution times, paired speedups, pointwise dataset bootstrap intervals and
Pareto fronts.

## Figures

After completing the main, clipping and boundary experiments and running
the analysis command, generate the two numerical figures:

```bash
python -m imputation_benchmark.figures
```



