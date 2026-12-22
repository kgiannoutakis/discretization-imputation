# Numerical Discretization in Missing-Value Imputation

This repository contains the experimental code for a study of numerical
discretization before and after missing-value imputation on 40 OpenML
datasets.

The repository contains source code, experiment definitions and reference
fingerprints only. It does not contain downloaded datasets, missingness masks,
fitted models, generated results, preprint files or execution logs.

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

The portable dependency set is not a guarantee of identical floating-point
results. Package availability and compatibility depend on the platform and
Python version. Use the reference fingerprints and the recorded environment
to check the comparability of runs.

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

By default, generated files are written to the ignored `work/` directory.
All commands accept `--work PATH` for alternative storage. Use the same
directory throughout an experiment. Accuracy stages save checkpoints by
condition and can resume when code, configuration and environment match.
Timing sessions are kept separate; use a different work directory for
each new timing session.
The option `--limit-conditions 1` is intended only for an integration smoke
run; partial results cannot be used by the analysis command.

## Benchmark protocol

- Dataset IDs, prepared matrix dimensions, matrix SHA-256 fingerprints and
  experimental settings are specified in `design/experiment.json`.
- Preparation retrieves predictor matrices, applies the numeric feature
  and complete-case selection rules, and generates artificial missingness
  using pyampute. The fully observed anchor feature is selected using
  the number of distinct observed values.
- The baseline experiment uses nominal missingness rates 5%, 10%, 30% and
  50%, with seeds 42–46. The main discretization benchmark uses 10% and 50%,
  with seeds 42–44. Matched timing and input-representation experiments use
  seed 42. The mechanisms are MCAR, MAR and MNAR.
- The main experiment uses nominal bin counts 2, 5, 10, 20 and 50. Uniform,
  quantile and optimal scalar quantization (OSQ) operators are fitted to
  observed entries. The Pre and Post pipelines share these operators.
- The main centroid reconstruction uses the observed-entry mean in a
  single-bin feature. Empty intervals use their midpoint. The
  representative-selection experiment compares midpoint, centroid and
  median reconstruction.
- Standardization for imputation is fitted to the available estimator
  inputs. Reconstruction is assessed only on deliberately withheld
  entries, normalized by the complete reference feature standard
  deviations. The complete reference matrix is not used to fit bins,
  representatives or imputers.
- Masks are common across compared configurations. The 720 main benchmark
  mask checksums are recorded in `design/mask_hashes.json`, without the
  masks themselves. All 40 prepared matrix fingerprints and available
  reference mask fingerprints are checked by default. A mismatch stops the
  experiment rather than silently accepting different data. An explicitly
  non-identical reproduction may use
  `prepare --allow-fingerprint-mismatch`; mismatches will be recorded in
  the preparation manifest.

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

| Manuscript figure | Output in `work/figures/` |
| --- | --- |
| Figure 3: Sensitivity to the number of bins | `f03_granularity.pdf` |
| Figure 4: Sensitivity to quantile boundary assignment | `f05_median_ties.pdf` |

Both figures are also written as PNG images and CSV files containing the
plotted values. The PDF filenames can be used directly in the LaTeX
manuscript. Figures 1 and 2 are methodological diagrams defined in LaTeX
and do not depend on the experimental results.

## Repository layout

```text
imputation_benchmark/
    kernels.py           Numerical and imputation routines
    supplementary.py     Supplementary experiment kernels
    descriptors.py       Observed-only feature descriptors
    run.py               Preparation, orchestration, checkpoints
    analyze.py           Descriptive tables, audits and timing summaries
    figures.py           Numerical result plots
design/
    experiment.json     Dataset IDs and experimental settings
    mask_hashes.json    Reference mask fingerprints
tests/
    test_benchmark.py   Small offline numerical/integration checks
requirements.txt
requirements-paper.txt
README.md
```

## Numerical reproducibility

The reference data and mask fingerprints provide an explicit comparability
check. Use the software versions specified in the manuscript for the
closest numerical agreement. SoftImpute can exhibit numerical variability,
and quantile boundary assignments can be sensitive to floating-point rounding.
KNN results can also vary when several candidates have equal distances.
Ill-conditioned iterative regression estimates may be sensitive to the
numerical environment.

The OSQ dynamic program uses binary64 arithmetic explicitly to ensure
consistent floating-point precision across platforms. Timing depends on
hardware, operating system, library versions and measurement conditions.
The offline tests exercise the numerical routines using small artificial
matrices. Running all experiments requires the dependencies listed above
and substantially more computation.

## Citation

If you use this code, please cite the associated manuscript, *Numerical
Discretization in Missing-Value Imputation*. Publication details may be added
once available.
