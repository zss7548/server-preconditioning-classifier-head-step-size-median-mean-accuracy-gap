# Server preconditioning and classifier-head step size shape the median–mean accuracy gap in federated learning

This repository is the public data and code package for the paper *Server preconditioning and classifier-head step size shape the median–mean accuracy gap in federated learning*.

It contains seed-level accuracies, frozen configurations, CIFAR-10 partition indices, analysis scripts, and figure files.

The replication package is in `Replication/`. Paths below are relative to that directory. Run the commands from `Replication/`. The two seed-level tables are `Replication/data/Data_Table_S1.csv` and `Replication/data/Data_Table_S2.csv`.

## Directory Structure

- `data/`: Full-precision seed-level result tables (including `Data_Table_S1.csv` and `Data_Table_S2.csv`)
- `configs/`: Stage configurations and hyperparameter selection records
- `partitions/`: CIFAR-10 validation index and client partition indices
- `src/`: Training and evaluation code
- `analysis/`: Recomputation and plotting scripts
- `figures/`: Figure files and plots reproduced from source tables
- `documentation/`: Data dictionary, run manifest, and figure–table mapping

## Installation

```bash
python -m pip install -r requirements.txt
```

Statistical recomputation can be run on CPU. Model training requires a CUDA GPU.

## Data Acquisition

CIFAR-10 can be obtained from the official source:

```text
https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz
```

The validation index is stored at `partitions/cifar10/val_idx.npy` with SHA-256 checksum `0f928b9c44e99f34c934f0fe073801e0e510b4b82f0cd68d86ff099ae0c5fc7a`.

Raw CIFAR-10 and FEMNIST datasets are not included in this package. Seed-level summary results for FEMNIST are provided in `data/femnist/`.

## Primary Seed-Level CSV Tables (`Data_Table_S1.csv` and `Data_Table_S2.csv`)

Accuracies are reported in `%`, and accuracy differences or standard deviations in percentage points (`pp`). Empty cells denote missing or not-applicable values, never zero.

### 1. `data/Data_Table_S1.csv` (Supplementary Data S1; 456 rows, 11 columns)

Reports window-averaged accuracy (averaged within each run across the ten evaluations at rounds `410, 420, ..., 500`) by seed and configuration across five experimental groups:

- `development_sweep` (80 rows): Ten-point SmallCNN validation multiplier sweep ($\gamma \in \{1.4, 1, 0.7, 0.5, 0.35, 0.25, 0.125, 0.0625, 0.03125, 0.015625\}$) under `L` and `H` on development seeds `7001–7002` (Fig. 4a).
- `step_test` (176 rows): Matched $\gamma \in \{1, 1/64\}$ confirmation comparisons comprising 96 distinct SmallCNN runs across split and shared server learning rates on seeds `10701–10708` (Fig. 1b, Fig. 4b, and Table 2, Panels A–B) and 80 ResNet-8-GN runs under `L` and `H` at $\eta = 0.005$ on seeds `7401–7410` (Table 2, Panel C).
- `allocation` (128 rows): SmallCNN client-allocation experiment crossing skewed Dirichlet ($\alpha = 0.1$) and size-matched randomly mixed partitions with two aggregators, $\eta \in \{0.00125, 0.0025\}$, and $\gamma \in \{1, 1/64\}$ under `L` on seeds `23101–23108` (Fig. 1c and Table 4). These rows also populate within-run late-window checkpoint standard deviations.
- `resnet_optimizer_test` (40 rows): ResNet-8-GN test accuracies comparing FedAdam (`S3`, $\eta = 0.01$) and zero-momentum coordinate-wise scaling (`C`, $\eta = 0.005$) across seeds `7401–7410` (Section 7.3 and Table S1; full `S0`/`S1`/`L`/`C`/`S3` baselines are in `data/B/per_seed_effects.csv`).
- `freezing_controls` (32 rows): SmallCNN server-only head freezing (`SF`) and full head freezing (`FF`) boundary controls ($\gamma = 0$) at split server rates on seeds `10701–10708` (Appendix A and Table S7).

The 456 rows combine paired experimental conditions and shared baseline trajectories on the same training seeds rather than 456 independent statistical replicates.

**Pairing key:** `(cohort, seed, model, evaluation, allocation, operator, aggregator, server_lr, head_multiplier)`

| Column | Description | Units / Allowed Values |
| :--- | :--- | :--- |
| `cohort` | Experimental group identifier | `development_sweep`, `step_test`, `allocation`, `resnet_optimizer_test`, `freezing_controls` |
| `seed` | Deterministic training seed | `7001–7002`, `7401–7410`, `10701–10708`, `23101–23108` |
| `model` | Neural network architecture | `SmallCNN`, `ResNet-8-GN` |
| `evaluation` | Dataset split evaluated | `validation` (`development_sweep` only), `test` (all confirmation groups) |
| `allocation` | Client data partition protocol | `skewed` (Dirichlet $\alpha = 0.1$), `mixed` (size-matched random permutation) |
| `operator` | Server update / preconditioning operator | `L`, `H`, `C`, `S3`, `SF`, `FF` |
| `aggregator` | Client displacement aggregation rule | `umean` (unweighted mean), `cwmed` (coordinate-wise median) |
| `server_lr` | Base server learning rate $\eta$ | `0.00125`, `0.0025`, `0.005`, `0.01` |
| `head_multiplier` | Classifier-head step multiplier $\gamma$ | `0` (`SF`/`FF`), or `{0.015625, 0.03125, 0.0625, 0.125, 0.25, 0.35, 0.5, 0.7, 1.0, 1.4}` (`0.015625 = 1/64`) |
| `accuracy_pct_410_500` | Mean accuracy over the 10 checkpoints at rounds `410, 420, ..., 500` | `%` |
| `checkpoint_sd_pp_allocation_only` | Within-run sample SD (divisor `9`) across the 10 checkpoints in rounds `410–500` | `pp` (populated for `allocation` rows; empty otherwise) |

### 2. `data/Data_Table_S2.csv` (Supplementary Data S2; 32 rows, 14 columns)

Reports seed-level client-allocation contrasts and within-seed ranking indicators across four evaluation windows (`8` seeds `23101–23108` $\times$ `4` windows re-evaluating the same 128 `allocation` trajectories; Fig. 1c, Table 4, and Table S5). Under size-matched random mixing at the higher shared server rate ($\eta = 0.0025$), comparing the two signed gaps (`mixed_high_D_default_pp` at $\gamma = 1$ and `mixed_high_D_reduced_pp` at $\gamma = 1/64$) shows whether the two aggregation rules reversed rank within each seed, which is distinct from whether median-aggregation accuracy itself rose (`mixed_high_median_gain_positive`).

**Pairing key:** `(seed, window)`

| Column | Description | Units / Allowed Values |
| :--- | :--- | :--- |
| `seed` | Client-allocation training seed | `23101–23108` |
| `window` | Checkpoint evaluation window | `test_410_500` (primary, 10 evals), `test_310_500` (20 evals), `test_460_500` (5 evals), `test_500_500` (round 500) |
| `alloc_diff_J_low_pp` | Skewed-minus-mixed contrast in $J_s(L)$ at $\eta = 0.00125$ | `pp` |
| `alloc_diff_J_high_pp` | Skewed-minus-mixed contrast in $J_s(L)$ at $\eta = 0.0025$ | `pp` |
| `Q_pp` | Primary seed-level allocation contrast $Q_s = \frac{1}{2}(\text{low} + \text{high})$ (Eq. (8)) | `pp` |
| `mixed_high_D_default_pp` | Signed gap $D_s = \mathrm{Acc}(\mathrm{cwmed}) - \mathrm{Acc}(\mathrm{umean})$ under random mixing at $\eta = 0.0025, \gamma = 1$ | `pp` |
| `mixed_high_D_reduced_pp` | Signed gap $D_s = \mathrm{Acc}(\mathrm{cwmed}) - \mathrm{Acc}(\mathrm{umean})$ under random mixing at $\eta = 0.0025, \gamma = 1/64$ | `pp` |
| `mixed_high_delta_cwmed_pp` | `cwmed` accuracy change from $\gamma = 1$ to $1/64$ under random mixing at $\eta = 0.0025$ | `pp` |
| `mixed_high_delta_umean_pp` | `umean` accuracy change from $\gamma = 1$ to $1/64$ under random mixing at $\eta = 0.0025$ | `pp` |
| `mixed_high_J_pp` | Relative gain $J_s(L) = \Delta\mathrm{Acc}(\mathrm{cwmed}) - \Delta\mathrm{Acc}(\mathrm{umean})$ under random mixing at $\eta = 0.0025$ | `pp` |
| `alloc_diff_delta_cwmed_rate_avg_pp` | Skewed-minus-mixed difference in `cwmed` gain ($\gamma: 1 \to 1/64$), averaged across $\eta \in \{0.00125, 0.0025\}$ | `pp` |
| `alloc_diff_delta_umean_rate_avg_pp` | Skewed-minus-mixed difference in `umean` gain ($\gamma: 1 \to 1/64$), averaged across $\eta \in \{0.00125, 0.0025\}$ | `pp` |
| `mixed_high_median_to_mean_lead` | Indicator (`1`/`0`) that `cwmed` leads at $\gamma = 1$ (`D > 0`) and `umean` leads at $\gamma = 1/64$ (`D < 0`) under mixing at $\eta = 0.0025$ | `1` or `0` (`8/8` in `410–500`, `310–500`, `460–500`; `5/8` at round `500`) |
| `mixed_high_median_gain_positive` | Indicator (`1`/`0`) that `mixed_high_delta_cwmed_pp > 0` | `1` or `0` |

See `documentation/data_dictionary.md` for stage-specific tables under `data/`.

## Manuscript–Repository Label Mapping

Scripts and verification logs in `analysis/` and `documentation/` retain internal appendix identifiers from the pre-split draft alongside the final Supplementary Material numbering:

| Final Supplementary Item | Legacy Script / Log Identifier | Content Summary |
| :--- | :--- | :--- |
| `Table S1` | `Table B.1` | CIFAR-10 baseline optimizer and denominator-granularity accuracies |
| `Table S2` | `Table B.2` | Independent 8-seed SmallCNN cohort (`7201–7208`) and 1,000-round continuation |
| `Table S3` | `Table C.1` | Default-multiplier ($\gamma = 1$) module localization and norm-matching accuracies |
| `Table S4` | `Table B.3` | Four-point head-multiplier search confirmation (`9601–9608`) |
| `Table S5` | `Table B.4` | Sensitivity of main contrasts to alternative evaluation windows |
| `Table S6` | `Table C.2` | Paired gap shifts on 360 held-out FEMNIST writers at round 500 |
| `Table S7` | `Table A.1` | Full 11-stage experimental provenance, seed cohorts, and Holm testing rules |
| `Fig. S1` (`Supplementary Note S1`) | `Fig. C.1` | Exploratory stratification by participating-client label composition ($Z_t$) |
| `Supplementary Data S1` | `Data Table S1` (`data/Data_Table_S1.csv`) | 456-row seed-level window-averaged accuracy and checkpoint SD table |
| `Supplementary Data S2` | `Data Table S2` (`data/Data_Table_S2.csv`) | 32-row seed-level allocation contrast and ranking indicator table |

## Recomputation

Run the following command from the package root directory:

```bash
python analysis/recompute.py
```

Outputs are written to `analysis/output/` and `documentation/coverage.csv`.

Key verification values:

- Data Table S1 (`Supplementary Data S1`): 456 rows
- Data Table S2 (`Supplementary Data S2`): 32 rows
- Fig. 1a: SmallCNN 4.727 pp, ResNet-8-GN 3.038 pp
- Fig. 3: Forward 0.931, Reverse 0.950
- Fig. 4b: $E(1) = 1.76$ pp, $E(1/64) = -0.026$ pp, $K = 1.79$ pp
- Table 2: cwmed gain under L = 3.451 pp, $J(L) = 3.271$ pp
- Table 4: $Q = 1.985$ pp
- Fig. 1c: Window reversal 8/8, round-500 reversal 5/8

## Plotting

```bash
python analysis/plot_fig4.py
python analysis/plot_figures.py
```

These two scripts reproduce Fig. 4, and Figs. 1, 2, 3, and S1 (logged as `Figure_C1_from_source.pdf`), respectively, from the source tables. Outputs are saved to `figures/reproduced/`.

## Training Code

Stage-specific training code is located in `src/`, configurations in `configs/`, and CIFAR-10 partitions in `partitions/cifar10/`.

## Computation Conventions

The primary evaluation window covers rounds 410, 420, ..., 500. Each trajectory is averaged over the window first, and paired differences are then computed by seed. Multiple windows from the same trajectory are not independent replicates.

`L`, `H`, `R`, `C`, and `N` denote second-moment denominator granularity (or norm matching), not parameter freezing or single-layer training.

## Materials Not Included

- Raw CIFAR-10 and FEMNIST datasets
- FEMNIST writer-level indices
- Saved model weights

See `documentation/figure_table_mapping.md` for the mapping between figures, tables, and source files.
