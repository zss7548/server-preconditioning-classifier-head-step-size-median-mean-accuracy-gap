# Server preconditioning and classifier-head step size shape the median–mean accuracy gap in federated learning

This repository is the public data and code package for the paper *Server preconditioning and classifier-head step size shape the median–mean accuracy gap in federated learning*.

It contains seed-level accuracies, frozen configurations, CIFAR-10 partition indices, analysis scripts, and figure files.

## Repository Layout

- `Data_Table_S1.csv`: Data Table S1
- `Data_Table_S2.csv`: Data Table S2
- `Replication/`: Replication package, including result tables, configurations, partitions, code, analysis scripts, figures, and documentation

The same package description is also stored in `Replication/readme.md`.

## Directory Structure

Inside `Replication/`:

- `data/`: Full-precision result tables
- `configs/`: Stage configurations and hyperparameter selection records
- `partitions/`: CIFAR-10 validation index and client partition indices
- `src/`: Training and evaluation code
- `analysis/`: Recomputation and plotting scripts
- `figures/`: Figure files and plots reproduced from source tables
- `documentation/`: Data dictionary, run manifest, and figure–table mapping

## Installation

Run the following commands from `Replication/`:

```bash
cd Replication
python -m pip install -r requirements.txt
```

Statistical recomputation can be run on CPU. Model training requires a CUDA GPU.

## Data Acquisition

CIFAR-10 can be obtained from the official source:

```text
https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz
```

The validation index is stored at `Replication/partitions/cifar10/val_idx.npy` with SHA-256 checksum `0f928b9c44e99f34c934f0fe073801e0e510b4b82f0cd68d86ff099ae0c5fc7a`.

Raw CIFAR-10 and FEMNIST datasets are not included in this package. Seed-level summary results for FEMNIST are provided in `Replication/data/femnist/`.

## Recomputation

Run the following command from `Replication/`:

```bash
python analysis/recompute.py
```

Outputs are written to `analysis/output/` and `documentation/coverage.csv`.

Key verification values:

- Data Table S1: 456 rows
- Data Table S2: 32 rows
- Fig. 1a: SmallCNN 4.727 pp, ResNet-8-GN 3.038 pp
- Fig. 3: Forward 0.931, Reverse 0.950
- Fig. 4b: $E(1) = 1.76$ pp, $E(1/64) = -0.026$ pp, $K = 1.79$ pp
- Table 2: cwmed gain under L = 3.451 pp, $J(L) = 3.271$ pp
- Table 4: $Q = 1.985$ pp
- Fig. 1c: Window reversal 8/8, round-500 reversal 5/8

Accuracies are reported in `%`, and differences in `pp`. Empty cells denote missing or not-applicable values, not zero.

## Plotting

Run the following commands from `Replication/`:

```bash
python analysis/plot_fig4.py
python analysis/plot_figures.py
```

These two scripts reproduce Fig. 4, and Figs. 1, 2, 3, and C.1, respectively, from the source tables. Outputs are saved to `figures/reproduced/`.

## Training Code

Stage-specific training code is located in `Replication/src/`, configurations in `Replication/configs/`, and CIFAR-10 partitions in `Replication/partitions/cifar10/`.

## Computation Conventions

The primary evaluation window covers rounds 410, 420, ..., 500. Each trajectory is averaged over the window first, and paired differences are then computed by seed. Multiple windows from the same trajectory are not independent replicates.

`L`, `H`, `R`, `C`, and `N` denote second-moment denominator granularity (or norm matching), not parameter freezing or single-layer training.

## Materials Not Included

- Raw CIFAR-10 and FEMNIST datasets
- FEMNIST writer-level indices
- Saved model weights

See `Replication/documentation/figure_table_mapping.md` for the mapping between figures, tables, and source files.
