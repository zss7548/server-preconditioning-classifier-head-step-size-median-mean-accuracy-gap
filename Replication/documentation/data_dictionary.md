# Data dictionary

Accuracy columns are in percent. Difference columns are in percentage points. Empty cells are missing values.

## Data_Table_S1.csv

Pairing key: `cohort, seed, model, evaluation, allocation, operator, aggregator, server_lr, head_multiplier`.

| Column | Meaning | Allowed values |
|---|---|---|
| cohort | Result group | allocation, step_test, development_sweep, resnet_optimizer_test, freezing_controls |
| seed | Full training seed | integers listed in the table |
| model | Network | SmallCNN, ResNet-8-GN |
| evaluation | Split used for the stored accuracy | test, validation |
| allocation | Client partition | mixed, skewed |
| operator | Server update | L, H, C, S3, SF, FF |
| aggregator | Client aggregation | umean, cwmed |
| server_lr | Server learning rate | 0.00125, 0.0025, 0.005, 0.01 |
| head_multiplier | Head update multiplier gamma | 0, 0.015625, 0.03125, 0.0625, 0.125, 0.25, 0.35, 0.5, 0.7, 1, 1.4 |
| accuracy_pct_410_500 | Mean accuracy over rounds 410-500 | percent |
| checkpoint_sd_pp_allocation_only | Sample SD of the last ten evaluation accuracies, denominator 9 | pp; filled only for allocation |

`development_sweep` is validation on seeds 7001 and 7002. The other cohorts are confirmation tests. The 456 rows are not 456 independent statistical repeats.

## Data_Table_S2.csv

Pairing key: `seed, window`. All four windows come from the same 128 allocation trajectories.

| Column | Meaning |
|---|---|
| seed | Allocation seed 23101-23108 |
| window | test_410_500, test_310_500, test_460_500, or test_500_500 |
| alloc_diff_J_low_pp | Skewed minus mixed J at server_lr 0.00125 |
| alloc_diff_J_high_pp | Skewed minus mixed J at server_lr 0.0025 |
| Q_pp | Equal-weight mean of the two allocation differences |
| mixed_high_D_default_pp | Mixed allocation, eta 0.0025, gamma 1: cwmed minus umean |
| mixed_high_D_reduced_pp | Mixed allocation, eta 0.0025, gamma 1/64: cwmed minus umean |
| mixed_high_delta_cwmed_pp | Mixed high-rate cwmed change from gamma 1 to 1/64 |
| mixed_high_delta_umean_pp | Mixed high-rate umean change from gamma 1 to 1/64 |
| mixed_high_J_pp | Mixed high-rate J |
| alloc_diff_delta_cwmed_rate_avg_pp | Allocation difference in the cwmed rate change, averaged over the two rates |
| alloc_diff_delta_umean_rate_avg_pp | Allocation difference in the umean rate change, averaged over the two rates |
| mixed_high_median_to_mean_lead | 1 if mixed high-rate cwmed exceeds umean at gamma 1 |
| mixed_high_median_gain_positive | 1 if mixed high-rate cwmed rises when gamma falls to 1/64 |

A rise in median accuracy and a rank reversal are separate events. The reversal used for Figure 1c is a sign change of D after the window mean, or at round 500 for the single-point count.

## Stage tables

| File | Contents |
|---|---|
| data/gate/gate_g4_per_seed.csv | Gate seeds 7201-7208. S0 and S3 are 1000-round trajectories. Windows 410-500 and 910-1000 come from the same run_id. S0 is server SGD without momentum. |
| data/mechA/per_seed_effects.csv | SmallCNN seeds 7301-7316 absolute accuracies and paired differences |
| data/B/per_seed_effects.csv | ResNet-8-GN seeds 7401-7410 absolute accuracies and paired differences |
| data/cls/per_seed_effects.csv | Seeds 7501-7508 module controls, including H_fc1 and H_conv |
| data/head_r/summary_by_seed.csv | Seeds 7501-7508 L/H/R/C/N/F absolute accuracies |
| data/head_next/summary_by_seed.csv | Head-next absolute accuracies, including the ResNet head control |
| data/femnist/per_seed_accuracy.csv | FEMNIST seeds 8101-8108. test_sample_pp is the same-writer sample-weighted primary score. heldout_* are the 360 unseen-writer round-500 scores. |
| data/m4/per_seed_effects.csv | Seeds 9601-9608 L1/L*/H1/H* |
| data/m7/per_seed.csv | Historical and swapped-rate per-seed accuracies used by Figure 4 and the freezing controls |
| data/closeout/per_seed_effects.csv | Closeout paired effects, including split-rate J(L) |
| data/skew128/eval_points.csv | Per-evaluation test accuracy for the 128 allocation runs. test_acc is stored in [0, 1]. |
| data/figC1/*.csv | Exploratory Z tables, public run index, and per-round client rosters. Public identifiers are R001 onward. |
| data/mechA/s1_grid_val_windows.csv | S1 development validation scores, including the extension step 0.8 |
| data/B/resnet_lh_reuse_check.csv | ResNet-8-GN L/H rows in Data Table S1 matched to the corresponding run records |
| data/m4/reuse_map.csv | Seven confirmation runs per seed and the selected gamma reused for L* and H* |
| data/closeout/run_source_map.csv | New and reused run records with their source stage |
| data/figures/fig1b_lr_ranking.csv | SmallCNN umean accuracies used for the learning-rate ranking |
| data/figures/fig1c_aggregator_ranking.csv | Mixed-allocation high-rate accuracies used for the aggregator ranking |
| documentation/model_parameter_summary.csv | Total and head parameter counts |

## Operators

- S0: server SGD without momentum
- S1: server SGD with momentum
- S3: FedAdam with beta1 = 0.9
- L: beta1 = 0, tensor-wise RMS denominator
- H: beta1 = 0, coordinate-wise denominator on the classifier head
- R: matched non-head control
- C: beta1 = 0, coordinate-wise denominator on every coordinate
- N: head tensor-norm control
- SF / FF: freezing controls

umean is unweighted averaging. cwmed is the coordinate-wise median of 10 clients, the mean of the 5th and 6th ordered values.

## CIFAR-10 partition

The validation set is the 5,000 indices in `partitions/cifar10/val_idx.npy`. The remaining 45,000 training positions form the client pool. Class quotas use largest-remainder rounding. Each client keeps at least 10 samples. Skewed and mixed partitions store client sizes and label histograms in `partitions/cifar10/skew128/`.

## FEMNIST evaluation

The primary FEMNIST score is the same-writer sample-weighted test accuracy. The held-out columns are the round-500 scores of 360 unseen writers, reported with sample weighting and writer weighting. Writer-level indices are not included.
