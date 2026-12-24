# 图表映射

| 项目 | 输入文件 | 筛选 | 脚本 | 输出 |
|---|---|---|---|---|
| 图 1 | data/mechA/per_seed_effects.csv; data/B/per_seed_effects.csv; data/figures/fig1b_lr_ranking.csv; data/figures/fig1c_aggregator_ranking.csv | 7301-7316, 7401-7410, 10701-10708, 23101-23108 | analysis/plot_figures.py | figures/reproduced/Figure_1_from_source.pdf |
| 图 2 | data/mechA/per_seed_effects.csv; data/B/per_seed_effects.csv | S0/S1/S3/G/L/C | analysis/plot_figures.py | figures/reproduced/Figure_2_from_source.pdf |
| 图 3 | data/head_r/summary_by_seed.csv | 7501-7508 | analysis/plot_figures.py | figures/reproduced/Figure_3_from_source.pdf |
| 图 4 | data/Data_Table_S1.csv | development_sweep, SmallCNN step_test | analysis/plot_fig4.py | figures/reproduced/Figure_4_from_source.pdf |
| 图 C.1 | data/figC1/historical_z_windows.csv; data/figC1/client_rosters.csv | 104 条记录 | analysis/plot_figures.py | figures/reproduced/Figure_C1_from_source.pdf |
| 表 1 | configs/ | 冻结配置 | 无 | configs/ |
| 表 2 | data/Data_Table_S1.csv; data/closeout/per_seed_effects.csv | step_test, freezing_controls | analysis/recompute.py | documentation/coverage.csv |
| 表 3 | data/femnist/per_seed_accuracy.csv; data/head_r/summary_by_seed.csv | 8101-8108, 7501-7508 | analysis/recompute.py | documentation/coverage.csv |
| 表 4 | data/Data_Table_S1.csv; data/Data_Table_S2.csv; data/skew128/eval_points.csv | 23101-23108 | analysis/recompute.py | analysis/output/q_from_eval_points.csv |
| 表 A.1 | data/closeout/per_seed_effects.csv; data/closeout/tests.csv; data/head_r/stats.json; data/femnist/stats.json | Holm 检验族 | analysis/recompute.py | documentation/coverage.csv |
| 表 B.1 | data/mechA/per_seed_effects.csv; data/B/per_seed_effects.csv | 确认种子 | analysis/recompute.py | documentation/coverage.csv |
| 表 B.2 | data/gate/gate_g4_per_seed.csv | 7201-7208 | analysis/recompute.py | analysis/output/gate_I.csv |
| 表 B.3 | data/m4/per_seed_effects.csv; data/m4/reuse_map.csv; configs/m4/TUNING_SELECTION.json | 9601-9608 | analysis/recompute.py | documentation/coverage.csv |
| 表 B.4 | data/Data_Table_S2.csv; data/closeout/window_sensitivity.csv; data/skew128/window_val.csv | 替代窗口和验证窗口 | analysis/recompute.py | analysis/output/q_from_eval_points.csv |
| 表 C.1 | data/head_r/summary_by_seed.csv; data/cls/per_seed_effects.csv; data/femnist/effects.csv | 模块对照 | analysis/recompute.py | documentation/coverage.csv |
| 表 C.2 | data/femnist/per_seed_accuracy.csv; data/femnist/zero_round500.csv | 未见书写者 | 无 | data/femnist/ |
| Data Table S1 | data/Data_Table_S1.csv | 456 行 | analysis/recompute.py | documentation/coverage.csv |
| Data Table S2 | data/Data_Table_S2.csv | 8 个种子 × 4 个窗口 | analysis/recompute.py | analysis/output/q_from_s1.csv |
