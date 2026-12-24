# 环境说明

统计复算使用 Python、NumPy、pandas、SciPy 和 Matplotlib。已核对的命令见 `README.md`。

训练使用 CUDA GPU。确定性设置包括 `CUBLAS_WORKSPACE_CONFIG=:4096:8`、cuDNN deterministic，以及关闭 TF32。这些训练设置不是 CPU 复算所必需的。

`requirements.txt` 列出复算依赖。`training_pip_freeze.txt` 列出训练环境中的软件包。
