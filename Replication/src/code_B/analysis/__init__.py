import importlib.util
from pathlib import Path

_path = Path(__file__).resolve().parent.parent / "analysis.py"
_spec = importlib.util.spec_from_file_location("_fedstate_analysis_file", _path)
if _spec is None or _spec.loader is None:
    raise ImportError(f"cannot load {_path}")
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)

BRANCHES = _mod.BRANCHES
criterion1_from_disk = _mod.criterion1_from_disk
write_branch_table = _mod.write_branch_table
write_client_table = _mod.write_client_table
write_fork_report = _mod.write_fork_report
write_main_artifacts = _mod.write_main_artifacts
write_partial_criterion1 = _mod.write_partial_criterion1
write_round_table = _mod.write_round_table
