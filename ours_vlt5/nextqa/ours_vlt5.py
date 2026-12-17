"""NExT-QA entry point for the identical Protocol-A adapter implementation."""
import importlib.util
from pathlib import Path

_path = Path(__file__).resolve().parents[1] / "src" / "ours_vlt5.py"
_spec = importlib.util.spec_from_file_location("_ours_vlt5_shared", _path)
_shared = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_shared)
parse_ours_args = _shared.parse_ours_args
attach_ours = _shared.attach_ours
router_features = _shared.router_features
routed_test_step = _shared.routed_test_step
__all__ = ["parse_ours_args", "attach_ours", "router_features", "routed_test_step"]
