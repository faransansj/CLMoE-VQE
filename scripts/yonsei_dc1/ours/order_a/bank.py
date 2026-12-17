"""Decode a reverse-order bank using the certified factorial implementation."""
from pathlib import Path
import sys

from pin import ROOT


def order_bank():
    # run_bank prepends the historical tools directory at import time. Bind the
    # patched evaluator and its transitive protocol/training imports first.
    import ours_protocol
    import reload_ours_vlt5
    import run_ours_vlt5

    tools = ROOT / 'repo/scripts/yonsei_dc1/ours'
    for module in (ours_protocol, reload_ours_vlt5, run_ours_vlt5):
        if Path(module.__file__).resolve().parent != tools:
            raise RuntimeError(f'Expected reverse-order worker from {tools}, got {module.__file__}')
    import run_bank
    sys.path.remove(str(run_bank.TOOLS))
    run_bank.OLD = ROOT
    run_bank.WARM = ROOT / 'warm'
    return run_bank


if __name__ == '__main__':
    name, init = sys.argv[1:]
    order_bank().run(ROOT / 'factorial', 'full02', name, init)
