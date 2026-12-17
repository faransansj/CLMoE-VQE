"""Check native parity and matched coverage of both reverse-order banks."""
import sys

from pin import ROOT


if __name__ == '__main__':
    # collect prepends the historical checkout; bind the campaign metrics first.
    from ours_core import metrics
    import collect

    name, = sys.argv[1:]
    collect.pair(ROOT / 'factorial', 'full02', name)
