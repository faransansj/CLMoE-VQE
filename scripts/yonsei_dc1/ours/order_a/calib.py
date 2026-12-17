"""Use the original validation grid and replay its chosen rule on reverse-order test banks."""
import sys

from bank import order_bank
from pin import ROOT


if __name__ == '__main__':
    name, init = sys.argv[1:]
    order_bank()  # bank_inputs imports the campaign's OLD and WARM inside open_bank.
    import calibrate

    calibrate.F = ROOT / 'factorial'
    calibrate.R = ROOT / 'calib'
    # Even NExT's test-only training report has a separate native val loader.
    # The existing calibrator requires authenticated val IDs; test_best is diagnostic only.
    calibrate.run(name, init)
