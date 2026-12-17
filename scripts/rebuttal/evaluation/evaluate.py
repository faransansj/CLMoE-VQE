#!/usr/bin/env python3
"""Single-L40S native evaluation worker; operators use launch.py on SCLAB3."""
import argparse
from pathlib import Path

from bank import Bank


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase', choices=['4a','4b'])
    p.add_argument('--dataset', required=True, choices=['vqav2','nextqa'])
    p.add_argument('--method', required=True, choices=['qv','qv_o'])
    p.add_argument('--attempt', required=True, help='Unique non-overwriting campaign label')
    p.add_argument('--paired', type=Path, help='Finished Task 2 (seed 10) or Task 3 +O cell containing run/ and validation-selection.json')
    p.add_argument('--snap', type=Path, help='Directory holding original SHA-pinned stage weights, not summaries')
    p.add_argument('--datasets', type=Path, help='Bound licensed datasets root (contains nextqa/ or vqa/ and maps)')
    p.add_argument('--model', type=Path, help='Bound frozen t5-base directory')
    p.add_argument('--nltk-data', type=Path, help='Pinned NExT-QA punkt resource root')
    return p.parse_args()


def main():
    args = arguments()
    bank = Bank(args)
    if args.phase == '4a':
        from online import run
    else:
        from throughput import run
    run(bank)
    print('COMPLETED', bank.out/'summary.json', flush=True)


if __name__ == '__main__':
    main()
