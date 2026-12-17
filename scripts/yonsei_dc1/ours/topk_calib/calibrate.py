"""Select one no-task-ID rule on final-stage validation, then replay the certified test trajectory."""
import gzip
import json
import math
import os
from pathlib import Path
import sys

# Flat on the worker; use the same certified modules in a checkout for offline replay.
PACKAGE = Path(__file__).resolve().parent
if not (PACKAGE / 'replay_trace.py').is_file():
    sys.path.append(str(PACKAGE.parent / 'factorial_a'))
from replay_trace import f32, require, sha, tokens

F = Path('/scratch2/faransansj/ours-factorial-20261123/a')
R = Path('/scratch2/faransansj/ours-topk-calib-20261123')
RULES = [('top1', 'sum', 0.0, None)] + [
    (f'{g}-{lam}-{tau}', g, lam, tau)
    for g in ('sum', 'mean') for lam in (0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0)
    for tau in (0.05, 0.1, 0.2, 0.3, 0.5, None)]


class DecisionEngine:
    def __init__(self, generation):
        self.eos = generation['eos_token_id']
        self.cap = generation['max_length'] - 1
        require(type(self.eos) is int and generation.get('max_new_tokens') is None,
                'Unrecognized generation bounds')

    def checked(self, rec):
        # Validate emitted tokens once per candidate, not once per grid point.
        _, e, a, r, l, e2, r2, l2, a2, ch, y, p, y2, p2, mch, mneed = rec
        avg = tokens(y, p, l, self.eos, self.cap)
        avg2 = None if l2 is None else tokens(y2, p2, l2, self.eos, self.cap)
        row = e, a, r, l, avg, e2, a2, r2, l2, avg2
        for g, lam, expert, needed in [('sum', 1., ch, l2 is not None),
                                        ('mean', 1., mch, mneed), ('sum', 0., e, False)]:
            found, _, used = self.decide(row, g, lam, None)
            require((found, used) == (expert, needed), 'Decision differs from certified native rule')
        return row

    @staticmethod
    def decide(row, g, lam, tau):
        e, a, r, l, avg, e2, a2, r2, l2, avg2 = row
        first = f32(r + f32(lam * (l if g == 'sum' else avg)))
        needed = e2 is not None and (tau is None or f32(r - r2) < tau) and r2 > first
        if needed:
            if l2 is None:
                raise ValueError('Candidate rule outside generated union')
            if f32(r2 + f32(lam * (l2 if g == 'sum' else avg2))) > first:
                return e2, a2, True
        return e, a, needed


class Grid:
    def __init__(self, engine):
        self.engine = engine
        self.parts = [[] for _ in RULES]
        self.calls = [0] * len(RULES)
        self.switches = [0] * len(RULES)
        self.n = 0

    def add(self, task, loader, raw, prepared):
        ids = [r[0] for r in raw]
        require(len(prepared) == len(ids) == len(set(ids)) == len(loader.dataset),
                f'Incomplete scorer coverage for {task}')
        self.n += len(ids)
        for i, (_, g, lam, tau) in enumerate(RULES):
            answers = {}
            calls = switches = 0
            for qid, row in zip(ids, prepared):
                expert, answers[qid], used = self.engine.decide(row, g, lam, tau)
                calls += used
                switches += expert != row[0]
            value = float(loader.evaluator.evaluate_raw(answers)['overall'])
            require(math.isfinite(value), f'Nonfinite native score for {task}')
            self.parts[i].append((task, len(ids), value))
            self.calls[i] += calls
            self.switches[i] += switches

    def finish(self, tasks):
        rows = []
        for i, (rule, g, lam, tau) in enumerate(RULES):
            scores = []
            for task in tasks:
                parts = [(n, v) for t, n, v in self.parts[i] if t == task]
                require(parts and sum(n for n, _ in parts) > 0, 'Missing grid task: ' + task)
                scores.append(parts[0][1] if len(parts) == 1 else
                              sum(n * v for n, v in parts) / sum(n for n, _ in parts))
            rows.append(dict(rule=rule, g=g, lam=lam, tau=tau, objective=sum(scores)/len(tasks),
                             runner_rate=self.calls[i]/self.n, switch_rate=self.switches[i]/self.n))
        best = min(range(len(rows)), key=lambda i: (-rows[i]['objective'], self.calls[i],
                   rows[i]['lam'], math.inf if rows[i]['tau'] is None else rows[i]['tau'], rows[i]['g'] != 'sum'))
        return rows, rows[best]


def run(name, init):
    from bank_inputs import freeze_validation, open_bank, validation_loaders
    from pin import streams
    from test_replay import replay_test

    require(name in streams() and init in ('cold', 'warm'), 'Invalid certified bank')
    out = R / 'banks' / name / init
    trainer, ready, bank, pair_sha, bank_sha = open_bank(name, init, F, out)
    profile = bank['profile']
    engine = DecisionEngine(bank['generation_config'])
    freeze_validation(trainer, ready, bank, out)
    trace = out / 'val-decisions.jsonl.gz'
    grid = Grid(engine)
    with gzip.open(trace, 'rt') as f:
        for task, group, loader in validation_loaders(trainer, ready, bank):
            t, gr, raw = json.loads(next(f))
            require((t, gr) == (task, group), 'Frozen validation order differs')
            grid.add(task, loader, raw, [engine.checked(r) for r in raw])
        require(not f.read(), 'Extra validation records')
    rows, chosen = grid.finish(profile['tasks'])
    val = dict(decisions_sha256=sha(trace), n=grid.n, grid=rows, chosen=chosen,
               top1_objective=rows[0]['objective'], skipped_holdout_group=profile['fold'])
    print('TOPK_VAL_SELECTED', name, init, chosen, flush=True)
    bank_dir = F / 'attempts/full02' / name / init
    cells, direction, test_best = replay_test(trainer, bank, bank_dir, chosen, engine, Grid(engine))
    result = dict(complete=True, run_id=name, init=init, profile=profile, test_bank_sha256=bank_sha,
                  pair_sha256=pair_sha, val=val, cells=cells, switch_direction=direction, test_best=test_best,
                  implementation_sha256={p.name: sha(p) for p in sorted(PACKAGE.glob('*.py'))},
                  job=os.environ['SLURM_JOB_ID'], node=os.uname().nodename)
    with (out / 'calib.json').open('x') as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write('\n')
    print('TOPK_CALIB_COMPLETE', name, init, flush=True)


if __name__ == '__main__':
    run(*sys.argv[1:])
