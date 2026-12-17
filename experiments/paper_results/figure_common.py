"""Certified standard-stream inputs and deterministic paper figure exports."""
import csv
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DC1 = ROOT / "artifacts/yonsei-dc1"
RESULTS = HERE / "results"
FIGURES = HERE / "figures"
STREAMS = {"vqav2": "A-VQA-STD", "nextqa": "A-NQA-STD"}
NAMES = {"vqav2": "VQAv2", "nextqa": "NExT-QA"}
BLUE, ORANGE, GREEN = "#0072B2", "#D55E00", "#00835F"

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"],
    "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.labelcolor": "#23303b", "axes.edgecolor": "#717b82",
    "xtick.color": "#33434c", "ytick.color": "#33434c",
    "xtick.labelsize": 7, "ytick.labelsize": 7,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "legend.frameon": False, "legend.fontsize": 7,
    "pdf.fonttype": 42, "svg.fonttype": "none", "svg.hashsalt": "protocol-a-figures",
})


def read_json(path):
    raw = path.read_bytes()
    return json.loads(raw), str(path.relative_to(ROOT)), hashlib.sha256(raw).hexdigest()


def bank(dataset):
    name = STREAMS[dataset]
    data, src, digest = read_json(DC1 / "topk-calib-20261123/banks" / name / "warm/calib.json")
    p = data['profile']
    if not (data['complete'] and data['run_id'] == name and data['init'] == 'warm' and
            p['dataset'] == dataset and p['fold'] is None and p['scope'] == 'full' and
            p['protocol'] == dataset + '-standard'):
        raise ValueError(f"Not a complete standard warm bank: {src}")
    pair, _, pair_sha = read_json(DC1 / 'factorial-20261123/a/pairs' / f'{name}.json')
    if (pair_sha != data['pair_sha256'] or not pair['complete'] or
            pair['source']['warm']['bank_sha256'] != data['test_bank_sha256']):
        raise ValueError(f"Certified source pair mismatch: {src}")
    return data, src, digest


@dataclass
class Stream:
    role: str
    method: str
    dataset: str
    tasks: list
    seed: int
    matrix: dict
    source: str
    sha256: str
    field: str
    timing: str

    def __post_init__(self):
        for n, stage in enumerate(self.tasks, start=1):
            for task in self.tasks[:n]:
                v = self.matrix[stage][task]
                if not math.isfinite(v) or not 0 <= v <= 100:
                    raise ValueError(f"Invalid score: {self.source}: {stage}/{task} = {v}")

    def stage_ap(self, n):
        row = self.matrix[self.tasks[n - 1]]
        return mean(row[t] for t in self.tasks[:n])

    def provenance(self):
        return dict(dataset=self.dataset, method=self.method, role=self.role, seed=self.seed,
                    split='test', subset='all', timing=self.timing,
                    source=self.source, source_sha256=self.sha256, field=self.field)


def selected_streams(dataset, *, allow_missing_warm=False):
    """Predeclared, seed/order-matched Vanilla, ER and both SCoT variants.

    Never choose a trajectory by test AP or promote a partial run.
    """
    try:
        d, src, sha = bank(dataset)
    except FileNotFoundError:
        if not allow_missing_warm:
            raise
        # The baselines are independently certified. A missing warm bank is
        # not a reason to withhold them or to admit a different seed.
        tasks, seed, ours = None, {'vqav2': 66666, 'nextqa': 10}[dataset], []
    else:
        tasks, seed = d['profile']['tasks'], d['profile']['seed']
        ours = [Stream(k, label, dataset, tasks, seed, d['cells'][k]['matrices']['all'],
                       src, sha, f'cells.{k}.matrices.all', timing)
                for k, label, timing in [('hard', 'Ours: warm top-1', 'fixed stage-local rule'),
                                         ('cal', 'Ours: warm calibrated', 'final-dev rule replayed at each stage')]]
    baselines = {}
    for path in sorted((RESULTS / 'baselines').glob('*.json')):
        b, source, digest = read_json(path)
        if (b['dataset'], b['subset'], b['fold'], b['seed']) != (dataset, 'all', None, seed):
            continue
        if tasks is None:
            tasks = b['tasks']
        if b['tasks'] != tasks or not b['provenance']:
            raise ValueError(f"Standard-stream export lacks matching order/provenance: {source}")
        name = b['method']
        if name in baselines:
            raise ValueError(f"Duplicate standard stream: {dataset}/{seed}/{name}")
        role = {'Vanilla':'vanilla', 'ER':'er', 'SCoT (paper)':'scot_paper',
                'SCoT (public)':'scot_public'}.get(name)
        if role is None:
            continue
        baselines[name] = Stream(role, name, dataset, tasks, seed, b['matrix'], source,
                                 digest, 'matrix', 'stage-local evaluation')
    return list(baselines.values()) + ours


def write_csv(stem, rows, fields=None):
    RESULTS.mkdir(parents=True, exist_ok=True)
    with (RESULTS / f'{stem}.csv').open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields or list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def finish(fig, stem, caption):
    FIGURES.mkdir(parents=True, exist_ok=True)
    for ext in ('pdf', 'svg', 'png'):
        # Eliminate creation timestamps in the two vector containers.
        metadata = {'pdf': {'CreationDate': None}, 'svg': {'Date': None}, 'png': {}}[ext]
        fig.savefig(FIGURES / f'{stem}.{ext}', dpi=320, metadata=metadata, facecolor='white')
    (FIGURES / f'{stem}.txt').write_text(caption + '\n', encoding='utf-8')
    plt.close(fig)


def coverage(streams):
    msg = []
    for ds, rows in streams.items():
        present = {s.role for s in rows}
        missing = [label for role,label in [('vanilla','Vanilla'),('er','ER'),('scot_public','SCoT public'),
                                            ('scot_paper','SCoT paper')] if role not in present]
        msg.append(f"{NAMES[ds]}: " + ('no certified matrix yet for ' + ', '.join(missing) if missing else 'all named comparators available'))
    return '. '.join(msg) + '.'
