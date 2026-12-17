"""Figure 3: complete validation sweep and three separate fixed-policy test points."""
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from figure_common import NAMES, STREAMS, bank, finish, plt, write_csv

STEM = 'figure3_sensitivity'
WEIGHTS = (.05, .1, .2, .3, .5, .7, 1.)
MARGINS = (.05, .1, .2, .3, .5, None)
POLICIES = {'top1': ('s', 'Top-1'), 'raw_sum': ('^', 'Ungated sum'), 'chosen': ('D', 'Dev choice')}


def marks(ax, rows):
    for row in rows:
        for policy, (mark, _) in POLICIES.items():
            if row[policy]:
                ax.scatter(row['runner_percent'], row['delta_ap'], s=32 if policy == 'chosen' else 25,
                           marker=mark, edgecolor='#152128', facecolor='white', lw=1.0, zorder=5)


def values(ds):
    data, source, sha = bank(ds)
    val = data['val']; chosen = val['chosen']['rule']
    grid = val['grid']
    observed = {(p['g'], p['lam'], p['tau']) for p in grid if p['rule'] != 'top1'}
    expected = {(g, w, m) for g in ('sum','mean') for w in WEIGHTS for m in MARGINS}
    if observed != expected or len(grid) != 85 or sum(p['rule'] == chosen for p in grid) != 1:
        raise ValueError(f'Incomplete or ambiguous calibration grid: {source}')
    common = dict(dataset=ds, seed=data['profile']['seed'], init='warm', stage=len(data['profile']['tasks']),
                  source=source, source_sha256=sha, calibration_job=data['job'])
    rows = []
    for p in grid:
        n = val['n']; rate = p['runner_rate']
        rows.append(dict(**common, split='validation', field='val.grid', rule=p['rule'], g=p['g'],
                         lambda_weight=p['lam'], tau_gate=p['tau'] if p['tau'] is not None else 'inf',
                         top1=p['rule']=='top1', raw_sum=(p['g'],p['lam'],p['tau'])==('sum',1.,None),
                         chosen=p['rule']==chosen, ap=p['objective'], ref_top1_ap=val['top1_objective'],
                         delta_ap=p['objective']-val['top1_objective'], n=n, runner_questions=round(n*rate),
                         runner_percent=100*rate, switch_percent=100*p['switch_rate']))
    for key, rule in [('hard','top1'), ('sum','sum-1.0-None'), ('cal',chosen)]:
        p = next(p for p in grid if p['rule'] == rule)
        cell = data['cells'][key]; route = cell['routing_final']; n = route['n']
        ap = cell['metrics']['all']['AP']; ref = data['cells']['hard']['metrics']['all']['AP']
        rows.append(dict(**common, split='test', field=f'cells.{key}', rule=rule, g=p['g'],
                         lambda_weight=p['lam'], tau_gate=p['tau'] if p['tau'] is not None else 'inf',
                         top1=key=='hard', raw_sum=key=='sum', chosen=key=='cal', ap=ap, ref_top1_ap=ref,
                         delta_ap=ap-ref, n=n, runner_questions=route['second_evaluated'],
                         runner_percent=100*route['second_evaluated']/n, switch_percent=100*route['switched']/n))
    return rows


def main():
    fig, axes = plt.subplots(2, 3, figsize=(7.05, 4.40), sharex=True, sharey='row')
    fig.subplots_adjust(left=.105, right=.985, bottom=.30, top=.905, wspace=.13, hspace=.27)
    palette = dict(zip(WEIGHTS, plt.get_cmap('viridis')(np.linspace(.12, .84, len(WEIGHTS)))))
    panels = ['Validation: token sum', 'Validation: token mean', 'Test: fixed policies']
    for ax, title in zip(axes[0], panels):
        ax.set_title(title, fontsize=8.5, fontweight='bold', pad=5)
    rows, selected = [], []
    for i, ds in enumerate(STREAMS):
        block = values(ds); rows.extend(block)
        val = [p for p in block if p['split'] == 'validation']; test = [p for p in block if p['split'] == 'test']
        top1 = next(p for p in val if p['top1'])
        for j, g in enumerate(('sum','mean')):
            ax = axes[i, j]
            subset = [p for p in val if p['g'] == g and not p['top1']]
            for lam, color in palette.items():
                pts = sorted([p for p in subset if p['lambda_weight'] == lam],
                             key=lambda p: float(p['tau_gate']))
                ax.plot([p['runner_percent'] for p in pts], [p['delta_ap'] for p in pts],
                        color=color, lw=.85, marker='o', ms=2.1)
            marks(ax, [top1, *subset])
        ax = axes[i, 2]
        ax.set_facecolor('#f1f4f6'); marks(ax, test)
        for ax in axes[i]:
            ax.axhline(0, color='#99a5ae', lw=.7, zorder=0)
            ax.grid(axis='y', alpha=.12); ax.set_xlim(-5, 105)
            ax.set_xticks([0,25,50,75,100]); ax.yaxis.set_major_locator(MaxNLocator(5))
        y = [p['delta_ap'] for p in block]; pad = (max(y)-min(y))*.13
        axes[i,0].set_ylim(min(y)-pad,max(y)+pad)
        axes[i,0].set_ylabel(f"{NAMES[ds]}\nΔ AP (points)")
        pv = next(p for p in val if p['chosen']); pt = next(p for p in test if p['chosen'])
        selected.append(f"{NAMES[ds]}: {pv['g']}, λ={pv['lambda_weight']:g}, τ={pv['tau_gate']}, "
                        f"dev ΔAP {pv['delta_ap']:+.3f} at {pv['runner_percent']:.1f}%, "
                        f"test ΔAP {pt['delta_ap']:+.3f} at {pt['runner_percent']:.1f}% "
                        f"({pt['runner_questions']:,}/{pt['n']:,} questions)")
    fig.text(.54,.218,'Questions requiring a second expert generation (%)', ha='center', fontsize=8)
    weights = [Line2D([], [], color=c, marker='o', ms=3, lw=1.1, label=f'{w:g}') for w,c in palette.items()]
    fig.legend(handles=weights, loc='lower center', bbox_to_anchor=(.53,.108), ncol=7, handlelength=1.3,
               columnspacing=1.05, title='Validation sweep: answer-score weight λ', title_fontsize=7)
    policies = [Line2D([],[], ls='none', marker=m, color='#152128', mfc='white', ms=5, label=name)
                for m,name in POLICIES.values()]
    fig.legend(handles=policies, loc='lower center', bbox_to_anchor=(.53,.035), ncol=3,
               handlelength=1, columnspacing=1.7)
    write_csv(STEM, rows)
    finish(fig, STEM, 'Figure 3. Sensitivity of warm standard streams to adaptive top-2 routing on fixed final '
           'checkpoints (no retraining). The first two columns contain all 85 rules per dataset: a common top-1 '
           'reference and 2 answer-score functions × 7 weights λ × 6 ridge-margin gates τ. Each colored line '
           'connects measured rules for one weight as τ increases (0.05, 0.1, 0.2, 0.3, 0.5, no gate); it does '
           'not imply performance between rules. A second generation is required only when the margin gate '
           'passes and the rank-2 expert could beat rank 1. The y-axis subtracts the top-1 objective on that '
           'same split; the x-axis is the empirical fraction of questions requiring a second generation according '
           'to the replayed rule, a demand proxy rather than runtime, FLOPs, or the number of calls used to '
           'collect the traces. The diamond marks the final validation choice (maximum task-average native '
           'score; ties favor fewer calls). The distinct test column only scores top-1, the original uncapped '
           'sum rule (λ=1), and that validation choice; it is not a test hyperparameter sweep. The calibration '
           'study followed observation of the original sum-rule test loss, so this is not an independent '
           'prospective test of the rule-selection procedure. Single runs, not seed averages. ' + '; '.join(selected) + '.')


if __name__ == '__main__':
    main()
