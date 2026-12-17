"""Supplementary Figure 1: standard-stream AP and paired routing contrast."""
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from figure_common import (BLUE, GREEN, ORANGE, NAMES, STREAMS, coverage, finish, plt,
                           selected_streams, write_csv)

STEM = 'supp_figure1_accuracy_curve'
STYLE = {'scot_public': (GREEN, 's', '-'), 'scot_paper': ('#755398', 'd', ':'),
         'vanilla': ('#575764', '^', '-.'), 'er': ('#A6761D', 'x', '--'),
         'hard': (BLUE, 'o', '-'), 'cal': (ORANGE, '.', '--')}
LABEL = {'scot_public': 'SCoT public', 'scot_paper':'SCoT paper', 'er':'ER', 'vanilla': 'Vanilla',
         'hard': 'Ours: fixed top-1', 'cal': 'Ours: calibrated'}


def main():
    streams = {ds: selected_streams(ds) for ds in STREAMS}
    fig, axes = plt.subplots(2, 2, figsize=(7.05, 3.90), sharex='col',
                             gridspec_kw={'height_ratios': [3.0, 1.0]})
    fig.subplots_adjust(left=.09, right=.98, bottom=.25, top=.89, hspace=.20, wspace=.30)
    rows, finals = [], []
    for col, (ds, group) in enumerate(streams.items()):
        top, detail = axes[:, col]
        x = range(1, len(group[0].tasks) + 1)
        curves = {s.role: [s.stage_ap(i) for i in x] for s in group}
        delta = [b - a for a, b in zip(curves['hard'], curves['cal'])]
        for s in group:
            color, marker, ls = STYLE[s.role]
            top.plot(x, curves[s.role], color=color, ls=ls, marker=marker,
                     ms=5.1 if s.role in ('hard', 'cal') else 3.5, lw=1.2,
                     markerfacecolor='white' if s.role == 'hard' else color)
            for i, v in zip(x, curves[s.role]):
                rows.append(dict(**s.provenance(), stage=i, last_learned_task=s.tasks[i-1],
                                 n_tasks=i, ap=v, cal_minus_top1=delta[i-1] if s.role == 'cal' else ''))
        top.set_title(f"({'ab'[col]})  {NAMES[ds]}", loc='left', fontweight='bold', pad=6)
        top.set_ylabel('VQA score (points)' if ds == 'vqav2' else 'WUPS (points)')
        top.yaxis.set_major_locator(MaxNLocator(5, integer=True))
        top.grid(axis='y', alpha=.2, zorder=0)
        detail.axhline(0, color='#77838a', lw=.7)
        detail.plot(x, delta, color=ORANGE, marker='.', lw=1.1, ms=5)
        detail.set_ylim(min(-.08, min(delta) - .05), max(.42, max(delta) + .05))
        detail.set_yticks([0, .2, .4]); detail.set_ylabel('Δ AP¹ (pt)')
        detail.set_xlabel('Number of learned tasks'); detail.set_xticks(x)
        detail.set_xlim(.75, len(x) + .25)
        finals.append(f"{NAMES[ds]}: " + ', '.join(f'{s.method} {s.stage_ap(len(x)):.3f}' for s in group))
    roles = {s.role for group in streams.values() for s in group}
    keys = ['vanilla', 'er', 'scot_public', 'scot_paper', 'hard', 'cal']
    handles = [Line2D([], [], color=STYLE[k][0], marker=STYLE[k][1], ls=STYLE[k][2],
                      ms=5, lw=1.2, markerfacecolor='white' if k=='hard' else STYLE[k][0],
                      label=LABEL[k]) for k in keys if k in roles]
    fig.legend(handles=handles, loc='lower center', ncol=len(handles), bbox_to_anchor=(.5,.065))
    fig.text(.5, .032, '¹ Calibrated minus top-1 on the same warm checkpoints; earlier calibrated stages are retrospective.',
             ha='center', fontsize=7)
    write_csv(STEM, rows)
    finish(fig, STEM, 'Supplementary Figure 1. Standard-stream performance after learning each task. Each point is the unweighted '
           'mean of native test scores for tasks learned up to that checkpoint (not the final AP copied across stages). '
           'Changing task composition can change AP without forgetting. Lower panels magnify the paired difference '
           'between two routing rules on identical warm checkpoints. The fixed top-1 policy is usable online. The '
           'calibrated policy was chosen on final-stage native validation after the original sum-rule test degradation '
           'was studied, then replayed on each test checkpoint; only its final point needs no later validation data. '
           'Baseline curves use each stage’s own weights, without final-stage calibration. VQAv2 uses the native '
           'VQA scorer and NExT-QA uses native WUPS. Both SCoT variants are shown, not selected by final AP. '
           + coverage(streams) + ' SCoT labels designate locally measured public/paper merge variants, '
           'not published scores. The common stream and scoring protocol do not equalize trainable parameters or '
           'replay budgets. Each curve is one run per dataset (VQAv2 seed 66666; NExT-QA seed 10); no seed '
           'uncertainty is estimable. Final AP (points): ' + '; '.join(finals) + '.')


if __name__ == '__main__':
    main()
