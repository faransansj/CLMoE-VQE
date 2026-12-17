"""Figure 2: test-time router memory and training replay budget are different interventions."""
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from figure_common import BLUE, GREEN, NAMES, ORANGE, finish, plt, write_csv
from generate_supplement import ours_memory_rows, scot_replay_rows

STEM = 'figure2_memory_sensitivity'
FIELDS = ('dataset', 'method', 'role', 'budget', 'unit', 'metric', 'value', 'source',
          'source_sha256', 'field')
# Distinct styles remain identifiable in grayscale.
STYLES = {'cold': ('Ours: cold top-1', BLUE, 'o', '--'),
          'warm': ('Ours: warm top-1', ORANGE, 's', '-'),
          'scot_public': ('SCoT (public)', GREEN, '^', '-'),
          'scot_paper': ('SCoT (paper)', '#845991', 'D', '--')}
PANELS = (('vqav2', 'router_features_per_task', (100, 200, 300, 400, 500)),
          ('nextqa', 'router_features_per_task', (12, 25, 37, 50, 62)),
          ('vqav2', 'replay_examples', (1000, 2000, 3000, 4000, 5000)))


def observations():
    rows = []
    unavailable = {}
    for row in ours_memory_rows():
        if row['fold']:
            continue
        role = {'ours_cold': 'cold', 'ours_warm': 'warm'}[row['role']]
        if row['status'] != 'certified':
            if role != 'warm':
                raise ValueError(f"Missing required cold standard sweep: {row['dataset']}")
            unavailable[row['dataset']] = row['status']
        elif row['subset'] == 'all':
            rows.append({**{key: row[key] for key in FIELDS}, 'role': role})
    rows.extend({key: r[key] for key in FIELDS} for r in scot_replay_rows())
    return rows, unavailable


def main():
    rows, unavailable = observations()
    fig, axes = plt.subplots(2, 3, figsize=(7.15, 4.05), sharex='col')
    fig.subplots_adjust(left=.080, right=.988, bottom=.235, top=.885, hspace=.23, wspace=.31)
    plotted, present = [], set()
    for j, (dataset, unit, ticks) in enumerate(PANELS):
        is_router = unit == 'router_features_per_task'
        roles = ('cold', 'warm') if is_router else ('scot_public', 'scot_paper')
        axes[0, j].set_title(f'({chr(97+j)})  {NAMES[dataset]} · ' + ('router' if is_router else 'replay'),
                             loc='left', fontweight='bold')
        for i, metric in enumerate(('AP', 'Forget')):
            ax = axes[i, j]
            for role in roles:
                points = sorted((r for r in rows if (r['dataset'], r['unit'], r['metric'], r['role']) ==
                                 (dataset, unit, metric, role)), key=lambda r: r['budget'])
                if role == 'warm' and dataset in unavailable and not points:
                    continue
                if tuple(r['budget'] for r in points) != ticks or (role == 'warm' and dataset in unavailable):
                    raise ValueError(f'Inconsistent memory evidence: {dataset}/{role}/{metric}')
                _, color, marker, style = STYLES[role]
                ax.plot(ticks, [p['value'] for p in points], color=color, marker=marker, ls=style,
                        lw=1.4, ms=4, markerfacecolor='white' if style == '--' else color)
                plotted.extend(points)
                present.add(role)
            ax.grid(axis='y', alpha=.20)
            ax.set_axisbelow(True)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
            ax.tick_params(length=2, pad=2)
            if j == 0:
                ax.set_ylabel('Std AP ↑ (pt)' if metric == 'AP' else 'Std Forget ↓ (pt)')
        bottom = axes[1, j]
        bottom.set_xticks(ticks, [str(n) if is_router else f'{n//1000}k' for n in ticks])
        bottom.set_xlabel('Router features / task' if is_router else 'Replay examples (total)')
    if len(plotted) != len(rows):
        raise ValueError('Unplotted certified memory rows')
    handles = [Line2D([], [], label=label, color=color, marker=marker, ls=style, lw=1.4, ms=4,
                      markerfacecolor='white' if style == '--' else color)
               for role, (label, color, marker, style) in STYLES.items() if role in present]
    fig.legend(handles=handles, loc='lower center', ncol=len(handles), bbox_to_anchor=(.5, .017))
    write_csv(STEM, plotted, FIELDS)
    coverage = []
    for ds in sorted(unavailable):
        status = unavailable[ds]
        reason = ('warm evaluation failed' if any(w in status.lower() for w in
                  ('fail', 'error', 'cancel', 'timeout', 'timed out', 'out_of_memory', 'out of memory',
                   'preempt', 'deadline', 'oom')) else 'warm pending')
        coverage.append(f'{NAMES[ds]}: {reason} ({status}).')
    finish(fig, STEM, 'Figure 2. Memory sensitivity on the standard streams. Upper panels report final '
           'unweighted mean task performance (AP); lower panels report mean peak-before-final minus '
           'final performance on earlier tasks (Forget). In (a,b), only the number of stored router '
           'features used per task during top-1 evaluation changes; checkpoints are fixed within each '
           'initialization. In (c), both SCoT merge variants (public and paper) are trained separately '
           'at each total replay-example budget. These are local measurements. Router features '
           'are not replay examples; the horizontal axes do not imply equal storage or training cost. '
           'Y-axis ranges are local to each panel. VQAv2 uses native VQA score and NExT-QA uses WUPS. '
           'Each point is one run, not a mean over seeds.' + (' ' + ' '.join(coverage) if coverage else ''))


if __name__ == '__main__':
    main()
