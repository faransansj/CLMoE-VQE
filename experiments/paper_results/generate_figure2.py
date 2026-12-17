"""Main and supplementary stage-by-task heatmaps for the two standard streams."""
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle

from figure_common import NAMES, finish, plt, selected_streams, write_csv

EXHIBITS = {'vqav2': ('figure1_performance_heatmap', 'Figure 1'),
            'nextqa': ('supp_figure2_performance_heatmap_nextqa', 'Supplementary Figure 2')}
PANELS = {'vanilla': 'Vanilla', 'er': 'ER', 'scot_public': 'SCoT (public)',
          'cal': 'Ours: warm calibrated top-2'}
FIELDS = ('dataset', 'method', 'role', 'seed', 'split', 'subset', 'timing', 'source',
          'source_sha256', 'field', 'stage', 'learned_task', 'test_task_index',
          'test_task', 'triangle', 'plotted_score', 'source_score')
SHORT = {'recognition': 'Recog.', 'location': 'Loc.', 'judge': 'Judge', 'commonsense': 'Cmn.',
         'count': 'Count', 'action': 'Act.', 'color': 'Color', 'type': 'Type',
         'subcategory': 'Subcat.', 'causal': 'Causal'}


def panel(ax, stream, cmap, norm, rows):
    tasks = stream.tasks
    n = len(tasks)
    matrix = np.full((n, n + 1), np.nan)
    for i, learned in enumerate(tasks):
        stage = dict(**stream.provenance(), stage=i+1, learned_task=learned)
        for j, evaluated in enumerate(tasks):
            raw = stream.matrix[learned].get(evaluated)
            seen = j <= i
            if seen:
                matrix[i, j] = raw
            rows.append(dict(**stage, test_task_index=j+1, test_task=evaluated,
                             triangle='learned' if seen else 'future_not_shown',
                             plotted_score=raw if seen else '', source_score=raw if raw is not None else ''))
        matrix[i, n] = stream.stage_ap(i+1)
        rows.append(dict(**stage, test_task_index=n+1, test_task='Avg', triangle='stage_average',
                         plotted_score=matrix[i, n], source_score=''))

    ax.pcolormesh(np.arange(n+2), np.arange(n+1), matrix, cmap=cmap, norm=norm,
                  shading='flat', edgecolors='white', linewidths=.3)
    for i in range(n):
        ax.add_patch(Rectangle((i+.025, i+.025), .95, .95, fill=False, lw=.85, edgecolor='#101820'))
        for j in [*range(i+1), n]:
            v = matrix[i, j]
            rgb = np.array(cmap(norm(v))[:3])
            linear = np.where(rgb <= .04045, rgb/12.92, ((rgb+.055)/1.055)**2.4)
            luminance = np.dot(linear, [.2126, .7152, .0722])
            ax.text(j+.5, i+.5, f'{v:.1f}', ha='center', va='center', fontsize=6.3,
                    fontweight='bold' if j == n else 'normal',
                    color='white' if luminance < .179 else '#090a0b')
    ax.axvline(n, color='#35434d', lw=1.2)
    ax.set_xlim(0, n+1)
    ax.set_ylim(n, 0)
    ax.set_aspect('equal')
    ax.set_yticks(np.arange(n)+.5, range(1, n+1))
    labels = [SHORT.get(task.removeprefix('q_'), task) for task in tasks] + ['Avg']
    angle = 45 if stream.dataset == 'vqav2' else 0
    ax.set_xticks(np.arange(n+1)+.5, labels, rotation=angle, ha='right' if angle else 'center')
    ax.tick_params(length=0, pad=2, labelsize=6.7)
    ax.get_xticklabels()[-1].set_fontweight('bold')
    for spine in ax.spines.values():
        spine.set_visible(False)


def heatmap(dataset, stem, number):
    streams = {s.role: s for s in selected_streams(dataset, allow_missing_warm=True)}
    name = NAMES[dataset]
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 7.2 if dataset == 'vqav2' else 6.75),
                             layout='constrained')
    cmap = plt.get_cmap('cividis').copy()
    cmap.set_bad('#e9eced')
    norm = Normalize(0, 100)
    rows = []
    for idx, (ax, (role, label)) in enumerate(zip(axes.flat, PANELS.items())):
        ax.set_title(f"({chr(97+idx)})  {label}", loc='left', fontweight='bold')
        if role not in streams:
            ax.axis('off')
            ax.text(.5, .5, 'not certified yet', transform=ax.transAxes, ha='center',
                    va='center', color='#53616c')
            continue
        panel(ax, streams[role], cmap, norm, rows)
        if idx % 2 == 0:
            ax.set_ylabel('Learning stage')
    score = 'VQA score' if dataset == 'vqav2' else 'WUPS'
    colorbar = fig.colorbar(ScalarMappable(norm, cmap), ax=axes, orientation='horizontal',
                            shrink=.50, aspect=38, pad=.03, ticks=range(0, 101, 20))
    colorbar.set_label(f'{name} test {score} (points)', labelpad=2)
    colorbar.outline.set_visible(False)
    write_csv(stem, rows, FIELDS)
    absent = [label for role, label in PANELS.items() if role not in streams]
    finish(fig, stem, f'{number}. {name} standard-stream test scores, by learning stage (row) and '
           'evaluation task (column). Outlined cells show acquisition. Avg is the unweighted mean of '
           'the tasks learned through that row, not the average of all future and past tasks. Gray '
           'cells are future tasks, not zeros. All panels use the same 0–100 scale; labels are rounded '
           'to one decimal, while the CSV retains full precision. SCoT uses the local public-code '
           'merge variant, not a published score. The warm calibrated rule was selected on final-stage '
           'validation and replayed at every checkpoint: earlier rows are retrospective, not online '
           'validation choices. All available panels share one task order and seed.'
           + (' Not certified yet: ' + ', '.join(absent) + '.' if absent else ''))


def main():
    for dataset, (stem, number) in EXHIBITS.items():
        heatmap(dataset, stem, number)


if __name__ == '__main__':
    main()
