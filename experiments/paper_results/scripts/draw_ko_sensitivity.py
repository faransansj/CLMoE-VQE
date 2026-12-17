"""Regenerate the Korean paper's budget-sensitivity curves (standard streams).

From the repository root: python3 experiments/paper_results/scripts/draw_ko_sensitivity.py
The original Figure 2 CSV and supplementary Table S4 cover the positive budgets.
The separate SCoT Table 6A control, collected/2697517_23.json, supplies x=0:
scot_ablation.py sets memory=False and m_size=0 for replay-off, preserving the
full SCoT merge (unlike magmax-replay-off). AF is the native Forget statistic.
"""
import csv
import json
from pathlib import Path
from xml.etree import ElementTree as ET

PAPER = Path(__file__).resolve().parents[1]
INPUT = PAPER / 'results/figure2_memory_sensitivity.csv'
ZERO = Path('artifacts/yonsei-dc1/scot-remaining/watchdog/collected/2697517_23.json')
OUTPUT = PAPER / 'reports/figures/fig4-sensitivity.svg'
INK, MUTED, ACCENT = '#292929', '#595959', '#1d465c'
ROUTER, REPLAY = 'router_features_per_task', 'replay_examples'
PANELS = (
    ('(a) VQAv2', 'vqav2', ROUTER, (100, 200, 300, 400, 500), (38, 48), (0, .8)),
    ('(b) NExT-QA', 'nextqa', ROUTER, (12, 25, 37, 50, 62), (18, 36), (0, .8)),
    ('(c) VQAv2', 'vqav2', REPLAY, (0, 1000, 2000, 3000, 4000, 5000), (44, 48), (0, 1.6)),
)
LABELS = {'cold': 'Cold top-1', 'warm': 'Warm top-1', 'scot_public': 'SCoT public',
          'scot_paper': 'SCoT paper'}


def observations():
    with INPUT.open(encoding='utf-8', newline='') as src:
        cells = {}
        for row in csv.DictReader(src):
            key = (row['dataset'], row['unit'], row['role'], row['metric'], int(row['budget']))
            if key in cells:
                raise ValueError(f'Duplicate observation: {key}')
            cells[key] = (row['value'], row['source'], row['field'])
    doc = json.loads((PAPER.parents[1] / ZERO).read_text(encoding='utf-8'))
    if not (doc['ok'] and not doc['errors'] and doc['full_protocol_claim'] and
            (doc['experiment'], doc['protocol'], doc['scope']) == ('replay-off', 'vqav2-standard', 'full')):
        raise ValueError('Expected the full VQAv2 standard SCoT replay-off control')
    for variant in ('public', 'paper'):
        data = doc['variants'][variant]
        run, = data['runs']
        if run['fold'] is not None or not run['reload_score_agreement']:
            raise ValueError(f'Uncertified zero-replay run: {variant}')
        for metric, field in [('AP', 'AP'), ('Forget', 'AF')]:
            value = data['fold_mean_metrics']['all'][field]
            if value != run['native_checks'][metric]['all']:
                raise ValueError(f'Zero-replay native metric mismatch: {variant}/{metric}')
            cells['vqav2', REPLAY, 'scot_' + variant, metric, 0] = (
                str(value), str(ZERO), f'/variants/{variant}/fold_mean_metrics/all/{field}')
    return cells


def element(parent, tag, **attrs):
    return ET.SubElement(parent, tag, {k.replace('_', '-'): str(v) for k, v in attrs.items()})


def text(parent, x, y, label, **attrs):
    element(parent, 'text', x=x, y=y, **attrs).text = label


def line(parent, x1, y1, x2, y2, color):
    element(parent, 'line', x1=x1, y1=y1, x2=x2, y2=y2, stroke=color)


def mark(parent, role, x, y, **attrs):
    # The large open diamond remains visible around a nearby solid triangle;
    # the two observations keep their original coordinates even when they overlap.
    if role == 'cold':
        return element(parent, 'circle', cx=f'{x:.4f}', cy=f'{y:.4f}', r=3.3,
                       fill='white', stroke=INK, stroke_width=1.6, **attrs)
    if role == 'warm':
        return element(parent, 'rect', x=f'{x-3.2:.4f}', y=f'{y-3.2:.4f}',
                       width=6.4, height=6.4, fill=ACCENT, **attrs)
    if role == 'scot_public':
        points = ((x, y-4.4), (x+3.8, y+2.2), (x-3.8, y+2.2))
        style = {'fill': INK}
    else:
        points = ((x, y-5), (x+5, y), (x, y+5), (x-5, y))
        style = {'fill': 'none', 'stroke': ACCENT, 'stroke_width': 1.45}
    return element(parent, 'polygon', points=' '.join(f'{a:.4f},{b:.4f}' for a, b in points),
                   **style, **attrs)


def panel(svg, col, spec, cells):
    heading, dataset, unit, budgets, ap_range, forget_range = spec
    off = 152 * col
    left, right = off + 32, off + 144
    group = element(svg, 'g', data_dataset=dataset, data_unit=unit)
    text(group, off + 76, 16, heading, font_weight='bold', font_size=15.5)
    roles = ('cold', 'warm') if unit == ROUTER else ('scot_public', 'scot_paper')
    native = 'WUPS' if dataset == 'nextqa' else 'VQA'

    def xcoord(budget):
        return left + 6 + (right-left-12) * (budget-budgets[0]) / (budgets[-1]-budgets[0])

    for metric, title, top, (low, high) in [('AP', 'AP ↑', 48, ap_range),
                                           ('Forget', 'Forgetting ↓', 152, forget_range)]:
        bottom = top + 64
        plot = element(group, 'g', data_metric=metric)
        text(plot, off + 76, top - 12, f'{title} · {native}', font_size=14)
        for fraction in (0, .5, 1):
            y = bottom - 64 * fraction
            line(plot, left, y, right, y, '#d9d9d7' if fraction else MUTED)
            tick = low + (high-low) * fraction
            text(plot, left-5, y+4, f'{tick:g}', text_anchor='end', fill=MUTED)
        line(plot, left, top, left, bottom, MUTED)
        for budget in budgets:
            x = xcoord(budget)
            line(plot, x, bottom, x, bottom+3, MUTED)
            if metric == 'Forget':
                label = f'{budget//1000}k' if unit == REPLAY and budget else str(budget)
                endpoint = budget in (budgets[0], budgets[-1])
                text(plot, x, bottom+20, label, fill=INK if endpoint else MUTED,
                     font_weight='bold' if endpoint else 'normal')
        guides = element(plot, 'g', fill='none', stroke_width=1.2, stroke_opacity=.55)
        for role in roles:
            points = []
            for budget in budgets:
                value, source, field = cells.pop((dataset, unit, role, metric, budget))
                if not low <= float(value) <= high:
                    raise ValueError(f'{heading}: {value} outside {metric} axis {low}–{high}')
                y = bottom - 64 * (float(value)-low) / (high-low)
                x = xcoord(budget)
                if budget > 0:
                    points.append(f'{x:.4f},{y:.4f}')
                marker = mark(plot, role, x, y, data_series=role, data_budget=budget,
                              data_value=value, data_source=source, data_field=field)
                element(marker, 'title').text = f'{heading}, {LABELS[role]}, {budget}: {title} {float(value):.3f}'
            element(guides, 'polyline', points=' '.join(points), data_guide=role,
                    stroke=INK if role in ('cold', 'scot_public') else ACCENT)
    text(group, off + 80, 256, 'Features per task' if unit == ROUTER else 'Total replay items', font_size=15)


def main():
    slug = 'fig4-sensitivity'
    svg = ET.Element('svg', {'xmlns': 'http://www.w3.org/2000/svg', 'width': '456', 'height': '338',
                             'viewBox': '0 0 456 338', 'role': 'img', 'xml:lang': 'en',
                             'aria-labelledby': f'{slug}-title {slug}-desc',
                             'font-family': "'Liberation Serif', serif",
                             'font-size': '14', 'fill': INK, 'text-anchor': 'middle'})
    element(svg, 'title', id=slug+'-title').text = 'Standard AP and forgetting by router cache or replay budget'
    element(svg, 'desc', id=slug+'-desc').text = (
        'Panels a and b vary the per-task cache prefix of a top-1 router on VQAv2 and NExT-QA. '
        'Each initialization reuses its fixed expert bank; the points are not independent training runs. '
        'Panel c shows the public and paper-formula SCoT variants, trained separately at each total replay budget '
        'on VQAv2; zero is a separate replay-off control. Router features are not replay items. '
        'VQAv2 uses the VQA soft score; NExT-QA uses WUPS. Axes have local limits. Each dataset uses one seed; '
        'markers show observed results, not uncertainty. Straight segments connect positive budgets within '
        'each series only as a visual guide; the zero-budget control is unconnected.')
    element(svg, 'rect', x=0, y=0, width=456, height=338, fill='white')
    text(svg, 152, 15, 'Fixed-bank cache prefixes', font_size=16, font_weight='bold')
    text(svg, 380, 15, 'Retrain per budget', font_size=16, font_weight='bold')
    line(svg, 4, 21, 300, 21, MUTED)
    line(svg, 308, 21, 452, 21, MUTED)
    panels = element(svg, 'g', transform='translate(0 26)')
    cells = observations()
    for col, spec in enumerate(PANELS):
        panel(panels, col, spec, cells)
    if cells:
        raise ValueError(f'Observations left unplotted: {list(cells)}')
    for x, left, right, roles in [(88, 4, 300, ('cold', 'warm')),
                                 (330, 308, 452, ('scot_public', 'scot_paper'))]:
        line(svg, left, 291, right, 291, '#b8b8b8')
        for y, role in zip((305, 325), roles):
            mark(svg, role, x, y)
            text(svg, x+12, y+5, LABELS[role], text_anchor='start', font_size=15)
    ET.indent(svg, space='  ')
    ET.ElementTree(svg).write(OUTPUT, encoding='utf-8', xml_declaration=True)


if __name__ == '__main__':
    main()
