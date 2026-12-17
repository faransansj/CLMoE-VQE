"""Regenerate the Korean paper's VQAv2 heatmap (no experiment dependencies).

From the repository root: python3 experiments/paper_results/scripts/draw_ko_heatmap.py
The source exhibit CSV retains unrounded test scores and seen-task means.
"""
import csv
from pathlib import Path
from xml.etree import ElementTree as ET

PAPER = Path(__file__).resolve().parents[1]
INPUT = PAPER / 'results' / 'figure1_performance_heatmap.csv'
OUTPUT = PAPER / 'reports' / 'figures' / 'fig3-heatmap.svg'
TASKS = {
    'q_recognition': 'Recognition', 'q_location': 'Location', 'q_judge': 'Judgment',
    'q_commonsense': 'Common sense', 'q_count': 'Count', 'q_action': 'Action',
    'q_color': 'Color', 'q_type': 'Type', 'q_subcategory': 'Subcategory', 'q_causal': 'Causal',
}
INK, MUTED, ACCENT, FUTURE = '#292929', '#595959', '#1d465c', '#e5e5e5'
ROW_HEIGHT = 18


def element(parent, tag, **attrs):
    return ET.SubElement(parent, tag, {k.replace('_', '-'): str(v) for k, v in attrs.items()})


def text(parent, x, y, label, **attrs):
    element(parent, 'text', x=x, y=y, **attrs).text = label


def rect(parent, x, y, width, height, **attrs):
    return element(parent, 'rect', x=x, y=y, width=width, height=height, **attrs)


def colors(value):
    """Composite 5–70% ink over paper; use the house ink wherever it clears AA."""
    gray = round(255 - (255 - 41) * (.05 + .65 * value / 100))
    background = f'#{gray:02x}{gray:02x}{gray:02x}'
    return background, INK if gray >= 147 else ('#000000' if gray >= 118 else '#ffffff')


def diagonal(parent, x, y, width):
    # Light keyline keeps the acquisition frame visible on the darker scores.
    for inset, color in [(1, '#ffffff'), (2, INK)]:
        rect(parent, x + inset, y + inset, width - 2 * inset, ROW_HEIGHT - 2 * inset,
             fill='none', stroke=color, stroke_width=1)


def panel(svg, role, heading, top, cells):
    group = element(svg, 'g', data_method=role)
    text(group, 4, top - 85, heading, text_anchor='start', font_weight='bold', font_size=17,
         fill=ACCENT if role == 'cal' else INK)
    text(group, 4, top - 6, 'Stage', text_anchor='start', font_size=14)
    for i in range(10):
        text(group, 24, top + i * ROW_HEIGHT + 14, str(i + 1), text_anchor='end')

    x = 32
    for j, (task, label) in enumerate([*TASKS.items(), ('Avg', 'Avg')]):
        average = task == 'Avg'
        if average:
            x += 4
        width = 38
        cx = x + width / 2
        if average:
            text(group, cx, top - 6, label, font_weight='bold')
        else:
            text(group, 0, 0, label, text_anchor='start',
                 transform=f'translate({cx} {top - 6}) rotate(-45)')
        for i, learned in enumerate(TASKS):
            y = top + i * ROW_HEIGHT
            row = cells[role, i + 1, j + 1]
            if (row['learned_task'], row['test_task']) != (learned, task):
                raise ValueError(f'Unexpected task order at {(role, i + 1, j + 1)}')
            attrs = dict(data_row=i + 1, data_col=task, stroke='#ffffff', stroke_width=.7)
            if not average and j > i:
                if row['triangle'] != 'future_not_shown' or row['plotted_score']:
                    raise ValueError(f'Unexpected future score: {row}')
                rect(group, x, y, width, ROW_HEIGHT, fill=FUTURE, **attrs)
                continue
            value = float(row['plotted_score'])
            if not 0 <= value <= 100:
                raise ValueError(f'Score outside VQA range: {row}')
            background, foreground = colors(value)
            rect(group, x, y, width, ROW_HEIGHT, fill=background, data_value=row['plotted_score'], **attrs)
            if j == i:
                diagonal(group, x, y, width)
            text(group, cx, y + 14, f'{value:.1f}', fill=foreground, font_size=15,
                 font_weight='bold' if average else 'normal')
        x += width


def legend(svg):
    element(svg, 'line', x1=4, x2=452, y1=579, y2=579, stroke='#b8b8b8')
    text(svg, 4, 599, 'VQA score', text_anchor='start')
    for j, value in enumerate(range(0, 101, 25)):
        x = 74 + j * 30
        background, foreground = colors(value)
        rect(svg, x, 585, 30, 18, fill=background, stroke='#ffffff', stroke_width=.7)
        text(svg, x + 15, 599, str(value), fill=foreground)
    rect(svg, 236, 585, 22, 18, fill=colors(50)[0])
    diagonal(svg, 236, 585, 22)
    text(svg, 263, 599, 'Acquisition', text_anchor='start')
    rect(svg, 344, 585, 22, 18, fill=FUTURE)
    text(svg, 371, 599, 'Not yet seen', text_anchor='start')


def main():
    with INPUT.open(encoding='utf-8', newline='') as source:
        cells = {(r['role'], int(r['stage']), int(r['test_task_index'])): r
                 for r in csv.DictReader(source) if r['role'] in ('er', 'cal')}
    svg = ET.Element('svg', {
        'xmlns': 'http://www.w3.org/2000/svg', 'width': '228pt', 'height': '304pt',
        'viewBox': '0 0 456 608', 'role': 'img', 'xml:lang': 'en',
        'aria-labelledby': 'fig3-heatmap-title fig3-heatmap-desc',
        'font-family': "'Liberation Serif', serif", 'font-size': '15',
        'text-anchor': 'middle', 'fill': INK,
    })
    element(svg, 'title', id='fig3-heatmap-title').text = 'VQAv2 standard test scores by training stage'
    element(svg, 'desc', id='fig3-heatmap-desc').text = (
        'Rows are training stages, columns are test question types, and Avg is the unweighted mean over types learned so far. '
        'Both panels use the same 0–100 VQA scale. Outlines mark acquisition; blank gray cells are unavailable, not zero. '
        'Experience replay (ER) uses stage-local evaluations. Warm Q/V uses the calibration rule chosen on final-stage '
        'validation data and applied retrospectively to earlier stages.'
    )
    rect(svg, 0, 0, 456, 608, fill='#ffffff')
    panel(svg, 'er', '(a) Experience replay (ER)', 104, cells)
    panel(svg, 'cal', '(b) Warm Q/V: retrospective calibration', 390, cells)
    legend(svg)
    ET.indent(svg)
    OUTPUT.write_text(ET.tostring(svg, encoding='unicode') + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
