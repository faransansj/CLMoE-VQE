"""Booktabs tables in Markdown; rank unrounded values within comparable groups only."""
from math import isfinite


def grouped_table(caption, headers, groups, digits, lower=()):
    print('```latex\n\\begin{table*}[t]\n\\centering')
    print(r'\caption{' + caption + '}')
    print(r'\begin{tabular}{l' + 'r' * len(digits) + '}\n' + r'\toprule')
    print(' & '.join(headers) + r' \\ \midrule')
    for i, rows in enumerate(groups):
        columns = list(zip(*(values for _, values in rows), strict=True))
        if len(columns) != len(digits) or not all(isfinite(v) for col in columns for v in col):
            raise ValueError('incomplete or nonfinite table cells')
        best = [(min if j in lower else max)(col) for j, col in enumerate(columns)]
        if i:
            print(r'\midrule')
        for label, values in rows:
            cells = [f'{v:.{p}f}' for v, p in zip(values, digits, strict=True)]
            print(' & '.join([label, *(r'\textbf{' + cell + '}' if v == b else cell
                                       for cell, v, b in zip(cells, values, best, strict=True))]) + r' \\')
    print('\\bottomrule\n\\end{tabular}\n\\end{table*}\n```\n')


def table(caption, headers, rows, digits):
    grouped_table(caption, headers, [rows], digits)
