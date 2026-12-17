"""Typeset the verified main exhibits and appendix into a single PDF."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

P=Path(__file__).resolve().parents[1]
MAIN_TABLES = ('table1_main_performance', 'table2_composition_groups',
               'table3_ablation', 'table4_efficiency')
SUPP_TABLES = (
    'supp_table1_taskwise', 'supp_table2_native_composition', 'supp_table3_routing',
    'supp_table4_router_memory', 'supp_table5_task_order', 'supp_table6_external_backbones',
    'supp_table7_scratch_pilots', 'supp_table8_qualitative',
)
MAIN_FIGURES = ('figure1_performance_heatmap', 'figure2_memory_sensitivity', 'figure3_sensitivity')
SUPP_FIGURES = ('supp_figure1_accuracy_curve', 'supp_figure2_performance_heatmap_nextqa')


def add_figures(parts, root, stems):
    for stem in stems:
        image = root/(stem+'.pdf')
        shutil.copyfile(P/'figures'/image.name, image)
        text = (P/'figures'/(stem+'.txt')).read_text().strip()
        text = re.sub(r'^(?:Supplementary )?Figure \d+[.:]\s*', '', text)
        caption = text.translate(str.maketrans({
            '%':r'\%', '&':r'\&', '_':r'\_', '#':r'\#', 'λ':r'$\lambda$', 'τ':r'$\tau$',
            'Δ':r'$\Delta$', '∞':r'$\infty$', '×':r'$\times$', '↑':r'$\uparrow$', '↓':r'$\downarrow$',
            '$':r'\$', '{':r'\{', '}':r'\}', '\\':r'\textbackslash{}',
        }))
        parts.extend([r'\begin{figure}[p]\centering',
                      r'\includegraphics[width=\linewidth,height=.66\textheight,keepaspectratio]{'+image.name+r'}',
                      r'\caption{'+caption+'}', r'\end{figure}\clearpage'])


def main():
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--tectonic',default='tectonic');args=parser.parse_args()
    snap = datetime.fromisoformat(json.loads((P/'configs/campaign_status.json').read_bytes())['observed_at'])
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    name = 'paper-exhibits-' + stamp
    dest = P/'reports/snapshots'
    dest.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as d:
        root=Path(d); tex=root/(name+'.tex')
        parts = [
            r'\documentclass[10pt]{article}\usepackage[a4paper,margin=1.2cm]{geometry}\usepackage{amsmath,amssymb,booktabs,longtable,graphicx}\setlength{\LTcapwidth}{.92\linewidth}\begin{document}',
            r'\section*{Continual VQA: measured systems and published references}',
            f'Baseline certification observed: {snap.isoformat()}. Incomplete runs are not scores.',
        ]
        for stem in MAIN_TABLES:
            parts.extend([(P/'tables'/(stem+'.tex')).read_text(), r'\clearpage'])
        add_figures(parts, root, MAIN_FIGURES)
        parts.extend([r'\section*{Supplementary material}',
                      r'\setcounter{table}{0}\renewcommand{\tablename}{Supplementary Table}',
                      r'\setcounter{figure}{0}\renewcommand{\figurename}{Supplementary Figure}'])
        for stem in SUPP_TABLES:
            parts.extend([(P/'tables'/(stem+'.tex')).read_text(), r'\clearpage'])
        add_figures(parts, root, SUPP_FIGURES)
        parts.append(r'\end{document}');tex.write_text('\n'.join(parts))
        subprocess.run([args.tectonic,'--keep-logs','--outdir',d,str(tex)],check=True,cwd=d)
        shutil.copyfile(root/(name+'.log'),P/'logs'/(name+'-typeset.log'))
        shutil.copyfile(root/(name+'.pdf'),dest/(name+'.pdf'))
        print(dest/(name+'.pdf'))


if __name__=='__main__': main()
