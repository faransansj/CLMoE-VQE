#!/usr/bin/env python3
"""Plot authenticated ten-stage SCoT transfer scores without imputing future-task cells."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np


STYLES = {'public':('#0072B2','o','-'), 'paper':('#D55E00','s','--')}


def styling():
    plt.rcParams.update({'font.family':'serif','font.serif':['DejaVu Serif'],
        'font.size':8,'axes.titlesize':9,'axes.labelsize':8,'legend.fontsize':7,
        'legend.frameon':False,'axes.spines.top':False,'axes.spines.right':False,
        'lines.linewidth':1.4,'lines.markersize':3,'savefig.dpi':300,
        'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none'})


def save(figure, output, name):
    for extension in ('pdf','png'):
        figure.savefig(output/(name+'.'+extension),dpi=300)
    plt.close(figure)


def plot_matrix(report, output):
    figure, axes = plt.subplots(1,2,figsize=(6.75,3.5),layout='constrained')
    cmap = LinearSegmentedColormap.from_list('okabe_ito_blue',['#ffffff','#56B4E9','#0072B2'])
    for axis,(variant,result) in zip(axes,report['variants'].items()):
        tasks = result['tasks']
        stages = list(result['matrix'])
        values = np.array([[result['matrix'][stage][task] for task in tasks] for stage in stages])
        values = np.column_stack((values,values.mean(axis=1)))
        image = axis.pcolormesh(np.arange(len(tasks)+2)-0.5,np.arange(len(stages)+1)-0.5,values,
                               vmin=0,vmax=100,cmap=cmap,shading='flat',rasterized=False,
                               edgecolors='white',linewidth=0.2)
        axis.set_xlim(-0.5,len(tasks)+0.5)
        axis.set_ylim(len(stages)-0.5,-0.5)
        for row in range(len(stages)):
            for column in range(len(tasks)+1):
                score = values[row,column]
                axis.text(column,row,f'{score:.1f}',ha='center',va='center',fontsize=4.6,
                          color='white' if score >= 75 else 'black')
        axis.axvline(len(tasks)-0.5,color='#333333',linewidth=0.6)
        axis.set_xticks(range(len(tasks)+1),[str(index+1) for index in range(len(tasks))]+['Avg'])
        axis.set_yticks(range(len(stages)),[str(tasks.index(stage)+1) for stage in stages])
        axis.tick_params(length=0,labelsize=6)
        axis.set_title(variant.capitalize()+' helper')
        axis.set_xlabel('Evaluation task (native order)')
        axis.set_ylabel('Training stage')
        axis.grid(False)
    colorbar = figure.colorbar(image,ax=axes,shrink=0.8,pad=0.025)
    colorbar.set_label('Native VQA score (%)')
    save(figure,output,'fig_scot_transfer')


def plot_curves(report, output):
    figure, axes = plt.subplots(2,2,figsize=(6.75,4.5),layout='constrained')
    panels = [('seen_task_AP','Seen-task AP (%)'),('all_task_AP','All-task AP (%)'),
              ('AF','Forgetting (percentage points)'),('BWT','Backward transfer (percentage points)')]
    for axis,(metric,label) in zip(axes.flat,panels):
        for variant,result in report['variants'].items():
            rows = result['learning_curve']
            color,marker,linestyle = STYLES[variant]
            values = [np.nan if row[metric] is None else row[metric] for row in rows]
            axis.plot([row['stage_number'] for row in rows],values,label=variant.capitalize(),
                      color=color,marker=marker,linestyle=linestyle)
        axis.set_xlabel('Training stage')
        axis.set_ylabel(label)
        axis.set_xticks(range(1,11))
        axis.set_xlim(0.7,10.3)
        axis.grid(True,alpha=0.15)
        if metric.endswith('AP'):
            axis.set_ylim(0,100)
        else:
            axis.axhline(0,color='#777777',linewidth=0.6,zorder=0)
        axis.legend(loc='best')
    save(figure,output,'fig_scot_learning')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    raw=args.input.read_bytes()
    report=json.loads(raw)
    if not (report.get('ok') is True and report.get('complete_ten_stages_per_variant') is True
            and report.get('stage_proof_only') is False and set(report['variants']) == set(STYLES)):
        raise ValueError('Figures require the successful full ten-stage paired analysis, not a smoke gate')
    for result in report['variants'].values():
        tasks=result['tasks']
        if len(tasks)!=10 or list(result['matrix'])!=tasks or result['score_count']!=100:
            raise ValueError('Full transfer matrix must contain exactly ten ordered stages and 100 scores')
        for row in result['matrix'].values():
            if set(row)!=set(tasks) or not all(np.isfinite(value) for value in row.values()):
                raise ValueError('Missing or nonfinite transfer scores; imputation is forbidden')
    args.output.mkdir(parents=True,exist_ok=False)
    styling()
    plot_matrix(report,args.output)
    plot_curves(report,args.output)
    manifest={'input':str(args.input.resolve()),'input_sha256':hashlib.sha256(raw).hexdigest(),
              'generator_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'condition':report['condition'],'original_paper_reproduction':False,
              'uncertainty':'Native single seed; no confidence bands or significance claims',
              'task_order':{variant:result['tasks'] for variant,result in report['variants'].items()},
              'font':'Embedded DejaVu Serif TrueType; no venue-specific LaTeX font match asserted',
              'prediction_usefulness':{variant:{stage:entry['prediction_usefulness'] for stage,entry in result['evidence'].items()}
                                       for variant,result in report['variants'].items()},
              'files':{path.name:hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(args.output.iterdir())}}
    (args.output/'provenance.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps({'output':str(args.output),'files':list(manifest['files'])}))


if __name__=='__main__':
    main()
