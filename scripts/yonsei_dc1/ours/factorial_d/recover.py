"""Copy only owned run evidence over SSH. Checkpoints remain at their SHA-identified cluster paths."""
import argparse
import json
import re
import subprocess
from pathlib import Path

REMOTE='/scratch2/faransansj/ours-factorial-20261123/d'

def run(args,**kw): return subprocess.run(args,check=True,**kw)

def copy(src,dest,extra=()):
    dest.mkdir(parents=True,exist_ok=True)
    run(['rsync','-rlt','--ignore-existing','-e','ssh -o BatchMode=yes',*extra,'Yonsei-DC2:'+REMOTE+'/'+src,str(dest)+'/'])

def recover(root,rid,tj,ej,failed=False):
    if not re.fullmatch(r'D-OURS-(?:A20|V5)-s199[3-7]',rid) or not tj.isdecimal() or (ej and not ej.isdecimal()): raise ValueError('Invalid receipt')
    copy(f'logs/train-{tj}.*',root/'logs'); copy(f'runs/{tj}/',root/'runs'/tj,('--exclude','*.pth'))
    if ej:
        copy(f'logs/eval-{ej}.*',root/'logs'); copy(f'eval/{ej}/',root/'eval'/ej)
        if not failed: copy(f'pairs/{rid}.json',root/'pairs')

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('root',type=Path); p.add_argument('rid'); p.add_argument('train_job'); p.add_argument('eval_job',nargs='?'); p.add_argument('--failed',action='store_true'); a=p.parse_args(); recover(a.root,a.rid,a.train_job,a.eval_job,a.failed)
