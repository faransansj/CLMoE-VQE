"""Verify a returned stream against workstation archives without executing remote model code.

Apply only a read-path translation to the immutable submitted collector. Its emitted
proof retains the physical cluster path, so an independently generated strict pair
must match the server's JSON bytes before either is promoted as dual-source proof.
"""
import argparse
import importlib.util
from pathlib import Path
import sys


REMOTE = Path('/scratch2/faransansj')
STUDY = REMOTE/'ours-factorial-20261123/a'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run'); p.add_argument('attempt'); p.add_argument('--archive-root',type=Path,required=True)
    opts = p.parse_args(); repo = Path(__file__).resolve().parents[4]
    sources = opts.archive_root.resolve(strict=True); archive = sources/'factorial-20261123/a'
    pkg = Path(__file__).resolve().parent
    # Import only the certified, torch-independent metrics module; importing
    # the package initializer also imports GPU LoRA code and is unnecessary.
    metric_path = repo/'ours_core/metrics.py'
    metric_spec = importlib.util.spec_from_file_location('ours_core.metrics',metric_path)
    metrics = importlib.util.module_from_spec(metric_spec); metric_spec.loader.exec_module(metrics)
    sys.modules[metric_spec.name] = metrics
    spec = importlib.util.spec_from_file_location('factorial_a_submitted_collector', pkg/'collect.py')
    agent = importlib.util.module_from_spec(spec); spec.loader.exec_module(agent)
    original_read,original_sha,original_publish = agent.read,agent.sha,agent.publish
    def site(path):
        path = Path(path)
        if path.is_relative_to(STUDY):
            return archive/path.relative_to(STUDY)
        for remote,local in [('ours-campaign-20261112/a','ours-campaign'),('ours-improvements-20261120/a','improvements-20261120/a')]:
            if path.parent == REMOTE/remote and path.name.startswith('summary-'):
                return sources/local/path.name
        raise ValueError('Read outside pinned evidence roots: '+str(path))
    for init in ['cold','warm']:
        b = original_read(archive/'attempts'/opts.attempt/opts.run/init/'bank.json')
        if b['python'] != '.'.join(map(str,sys.version_info[:3])) or b['source_files_sha256']['ours_core/metrics.py'] != original_sha(metric_path):
            raise ValueError('Use the identical metric source and Python version, including legacy sum semantics')
        if b['implementation_sha256']['collect.py'] != original_sha(pkg/'collect.py'):
            raise ValueError('Collector differs from the snapshot authenticated during inference')
    dest = archive/'workstation-pairs'; dest.mkdir(exist_ok=True)
    def publish(path, obj):
        plan = original_read(archive/'population.json')['runs'][opts.run]
        if plan['profile'] != obj['profile']:
            raise ValueError('Profile differs from archived test population')
        for cell in obj['cells'].values():
            if len(cell['routing_by_stage']) != len(plan['stages']):
                raise ValueError('Unexpected number of native stages')
            for row,expected in zip(cell['routing_by_stage'],plan['stages']):
                if {s:c['n'] for s,c in row.items()} != expected['question_counts']:
                    raise ValueError('Measured stage denominators differ from released question IDs')
            if {s:m['n_tasks'] for s,m in cell['metrics'].items()} != plan['final_native_task_denominators']:
                raise ValueError('Native task-macro denominators differ')
        output = dest/path.name; original_publish(output,obj)
        remote_mirror = site(path)
        if remote_mirror.is_file():
            if original_sha(output) != original_sha(remote_mirror):
                raise ValueError('Remote and independently collected pair differ')
            print('A_MIRROR_IDENTICAL',opts.run,original_sha(output))
    agent.read = lambda path:original_read(site(path))
    agent.sha = lambda path:original_sha(site(path))
    agent.publish = publish
    agent.pair(STUDY,opts.attempt,opts.run)


if __name__ == '__main__':
    main()
