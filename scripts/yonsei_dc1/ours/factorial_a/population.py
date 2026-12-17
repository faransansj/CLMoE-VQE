"""Count the prespecified test exposure from archived native question IDs, not observed outcomes."""
import gzip
import hashlib
import json
from pathlib import Path
import sys


def plan(archive):
    warm = archive/'improvements-20261120/a'; new = archive/'factorial-20261123/a'
    pins = json.loads((new/'source-pins.json').read_text())
    ready = {}
    for dataset in ('vqav2','nextqa'):
        b = gzip.decompress((warm/f'readiness-{dataset}.json.gz').read_bytes())
        ready[dataset] = hashlib.sha256(b).hexdigest(),json.loads(b)
    runs = {}
    for name,sources in pins.items():
        b = (warm/Path(sources['warm']['path']).name).read_bytes()
        assert hashlib.sha256(b).hexdigest() == sources['warm']['sha256']
        cert = json.loads(b); src, = cert['runs']; c = src['profile']; rh,r = ready[c['dataset']]
        assert c['tasks'] == r['tasks'] and rh == cert['pairing']['readiness_sha256']
        curve = []; n = {}; macro = {}
        for i,t in enumerate(c['tasks']):
            row = r['selection']['test'][t]; total = row['all']['count']
            assert total == len(row['all']['ids']) and total == sum(x['count'] for x in row['groups'].values())
            n['all'] = n.get('all',0)+total; macro['all'] = i+1
            if c['has_composition']:
                novel = row['groups'][c['fold']]['count'] if i else 0
                n['novel'] = n.get('novel',0)+novel
                n['seen'] = n.get('seen',0)+(total-novel if i else 0)
                macro.update(novel=i,seen=i)
            curve.append({'stage':i,'task':t,'question_counts':n.copy(),'native_task_denominators':macro.copy()})
        runs[name] = {'readiness_sha256':rh,'profile':c,'stages':curve,
                      'full_native_prediction_exposures':sum(sum(x['question_counts'].values()) for x in curve),
                      'final_question_counts':n,'final_native_task_denominators':macro}
    return {'source':'pre-existing native ordered test selection; no native scores used','runs':runs}


if __name__ == '__main__':
    root = Path(sys.argv[1]); report = plan(root)
    with (root/'factorial-20261123/a/population.json').open('x') as f:
        json.dump(report,f,indent=2); f.write('\n')
