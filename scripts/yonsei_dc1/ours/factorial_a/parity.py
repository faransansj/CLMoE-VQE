"""Native two-expert checkpoint gate, without calling any adaptive method."""
import collections

from decode import UnusedNativeField


def gate(t, cfg, prov, src, out, report, run_dir, ready):
    from ours_protocol import selected_ids, require, sha256
    from ours_vlt5 import routed_test_step
    from run_ours_vlt5 import dump
    from run_bank import digest
    stage = 1; task = cfg['tasks'][stage]
    checkpoint = run_dir/'snap'/f'ours_stage_{stage:02d}_{task}.pth'
    ck, = [x for x in src['checkpoint_hashes'] if x['path'] == str(checkpoint)]
    require(sha256(checkpoint) == ck['sha256'] and t.load_stage(checkpoint)['idx'] == stage, 'Native gate checkpoint differs')
    work = []
    for task in cfg['tasks'][:stage+1]:
        loader = t._loader(task,'test',grouped=False); answers = {}; experts = []
        for batch in loader:
            inputs = {k:batch[k] for k in ('vis_feats','boxes','input_ids')}
            inputs.update(cate_labels=UnusedNativeField(), ques_labels=UnusedNativeField())
            base = routed_test_step(t.model,t.bank,t.router,inputs)
            answers.update(zip(batch['question_ids'],base['pred_ans'])); experts.extend(base['expert_ids'].tolist())
        require(list(map(str,answers)) == list(map(str,selected_ids(ready,task,'all',cfg['fold'],cfg['scope']))), 'Gate ID coverage differs')
        work.append((task,loader,answers,experts))
    history, = [r['result'] for r in prov['evaluation_rows'] if r['args'] == [stage] and r['kwargs'].get('split','test') == 'test']
    union = {}; parts = []
    for task,loader,answers,experts in work:
        union.update({str(k):v for k,v in answers.items()}); ids = list(map(str,answers))
        require(dict(collections.Counter(map(str,experts))) == history['routing'][task] and history['question_ids'][task] == ids, 'Native router/ID mismatch')
        nscore = float(loader.evaluator.evaluate_raw(answers)['overall'])
        require(nscore == history['scores'][task], 'Native score parity failed')
        parts.append({'task':task,'n':len(answers),'ordered_answers_sha256':digest(list(answers.values())),'ordered_routes_sha256':digest(experts),'ordered_ids_sha256':digest(ids),'native_score':nscore})
    require(list(union.items()) == list(history['predictions'].items()), 'Native prediction parity failed')
    dump(out/'parity.json',{**report,'parity_pass':True,'diagnostic_only':True,'checkpoint_sha256':ck['sha256'],'stage':stage,'parts':parts})
    print('A_NATIVE_GATE_PASS',cfg['dataset'],flush=True)
