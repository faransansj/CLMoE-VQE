"""Write the inventory from the latest timestamped campaign snapshot and checked-in exports."""
import json
from collections import Counter
from pathlib import Path

P = Path(__file__).resolve().parents[1]
REPO = P.parents[1]
ART = REPO/'artifacts/yonsei-dc1'


def exhibit_campaigns():
    status = P/'configs/exhibit_campaign_status.json'
    snapshot = json.loads(status.read_bytes()) if status.is_file() else {}
    states = snapshot.get('jobs', {})
    warm = ART/'warm-eval-20261124'
    order = ART/'order-20261124'
    inputs = (
        ('Warm router memory / 입력 ablation', P/'logs/warm_eval_submissions.jsonl',
         2863314, sorted(warm.glob('warm-*/evaluation-summary.json')), 'ok', 8),
        ('역순 학습 / 재디코딩 / 보정', order/'submissions.jsonl',
         None, sorted(order.glob('calib/banks/*/*/calib.json')), 'complete', 4),
    )
    out = ['', '## 논문 형식 보완 캠페인', '',
           '상태는 scheduler 관측이고, 수치 채택은 별도 결과 인증을 요구한다. 아래 완료 수는 회수 파일 기준이다.',
           '', '| 실험 | Slurm 제출 | 성공 산출물 회수 | Scheduler 스냅샷 |',
           '|---|---|---:|---|']
    for label,ledger,preflight,reports,field,wanted in inputs:
        rows = [json.loads(s) for s in ledger.read_text().splitlines()] if ledger.is_file() else []
        ids = [str(row['job']) for row in rows]
        census = Counter(states.get(job, {}).get('state','미관측') for job in ids)
        counts = ', '.join(f'{state} {n}' for state,n in sorted(census.items())) or '미제출'
        where = '../logs/' + ledger.name if ledger.parent == P/'logs' else '../../../' + str(ledger.relative_to(REPO))
        span = f'`{ids[0]}–{ids[-1]}` ([원장]({where}))' if ids else '—'
        if preflight is not None:
            span += f'; preflight `{preflight}`'
        received = sum(json.loads(path.read_bytes()).get(field) is True for path in reports)
        out.append(f'| {label} | {span} | {received}/{wanted} | {counts} |')
    if snapshot:
        out.append(f"\n관측 UTC: `{snapshot['observed_at']}`. [job별 상태와 대기 사유](../configs/exhibit_campaign_status.json).")
    out += ['', '근거: [Warm 원격 회수](../../../artifacts/yonsei-dc1/warm-eval-20261124/) · '
            '[역순 원격 회수](../../../artifacts/yonsei-dc1/order-20261124/) · '
            '[추가 실험 대응표와 프로토콜](../../../docs/experiment-plan.md).']
    return out


def main():
    d=json.loads((P/'configs/campaign_status.json').read_bytes()); jobs=d['jobs']
    certs={v['job'] for v in jobs if v['raw_certified']}
    matrices=json.loads((P/'results/table_matrix_sources.json').read_bytes())
    body=['# 실험 인벤토리', '', f"DC2 scheduler + 파일 영수증 관측: **{d['observed_at']}**, UTC. 이후 변할 수 있는 스냅샷이다. 표준 4개, composition 20개; 학습을 중복 제출하지 않았다. 상태 {dict(Counter(r['state'] for r in jobs))}. Raw 인증 완료 **{len(certs)}/24**. `COMPLETED`는 scheduler 또는 queue 이탈 + strict reload 완료 파일에 근거한다. `raw_certified`는 별도로 가중치·예측·buffer hash가 검증됐다는 뜻이다.", '', '| Method | Dataset | Protocol / fold | Slurm ID | Execution | Stage receipts | Raw certified |', '|---|---|---|---:|---|---:|---|']
    for j in jobs:
        body.append('| {} | {} | {} | {} | {} | {} | {} |'.format(j['method'],j['dataset'],j['fold'] or 'standard',j['job'],j['state'],j['stages_with_receipts'],'yes' if j['raw_certified'] else 'no'))
    body.extend(['', f"**측정 원장:** {len(matrices)}개 subset × variant 행렬. 한 학습 checkpoint를 여러 routing 규칙이나 Seen/Novel/All로 읽은 것도 포함한다. 독립 훈련 횟수가 아니다. [행렬별 seed·fold·원본 파일·SHA·checkpoint](../results/table_matrix_sources.json) · [metric](../results/run_metrics.csv) · [전체 프로토콜 판정표](../sources/protocol_matrix.csv).", '', '| 회수 묶음 | 실제 범위 / 상태 | 근거 |', '|---|---|---|',
    '| Protocol A Ours | full cold와 warm 각 2 standard + 10 holdout. 기존 Single LoRA는 양 standard와 데이터셋별 **한** holdout. Same-bank hard / sum / mean / cal 및 oracle 진단은 별도 학습 아님 | [source/argv/seed/weight pins](../configs/warm_banks.json), [cold·Single 원장](../../../docs/ours-results-a.md) |',
    '| SCoT | 공개 helper 기반과 논문 수식 이식. 양 데이터셋 standard 4 runs + VQAv2 5×2 fold runs = 14 full runs. 34개 All/Seen/Novel 행렬. 나머지 SCoT ablation은 주 방법으로 대입하지 않음 | [입력·재계산](../scot_evidence.py), [fold original snapshots](../results/scot_archive), [과거 complete/failed 분리](../../../docs/benchmarks.md) |',
    '| Vanilla / ER | 위 24개가 유일한 현재 캠페인. 모든 가중치 update. 완료되지 않은 stage 출력·smoke 제외. ER 5000/500 image-question reference capacity; 실제 저장 bytes와 HDF5 공유 별도 | [제출 원장](../logs/baseline_submissions_paper-baselines-20261123.Jp3xMl.jsonl), [작업별 로그 및 reload](../logs/baseline_archive/paper-baselines-20261123.Jp3xMl), [학습/검증](../baselines/train.py) |',
    '| SCLAB3 scratch | VQAv2만 ER 37.748 / 5.711, QUAD paper_acd 39.049 / 6.430. 원본을 수정하지 않고 별도 출처·archive/member SHA 보존. QUAD는 paper-based port이지 저자 동일 실행 아님 | [archive·argv·55셀 행렬](../baselines/scratch_pilots.json) |',
    '| Efficiency | Single, cold bank, warm bank × 2 datasets = 6 completed checkpoint probes. 최초 NExT-QA 3개 실패와 수정 후 성공 3개 모두 기록; warm top-1/cal은 같은 probe와 weights | [실제 장비·입력·경계·실패](../configs/efficiency_protocol.json), [raw outputs](../results/efficiency_jobs) |',
    '| Other protocols | CL-MoE LLaVA VQAv2, SMoLoRA CVIT, SEMA CIL은 required analyses의 설계 근거이며 A의 같은 run이 아니다. B/C/D의 smoke·부분 결과는 이 표에서 complete local benchmark로 승격하지 않음 | [원래 프로토콜별 완료 계약](../../../docs/benchmarks.md), [experiment–paper 대응](../../../docs/experiment-plan.md) |', '', 'Ablation, order, memory, resource의 범위와 미관측값은 [비교 계약](experiment_protocol.md), [미실행 사유](missing_experiments.md)에 정리했다. Literature·local, official·adapted·unknown은 독립 필드다. 실행환경과 인용 PDF를 포함한 재생성 절차는 [reproducibility.md](reproducibility.md).'])
    body.extend(exhibit_campaigns())
    (P/'reports/experiment_inventory.md').write_text('\n'.join(body)+'\n')
    print('INVENTORY',len(jobs),'submitted training jobs;',len(certs),'raw certified')


if __name__=='__main__': main()
