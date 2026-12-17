# 결측과 추가 실험 결정

표에 빈칸이 있다는 이유만으로 새 학습을 시작하지 않는다. 이 release의 1차 질문은 **보존 초기화 VL-T5에서 Ours 두 설계가 기여하는지, 비용과 한계가 무엇인지**다. 결측은 미보고(원문에 없음), 미측정(해당 실행 근거 없음), 진행/대기, 실패(로그 있음), 비호환(다른 평가 문제)으로 구분한다. 완료했지만 raw 검증 중인 job도 논문 수치로 승격하지 않는다.

| 빈칸 / 주장 | 확보된 증거 | 남은 조건과 결정 |
|---|---|---|
| Vanilla·ER standard / composition | 기제출 4 + 20 모두 raw 인증. [job별 상태](../configs/campaign_status.json), [제출 명령·dependency](../logs/baseline_submissions_paper-baselines-20261123.Jp3xMl.jsonl) | 동일 캠페인 재제출 없음. 숫자는 complete·strict reload·raw SHA를 통과한 산출물에만 근거한다 |
| EWC, MAS, Dark Experience Replay, VS, VQACL, QUAD의 pretrained 로컬 행 | VQACL/QUAD 원문 성능, 다른 출처에서 인용/이식한 값; 별도 scratch ER·QUAD 실측. 해당 방법을 후보에서 제거하지 않음 | 원래 주장의 검증에는 모두 새로 포트할 필요가 없다. 정규화 기준·저장 단위·loss·prototype의 동일성 조사와 공식 runner/초기화가 필요할 때만 진행. [공식 코드 조사와 버전 차이](../configs/baseline_admission.json) |
| SCoT NExT-QA composition | DC1 묶음과 별개로 SCLAB3의 공개 구현 G0–G4가 각 8단계 학습 및 strict reload를 완료했다. `bd show CLMoE-VQE-mk2.2.8.15`의 종료·채점 기록: native Novel 40.4283 / Seen 41.4574. 체크포인트 85개의 로컬 백업은 `/run/media/midori/BackUp/scot-nextqa-20261125-byKpRWrh/`이며 체크포인트 manifest는 채점 원표가 아니다 | 공개 구현의 재현 진단이다. 수식 이식 버전의 NExT-QA composition 값 및 저자 문항별 예측을 동일 채점기로 재채점한 값은 확인되지 않았다. 본표에는 논문 발표값만 유지한다 |
| Online calibration / 완전 대칭 개발예산 | 이전 task를 포함한 마지막 validation에서 정한 규칙, 조건부 runner 실제 비용; hard top-1은 추가 fitting 없음 | 미래 validation 없는 online Forget 주장을 하려면 각 checkpoint에서 당시 접근 허용된 dev 자료만 사용해 규칙을 고정한 뒤 test 재평가. 다른 방법에 똑같은 top-2를 강제할 게 아니라 같은 dev 예산·튜닝 접근권을 제공. 본표는 이 프로토콜을 수행했다고 주장하지 않음 |
| Seed SD / 외부 backbone | 원 seed 및 정해진 순서의 실측과 5개 *서로 다른* composition splits | SD 미정의. 추가 seed나 Ours backbone 재학습은 승인 범위 밖. CL-MoE·QUAD·SCoT 외부 backbone 수치는 발표값 부록에 분리 |
| 역순 강건성 | VQAv2 cold/warm 및 NExT-QA cold 학습·strict reload 3/4 인증. NExT-QA warm [`2863369`](../../../artifacts/yonsei-dc1/order-20261124/logs/order-train-A-NQA-STD-warm-2863369.log)은 node02에서 CUDA 초기화가 실패해 BF16 GPU 사전 확인을 통과하지 못했다 | 공유 pin `2863373`이 취소되어 두 데이터셋의 bank decoding·pair·보정이 모두 취소됐다. [S5](../tables/supp_table5_task_order.csv)는 인증된 역순 top-1만 채택한다. 미실행 복구 작업: `CLMoE-VQE-bbe.2.1` |
| Warm router memory / 입력 | Slurm `2863317–2863332`의 8/8 summary 인증. 표준 full-budget native AP가 기존 warm top-1과 일치: VQAv2 45.800, NExT-QA 34.476. [원장](../logs/warm_eval_submissions.jsonl) | 완료. [Fig. 2](../figures/figure2_memory_sensitivity.pdf)·[S3](../tables/supp_table3_routing.csv)·[S4](../tables/supp_table4_router_memory.csv). Router prefix는 replay 예산을 바꿔 재학습한 것과 다르며 동일 bytes 비교가 아니다 |
| 비용·결측 | 실제 params·allocator peak·router bytes·decode·일부 실제 job elapsed를 확보 | 없는 GPU allocation 회계/latency/FLOPs/튜닝비용은 미측정. Job limit 또는 log span을 실제 GPU-hours로 대입하지 않음. 서로 다른 시스템/논문의 AP와 메모리 측정을 합치지 않음 |
| Joint / 다른 평가 문제 | 원문 Joint/Multitask 및 CL-MoE AF는 reference. SMoLoRA·SEMA는 설계 근거 | Joint는 과거·미래 데이터 모두를 보는 offline reference로 순차 순위에서 제외. CVIT 최종 VQAv2, CIL AP, 다른 AF를 같은 열에 합치지 않음 |

## 원 벤치마크와 연결할 때의 선택

**현재의 비교 블록을 그대로 발표하는 데는 추가 GPU 학습이 필요하지 않다.** 이미 승인·제출된 작업은 그대로 보호한다. 향후 “원조건 VQACL·QUAD보다 우수”를 주장하려면 방법을 미리 고정한 bridge가 필요하다.

- **Ours를 원조건으로**: 각 데이터셋 standard 1개씩(10 + 8 stages), composition까지 주장하면 추가 5 + 5 stream. 하나의 이식으로 여러 발표 행과 연결할 수 있지만 저자 초기화·eval subset·budget의 실제 일치, code–paper 차이부터 검증한다. 특히 무작위 backbone을 고정하고 LoRA만 학습하는 것은 기존 pretrained Ours에서 단순 precision 변경이 아니다. 어떤 가중치를 업데이트하는지, 필요한 backbone 학습을 허용하는지 먼저 명시해야 한다. 현재 자료로 scratch 성능/소요 시간을 예측하지 않는다.
- **핵심 방법 하나를 현조건으로**: 비교하려는 상대 하나를 먼저 정해 두 표준 stream과 필요할 때만 10개 fold. VQACL이면 online prototype update와 저장/복원, QUAD이면 공개 loss vs 논문 CE의 구분·교사 입력·질문 보존 단위를 smoke에서 확인한다. EWC/MAS/DER 모두를 추가하면 중요도 재계산/토큰별 logits 비용이 별도 발생한다. 먼저 현재처럼 동일 입력·scorer·native init, 양측 개발예산, 실제 비용을 고정한다. 원조건과의 직접 동일성은 여전히 주장할 수 없다.
- 비용 근거는 [기제출 config](../configs/baseline_admission.json), [실제 동일 계열 측정](../tables/table4_efficiency.csv), [과거 SCoT 런](../../../artifacts/yonsei-dc1/scot-full-standard/analysis.json). Vanilla/ER가 요청한 1×3090, 12h/6h는 각 실행 상한일 뿐 **예상 완료시간·실제 합계가 아니다**. 활성 campaign을 중단하거나 가설에 필요하지 않은 두 번째 대규모 campaign을 예약하지 않았다. 새 bridge는 실행 결정이 없어 제출 명령을 만들지 않았다.
