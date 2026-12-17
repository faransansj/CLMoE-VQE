# 실험 결과: 무엇이 좋아졌고, 무엇은 아닌가

[본문·부록 PDF](snapshots/paper-exhibits-20261126T053126Z.pdf). Table 1–2는 기존 방법의 논문 보고값과 검증 세트로 보정한 Ours(warm top-2) 실측값만 비교한다. Top-1·자체 재현·역순 평가는 아래 진단과 부록에서 구분한다.

Vanilla/ER는 기제출 24개가 모두 raw 인증됐다. SCLAB3의 SCoT NExT-QA composition 재현은 5-fold 학습 및 재로딩을 완료했다(Novel AP 40.43, Seen AP 41.46). 이 별도 진단은 본표의 논문값(33.94, 34.24)을 대체하지 않으며 기존 DC1 인증 묶음에 포함되지 않는다.

**개선된 것은 Ours 내부의 최종 AP다. 전체 방법이 올라간 것도, Ours가 기존 방법 전체를 이긴 것도 아니다.** 현재 조건에서 표준 AP는 두 데이터셋 모두 SCoT의 두 이식 버전이 Ours보다 높다. 논문 보고값과의 수치 차이를 같은 초기화에서의 개선량으로 쓰지 않는다.

| 질문 | 실측 결과 | 해석 제한 |
|---|---|---|
| 이전 expert를 복사하는 효과는? | Hard top-1의 cold → warm: VQAv2 40.112 → 45.800 (+5.688점), NExT-QA 19.962 → 34.476 (+14.514점) | 두 조건 모두 pretrained; 바뀐 것은 새 Q/V adapter의 초기값이다. 동일한 최종 expert 용량 |
| 같은 warm checkpoint에서 보정 효과는? | Top-1 → validation-calibrated: VQAv2 45.800 → 46.145 (+0.345점), NExT-QA 34.476 → 34.742 (+0.266점) | 추가 학습 효과가 아니라 추론 규칙 효과. 보정하지 않고 2개 답의 raw-sum만 비교하면 45.372 / 33.988로 둘 다 오히려 하락 |
| 다른 방법보다 높은가? | SCoT 공개 helper: 47.614 / 37.866; 수식 이식: 47.802 / 37.545. ER도 VQAv2 47.843, NExT-QA 37.371로 보정 Ours 46.145 / 34.742보다 높다 | 단일 seed 시스템 비교. VQACL/QUAD와의 pretrained·동일 개발예산 직접 비교 결과는 아님 |
| 망각은? | VQAv2: 보정 Ours 0.028, SCoT 공개 0.193·수식 0.223. NExT-QA: Ours 0.058, SCoT 공개 −0.903·수식 −0.863, ER 3.332, Vanilla 6.695 | 이전 최고 대비 손실. 음수는 이전 최고보다 최종 점수가 평균적으로 높다는 뜻. 최종 validation 규칙으로 재생한 Ours 초기 stage의 시간 비대칭에 유의 |
| 구성 일반화는? | Ours native Seen / Novel: VQAv2 47.290 / 45.822, NExT-QA 37.644 / 37.111 (각 5/5). VQAv2 논문 대응 6-task: 45.590 / 43.813. VQAv2 native SCoT public/paper Novel 46.406 / 46.865 | Ours의 VQAv2 Novel은 이 두 비교군보다 낮다. Gap이 작은 것만으로 일반화 우세를 주장할 수 없다. Standard와 Seen을 섞지 않았다 |
| 적응과 보존 중 무엇이 변했나? | Warm top-1 → 보정: VQAv2 acquisition 45.902 → 46.036, BWT −0.113 → 0.121. NExT-QA acquisition 34.648 → 34.645, BWT −0.197 → 0.111 | NExT-QA에서는 새 task 습득 직후 점수 상승으로 최종 AP 차이를 설명할 수 없다. 소급 replay 진단이며 통계적 유의성 아님 |
| 정답 증가가 올바른 task routing 증가인가? | VQAv2 true-task expert 선택 20,955 → 20,503 / 23,461; NExT-QA 8,268 → 8,072 / 9,085. 두 곳 모두 실제로 **감소**했다. 두 번째 답을 실행한 문항은 각각 4,684 / 2,163 | 다른 expert가 맞는 답을 낼 수 있다. 모든 task에서 좋아지지도 않는다: NExT-QA TC 최종 +1.451점, DB −0.079점. 표현 분리도나 원인에 대한 직접 측정은 아님 |
| 비용은? | Warm hard / cal은 같은 2,466,048 trainable scalars와 checkpoint. RTX 3090 batched decode: VQAv2 3.30 → 7.44 ms/question; NExT-QA 3.24 → 8.80. 보정은 저장 expert 수를 늘리지 않지만 추가 추론을 요구 | VQAv2 1,000 / NExT-QA 800 distinct questions, 모드당 각각 3,000 / 2,400회 문항 decode. Task별 warm-up. Batch 처리량의 역수이지 request p50이 아니다. Router feature 저장은 0이 아니다 |
| Router feature 수에 민감한가? | Warm top-1 AP: VQAv2 100→500개/task에서 45.486→45.800, NExT-QA 12→62개/task에서 33.256→34.476 | 고정 checkpoint 평가이며 AP·Forget이 모두 단조 개선한 것은 아니다. Replay 예시 수와 직접 비용 비교하지 않는다 |
| 역순에서도 유지되는가? | VQAv2 top-1 cold 40.112→40.004, warm 45.800→44.055. NExT-QA cold 19.962→9.979 | NExT-QA warm은 CUDA 초기화 실패, 두 데이터셋 역순 보정은 공유 의존성 취소. 이 설계만으로 일반적인 order 강건성을 주장하지 않는다 |

실제 Slurm 할당은 VQAv2 SCoT 공개 **5.499 GPU-h**, 수식 이식 **5.428 GPU-h**(각 RTX 3090 한 장, full train + reload). Ours warm의 계측된 train/eval 구간은 각각 5,250초 / 1,008초지만 완전한 scheduler accounting이 없어 allocated GPU-hours로 환산하지 않았다. Warm hard와 보정은 하나의 학습 job이다. 전체 연구 비용 합계는 산정할 수 없다.

VQAv2 Vanilla는 **44.595 AP / 6.662 Forget**, 실제 할당 **1.281 GPU-h**였다. 보정 Ours는 Vanilla 대비 AP **+1.550**점, Forget **−6.634**점이다. 같은 데이터셋의 ER는 **47.843 AP / 2.671 Forget**, **2.516 GPU-h**로, 보정 Ours보다 AP가 높고 망각도 크다.

### NExT-QA: DC·DB 동일 규칙 재채점 (최종 AP만)

저장된 최종 test 답을 고정하고 DC·DB만 소문자·공백 정규화 후 기본 또는 추가 정답과 정확히 일치하면 1점으로 바꿨다. 다른 유형의 native 점수는 유지했다. 표준은 8유형 평균, Novel/Seen은 fold 내 7유형 평균 후 5-fold 비가중 평균이다. 아래 SCoT는 **공개 구현 재현**이지 저자 예측이 아니다.

| 평가 | Ours native → 재채점 | SCoT native → 재채점 | 재채점 Ours − SCoT |
|---|---:|---:|---:|
| 표준 | 34.742 → 28.005 | 37.866 → 31.206 | −3.201 |
| Novel | 37.111 → 28.805 | 40.428 → 32.058 | −3.253 |
| Seen | 37.644 → 29.225 | 41.457 → 32.923 | −3.698 |

표준 exact 정답 수: DC는 Ours 158/365, SCoT 161/365, DB는 양쪽 모두 306/495. [fold·유형별 맞힌 수와 AP](../results/nextqa_dc_db_exact.csv) · [재채점 스크립트](../scripts/rescore_nextqa_dc_db.py). 스크립트 인자는 DC1 `nextqa-standard-full-2692482-public-standard-reload/predictions` 디렉터리다. SCoT composition 비교값은 SCLAB3의 동일 규칙 선행 감사(`bd comments CLMoE-VQE-mk2.2.8.15`)에서 가져왔다. 이는 공식 scorer 전체나 단계별 Forget 재평가가 아니다.

### ER·SCoT 대비 격차 분해: 습득과 후속 변화

각 칸은 **해당 task 학습 직후 평균 → 전체 학습 뒤 같은 task들의 평균**이다. 표준 VQAv2/NExT-QA는 10/8개 task, Novel은 native 9/7개 task와 5-fold 비가중 평균이다. 세 방법 모두 실측, SCoT는 공개 구현이다.

| 평가 | Ours warm calibrated | ER | SCoT public |
|---|---:|---:|---:|
| VQAv2 표준 | 46.036 → 46.145 | 50.221 → 47.843 | 45.040 → 47.614 |
| NExT-QA 표준 | 34.645 → 34.742 | 40.183 → 37.371 | 31.990 → 37.866 |
| VQAv2 Novel | 45.822 → 45.822 | 49.397 → 47.027 | 44.563 → 46.406 |
| NExT-QA Novel | 36.882 → 37.111 | 42.965 → 40.569 | 33.721 → 40.428 |

ER은 습득 직후부터 앞서고 일부를 잃어도 Ours보다 높다. SCoT는 반대로 습득 직후 평균이 Ours보다 낮지만 후속 단계에서 역전한다. NExT-QA 표준에서 DL과 DO 두 유형의 최종 차이만으로 ER 격차의 75.2%, SCoT 격차의 76.1%를 설명한다(두 유형 차이의 합 / 여덟 유형 차이의 순합). VQAv2에서는 Ours가 오히려 count·color에서 두 방법보다 높다.

출처: [단계 통계](../results/stage_metrics.csv), [task 행렬](../results/task_matrices.csv). SCoT NExT-QA Novel은 SCLAB3 G0–G4 `train/provenance.json`의 SHA-256과 일치한 다섯 Novel 행렬에서 대각선·최종 행을 집계했다. 이는 격차가 **언제** 생겼는지 보여준다. 공유 가중치 업데이트, replay, SCoT 병합의 인과적 기여를 각각 분리한 실험은 아니다. Ours의 보정 규칙은 최종 validation 기준으로 소급 적용했다.

### 근거가 어디에서 왔는가

1. **논문 인용:** [published_results.csv](../sources/published_results.csv)에 PDF 버전·table·행·열을 보존했다. 본문 발표 패널은 VQACL·QUAD·SCoT의 기본 설정을, 부록은 task별 점수와 CL-MoE·외부 backbone·순서 결과를 별도로 표시한다. [원문 불일치](../sources/source_discrepancies.md)는 평균에 맞춰 고치지 않는다.
2. **기존 실측 회수:** 12개 cold / 12개 warm bank의 단계별 평가, 실제 Single-LoRA, SCoT의 두 standard와 VQAv2 composition 양 이식 버전. SCLAB3 scratch ER/QUAD는 별도 블록. 동일 bank에서 나온 ablation/diagnostic은 seed 반복이 아니다.
3. **추가 보완:** 보유 stage 원행렬과 추론 로그에서 AP/Forget/diagonal·task별 보존·routing을 재집계했다. 실제 checkpoint로 6개 효율 probe를 완료했고, 신규 제출이 아닌 **기제출 Vanilla/ER 24개**는 strict reload와 raw artifact 인증을 통과한 것부터 반영한다. 원자료: [행렬](../results/task_matrices.csv) · [task별 routing](../results/task_routing_retention.csv) · [실측 비용](../tables/table4_efficiency.csv) · [campaign 상태](../configs/campaign_status.json).
4. **범위:** 본표는 원 논문 수치와의 비교이지 동일 초기화·채점기·튜닝 예산에서의 우위 검증이 아니다. Ours는 최종 validation에서 규칙을 선택한 단일 seed 시스템이다. 같은 bank에서의 top-1 대 보정 비교와 비용은 구성요소 분석에 남긴다. 과거 stage의 소급 평가를 온라인 보정 성능으로 해석하지 않는다.

[Table 1: 표준·Novel](../tables/table1_main_performance.tex) · [Table 2: Group별 Novel/Seen](../tables/table2_composition_groups.tex) · [Table 3: 구성요소](../tables/table3_ablation.tex) · [Table 4: 효율](../tables/table4_efficiency.tex) · [Fig. 1: VQAv2 heatmap](../figures/figure1_performance_heatmap.pdf) · [Fig. 2: 메모리](../figures/figure2_memory_sensitivity.pdf) · [Fig. 3: 보정 민감도](../figures/figure3_sensitivity.pdf).

부록: [task별](../tables/supp_table1_taskwise.tex) · [native composition](../tables/supp_table2_native_composition.tex) · [router 입력](../tables/supp_table3_routing.tex) · [메모리 수치](../tables/supp_table4_router_memory.tex) · [순서](../tables/supp_table5_task_order.tex) · [외부 backbone](../tables/supp_table6_external_backbones.tex) · [scratch](../tables/supp_table7_scratch_pilots.tex) · [정성 예시](../tables/supp_table8_qualitative.tex) · [단계 AP](../figures/supp_figure1_accuracy_curve.pdf) · [NExT-QA heatmap](../figures/supp_figure2_performance_heatmap_nextqa.pdf).

[미관측 및 비교 제한](missing_experiments.md) · [재생성](reproducibility.md).
