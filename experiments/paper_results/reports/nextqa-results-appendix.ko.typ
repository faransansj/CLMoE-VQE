#import "../scripts/cvpr.typ": paper-table

= Appendix A. 평가 계약과 재현 조건 <appendix-start>

*무엇을 보류했는가.* VQACL [2] §3은 질문 유형을 외부 과제, 시각 개념 그룹을 그 안의 하위 과제로 정의한다. 표준 학습에서는 모든 조합을 제시한다. 조합 학습에서는 첫 유형만 모든 그룹에 노출하고 이후 유형에서는 한 그룹을 계속 보류한다. 따라서 Novel은 유형이나 개념 자체가 아니라 *둘의 조합*이 새롭다. Seen도 학습 문항이 아니라 나머지 네 그룹의 시험 문항이다. 같은 분할에서는 하나의 최종 모델을 두 모집단에 평가한다.

*유형·분할·문항의 가중치.* 표준 AP는 VQAv2 [7]의 10개, NExT-QA [1]의 8개 유형을 균등 평균한다. 조합 평가는 보류 사례가 없는 첫 유형을 제외해 각각 9개와 7개가 기본이다. VQACL의 #link("../sources/pdf_audit/vqas-p1.png")[보충자료 A]가 지정한 VQAv2 Novel은 위치·개수·행동·색·종류·하위 범주의 6개다. 같은 기준 Q/V의 같은 답에서 9개를 6개로 줄이면 Novel/Seen은 45.822/47.290에서 43.813/45.590으로 바뀐다. 영상의 별도 6유형 분석은 이 문헌 대응 분석과 달리, 첫 유형 CW에 이어 이진 유형 DB를 *평가에서만* 더 제외한다. 영상 Seen은 유형 안에서 네 그룹을 문항 수로 가중한 뒤 소수 둘째 자리로 반올림한다. 이후 유형과 다섯 보류 분할은 각각 균등 평균한다. 다섯 분할은 반복 시드가 아니다.

*계량 기준.* VQAv2는 응답자 합의에 따른 소프트 점수, 영상은 #link("https://github.com/zhangxi1997/VQACL/blob/0906029c56323420a5476714231e200823c4dd50/VL-T5/nextqa/nextqa_data.py")[공개 평가기]의 WUPS(0–100)를 사용한다. 원 NExT-QA [1]는 개수·이진 질문에 완전일치를 적용하지만, 공개 코드의 분기명 CC·CB는 로더의 DC·DB와 달라 두 유형도 WUPS로 채점한다. #link("../scripts/rescore_nextqa_dc_db.py")[완전일치 진단]은 생성 답을 고정한 별도의 재채점이다. VQACL [2] §3.3의 망각은 이전 유형별 마지막 단계 *직전까지의 최고점*에서 최종점을 뺀 평균이다. #link("../sources/pdf_audit/vqas-p3.png")[보충자료 C.2]의 BWT는 최종점에서 *처음 학습한 직후의 점수*를 뺀다. 마지막 유형은 양쪽 모두 제외하므로 중간 최고점이 있으면 두 지표의 크기는 달라진다.

*학습·선택 조건.* VL-T5 계열 [5] 모델의 사전학습 가중치는 T5-base 텍스트부에 한정한다. 전문가는 이를 고정하고 시각부와 랭크 8, 스케일 계수 16의 LoRA [6]를 갱신한다. Warm은 직전 전문가에서 시작하며 cold는 시각부를 넘기되 Q/V LoRA를 재초기화한다. ER과 공개 SCoT는 같은 텍스트 초기값에서 전체 가중치를 갱신한다. 영역 특징을 쓰는 VQAv2의 유효 학습/검증/시험 문항은 537,503/23,719/23,461개(시드 66666), 영상당 16구간의 움직임 특징을 쓰는 NExT-QA는 37,231/5,289/9,085개(표준 10, 조합 6666)다. 전문가는 허용된 그룹마다 AdamW로 3회 순회하며 학습 배치 80, 평가 배치 100, BF16을 사용한다. 그룹 경계에서 최적화기와 일정을 재시작한다.

추론에는 과제 번호를 주지 않는다. 비교하는 단일 선택과 보정은 같은 전문가를 사용한다. 조합 보정에서는 첫 유형 이후의 보류 그룹을 검증에서도 제외한다. 최종 단계의 검증 AP로 고른 규칙을 시험 전에 고정하고, 이전 단계의 시험 예측에도 같은 규칙을 소급 적용했다. 그러므로 보정의 습득·망각은 매 단계 당시의 정보만 쓴 온라인 추정치가 아니다. 선행 연구에서도 최종 평균만으로 기제를 판단하지 않았다. QUAD 원문 [3] §5의 Tables 3–4는 질문 재생과 어텐션 증류, 증류 대상의 차이를 분리한다. SCoT 원문 [4] §6의 Tables 3, 5는 병합 구성과 가중치 범위를, 그 #link("https://static-content.springer.com/esm/chp%3A10.1007%2F978-3-032-37013-6_3/MediaObjects/714158_1_En_3_MOESM1_ESM.pdf")[보충자료] §3.2와 §4.2는 각각 문항 사례와 과제 순서를 다룬다. 이하의 유형·순서·구성 대조는 이 분석 단위를 따르되, 측정값은 원 논문의 값과 구별한다.

= Appendix B. 유형·보류 분할·과제 순서 <appendix-splits>

*기준 시스템의 유형별 성적.* Table B1과 Table B2는 #link("../tables/supp_table1_taskwise.csv")[표준 시험의 마지막 행]에서 직접 측정한 네 시스템만 뽑았다. 학습률은 모두 10⁻⁴이다. Q/V는 warm 초기화이며 단일은 선택기 1위, 보정은 검증으로 고른 규칙이다. 이하 유형은 정순 학습 순서로 표시한다. VQAv2에서 Q/V 보정은 개수·색에서는 두 비교군을 앞서지만 물체 인식·위치에서는 모두 뒤진다. 영상의 현재 사건(TC)은 보정으로 1.45점 개선되지만 위치(DL)는 변하지 않는다. 본문 Table 6의 10⁻³ 후속 실험과는 다른 비교다.

#paper-table(
  [*Table B1. Final VQAv2 soft scores by question type on the standard test.* Warm Q/V top-1 uses the first-ranked expert; Q/V calibrated (cal.) uses a validation-selected rule on the same experts. AP₁₀ averages the ten types equally.],
  (left, right, right, right, right),
  ([Type], [ER], [Public SCoT], [Q/V top-1], [Q/V cal.]),
  widths: (1.40fr, 0.72fr, 0.98fr, 0.97fr, 0.93fr),
  [Recognition], [34.74], [37.11], [30.55], [30.86],
  [Location], [34.17], [34.50], [31.15], [31.31],
  [Judgment], [73.63], [72.93], [70.01], [70.34],
  [Common sense], [71.11], [69.59], [69.62], [69.88],
  [Count], [37.22], [38.01], [41.32], [41.37],
  [Action], [64.18], [64.07], [60.72], [61.52],
  [Color], [50.16], [51.25], [55.47], [55.47],
  [Type], [41.23], [40.84], [36.70], [36.70],
  [Subcategory], [54.94], [54.59], [50.06], [51.60],
  [Causal], [17.05], [13.25], [12.40], [12.40],
  [AP₁₀], [47.843], [47.614], [45.800], [46.145],
) <appendix-type-vqa>

#paper-table(
  [*Table B2. Final NExT-QA WUPS by question type on the standard test.* Warm Q/V top-1 and Q/V calibrated (cal.) share the same experts. AP₈ averages all eight types equally, including yes/no and count.],
  (left, right, right, right, right),
  ([Type], [ER], [Public SCoT], [Q/V top-1], [Q/V cal.]),
  widths: (1.60fr, 0.72fr, 0.96fr, 0.94fr, 0.88fr),
  [CW Why], [10.25], [12.00], [10.78], [10.92],
  [TN Next event], [8.73], [9.81], [9.05], [9.36],
  [TC Current event], [20.97], [22.92], [18.92], [20.37],
  [DL Location], [34.86], [35.49], [26.12], [26.12],
  [DB Yes/no], [68.94], [67.52], [67.49], [67.41],
  [DC Count], [91.08], [91.69], [91.41], [91.59],
  [DO Other description], [45.74], [48.31], [38.53], [38.67],
  [CH How], [18.41], [15.18], [13.50], [13.50],
  [AP₈], [37.371], [37.866], [34.476], [34.742],
) <appendix-type-video>

#paper-table(
  [*Table B3. Novel / Seen AP by held-out group for calibrated warm Q/V.* AP averages nine question types on VQAv2 and seven on NExT-QA. The mean weights the five folds equally; group IDs are dataset-specific, not paired across datasets.],
  (left, right, center, right),
  ([Group], [VQAv2], [Group], [NExT-QA]),
  widths: (0.52fr, 1.28fr, 0.60fr, 1.28fr),
  [G1], [44.926 / 47.374], [G0], [41.385 / 39.343],
  [G2], [46.184 / 47.676], [G1], [35.396 / 37.201],
  [G3], [46.929 / 46.878], [G2], [33.602 / 38.110],
  [G4], [45.657 / 47.333], [G3], [37.192 / 36.066],
  [G5], [45.417 / 47.191], [G4], [37.977 / 37.501],
  [Mean], [45.822 / 47.290], [Mean], [37.111 / 37.644],
) <appendix-warm-folds>

*분할별 대조.* Table B3의 #link("../results/table2_folds.csv")[분할 기록]에서 영상 G0는 Novel이 Seen보다 2.042점 높지만 G2에서는 4.508점 낮다. 따라서 후속 비교에서는 서로 다른 모집단의 점수를 빼서 승패를 정하지 않고, 먼저 같은 분할의 같은 시험 문항에서 시스템을 대조했다. Table B4와 Table B5는 본문 Table 7의 #link("../../../artifacts/sclab3/xattn-o-comp-20261130/composition-baseline-comparison.json")[다섯 분할별 원점수]에 근거한다. 이 기록에는 공개 SCoT의 영상 조합 다섯 분할이 모두 포함된다. Q/V+O는 10⁻³, ER과 공개 SCoT는 10⁻⁴로 학습했으므로 차이는 출력 투영만의 효과가 아니다.

#paper-table(
  [*Table B4. NExT-QA Novel AP by held-out group.* Each pair includes / excludes yes/no (DB): AP₇ / AP₆. Each Δ is calibrated Q/V+O minus the baseline in the same fold, before rounding. Learning rates differed: 10⁻³ for Q/V+O and 10⁻⁴ for both baselines.],
  (left, right, right, right), ([Fold], [Novel AP], [Δ vs. ER], [Δ vs. public SCoT]),
  widths: (auto, 1fr, 1fr, 1fr),
  [G0], [41.47 / 37.78], [−0.01 / +1.52], [+1.38 / +1.61],
  [G1], [39.96 / 34.54], [+1.37 / +1.11], [+0.44 / +0.30],
  [G2], [37.30 / 32.80], [−0.67 / −0.38], [−1.86 / −2.10],
  [G3], [40.57 / 35.91], [−1.07 / −1.39], [−0.74 / −0.81],
  [G4], [43.20 / 38.04], [+0.04 / −0.53], [+1.14 / +0.43],
) <appendix-novel-folds>

#paper-table(
  [*Table B5. NExT-QA Seen AP by held-out group.* The final models in Table B4 answer test questions about seen combinations. Each pair includes / excludes yes/no (DB). Each Δ is calibrated Q/V+O minus the baseline on the same fold, before rounding.],
  (left, right, right, right), ([Fold], [Seen AP], [Δ vs. ER], [Δ vs. public SCoT]),
  widths: (auto, 1fr, 1fr, 1fr),
  [G0], [43.19 / 38.10], [+1.53 / +1.67], [+1.52 / +1.10],
  [G1], [43.16 / 38.06], [+1.85 / +1.73], [+0.78 / +0.53],
  [G2], [42.50 / 37.54], [+1.26 / +1.26], [+0.64 / +0.45],
  [G3], [40.35 / 35.98], [+0.09 / −0.22], [−0.22 / −0.22],
  [G4], [41.33 / 36.12], [+1.14 / +0.71], [+0.53 / −0.21],
) <appendix-seen-folds>

*과제 순서를 뒤집으면.* Table B6의 #link("../tables/supp_table5_task_order.csv")[정순·역순 표준 평가]에서 단일 선택의 VQAv2 warm AP는 1.745점, 영상 cold AP는 9.983점 낮아졌다. 세 짝의 결과로 모든 조건의 순서 강건성을 결론지을 수 없다. 영상 warm 역순은 인증된 결과가 없으며 모든 역순 보정도 인증되지 않았다. 결측을 0으로 바꾸거나 다른 연구의 역순 성적으로 보충하지 않았다.

#paper-table(
  [*Table B6. Standard AP / forgetting by Q/V initialization and task order.* Top-1 and calibrated (cal.) use the same experts within each initialization and order. A dash denotes an uncertified result, not zero.],
  (left, left, right, right), ([Dataset], [Q/V policy], [Forward], [Reverse]),
  widths: (0.72fr, 1.02fr, 1.14fr, 1.22fr),
  [VQAv2], [Cold top-1], [40.112 / 0.336], [40.004 / 0.217],
  [VQAv2], [Cold cal.], [40.633 / 0.299], [—],
  [VQAv2], [Warm top-1], [45.800 / 0.148], [44.055 / −0.073],
  [VQAv2], [Warm cal.], [46.145 / 0.028], [—],
  [NExT-QA], [Cold top-1], [19.962 / 0.542], [9.979 / 0.175],
  [NExT-QA], [Cold cal.], [21.015 / 0.638], [—],
  [NExT-QA], [Warm top-1], [34.476 / 0.282], [—],
  [NExT-QA], [Warm cal.], [34.742 / 0.058], [—],
) <appendix-order>

#paper-table(
  [*Table B7. Final NExT-QA WUPS by question type for calibrated Q/V+O on the composition test.* Each type is averaged equally across five held-out groups. The gap is Seen − Novel before rounding; the two sets contain different questions.],
  (left, right, right, right), ([Type], [Novel], [Seen], [Gap]),
  widths: (1.9fr, 0.90fr, 0.90fr, 0.95fr),
  [TN Next event], [10.137], [10.396], [+0.259],
  [TC Current event], [22.433], [23.266], [+0.833],
  [DL Location], [33.579], [35.438], [+1.859],
  [DB Yes/no], [68.609], [71.800], [+3.191],
  [DC Count], [90.336], [91.004], [+0.668],
  [DO Other description], [43.888], [46.746], [+2.858],
  [CH How], [14.520], [16.102], [+1.582],
) <appendix-composition-types>

Table B7의 #link("../../../artifacts/sclab3/xattn-o-comp/results-report.json")[유형별 분할 평균]에서는 일곱 유형 모두 Seen이 높다. 그 폭은 후속 사건에서는 0.259점, 이진 질문에서는 3.191점이다. 이는 동일 모델이 *서로 다른* 문항 모집단에서 보인 차이이며, 문항을 고정한 채 조합만 바꾼 효과도 다른 시스템과의 차이도 아니다.

= Appendix C. 병합·메모리·선택 규칙의 민감도 <appendix-sensitivity>

*병합 구성.* SCoT [4]의 C1은 과제 벡터를 보관하고, C2는 층별 유사도에 따라 병합하며, C3은 충돌 방향을 투영한다. 전체 구성은 층의 깊이에 따른 안정화(C4)까지 적용한다. Table C1의 두 구현은 각각 저자 공개 병합 함수와 논문 수식의 별도 이식판이다. 둘 다 본 연구의 초기화·자료로 학습했으며, #link(<appendix-published>)[부록 E]의 저자 보고값과는 다르다.

#paper-table(
  [*Table C1. Final VQAv2 AP by SCoT merge configuration.* Pairs show the public implementation / equation-based reimplementation. C1 stores task vectors; C2 adds similarity weighting, C3 conflict projection, and Full adds depth-based stabilization. Standard AP covers ten types; Novel and Seen cover nine types over five equally weighted folds.],
  (left, right, right, right), ([Modules], [Standard], [Novel], [Seen]),
  widths: (0.85fr, 1.05fr, 1.05fr, 1.05fr),
  [C1], [48.102 / 48.102], [46.520 / 46.520], [48.258 / 48.258],
  [C1+C2], [48.264 / 48.400], [46.088 / 45.974], [47.921 / 47.936],
  [C1+C2+C3], [48.264 / 48.400], [46.088 / 45.974], [47.921 / 47.936],
  [Full], [47.614 / 47.802], [46.406 / 46.865], [47.830 / 47.717],
) <appendix-scot-components>

#link("../../../artifacts/yonsei-dc1/scot-remaining/watchdog/analysis.json")[구성별 실행 기록]에서 C2를 더한 공개 구현은 표준에서 0.162점 높아지지만 Novel에서는 0.432점 낮아진다. C3을 더해도 두 구현에서 표의 점수는 그대로다. 이것만으로 개별 가중치에 투영이 일어나지 않았다고 단정할 수 없다. 전체 행은 별도의 #link("../../../artifacts/yonsei-dc1/scot-full-standard/full-summary-2671705.json")[표준 기준 실행]과 #link("../../../artifacts/yonsei-dc1/scot-remaining/composition-full-summary-2684983.json")[조합 기준 실행]에서 가져왔다. 영상에서도 #link("../../../artifacts/yonsei-dc1/scot-remaining/nextqa-standard-matrix-full-summary-2692484.json")[표준 AP]는 공개 37.866, 수식 37.545이나, 조합 다섯 분할에서 측정한 쪽은 공개 구현뿐이다(Novel 40.428, Seen 41.457).

*재생 예산과 선택기 특징은 서로 다른 처치다.* VQAv2 공개 SCoT의 재생 예산별 모델은 각각 재학습했다. #link("../../../artifacts/yonsei-dc1/scot-remaining/watchdog/collected/2697517_23.json")[무재생]은 20,235회 갱신에서 BWT −0.379점, 1,000개와 5,000개는 각각 35,532회 갱신에서 +1.348점과 +2.860점이었다. 따라서 무재생 대비 차이에는 갱신 횟수의 차이도 포함된다. 반면 Figure 4의 Q/V 곡선은 재학습한 전문가가 아니다. 같은 특징 저장소의 앞부분만 사용해 선택기를 다시 맞췄다. #link("../results/figure2_memory_sensitivity.csv")[과제당 특징 수]가 VQAv2에서 100·300·500개이면 warm 단일 AP는 45.486·45.828·45.800으로 단조 증가하지 않는다. 영상에서는 12개에서 62개로 늘릴 때 33.256에서 34.476으로 높아졌다.

*검증에서 선택한 규칙은 시험에서 무엇을 바꾸는가.* Table C2는 기준 warm Q/V의 고정된 최종 전문가에서 점수 결합만 바꾼 결과다. 검증에서 단일과 84개 결합 규칙(토큰 점수 합·평균 × 가중치 7개 × 문턱값 6개)을 비교했고, 시험에서는 #link("../results/figure3_sensitivity.csv")[세 규칙]만 대조했다. 다만 보정 연구는 원점수 합을 쓴 시험에서의 손실을 관찰한 뒤 설계했으므로 독립적인 전향 검증은 아니다. 무보정은 릿지 점수에 토큰 로그확률 합을 가중치 1로 더하고 문턱값을 두지 않는다. 선택된 규칙은 이미지에서 합·가중치 1·문턱값 0.2, 영상에서 합·가중치 0.05·문턱값 없음이다.

#paper-table(
  [*Table C2. Validation selection and test-time use of the runner-up expert for warm Q/V.* Raw sum adds the answer's token log-probability sum to the router score without a gate. Cal. is the validation-selected rule. ΔAP is relative to top-1 on the same split. Need and Select are percentages of *all test questions* that require the runner-up's answer and that use it, respectively.],
  (left, left, right, right, right, right),
  ([Dataset], [Rule], [Val. ΔAP], [Test ΔAP], [Need (%)], [Select (%)]),
  widths: (0.96fr, 0.85fr, 0.83fr, 0.85fr, 0.78fr, 0.81fr),
  [VQAv2], [Top-1], [0.000], [0.000], [0.00], [0.00],
  [VQAv2], [Raw sum], [−0.588], [−0.428], [73.03], [16.80],
  [VQAv2], [Cal.], [+0.168], [+0.345], [19.97], [6.94],
  [NExT-QA], [Top-1], [0.000], [0.000], [0.00], [0.00],
  [NExT-QA], [Raw sum], [−1.156], [−0.487], [94.74], [44.22],
  [NExT-QA], [Cal.], [+0.234], [+0.266], [23.81], [5.13],
) <appendix-calibration>

특히 영상에서 문턱값이 없는 두 규칙의 차이는 로그확률 가중치다. 2위가 결합 점수로 역전할 여지가 있을 때만 두 번째 답을 생성하므로, 문턱값이 없어도 가중치가 달라지면 추가 호출률이 달라진다. 호출률은 실행시간이 아니다(비용 계측은 본문 Table 8). 이 결과는 기준 Q/V에서 얻었으며 Q/V+O의 보정량이나 지연시간으로 외삽하지 않았다.

#paper-table(
  [*Table C3. Replay budget and backward transfer (BWT) for SCoT on the standard VQAv2 test.* Budget counts stored replay examples; zero is a separately trained no-replay control. Steps count optimizer updates applied in each implementation. AP and BWT pairs show the public implementation / equation-based reimplementation.],
  (right, right, right, right), ([Budget], [Steps], [Final AP], [BWT]),
  widths: (0.76fr, 0.88fr, 1.23fr, 1.23fr),
  [#link("../../../artifacts/yonsei-dc1/scot-remaining/watchdog/collected/2697517_23.json")[0]], [20,235], [44.842 / 44.742], [−0.379 / −0.526],
  [#link("../../../artifacts/yonsei-dc1/scot-remaining/watchdog/collected/2697517_16.json")[1,000]], [35,532], [45.998 / 46.373], [+1.348 / +1.881],
  [#link("../../../artifacts/yonsei-dc1/scot-remaining/watchdog/collected/2697517_17.json")[2,000]], [35,532], [47.143 / 46.926], [+2.363 / +2.148],
  [#link("../../../artifacts/yonsei-dc1/scot-remaining/watchdog/collected/2697517_18.json")[3,000]], [35,532], [47.332 / 46.902], [+2.949 / +2.751],
  [#link("../../../artifacts/yonsei-dc1/scot-remaining/watchdog/collected/2697517_19.json")[4,000]], [35,532], [47.150 / 47.072], [+2.308 / +3.150],
  [#link("../../../artifacts/yonsei-dc1/scot-full-standard/full-summary-2671705.json")[5,000]], [35,532], [47.614 / 47.802], [+2.860 / +2.946],
) <appendix-replay-budgets>

Table C3에서 재생을 도입하면 무재생보다 15,297회 더 갱신하지만, 재생 예산을 1,000개에서 5,000개로 늘리는 동안 갱신 횟수는 변하지 않는다. 같은 35,532회 갱신에서도 예산이 3,000개에서 4,000개로 늘면 공개 구현의 AP는 0.182점 낮아지고 수식 이식판은 0.170점 높아진다. 적어도 이 두 예산 사이의 차이는 갱신 횟수의 증가로 설명되지 않으며, 사례를 더 저장한다고 두 구현이 같은 방향으로 변하지도 않았다.

= Appendix D. 같은 평가 규칙으로 본 개별 답변 <appendix-examples>

#link("../tables/supp_table8_qualitative.csv")[문항별 생성 기록]은 VQAv2 표준 물체 인식·G1 Novel 위치에서 각각 로더 순 첫 다섯 문항을, 영상에서는 유형별 첫 문항과 순서상 첫 다섯 추가 전문가 교체 사례를 저장했다. 다음은 그 안에서 고른 예시다. 층별 표본 수나 정오 비율을 추정하지 않는다.

*정답과 부분점수.* VQAv2 표준의 “Which room is this?”(262162011)에서 정답은 ‘bedroom’(1.0)이다. Cold와 단일 LoRA는 ‘living room’, warm의 단일·보정은 모두 ‘bedroom’을 냈다. 반면 “What is he on top of?”(262148002)에서는 네 조건이 모두 ‘skateboard’라고 답했다. 등록된 답과 점수는 ‘picnic table’ 1.0, ‘table’ 0.9, ‘skateboard’ 0.3이다. 이 응답은 오답도 만점도 아니며, 단순 문자열 일치 여부만으로 유형 평균을 재구성할 수 없다.

*보류 조합과 선택 실패.* G1 Novel의 “Where is the surfboard?”(394608001)는 ‘beach’와 ‘on beach’가 모두 1.0이며 네 조건이 낸 ‘beach’는 만점이다. 영상의 CW 문항 #raw("2403087559_1")은 바닥에 누운 여성에게 남성이 손을 얹는 이유를 묻고 정답은 ‘to massage’다. Warm 단일은 ‘to get the lady to hold her’, 보정은 2위 전문가의 ‘no’를 골랐다. 전문가를 바꾼 것만으로는 질문 유형에 맞는 답이나 의미상 옳은 답을 보장하지 않는다. 이 문항에는 정확한 WUPS 차이를 별도로 부여하지 않았다.

= Appendix E. 문헌 보고값과 실측 근거 <appendix-published>

#paper-table(
  [*Table E1. Author-reported NExT-QA scores, not local measurements.* Standard AP and forgetting are from Table 1 in each original paper; Novel and Seen AP are the means printed in its Table 2. ER is a baseline reported by Zhang et al.; the other rows are the authors' own methods.],
  (left, right, right, right, right),
  ([Source and method], [Std. AP], [Std. forgetting], [Novel AP], [Seen AP]),
  widths: (1.53fr, 0.71fr, 1.04fr, 0.85fr, 0.85fr),
  [Zhang et al. [2], ER], [30.55], [4.91], [32.20], [34.02],
  [Zhang et al. [2], VQACL], [32.27], [3.00], [34.22], [34.82],
  [Marouf et al. [3], QUAD], [31.70], [2.91], [33.21], [34.62],
  [Patel et al. [4], SCoT], [32.28], [−1.90], [33.94], [34.24],
) <appendix-literature>

Table E1은 #link("../../../papers/Zhang_VQACL_A_Novel_Visual_Question_Answering_Continual_Learning_Setting_CVPR_2023_paper.pdf")[VQACL 원표], #link("../../../papers/2502.04469v2-QUAD.pdf")[QUAD 지정 판본(v2)], SCoT 원문의 #link("../sources/pdf_audit/scot-p10.png")[Table 1]·#link("../sources/pdf_audit/scot-p11.png")[Table 2]에서 옮겼다. QUAD와 SCoT가 인용한 VQACL 영상 행은 표준 30.86, Novel 33.85, Seen 34.35로 Zhang 등의 원표와 다르다. VQACL과 QUAD 자신의 Novel도 인쇄 평균 34.22와 33.21에 비해 표시된 다섯 값을 재평균하면 34.320과 33.608이다. 표에는 인쇄값을 유지했다. #link("../sources/source_discrepancies.md")[판본·산술 대조]는 독립 반복이 아니며, WUPS와 조합 유형을 명시한 문헌이라도 실제 시험 문항과 채점기가 같다는 증거는 아니다. CL-MoE [8]의 LLaVA 기반 VQA, SMoLoRA [9]의 지시 이행, SEMA [10]의 ViT 분류는 학습 범위와 평가 단위가 달라 같은 점수표에 넣지 않았다.

*본문의 실측값을 추적하는 단위.* 본문 Tables 1–2는 #link("../results/run_metrics.csv")[단계별 평가 행렬의 요약], Table 3은 #link("../tables/table3_ablation.csv")[초기화·추론 정책 대조], Table 4는 #link("../results/task_routing_retention.csv")[유형별 선택·교체 횟수]와 #link("../tables/supp_table3_routing.csv")[전문가 지정 대조]에 근거한다. Tables 5–6의 영상 표준 대조에는 #link("../../../artifacts/yonsei-dc1/xattn-o-lr1e3-20261127/experiment-plan.md")[구조 대조 설계], #link("../../../artifacts/yonsei-dc1/xattn-o-lr1e3-20261127/evaluation/result-2985411/validation-selection.json")[검증 규칙], #link("../../../artifacts/yonsei-dc1/xattn-o-lr1e3-20261127/evaluation/result-2985411/comparison.json")[단계·유형별 점수]와 #link("../../../artifacts/yonsei-dc1/xattn-o-lr1e3-20261127/native-certificate.json")[최종 답 재적재 기록]이 있다. Table 7은 #link(<appendix-splits>)[부록 B]의 짝지은 조합 비교, Table 8은 #link("../tables/table4_efficiency.csv")[배치 처리량] 및 #link(<appendix-sensitivity>)[부록 C]의 호출 기록에 대응한다.

*학습률 대조의 범위.* #link("../../../artifacts/yonsei-dc1/first-task-cw-lr-20261126/report.md")[CW 단독 Q/V 검증]에서 학습률 10⁻⁴, 3×10⁻⁴, 10⁻³의 WUPS는 10.566, 11.626, 12.574였다. 별도 VQAv2 전체 과제열의 검증 AP도 #link("../../../artifacts/yonsei-dc1/ours-campaign/summary-2757546.json")[41.186], #link("../../../artifacts/yonsei-dc1/ours-campaign/summary-2758640.json")[45.286], #link("../../../artifacts/yonsei-dc1/ours-campaign/summary-2758643.json")[47.945]였다. 최저 학습률은 cold이고 나머지도 cold로 지정했지만 초기화 전체가 확인되지 않았으며, 높은 두 학습률의 시험 성적은 없다. 후속 영상 표준 Q/V+O에선 합·가중치 0.1·문턱값 0.2가 선택되어 검증 문항의 17.91%에서 2위를 호출했다. 이는 Table C2의 기준 규칙이 아니다. 영상 조합에서는 같은 학습률·장비의 Q/V 단독 대조가 없고, VQAv2에도 warm Q/V와 Q/V+O의 대응 시험 성적은 없다. 따라서 본문 Table 5의 통제된 구조 차이를 이 조건들에 적용할 수 없다.
