#import "../scripts/cvpr.typ": paper, paper-table

#show: paper.with(
  [망각이 작은 모델은 무엇을 배웠는가? 연속 시각 질의응답에서 과제별 전문가의 습득과 일반화],
  [초록],
  [
    질문 유형마다 전문가를 남겨 두면 이전 과제를 배울 때의 성능을 지키기 쉽다. 그러나 지켜 낸 점수가 애초에 높았는지는 망각 지표에 드러나지 않는다. 우리는 이미지와 영상에서 질문 유형을 차례로 학습하는 생성 모델을 대상으로, 각 유형을 처음 배운 직후와 전체 학습을 마친 뒤의 점수를 비교했다. VQAv2에서 마지막 검증 자료로 고른 전문가 선택 규칙을 이전 단계에도 소급 적용했을 때, 과제별 저랭크 전문가의 유형 평균은 습득 직후 46.036점, 최종 46.145점이었다. 반면 과거 사례를 재생한 모델은 50.221에서 47.843으로 떨어지고도 최종 점수가 더 높았다. NExT-QA에서는 전문가의 적응 범위를 디코더 교차 어텐션의 출력 투영까지 넓히자 같은 선택 규칙에서도 습득 점수가 올랐다. 조합을 달리한 다섯 분할에서 이 후속 모델을 기준 학습률의 사례 재생 및 가중치 병합 모델과 비교했다. 두 비교군을 모두 앞선 것은 학습한 조합의 평균에서였고, 보류한 조합에서는 두 비교군 사이였다.
  ],
  appendix: include "nextqa-results-appendix.ko.typ",
)

#show figure.caption: set text(size: 8pt)
#show figure.caption: set par(justify: false, leading: 0.32em)
#show figure.caption: set align(left)

= 서론

VQAv2에서 개수를 묻는 법을 익힌 모델이 뒤이어 색과 종류에 관한 질문을 배운다고 하자. 이후 모든 단계에서 개수 질문의 점수가 처음 그대로라면 이 유형의 망각은 없다. 하지만 처음부터 개수를 자주 틀렸다면, 잘 세다가 몇 문제를 잊은 모델보다 나을 이유는 없다. 실제로 마지막 검증 자료로 고른 전문가 선택 규칙을 이전 단계에도 소급 적용하면, 과제별 전문가의 유형 평균은 습득 직후와 마지막에 비슷했다. 반면 이전 사례를 다시 학습한 모델은 일부를 잊고도 최종 점수가 더 높았다. 이 차이는 *얼마나 잊었는가*보다 먼저 *어느 수준까지 배웠는가*를 물어야 한다는 것을 보여 준다.

질문 유형마다 가중치를 나누면 이 구분을 살펴볼 수 있다. 새 유형을 배워도 이전 전문가의 가중치는 바뀌지 않는다. 그렇다고 시스템의 답까지 고정되는 것은 아니다. 전문가가 늘어날 때마다 추론 시 선택할 수 있는 답의 출처도 달라지기 때문이다. 더구나 질문에 맞는 전문가를 찾았다고 해서 학습 때 세어 본 적이 없는 대상까지 잘 센다는 보장은 없다. VQACL [2]은 질문 유형과 시각 개념의 일부 조합만 학습에서 제외해 마지막 문제를 따로 시험할 수 있게 했다.

본 연구는 같은 생성기에서 새 유형의 습득, 후속 학습에 따른 점수 변화, 보류한 조합에 대한 일반화를 구분해 측정한다. 먼저 각 유형을 처음 학습한 시점부터 마지막 시점까지 추적해 전문가, 사례 재생, 가중치 병합의 점수 차이가 언제 생겼는지 찾는다. 이어 전문가의 초기값을 바꾸는 실험과 이미 학습한 전문가 중 답을 고르는 규칙만 바꾸는 실험을 나눈다. 끝으로 영상 질의응답에서는 전문가가 입력을 읽어 온 뒤 그 결과를 디코더에 전달하는 출력 투영까지 적응시키고, 변화가 특정 답 유형이나 익숙한 조합에 국한되는지 살핀다.

두 자료에서 공통된 것은 전문가의 점수가 습득 직후와 마지막에 비슷했다는 점이지, 처음부터 모든 비교군보다 낮았다는 점은 아니다. NExT-QA에서는 오히려 병합 모델이 전문가보다 낮게 출발해 이전 유형의 점수를 높이며 앞질렀다. 따라서 이 연구는 어떤 연속학습 방법이 보편적으로 우수한지를 묻지 않는다. 과제별 전문가가 보존한 점수의 출처와, 그 점수가 새로운 조합에도 이어지는 범위를 밝히는 것이 목적이다.

= 관련 연구

*같은 오답이 무엇을 뜻하는가.* VQAv2 [7]와 NExT-QA [1]는 각각 이미지와 영상에 관한 답을 요구한다. Zhang 등 [2]은 여기에 두 축을 도입했다. 질문 유형을 바꾸면서 이미 배운 유형을 다시 시험하면 보존을, 시각 개념은 알려 주되 특정 유형과 짝짓지 않으면 조합 일반화를 측정할 수 있다. 저자들이 함께 제안한 VQACL 모델은 질문과 시각 입력 각각에서 개별 표본의 특징과 여러 표본에 공통인 원형을 이용한다. 우리는 그 표현 학습법이 아니라 두 평가 축을 채택한다. SMoLoRA [9] 역시 답이 틀리는 경로를 나누지만 구분하는 대상은 다르다. 이미지의 내용을 맞혀도 요구한 형식으로 답하지 못할 수 있어, 여러 데이터셋을 잇는 시각 지시 학습에서 내용 이해와 지시 이행을 따로 평가하고 두 선택기로 LoRA를 조합한다. 여기서의 보류 대상은 답 형식이나 데이터셋이 아니라 *같은 데이터셋 안의 조합*이다.

*다음 과제를 위해 무엇을 남길 것인가.* 경험 재생(ER)은 이전 사례와 정답을 다시 학습에 사용한다 [2]. QUAD [3]는 이전 질문을 현재 시각 입력과 짝짓고 이전 모델의 응답 분포와 자기 어텐션을 증류한다. 과거 질문에 최근 유형의 답을 내는 오류에 착안한 설계다. SCoT [4]는 다른 길을 택한다. 초기 가중치에 대한 과제별 변화량을 구하고, 층마다 방향이 맞는지를 따져 충돌 성분을 조정하면서 하나의 모델로 병합한다. 따라서 나중에 배운 내용이 이전 유형의 답을 향상할 여지도 있다. 아래에서는 QUAD의 단계별 분석과 SCoT의 역방향 전이 분석처럼, 최종 평균 옆에 습득 직후와 이후의 변화를 놓고 읽는다.

*무엇을 공유하고 무엇을 선택할 것인가.* CL-MoE [8]는 LLaVA의 순방향 신경망에서 과제와 문항에 따라 전문가의 기여도를 정하고 그에 따라 모멘텀 갱신을 달리한다. 시험에서는 과제 번호도 추정한다. SEMA [10]는 클래스 증분 이미지 분류에서 ViT의 층별 표현 분포가 달라질 때만 어댑터를 추가하고 그 출력을 가중합한다. 우리는 이들과 달리 유형마다 전문가 하나를 남기는 단순한 규칙을 고정한다. 그래야 전문가를 새로 학습하는 문제와 이미 있는 전문가의 답을 고르는 문제를 따로 시험할 수 있다. CL-MoE의 LLaVA 기반 질의응답, SMoLoRA의 지시 이행, SEMA의 ViT 기반 분류는 설계를 비교하는 근거이지 아래 VL-T5 계열 실험과 점수를 직접 비교할 대상은 아니다.

= 연구 설계

== 학습한 질문과 학습하지 않은 조합

과제 하나를 질문 유형 하나로 정의한다. 학습할 때는 과제 경계를 알고, 각 유형 안에서 시각 개념을 다섯 그룹으로 나눠 차례로 제시한다 [2]. 시험에서는 유형이나 그룹 번호 없이 짧은 답을 생성한다. Figure 1 왼쪽의 *표준 평가*에서는 모든 유형이 다섯 그룹을 학습한다. 오른쪽 *조합 평가*에서 DC 행과 G2 열이 만나는 빈 원은 무엇을 보류했는지 보여 준다. 모델은 같은 행의 다른 네 그룹에서 개수를 세었고, 같은 열의 CW에서는 G2 대상을 보았다. 학습하지 않은 것은 개수 질문도 G2 대상도 아닌 *둘의 조합*이다.

#par(justify: false)[VQAv2의 유형 순서는 물체 인식, 위치, 판단, 상식, 개수, 행동, 색, 종류, 하위 범주, 인과다. NExT-QA에서는 #link("../sources/pdf_audit/vqas-p2.png")[공개 유형 정의]를 따라 CW(이유), TN(후속 사건), TC(현재 사건), DL(위치), DB(예·아니요), DC(개수), DO(기타 묘사), CH(방식) 순으로 학습한다.]

#figure(
  image("figures/fig1-problem.svg", width: 100%),
  numbering: none, supplement: none, gap: 4pt,
  caption: [*Figure 1. Training coverage on NExT-QA.* Standard training uses all five concept groups for every question type. In the illustrated compositional split, only the first type (CW) sees G2 during training.],
)

이 분할에서 첫 유형 이후의 G2 시험 문항을 *Novel*, 나머지 네 그룹의 시험 문항을 *Seen*이라 한다. Seen도 새 문항이며, 첫 유형에는 보류 조합이 없어 양쪽에서 제외한다. 보류 그룹을 바꿔 다섯 번 학습하고 분할마다 같은 최종 모델로 두 집합에 답한다. 두 집합의 문항이 다르기 때문에 Table 7에서는 빈 원과 채운 원의 점수를 바로 빼지 않고, 같은 쪽의 같은 문항에서 시스템을 비교한다.

== 습득 시점과 최종 시점

단계별 점수 행렬의 열 하나를 따라가면 한 유형이 처음 등장했을 때의 점수에서 시작해 마지막 단계의 점수에 이른다. 대각 원소, 즉 각 유형을 처음 학습한 직후 점수의 평균을 *습득*, 마지막 행에서 유형별 점수를 균등 평균한 값을 *최종 평균 성능*(AP)이라 한다. 이전 유형의 최종 점수에서 습득 직후 점수를 빼서 평균하면 *역방향 전이*(BWT)다. 반면 *망각*(Forget)은 각 유형에서 습득 직후부터 마지막 단계 직전까지의 최고점과 최종 점수의 차이(최고점 − 최종점)를 평균한다 [2, 4]. 두 변화량 모두 마지막에 배운 유형은 제외한다. 중간 최고점이 습득 직후 점수와 다르면 망각과 BWT는 부호만 바꾼 값이 아니다. 최종 점수가 이전 최고점을 넘으면 망각도 음수가 된다.

*문항 채점.* VQAv2에는 응답자들의 정답과 생성 답의 일치도를 반영하는 VQA 소프트 점수를 쓴다. NExT-QA에는 공개 VQACL 평가기의 우·팔머 의미 유사도(WUPS, 0–100점)를 쓴다. NExT-QA 원 논문 [1]은 개수와 이진 질문에 완전일치를 적용했지만, 공개 구현의 해당 분기는 #raw("CC")와 #raw("CB")를 검사한다. 우리 자료의 코드는 DC와 DB이므로 두 유형도 주지표에서는 WUPS로 채점된다. 완전일치로 다시 채점한 진단은 따로 보고한다.

*평균의 분모.* NExT-QA 표준 AP₈은 여덟 유형 전체, 표준 AP₇은 DB를 제외한 일곱 유형(8,590문항)의 평균이다. 조합 평가에서는 첫 유형 CW가 빠지므로 DB를 포함하면 AP₇, 더 제외하면 AP₆이다. 한 분할의 Seen에서는 유형 안에서 네 그룹의 점수를 문항 수로 가중해 소수 둘째 자리로 반올림한다. 그 뒤에는 Novel과 Seen 각각에서 유형을 균등 평균하고 다섯 분할도 균등 평균한다. 부록 A는 이 분모와 문항 단위 선택 정확도의 분모를 구분한다.

= 과제별 전문가와 비교 조건

== 전문가를 학습하는 범위

VL-T5 [5] 계열의 인코더·디코더로 질문과 시각 입력에서 답 텍스트를 생성한다. 사전학습 가중치는 T5-base의 텍스트 부분에만 쓰고 시각 모듈은 별도로 초기화한다. 전문가 모델에서는 공유 텍스트 본체를 고정하고 유형마다 시각 모듈과 저랭크 적응 가중치(LoRA [6])를 보관한다. LoRA는 고정한 선형 투영에 두 저랭크 행렬의 곱으로 표현한 변화량을 더한다.

Figure 2 위쪽 화살표는 학습 시 복사를 뜻한다. 새 유형의 전문가는 직전 전문가의 적응 가중치에서 시작하지만(warm), 이후에는 새 사본만 갱신한다. Table 3의 cold 대조에서는 시각 모듈은 그대로 넘기고 질의·값 투영(Q/V)의 LoRA만 새로 초기화한다. 비확장 대조는 하나의 LoRA를 줄곧 갱신한다.

기본 전문가는 인코더 12층과 디코더 12층의 자기 어텐션, 그리고 디코더 교차 어텐션의 Q/V 투영 72개를 적응시킨다. 후속 NExT-QA 실험은 디코더가 인코더에서 읽어 온 정보를 *어떻게 변환해 다음 계산에 넘기는지*도 새 유형에 맞출 수 있게 한다. 이를 위해 디코더 12층의 교차 어텐션 출력 투영에만 LoRA를 더한다(Q/V+O). 키 투영이나 자기 어텐션의 출력은 바꾸지 않는다.

#figure(
  image("figures/fig2-method.svg", width: 100%),
  numbering: none, supplement: none, gap: 4pt,
  caption: [*Figure 2. Training and selecting task-specific experts.* A warm start copies the previous expert; only the new expert is updated. At inference, the top-ranked expert answers first. The calibrated rule requests a second answer only if it can win. In a Q/V+O bank, both experts have output adapters.],
)

두 구조 모두 랭크 8, 스케일 계수 α = 16이다. 전문가 하나의 LoRA 파라미터는 Q/V 884,736개, Q/V+O 1,032,192개로 16.7% 늘어난다. 시각부를 포함하면 한 단계에서 각각 2,466,048개와 2,613,504개를 학습한다. 공유 본체를 제외하고 여덟 전문가를 보관하는 데에는 각각 19,728,384개와 20,908,032개의 파라미터가 필요하다.

== 과제 번호 없이 답을 고르는 방법

Figure 2 아래쪽에서는 학습한 가중치를 섞는 대신 *어느 전문가의 답을 반환할지* 정한다. 학습 그래프에서 분리한 시각·질문 특징으로 과제별 비중이 같은 릿지 회귀 선택기를 학습한다. 시험에서는 과제 번호를 주지 않으며 릿지 1위가 먼저 답을 생성한다. *단일 선택*(top-1)은 여기서 끝난다. *보정*은 릿지 점수에 가중한 답 토큰 로그확률(합 또는 평균)을 더한다. 문턱값이 있으면 1·2위 릿지 점수 차가 그보다 작아야 2위를 검토한다. 문턱값이 없어도 2위가 결합 점수에서 역전할 여지가 있어야 점선을 따라 두 번째 답을 생성한다. 두 정책 모두 탐욕 탐색으로 최대 20토큰을 생성한다. 이 점선의 비용은 Table 8에서, 과제 번호를 예외적으로 알려 주는 진단은 Table 4에서 다룬다.

같은 전문가 집합에 단일 선택과 보정을 적용해 *추론 규칙만* 바꾼 짝비교를 얻는다. 단일 선택과 보정 84종(집계법 2종 × 가중치 7종 × 문턱값 설정 6종) 중 마지막 단계의 검증 유형 평균이 가장 높은 규칙을 택한다. 동점이면 두 번째 호출이 적은 규칙을 택한다. 조합 평가에서는 첫 유형 이외의 보류 그룹 검증 문항도 제외한다. 시험 전에 분할별 규칙을 확정하되, 이전 단계의 보정 점수에도 이 최종 규칙을 소급 적용한다. 따라서 습득·망각은 단계별로 정책을 정한 온라인 성적이 아니다. 부록 C에서 선택한 규칙과 고정 규칙의 시험 결과를 비교한다.

== 자료, 비교군 및 통제 범위

VQAv2는 Karpathy 분할의 Faster R-CNN 영역 특징을 사용한다. 공개 로더의 유효 문항 수는 학습 537,503개, 검증 23,719개, 시험 23,461개다. 표준과 조합(G1–G5)의 시드는 66666이다. 조합의 기본 모집단은 첫 유형을 뺀 아홉 유형이고, 문헌 대응 분석에서는 #link("../sources/pdf_audit/vqas-p1.png")[VQACL 보충자료 §A]에 따라 위치·개수·행동·색·종류·하위 범주만 평균한다. NExT-QA는 영상당 16구간의 2,048차원 움직임 특징을 사용한다. 자유 생성 과제의 유효 문항 수는 37,231개, 5,289개, 9,085개다. 시각 개념 80종을 16종씩 나눈 G0–G4를 쓰며 표준 시드는 10, 조합 시드는 다섯 분할 모두 6666이다. 분할을 달리하는 것은 난수를 달리해 같은 실험을 반복하는 것과 다르다.

비교군도 같은 생성기와 T5-base 텍스트 가중치에서 출발한다. Vanilla는 재생 없이 전체 가중치를 순차 학습한다. ER은 QUAD 공개 코드의 사례 재생을 같은 모델과 로더에 이식해 증류 없이 전체 가중치를 갱신한다. ‘공개 SCoT’는 우리가 전체 가중치를 학습한 뒤 저자의 공개 병합 함수를 적용한 시스템으로 원 논문의 점수가 아니다. 별도의 논문 수식 이식판과는 부록 C에서 비교한다. ER과 공개 SCoT는 VQAv2에서 최대 5,000개, NExT-QA에서 최대 500개의 재생 사례 참조를 보관한다. 전문가는 정답을 재생하지 않지만 선택기용 특징을 과제당 각각 500개, 62개까지 저장한다.

전문가는 허용된 시각 그룹마다 세 번씩 학습한다. AdamW, 학습 배치 80, 평가 배치 100, 준비 학습 비율 0.1, 기울기 노름 상한 5, BF16을 사용하고 그룹 경계에서 최적화기와 학습률 일정을 재시작한다. 기본 학습률은 10⁻⁴, 후속 영상 실험의 학습률은 10⁻³이다. 두 조건에서 얻은 점수를 섞어 구조의 효과를 계산하지 않는다.

후속 *표준* 실험에서는 Q/V와 Q/V+O의 배치 순서, 표적 답안 표본, 1,449회 갱신 시점별 학습률이 일치했다(40개 그룹을 총 120회 순회). 출력 투영의 추가 효과는 이 두 구조를 단일 선택에 고정해 비교한다. ER과 공개 SCoT도 같은 10⁻³을 쓰지만 재생을 포함해 각각 2,385회 갱신했다. 후속 *조합* 실험에서는 전문가가 10⁻³, 비교군이 10⁻⁴다. ER은 RTX 3090, 공개 SCoT와 Q/V+O는 L40S에서 학습했다. 따라서 조합에서는 학습을 마친 시스템의 답을 비교할 수 있을 뿐 O 투영의 효과를 분리할 수 없다.

= 결과

== 망각이 작은 전문가의 최종 점수가 낮은 이유

Table 1의 표준 AP와 망각은 같은 질문에 답하는 두 지표가 아니다. VQAv2에서 Q/V 보정은 ER보다 덜 잊고도(0.028 대 2.671) 최종 AP는 1.698점 낮았다. 반대로 두 자료 모두에서 재생 없는 Vanilla보다는 Q/V 보정의 표준 AP가 높았다. 같은 생성기·평가기에서도 비교군에 따라 순서가 바뀐다. 그 차이를 보존 능력만으로 설명할 수 있는지 Table 2에서 습득 시점까지 거슬러 올라간다.

#paper-table(
  [
    #strong[Table 1. Standard and compositional benchmarks.] Base learning rate: 10⁻⁴. VQAv2 uses VQA soft scores (10 standard / 9 compositional types); NExT-QA uses WUPS (8 / 7). Novel and Seen AP average five folds. Both Q/V policies use the same warm experts. Fgt. = standard forgetting; cal. = calibrated.
  ],
  (left, left, right, right, right, right),
  ([Dataset], [System], [Std. AP ↑], [Fgt. ↓], [Novel AP ↑], [Seen AP ↑]),
  widths: (1.12fr, 1.20fr, 0.85fr, 0.81fr, 0.88fr, 0.88fr),
  [VQAv2], [Vanilla], [44.595], [6.662], [44.842], [45.983],
  [VQAv2], [ER], [47.843], [2.671], [47.027], [48.580],
  [VQAv2], [public SCoT], [47.614], [0.193], [46.406], [47.830],
  [VQAv2], [Q/V top-1], [45.800], [0.148], [45.631], [47.143],
  [VQAv2], [Q/V cal.], [46.145], [0.028], [45.822], [47.290],
  [NExT-QA], [Vanilla], [33.743], [6.695], [37.078], [38.396],
  [NExT-QA], [ER], [37.371], [3.332], [40.569], [40.935],
  [NExT-QA], [public SCoT], [37.866], [−0.903], [40.428], [41.457],
  [NExT-QA], [Q/V top-1], [34.476], [0.282], [36.609], [37.380],
  [NExT-QA], [Q/V cal.], [34.742], [0.058], [37.111], [37.644],
)

Figure 3의 대각선을 따라가면 *다른 유형*을 각각 처음 배웠을 때의 점수가 나온다. Table 2의 습득 열은 이 점수들의 평균이다. 반대로 Figure 3의 물체 인식 열만 아래로 따라가면 *같은 유형*에서 ER은 35.58→34.74, Q/V 보정은 30.36→30.86이다. 전문가는 첫 점수를 지켰지만 ER의 출발점에도 이르지 못했다. 오른쪽 Avg의 연속 두 행을 빼면 망각이 되지 않는다. 가령 ER의 2단계 Avg 34.97에는 물체 인식 33.93과 새로 배운 위치 36.01이 함께 들어간다.

VQAv2에서 ER과 Vanilla는 새 유형을 평균 50점 이상으로 습득했지만 이후의 하락은 ER에서 작았다(Table 2). NExT-QA에서는 공개 SCoT가 오히려 Q/V보다 낮은 31.990점에서 출발해 이전 유형의 점수를 평균 6.716점 높이며 앞질렀다. 전문가가 ER과 벌린 격차는 습득 시점에 이미 있었고, 공개 SCoT와의 격차는 후속 학습에서 생겼다.

#paper-table(
  [#strong[Table 2. Acquisition and retention on standard tests.] Acquisition (Acq.) averages the diagonal; final AP averages the last row. Forgetting (Fgt.) and backward transfer (BWT) exclude the last type. Calibrated Q/V (cal.) applies the final validation rule retrospectively.],
  (left, left, right, right, right, right),
  ([Dataset], [System], [Acq. ↑], [Final AP ↑], [Fgt. ↓], [BWT ↑]),
  widths: (1.12fr, 1.20fr, 0.88fr, 0.88fr, 0.83fr, 0.93fr),
  [VQAv2], [Vanilla], [50.402], [44.595], [6.662], [−6.452],
  [VQAv2], [ER], [50.221], [47.843], [2.671], [−2.642],
  [VQAv2], [public SCoT], [45.040], [47.614], [0.193], [+2.860],
  [VQAv2], [Q/V cal.], [46.036], [46.145], [0.028], [+0.121],
  [NExT-QA], [Vanilla], [38.699], [33.743], [6.695], [−5.664],
  [NExT-QA], [ER], [40.183], [37.371], [3.332], [−3.214],
  [NExT-QA], [public SCoT], [31.990], [37.866], [−0.903], [+6.716],
  [NExT-QA], [Q/V cal.], [34.645], [34.742], [0.058], [+0.111],
)

#figure(
  image("figures/fig3-heatmap.svg", width: 100%),
  numbering: none, supplement: none, gap: 4pt,
  caption: [*Figure 3. VQAv2 standard test scores by training stage.* Outlines mark acquisition; blank gray cells are unavailable, not zero. Avg is the unweighted mean over question types learned so far. Panel (b) applies the final-stage validation rule retrospectively. The #link("../figures/figure1_performance_heatmap.svg")[archived heatmap] also shows Vanilla and public SCoT.],
)

== 새 전문가의 초기값과 이미 학습한 답의 선택

Table 3에서 cold와 warm의 단일 선택 행은 같은 규칙으로 답을 고른다. 달라진 것은 Figure 2의 새 전문가가 어느 Q/V에서 학습을 시작했는가다. 영상에서 cold(19.962)는 하나의 LoRA를 계속 갱신한 모델(24.716)에도 뒤지지만, warm(34.476)은 앞선다. 복사 여부에 따른 표준 AP 차이는 영상에서 14.514점, 이미지에서 5.688점이다. 전문가 수를 늘렸다는 사실만으로 이 차이를 설명할 수 없다.

#paper-table(
  [#strong[Table 3. Q/V initialization and answer selection.] Each pair is VQAv2 / NExT-QA. AP and forgetting (Fgt.) use the standard test; Novel AP averages five folds over 6 / 7 types. Single LoRA has only one fold per dataset. Cal. = calibrated; raw sum adds unscaled sequence log probability to the ridge score without a margin gate.],
  (left, right, right, right),
  ([Setting], [Std. AP ↑], [Fgt. ↓], [Novel AP ↑]),
  widths: (0.92fr, 1.11fr, 1.03fr, 1.11fr),
  [Single LoRA], [36.624 / 24.716], [10.372 / 11.789], [—],
  [Cold top-1], [40.112 / 19.962], [0.336 / 0.542], [35.570 / 7.712],
  [Cold cal.], [40.633 / 21.015], [0.299 / 0.638], [36.820 / 9.643],
  [Warm top-1], [45.800 / 34.476], [0.148 / 0.282], [43.599 / 36.609],
  [Warm cal.], [46.145 / 34.742], [0.028 / 0.058], [43.813 / 37.111],
  [Warm raw sum], [45.372 / 33.988], [0.158 / −0.012], [43.119 / 35.709],
)

반면 Table 3의 warm 세 행은 같은 전문가가 낸 답 가운데 하나를 고르는 방식만 바꾼다. 검증 보정은 두 자료에서 모두 단일 선택보다 높지만, 릿지 점수에 답의 로그확률 합을 가중치 1로 더하고 문턱값을 두지 않은 규칙(raw sum)은 오히려 낮다. 두 번째 답을 검토하는 것 자체가 이득은 아니다. Table C2는 후보를 추가로 생성한 비율과 최종 선택을 바꾼 비율을 구분한다.

#paper-table(
  [#strong[Table 4. Router input versus answer quality.] Same warm Q/V experts, standard test. AP averages types; route accuracy (Acc., %) counts final-stage questions assigned to the expert for their true type.],
  (left, right, right, right, right),
  ([Router input or rule], [VQAv2 AP], [Acc. (%)], [NExT-QA AP], [Acc. (%)]),
  widths: (1.44fr, 1fr, 0.85fr, 1.15fr, 0.85fr),
  [Question + vision], [45.800], [89.32], [34.476], [91.01],
  [Question only], [45.871], [89.67], [34.544], [92.00],
  [Vision only], [32.849], [13.54], [19.959], [13.77],
  [Random], [29.867], [10.00], [19.088], [11.98],
  [True task ID], [46.058], [100.00], [34.950], [100.00],
)

Table 4에서는 보정을 끄고 단일 전문가를 지정하는 정보만 바꿨다. 질문만으로도 두 자료에서 유형 선택 정확도는 기본 입력과 비슷한 반면, 시각 특징만 주면 14% 미만으로 떨어졌다. 어느 행에서나 답을 내는 전문가의 인코더는 질문과 시각 입력을 *모두* 본다. 따라서 질문만으로 답하는 BlindQA의 성적이 아니다. NExT-QA에서는 실제 배치 때 알 수 없는 정답 유형을 주어도 AP가 0.474점만 높아져 ER과의 격차가 남았다. 해당 유형 전문가를 고르는 것과 문항의 정답을 보고 가장 좋은 답을 고르는 것은 다르다.

== 디코더 교차 어텐션의 출력 투영을 학습하면 무엇이 달라지는가?

Table 5에서 구조의 효과를 분리하는 것은 Q/V와 Q/V+O의 *두 단일 선택 행*이다. 10⁻³에서 학습 순서와 추론 규칙을 고정하고 출력 투영을 더하자 습득은 38.525에서 38.918로 높아졌다. 망각도 0.124에서 0.250으로 늘었지만 최종 AP₈은 0.283점 높아졌고, DB를 빼도 격차는 0.263점이다. 즉 구조 대조의 이득은 덜 잊어서 생긴 것이 아니다.

#paper-table(
  [
    #strong[Table 5. Adaptation scope and policy on standard NExT-QA.] All systems use a learning rate of 10⁻³. AP₈ averages WUPS over all types; AP₇ excludes DB. Compare the top-1 rows to isolate the output adapter. Acq. = acquisition; Fgt. = forgetting; cal. = calibrated; BWT = backward transfer.
  ],
  (left, right, right, right, right, right),
  ([System / policy], [AP₈ ↑], [AP₇ ↑], [Acq. ↑], [Fgt. ↓], [BWT ↑]),
  widths: (1.53fr, 0.9fr, 0.9fr, 0.9fr, 0.85fr, 0.95fr),
  [ER], [36.493], [31.823], [39.960], [3.962], [−3.962],
  [public SCoT], [37.841], [33.508], [37.008], [−0.139], [+0.953],
  [Q/V top-1], [38.443], [33.228], [38.525], [0.124], [−0.094],
  [Q/V cal.], [38.615], [33.426], [38.521], [0.004], [+0.107],
  [Q/V+O top-1], [38.726], [33.491], [38.918], [0.250], [−0.220],
  [Q/V+O cal.], [#strong[38.830]], [#strong[33.607]], [38.866], [0.092], [−0.040],
)

모델마다 추론 규칙을 다시 고르면 Q/V 대비 Q/V+O의 증가분은 AP₈ 0.216점, AP₇ 0.181점이다. 여기에는 구조뿐 아니라 선택 규칙의 변화도 들어 있다. 같은 +O 전문가에서 보정만 적용한 차이는 각각 0.104점과 0.116점이지만, DB를 뺀 공개 SCoT와의 순서는 이 차이로 뒤집힌다. 단일 선택에서는 0.017점 뒤졌고 보정하면 0.099점 앞섰다.

그렇다면 보정한 Q/V+O와 공개 SCoT의 격차는 어느 유형에서 나오는가? Table 6에서 DB 495문항은 전체 9,085문항의 일부지만 유형 균등 평균에서는 1/8을 차지한다. DB의 7.221점 차이를 8로 나눈 0.903점이 전체 0.989점의 대부분이다. 나머지 유형의 순기여는 0.087점이다. 현재 사건에서 앞선 2.828점과 기타 묘사에서 뒤진 2.919점이 상쇄되기 때문이다. 이 분해는 *두 시스템*의 격차를 설명하지, Table 5에서 분리한 +O 자체의 이득이 DB에 집중됐음을 보이지 않는다.

#paper-table(
  [
    #strong[Table 6. Sources of the standard NExT-QA gap.] Final WUPS by question type. Δ is calibrated Q/V+O minus public SCoT; Δ / 8 gives the type’s contribution to the AP₈ gap in Table 5.
  ],
  (left, right, right, right, right),
  ([Question type], [Test items], [public SCoT], [Q/V+O calibrated], [Δ]),
  widths: (1.6fr, 0.84fr, 0.88fr, 1.05fr, 0.85fr),
  [CW Why], [3,333], [11.977], [13.041], [+1.064],
  [TN Next event], [1,399], [8.883], [10.720], [+1.837],
  [TC Current event], [1,165], [21.137], [23.966], [+2.828],
  [DL Location], [482], [33.663], [31.804], [−1.859],
  [DB Yes/no], [495], [68.173], [75.394], [+7.221],
  [DC Count], [365], [91.794], [91.726], [−0.068],
  [DO Other description], [672], [50.158], [47.239], [−2.919],
  [CH How], [1,174], [16.943], [16.753], [−0.190],
)

마지막 방식(CH) 과제를 학습하는 동안에도 차이가 생겼다. 공개 SCoT에서는 이미 배운 기타 묘사(DO)와 위치(DL) 점수가 각각 5.753점과 3.629점 올랐다. 같은 기간 Q/V+O 보정의 변화는 +0.009점과 −0.046점에 그쳤다. 반면 CH는 마지막에 처음 배우므로, 이 유형의 최종 격차는 전적으로 습득 시점의 차이다.

*채점 기준과 학습률.* DB에서 나타난 차이가 의미 유사도에만 의존한 것은 아니었다. 고정한 생성 답을 소문자·공백 정규화해 기본 또는 추가 공개 정답과 대조한 결과, Q/V+O 보정과 공개 SCoT는 DB 495문항 중 각각 356개와 321개를 정확히 맞혔다. 개수(DC)에서는 365문항 중 160개와 162개였다. DB를 제외하고 DC만 완전일치로 바꾸면 나머지 여섯 유형의 WUPS를 포함한 격차는 +0.099점에서 +0.031점으로 작아진다.

같은 학습률을 썼다고 두 방법이 각자 가장 유리한 조건에서 겨룬 것도 아니다. 10⁻⁴에서 10⁻³으로 높이면 표준 AP₈이 ER에서는 37.371에서 36.493으로 낮아지고 Q/V 보정에서는 34.742에서 38.615로 높아진다. DB 제외 AP₇로 보면 후속 Q/V+O 보정은 33.607로, 10⁻³의 공개 SCoT보다 높지만 10⁻⁴의 공개 SCoT(33.630)보다 0.023점 낮다.

== 학습한 조합에서의 차이는 보류한 조합에도 남는가?

조합 평균은 어떤 유형을 포함하느냐에 따라서도 달라진다. 같은 기준 Q/V 보정의 VQAv2 Novel이 아홉 유형에서는 45.822점(Table 1), 문헌에 대응하는 여섯 유형에서는 43.813점(Table 3)이며, G4와 G5의 순서도 바뀐다.

Table 7은 Figure 1의 빈 원에 해당하는 Novel끼리, 채운 원에 해당하는 Seen끼리 *같은 문항에 답한 시스템*을 비교한다. DB를 포함한 Seen에서 Q/V+O 보정은 ER보다 1.173점, 공개 SCoT보다 0.650점 높았다. DB를 빼거나 단일 선택만 써도 두 비교군보다 높은 평균을 유지했다. 표준 구조 대조와 달리 여기서는 학습률도 시스템마다 다르다.

#paper-table(
  [
    #strong[Table 7. NExT-QA on held-out and seen combinations.] AP₇ excludes the first type (CW); AP₆ also excludes DB. Each fold uses one final model for both sets; all five folds have equal weight. Base learning rates (LR) differ by system.
  ],
  (left, right, right, right, right, right),
  ([System / policy], [Base LR], [Novel AP₇], [Novel AP₆], [Seen AP₇], [Seen AP₆]),
  widths: (1.69fr, 0.71fr, 0.94fr, 0.94fr, 0.94fr, 0.94fr),
  [ER], [10⁻⁴], [#strong[40.569]], [35.751], [40.935], [36.128],
  [public SCoT], [10⁻⁴], [40.428], [#strong[35.928]], [41.457], [36.828],
  [Q/V+O top-1], [10⁻³], [40.424], [35.727], [41.974], [37.039],
  [Q/V+O calibrated], [10⁻³], [40.500], [35.816], [#strong[42.107]], [#strong[37.159]],
)

Novel에서는 같은 결론이 나오지 않았다. DB를 포함하면 Q/V+O 보정(40.500)은 ER(40.569)과 공개 SCoT(40.428) 사이에 있다. DB를 빼면 여전히 두 방법 사이이지만, 이번에는 ER보다 0.064점 높고 공개 SCoT보다 0.112점 낮다. 실제 어느 쪽을 앞섰는지가 분모에 따라 바뀐다. 이 결과는 보류 조합에서 일관된 우위를 찾지 못했다는 뜻이지 세 시스템이 동등하다는 검정 결과는 아니다.

어느 대상을 보류했는지도 중요하다. DB 포함 Novel에서 Q/V+O 보정은 공개 SCoT보다 G0에서 1.38점 높고 G2에서는 1.86점 낮았다(Table B4). 같은 두 분할의 Seen에서는 모두 높았다(Table B5). Q/V+O 보정 자체의 분할 평균은 일곱 유형 모두에서 Seen이 Novel보다 높지만(Table B7), 이는 같은 문항에서 조합만 바꾼 짝비교가 아니다. 부록 B에서 과제 순서를 바꾼 대조를, 부록 D에서 실제 문항의 답을 확인할 수 있다.

Seen 평균이 높아도 이전 유형이 후속 학습의 도움을 더 많이 받은 것은 아니다. 다섯 분할에서 일곱 유형을 평가한 Q/V+O 보정의 BWT는 Novel +0.072점, Seen +0.024점에 그친 반면, 공개 SCoT에서는 각각 +7.825점, +8.544점이었다.

== 보정에 드는 추론 비용과 메모리 예산

Figure 2의 점선을 허용한 대가는 Table 8에서 같은 자료의 두 행을 비교하면 드러난다. 같은 전문가의 답을 보정해 얻은 표준 AP 이득은 VQAv2 +0.345점, NExT-QA +0.266점이었다. 두 번째 답을 생성한 문항은 약 20–24%에 그쳤지만 배치 처리량은 두 자료 모두 절반 아래로 떨어졌다. 예컨대 영상에서 추가 호출률은 23.81%지만 실제 2위를 고른 비율은 5.13%다(Table C2). 어느 쪽도 Table 4의 유형 선택 정확도는 아니다.

#paper-table(
  [#strong[Table 8. Standard AP and batched decoding cost.] Same warm Q/V experts, one RTX 3090. Time per question (ms/Q) is inverse throughput (Q/s). Second calls count test questions that required a second answer. Cal. = calibrated.],
  (left, left, right, right, right, right),
  ([Dataset], [Policy], [AP ↑], [ms/Q ↓], [Q/s ↑], [Second calls]),
  widths: (1.11fr, 0.74fr, 0.87fr, 0.84fr, 0.85fr, 0.96fr),
  [VQAv2], [Top-1], [45.800], [3.30], [303.0], [0],
  [VQAv2], [Cal.], [46.145], [7.44], [134.4], [4,684],
  [NExT-QA], [Top-1], [34.476], [3.24], [308.4], [0],
  [NExT-QA], [Cal.], [34.742], [8.80], [113.6], [2,163],
)

시간은 VQAv2 1,000문항, NExT-QA 800문항을 정책마다 세 번 측정한 값이다. 추가 호출의 분모는 이 계측 표본이 아니라 각각 전체 시험 23,461문항, 9,085문항이다. 개별 요청의 지연시간이나 Q/V+O의 실행시간을 측정한 것은 아니다.

Figure 4(a, b)는 같은 초기화의 전문가를 고정한 채 선택기에 주는 과제별 특징 목록을 앞에서부터 더 길게 쓴다. 영상의 warm 단일 선택 AP가 12개에서 62개로 갈 때 33.256에서 34.476으로 오른 것은 전문가를 다시 학습한 결과가 아니다. 반면 (c)는 총 재생 사례 수마다 SCoT를 다시 학습한다. 무재생은 20,235회, 양의 예산은 모두 35,532회 갱신했다(Table C3). 같은 횟수에서도 공개 SCoT의 AP는 3,000개에서 4,000개로 늘 때 47.332에서 47.150으로 낮아졌다. 곡선은 단조롭지 않으며 과제별 특징 한 개와 재생 사례 한 개를 같은 저장·학습 비용으로 보아서는 안 된다.

#figure(
  image("figures/fig4-sensitivity.svg", width: 100%),
  numbering: none, supplement: none, gap: 4pt,
  caption: [*Figure 4. Standard AP and forgetting by budget.* (a, b) The top-1 router uses longer per-task cache prefixes on a fixed expert bank for each initialization. (c) SCoT trains separately at each total replay budget; zero is a separate replay-off control. Features are not replay items. Lines guide the eye between measured positive budgets. Vertical scales vary by panel. One seed per dataset; no uncertainty bands.],
)

= 논의 및 결론

과제별 전문가를 평가할 때는 가중치를 그대로 보관했다는 사실보다 *어떤 성능을* 보관했는지가 중요하다. 기준 실험에서 전문가는 처음 배운 수준을 잘 지켰다. 그러나 ER은 새 유형을 더 높은 수준으로 습득했고, 공개 SCoT는 낮은 출발점에서도 이후 과제로 이전 답을 개선했다. NExT-QA에서 출력 투영을 추가해 얻은 표준 점수의 증가는 망각 감소보다 습득 향상에 해당했다. 그 결과만으로 낯선 조합에 대한 성능까지 예측할 수는 없다. 조합 평가에서 완성된 시스템을 비교했을 때, 두 비교군을 동시에 앞선 평균은 Seen에 국한됐다.

*해석의 한계.* 출력 투영의 추가와 보정은 앞선 시험 결과를 본 뒤 설계한 탐색적 대조다. 규칙은 검증 자료에서 골랐지만 가설을 독립 시험에서 확인한 것은 아니다. 후속 영상 조합에는 같은 학습률·장비의 Q/V 단독 대조가 없고, VQAv2에서도 warm Q/V와 Q/V+O의 시험 성적을 직접 비교하지 않았다. 본문 대조는 자료별 기준 과제 순서와 조건별 시드 하나에 한정되며 보류 그룹 다섯 개로 시드 분산을 추정할 수 없다. 부록 E는 실측 근거와 별도로 VQACL·QUAD·SCoT의 문헌값을 제시한다. 이 결과는 연산량과 탐색 예산을 맞춘 방법 간 순위가 아니라, 습득·이후 변화·조합의 친숙도를 나눠야 드러나는 학습 경로의 차이를 보여 준다.

#heading(numbering: none)[참고문헌]

#enum(
  [Junbin Xiao, Xindi Shang, Angela Yao, Tat-Seng Chua. #link("https://openaccess.thecvf.com/content/CVPR2021/html/Xiao_NExT-QA_Next_Phase_of_Question-Answering_to_Explaining_Temporal_Actions_CVPR_2021_paper.html")[NExT-QA: Next Phase of Question-Answering to Explaining Temporal Actions]. CVPR, 2021, 9777–9786.],
  [Xi Zhang, Feifei Zhang, Changsheng Xu. #link("https://openaccess.thecvf.com/content/CVPR2023/html/Zhang_VQACL_A_Novel_Visual_Question_Answering_Continual_Learning_Setting_CVPR_2023_paper.html")[VQACL: A Novel Visual Question Answering Continual Learning Setting]. CVPR, 2023.],
  [Imad Eddine Marouf, Enzo Tartaglione, Stéphane Lathuilière, Joost van de Weijer. #link("https://openaccess.thecvf.com/content/ICCV2025/html/Marouf_Ask_and_Remember_A_Questions-Only_Replay_Strategy_for_Continual_Visual_ICCV_2025_paper.html")[Ask and Remember: A Questions-Only Replay Strategy for Continual Visual Question Answering]. ICCV, 2025.],
  [Anand Patel, Moloud Abdar, Biplab Banerjee. #link("https://doi.org/10.1007/978-3-032-37013-6_3")[SCoT: Similarity-Guided, Conflict-Aware Task Consolidation for Continual VQA]. ECCV, 2026. #link("https://media.eventhosts.cc/Conferences/ECCV2026/pdfs/6213.pdf")[학회 원문].],
  [Jaemin Cho, Jie Lei, Hao Tan, Mohit Bansal. #link("https://proceedings.mlr.press/v139/cho21a.html")[Unifying Vision-and-Language Tasks via Text Generation]. ICML, 2021.],
  [Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, Weizhu Chen. #link("https://iclr.cc/virtual/2022/poster/6319")[LoRA: Low-Rank Adaptation of Large Language Models]. ICLR, 2022.],
  [Yash Goyal, Tejas Khot, Douglas Summers-Stay, Dhruv Batra, Devi Parikh. #link("https://arxiv.org/pdf/1612.00837.pdf")[Making the V in VQA Matter: Elevating the Role of Image Understanding in Visual Question Answering]. CVPR, 2017.],
  [Tianyu Huai, Jie Zhou, Xingjiao Wu, Qin Chen, Qingchun Bai, Ze Zhou, Liang He. #link("https://openaccess.thecvf.com/content/CVPR2025/papers/Huai_CL-MoE_Enhancing_Multimodal_Large_Language_Model_with_Dual_Momentum_Mixture-of-Experts_CVPR_2025_paper.pdf")[CL-MoE: Enhancing Multimodal Large Language Model with Dual Momentum Mixture-of-Experts for Continual Visual Question Answering]. CVPR, 2025.],
  [Ziqi Wang, Chang Che, Qi Wang, Yangyang Li, Zenglin Shi, Meng Wang. #link("https://openaccess.thecvf.com/content/ICCV2025/papers/Wang_SMoLoRA_Exploring_and_Defying_Dual_Catastrophic_Forgetting_in_Continual_Visual_ICCV_2025_paper.pdf")[SMoLoRA: Exploring and Defying Dual Catastrophic Forgetting in Continual Visual Instruction Tuning]. ICCV, 2025.],
  [Huiyi Wang, Haodong Lu, Lina Yao, Dong Gong. #link("https://openaccess.thecvf.com/content/CVPR2025/html/Wang_Self-Expansion_of_Pre-trained_Models_with_Mixture_of_Adapters_for_Continual_CVPR_2025_paper.html")[Self-Expansion of Pre-trained Models with Mixture of Adapters for Continual Learning]. CVPR, 2025.],
)
