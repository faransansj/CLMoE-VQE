# 실험 근거 감사: 두 데이터셋 기준 실험과 NExT-QA 출력 LoRA 후속 실험

**판정:** [현재 원고](nextqa-results-paper.ko.typ)는 NExT-QA 후속 실험에서는 이미 유형별·분할별 결과와 망각을 보여 준다. 얇은 쪽은 그보다 앞선 **두 데이터셋 기준 실험**이다. 표 2만 보면 낮은 AP가 새 과제를 덜 잘 배워서인지, 나중에 잊어서인지, 추론 정책 때문인지 분간하기 어렵다. 새 학습 없이 이 세 질문을 구분할 수 있다. 반면 **조합 조건에서 O 투영 자체의 효과**, **시드를 바꿔도 유지되는 차이**, **같은 초기화에서 VQACL·QUAD보다 우수하다는 주장**은 보유 결과로 판정할 수 없다.

## 판정 기준과 원문

- **COVERED-IN-MANUSCRIPT**: 해당 범위의 결과가 현재 원고의 표 또는 본문에 나온다. 문헌 인쇄값을 소개한 경우에는 ‘문헌’으로 표시했다. **AVAILABLE-BUT-UNUSED**: 원고 밖에 수치와 근거가 있다. **NOT-RUN**: 지목한 조건의 완료 결과가 확인되지 않는다. 실패·미인증은 0점이 아니다. 원문 실험 전체와 그중 재현한 일부는 서로 다른 행으로 분리했다. 다른 방법으로 같은 종류의 분석을 한 경우는 ‘대응 분석’이지 원 실험 재현이 아니다.
- 출처 약칭과 쪽수는 **각 PDF의 물리 쪽수**다. **V** = [Zhang 등, CVPR 2023](../../../papers/Zhang_VQACL_A_Novel_Visual_Question_Answering_Continual_Learning_Setting_CVPR_2023_paper.pdf), **Vs** = [공식 보충자료](https://openaccess.thecvf.com/content/CVPR2023/supplemental/Zhang_VQACL_A_Novel_CVPR_2023_supplemental.pdf). **Q** = [Marouf 등, 지정 arXiv v2](../../../papers/2502.04469v2-QUAD.pdf)이며 ICCV 판본의 쪽수로 바꾸지 않았다.
- **S** = [Patel 등, ECCV 2026 학회 PDF](https://media.eventhosts.cc/Conferences/ECCV2026/pdfs/6213.pdf), **Ss** = [Springer 공식 보충자료](https://static-content.springer.com/esm/chp%3A10.1007%2F978-3-032-37013-6_3/MediaObjects/714158_1_En_3_MOESM1_ESM.pdf). `papers/`에는 SCoT PDF가 없었다. 학회판 및 보충 PDF의 로컬 열람 사본 SHA-256은 각각 `895b39aa315543add6ec302e5890fb5367afcc1c7cc3d8631d6a058338d28924`, `05dedc5a865b570b22629cd49a37e54861714ce909fde424b230aa5df8b8d027`이다. [원문 표 이미지·판본 차이](../sources/source_discrepancies.md)도 남아 있다.
- **N** = [Xiao 등, CVPR 2021 원문](https://openaccess.thecvf.com/content/CVPR2021/papers/Xiao_NExT-QA_Next_Phase_of_Question-Answering_to_Explaining_Temporal_Actions_CVPR_2021_paper.pdf), **Ns** = [공식 보충자료](https://openaccess.thecvf.com/content/CVPR2021/supplemental/Xiao_NExT-QA_Next_Phase_CVPR_2021_supplemental.pdf). `papers/`에 없지만 원고 참고문헌을 통해 원문을 확인했다. N은 데이터셋 논문이지 연속학습 논문이 아니다.
- 동료의 `/tmp/experiment_inventory_matrix.md`·`.json`을 색인으로 사용했다(488개 설계·평가·아카이브·시도 행, **488회 학습이 아님**). 아래 수치는 링크한 표·행렬·실행 JSON을 대조한 것만 썼다. [로컬 행렬→원본 대응표](../results/table_matrix_sources.json), [실험 계약](experiment_protocol.md). 동일 bank의 추론 규칙·Seen/Novel·DB 포함/제외·옛 표의 재전사는 반복 실험이 아니다.

## 1. 어떤 평가를 비교하는가

|항목|원문에서 확인한 프로토콜|이 원고에 적용할 때의 경계|
|---|---|---|
|두 수준의 과제열|V §§3.1–3.3 pp.3–4, 그림 2; Vs §A pp.1–3 표 1–4; Q §§15–16 pp.17–19 표 7–10; Ss §2.1 pp.5–8 표 2–5. VQAv2 순서: Recognition→Location→Judge→Commonsense→Count→Action→Color→Type→Subcategory→Causal. NExT-QA: CW→TN→TC→DL→DB→DC→DO→CH. 각 언어 과제 안에서 80개 시각 개념을 5그룹으로 나누며, 첫 언어 과제에서는 모든 그룹에 노출한다. 이후 같은 보류 그룹을 바꾸어 5회 훈련·평가한다.|표준: 10/8유형. 로컬 조합: 첫 유형을 뺀 **9/7**유형. V와 S 보충자료가 명시한 VQA 조합 대상은 위치·개수·행동·색·종류·하위범주의 **6**유형, NExT는 CW 제외 **7**유형. Q는 5그룹을 설명하나 Q 표 2의 유형 분모·실제 채점 코드를 그 사실로 확정할 수 없다.|
|입력·학습|V §5.1 p.6; Q §4.1 pp.5–6; S §5 p.9: 이미지 Faster R-CNN 36영역, 비디오 I3D ResNeXt-101 16구간, 인코더/디코더 각 12층·12헤드, Adam, 과제당 3 epoch, batch 80, 시작 LR 10⁻⁴. V 프로토타입 α/β=0.5/0.3; Q λ=0.5, 과거 **질문만**; S 병합 α 범위 [0.08,0.45], 후기 인코더·초기 디코더 제한. 기본 replay는 VQAv2 5,000 / NExT 500.|로컬은 T5-base **텍스트 가중치** 보존·BF16. 방법에 따라 학습 가능 파라미터·재생·업데이트 수가 다르다. 기본 공개 SCoT, 논문 수식 이식 SCoT, 원문 SCoT는 서로 다른 출처다. Ours의 과제당 500/62는 router **특징 벡터**이며 정답 학습용 재생 슬롯이 아니다.|
|지표·반복|V §3.3 p.4, Q §4.1 p.6, S §5 pp.9–10: 최종 과제 균등평균 AP; 과거 최고(마지막 단계 제외)−최종의 평균 Forget/AF. S의 BWT는 최종−습득 직후(마지막 과제 제외); Vs §C.2 pp.3–4는 과제별 BWT. Vs §A와 Ss §2.1은 VQAv2 정답 일치, NExT WUPS를 기술한다. 세 본 실험에서 수치 seed나 독립 seed 반복 수는 확인되지 않는다. Ss 표 8의 SD는 **순서 간** SD다.|로컬 VQA soft score, NExT native WUPS. VQA 표준/조합 seed 66666, NExT 표준 10/조합 6666. AP와 BWT를 서로 대용하지 않는다. 폴드 간 범위는 제시할 수 있으나 seed 오차막대·유의성으로 쓰지 않는다. 최종 검증으로 고른 규칙의 과거 단계 곡선은 소급 평가다.|
|NExT의 원래 평가|N §§3.1–3.3 pp.2–4, 표 1: 영상 단위 무작위 7:1:2 분할, 최종 영상 3,870/570/1,000; 5지선다 34,132/4,996/8,564문항, 자유 생성 37,523/5,343/9,178문항. 독립 seed 반복·CL 순서·객체 보류 fold 없음. N §4 pp.4–5: 생성 WUPS, **binary/count는 정확도**; 표 7은 시험 절반에 두 참조 답 중 높은 점수.|본 원고는 VQACL의 자유 생성 분할 37,231/5,289/9,085. 공개 VQACL 코드의 완전일치 분기는 `CC/CB`여서 여기의 `DC/DB`도 주지표에서는 WUPS. 문항별 가중 평균과 과제 균등 AP 역시 다르다. 원 데이터셋의 수치와 직접 감산하지 않는다.|

## 공통 실험

본편과 보충자료는 **한 논문**으로 세었다. 아래 표는 네 논문 중 둘 이상이 같은 질문을 다룬 실험을 모은 것이다. 위치는 위에 연결한 PDF의 물리 쪽수다. 판정은 [현 원고(표 1–10)](nextqa-results-paper.ko.typ)를 기준으로 하며, 뒤의 논문별 장부와 편집 제안은 표 3–6이 추가되기 전의 기록이다. 같은 평가를 우리 방법에 적용한 결과와 원 저자 방법을 같은 조건에서 다시 학습한 결과를 구별한다.

|공통 실험|원문 위치와 공통점·차이|우리 판정과 근거 또는 빠진 조건|
|---|---|---|
|두 데이터셋의 순차학습 기준 비교와 망각|V·Q 표 1 p.6, S 표 1 p.10: VQAv2·NExT-QA 각각 표준/Novel의 최종 AP와 Forget(AF). Vanilla·EWC·MAS·ER·DER·VS 등을 비교한다. N 표 3–7 pp.5–7도 여러 방법을 비교하지만 비순차 QA로, 망각은 측정하지 않는다.|**COVERED-IN-MANUSCRIPT**: 원고 표 1은 NExT 문헌값, 표 2·4·7은 로컬 표준 AP와 망각([M], [O]). **AVAILABLE-BUT-UNUSED**: 로컬 Vanilla와 기준 조합의 망각([M], [F]). **NOT-RUN**: 동일 사전학습 초기화의 EWC/MAS/DER/VS/VQACL/QUAD 행([비교군별 결측](missing_experiments.md)).|
|5-fold Novel/Seen 조합 일반화|V·Q 표 2 p.7, S 표 2 p.11: 보류할 시각 그룹을 바꾸어 다섯 과제열을 학습하고 분할마다 미학습 조합과 학습한 조합의 AP를 짝지어 보고한다. 다섯 seed가 아니다. Vs §A pp.1–2와 Ss §2.1 pp.5–8은 VQA의 조합 대상이 6유형임을 명시한다. Q 표 2만으로 구현의 분모까지 단정하지 않는다.|**COVERED-IN-MANUSCRIPT**: 기준 양 자료 표 2·5, VQA 6유형/9유형 구분, NExT 후속 표 9–10([F], [G], [H]). **NOT-RUN**: NExT SCoT 수식 이식 5-fold, 후속과 같은 LR·장비의 NExT Q/V-only 5-fold. 공개 SCoT의 인증된 5-fold나 기준 LR의 Q/V는 이 결측이 아니다.|
|Joint/offline 참조 상한|V·Q 표 1 p.6, S 그림 2 p.3·표 1 p.10: 모든 과제의 학습 자료에 함께 접근하는 비순차 기준. S의 VQA 표준 Joint 41.32는 V·Q의 인쇄값 51.64와 다르다. SCoT가 Joint를 넘기도 하므로 수학적 상한은 아니다. N의 비순차 QA는 같은 CL 계약의 Joint 행이 아니다.|**NOT-RUN**: 양 자료의 동일 초기화·분할·채점기에서 학습한 로컬 Joint(표준 및 보류 조합). [문헌의 유형별 행][T]이나 task-ID/정답 oracle로 대신할 수 없다.|
|재생 용량에 따른 성능|V 그림 4 p.8, Q 그림 5–6 p.8, S 그림 5a p.14: VQA 1천–5천, NExT 100–500에서 예산을 바꾸어 학습한다. V는 표준 및 Group-1 Novel AP/Forget, Q·S는 AP를 그린다. Q 그림 6은 각 용량에서 무작위/객체 일치 **질문** 선택도 비교한다. 저장 질문과 영상 포함 사례는 같은 바이트 수가 아니다.|**COVERED-IN-MANUSCRIPT**: §4.4의 VQA 공개 SCoT 표준 0/5천 두 점. **AVAILABLE-BUT-UNUSED**: VQA 공개·수식 이식 SCoT 1천–5천 전체 곡선([R], [W], [S0]). **NOT-RUN**: 특히 **NExT ER/우리 방법의 100·200·300·400·500 예산 대응 비교**, NExT SCoT의 용량 곡선. ER의 500 한 점은 sweep이 아니다. 우리 방법은 답 학습용 replay가 없으며 [R]의 12–62개/과제는 고정 모델에서 선택기 특징을 줄인 결과다. 둘을 비교하려면 무엇을 같은 예산으로 볼지 먼저 정해야 한다.|
|제안 방법의 구성요소 기여|V 표 3 p.7: NExT 표준·Group-1에서 SS 제거/SI 제거/통합 SI/full. Q 표 3–4 p.7: 양 자료 표준에서 QR만/ACD만/둘 다 및 증류 손실 변형. S 표 3 p.12: 양 자료 표준·조합에서 C1 과제 벡터→C2 유사도→C3 충돌 투영→C4 층별 제한. 공통은 요소를 바꾼 대조이지 제거하는 요소가 아니다. Ns 표 1 p.2의 다섯 HGA 디코더는 비순차 검증의 구조 비교다.|**COVERED-IN-MANUSCRIPT**: 우리 방법의 단일/확장·cold/warm·추론 규칙(표 3, [A]), 표준 Q/V 대 +O(표 7, [O]), §4.4의 VQA SCoT 공개 방식 일부. **AVAILABLE-BUT-UNUSED**: VQA 양 구현의 C1부터 full까지 표준·조합 전체([W], [S0]). **NOT-RUN**: V의 SS/SI 대조, Q의 QR/ACD 대조, NExT SCoT C1–C4 전 단계. 원고 표 3을 세 방법의 재현으로 세지 않는다.|
|학습 계수의 민감도|V 그림 5 p.8: NExT 프로토타입 갱신 α·β. Q §12 그림 9 p.16: VQA 증류 손실의 λ. S 표 5 p.14: 양 자료의 병합 계수 범위. 각 방법의 계수를 바꿔 성능 변화를 보는 질문만 같다. optimizer 학습률이나 추론 보정 문턱값과는 다르다.|**AVAILABLE-BUT-UNUSED**: VQA SCoT의 네 α 범위([W], [S0]); 우리 추론 규칙의 검증 격자는 [C]로 별도 제시 가능. **NOT-RUN**: VQACL α·β, QUAD λ, NExT SCoT의 네 α 범위.|
|학습 과정·안정성/가소성·역방향 전이|V 그림 6 p.8은 현재까지 배운 유형의 단계별 AP, Vs 그림 1 p.4는 VQA의 이전 유형별 BWT. Q 그림 4 p.8·그림 10 p.20과 S 그림 4 p.13·Ss 그림 4 p.12는 단계×평가 과제 행렬이다. S는 BWT도 표시한다. 최종 AP, 최고점 대비 망각, 습득 직후 대비 변화는 다른 지표다.|**COVERED-IN-MANUSCRIPT**: 원고 표 4·7의 습득/AP/망각/BWT, §6의 후속 조합 BWT. **AVAILABLE-BUT-UNUSED**: [단계별 곡선][Y], [원행렬][X], [VQA SCoT 전체 전이행렬](../../../artifacts/yonsei-dc1/scot-remaining/full-transfer-2685040.json). **NOT-RUN**: 동일 조건의 FT/QR/QUAD 전체 행렬 세트. 평가하지 않은 미래 과제를 0으로 채우지 않는다.|
|과제 순서 민감도|V 그림 6 p.8은 NExT **Vanilla**의 CW/DL/TN 시작 세 순서에서 누적 AP를 비교한다. Ss 표 8–9 p.13은 양 자료 **SCoT**의 원순·역순·쉬움→어려움·그 역순·교차 순서와 최종 AP/AF. 공통 처치는 순서 변경이지 seed 반복이 아니다.|**AVAILABLE-BUT-UNUSED**: [인증된 Q/V 원순·역순](../tables/supp_table5_task_order.csv)은 VQA cold/warm 및 NExT cold의 단일 선택까지. **NOT-RUN**: NExT warm 역순과 역순 보정의 인증 결과, V의 Vanilla 세 순서 및 Ss의 SCoT 다섯 순서 전체.|
|최종 질문 유형별 성능|Vs 표 5–6 p.4, Ss 표 6–7 p.9는 CL 최종 표준 시험의 10/8유형, Q 표 6 p.17은 LLaVA-7B의 VQA 10유형이다. N 표 6–7 p.7은 **비순차** 생성 QA의 인과/시간/묘사 세 계열별 **검증/시험**이다(선택형은 표 4–5 pp.6–7). N은 binary/count에 정확도, 표 7은 일부 문항에 두 정답 중 높은 WUPS를 쓴다. 열을 세분한다는 것만 같고 AP 분모·채점법은 다르다.|**COVERED-IN-MANUSCRIPT**: NExT 후속 표 8의 여덟 유형([O]). **AVAILABLE-BUT-UNUSED**: [T]의 기준 두 자료 전체 유형, [O]에서 계산 가능한 원고 시험분할의 문항가중 C/T/D(§2.4). N 표 7의 숫자를 재현한 것이 아니다.|
|방법별 파라미터·저장·계산 비용|Q §11 pp.15–16은 영상·질문·답 저장 대 질문만 저장의 복잡도와 GPU 메모리를 구분한다. Ss §1.3 표 1 pp.4–5는 파라미터 수 P와 replay 크기 M에 따른 메모리·과제당 계산 차수(예: SCoT 메모리 `O(3P + M)`)를 비교한다. 두 문헌 모두 동일 하드웨어의 실측 시간표가 아니다.|**COVERED-IN-MANUSCRIPT**: §3의 Q/V 대 +O 학습·저장 파라미터/선택기 바이트, §4.5·표 6의 VQA Q/V 대 공개 SCoT 파라미터/peak 및 양 자료 Q/V의 정책별 시간([E], [C]). **NOT-RUN**: 같은 조건의 QUAD 포함 저장·활성 메모리 및 +O의 추론 시간 대조. 한 방법의 시간과 다른 방법의 이론 차수를 감산하지 않는다.|
|다른 backbone에서의 방법 검증|Q §13 표 5–6 pp.16–17: VQA에서 BLIP-2 및 LLaVA-7B로 QUAD 검증. S 표 7A–B p.15: 같은 VQA LLaVA-7B에서 SCoT와 재생·층 선택 대조. LLaVA-7B가 실제 공통 backbone이다. N 표 4·그림 4 pp.6–7은 문장/영상 특징 교체이지 같은 CL backbone 검증이 아니다.|**NOT-RUN**: 해당 VQA LLaVA-7B에서 같은 조건의 QUAD·SCoT·우리 방법 실측. [외부 backbone 표](../tables/supp_table6_external_backbones.tex)는 문헌 전사로만 사용 가능하다.|
|문항별 예측의 정성 비교|Vs 그림 2 p.5는 VQA 표준·Novel의 제안법 대 표현 제거 모델, Ss 그림 1–3 pp.10–11은 같은 VQA 문항에서 단계별 SCoT 대 QUAD, N 그림 5 p.8·Ns 그림 6 p.4는 선택형과 생성 답을 비교한다. 개별 문항의 실패 원인을 살피는 방식만 같다.|**AVAILABLE-BUT-UNUSED**: [K]에 정답·문항 ID와 우리 방법별 최종 예측이 있다. **NOT-RUN**: 같은 문항의 SCoT/QUAD 단계별 답 또는 N의 두 응답 형식 짝비교. 최종 예시 몇 개로 망각률을 추정하지 않는다.|

### 필수 후속(승인 필요)

- **NOT-RUN — 실행·생략·축소 전에 승인:** 우선 NExT 예산별 ER/우리 방법 및 SCoT, 동일 조건 Joint, VQACL·QUAD와 NExT SCoT의 구성요소 대조, 미완료 순서·조합 대조가 남는다. 계수·외부 backbone·비용·단계별 분석의 빠진 조건도 위 표에 명시했다. 문헌 전사나 다른 조건 한 점으로 공통 실험 전체의 완료를 선언하지 않는다.
- **AVAILABLE-BUT-UNUSED — 새 학습 없이 추가 가능:** VQA SCoT의 중간 용량·전체 구성·계수 표, 인증된 역순 단일 선택, 기준 유형별 점수·단계 곡선, 문항 사례. 원고에 이미 실린 0/5천 대조·표 3–8의 해당 결과와 구분한다.

## 2. 원문 실험별 대응 장부

### 2.1 VQACL (V, Vs)

|실험·위치|판정|현재 근거 또는 정확히 비어 있는 조건|
|---|---|---|
|§5.2 표 1–2 pp.6–7: Joint, Vanilla, EWC, MAS, ER, DER(Dark Experience Replay), VS, VQACL. 표 1 양 데이터 표준·Novel AP/Forget; 표 2 두 데이터의 DER/VS/ER/VQACL 5쌍 Novel/Seen 및 ΔER. NExT 문헌 평균과 로컬 대응 평가|COVERED-IN-MANUSCRIPT|원고 표 1의 **문헌** ER 30.55/4.91, VQACL 32.27/3.00(표준 AP/Forget); 표 2의 **로컬** ER·SCoT·Q/V, 표 5–6의 NExT 후속 5-fold. V 표 2의 인쇄 34.22와 표시 fold 재평균 34.320의 차이를 이미 명시했다.|
|같은 표의 Vanilla 하한, VQA의 문헌 대응 6유형 및 기준 fold별 결과|AVAILABLE-BUT-UNUSED|[표준 행렬 지표][M]: 로컬 Vanilla VQA 44.595/6.662, NExT 33.743/6.695. [Native 조합][F]: Vanilla Novel/Seen 44.842/45.983, 37.078/38.396. [6유형과 5개 fold][G]: VQA warm 보정 Novel/Seen **43.813/45.590**, native 9유형 **45.822/47.290**. 발표 VQACL VQA 표준/Novel AP는 38.77/35.40(V 표 1); 초기화·채점 동일성 주장 없이 별도 문헌 열에만 사용.|
|같은 초기화에서 EWC/MAS/DER/VS/VQACL 및 offline Joint|NOT-RUN|두 자료에서 같은 데이터·점수·가중치 계약의 완료 행이 필요하다. 문헌 Joint VQA 51.64(개별 과제 점수 평균은 41.316), NExT 35.92를 로컬 상한처럼 쓰지 않는다. [비교군 선정·결측](missing_experiments.md).|
|§5.3 표 3 p.7: NExT 표준 및 **Group-1** Novel, SS 제거/SI 제거/하나로 합친 QV-SI/full|NOT-RUN|원문 표준 AP 15.07/30.55/31.88/32.27, Group-1 AP 15.49/31.86/32.35/35.50. 해당 표현·프로토타입을 실제로 바꾼 실행이 필요. 로컬 cold/warm이나 +O가 이 표의 재현은 아니다.|
|§5.3 그림 4 p.8: ER/DER/VS/VQACL replay, VQA 1천–5천, NExT 100–500, 표준 및 Group-1 Novel의 AP/Forget|NOT-RUN|위 네 방법 × 양 자료의 전 용량 학습이 없다. 아래 SCoT의 VQA 표준 예산 결과와 우리 router prefix 결과는 **다른** 실험이다.|
|그림 5–6 p.8: NExT α,β 각각 {0.1,0.3,0.5,0.7,0.9}와 표준/Group-1 AP; Vanilla의 첫 과제 CW/DL/TN 세 순서, 단계별 AP|NOT-RUN|해당 프로토타입 계수 sweep, 동일 Vanilla의 세 순서가 필요. 로컬 역순 일부는 §3의 별도 진단. 그림 5는 학습률 sweep이 아니다.|
|Vs §C.1–2 pp.3–4 표 5–6·그림 1: 10/8개 유형별 표준 최종 점수, VQA 5천 replay에서 ER/DER/VS/VQACL의 과제별 BWT. **NExT 후속 최종 유형표**라는 분석 형태|COVERED-IN-MANUSCRIPT|원고 표 4에서 공개 SCoT 대 +O 보정 여덟 유형을 이미 제시한다. 표 3에 습득·Forget·평균 BWT, 본문에 마지막 단계 DL/DO 변화도 있다. 이 정보는 신규 결과가 아니다.|
|같은 분석 형태를 **기준 실험 두 자료**에 적용|AVAILABLE-BUT-UNUSED|[로컬 유형별 표][T]: VQA count/color에서 Q/V 보정 **41.370/55.470**, ER 37.220/50.160, 공개 SCoT 38.010/51.250. NExT DL/DO는 Q/V **26.121/38.668**, ER 34.859/45.743, 공개 SCoT 35.491/48.314. [단계별 원행렬][X]에서 습득−최종을 분리할 수 있다(§3).|
|Vs §C.3 pp.3–5 그림 2: VQA 표준·Novel에서 제안법/표현 제거 baseline의 사례. 우리 방법의 대응 사례|AVAILABLE-BUT-UNUSED|[문항별 기록][K]: 표준 ID `262162011`, 참조 `bedroom`, cold/single `living room`, warm hard/cal `bedroom`; Novel G1 `394608001`, 참조 `beach/on beach`, 네 정책 모두 `beach`. 저장 순서로 고른 5+5문항. 원저자 모델의 답이라고 쓰지 않는다.|

V는 replay 용량·프로토타입 계수·순서를 다루지만, 별도의 pretrained 대형 backbone, wall-clock/latency 표, 예측 보정 계수 또는 task-ID oracle sweep을 제시하지 않는다. Joint는 미래 과제도 함께 학습한 비순차 참조다.

### 2.2 QUAD (Q)

|실험·위치|판정|근거 또는 공백|
|---|---|---|
|§4.2 표 1 p.6, 표 2 p.7: V의 비교군에 QUAD 추가. 이미지+질문 대 질문만, 표준/Novel AP·Forget 및 5-fold Novel/Seen|COVERED-IN-MANUSCRIPT|원고 표 1의 NExT **문헌** 31.70/2.91, Novel/Seen 33.21/34.62. 인쇄 33.21, 표시 fold 재평균 33.608, Q §4.2 본문 33.85는 다르다. 로컬 대응 평가는 원고 표 2·5–6이며 같은 초기화의 QUAD 행은 아니다.|
|표 1 대응 **scratch** VQA 표준의 QUAD 수식 이식과 ER|AVAILABLE-BUT-UNUSED|[원시 아카이브·행렬 해시 및 수치](../tables/supp_table7_scratch_pilots.csv): ER **37.748/5.711**, QUAD `paper_acd` **39.049/6.430**(AP/Forget). 공개 loss와 수식 이식이 다르고, QUAD full은 새 프로세스 reload 미확인([기록](../../../docs/benchmarks.md)). 표 2의 pretrained 기준 비교군에 끼우지 않는다.|
|QUAD pretrained 동일 계약의 양 데이터 표준/5-fold, NExT `paper_acd` 대응|NOT-RUN|지정 초기화·정규화 attention CE·질문-only 저장을 보존한 해당 실행이 필요. VQA scratch 한 행으로 채울 수 없다.|
|§5 표 3–4 p.7: QR 단독/ACD 단독/둘 다, QR+L1 / 비대칭 ReLU-L1 / 정규화 attention CE. VQA·NExT 표준 AP/Forget|NOT-RUN|원문 QR만 **30.72/29.04**, ACD만 13.34/13.24, 둘 다 39.25/31.70(각각 VQA/NExT AP). scratch full 이외에 이 loss들을 바꾼 대응 세트가 필요하다.|
|그림 4 p.8·§17 그림 10 p.20: FT/QR/QUAD의 VQA·NExT 과제×단계 점수|NOT-RUN|해당 세 방법·같은 계약의 전체 행렬, 특히 학습 전 과제 열이 필요. 로컬 [단계 곡선][Y]은 대응 분석이며 미측정 미래 셀을 0으로 채워 같은 그림을 만들지 않는다.|
|그림 5–6 p.8: 두 자료에서 ER/DER/VS/VQACL/QUAD replay 1천–5천/100–500 AP; QUAD의 random 대 object-matched 질문 선택|NOT-RUN|동일 QUAD 예산별 재학습·질문 선택 대조가 필요. SCoT replay 및 router 특징 예산은 대체물이 아니다.|
|그림 2 p.2·§14 p.17: count→action(yes/no)→color, 유형당 10문항의 답 집합 이탈/혼동; §10 그림 7–8 pp.14–15: 세 attention 목적의 entropy 변화와 cross-attention coherence|NOT-RUN|각각 제한 답 집합·3과제 비교 및 attention map 쌍이 필요. 보정 후 전문가 변경이나 답 정확도는 attention drift가 아니다.|
|§12 그림 9 p.16: VQA λ 민감도(최대 AP는 λ=0.5); §13 표 5–6 pp.16–17: BLIP-2 Vanilla/VQACL/GaB 두 방식/QUAD, LLaVA-7B Vanilla/VQACL/CL-MoE/QUAD의 10유형 AP|NOT-RUN|QUAD 목적 가중치(optimizer LR 아님)별 실행과 각 backbone의 **동일 QUAD** 결과가 필요. 원문 BLIP-2 50.27/1.04, LLaVA QUAD AP 44.16은 문헌값. 별도 Protocol B의 Ours는 같은 방법 또는 평가 계약이 아니다.|
|§11 pp.15–16: 저장 복잡도 O(N·(I+Lq+La)) 대 O(N·Lq); 이미지 로드 감소가 전체 GPU 메모리의 5% 미만이라는 기술|NOT-RUN|동일 QUAD에서 저장/활성 메모리를 분해한 직접 측정은 확인되지 않음. 이 논의는 원저자의 ms/query 또는 GPU-hour 벤치마크가 아니다. 우리 시스템 실측은 §3.5.|

Q는 주결과에서 max-past Forget을 쓰며 별도의 평균 BWT 표·온라인 보정·다중 seed·LR sweep은 제시하지 않는다. 표 7–10은 유형별 표본 수/시각 그룹 정의이지 성능 ablation이 아니다.

### 2.3 SCoT (S, Ss)

|실험·위치|판정|근거 또는 공백|
|---|---|---|
|§5 표 1 p.10·표 2 p.11: V/Q 비교군, 양 데이터 표준/Novel AP·AF, G1–5 Novel/Seen|COVERED-IN-MANUSCRIPT|원고 표 1 NExT 문헌 표준 32.28/−1.90, Novel/Seen 33.94/34.24. 표 2 양 자료 **공개 helper** 기준 실측. NExT 공개 조합은 [후속 인증][H]의 5/5(40.428/41.457); 옛 표의 0/5를 현재 결측으로 되돌리면 안 된다.|
|공개 helper와 논문 수식 이식을 분리한 기존 full 비교|AVAILABLE-BUT-UNUSED|[M]·[F]·[W]: VQA public/paper 표준 47.614/47.802, Novel 46.406/46.865, Seen 47.830/47.717. NExT 표준 37.866/37.545. 논문 수식 이식이 항상 높지 않다.|
|NExT 수식 이식 5-fold 조합|NOT-RUN|해당 variant의 인증된 5개 fold가 필요. 공개 helper의 후속 5개는 수식 이식 결과가 아니다.|
|§6 표 3 p.12: C1(task vector), +C2(유사도), +C3(충돌 투영), +C4(depth cap); 표준·조합 AP/AF, **VQA**|AVAILABLE-BUT-UNUSED|[W]의 `c1`, `c1-c2`, `c1-c2-c3`, `full`; 표준 full은 [S0]. 공개 방식 표준 AP **48.102→48.264→48.264→47.614**, native Novel **46.520→46.088→46.088→46.406**. 수식 이식 표준 48.102→48.400→48.400→47.802, Novel 46.520→45.974→45.974→46.865. C3 추가 시 **집계 차이가 없음**은 투영이 한 번도 작동하지 않았다는 증거가 아니다.|
|표 4 p.13: early(0–3)/mid(4–7)/late(8–11) 인코더×디코더 9조합, **VQA**|AVAILABLE-BUT-UNUSED|[W] `depth-*` 8조건+기본 late/early([S0], [W]). 공개 방식 표준 관측 최고 early/early **48.430**, 기본 47.614; Novel late/mid **46.743**, 기본 46.406. 수식 이식 표준 mid/mid 48.225, Novel 기본 46.865. 사후 시험 최고값을 새 기본 설정으로 택하지 않는다.|
|표 5 p.14: αmin/max 4범위, **VQA**|AVAILABLE-BUT-UNUSED|[W] `alpha-*`+[S0]: 공개 구현에서 [0.05,0.30]/[0.08,0.45]/[0.15,0.60]/[0.30,0.80]의 표준 AP **47.055/47.614/48.517/48.472**, BWT **+4.776/+2.860/+1.771/−0.201**. α는 병합 계수이지 학습률·추론 보정 계수가 아니다.|
|그림 5a p.14: VQA replay 1천–5천; 표 6A p.14: VQA replay on/off|AVAILABLE-BUT-UNUSED|[W], [S0], [예산별 표][R]: 공개 SCoT **0/1k/2k/3k/4k/5k → 44.842/45.998/47.143/47.332/47.150/47.614**. 0→5k BWT −0.379→+2.860, optimizer 20,235→35,532회라 동일 계산량의 순수 정보 효과는 아니다. 원문과 달리 1k–5k 중간은 비단조.|
|그림 5b·표 6A p.14: 병합 대조 중 VQA MagMax ±replay|AVAILABLE-BUT-UNUSED|[W] `magmax`, `magmax-replay-off`: 5k AP/AF/BWT **48.188/0.343/+0.846**, 0개 **45.641/2.206/−1.579**. 5k의 공개 SCoT는 AP는 낮지만 AF와 BWT는 더 좋다.|
|표 3–5·그림 5a의 **NExT** 구성요소/9 depth/α/100–500 용량; 그림 5b 양 자료 TA/TIES/OPCM, NExT MagMax, 표 6A TIES ±replay|NOT-RUN|지목한 방법·조건별 완료 실행이 필요. NExT full 한 점과 VQA에서 확보한 축으로 채우지 않는다.|
|그림 4 p.13·Ss 그림 4 p.12: FT/QUAD/SCoT 전이행렬·BWT; Ss 표 6–7 p.9 유형별 최종 점수|AVAILABLE-BUT-UNUSED|[전 과제 전이행렬](../../../artifacts/yonsei-dc1/scot-remaining/full-transfer-2685040.json) VQA public/paper 10×10; [M] 두 방식 BWT **+2.860/+2.946**, NExT **+6.716/+6.406**. 원문 SCoT BWT **+5.64/+6.97**(VQA/NExT)는 별도. [Y]·[T]로 ER·Q/V 학습 경과와 유형별 비교 가능; 원고 표 3–4는 NExT 후속만 상세히 다룬다.|
|Ss §4.2 표 8–9 p.13: 양 데이터 O1 원순/O2 역순/O3 쉬움→어려움/O4 역교육/O5 교차|NOT-RUN|같은 SCoT 5개 순서가 필요. VQA O3=Rec,Loc,Col,Cou,Act,Typ,Sub,Jud,Com,Cau; O5=Rec,Jud,Col,Com,Cou,Cau,Loc,Typ,Act,Sub. NExT O3=DL,DB,DO,DC,TC,TN,CW,CH; O5=CW,DL,TN,DB,TC,DC,CH,DO. O2/O4는 O1/O3의 역순. 원문 순서 간 SD **0.27/1.10 AP**는 seed SD가 아니다.|
|순서 민감도의 **Ours 대응 분석**|AVAILABLE-BUT-UNUSED|[역순 증거](../tables/supp_table5_task_order.csv): VQA hard cold 40.112→40.004, warm 45.800→44.055; NExT hard cold 19.962→9.979. NExT warm 역순 실패, 역순 보정 미인증. 이를 ‘후속 +O 역순’ 또는 ‘모든 조건 강건’으로 쓰지 않는다.|
|S 그림 2 p.3, 표 1 p.10, Ss §4.3 pp.12–13: Joint 대비; 표 6B–C p.14: ViT-B CIFAR-100 5/10/20분할 CIL·DomainNet DIL; 표 7A/B p.15: VQA LLaVA-7B(TIES/SCoT ±5k, Vanilla/QUAD), decoder early/mid/late|NOT-RUN|동일 초기화 offline Joint, 해당 SCoT/대조법으로 훈련한 ViT-B·LLaVA 조건 필요. S에서 VQA SCoT 42.78 대 Joint 41.32(+1.46), LLaVA SCoT 무재생/5k 43.17/48.32는 문헌값. 다른 Protocol B/D 결과를 이 패널의 재현으로 쓰지 않는다.|
|Ss §1.3 pp.4–5 표 1의 계산량, §3.2 pp.9–11 그림 1–3의 recognition/commonsense/color에서 SCoT 대 QUAD의 **같은 문항 단계별** 예측|NOT-RUN|표 1은 P개 파라미터·버퍼 M에 대해 SCoT O(3P+\|M\|)인 **이론 비교**, 실측 GPU-hour가 아니다. 동일 조건 여러 방법을 계측하거나, 두 방법의 매 단계 답을 문항별로 연결한 사례가 필요. [K]는 로컬 최종 단계 사례이지 SCoT 대 QUAD의 시간에 따른 사례가 아니다.|

S/Ss는 병합 α·depth·replay와 순서를 바꿨지만, router top-1 대 보정, 질의별 정답을 아는 전문가 선택, optimizer LR sweep을 보고하지 않았다. 이런 진단은 우리 방법에 맞는 **추가 분석**이다.

### 2.4 NExT-QA (N, Ns): 원래 데이터셋 질문과 CL 질문의 분리

|원문 실험|판정|근거 또는 공백|
|---|---|---|
|N 표 1–2·그림 1–3 pp.1–5, Ns §1 그림 1–4: 유형/질문·답 길이·영상별 분포 및 타 VideoQA 데이터와 목적·규모 비교|COVERED-IN-MANUSCRIPT|원고는 해당 데이터셋과 8유형·CL 분할 문항 수를 명시한다. **원 데이터셋 통계 자체의 재현이 아니라 출처 기술**이다. 원문 전체 52,044문항과 로컬 시험 9,085의 구분은 §1 표처럼 보강 가능.|
|N §4.1 표 3–5 pp.5–7: 5지선다, 검증 random/longest/shortest/popular+short/SimAA/SimQA/BlindQA와 사람, GloVe·BERT·BERT-FT, EVQA/PSAC(+motion)/CoMem/STVQA/HGA/HME/HCRN의 유형별 검증 및 시험. 그림 4 p.7: HGA에서 0–32구간·ResNet/C3D/I3D·결합 특징|NOT-RUN|5지선다 입력과 해당 분할·모델·검증/시험이 필요. 검증 사람 정확도 **88.38%**는 생성 WUPS의 상한이 아니다. 16구간 하나만 사용한 CL은 특징·샘플링 ablation이 아니다.|
|N §4.2 표 6–7 p.7: 자유 생성 검증/시험 Popular·BlindQA·STVQA·HME·HCRN·UATT·HGA; Ns §2.2 표 1 p.2의 HGA decoder Naive/NaiveTrans/QnsAns/AttVid/AttQns|NOT-RUN|원 분할의 비순차 훈련·채점기·해당 decoder 비교 필요. 원문 최선 HGA 검증/시험 WUPS **21.48/25.18**을 로컬 과제균등 AP와 비교하지 않는다. +O는 위 GRU decoder 대조가 아니다.|
|N §4의 binary/count 정확도, 원고의 고정 예측 재채점 및 8유형 진단|COVERED-IN-MANUSCRIPT|원고 239–242행: 고정된 +O 보정 DC **160/365**, DB **356/495**; 같은 LR 공개 SCoT **162/365**, **321/495**. 주 scorer를 바꾼 새 학습이 아니다.|
|N 표 6–7의 Causal/Temporal/Descriptive 세 계열로 **현재 시험만 재집계**|AVAILABLE-BUT-UNUSED|[+O 최종 행렬][O]의 `rows['QVO cal'].matrix.CH`, `test_counts` 사용. 각 계열에서 유형 점수를 문항 수로 가중하면 C(4,507문항) **14.008**, T(2,564) **16.738**, D(2,014) **58.527**, 전체 문항가중 **24.648**. 모두 native WUPS. DC/DB만 위 완전일치로 대체하면 D는 **48.994**. 같은 답이어도 유형균등 AP₈은 38.830. 이 파생값은 원문 표 7 재현이 아니다.|
|N 그림 5–6 pp.7–8·Ns §3 그림 6–7: 사람 검토용 사례(MC와 생성 비교), HGA의 질문/답 길이별 WUPS|NOT-RUN|원 저자 모델·두 QA 형식·동일 분할의 길이별 bin이 필요. 우리 생성 사례 자체는 [K]에서 확보: `2744507539_0` 참조 `parachuting`, 네 정책 모두 `helmet`; `6801869574_2`는 보정 시 expert 0→4, 답 `to get baby to`→`no`(참조 `help baby sledge`). 실패 사례는 보정이 의미를 보존한다고 가정할 수 없음을 보여 주나 발생률이 아니다.|

N/Ns는 C/T/D와 생성/선택의 차이를 다루며 replay·과제순서·AF/BWT·5-fold·top-2 보정·CL Joint·실측 자원표는 실험 항목이 아니다.

## 3. 지금 원고에 넣을 가치가 높은 결과 다섯 가지

아래는 모두 **AVAILABLE-BUT-UNUSED**인 부분이다. 표 3–6에 이미 있는 NExT +O 효과·DB 기여·분할 차이를 다른 이름으로 반복하지 않는다.

1. **두 자료의 구성요소 표: 무엇이 AP를 움직였는가.** [기준 실험 구성요소 표][A]에서 VQA/NExT 순 표준 AP는 Single LoRA **36.624/24.716**, cold hard **40.112/19.962**, cold 보정 **40.633/21.015**, warm hard **45.800/34.476**, warm 보정 **46.145/34.742**. cold→warm hard가 **+5.688/+14.514**, 같은 warm bank의 보정은 **+0.345/+0.266**. 보정 없이 두 답의 raw sum을 쓰면 **45.372/33.988**로 둘 다 하락한다. Cold도 pretrained이며 달라지는 것은 새 Q/V 초기화다. NExT에서는 cold 확장만으로 Single보다 낮다는 반례도 함께 싣는다. Single 조합은 데이터셋마다 **1/5**뿐이다.
2. **습득과 보존을 분리한 기준 표·곡선.** [M]의 `acquisition → AP`는 VQA ER **50.221→47.843**, 공개 SCoT **45.040→47.614**, warm 보정 **46.036→46.145**; NExT 각각 **40.183→37.371**, **31.990→37.866**, **34.645→34.742**다. 즉 ER은 처음에 앞서고 SCoT는 후속 단계에서 역전한다. [Y]의 VQA 공개 SCoT 1/5/10단계 누적 AP는 35.580/49.388/47.614(각 시점의 학습 완료 유형 평균). [T]의 count/color, DL/DO를 붙이면 어느 과제가 차이를 냈는지도 드러난다. 점이 다른 과제 집합의 평균이므로 곡선 하락만으로 망각을 판정하지 않는다.
3. **SCoT 원문 표 3·6A/그림 5a에 대응하는 실제 재현 패널.** §2.3의 VQA 결과를 `public`/`paper` 두 블록으로 분리한다. 공개 방식에서 C1+C2→full은 표준 **48.264→47.614**, Novel **46.088→46.406**. 재생 0→5천은 **44.842→47.614**, 중간 3천→4천은 **47.332→47.150**. 원 논문 결과를 단순 재전사하는 대신 무엇이 재현되지 않았는지도 보이는 대조다([W], [S0], [R]). 우리 자체 router 예산은 별도 축: 고정 warm hard VQA 100→500 특징/과제 **45.486→45.800**, NExT 12→62 **33.256→34.476**([R]); 재생 재학습과 같은 byte·계산 예산이 아니다.
4. **분할과 유형: 기준 실험의 VQA 열과 후속 실험의 NExT 열을 균형 있게.** VQA warm 보정 6유형 Novel(G1–5) **42.510/43.197/45.637/43.173/44.548**(평균 43.813), native 9유형 **44.926/46.184/46.929/45.657/45.417**(45.822). 기준 NExT 7유형 Novel(G0–4)은 **41.385/35.396/33.602/37.192/37.977**(37.111)이다([G], [M]). +O 보정의 5-fold 유형별 Novel/Seen 예: TN **10.137/10.396**, DL **33.579/35.438**, DO **43.888/46.746**, DB **68.609/71.800**([후속 `macro_per_task.cal`](../../../artifacts/sclab3/xattn-o-comp/results-report.json)). 이 표는 원고 표 4의 **표준** 유형별 점수, 표 6의 **그룹별** 평균과 다른 축이다. 순위의 모집단 민감도를 보여 주되 fold를 seed로 오인하지 않는다.
5. **작은 보정 이득의 실제 비용.** [같은 Q/V bank의 RTX 3090 계측][E]에서 VQA hard→보정 **3.30→7.44 ms/문항**, NExT **3.24→8.80**. VQA 1,000/NExT 800개 서로 다른 문항, 모드당 각각 3,000/2,400회 문항 디코드. 전체 test의 두 번째 호출은 [검증 선택 및 test 기록][C]상 **4,684/23,461** 및 **2,163/9,085**. 조건부 호출률과 실측 시간은 비례한다고 가정하지 않는다. [E]의 VQA warm/SCoT-public 학습 가능 파라미터 **2.47M/224.54M**, allocator peak **3.67/8.59 GiB**. 저장 bank는 task마다 커진다. ms는 동기화 배치 처리량의 역수이지 사용자 요청 p50이 아니다. +O(10⁻³)의 latency로 전용하지 않는다.

### 별도 상자로 유용한 진단: ‘상한’이 가리키는 세 가지

- **과제 번호를 준다면?** [기준 router 입력 실험](../tables/supp_table3_routing.tex)의 표준 warm hard → 정답 과제 expert 지정 AP는 VQA **45.800→46.058**, NExT **34.476→34.950**. 질문만으로 routing하면 45.871/34.544, 이미지만이면 32.849/19.959. 바뀐 것은 router 입력이지 답변 모델을 영상 없이 학습한 BlindQA가 아니다. 과제 expert가 모든 문항의 최선 답을 내는 것도 아니다.
- **각 문항의 참조 답을 안다면?** [DL/DO 8-expert oracle 보고](../../../artifacts/yonsei-dc1/dl-do-expert-oracle-20261201/20261130T171203Z-214979/report.md)·[문항별 점수](../../../artifacts/yonsei-dc1/dl-do-expert-oracle-20261201/20261130T171203Z-214979/questions.jsonl): +O 보정 **검증 전용** DL 29.395→47.546(295문항), DO 46.886→57.820(356문항). 합친 651문항에서 38.960→53.164이지만, 현재 만점 미만 520개 중 다른 답이 만점인 것은 **33개**, 더 나은 부분점수 346개, 더 높은 답 없음 141개다. 참조를 보고 **이미 생성된 8개 답**에서 고른 상한이다. 검증을 재사용했으며 배포 성능도, 시험 점수도, 위 task-ID 진단도 아니다. 두 후보만 사용한 기준 `oracle2`와도 다르다.
- **모든 과제를 한꺼번에 학습한다면?** Joint는 위 두 선택 상한과 다른 **학습** 기준이다. 대응 local Joint는 **NOT-RUN**. 서로 다른 연구의 인쇄값·oracle로 결측을 채우지 않는다.

### 문장 하나를 바로잡을 수 있는 학습률·랭크 기록

원고 313행 ‘VQAv2에서는 10⁻³ 조건도 +O도 측정하지 않았다’는 범위가 넓다. 정확한 표현은 **‘이 후속 설계의 VQAv2 warm Q/V 대 Q/V+O 시험 대조는 없다’**이다. 별도의 VQA 원래 Q/V 확장 캠페인에는 10과제 full **검증** AP **41.186/45.286/47.945**(순서대로 [10⁻⁴](../../../artifacts/yonsei-dc1/ours-campaign/summary-2757546.json), [3×10⁻⁴](../../../artifacts/yonsei-dc1/ours-campaign/summary-2758640.json), [10⁻³](../../../artifacts/yonsei-dc1/ours-campaign/summary-2758643.json))가 있다. 높은 두 LR은 `eval_split=val`이며 smoke가 아니다. 이 숫자를 표 2의 **warm 보정 test** AP와 감산할 수 없다. 또 [첫 과제 paired rank 실험](../../../artifacts/yonsei-dc1/first-task-capacity-20261126/scoreboard.json)에서 r8/α16→r16/α32 검증 점수는 VQA Recognition **31.870→33.140**, NExT CW **10.566→10.572**. 첫 과제만의 용량 진단이지 전체 과제열 rank-16 시험 결과가 아니다.

## 4. 남는 공백과 게재 경계

|상태|말할 수 없는 주장|그 주장을 판정하는 데 필요한 증거(실행 승인·요청이 아님)|
|---|---|---|
|NOT-RUN|출력 O가 NExT **조합** 개선을 유발했다. VQAv2에도 동일한 효과가 있다.|NExT 조합 5분할에서 LR 10⁻³·동일 입력·장비·정책의 **Q/V-only** 대조, 같은 LR의 ER/SCoT 조합 비교, VQA에서 동일 후속 Q/V 대 Q/V+O. 지금은 NExT 표준에서만 O 유무를 고정 조건으로 비교했다.|
|NOT-RUN|작은 순위차가 seed·과제순서에 강건하고, 순차 시점에서 보정해도 유지된다.|동일 프로토콜 독립 seed·순서 반복, 해당 시점에 볼 수 있는 검증만으로 확정한 온라인 정책. 현재 조합 5분할 및 최종 검증 규칙의 소급 곡선은 각각 다른 질문에 답한다.|
|NOT-RUN|원 논문 시스템보다 같은 예산에서 낫고, 확장으로 비용이 절감되었다.|원 저자 조건과 직접 맞춘 핵심 비교군, offline Joint, 공통 개발 접근권·계산/저장/지연 측정이 필요. 일부 실측과 누적 bank 비용은 보고하되 미계측 latency/FLOPs·전체 연구 GPU-hour는 비워 둔다.|

**편집 순서:** 표 2 바로 뒤에 기준 구성요소·습득/보존을 먼저 넣고, 6유형/9유형 조합을 분리한다. SCoT의 구성·예산 계측과 실제 효율은 표 2의 비교군을 설명하는 별도 패널로 둔다. +O의 유형별 결과 뒤에 DL/DO 검증 oracle을 붙일 수 있다. 원고 표 1은 끝까지 **문헌**, 표 2–6은 **로컬**로 유지한다. 이 감사에서는 원고 수정, 모델 훈련, 새 예측 생성, 실험 제출을 하지 않았다.

[M]: ../results/run_metrics.csv
[F]: ../tables/supp_table2_native_composition.tex
[G]: ../tables/table2_composition_groups.tex
[T]: ../tables/supp_table1_taskwise.tex
[X]: ../results/task_matrices.csv
[Y]: ../results/stage_metrics.csv
[K]: ../tables/supp_table8_qualitative.csv
[A]: ../tables/table3_ablation.tex
[R]: ../tables/supp_table4_router_memory.tex
[E]: ../tables/table4_efficiency.csv
[C]: ../results/figure3_sensitivity.csv
[W]: ../../../artifacts/yonsei-dc1/scot-remaining/watchdog/analysis.json
[S0]: ../../../artifacts/yonsei-dc1/scot-full-standard/full-summary-2671705.json
[O]: ../../../artifacts/yonsei-dc1/xattn-o-lr1e3-20261127/evaluation/result-2985411/comparison.json
[H]: ../../../artifacts/sclab3/xattn-o-comp-20261130/composition-baseline-comparison.json
