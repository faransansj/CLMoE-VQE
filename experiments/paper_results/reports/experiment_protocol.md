# 비교 계약: 같은 것은 무엇이고, 다른 것은 무엇인가

**주장 단위는 방법 이름이 아니라 `(protocol_id, dataset, 평가 task 집합, metric, variant)`이다.** `measurement_source`는 값이 인쇄물인지 로컬 측정인지, `implementation`은 실행 구현의 정체다. 저자 표에 실렸다고 다른 저자의 방법까지 공식 구현으로 간주하지 않는다. 로컬 SCoT의 `paper`는 논문 *수식 이식*이며 출판 수치가 아니다. [`protocol_matrix.csv`](../sources/protocol_matrix.csv), [논문 원시 셀](../sources/published_results.csv), [차이 원장](../sources/source_discrepancies.md)을 함께 사용한다.

| 비교 질문 | 공통 통제 | 의도적으로 다르거나 미확인인 조건 | 허용하는 해석 |
|---|---|---|---|
| VQACL·QUAD에서 발표한 기존 시스템 | 각 논문의 VQACL 언어/시각 task 설정과 reported scorer | 실제 저자 run의 init hash, seed, 선택 및 구현이 모두 공개된 것은 아님. QUAD 공개 launcher와 논문 loss도 다름 | 출처별 원 벤치마크 결과. 동명 방법의 출처 간 차이를 보존 |
| Ours / SCoT / Vanilla / ER 단일 시스템 | VL-T5 계열, 같은 T5-base 파일, 공개 데이터·순서·native scorer·표준 seed. 보존 초기화 및 BF16은 각각 검증 | Ours는 adapter만 학습하고 이전 expert 고정, SCoT/Vanilla/ER은 전체 가중치 학습. Replay, train dropout, group sampling, merge 및 calibration 개발 기회가 같지 않음 | 이 환경에서의 시스템 성능. 동일 용량·개발예산에서 방법 자체의 순위는 아님 |
| Warm top-1 vs warm calibrated top-2 | 동일 stage checkpoint·ridge·파라미터·문항·생성 설정 | 선택 규칙과 추가 decode/점수화, 최종단계 validation 접근 | 보정 정책의 **쌍대 차이**. 전체 방법이 동등하게 보정된 leaderboard가 아님 |
| Cold/warm × hard/calibrated | 같은 expert 수, 학습/평가 프로토콜, frozen backbone | 이전 task Q/V adapter 복사 vs fresh. Cold여도 **pretrained backbone은 그대로**이고 visual components는 복사 | 초기화 주효과·규칙 주효과·상호작용. 독립 반복으로 세지 않음 |
| LLaVA VQAv2 / SMoLoRA / SEMA | 각 원 논문의 내부 프로토콜만 | LLaVA의 scorer/AF, CVIT 다중 데이터셋 순차 instruction tuning, 이미지 분류 class-incremental 학습 | 별도 reference 또는 분석 설계. VL-T5 성능 순위에 합치지 않음 |

## 데이터, 학습, 추론

- VQAv2 `karpathy_train/val/test`, Faster R-CNN의 사전 추출 region feature, recognition → location → judge → commonsense → count → action → color → type → subcategory → causal. 공식 loader 유효 모집단 537,503 / 23,719 / 23,461. Recognition val 5,570 vs supplement의 5,579: 공식 배포 ZIP·map을 확인했고 9문항을 만들어 넣지 않았다. NExT-QA는 open-ended variant, I3D video feature, CW → TN → TC → DL → DB → DC → DO → CH; train/val/test 37,231 / 5,289 / 9,085. task-macro는 pooled answer accuracy와 다르다. [데이터/코드 조사](../../../docs/benchmarks.md), [split/init readiness hashes](../configs/baseline_admission.json).
- Composition: 공식 object/category group G1–G5(VQAv2), G0–G4(NExT). 첫 언어 task에는 다섯 그룹을 노출하고 이후 task 학습에서는 해당 fold 그룹을 제외한다. Novel/Seen은 **같은 학습, 동일 최종 checkpoint에서** 분리 평가한다. 첫 task 제외 native 9/7 task. VQAv2 supplement 대응 6개는 location/count/action/color/type/subcategory. Seen의 각 task 내 문항 수 가중과 native 점수 반올림을 유지한다. Fold 안 task 평균 후 다섯 그룹 비가중 평균. 3개 fold의 평균을 5-fold AP로 쓰지 않는다.
- VQAv2 standard/composition seed 66666, NExT standard 10, composition **6666**. 기준은 [`warm_banks.json`](../configs/warm_banks.json)의 실제 training argv, profile, seed, staged weight SHA 및 generation config. 서로 다른 fold 또는 논문의 수치는 seed가 아니다.
- 공통 pretrained 파일 `pytorch_model.bin` SHA256 `8e8b2a789e026b4fd39cd8c324ef76d7b20139cf8901ded31feb75bebe136a83`(T5-base 텍스트 초기화). 전체 VQA model을 multimodal-pretrained했다고 해석하지 않는다. 새 visual/vocabulary 모듈은 별도 초기화. 표준 native 본체 초기화 hash는 [`baseline_admission.json`](../configs/baseline_admission.json) 참조. 과거 scratch launcher는 모델을 load한 후 Linear/Embedding을 다시 초기화했다. BF16 자체는 backbone 식별자가 아니다.
- Ours native run: AdamW 1e−4, 3 uncapped epochs per available visual subgroup, batch 80 / eval 100, warmup 0.1, grad clip 5. Stage train BF16. 실제 native test `num_beams=1`, `do_sample=false`, `max_length=20` (launcher의 `--num_beams 5`와 다름). 이전 언어 task의 정답/이미지를 replay하지 않는다. 과거 derived feature는 저장하므로 **무저장/무메모리라고 부르지 않는다**.
- [`attach_ours`](../../../ours_vlt5/src/ours_vlt5.py): 72개 Q/V projection의 rank-8, alpha-16 LoRA와 task별 visual 모듈; 새 expert만 gradient update. [`RidgeRouter`](../../../ours_core/router.py): detached image/question feature를 task별 최대 500/62개 보관해 task-balanced ridge를 fit. Train에서 task 경계를 알지만 표·그림의 Ours는 inference task ID를 받지 않는다. `oracle2`는 진단용이며 본표의 deployment 행이 아니다. Single-LoRA는 한 expert를 계속 업데이트하는 실제 no-expansion run이고 full-weight Vanilla가 아니다.
- Hard top-1은 ridge 점수 1위 expert가 한 번 답한다. Calibrated top-2는 같은 모델에서 2위 후보를 조건부로 생성하고 ridge 및 생성 답 점수를 합쳐 고른다. 매번 두 답을 평균하는 방법이 아니다. 각 bank의 마지막 native **validation**에서 고정 85개 규칙(1 + 2×7×6) 중 선택; composition에서는 이후 task의 held-out validation 문항도 선택에서 제외. 실제 선택·빈도·분모는 [`figure3_sensitivity.csv`](../results/figure3_sensitivity.csv)와 원본 `calib.json#/val`. 최종 선택에 test-best를 쓰지 않았다. 단, 보정의 연구 가설은 과거 raw-sum test 열화를 관찰한 뒤 형성됐으며 독립 확인용 새 test가 아니다. Final rule을 이전 stage test에 소급 적용했으므로 해당 Forget/곡선은 **온라인 stage별 튜닝 결과가 아니다**.

## 지표

`R[s,i]` = stage s 완료 후 task i의 native test score (VQAv2 soft score, NExT-QA native WUPS). Final AP = mean_i R[T,i]. Forget = mean_{i<T}(max_{i≤s<T} R[s,i] − R[T,i]); 마지막 stage는 max에서 제외한다. Diagonal AF = mean_{i<T}(R[i,i] − R[T,i]) = −BWT. 모두 **percentage points**; 음수를 0으로 자르지 않는다. Stage AP는 그 stage까지 배운 task만의 평균. Acquisition은 각 대각 원소의 평균. 미평가 future cell은 mask. 표 2의 gap은 seen minus novel이며 방향성 지표가 아니다. 비교 가능한 벤치마크에서도 평균 AP만 가지고 단계별 행렬이나 Forget을 복원하지 않는다.
