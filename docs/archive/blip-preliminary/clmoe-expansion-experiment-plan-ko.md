# CL-MoE 기준 expansion 실험 계획

작성일: 2026-10-24. 상태: 논문·공식 코드·로컬 실행 기록을 대조한 계획. 새 학습 실행이나 원격 환경 readiness 인증이 아니다. 작업 추적: `CLMoE-VQE-csm`.

## 1. 현재 환경에 대한 결론

Expansion 환경이 아직 없는 것은 아니다. `artifacts/multimodal-confirmation-execution.json`은 G4 224 training runs, G5 32 bank × 5 routing 조건=160 evaluations를 기록한다. 환경 package 기록, source archive, checkpoint inventory, confirmation lock도 존재한다. `configs/readout_research.json`에는 BLIP 기반 CL4VQA 10-task 실험 설계가 있다.

다만 아래 세 가지는 서로 다르다.

| 구분 | 현재 근거/상태 |
|---|---|
| BLIP task별 LoRA expert 추가·동결 + ridge top-1 router | 구현·기존 학습/평가 기록 있음 |
| CL-MoE 원논문 LLaVA + RMoE/MMoE 재현 | 기존 expansion 결과로 재현했다고 할 수 없음. `RESEARCH_OVERVIEW.md`도 dual-momentum 자체 미구현·미비교로 기록 |
| 새 순서 민감도·구성요소 배제 실험 묶음 | 본 문서의 신규 계획. 실행 config/manifest와 현재 서버 asset 검증이 선행돼야 함 |

기존 4-task VQA+caption 실험은 VQAv2/COCO/GQA/Flickr stream이다. 논문의 VQAv2 내부 질문 유형 10-task와 다르다. Flickr EOS/타깃 포맷 문제 및 P0 checkpoint gate 미통과 기록이 있으므로, 수정 전 결과를 새 confirmation으로 재사용하지 않는다. 원격 서버의 현재 파일 존속·GPU 가용성은 이번 조사에서 확인하지 않았다.

## 2. 원논문에서 실제 수행한 실험

### 2.1 Task와 순서

공식 `Train_MOE/Train.sh`의 순서:

`recognition → location → judge → commonsense → count → action → color → type → subcategory → causal`

역순:

`causal → subcategory → type → color → action → count → commonsense → judge → location → recognition`

각각 물체 인식, 위치, 판단, 상식, 수량, 행동, 색상, 종류, 세부 범주, 원인 질문이다. 서로 다른 dataset 10개가 아니라 VQAv2를 질문 유형으로 나눈 task다. 학습 경계는 알려져 있지만 추론에는 정답 task ID를 제공하지 않는다.

부록 Table 1의 train/test 수:

| Task | Train | Test |
|---|---:|---:|
| recognition | 131,478 | 5,628 |
| location | 12,580 | 611 |
| judge | 160,179 | 7,194 |
| commonsense | 25,211 | 1,100 |
| count | 62,156 | 2,658 |
| action | 33,633 | 1,373 |
| color | 50,872 | 2,196 |
| type | 23,932 | 1,089 |
| subcategory | 31,594 | 1,416 |
| causal | 5,868 | 200 |

이는 논문 benchmark 규모이며 현재 저장소의 task별 2,048개 부분집합과 동일하지 않다.

### 2.2 순서 민감도

본문 §6.3/Table 4와 부록 Table 4는 forward/reverse 비교를 보고한다. 여러 random permutation의 분포나 leave-one-task-out 실험은 이 자료에서 확인되지 않았다.

| 방법 | Forward AP | Forward AF | Reverse AP | Reverse AF |
|---|---:|---:|---:|---:|
| CL-MoE | 51.34 | -0.02 | 57.08 | -1.44 (본문) / -1.14 (부록) |
| VQACL | 43.49 | 9.10 | 50.73 | 4.91 |

CL-MoE의 역순 AP는 +5.74pp다. 따라서 결론은 '두 순서 모두 비교법보다 좋았지만 절대 성능은 순서에 민감하다'이지 '순서에 불변이다'가 아니다. 역순 AF의 본문/부록 불일치는 그대로 보존하고 재현 결과에서 score matrix로 직접 계산한다.

### 2.3 배제 실험: 구성요소 ablation

사용자의 '배제성'은 우선 구성요소 제거(ablation)로 해석한다. Task 제거와 expert의 task 독점성은 별도의 확장 진단으로 아래에 구분한다.

본문 §6.2/Table 2:

| MMoE | RMoE | AP | AF |
|---|---|---:|---:|
| 없음 | 없음 | 32.51 | 20.69 |
| 있음 | 없음 | 48.43 | 3.02 |
| 없음 | 있음 | 41.23 | 11.09 |
| 있음 | 있음 | 51.34 | -0.02 |

MMoE는 과거/현재 expert 가중치를 task-shared/task-specific 구분에 따라 섞는다. RMoE는 instance-level/task-level routing을 결합한다. 단순 expert expansion on/off 실험이 아니다. 두 구성요소의 2×2 비교라는 실험 설계를 expansion 연구에 옮기되, 이름만 바꿔 같은 방법으로 간주하지 않는다.

### 2.4 민감도와 비교군

- Momentum gamma: {0.5, 0.6, 0.7, 0.8, 0.9, 1.0}, 본문 선택 0.7.
- Routing 혼합 beta: {0.1, 0.3, 0.5, 0.7, 0.9}, 본문 선택 0.5.
- Expert 수 n: {1, 2, 4, 8}, n=8에서 AP 51.34; n=4는 50.19.
- Task-level top-K: n=8에서 {1, 2, 3, 4}; K=2가 AP 51.34, K=1/3/4는 50.64/51.22/50.93.
- 비교군: Vanilla, EWC, MAS, ER, DER, VS, VQACL, Multitask. VL-T5/LLaVA 결과를 구분한다. Multitask는 미래 데이터에 접근하는 reference이지 online CL 대조군이 아니다.
- 본문 기본 학습: LLaVA-7B, CLIP ViT-L/14 336px, n=8, K=2, r=64, alpha=128, 1 epoch/task, batch size 16, AdamW LR 2e-4, cosine; rehearsal memory 5,000.

CL-MoE는 고정 n의 expert bank를 사용하는 구조다. 현재 BLIP 방식처럼 매 task마다 expert를 하나 추가하는 구조와 다르다. 'task-specific'도 전체 stream에서 영구 독점이라는 뜻이 아니라 현재/이전 선택 집합의 관계다.

## 3. 재현 전에 해결해야 하는 원문/코드 차이

조사한 공식 코드 revision: `a9eff1c35a0cea13aa48e7233f5bbc8dd7b09471`.

1. 공개 `1_recognition.sh`는 expert_num=4, lora_r=32, lora_alpha=64다. 본문 n=8/r=64/alpha=128과 다르다. 스크립트를 그대로 실행한 결과와 본문 설정 재현을 구분한다. 전체/per-expert rank의 실제 의미와 LoRA tensor shape도 확인한다.
2. 스크립트는 2 GPU × per-device batch16 × accumulation1이다. 본문 batch16의 global/per-device 의미는 명확하지 않으므로 effective batch를 기록하고 두 경로를 혼합하지 않는다.
3. 공식 `eval_vqav2.py`는 `pred.upper() == annotation['answer'].upper()`의 단일-reference exact match다. 현재 공식 VQAv2 leave-one-annotator-out consensus scorer와 다르다. 같은 원예측에 paper-code EM과 official consensus를 각각 기록하고 서로 다른 열로 보고한다. Reference 10개가 없는 원본은 consensus를 조작해서 만들지 않고 원 VQAv2 annotation과 ID로 연결한다.
4. 공개 evaluator의 `llava.eval.m4c_evaluator` import 대상은 조사한 recursive tree에서 찾지 못했다. 평가 함수 본체에서는 사용하지 않지만 실행 가능성은 별도 smoke가 필요하다.
5. 본문 역순 AF=-1.44와 부록=-1.14가 충돌한다. 또한 본문 Vanilla 비교 문장의 36.98은 Table 1의 32.51과 다르다. 비교 기준은 표와 재계산한 matrix를 분리해 제시한다.

기존 scorer를 논문 숫자에 맞추려고 변경하지 않는다. 원문 재현은 upstream 환경을 분리하고 assets/revision/config를 lock한 뒤 진행한다.

## 4. 권장 실험: CL4VQA를 주축으로, 멀티모달은 후속

### 4.1 연구 질문과 두 트랙

**주 질문:** 기존 expansion의 보존/신규 학습/최종 성능 이득이 task 순서를 바꿔도 유지되며, 단순 추가 용량·동결·routing 중 무엇으로 설명되는가?

- 트랙 A: 기존 BLIP 환경에서 동일 CL4VQA 데이터·순서로 expansion을 검증한다. 즉시 재사용할 수 있는 주 연구 경로다. BLIP 결과를 논문 LLaVA AP와 직접 순위 비교하지 않는다.
- 트랙 B: 원본 LLaVA 환경에서 CL-MoE full 및 RMoE/MMoE 2×2를 재현한다. 이후 같은 backbone/데이터/학습예산에서 expansion을 비교해야 CL-MoE 대비 우위를 주장할 수 있다. 기존 BLIP 결과를 이 트랙의 대체재로 사용하지 않는다.

VQA+caption 4-task stream은 EOS 문제와 checkpoint gate를 해결한 뒤 외적 타당성 실험으로 둔다. 핵심 순서 연구를 caption 버그와 묶어 시작하지 않는다.

### 4.2 고정할 task 순서

- O0: 논문 forward.
- O1: 논문 reverse.
- O2: commonsense → count → color → type → recognition → action → subcategory → location → judge → causal.
- O3: judge → subcategory → recognition → type → count → action → location → commonsense → causal → color.

O2/O3는 현재 계획 시 Python `random.Random(20261024/20261025).shuffle`로 생성한 추가 순서다. 논문에서 사용한 순서가 아니다. 실제 실행에서는 RNG 재생성보다 위 명시 목록을 manifest에 저장한다. 네 순서 모두 10개 task의 중복 없는 permutation임을 확인했다. 이 네 순서는 위치 균형 설계가 아니므로 전체 10! 순서에 대한 강건성은 주장하지 않는다. 위치효과의 별도 검증이 필요하면 O0의 10 cyclic rotations를 신규 프로토콜로 다룬다.

같은 seed의 모든 방법/순서에서 task별 데이터, 샘플 내 순서, expert 초기화용 task-key RNG를 고정한다. 순서 변경과 우연한 task sampling/초기화 변경을 분리한다. Shared 모델의 누적 가중치는 순서에 따라 달라지는 것이 실험 처리다.

### 4.3 단계와 규모

| 단계 | 조건 | 규모/용도 |
|---|---|---|
| A0 실행 gate | CL4VQA 2-task prefix, expansion/shared 각 1개 | 2 smoke jobs; 실제 optimizer update, 이전 expert hash, reload parity, raw prediction/scoring 확인. 통계 증거에서 제외 |
| A1 개발 | expansion/shared/capacity-matched/replay × O0/O1 × seeds 211,223,227 | 24 full-stream runs; validation만 사용 |
| A2 배제 진단 | 아래 3개 추가 학습 대조 × O0/O1 × 같은 개발 3 seeds | 18 runs; A1 full과 paired 분석. 필요조건 수정은 이 단계에서만 |
| A3 confirmation | 위 주 4방법 × O0~O3 × 새 8 seeds 241,251,263,277,281,293,307,311 | 128 full-stream runs; seed의 기존 노출 여부를 실행 기록과 대조한 뒤 lock |
| B0 원본 재현 | MMoE/RMoE 2×2 × O0/O1 × 개발 3 seeds | 24 runs; 별도 LLaVA 환경 및 full-data 경로 검증 후 실행 |

단계 합계는 smoke2 + 트랙A170 + 트랙B24=196 training jobs이며, 후술한 선택적 민감도·독립 task 참조·동결 요인 대조는 이 수에 포함되지 않는다. 이는 job 수이지 GPU-hour 추정이 아니다. A0에서 wall time/peak memory를 측정한 뒤 자원 산정한다. A1에서 후속 task를 배우지 못하면 A3를 자동 실행하지 않는다. 일부 순서에서만 AP가 나쁘다는 이유로 그 순서를 제거하지 않는다.

A1 기본 설정은 기존 BLIP common-budget LR3e-4, 5epoch, rank8/alpha16을 출발점으로 유지한다. CL4VQA 10 expert 총량 비교용 shared는 rank80/alpha160이다. 기존 4-task rank32를 그대로 사용하면 capacity-matched가 아니다. Replay는 과거 task당64 train images를 기본으로 하되 총량 증가와 feature-memory bytes를 별도 공개한다. 독립 tuning 비교는 같은 search budget을 준 secondary 결과로 분리한다.

### 4.4 배제 실험: 어떤 설명을 배제하는가

A2 추가 3개 학습 대조:

| 조건 | 제거/변경 요소 | 해석 |
|---|---|---|
| Frozen-first | 첫 task 이후 확장·학습 없음 | 망각이 낮은 이유가 신규 학습을 안 해서인지 검사; 이후 expert gain 필수 |
| Fixed bank | 처음부터 10개 expert를 만들고 정해진 task마다 하나만 학습; 나머지 동결; routing 후보는 seen만 | 같은 초기화/같은 expert라면 점진적 할당 자체가 주는 이득과 단순 task 격리를 분리. 유사 성능도 유효한 결과 |
| Previous-expert init | 새 expert를 직전 expert로 초기화; 그 외 full expansion과 동일 | 기존 zero-delta 시작과 비교하여 순서 의존 transfer가 추가되는지 검사. 기존 방법의 필수 요소 제거가 아닌 기전 대조로 명시 |

Full bank를 고정한 추가 평가 조건: native joint, image-only, question-only, uniform mixture, task-ID oracle. 다른 router는 같은 TRAIN feature memory에서만 fit한다. Uniform mixture는 실제 동일 backbone의 expert 조합 연산을 명확히 정의한 뒤 평가하며 기존 top-1 구현이 지원한다고 가정하지 않는다. Oracle은 상한 진단이고 주 방법이 아니다. Expert마다 task별 점수 행렬을 구하면 native 선택 오류와 expert 자체의 성능을 분리할 수 있다.

동결 고유 효과는 별도의 matched pair가 필요하다. 현재 새 expert만 forward하는 학습에서 old `requires_grad=True`만 바꾸면 gradient가 없어 무효 ablation이다. 비교할 두 arm 모두 동일 current-batch/동일 expert-loss 경로를 실행하고, old expert의 gradient update 허용 여부만 바꾸는 별도 controlled experiment로 설계한다. 이 조건은 native expansion과 학습 계산량이 달라 별도 기전 결과로 보고하고 A2 18-run 수에 넣지 않는다. 실제 old weight 변화·gradient·step 수를 먼저 증명한다.

### 4.5 '배제성'이 task 제거/전문가 독점성을 뜻하는 경우

- **Task 제거:** O0에서 특정 task를 제거한 9-task stream을 학습하고 공통으로 남은 task에서 비교한다. 원본 10-task AP와 9-task AP를 직접 빼지 않는다. 제거로 학습량까지 줄어드는 효과가 있으므로 동일 남은-task exposure를 주 분석으로, 제거 budget 재분배를 별도 대조로 둔다. 전체 10 leave-one-out은 validation 기전 분석으로만 먼저 수행한다.
- **Expert 독점성:** task×expert 사용률, 선택 집합 Jaccard overlap, routing entropy, task별 expert 성능 행렬을 보고한다. 다른 task expert가 더 잘하면 독점성을 강제하지 않는다. CL-MoE 자체도 하나의 expert가 여러 task를 담당하는 것을 전제한다.

두 진단은 논문에서 이미 했다고 주장하지 않으며 신규 확장 실험이다.

### 4.6 Hyperparameter sensitivity

트랙 B는 논문 gamma/beta/n/K grid를 다른 축 고정 one-factor-at-a-time으로 재현한다. gamma 효과는 expert 유형마다 다르므로 식 (10)~(12)와 실제 update를 기준으로 해석한다. 모든 축의 Cartesian product를 무작정 실행하지 않는다.

트랙 A에는 gamma/beta가 없으므로 동일 숫자를 억지로 넣지 않는다. 대신 rank {4,8,16}, router train memory/task {32,128,512}, ridge {0.1,1,10}을 O0/O1 validation에서 각 축 단독 변화로 조사한다. 기본점 재사용 시 7개 고유 설정 × 2순서 × 3개 개발 seeds=42 expansion runs이고, A1의 기본점6개를 제외하면 추가36 runs다. 메모리·파라미터 비용도 함께 보고한다. 이 선택적 개발 단계가 필요하면 A3 lock 이전에 완료하고 탐색 예산을 비교군과 구분해 기록한다.

## 5. 평가 계약과 판정

학습 전과 각 task 종료 후 모든 task의 원예측을 저장해 stage×task matrix R을 만든다. 미래 task 평가는 read-only이며 모델/선택에 피드백하지 않는다.

- Paper AP = mean_j R[T,j].
- Paper AF = mean_{j<T}(R[j,j] - R[T,j]). 논문은 best-so-far 기반 forgetting이 아니므로 둘을 혼용하지 않는다.
- 별도 best-so-far forgetting, 신규 task pre→post gain, 학습 직후 task 성능, zero-shot 기준 FWT, independent-task 대비 transfer를 보고한다. Independent 참조는 실제 별도 학습이 필요하며 frozen-first로 대체하지 않는다.
- 단일-reference paper-code EM과 official VQAv2 consensus를 두 score matrix로 관리한다. 트랙 A 주 지표는 official consensus AP, 논문 숫자 재현 트랙 B는 paper-code EM AP다.
- A3 주 비교는 expansion minus shared/capacity/replay의 3개. 같은 seed의 네 순서를 먼저 평균하여 seed8개를 paired 통계 단위로 삼는다. Exact two-sided sign-flip + 3개 비교 Holm, paired seed bootstrap 95% CI. 32개 seed×order를 독립 관측으로 세지 않는다.
- 순서 민감도는 order별 paired effect, 각 방법 AP의 order range/SD, forward↔reverse 차이, worst-order AP와 신규 gain을 전부 보고한다. Method×order 상호작용은 탐색적 분석이며 네 고정 순서 밖 일반화와 구분한다.
- 전체 성공은 AP 이득뿐 아니라 후속 task 학습이 실제 양수인지, AF가 어떻게 바뀌는지, 비용 증가가 얼마인지 함께 판정한다. 보존과 replay 우위는 별개 claim이다. 비유의성을 동등성으로 해석하지 않는다.
- Split/source/scorer/normalizer/seed/order/config/checkpoint 초기값 hash를 confirmation 전에 lock한다. 이미 노출된 eval에서 조건을 고르지 않는다. 재사용 benchmark 평가와 새로운 비노출 confirmation을 명시적으로 구분한다.
- 각 run에서 trainable/total parameters, active experts, replay 및 feature memory bytes, optimizer steps, 처리 examples/tokens, wall time, peak VRAM, 평가 latency를 기록한다. 같은 epoch가 같은 계산량이라는 주장을 하지 않는다.

## 6. 실행 우선순위

먼저 기존 BLIP CL4VQA 실행 자산을 검사하고 A0 → A1을 진행하는 것이 권장 순서다. 이 경로는 기존 expansion 구현을 재사용하며 원논문의 순서 실험에 바로 대응한다. 동시에가 아니라 별도 격리된 트랙으로 LLaVA 원본의 config/scorer 차이를 해결한 뒤 B0를 수행한다. 원논문 대비 방법 우위 주장은 B0 및 동일 backbone expansion 비교 전까지 보류한다. Caption 전체 재검증은 Flickr/EOS 및 checkpoint gate 이후에 수행한다.

### 6.1 개발 실험 세팅 구현

`scripts.prepare_task_order_experiments`가 기존 CL4VQA manifest를 읽어 정방향/역방향 manifest, 24개 validation 개발 job, 2개 소규모 smoke job, SHA256 provenance를 만든다. 원본 task의 행·정답·split은 변경하지 않는다. 이미 존재하는 출력 디렉터리는 덮어쓰지 않는다.

새 job은 `task_seed_mode=name`을 사용한다. Task 이름으로 초기화·train shuffle·probe/replay 표본·router memory RNG를 고정해 순서 효과와 난수 배정 효과를 분리한다. 기존 job은 positional mode를 유지한다. Capacity-matched shared는 10-task 최종 bank 기준 rank80/alpha160이다.

**실제 데이터에서 확인한 제약:** 기존 CL4VQA manifest에는 단일 `answer`만 있고 10개 annotator reference가 없다. 따라서 준비된 A0/A1 실행은 원본 `clmoe_exact`를 유지하는 **paper-code EM 개발 경로**다. §5의 official consensus confirmation이나 dual scoring이 구현됐다는 뜻이 아니다. A3 전에 원 VQAv2 annotation과 검증된 ID join 및 scorer 경로를 준비해야 한다. 기존 task metric을 몰래 바꾸거나 단일 정답을 10번 복제하지 않는다.

로컬에서 준비하는 명령:

```bash
.venv/bin/python -m scripts.prepare_task_order_experiments \
  --manifest artifacts/readout_data_20261008/cl4vqa.json \
  --assets /scratch2/faransansj/CLMoE-VQE/models/blip \
  --image-root /scratch2/faransansj/CLMoE-VQE/images \
  --output artifacts/task_order_20261024 \
  --runtime-root /scratch2/faransansj/CLMoE-VQE/task_order_20261024
.venv/bin/python -m scripts.check_task_order_experiments \
  --bundle artifacts/task_order_20261024
```

서버에 **수정된 소스와 생성 bundle을 함께 배치한 뒤**, 프로젝트 루트에서 실행한다. 기존 실험 소스/출력 디렉터리를 덮어쓰지 않는 별도 작업 복사본을 사용한다. 아래 `PROJECT_ROOT`는 그 복사본의 절대경로로 지정한다.

```bash
BUNDLE=/scratch2/faransansj/CLMoE-VQE/task_order_20261024
.venv/bin/python -m scripts.check_task_order_experiments \
  --bundle "$BUNDLE" --runtime
sbatch --chdir="$PROJECT_ROOT" --output="$BUNDLE/smoke-%A_%a.log" \
  --array=0-1%1 \
  --export=ALL,READOUT_JOBS="$BUNDLE/smoke_jobs.json" \
  scripts/readout_array.sbatch
```

Smoke 결과에서 신규 expert 실제 업데이트, 이전 expert 보존, checkpoint reload 및 두 stage 예측/점수를 확인한 뒤에만 개발 array를 제출한다:

```bash
sbatch --chdir="$PROJECT_ROOT" --output="$BUNDLE/development-%A_%a.log" \
  --array=0-23%2 \
  --export=ALL,READOUT_JOBS="$BUNDLE/development_jobs.json" \
  scripts/readout_array.sbatch
```

`check_task_order_experiments --runtime`은 manifest·asset·이미지 파일 존재 여부와 출력 충돌을 점검한다. 체크포인트 로딩·이미지 디코딩·GPU 학습을 인증하는 명령은 아니다. 재개할 기존 출력이 있으면 자동 승인하지 않고 별도로 검토한다.

준비 시 DC1 SSH 연결은 timeout이었다. 로컬 PyTorch는 CPU build이며 모델/image 자산도 없다. 따라서 원격 배치·GPU smoke·장기 학습은 아직 수행하지 않았다.

검증 결과: 실제 원본으로 24 development/2 smoke jobs를 생성했고 두 bundle 구조·SHA256 검사 모두 통과했다. 원본 20,480 train/2,560 validation 행 및 task별 전체 데이터·메타데이터가 두 순서에서 동일하고 source hash가 유지됨을 확인했다. 기본 `.venv`에는 Pillow가 없어 테스트 collection이 실패했으므로 기존 환경은 변경하지 않고 `.venv-task-order`에 `requirements-vision.txt`와 CPU PyTorch 2.5.1/torchvision 0.20.1을 설치했다. 이 격리 환경에서 관련 테스트 **78개 통과**, runner CLI 실행, 실제 LoRA 초기값·fit된 router memory의 위치 0/9 간 bitwise 일치 CPU smoke를 확인했다. GPU 전체 모델 학습 검증은 포함하지 않는다. 원격 경로를 로컬에서 검사하는 runtime gate는 누락 manifest 때문에 올바르게 실패했다.

Python 3.10 서버 호환성: `download_blip.py`는 Python 3.11 전용 `hashlib.file_digest` 대신 1 MiB 청크 SHA256 계산을 사용한다. 다운로드를 마친 `.pth`는 재사용하고 원래 pinned checksum 검증은 유지한다. 구버전 전송본에서 `AttributeError`가 발생했다면 downloader를 갱신한 뒤 같은 명령을 재실행한다.

## 출처

- [CVPR 2025 본문](https://openaccess.thecvf.com/content/CVPR2025/papers/Huai_CL-MoE_Enhancing_Multimodal_Large_Language_Model_with_Dual_Momentum_Mixture-of-Experts_CVPR_2025_paper.pdf): §3–6, Tables 1–4.
- [공식 supplementary](https://openaccess.thecvf.com/content/CVPR2025/supplemental/Huai_CL-MoE_Enhancing_Multimodal_CVPR_2025_supplemental.pdf): task별 규모 및 역순 결과.
- [공식 task chain](https://github.com/ECNU-ICALK/CL-MoE/blob/a9eff1c35a0cea13aa48e7233f5bbc8dd7b09471/scripts/CLMoE/Train_MOE/Train.sh).
- [공식 첫 task 설정](https://github.com/ECNU-ICALK/CL-MoE/blob/a9eff1c35a0cea13aa48e7233f5bbc8dd7b09471/scripts/CLMoE/Train_MOE/1_recognition.sh).
- [공식 evaluator](https://github.com/ECNU-ICALK/CL-MoE/blob/a9eff1c35a0cea13aa48e7233f5bbc8dd7b09471/llava/eval/CLMoE/eval_vqav2.py).
- [기존 expansion 결과](expansion-learning-results-ko.md), [연구 개요](RESEARCH_OVERVIEW.md), [기존 실험 설계](MULTIMODAL_EXPERIMENTS.md).
- [실행 기록](../../../artifacts/multimodal-confirmation-execution.json), [환경 기록](../../../artifacts/multimodal-confirmation-environment.json), [BLIP CL4VQA 설계](../../../configs/readout_research.json).
