# 연구계획서: CoME-LoRA — 연속 시각 질의응답을 위한 이중 축 병합-확장 전문가 구조

- **작성일:** 2026-12-04
- **검토 반영:** 2026-12-04 — 근거 대조 검토 결과와 사용자 결정(router 특징·병합 후 재적합·BWT 게이트 강등·SCoT replay-off 진단)을 반영.
- **프로젝트:** `CLMoE-VQE` (목표 학회: CVPR / ICML 메인 컨퍼런스)
- **이전 분석 초고:** [국문 초고](../experiments/paper_results/reports/nextqa-results-paper.ko.typ) · [영문 초고](../experiments/paper_results/reports/nextqa-results-paper.en.typ) · [기존 실험 요약](../experiments/paper_results/reports/experiment_summary.md)
- **기존 보강 큐 상태:** [L40S 리버털 계획](../results/rebuttal_experiments/summary.md)은 본 신규 방법론의 Stage 0 Go/No-Go 판정이 나올 때까지 **일시 보류**한다.
- **설계 원칙:** 본 계획서는 `AGENTS.md`의 논문 기반 실험 설계 원칙을 따른다. 모든 본 실험은 원 논문 프로토콜(VQACL·QUAD·SCoT·CL-MoE)을 그대로 유지하며, 신규 제안 구조 및 하이퍼파라미터 탐색은 **Validation 분할에서만** 수행하고 Test 분할은 최종 확정 구조의 평가에만 사용한다.

---

## 1. 연구 배경 및 문제 제기 (Motivation)

### 1.1 기존 실측 분석에서 드러난 연속 VQA의 구조적 딜레마

동일 base LR(`1e-3`)에서 과제별 확장은 NExT-QA에서 이미 replay 방법과 대등하거나 앞선다. Q/V+cross-O cal은 public SCoT보다 AP₈이 0.989점 높지만, DB를 빼면 차이는 0.099점뿐이다. 남은 연구 질문은 전체 습득력보다 **DL·DO에서 SCoT가 보인 역방향 전이를 replay 없이 얻을 수 있는가**다. 동일 LR이 동일 업데이트 수나 튜닝 예산을 뜻하지는 않는다.

**표 A. NExT-QA standard test, seed 10, native WUPS.** AP₇은 8과제를 모두 학습한 뒤 최종 평균에서 DB만 제외한 값이다. 습득은 대각선 평균이다. [동일 LR 비교](../artifacts/yonsei-dc1/matched-baseline-lr1e3-20261127/report.md) · [cross-O 비교](../artifacts/yonsei-dc1/xattn-o-lr1e3-20261127/report.md).

| 방법 | LR | AP₈ | AP₇(−DB) | Forget | BWT | 습득 |
|---|---:|---:|---:|---:|---:|---:|
| ER | 1e-4 | 37.371 | 32.861 | 3.332 | −3.214 | 40.183 |
| ER | 1e-3 | 36.493 | 31.823 | 3.962 | −3.962 | 39.960 |
| SCoT public | 1e-4 | 37.866 | 33.630 | −0.903 | 6.716 | 31.990 |
| SCoT public | 1e-3 | 37.841 | 33.508 | −0.139 | 0.953 | 37.008 |
| Warm Q/V cal | 1e-4 | 34.742 | 30.075 | 0.058 | 0.111 | 34.645 |
| Warm Q/V cal | 1e-3 | 38.615 | 33.426 | 0.004 | 0.107 | 38.521 |
| Warm Q/V+cross-O hard (S0-0 구조) | 1e-3 | 38.726 | 33.491 | 0.250 | −0.220 | 38.918 |
| Warm Q/V+cross-O cal | 1e-3 | 38.830 | 33.607 | 0.092 | −0.040 | 38.866 |

**표 B. VQAv2 standard test, seed 66666, LR `1e-4`.** [단계별 원자료](../experiments/paper_results/results/stage_metrics.csv) · [SCoT·MagMax ablation](./benchmarks.md).

| 방법 | AP | Forget | BWT |
|---|---:|---:|---:|
| ER | 47.843 | 2.671 | −2.642 |
| SCoT public | 47.614 | 0.193 | 2.860 |
| SCoT replay-off | 44.842 | 1.391 | −0.379 |
| MagMax replay-off | 45.641 | 2.206 | −1.579 |
| Warm Q/V cal | 46.145 | 0.028 | 0.121 |

Ours LR `1e-3`의 VQAv2 test는 미측정이다. [Cold bank의 val AP](./ours-results-a.md#L590-L596)만 `41.19 → 47.95`로 올랐다.

- NExT-QA Novel 5-fold 평균: [Q/V+cross-O hard 40.424 / cal 40.500](../artifacts/sclab3/xattn-o-comp/results-report.json)과 [SCoT public 40.43](../experiments/paper_results/reports/experiment_summary.md)은 사실상 동률이다.
- NExT-QA standard의 주요 격차(+O cal − SCoT)는 DL −1.86, DO −2.92다. SCoT에서는 마지막 CH 학습 전후 DO가 44.40 → 50.16(+5.75), DL이 30.03 → 33.66(+3.63)으로 올랐다.
- VQAv2에서 SCoT의 BWT는 replay를 제거하면 양수에서 음수로 바뀐다. 업데이트 수도 35,532 → 20,235로 줄어 replay 자체의 인과 효과는 분리되지 않았다. NExT-QA에서의 의존 여부는 미측정이다.

### 1.2 기존 확장에서 검증할 세 가지 가설

1. **멀티모달 FFN 동결(공유 전이 경로 부재).** 기존 [VL-T5 구현](../ours_vlt5/src/ours_vlt5.py)은 Attention Q/V 72개 층(또는 decoder cross-O 포함 84개)에 rank-8 LoRA를 붙이고 encoder·decoder FFN(`wi`, `wo`)을 동결한다. 낮은 LR로 인한 NExT-QA의 격차는 `1e-3`에서 이미 해소됐다(Warm Q/V cal AP₈ 34.742 → 38.615). VQAv2 test에서는 확인되지 않았다. 공유 FFN LoRA가 이후 과제에서 DL·DO로 지식을 전달할 수 있다는 것은 **가설**이다.
2. **과제별 시각 모듈의 저장 비용.** `visual_embedding` 1,581,312개를 매 과제 복사하는 Q/V+O bank는 8과제 20.91M, 10과제 26.14M으로 증가한다. Novel 평균은 SCoT와 대등하고 가장 약한 fold는 G2(hard 37.157)다. 이 결과만으로 시각 지식 단절을 단정하지 않는다. S0-2는 [2026-12-02 사전등록 C1 Visual-Freeze](./experiment-plan.md)의 동결 처치를 132층 standard 조건에서 검증하며, 기존 composition 실험을 대체하지 않는다.
3. **전문가 선택의 상한과 두 번 디코딩하는 비용.** [DL/DO val 오라클](../artifacts/yonsei-dc1/dl-do-expert-oracle-20261201/20261130T171203Z-214979/report.md)의 38.96 → 53.16(+14.20)은 8개 생성 답 중 정답 참조 WUPS 최댓값(부분점수 포함)을 고른 상한이다. 보정 답이 만점이 아닌 520건 중 만점 회복은 33건이며, 개선의 78/196(DL)·78/183(DO)은 router 상위 2개 밖에서 나왔다. 이는 가중치 공간 Top-2의 예상 이득이 아니다. [Cold bank](./ours-results-a.md#L236-L241)의 uniform 혼합은 NExT-QA AP 9.96으로 native 19.96보다 낮았고, warm bank에서의 효과는 미측정이다. 기존 출력 공간 보정의 이득은 약 0.27~0.35점이며 두 번 디코딩할 때 지연은 3.30 → 7.44 ms/Q(약 303 → 134 Q/s)다.

### 1.3 핵심 연구 질문 (Research Thesis)

> **연속 VQA의 지식은 단일 축이 아니다.**
> 1. **공유 멀티모달 기반 축**(시각-언어 정렬, 객체·사건 개념, 일반 의미 추론)의 병합으로 replay 없이 역방향 전이(특히 DL·DO)를 얻을 수 있는지 검증한다. Novel 일반화는 별도 5-fold로 평가한다.
> 2. **과제 특화 추론 축**(질문 유형별 추론 패턴·정답 어휘/형식: 개수, 예/아니요, 색, 이유)은 태스크별로 **분리·확장(Residual Expansion)**되어야 출력 간섭과 망각을 막는다.
>
> 본 연구는 병합과 과제별 잔차 확장을 결합한 `CoME-LoRA`로, **1× 추론을 목표로** 기존 Replay·Merging·Expansion 방법을 모두 능가하는지 검증한다. **Replay-free**는 과거 정답·이미지 재생 0개를 뜻한다. Router는 과제당 고정 특징 벡터(NExT-QA 62개, VQAv2 500개)를 저장한다.

---

## 2. 제안 방법: `CoME-LoRA`

### 2.1 파라미터의 이중 축 분해 (VL-T5 기준, LLaVA-7B로 동일 원리 확장)

고정된 사전학습 백본 $W_0$ 위에서, 학습 가능한 모든 모듈을 **공유 트렁크 축**과 **과제 잔차 축**으로 명시적으로 분리한다.

| 축 | 대상 모듈 (VL-T5, `d_model=768, d_ff=3072, 12+12 layers`) | 층 수 | 태스크당 학습 파라미터 ($r=8$) | 누적 저장 복잡도 | 역할 |
|---|---|---:|---:|---|---|
| **축 1: 공유 멀티모달 트렁크 ($\Theta_{\text{sh}}$)** | `visual_embedding` (1개 공유)<br>Encoder `SelfAttention.{q,v}` (24)<br>Decoder `SelfAttention.{q,v}` (24)<br>Encoder & Decoder `DenseReluDense.{wi,wo}` (48) | Visual + 96층 | `1,581,312`<br>+ `589,824`<br>+ `1,474,560`<br>= **`3,645,696`** | **$O(1)$** (단일 공유 상태에 누적 병합) | 시각 개념 누적, 일반 멀티모달 추론, **양(+)의 BWT & Novel 일반화** |
| **축 2: 과제 특화 잔차 은행 ($\{\delta_1,\dots,\delta_T\}$)** | Decoder `EncDecAttention.{q,v,o}` (36) | 36층 | **`442,368`** | **$O(T)$** (`0.44M/task`) | 질문 유형별 조건부 디코딩, **망각 ≈ 0 & 출력 간섭 차단** |
| **합계** | Visual + 132 Linear LoRA | 132층 | **`4,088,064`** (백본의 ~1.8%) | 배포 오버헤드(백본 병합 기준):<br>NExT-QA(8): **`5.12M`** (`−75.5%`)<br>VQAv2(10): **`6.01M`** (`−77.0%`) | — |

> **저장량 표기 원칙(엄밀 구분):**
> - **추론 배포 오버헤드:** 공유 선형층은 $W_{\mathrm{eff}}=W_0+\bar{\Delta W}_{\mathrm{sh}}^{(T)}$로 in-place 병합한다. §2.3 router가 트렁크와 독립일 때만 이 방식으로 원본 백본 없이 배포할 수 있다. 이때 추가 모델 파라미터는 공유 visual `1.58M` + 과제 잔차 `0.44M × T`이며 router 메모리 bytes는 별도 보고한다.
> - **0-0 실패 시:** router 패스에서는 트렁크를 끄고 $W_0$ encoder를 쓴다. 원본을 보존하고 추론용 트렁크는 과제별 저랭크 인자(`2,064,384/task`)와 층별 스칼라 계수로 정확히 저장한다. 층별로 $\bar{\Delta W}^{(t)}=(1-\alpha_t c_t)\bar{\Delta W}^{(t-1)}+\alpha_t u_t$이기 때문이다($c_t$는 투영 계수, 비활성 시 0). NExT-QA 배포량은 `1.58M + 8 × (2.06M + 0.44M) ≈ 21.6M`으로 S0-0(20.91M)과 동급이나 더 크다. **75.5% 절감 주장은 철회**하며, 동급이라는 이유로 효율 Go를 인정하지 않는다.
> - **체크포인트 저장량:** 백본 원본 $W_0$를 건드리지 않고 $\bar{\Delta W}_{\text{sh}}$를 별도 저장할 경우, 무손실 밀집 텐서 저장 시 `~141.6M` 스칼라(단일 백본 1본 미만, $O(1)$)이며, Stage 1에서 SVD 저랭크 압축(예: $r_{\text{svd}}=32$, `~8.3M`)의 정확도-용량 절충을 별도 ablation으로 검증한다.

---

### 2.2 축 1 학습 및 $\Delta W$-공간 충돌-인지 병합 (Conflict-Aware Consolidation)

이 규칙은 SCoT 식 (4)–(8)의 층별 유사도 보간(C2)과 충돌 투영(C3)을 LoRA $\Delta W$ 공간에 적용한 것으로, 신규 병합 규칙이 아니다. [SCoT 구현](../patches/scot-99ced52/0002-paper-consolidation.patch)과 [VQAv2 ablation](./benchmarks.md)에서 C1+C2와 C1+C2+C3의 집계 지표는 같았다. 지표만으로 투영이 발동하지 않았다고 단정할 수 없다. 제안 기여는 **공유·확장 모듈의 축 분해, 병합 후 잔차 재적합, 트렁크 독립 router**다. 시각 이해와 지시 수행의 라우팅을 나눈 [SMoLoRA](../papers/2411.13949v2.pdf)와는 분리 대상이 다르다.

태스크 $t$ 학습 중, 공유 선형 층 $\ell \in \mathcal{L}_{\text{sh}}$는 기존 누적 변화량 $\bar{\Delta W}_{\text{sh},\ell}^{(t-1)}$ 위에 새 저랭크 적응 $\Delta W_{\text{sh},\ell}^{(t)} = \frac{\alpha}{r} B_\ell^{(t)} A_\ell^{(t)}$ ($B_\ell^{(t)}$는 0 초기화)를 더해 순전파한다:
$$h_\ell(x) = \Big(W_{0,\ell} + \bar{\Delta W}_{\text{sh},\ell}^{(t-1)}\Big) x + \frac{\alpha}{r} B_\ell^{(t)} \big(A_\ell^{(t)} x\big)$$

태스크 $t$ 학습이 끝나면, 과거 누적 변위 $v_{t-1,\ell} = \bar{\Delta W}_{\text{sh},\ell}^{(t-1)}$와 신규 변위 $u_{t,\ell} = \frac{\alpha}{r} B_\ell^{(t)} A_\ell^{(t)}$ 사이에서 다음 규칙으로 단일 공유 상태를 갱신한다($t=0$에서는 $\bar{\Delta W}_{\text{sh},\ell}^{(0)} = u_{0,\ell}$):

1. **층별 코사인 유사도:**
   $$s_\ell = \frac{\langle v_{t-1,\ell}, u_{t,\ell} \rangle_F}{\|v_{t-1,\ell}\|_F \|u_{t,\ell}\|_F + \epsilon}$$
2. **충돌 성분 직교 투영 ($s_\ell < 0$일 때만 활성화):**
   $$\tilde{u}_{t,\ell} = \begin{cases} u_{t,\ell} - \dfrac{\langle u_{t,\ell}, v_{t-1,\ell}\rangle_F}{\|v_{t-1,\ell}\|_F^2 + \epsilon}\, v_{t-1,\ell}, & s_\ell < 0 \\ u_{t,\ell}, & s_\ell \ge 0 \end{cases}$$
3. **유사도 기반 보수적 누적 병합:**
   $$\alpha_\ell = \alpha_{\min} + (\alpha_{\max} - \alpha_{\min}) \cdot \max(0, s_\ell), \qquad \bar{\Delta W}_{\text{sh},\ell}^{(t)} = \bar{\Delta W}_{\text{sh},\ell}^{(t-1)} + \alpha_\ell \tilde{u}_{t,\ell}$$

`visual_embedding`은 첫 태스크의 $\phi_{\rm vis}^{(0)}$를 앵커로 둔다. 이후 **각 parameter tensor를 별도 단위 $\ell$**로 취급해, 앵커 대비 누적 변위와 현재 과제의 신규 변위(학습 후 값 − 직전 병합값)에 같은 규칙을 적용한다. CoME에서 $\alpha_{\rm vis}=0$으로 바꾸는 것은 §4의 사후 드리프트 진단에 한한다.

**병합 후 잔차 재적합.** 학습 중 $\delta_t$는 $u_t$ 전량과 함께 적합되지만, 병합 후에는 $\alpha_\ell\tilde u_{t,\ell}$만 남는다. $t\ge1$에서는 병합 직후 공유 트렁크와 `visual_embedding`을 동결하고 **현재 과제의 $\delta_t$만** 현재 과제 학습 데이터로 visual group마다 1 pass 재적합한다. 본 학습과 같은 group별 스케줄(fresh AdamW, LR `1e-3`, warmup 0.1, linear decay, clip 5, batch 80, BF16)을 쓴다. 과거 과제 데이터는 사용하지 않고 재적합 업데이트 수는 본 학습과 분리해 보고한다. $t=0$은 $\alpha=1$로 축소가 없어 재적합하지 않는다.

과제 $t$의 공식 대각선(습득)은 **병합 및 해당 재적합이 끝난 뒤** 측정한다. 모든 병합에서 층별 $s_\ell$, $\alpha_\ell$, 투영 발동 여부를 기록해 보간이 $\alpha_{\min}$ 근처에 머무는지, C3의 무효과가 재현되는지 확인한다.

**왜 $(A, B)$ 평균 대신 $\Delta W$ 공간 병합인가?**
- 두 LoRA의 인자 평균은 쌍선형 교차항 때문에 $(B_1+B_2)(A_1+A_2) \neq B_1 A_1 + B_2 A_2$ 오차를 유발한다. $\Delta W$ 공간에서 직접 병합하면 **근사 오차가 0**이고, 누적 랭크가 $\min(T\cdot r, d)$까지 자연스럽게 커져 **단일 rank-8 표현력 한계를 돌파**한다.

---

### 2.3 축 2 학습 및 단일 패스 가중치 공간 합성 라우팅 (1× 추론)

- **학습:** 태스크 $t$마다 디코더 Cross-Attention `q, v, o`에 새 잔차 전문가 $\delta_t = \{(A_{t,\ell}, B_{t,\ell})\}_{\ell \in \mathcal{L}_{\text{task}}}$를 할당한다. 이전 잔차 $\delta_{<t}$는 완전 동결하며, 새 잔차 $\delta_t$는 직전 잔차 $\delta_{t-1}$에서 Warm 복사(또는 0 초기화 대조)로 시작한다.
- **라우터:** raw `vis_feats`의 평균(2048차원)과 동결된 T5 공유 임베딩 `model.shared(input_ids)`의 pad 제외 평균(768차원)을 **각각 L2 정규화한 뒤 시각·질문 순으로 연결**한다. 결과는 `[B, 2816]`이며 기존 `RidgeRouter(feature_dim=2816)`를 그대로 사용한다. 기존 [`router_features`](../ours_vlt5/src/ours_vlt5.py#L143-L167)와 달리 encoder를 거치지 않으므로 병합 전후에도 저장된 특징과 시험 특징의 기준이 같다.
- **1× 가중치 공간 합성 추론:**
  - 시험 문항 $x$에 대해 라우터가 반환한 점수 $s(x) \in \mathbb{R}^t$에서 상위 $K$개(기본 $K=2$) 전문가의 볼록 가중치 $w(x) = \text{softmax}(s_{\text{top-}K}(x) / \tau)$를 계산한다.
  - 디코더 Cross-Attention 층 $\ell \in \mathcal{L}_{\text{task}}$에서 **단 한 번의 forward / autoregressive generate** 안에 표본별 가중합을 적용한다:
    $$\delta_{\text{comp},\ell}(x) = \sum_{k \in \text{top-}K(x)} w_k(x) \cdot \frac{\alpha}{r} B_{k,\ell}\big(A_{k,\ell} x\big)$$
  - `model.generate()` 호출은 한 번이다. 두 전문가 연산을 포함한 **실제 처리량**이 Top-1과 같은지는 Stage 1에서 측정한다. Soft Top-2의 $\tau$는 val 절반 A에서 선택하고 Top-1 대비 판정은 절반 B에서 한다(§4 0-A).

---

## 3. 선행 논문 프로토콜 대응표 (`AGENTS.md` 기준)

| 필수 실험 축 | 원문 근거 (파일명 · 절 · 표 · 페이지) | 본 연구에서의 대응 및 실행 계약 |
|---|---|---|
| 전체 순차 학습 및 최종 AP | [VQACL](../papers/Zhang_VQACL_A_Novel_Visual_Question_Answering_Continual_Learning_Setting_CVPR_2023_paper.pdf) §5.1–5.2 Table 1 (pp.6–7); [QUAD](../papers/2502.04469v2-QUAD.pdf) §4.2 Table 1 (p.6); SCoT Table 1 (p.10; PDF는 `papers/`에 없음; 출처 [published_results.csv](../experiments/paper_results/sources/published_results.csv), ECCV 2026 #6213); [CL-MoE](../papers/2503.00413v1-CLMoE.pdf) Table 1 (p.6) | **Protocol A (VL-T5):** VQAv2(10-task) & NExT-QA(8-task) 원 분할·순서·native scorer.<br>**Protocol B (LLaVA-7B):** VQAv2(10-task) CL-MoE 원 분할·scorer. |
| 학습 과정·망각·역방향 전이 | VQACL §3.3; QUAD Fig. 4 (p.8); SCoT §4·§6 (pp.5–12; PDF는 `papers/`에 없음; 출처 [published_results.csv](../experiments/paper_results/sources/published_results.csv), ECCV 2026 #6213); CL-MoE §5 AF (p.6) | 전 단계 하삼각 행렬 보존. 프로토콜별 원 정의(A: max-Forget & BWT / B: diagonal-AF)를 혼합하지 않고 별도 산출. |
| 조합 일반화 (Novel / Seen) | VQACL §5.3 Table 2 (pp.7); QUAD Table 2 (p.7); SCoT Table 2 (p.11; PDF는 `papers/`에 없음; 출처 [published_results.csv](../experiments/paper_results/sources/published_results.csv), ECCV 2026 #6213) | VQAv2 G1–G5, NExT-QA G0–G4 각 **5개 별도 fold** 완주. VQAv2 9-type native와 6-type 문헌 대응, NExT-QA 7-type(AP₇)과 DB 제외 6-type(AP₆) 분리 보고. |
| 구성요소 제거 (Ablation) | VQACL Table 3 (p.7); QUAD Tables 3–4 (p.7); CL-MoE Table 2 (p.7); [SMoLoRA](../papers/2411.13949v2.pdf) Table 4 (p.7); [SEMA](../papers/2403.18886v3.pdf) Table 2 (p.7) | ① FFN 확장 효과, ② 공유 축 병합 vs. 순수 확장 vs. 시각 동결, ③ 충돌 투영 제거, ④ 잔차 은행 위치(Cross-Attn vs. 전체), ⑤ Hard Top-1 vs. 1× Soft Top-$K$. |
| 민감도·용량·순서 강건성 | VQACL Fig. 4, 6 (p.8); QUAD Fig. 5 (p.8); CL-MoE Fig. 3, Tables 3–4 (pp.7–8); SEMA Table 5 (p.15) | Router feature 예산 sweep, $\alpha_{\max}$ / rank / top-$K$ 민감도, 정순·역순 비교, 다중 seed(3 seeds: 예 `10, 20, 30` / `66666, 66667, 66668`). |
| 자원·저장량·추론 속도 | QUAD §11; CL-MoE Table 3 (p.8); SEMA Tables 5–9 (pp.15–17) | 학습 파라미터, 누적 저장 파라미터(배포 vs. 체크포인트 구분), router 메모리 bytes, 단일 GPU 배치 처리량(ms/Q, Q/s) 및 학습 시간 실측. |

> **미기재·불일치 처리 원칙:** 원 논문의 초기화(`from_scratch` 재초기화 vs. pretrained 보존), NExT-QA `CC/CB` vs. `DC/DB` WUPS 채점 분기, CL-MoE 공개 스크립트 vs. 본문 설정 차이는 기존 [benchmarks.md](benchmarks.md) 계약대로 명시·분리한다. 논문 보고값과 우리 동일 조건 실측 비교군(Vanilla, ER, public SCoT, paper SCoT, 기존 Warm Q/V+O)을 같은 표에서 혼동하지 않는다.

---

## 4. 단계별 실행 계획 (Stage 0 → Stage 1 → Stage 2 → Stage 3)

### Stage 0 — CoME 선택은 validation 전용, SCoT test 진단은 독립

#### 0-0. Router 특징 게이트 (CPU 전용)

NExT-QA standard(seed 10)와 VQAv2 standard(seed 66666)의 train 분할에서 과제별 고정 seed로 질문 ID를 무작위 비복원 추출한다(각각 62개/task, 500개/task). 동일한 메모리 ID와 각 데이터셋 **전체 val**에 대해 (i) 기존 `router_features`($W_0$ encoder, expert off)와 (ii) §2.3의 임베딩 특징을 계산한다. 같은 설정의 `RidgeRouter`를 각 train 특징 메모리로 따로 적합하고, 전체 val에서 예측한 top-1 과제와 실제 과제의 일치율을 비교한다.

**통과:** 두 데이터셋에서 각각 `accuracy(ii) ≥ accuracy(i) − 1.0%p`. 하나라도 실패하면 §2.1의 $W_0$ router로 전환하고 효율 Go를 **배포 저장량 ≤ S0-0**으로 바꾼다. 0-A 전에 판정을 고정하며 **S0-0을 포함한 모든 arm에 같은 router**를 사용한다.

#### 0-A. NExT-QA standard 1차 판별 (SCLAB3 L40S, seed 10)

- Pretrained T5-base 동결, BF16, AdamW, LR `1e-3`, batch 80/100(train/eval), 그룹당 3 epoch, clip 5, warmup 0.1, native WUPS, 과거 이미지·정답 replay 0개. **S0-0도 같은 L40S·같은 runner에서 재학습**한다. DC1 #2985408 bank는 0-0 참조용이지 val 기준선을 대신하지 않는다.
- `eval_split='val'`, 5,289문항. `question_id` 문자열의 UTF-8 바이트에 대한 SHA-256을 정수로 읽어 짝수는 A, 홀수는 B로 고정한다. S0-0~S0-3의 판정은 val 전체에서 한다. S0-4는 K=2로 고정하고 A에서만 $\tau\in\{0.1,0.2,0.3,0.5,1.0\}$를 선택한다. S0-4 대 S0-3 및 S0-4 대 S0-0의 판정에는 **모든 비교군에서 같은 B 문항만** 쓴다.
- S0-1과 S0-3의 태스크당 학습 파라미터는 4,088,064개로 같다. S0-2는 $t\ge1$에서 visual을 제외한다. 아래 CoME 배포량은 0-0 통과 조건이다.

| Arm | 공유 축 ($O(1)$) | 과제별 확장 축 ($O(T)$) | 태스크당 학습 / 8과제 배포 저장 | 추론 정책 | 검증하는 가설 |
|---|---|---|---|---|---|
| **S0-0 (Anchor)** | 없음 (태스크별 visual) | Warm `Q/V + Dec Cross-O` (84층) | `2.61M` / `20.91M` | Top-1 | 현재 최고선의 동일 조건 `val` 기준 |
| **S0-1 (순수 확장 천장)** | 없음 (태스크별 visual) | Warm **132층 전체** (Self-Attn `q,v` + FFN `wi,wo` + Cross-Attn `q,v,o`) | `4.09M` / `32.70M` | Top-1 | **RQ1:** FFN LoRA 추가로 Replay 없이 습득 천장이 열리는가? |
| **S0-2 (시각 동결 대조)** | **Visual만 Task 0 이후 동결** | Warm 132층 전체 | `4.09M`(t=0) / `2.51M`(t≥1); 배포 `21.64M` | Top-1 | **RQ2a:** 시각 모듈을 1개로 고정해도 성능이 유지/상승하는가? |
| **S0-3 (`CoME-LoRA`)** | Visual + Self-Attn(48) + FFN(48) 병합($t\ge1$: $\alpha\in[0.08,0.30]$) + 병합 후 $\delta_t$ 1 pass 재적합 | Dec Cross-Attn `q,v,o`(36층)만 잔차 확장 | `4.09M` / **`5.12M`** | Top-1 | **RQ2b:** 적은 저장량으로 저망각과 AP 향상을 함께 얻는가? DL·DO 역전이는 별도 보고한다. |
| **S0-4 (`CoME-LoRA` 1× Mix)** | S0-3과 동일 체크포인트 (재학습 없음) | S0-3과 동일 체크포인트 | `4.09M` / **`5.12M`** | **1× Soft Top-2 LoRA Mix** | **RQ3:** 2회 디코딩 없이 가중치 공간 합성이 Top-1을 넘는가? |

0-A는 seed 10 단일 실행이다. seed 간 잡음 추정은 보류된 리버털 Task 2 결과에 의존하며, 1.0 WUPS 미만의 성능 차이는 우위로 해석하지 않는다.

- **사전 고정 Go/No-Go 기준 (결과 열람 전 확정):**
  1. **성능 Go:** S0-3 또는 S0-4 중 **같은 arm**의 최종 val AP₈과 AP₇(−DB)이 모두 S0-0 대비 ≥ +1.0 WUPS(위의 대응 분할). ER·SCoT test 점수를 val 기준선으로 쓰지 않는다.
  2. **망각 Go:** S0-3의 전체 val max-Forget < 0.5.
  3. **효율 Go:** 0-0 통과 시 8과제 배포 추가 파라미터 5.12M(S0-0 대비 −75.5%). 실패 시 위의 대체 기준을 적용한다. 1× 처리량은 Stage 1 실측 항목이다.
  4. *(만약 `S0-3`에서 공유 축 드리프트로 망각이 `> 1.0`으로 커지면)* → `α` 상한 축소(`0.15`), 시각 축 동결(`α_vis = 0`), 또는 잔차 직교 정규화를 Stage 0 후속 진단(역시 `val` 전용)으로 조정한다.

**보고 지표(게이트 아님):** BWT, DL·DO 과제별 BWT, 병합 층별 $s_\ell$와 $\alpha_\ell$ 분포 및 투영 발동 횟수, 재적합 전후 대각선 차이(병합 직후·재적합 직후 같은 문항), 본 학습·재적합 업데이트 수를 기록한다.

- **0-B. 2차 판별 (NExT-QA 통과 직후, `val` 전용)**
  1. **VQAv2 standard (`val`, seed 66666):** S0-0과 확정된 CoME-LoRA를 1회 비교하여 S0-0 대비 val AP 차이만 판정한다. ER·SCoT와의 test 비교는 Stage 1에서 한다.
  2. **NExT-QA Composition 1개 진단 fold (`G2`, `val`):** 기존 `Q/V+O`가 SCoT에 가장 크게 졌던 `G2`(`−1.86`)에서 `CoME-LoRA`가 Novel 조합을 실제로 회복하는지 확인.

#### 0-C. NExT-QA SCoT replay-off 진단 (선택과 독립)

Public SCoT, NExT-QA standard, LR `1e-3`, seed 10에서 `memory=False, m_size=0`으로 1회 실행한다. 나머지는 replay-on #2929614와 동일하게 유지한다. 같은 native **test** 행렬에서 AP₈, AP₇(−DB), Forget, BWT, 습득 및 DL·DO의 CH 전→후 변화를 나란히 보고한다. 목적은 replay 제거 시 DL·DO 역전이가 유지되는지 확인하는 것이며, **CoME 선택이나 Go 판정에는 사용하지 않는다.**

구현 전 [기존 guard](../scripts/yonsei_dc1/scot_ablation.py#L48)를 확인한다(NExT-QA replay-off 차단). #2929614 launcher 원본은 `scripts/`가 아니라 [보관된 실행 디렉터리](../artifacts/yonsei-dc1/matched-baseline-lr1e3-20261127/scot/)에 있다. [원 launcher](../artifacts/yonsei-dc1/matched-baseline-lr1e3-20261127/scot/train-reload.sbatch)와 [프로토콜 계약](../artifacts/yonsei-dc1/matched-baseline-lr1e3-20261127/scot/protocol-contract.json)을 먼저 대조한다. 같은 DC1 RTX 3090을 사용하고, 불가능하면 SCLAB3 L40S에서 실행하여 **하드웨어가 다른 비교**로 표시한다.

---

### Stage 1 — Protocol A 본 실험 완주 (VL-T5, VQAv2 & NExT-QA)

Stage 0-A·0-B를 모두 통과해 **단일 최종 구조와 하이퍼파라미터를 동결한 뒤**에만 Test 분할 본 실험을 실행한다.

1. **표준 순차 평가 (Multi-seed, 3 seeds):**
   - VQAv2 Standard (10-task, 3 seeds) & NExT-QA Standard (8-task, 3 seeds): 최종 AP, Acquisition, max-Forget, BWT의 **평균 ± 표본 표준편차(`n=3`)** 보고.
   - 동일 조건 비교군: Vanilla, ER, public SCoT, paper SCoT, 기존 Warm Q/V, Warm Q/V+cross-O LR `1e-3`(현재 NExT-QA 앵커), SCoT replay-off. VQAv2에서는 MagMax replay-off 기존 측정도 구분해 함께 보고한다.
2. **조합 일반화 평가 (5-fold Composition):**
   - VQAv2 G1–G5 (native 9-type + 문헌 6-type) & NExT-QA G0–G4 (AP₇ + DB 제외 AP₆): Novel / Seen 전 fold 완주 및 5-fold 균등 평균.
3. **필수 Ablation 및 비용 실측:**
   - 구성요소 분해(공유 병합 축 / 충돌 투영 / 잔차 위치 / Soft Top-$K$ / SVD 체크포인트 압축 / 병합 후 재적합 제거 / router 특징: 임베딩 vs $W_0$ encoder). 첫 과제 이후 $\alpha\equiv0$, $\alpha\equiv1$, 상수-$\alpha$ 대조는 Stage 0에 추가하지 않는다. 첫 과제 지배 또는 상수 보간 여부를 분리하는 **Stage 1 ablation 후보이며 실행 전 사용자 승인이 필요**하다.
   - 정순·역순(Order sensitivity),
   - Router feature 메모리 sweep,
   - 단일 L40S 배치 처리량(ms/Q, Q/s) 및 저장 파라미터·학습 GPU-hours 실측.

---

### Stage 2 — Protocol B 최신 MLLM 확장 (LLaVA-7B, CL-MoE 프로토콜)

CVPR/ICML 메인 심사에서 **“VL-T5 단일 백본 한계”를 완전히 차단**하기 위해, Stage 1에서 확정된 `CoME-LoRA` 원리를 LLaVA-7B로 이식한다.

- **데이터·프로토콜:** [CL-MoE](../papers/2503.00413v1-CLMoE.pdf) 원 설정(VQAv2 10-task 정방향 및 역방향, task당 1 epoch, 공식 `eval_vqav2.py` scorer, AP 및 diagonal-AF).
- **이식 매핑 (LLaVA-7B):**
  - 공유 병합 축($O(1)$): Vision-Language Projector (`mm_projector`) + LLM FFN(`gate_proj, up_proj, down_proj`) 공유 $\Delta W$ 충돌-인지 병합.
  - 과제 잔차 축($O(T)$): LLM Attention(`q_proj, v_proj, o_proj`) 소형 잔차 LoRA 은행 + 1× 가중치 공간 합성.
  - LLM FFN 병합도 이를 거친 router 특징을 바꾸므로 같은 임베딩 router 원칙을 적용한다. `ours_llava`의 현재 router 특징 경로는 미확인이며 Stage 2 착수 전에 확인한다.
- **목표 기준선:** Replay 0개로 CL-MoE(정방향 AP `51.34`, 역방향 `57.08`) 및 SCoT LLaVA와 비교한다. [SCoT Table 7A](./benchmarks.md)의 AP / AF는 replay 5k `48.32 / 0.13`, replay 없음 **`43.17 / 2.31`**이다.

---

### Stage 3 — 논문 구성안 (CVPR / ICML 8~9쪽 메인 본문)

1. **Section 1 (Introduction):** “망각이 작은 모델은 무엇을 배웠는가?” — 기존 실측 분석을 핵심 동기로 제시하고, Merging vs. Expansion의 구조적 딜레마와 `CoME-LoRA`의 4대 기여 요약.
2. **Section 2 (Related Work):** Continual VQA(VQACL, QUAD, SCoT, CL-MoE), Continual Visual Instruction Tuning(SMoLoRA), Expandable PEFT(SEMA) 및 Model Merging과의 차별점.
3. **Section 3 (Empirical Diagnosis of Continual VQA):** 기존 초고에서 확보한 정밀 분석(습득 vs. 보존 vs. BWT 분해, 시각 격리와 Novel 조합 한계, 오라클 전문가 갭)을 **핵심 동기 섹션**으로 압축 제시.
4. **Section 4 (Method: `CoME-LoRA`):** 이중 축 분해, $\Delta W$-공간 충돌-인지 병합 수식, 1× 가중치 공간 잔차 합성, 복잡도·저장량 분석.
5. **Section 5 (Experiments):**
   - Table 1–2: VL-T5 VQAv2 & NExT-QA Standard(3-seed) + 5-fold Novel/Seen Composition 주표.
   - Table 3: LLaVA-7B 정·역방향 주표 (CL-MoE·SCoT 대비).
   - Table 4–5 & Figures: 구성요소 Ablation, BWT/Acquisition 궤적 히트맵, 파라미터·추론 속도(1×) 효율 비교, 정성 예시.
6. **Section 6 (Conclusion & Limitations):** 한계(공유 축 드리프트 조건, 태스크 경계 인지 가정 등) 명시 및 결론.

---

## 5. 구현 아키텍처 및 서버 운영 안전 규칙

### 5.1 신규 코드 배치 (기존 자산 100% 보존)
기존 `ours_core/lora.py`, `ours_vlt5/src/ours_vlt5.py`, `artifacts/`, 그리고 SCLAB3의 봉인된 payload(`/data/midori/ours-xattn-o-comp-6666-v1/payload`)는 **수정하지 않는다**.

- `ours_core/come_lora.py`:
  - `ConsolidatedLoRALinear` (`W_0` 동결 + 누적 $\bar{\Delta W}_{\text{sh}}$ 버퍼 + 현재 태스크 LoRA + `consolidate()` 충돌-인지 병합)
  - `ConsolidatedLoRALinear.consolidate()`는 층별 `(s_ℓ, α_ℓ, projected: bool)`을 반환·기록한다. $c_t$와 $\alpha_t$를 저장하고, §2.1 대안에서는 과제별 $A_t,B_t$도 보존해 누적 $\Delta W$를 정확히 재구성한다.
  - `ResidualLoRALinear` (과제별 잔차 LoRA 은행 + 단일 패스 per-sample soft top-$K$ 가중합 forward)
  - `CoMEBank` (단일 공유/병합 `visual_embedding` + 공유 트렁크 + 잔차 은행 통합 관리, strict save/reload)
- `ours_vlt5/src/come_vlt5.py` & `ours_vlt5/src/come_trainer.py`:
  - VL-T5 132개 타깃(Self-Attn `q,v` 48 + FFN `wi,wo` 48 + Dec Cross-Attn `q,v,o` 36) 부착 및 `S0-0`~`S0-4` 모드 전환
  - `come_vlt5.py`: `embedding_router_features(model, batch) -> Tensor[B, 2816]`는 §2.3 순서·정규화·pad 마스크를 따른다. 기존 `ours_vlt5.py`의 `router_features`는 수정하지 않는다.
  - `come_trainer.py`: S0-3의 과제 종료 순서는 **학습 → consolidate → ($t\ge1$) 현재 $\delta_t$ 재적합 → 단계 평가**다. S0-4는 이 체크포인트를 공유한다.
- `tests/test_come_lora.py`:
  - 로컬 CPU 단위 테스트 (병합 수식 정확도, $s_\ell < 0$ 직교 투영 검증, $W_0$ 비트 단위 불변성, soft top-$K$ forward의 수동 루프 등가성, strict checkpoint save/reload 일치)
  - `consolidate()` 전후 동일 입력의 임베딩 router 특징이 비트 단위로 같은지, 재적합 중 공유 트렁크·visual의 grad가 `None`이고 값도 불변인지, 저장된 인자·계수로 재구성한 $\Delta W$가 누적 버퍼와 일치하는지(fp32, `atol=1e-6`, `rtol=0`) 검증한다.
- `scripts/stage0_come/`:
  - SCLAB3 실행 스크립트 (기존 봉인된 `/data/midori/ours-xattn-o-comp-6666-v1/payload`의 Python·모델·NExT-QA 데이터를 **읽기 전용**으로 참조, 새 출력 경로 `/data/midori/come-stage0-*` 사용)
  - 0-0 CPU 게이트 스크립트와 0-C 독립 진단 실행 블록을 포함한다. 0-C 출력·결과는 CoME 선택 경로와 분리한다.

### 5.2 서버 실행 규칙 (`AGENTS.md` & `SCLAB3.md`)
- 모든 SCLAB3 명령은 **에이전트가 명령 블록을 제시하고 사용자가 직접 실행**하며, 기존 파일·환경을 수정·삭제하지 않는다.
- 실행 직전 `nvidia-smi`, `df -h /data`, `free -h`로 유휴 L40S와 여유 공간을 확인한 뒤 진행한다.
- Smoke 실행은 경로·직렬화 검증 용도로만 쓰며 본 실험·Stage 0 판정 수치로 사용하지 않는다.
