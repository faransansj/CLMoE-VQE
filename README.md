# CLMoE-VQE — Continual VQA with expandable experts

새 VQA task가 들어올 때마다 expert를 확장하는 continual learning 방법을 연구한다. 기존 방법(VQACL, QUAD, SCoT, CL-MoE)보다 낫다는 것을 **각 논문이 사용한 프로토콜과 데이터에서 그대로** 검증하는 것이 현재 목표다.

## 연구 범위

- **Protocol A:** [VL-T5 / VQACL–QUAD 실험 결과](docs/ours-results-a.md). VQAv2와 NExT-QA의 표준·조합 결과를 원 채점기와 설정별로 구분한다.
- **CoME-LoRA:** [NExT-QA S0-0~30, S0-8R 및 영상 진단 V1–V5](experiments/come_lora_nextqa/README.md). 같은 validation과 단일 seed의 탐색이며 test 성능과 별개다.
- **후속 비교:** [L40S 보강 실험](results/rebuttal_experiments/summary.md)은 완료된 측정, 실패 이력과 재실행 조건을 구분한다. LLaVA-7B 비교나 보강 실험 전체의 완료를 뜻하지 않는다.

## 문서

| 문서 | 내용 |
|---|---|
| [두 시각 질의응답 데이터셋의 연속학습 비교와 NExT-QA에서의 디코더 출력 LoRA 분석](experiments/paper_results/reports/nextqa-results-paper.ko.typ) · [PDF](experiments/paper_results/reports/nextqa-results-paper.ko.pdf) | VQAv2·NExT-QA의 기준 비교(10⁻⁴)와 NExT-QA의 출력 투영 후속 실험(10⁻³). PDF 재생성: `uv run --offline experiments/paper_results/scripts/typeset_nextqa.py` |
| [docs/benchmarks.md](docs/benchmarks.md) | 경쟁 모델, 실험 프로토콜, 데이터셋, 지표, 논문 보고 수치와 불일치 |
| [docs/experiment-plan.md](docs/experiment-plan.md) | 단계별 실험 계획, 방법 후보, 실행 규칙 |
| [docs/archive/](docs/archive/README.md) | 이전 BLIP 예비 연구, LLM-side POC, 채점 최적화 기록 |

## 디렉터리

```
docs/                        연구계획·프로토콜·이전 기록
experiments/come_lora_nextqa/ CoME-LoRA 검증 결과·실행 증거
experiments/paper_results/    논문 원고·비교 표·측정 및 집계 코드
results/rebuttal_experiments/ 후속 실행 영수증·집계 결과
ours_*/                      공통 전문가 로직과 백본별 어댑터 구현
sema_vqa/, sema_multimodal/    BLIP 예비 연구
scripts/, tests/, configs/   실행기·검증·설정
papers/, third_party/        참고 논문과 외부 코드 (Git 제외)
artifacts/                   실험 영수증·일부 집계 외에는 Git 제외
autoresearch.sh              별도 VQAv2 CPU 채점 속도 벤치마크
```

모델·데이터와 [문항별 평가 원본](results/rebuttal_experiments/item-evidence.sha256)은 저장소에 넣지 않는다. 실험별 입력·체크포인트와 외부 실행 환경은 각 결과의 재현 절차에서 확인한다.

## 예비 연구 코드 실행

```bash
PYTHONPATH=. .venv/bin/pytest tests -q
```

- 저장소 전체가 아니라 `tests/`만 수집한다. vendored SMoLoRA의 LLaVA registry가 현재 Transformers와 충돌하기 때문이다.
- 실험별 실행 명령은 [정리 전 README](docs/archive/blip-preliminary/README-before-reorg.md)에 있다.

## 작업 규칙

- 작업 추적은 `bd`(Beads)로 한다. [AGENTS.md](AGENTS.md) 참고.
- 원격 서버 작업 전 `~/servers/README.md`와 서버별 지침을 확인한다.
