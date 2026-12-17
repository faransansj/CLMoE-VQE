# 보관 문서

현재 연구 방향(논문 프로토콜에서의 우위 검증, [../experiment-plan.md](../experiment-plan.md)) 이전의 기록이다. 내용은 수정하지 않고 위치만 옮겼으며, 문서 간 상대 링크는 새 위치에 맞게 고쳤다. 원 산출물(`artifacts/`), 코드(`sema_vqa/`, `sema_multimodal/`, `scripts/`), 설정(`configs/`)은 provenance 경로 보존을 위해 그대로 두었다.

## `blip-preliminary/` — BLIP 기반 expansion 예비 연구

| 문서 | 내용 |
|---|---|
| [README-before-reorg.md](blip-preliminary/README-before-reorg.md) | 정리 전 저장소 README. readout 실험 실행 명령과 vision-side 74개 실험 결과 포함 |
| [RESEARCH_OVERVIEW.md](blip-preliminary/RESEARCH_OVERVIEW.md) | VQA+caption 4-task 멀티모달 연구 개요(G1–G5), 그림은 `figures/` |
| [expansion-learning-results-ko.md](blip-preliminary/expansion-learning-results-ko.md) · [.html](blip-preliminary/expansion-learning-results-ko.html) | G4/G5 결과 보고서 |
| [MULTIMODAL_DESIGN.md](blip-preliminary/MULTIMODAL_DESIGN.md) · [MULTIMODAL_EXPERIMENTS.md](blip-preliminary/MULTIMODAL_EXPERIMENTS.md) · [MULTIMODAL_RESEARCH_SUMMARY.md](blip-preliminary/MULTIMODAL_RESEARCH_SUMMARY.md) | 멀티모달 설계·실험 기록·상세 정리 |
| [VQA_CLOSURE.md](blip-preliminary/VQA_CLOSURE.md) | CL4VQA readout 8-seed confirmation 종료 기록 |
| [멀티모달 CL 논문화 실행 계획.md](blip-preliminary/멀티모달%20CL%20논문화%20실행%20계획.md) · [preregistration-p0-strip.md](blip-preliminary/preregistration-p0-strip.md) | Flickr EOS 진단 이후 계획과 P0 사전등록 초안 |
| [clmoe-expansion-experiment-plan-ko.md](blip-preliminary/clmoe-expansion-experiment-plan-ko.md) | BLIP CL4VQA 정·역방향 24-run 계획 (대체됨) |

## `legacy-llm/` — 초기 LLM-side SEMA POC

[LEGACY_LLM.md](legacy-llm/LEGACY_LLM.md), [RESULTS.md](legacy-llm/RESULTS.md).

## `vqa-scoring/` — VQAv2 채점 속도 최적화 (autoresearch)

[findings.md](vqa-scoring/findings.md), [vqa-scoring-progress.html](vqa-scoring/vqa-scoring-progress.html). 벤치마크 실행은 루트의 `autoresearch.sh`.
