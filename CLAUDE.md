# Project Instructions for AI Agents

This file provides instructions and context for AI coding agents working on this project.

## 연구 실험 설계 원칙 — 사용자 지정, 모든 후속 실험에 적용

- 실험은 `papers/`의 기존 논문들을 직접 읽고, **논문들이 공통으로 수행하는 실험 방법과 평가 체계를 기반으로** 설계한다. 에이전트가 임의로 만든 편의적 실험으로 대체하지 않는다.
- 실험 계획에는 논문별 근거(파일명, 절·표·페이지), 공통 실험, 프로토콜별 필수 실험, 실행할 실험의 대응 관계를 기록한다. 공통 실험은 필수이며, 누락한 상태에서 전체 실험 완료를 선언하지 않는다.
- 서로 다른 연구 설정을 억지로 통일하지 않는다. Backbone, 데이터·분할, task 순서, fold, seed·반복 횟수, 학습 예산, replay memory, 비교군, 평가 지표·scorer는 해당 논문 및 공식 코드의 프로토콜을 따른다.
- 최종 평균 점수만이 아니라, 논문들에서 공통적으로 검증하는 망각·학습 과정·구성요소 기여 등도 실험 대응표에 포함한다. 어떤 항목이 공통인지는 원문으로 확인하며 추측하지 않는다.
- 논문·공식 코드의 설정 불일치나 미기재 항목은 명시하고 확인한다. 임의의 seed 수, 데이터 부분집합, epoch, 비교군 축소 등을 논문 설정인 것처럼 사용하지 않는다.
- 논문에 없는 신규 실험·설정 변경은 연구 질문과 근거를 제시하고 **사용자의 명시적 승인 후** 실행한다. 공통 실험 생략·축소도 사전 승인이 필요하다. 추가 실험은 필수 재현 실험을 대체하지 않는다.
- GPU 여유는 독립 실험의 병렬 실행에 활용하되 프로토콜을 바꿀 근거가 아니다. Smoke는 실행 경로 검증용으로만 구분하며 본 실험 결과로 취급하지 않는다.

## 연구실 서버 작업

- SCLAB 서버 작업은 사용자 실행: 에이전트는 명령 블록 제시 → 사용자 실행·로그 회수 → 에이전트 분석·다음 명령. 에이전트 직접 SSH 접속 시도 금지.
- 이번 SCoT NExT-QA composition에만 예외: 관리자가 `scripts/sclab3/install_restricted_service.sh`를 직접 실행하고 `SCLAB3_RESTRICTED_READY`를 확인한 뒤, 에이전트는 `scot-runner@165.132.172.62` 전용 키로 `status`, `logs G0`~`logs G4`, `start-fold G0`~`start-fold G4`만 호출할 수 있다. SSH multiplexing·forwarding을 끄고 기존 host key를 검증한다. 관리자/공유 계정, 임의 명령·셸, SCP/SFTP, 삭제, sudo, 서버 설정 변경은 이 예외 밖이다. 설치 실패 시 기존 사용자 실행 규칙을 유지한다.
- 연구실 서버는 **SCLAB3 (`user@165.132.172.62`)**다. 작업 전에 로컬 운영 문서 `/home/midori/servers/README.md`와 `/home/midori/servers/SCLAB3.md`를 읽는다. 다른 머신에서 이 경로가 없으면 Beads의 `sclab3-server-context` 기억을 참고하되, 미확인 사용 권한을 추정하지 않는다.
- 기본 작업 위치는 **`/home/user/midori`**다. 사용자가 제공한 장비·환경 정보는 서버 문서에 보존하고 반복해서 전체 출력을 요청하지 않는다. 실행 직전 변동 가능한 자원 상태만 필요에 따라 확인한다.
- 2026-10-26 제공 정보에서 루트 파일시스템은 98% 사용 중이다. 대용량 환경·데이터·체크포인트를 홈에 무조건 설치하지 않는다. `/data` 사용 권한과 실제 mount를 확인한 후 `midori` 작업 경로에서 접근하도록 구성한다. 기존 환경·다른 사용자 파일을 수정하거나 삭제하지 않는다.
- SCLAB3에 DC1/DC2의 SLURM 규칙을 전용하지 않는다. GPU 유휴 상태는 전용 사용 허가가 아니며, 할당·공유 규칙은 별도로 확인한다.

<!-- BEGIN BEADS INTEGRATION v:1 profile:minimal hash:1105d646 -->
## Beads Issue Tracker

This project uses **bd (beads)** for issue tracking. Run `bd prime` to see full workflow context and commands.

### Quick Reference

```bash
bd ready              # Find available work
bd show <id>          # View issue details
bd update <id> --claim  # Claim work
bd close <id>         # Complete work
```

### Rules

- Use `bd` for ALL task tracking — do NOT use TodoWrite, TaskCreate, or markdown TODO lists
- Run `bd prime` for detailed command reference and session close protocol
- Use `bd remember` for persistent knowledge — do NOT use MEMORY.md files

**Architecture in one line:** issues live in a local Dolt DB; sync uses `refs/dolt/data` on your git remote; `.beads/issues.jsonl` is a passive export. See https://github.com/gastownhall/beads/blob/main/docs/core-concepts/sync-concepts.md for details and anti-patterns.

## Agent Context Profiles

The managed Beads block is task-tracking guidance, not permission to override repository, user, or orchestrator instructions.

- **Conservative (default)**: Use `bd` for task tracking. Do not run git commits, git pushes, or Dolt remote sync unless explicitly asked. At handoff, report changed files, validation, and suggested next commands.
- **Minimal**: Keep tool instruction files as pointers to `bd prime`; use the same conservative git policy unless active instructions say otherwise.
- **Team-maintainer**: Only when the repository explicitly opts in, agents may close beads, run quality gates, commit, and push as part of session close. A current "do not commit" or "do not push" instruction still wins.

## Session Completion

This protocol applies when ending a Beads implementation workflow. It is subordinate to explicit user, repository, and orchestrator instructions.

1. **File issues for remaining work** - Create beads for anything that needs follow-up
2. **Run quality gates** (if code changed) - Tests, linters, builds
3. **Update issue status** - Close finished work, update in-progress items
4. **Handle git/sync by active profile**:
   ```bash
   # Conservative/minimal/default: report status and proposed commands; wait for approval.
   git status

   # Team-maintainer opt-in only, unless current instructions forbid it:
   git pull --rebase
   git push
   git status
   ```
5. **Hand off** - Summarize changes, validation, issue status, and any blocked sync/commit/push step

**Critical rules:**
- Explicit user or orchestrator instructions override this Beads block.
- Do not commit or push without clear authority from the active profile or the current user request.
- If a required sync or push is blocked, stop and report the exact command and error.
<!-- END BEADS INTEGRATION -->


## Build & Test

_Add your build and test commands here_

```bash
# Example:
# npm install
# npm test
```

## Architecture Overview

_Add a brief overview of your project architecture_

## Conventions & Patterns

_Add your project-specific conventions here_
