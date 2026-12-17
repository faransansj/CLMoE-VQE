# Agent Instructions

## 연구 실험 설계 원칙 — 사용자 지정, 모든 후속 실험에 적용

- 실험은 `papers/`의 기존 논문들을 직접 읽고, **논문들이 공통으로 수행하는 실험 방법과 평가 체계를 기반으로** 설계한다. 에이전트가 임의로 만든 편의적 실험으로 대체하지 않는다.
- 실험 계획에는 논문별 근거(파일명, 절·표·페이지), 공통 실험, 프로토콜별 필수 실험, 실행할 실험의 대응 관계를 기록한다. 공통 실험은 필수이며, 누락한 상태에서 전체 실험 완료를 선언하지 않는다.
- 서로 다른 연구 설정을 억지로 통일하지 않는다. Backbone, 데이터·분할, task 순서, fold, seed·반복 횟수, 학습 예산, replay memory, 비교군, 평가 지표·scorer는 해당 논문 및 공식 코드의 프로토콜을 따른다.
- 최종 평균 점수만이 아니라, 논문들에서 공통적으로 검증하는 망각·학습 과정·구성요소 기여 등도 실험 대응표에 포함한다. 어떤 항목이 공통인지는 원문으로 확인하며 추측하지 않는다.
- 논문·공식 코드의 설정 불일치나 미기재 항목은 명시하고 확인한다. 임의의 seed 수, 데이터 부분집합, epoch, 비교군 축소 등을 논문 설정인 것처럼 사용하지 않는다.
- 논문에 없는 신규 실험·설정 변경은 연구 질문과 근거를 제시하고 **사용자의 명시적 승인 후** 실행한다. 공통 실험 생략·축소도 사전 승인이 필요하다. 추가 실험은 필수 재현 실험을 대체하지 않는다.
- GPU 여유는 독립 실험의 병렬 실행에 활용하되 프로토콜을 바꿀 근거가 아니다. Smoke는 실행 경로 검증용으로만 구분하며 본 실험 결과로 취급하지 않는다.

## 연구실 서버 작업

- SCLAB 서버 작업은 사용자 실행: 에이전트는 명령 블록 제시 → 사용자 실행·로그 회수 → 에이전트 분석·다음 명령. 
- SCLAB 서버 작업시 사용자의 승인 없이 파일을 삭제하지 않는다.
- SCLAB 서버 작업시 uv 가상환경외에 시스템의 환경이랑 드라이버를 건드리지 않는다.
- 사용자가 승인한 추가 조회는 관리자가 `--add-storage-report`로 `SCLAB3_STORAGE_REPORT_READY`를 확인한 후 같은 전용 키의 정확한 `storage-report` 한 명령만 허용한다. 11월 2일 두 smoke run의 checkpoint 메타데이터만 조회한다. 임의 경로·파일 내용·삭제·셸·공유 계정은 허용하지 않는다.
- 연구실 서버는 **SCLAB3 (`user@165.132.172.62`)**다. 작업 전에 로컬 운영 문서 `/home/midori/servers/README.md`와 `/home/midori/servers/SCLAB3.md`를 읽는다. 다른 머신에서 이 경로가 없으면 Beads의 `sclab3-server-context` 기억을 참고하되, 미확인 사용 권한을 추정하지 않는다.
- 기본 작업 위치는 **`/home/user/midori`**다. 사용자가 제공한 장비·환경 정보는 서버 문서에 보존하고 반복해서 전체 출력을 요청하지 않는다. 실행 직전 변동 가능한 자원 상태만 필요에 따라 확인한다.
- 2026-10-26 제공 정보에서 루트 파일시스템은 98% 사용 중이다. 대용량 환경·데이터·체크포인트를 홈에 무조건 설치하지 않는다. `/data` 사용 권한과 실제 mount를 확인한 후 `midori` 작업 경로에서 접근하도록 구성한다. 기존 환경·다른 사용자 파일을 수정하거나 삭제하지 않는다.
- SCLAB3에 DC1/DC2의 SLURM 규칙을 전용하지 않는다. GPU 유휴 상태는 전용 사용 허가가 아니며, 할당·공유 규칙은 별도로 확인한다.
- SCLAB3 작업은 원칙적으로 사용자가 실행한다. 단 사용자가 명시적으로 승인한 경우에는 ssh로 접속해서 작업할 수 있다. 다만 각 작업들에 대해서 어떤 의도로 작업을 했는지 보고하고 이에 대한 잠재적 리스크를 스스로 확인한뒤 진행한다.

This project uses **bd** (beads) for issue tracking. Run `bd prime` for full workflow context.

> **Architecture in one line:** Issues live in a local Dolt database
> (`.beads/dolt/`); cross-machine sync uses `bd dolt push/pull` (a
> git-compatible protocol), stored under `refs/dolt/data` on your git
> remote — separate from `refs/heads/*` where your code lives.
> `.beads/issues.jsonl` is a passive export, not the wire protocol.
>
> See [sync-concepts](https://github.com/gastownhall/beads/blob/main/docs/core-concepts/sync-concepts.md)
> for the one-screen overview and anti-patterns (don't treat JSONL as the
> source of truth; don't `bd import` during normal operation; don't
> reach for third-party Dolt hosting before trying the default).

## Quick Reference

```bash
bd ready              # Find available work
bd show <id>          # View issue details
bd update <id> --claim  # Claim work atomically
bd close <id>         # Complete work
bd dolt push          # Push beads data to remote
```

## Non-Interactive Shell Commands

**ALWAYS use non-interactive flags** with file operations to avoid hanging on confirmation prompts.

Shell commands like `cp`, `mv`, and `rm` may be aliased to include `-i` (interactive) mode on some systems, causing the agent to hang indefinitely waiting for y/n input.

**Use these forms instead:**
```bash
# Force overwrite without prompting
cp -f source dest           # NOT: cp source dest
mv -f source dest           # NOT: mv source dest
rm -f file                  # NOT: rm file

# For recursive operations
rm -rf directory            # NOT: rm -r directory
cp -rf source dest          # NOT: cp -r source dest
```

**Other commands that may prompt:**
- `scp` - use `-o BatchMode=yes` for non-interactive
- `ssh` - use `-o BatchMode=yes` to fail instead of prompting
- `apt-get` - use `-y` flag
- `brew` - use `HOMEBREW_NO_AUTO_UPDATE=1` env var

<!-- BEGIN BEADS INTEGRATION v:1 profile:minimal hash:46cd31e7 -->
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
   bd dolt push
   git push
   git status
   ```
5. **Hand off** - Summarize changes, validation, issue status, and any blocked sync/commit/push step

**Critical rules:**
- Explicit user or orchestrator instructions override this Beads block.
- Do not commit or push without clear authority from the active profile or the current user request.
- If a required sync or push is blocked, stop and report the exact command and error.
<!-- END BEADS INTEGRATION -->

<!-- BEGIN BEADS CODEX SETUP: generated by bd setup codex -->
## Beads Issue Tracker

Use Beads (`bd`) for durable task tracking in repositories that include it. Use the `beads` skill at `.agents/skills/beads/SKILL.md` (project install) or `~/.agents/skills/beads/SKILL.md` (global install) for Beads workflow guidance, then use the `bd` CLI for issue operations.

### Quick Reference

```bash
bd ready                # Find available work
bd show <id>            # View issue details
bd update <id> --claim  # Claim work
bd close <id>           # Complete work
bd prime                # Refresh Beads context
```

### Rules

- Use `bd` for all task tracking; do not create markdown TODO lists.
- Run `bd prime` when Beads context is missing or stale. Codex 0.129.0+ can load Beads context automatically through native hooks; use `/hooks` to inspect or toggle them.
- Keep persistent project memory in Beads via `bd remember`; do not create ad hoc memory files.

**Architecture in one line:** issues live in a local Dolt DB; sync uses `refs/dolt/data` on your git remote; `.beads/issues.jsonl` is a passive export. See https://github.com/gastownhall/beads/blob/main/docs/core-concepts/sync-concepts.md for details and anti-patterns.
<!-- END BEADS CODEX SETUP -->
