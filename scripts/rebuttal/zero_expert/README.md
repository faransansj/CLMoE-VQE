# Zero-Expert: NExT-QA 조합 추론 (학습 없음)

최종 CH, seed 6666, 기존 warm Q/V(LR `1e-3`)와 Q/V+decoder cross-O(LR `1e-3`) 각각 G0–G4. 학습·모델 다운로드·시스템 환경 수정 없음. `snap/ours_stage_07_CH.pth`는 기존 validation lock 및 최종 단계 문항별 예측과 직접 결속된 체크포인트다. 비교 단위는 **같은 bank·fold·문항**이다.

| 근거 / 연구 질문 | 이 실험에서 고정하는 것 |
|---|---|
| [VQACL](../../../papers/Zhang_VQACL_A_Novel_Visual_Question_Answering_Continual_Learning_Setting_CVPR_2023_paper.pdf) §5.1–5.3, Tables 1–3 (PDF pp.6–7); [QUAD](../../../papers/2502.04469v2-QUAD.pdf) §4.2, Tables 1–2 및 §5 Table 3 (PDF pp.5–7) | Native NExT-QA WUPS, 다섯 held-out 그룹의 Novel/Seen 분리, 유형 macro 및 구성요소 대조. 전체 학습 궤적·망각·원 논문 비교군은 [기존 실험](../../../docs/experiment-plan.md)의 범위이며 최종 CH만으로 다시 추정하지 않는다. |
| Phase 1: 과제 ID를 아는 단일 expert의 이득과 추론 정책의 손실 구분 | 기존 Top-1 및 validation에서 선택한 Native Calibrated를 재현한다. Oracle은 해당 과제의 단일 expert이며 이론적 상한이 아니다. Prob-Mix는 별도 처치다. Oracle−Native Calibrated와 Oracle−Prob-Mix를 구분한다. |
| Phase 2: Prob-Mix에서 불확실성에 따른 개입 축소가 유용한가? | 기존 라우터의 점수로부터 만든 확률은 보정 정확도가 검증된 사후확률이 아니다. Hard는 Base/Prob-Mix 답을 재사용, Soft는 감쇠한 모델에서 다시 생성한다. 양쪽 모두 Prob-Mix와 비교한다. |

**선택 규칙:** 각 bank/fold의 원래 eligible validation에서 CW 및 held-out 그룹을 제외한 Seen AP₇을 최대화한다. Hard `τ=0.3,0.5,0.7,0.85`, Soft `γ=0.5,1,2,4`; 정확한 동점은 큰 값(개입 변경 최소) 우선. 테스트에서 재선택하지 않는다. DB 포함 AP₇, DB 제외 AP₆, DB 단독을 별도로 읽는다. Fold는 독립 seed가 아니다. DB 개선과 AP₇ 개선만으로 다른 유형까지 개선됐다고 보거나, fallback 실패만으로 부호 충돌을 판정하지 않는다.

**모델 경로:** `p=softmax(ridge_scores)` (온도 1, CW 포함 8 experts). `Base`는 bank 전체 off 상태로 원본 visual embedding과 backbone을 사용한다. `Oracle`은 정답 과제의 LoRA와 visual expert를 함께 선택한다. `Prob-Mix`는 LoRA **잔차**와 각 expert에서 정규화까지 수행한 **visual embedding 출력**을 각각 `p`로 혼합한다. Soft는 양쪽 개입을 `1−H^γ`만큼 남긴다. 따라서 Oracle−Base는 LoRA 단독 효과가 아니며, 원본 visual 경로의 사전학습 품질도 보증하지 않는다.

## 1. 로컬 저장소에서 코드만 전송 (사용자 실행)

```bash
bash scripts/rebuttal/zero_expert/stage.sh
```

출력된 `export ID=zero-...`를 저장한다. 새 `/data/midori/$ID`에 실행 코드와 SHA256SUMS만 쓰며 이 단계에서는 추론하지 않는다. 기존 서버 donor `ours-xattn-o-comp-6666-v1/{payload,runs}`와 `results/rebuttal_experiments/task1a_warm_comp/warm6666-20261202T111617Z`가 필요하다. 다른 학습 결과나 공유 환경으로 대체하지 않는다.

## 2. SCLAB3 일반 `user` Bash: 배정 확인 후 순차 실행

```bash
set -euo pipefail; umask 077
# 1단계에서 출력된 export ID=... 를 먼저 붙여넣는다.
: "${ID:?paste the staged ID}"; cd "/data/midori/$ID"
PY=/data/midori/ours-xattn-o-comp-6666-v1/payload/python/bin/python3.10
nvidia-smi; df -h .; free -h
read -r -p '이번 실험에 배정된 유휴 L40S 전체 UUID (GPU-...): ' CUDA_VISIBLE_DEVICES
export CUDA_VISIBLE_DEVICES PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
for fold in G0 G1 G2 G3 G4; do
  for bank in qv qvo; do "$PY" -B launch.py "$bank" "$fold"; done
done
```

`results/{qv,qvo}/G*.log`에서 진행·오류를 본다. 운영자가 독립적으로 배정과 유휴 상태를 확인한 UUID만 입력한다. 영수증이나 관리자 실행은 필요 없다. 지정 GPU에서 `nvidia-smi`가 `/usr/bin/gnome-shell`로 보고한 16 MiB 이하 graphics-only 컨텍스트는 `/proc/PID/exe`가 권한 때문에 안 보여도 현재 소유자가 `gdm`이면 허용하고 해당 PID를 로그에 기록한다. 실행 파일 자체를 인증한 것은 아니다. 연산 프로세스, 불명확한 텔레메트리, 0% 초과 사용률, 64 MiB 초과 점유, RAM·디스크 부족은 여전히 거부한다. 여러 GPU 사용 시 독립 배정된 UUID별로 서로 다른 fold를 실행한다. 기존 로그·출력은 덮어쓰지 않는다.

## 3. 10개 bank/fold 완료 후 집계 및 회수

각 fold의 `lock.json`은 테스트 전 고정한 선택, `val-samples.jsonl.gz`·`test-samples.jsonl.gz`는 문항별 추론·채점 기록이다. `report.json`은 두 원래 정책의 재현 및 해당 fold 평가가 끝나야 생성된다. `summary.json`의 `equal_fold_mean`은 각 bank의 5-fold 균등 평균이다. `route_native`는 Oracle−Native Calibrated, `route_mix`는 Oracle−Prob-Mix, `adapter_gain`은 Oracle−Base, `hard_gain`·`soft_gain`은 각각 Prob-Mix 대비 차이(점수 %p)다.

서버에서 동일 디렉터리, 동일 `PY` 사용:

```bash
set -euo pipefail; set -C
"$PY" -B scoring.py results > summary.pending.json
mv -n -- summary.pending.json summary.json
```

로컬에서 아래 블록을 실행한다. 서버 원본은 삭제·이동하지 않는다. `native/`, `inputs/`, 런타임 캐시 및 임시 파일을 가져올 필요가 없다.

```bash
set -euo pipefail; umask 077; : "${ID:?same staged ID}"
dest="results/rebuttal_experiments/zero_expert/$ID"; mkdir -p "$(dirname "$dest")"; mkdir "$dest"
rsync -a --exclude='native/' --exclude='inputs/' --exclude='runtime-cache/' --exclude='scratch*/' \
  -e 'ssh -o StrictHostKeyChecking=yes -o ForwardAgent=no -o ClearAllForwardings=yes -o ControlPath=none' \
  "user@165.132.172.62:/data/midori/$ID/" "$dest/"
```
