# Task 1A: LR-matched Warm Q/V composition (no decoder cross-attention O)

The first L40S attempt `warm6666-20261202T030444Z` stalled in multiprocessing socket creation on all five folds. The replacement uses a private short `/data/midori/mp-*` temporary directory per fold; output directories, training settings and validation gates are unchanged. Do not start 1B until a new five-fold summary verifies.

**Recovery for this incident only (operator, from local checkout):** run `bash scripts/rebuttal/warm_comp/stop_stuck.sh` then, only on success, `bash scripts/rebuttal/warm_comp/restart.sh`. Do not delete failed outputs, reuse the failed attempt ID, or run C1 alongside the repair. The original manual staging procedure below remains available for separate fresh attempts.

## Local checkout: inspect / stage

From the local CLMoE-VQE checkout, in the **operator's** terminal:

```bash
bash scripts/rebuttal/warm_comp/stage.sh
```

This checks the actual model, dataset, NLTK and training dependencies against pinned readiness using the bundled interpreter, checks native CSV task/group populations, then transfers **only `run.py` and `science.py`** into a fresh private directory. Retain the printed `export ID=...` line. The local receipt in `results/rebuttal_experiments/task1a_warm_comp/input-checks/$ID/` is evidence of preparation only. No training, service installation or remote execution of the uploaded code occurs in this step.

For local inspection without staging, run `python3 -B scripts/rebuttal/warm_comp/run.py plan --assets artifacts/sclab3/xattn-o-comp/payload`. The ordinary server user must have access to `/data/midori/ours-xattn-o-comp-6666-v1/payload` and its sibling `control/manifest.json`. If either is missing, stop: do not rebuild or modify that donor, or fall back to the generic/cold Q/V trainer.

## Ordinary SCLAB3 user: execute and admit outputs

Use `/data/midori` as the working directory (confirm `/data` working space before starting; no symlinked result directories). Paste the `export ID=...` line printed above. Check the actual allocation against current work; an idle-looking GPU is not permission. Use only an assigned, available **L40S** and enter its complete `GPU-...` UUID, not minor 0/L40, a display index, or a historical UUID. Do not interrupt other work. Single-fold sequential execution below needs 56 GiB available RAM and at least the donor's 3 GiB/fold budget plus 17 GiB free disk on admission. Ensure room for the retained checkpoints for all five folds and collected outputs. Multiple authorized L40S can run *distinct* folds, one per UUID, provided RAM/disk support them; the sequential command is sufficient.

```bash
set -euo pipefail; : "${ID:?use the exact staged attempt ID}"
cd /data/midori; umask 077
ASSETS=/data/midori/ours-xattn-o-comp-6666-v1/payload
PY=$ASSETS/python/bin/python3.10; ENTRY=$PWD/rebuttal-code-$ID/run.py
nvidia-smi --query-gpu=index,name,uuid,memory.used,utilization.gpu --format=csv
nvidia-smi; df -h .; free -h
read -r -p 'Assigned idle L40S GPU UUID: ' CUDA_VISIBLE_DEVICES; export CUDA_VISIBLE_DEVICES
"$PY" -B "$ENTRY" init --attempt "$ID"
for fold in G0 G1 G2 G3 G4; do
  "$PY" -B "$ENTRY" fold --attempt "$ID" --fold "$fold"
done
"$PY" -B "$ENTRY" aggregate --attempt "$ID"
"$PY" -B "$ENTRY" verify --attempt "$ID"
```

Admission repeats after materialization. It checks live L40S name, UUID mapping, zero utilization, ≤64 MiB, no compute contexts, and approved display identity. The worker independently checks the host, single visible L40S, BF16, script identity, Python and pinned package inventory. A nonzero exit or missing fold certificate is **not a result**. Inspect `train.log`, `validate.log`, `test.log`. Keep partial outputs; `fold` refuses an existing fold directory. If stopped **before the fold directory exists**, rerun only missing folds with the same ID (not `init`). If a fold actually failed mid-attempt, preserve it; arrange an explicitly new attempt. Do not mix folds across IDs or program hashes.

### Only if an assigned L40S has an unreadable display process

If the sole rejection on the assigned UUID is `graphics_unverified` → `proc_exe_permission_denied`, the host administrator may independently confirm the display and existing assignment using the previously reviewed standalone receipt issuer, **scoped to this new 1A attempt**. No new service or sudo grant, no ordinary-user training as root. No old +O/other-task receipt will be accepted. Other refusal reasons require resolving the underlying resource issue. The receipt is valid for at most one hour for the verified process identity; issue afresh before a later fold if needed.

In the administrator's own trusted Bash session on SCLAB3, set `ID` to the exact staged ID and `GPU` to the independently assigned UUID (or paste their values at the prompts). This makes a private root-owned copy, compares its digest to the frozen issuer **before executing anything**, and changes only the campaign literal in that private copy. The original payload is never modified.

```bash
set -euo pipefail; umask 077
read -r -p 'Attempt ID: ' ID; [[ $ID =~ ^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$ ]]
read -r -p 'Assigned idle L40S UUID: ' GPU
D=$(mktemp -d /run/rebuttal-display-XXXXXXXX)
cp -- /data/midori/ours-xattn-o-comp-6666-v1/payload/scripts/sclab3/xattn_o_comp/allocation.py "$D/original.py"
printf '%s  %s\n' 002329b4cebbb38d663b67541388d15d178aeced97f286b2e16e937bdc04dd9e "$D/original.py" | sha256sum -c -
sed "s/^CAMPAIGN = 'ours-xattn-o-comp-6666-v1'$/CAMPAIGN = 'task1a_warm_comp-$ID'/" "$D/original.py" > "$D/allocation.py"
diff -u "$D/original.py" "$D/allocation.py" || test "$?" = 1  # review: exactly the campaign literal
grep -Fx "CAMPAIGN = 'task1a_warm_comp-$ID'" "$D/allocation.py"
/usr/bin/python3 -I "$D/allocation.py" "$GPU"
```

The ordinary user then resumes **only** unattempted folds, followed by `aggregate` and `verify`. Do not reuse or transfer receipts, widen thresholds or run the training code with administrator privilege.

## Local operator: collect without overwriting

From the original local checkout, use the same `ID` and `HOST`. A new receive directory is mandatory. Preserve the server originals. Copy every certificate input including stage/final banks, traces, logs and predictions; exclude only disposable caches, scratch, the materialized donor tree and its asset links. `verify` recomputes all certified hashes and fold/aggregate metrics on CPU without importing weights.

```bash
set -euo pipefail; : "${ID:?same attempt ID}"; HOST=user@165.132.172.62
base=results/rebuttal_experiments/task1a_warm_comp
mkdir -p "$base"; mkdir "$base/$ID"
rsync -a --exclude='cache/' --exclude='tmp/' --exclude='runtime-cache/' --exclude='scratch-*/' --exclude='**/inputs/native/' \
  -e 'ssh -o StrictHostKeyChecking=yes -o ForwardAgent=no -o ClearAllForwardings=yes -o ControlPath=none' \
  "$HOST:/data/midori/$base/$ID/" "$base/$ID/"
python3 -B scripts/rebuttal/warm_comp/run.py verify --assets artifacts/sclab3/xattn-o-comp/payload --attempt "$ID"
```

## Science / interpretation

- The read-only input manifest is `18cf7b7af7f3fb5cfc9575de8a2293290dea522901a806f36f7e27c8e4625c33`. The materialized **sealed** `VL-T5/src/ours_trainer.py` invokes `previous_qv.initialize_previous_qv` when `--ours_decoder_cross_o` is **absent**. Simply omitting that flag in the generic repo checkout does **not** implement this treatment. Native `attach_ours` and strict reload verify the Q/V architecture, and expansion receipts and stage-bank factor hashes check the previous expert's independent warm A/B copies; no decoder O. The native bank also copies its task-specific visual modules. Frozen pretrained VL-T5; newest expert only; rank 8/alpha 16, ridge-router memory 62 per task, no replay, AdamW base LR 0.001, batch 80/eval 100, native linear schedule per group, warmup 0.1, clip 5, three passes. The native `--fp16` flag enables AMP; the certified runtime overrides autocast to BF16 and asserts BF16 at each training forward. The shared `inputs/population.json` is a **donor asset** receipt carrying the old profile; use `population.json`, `training.json` and `fold.json` one level above it for the actual new treatment.
- Train all eight tasks in order `CW TN TC DL DB DC DO CH`; seed 6666. CW sees all five groups. Following tasks skip the fold's held-out group: 33 group segments, each with its own optimizer. Native ordered IDs and actual row/batch/update counts are checked. Training captures chronological native top-1 scores and predictions; fresh evaluator processes rebuild from this run's own banks. Top-1 replay must match the native trainer. `validation-selection.json` locks one policy from the existing 85-rule grid per **fold** using final-stage, eligible validation questions, never test labels. The same lock is applied to all stages; this is a retrospective trajectory, not online per-stage calibration. The winner may itself be top-1.
- Each `G*/` contains phase logs, `snap/` banks + warm receipts, `decisions-00..07.jsonl.gz` (candidate outputs/token traces), `predictions-00..07.jsonl.gz` (question ID, task, fold, stage, group, panel, both selected experts and answers), `evaluation.json` + `matrix.csv` (lower triangles by policy and panel), and `fold.json` (verified controls and evidence hashes). `group=null` is the all-question diagnostic, **not** an extra official subset. Official novel/seen rows are separate group-specific evaluations. The strict final reload compares native predictions/routes/scores; score replay checks stage population IDs and parity. Stage logs are delimited by `OURS_TASK_BEGIN`, `OURS_GROUP_BEGIN/END` during train and `WARM_QV_TEST_STAGE` during replay.
- `summary.json` and `metrics.csv`: use `.folds.G0.metrics.{hard,cal}.{novel,seen}.{AP7,AP6,BWT}` through G4 and `.macro_mean` for the equal-fold macro. Native WUPS (including DC/DB); seen group scores are size-weighted then rounded by the native scorer. AP7 averages the final CH row over `TN TC DL DB DC DO CH`, AP6 drops only DB's evaluation column; **DB was trained**. BWT averages final minus acquisition score over the six prior official tasks `TN TC DL DB DC DO` (percentage points, not forgetting). The all-question/CW panel is diagnostic. Five folds are different held-out groups at one seed, not five independent seeds. Compare against the previously verified +O summary as **historical**; neither it nor archived LR 1e-4 Q/V is a new Warm Q/V LR 1e-3 result. No numerical contrast until 1A verifies.
