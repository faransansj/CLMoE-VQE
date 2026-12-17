# Priority 4A/4B — operator runbook (prepared, not measured)

Run **only after** 1A and 1B, the complete Task 2 comparison, and Task 3 have been admitted. No training, downloads, automatic checkpoint substitution, Slurm, or remote submission is part of these programs. Use the ordinary SCLAB3 `user` session, on a single assigned and currently idle **L40S**. Keep the **same UUID across the four timing cells**; other users' jobs are not to be stopped. This is a per-question inverse *batched throughput* comparison, not request latency.

## What is actually available

| Bank | Local evidence | Required for this experiment |
|---|---|---|
| Standard warm Q/V VQAv2, seed 66666, LR `1e-4`; NExT-QA, seed 10, LR `1e-4` | `experiments/paper_results/configs/warm_banks.json` locates the native train argv, stage SHA-256s, retrospective rule and provenance. `artifacts/yonsei-dc1/improvements-20261120/a/runs/A-{VQA,NQA}-STD/snap/` contains warm-init proofs/matrices, **not the stage tensors**. `factorial-20261123/a/attempts/full02/<bank>/warm/` has stage-wise **test** decisions. `topk-calib-20261123/banks/<bank>/warm/` has the **final** validation decisions and chosen rule. | Operator must stage the exact archived `ours_stage_*.pth` files from the recorded original paths, or from a SHA-identical authorized backup. All 10 or 8 stage checkpoints are required for 4A; only the last stage per bank is required for 4B. Do not use first-task controls, reverse, rank 16 or the available LR `1e-3` NExT-QA Q/V weights. Earlier val top-1 scores lack candidate likelihoods; neither these nor filtering the final validation cache creates an online trajectory. |
| Standard warm Q/V+O NExT-QA, seed 10, LR `1e-3` | The eight actual archived weights and locked final rule are in `artifacts/yonsei-dc1/xattn-o-lr1e3-20261127/{runs/A-NQA-STD/snap,evaluation/result-2985411}`. Training GPU RTX 3090, **not** a fresh L40S fit or timing. | Prefer the **completed paired L40S seed-10** +O cell from Task 2. The archival alternative below is specifically for measuring the *original paper bank* on L40S; decide which checkpoint is being reported before timing. Do not pool these. |
| Standard warm Q/V+O VQAv2, seed 66666, LR `1e-4` | No paper +O bank at this setting was identified. | Task 3 `qv_o` must be complete, including its validation lock. Do not use the historical rank-16 run. |

All new model calls in these experiments are on L40S. Evaluating an archived model on L40S does **not** change its training hardware. JSON records both.

**Local, read-only evidence check** (stdlib only; no model import/inference or GPU; missing tensors are reported, not treated as new results):

```bash
python3 -B scripts/rebuttal/evaluation/verify.py --archive
```

Inspect the exact upstream weight locations and expected digests before an authorized transfer:

```bash
python3 - <<'PY'
import json
for b in json.load(open('experiments/paper_results/configs/warm_banks.json')):
    if b['run'] in ('A-VQA-STD','A-NQA-STD'):
        for h in b['checkpoint_hashes']:
            print(b['run'], h['sha256'], h['path'])
PY
```

If those weights cannot be recovered, report the affected 4A/B Q/V cells as unavailable, not zero and not a refit. The checkout contains real NExT-QA `1e-3` controls, but they cannot fill these cells. A trace-only replay cannot measure latency.

## Stage and execute — SCLAB3 user only

Use the private **real** checkout on `/data` used for Tasks 2/3 (not a sealed prior campaign). Keep its relative layout. It must include `scripts/rebuttal/{evaluation,standard}` plus `booktabs.py`, `evaluation_tables.py`, `scripts/sclab3/{xattn_o_v1,xattn_o_comp}`, the native `scripts/yonsei_dc1` Python tools, `experiments/paper_results/{efficiency_measure.py,configs/warm_banks.json}`, and these data-free/source receipts from the workstation:

- `artifacts/yonsei-dc1/improvements-20261120/a/readiness-{vqav2,nextqa}.json.gz`, both `runs/A-*-STD/provenance.json.gz`, and `artifacts/yonsei-dc1/topk-calib-20261123/banks/A-{VQA,NQA}-STD/warm/calib.json`.
- For **archived +O only**, `artifacts/yonsei-dc1/xattn-o-lr1e3-20261127/readiness-nextqa.json`, `runs/A-NQA-STD/provenance.json`, `evaluation/result-2985411/{validation-selection,evaluation}.json`, final-stage `.pth` (custom `--snap` allowed).
- Native read-only source/backbone/resources are the already staged `/data/midori/ours-xattn-o-comp-6666-v1/payload` and `/data/midori/ours-vqa-rank16-66666-v1/bundle/source`. The scripts select code by the **training source hash** (the old Q/V and +O code trees differ). Use the verified dataset layout already bound by Task 3, not a new copy of VQA features on the root disk. For paired +O, `--paired` binds the completed cell's archived `native`, `readiness.json`, `run`, `summary.json`, `validation-selection.json` and `val-decisions.jsonl.gz`; preserve the resolved native paths. File-level inputs/model weights are authenticated before model construction.

In the SCLAB3 shell, from that checkout root, after the earlier priorities finish:

```bash
set -euo pipefail; umask 077
P=/data/midori/ours-xattn-o-comp-6666-v1/payload
PY=$P/python/bin/python3.10
D=$PWD/results/rebuttal_experiments
VQA3=$D/task3/vqacl-standard/seed66666
NQA2=$D/task2/nextqa-standard/seed10
E=$PWD/scripts/rebuttal/evaluation/launch.py
A=p4-$(date -u +%Y%m%dT%H%M%SZ)
# Display the live device name, UUID, memory, utilization AND process list. Confirm site allocation.
nvidia-smi --query-gpu=index,name,uuid,memory.used,utilization.gpu --format=csv; nvidia-smi; df -h .; free -h
read -r -p 'Assigned idle L40S UUID: ' CUDA_VISIBLE_DEVICES; export CUDA_VISIBLE_DEVICES
read -r -p 'Read-only staged original A-VQA-STD warm snap directory: ' VQASNAP
read -r -p 'Read-only staged original A-NQA-STD warm snap directory: ' NQASNAP
# Every call runs in the foreground; stop on error. No automatic retry or overwrite.
for phase in 4a 4b; do
  "$PY" -B "$E" "$phase" --attempt "$A" --dataset vqav2 --method qv \
    --snap "$VQASNAP" --datasets "$VQA3/qv/native/datasets" --model "$P/model"
  "$PY" -B "$E" "$phase" --attempt "$A" --dataset nextqa --method qv \
    --snap "$NQASNAP" --datasets "$P/datasets" --model "$P/model" --nltk-data "$P/resources/nltk"
done
"$PY" -B "$E" 4b --attempt "$A" --dataset nextqa --method qv_o --paired "$NQA2/qv_o"
"$PY" -B "$E" 4b --attempt "$A" --dataset vqav2 --method qv_o --paired "$VQA3/qv_o"
```

**Only if specifically benchmarking the original NExT-QA +O weights instead of the new seed-10 cell**, replace that one `nextqa --method qv_o --paired ...` invocation with `"$PY" -B "$E" 4b --attempt "$A" --dataset nextqa --method qv_o --datasets "$P/datasets" --model "$P/model"`. Do not choose whichever is faster.

The launcher reuses the Standard worker's idle-GPU/graphics-identity, 56 GiB free RAM, ≥25 GiB free `/data` admission, and per-UUID lock. Do not run inside other campaign directories or bypass a refusal via direct `torchrun`. If graphics identity is unreadable, use the Standard runbook's **authorized administrator** receipt procedure with the exact campaign `rebuttal-standard-task4a-$A` or `rebuttal-standard-task4b-$A`. No permissions are changed by the launcher. Check all training/other processes before each launch. `*.launch/worker.log` is a log, not a completion signal. Keep interrupted attempts untouched and use a unique label for a replacement; do not mix measurements across attempts without disclosure.

## What the two workers measure

**4A.** At zero-indexed stage `i`, load the SHA-pinned stage `i` weights and router (requiring `i+1` experts). Run the actual native generative paired decoder only on validation loaders for tasks `[:i+1]`. `Grid` is the **same 85-rule** final-validation procedure: hard top-1 or sum/mean likelihood, seven weights × six margin gates; task-macro native validation objective, ties by fewer calls, lower weight, lower gate, then sum. Persist the decision trace, objective grid and checkpoint-specific selection **before** generating that stage's blind test decisions. All selectors are locked before any test scores. Check every native ordered ID population; val/test IDs must be disjoint. NExT-QA's evaluator opens the additional *test* reference file; validation video IDs must be disjoint from all its keys, so none of these answers enter validation. Models receive only `input_ids`, `boxes`, `vis_feats`.

On identical L40S test traces, compare the stage's `online` rule with (i) `retrospective`, the L40S final-validation selection reused backwards, and (ii) `published_rule`, the original paper's archived final-validation rule. The first comparison isolates *selection horizon*, not changes in hardware. Final-stage AP of online and retrospective must be identical by construction; **acquisition, forgetting and BWT need not be**, because their earlier rows differ. Use the full ordered lower triangles: acquisition = mean diagonal to date, AP = current row mean over seen tasks, forgetting = mean previous peak minus current over old tasks (unclipped), BWT = mean current minus diagonal over old tasks. Stage 0 forgetting/BWT use the repo's zero convention.

**4B.** Load that method's final stage and its own locked final-validation rule. No cached GPU timing; `efficiency_measure.predict` executes actual hard or gated online generation. Determine the rank-2 need from the ridge margin and first-answer likelihood; a second call is a question that actually receives a second generated answer, not a score pass, answer change, or number of batched kernels. First unshuffled native batch of exactly 100 IDs per task; 10 × 100 VQA or 8 × 100 NExT. Warm every task/policy once, run three measured repeats per task/policy alternating policy order. Synchronize CUDA on both sides; start from collated CPU inputs; include transfer, routing, generation and conditional likelihood, not setup/loading/scoring/writes. Use native single-beam deterministic generation with no extra autocast around the timed operation (preserve the paper's `--fp16`/BF16 native binding; do not claim every decode kernel is BF16). Pool as `1000*sum(seconds)/sum(questions)` and its inverse in questions/s. Separately perform **both policies' full live test passes**, 23,461 / 9,085 IDs, checking the timed-prefix answers and counts. AP uses official native VQA soft score or public NExT-QA WUPS **including DC/DB**, not the paper's separately reported exact-match sensitivity. No “measured” AP from the archive.

## Outputs, verification and collection

Under `results/rebuttal_experiments/task{4a,4b}/<attempt>/<dataset>/<method>/`, `inputs.json` and completed `summary.json` record training and evaluation hardware separately, seed, LR, training argv, source/model/checkpoint hashes and scorer. For a partial/crashed cell there is no valid verified receipt.

- **4A**: `val-decisions-NN.jsonl.gz`, the locked `validation-selection-NN.json` with stage/checkpoint/grid/tasks, `test-decisions-NN.jsonl.gz`, and `predictions-NN.jsonl.gz` (one question, all policy answers/expert/second-call flags). `stage-scores.csv`: stage,stage_task,task,policy,score,n,second_calls. `stage-metrics.csv` / `summary.json.rows`: stage,stage_task,policy,rule,AP,Forget,BWT,acquisition, including `online-minus-retrospective`. `summary.json.matrices` and `.curves` contain all three policies.
- **4B**: `timed-batches.csv`, `timed-runs.csv` (all three runs, actual seconds, latency, throughput, timed calls), exact timed ID lists in JSON, untimed `full-predictions.jsonl.gz`, `full-batches.csv` (actual second calls per batch), `final-stage-scores.csv`. `summary.csv` / `summary.json.rows`: dataset,method,policy,seed,lr,checkpoint_sha256,AP,timed_questions_per_run,repetitions,timed_second_calls_per_run,ms_per_question,questions_per_second,full_questions,full_second_calls. This probe concerns the final checkpoint only; it does not purport to train or measure a new continual trajectory.

The launcher calls `verify.py --receipt <cell>` after success and retains `<method>.launch/verification.jsonl`. On collection, copy the six complete cell trees and their adjacent launch logs to a **new** local attempt directory; exclude disposable `native/`, `scratch-snap/`, `runtime-cache/` and CUDA/Torch caches only. Preserve raw evidence, hashes, and independent bank IDs. Never delete server originals. Re-run CPU receipt checks and render the combined tables locally:

```bash
D=results/rebuttal_experiments; : "${A:?exact completed attempt}"
for phase in 4a 4b; do for cell in "$D/task$phase/$A"/*/*/summary.json; do
  python3 -B scripts/rebuttal/evaluation/verify.py --receipt "$(dirname "$cell")"
done; done
python3 -B scripts/rebuttal/evaluation_tables.py "$D/task4a/$A" "$D/task4b/$A"
```
