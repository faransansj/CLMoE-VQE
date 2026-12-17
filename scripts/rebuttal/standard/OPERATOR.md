# Standard and reverse runs — operator only, not submitted

**Do not launch any part of this file before the preceding priority is verified.** No SSH, transfers, submissions, launches or measurements are performed by the workstation preparation. This is a foreground, one-UUID-at-a-time workflow. A JSON training certificate is not checkpoint bytes; a successful archive inspection is not a new result.

## Workstation evidence (read-only)

From the repository root: `python3 -B scripts/rebuttal/standard/inspect_archive.py`.

- NExT-QA standard seed 10, LR `0.001`: warm Q/V #2917275 (`artifacts/yonsei-dc1/full-warm-lr1e3-20261126`) and warm Q/V+O #2985408 (`artifacts/yonsei-dc1/xattn-o-lr1e3-20261127`). Both `runs/A-NQA-STD/provenance.json` files name **RTX 3090**. `native-certificate.json` in the latter records zero ordered-batch/sampled-target digest differences and equal optimizer schedule. Stage weights are under each `runs/A-NQA-STD/snap`; calibrated evaluations are `evaluation/result-2917496` and `evaluation/result-2985411`. These runs are historical comparisons, not L40S seed 10. Two new L40S seeds alone cannot give a hardware-homogeneous three-seed SD.
- Full rank-8 standard VQAv2 warm Q/V is archived in `artifacts/yonsei-dc1/improvements-20261120/a/runs/A-VQA-STD/provenance.json.gz`; the SCLAB3 VQA rank-16 bundle's `references.json` also records the rank-8 profile, GPU, backbone and argv. It is **seed 66666, LR `0.0001`, RTX 3090**. `artifacts/yonsei-dc1/ours-campaign/A-VQA-STD-LR1E3-smoke/provenance.json` really does use `0.001`, but on capped training (160), capped validation (100), one epoch, validation only. Not the full warm comparator. The rank-16 experiment is not a replacement for either arm.
- `experiments/paper_results/tables/supp_table5_task_order.csv` and `artifacts/yonsei-dc1/order-20261124/submissions.jsonl` distinguish finished top-1 rows from dependent calibration submissions. Cold VQAv2 (`a/summary-A-VQA-STD.json`), warm VQAv2 (`warm/summary-A-VQA-STD.json`), cold NExT-QA (`a/summary-A-NQA-STD.json`) have certified historical matrices and **stage SHA manifests**. The local order archive lacks the corresponding weight trajectories. Warm reverse NExT-QA #2863369 failed before training with `RuntimeError: Require exactly one BF16-capable allocated GPU` (`logs/order-train-A-NQA-STD-warm-2863369.log`); there is no successful warm video row to reuse. The archived order profile was **`1e-4` even on NExT-QA**, not Task 2's `1e-3`.

## SCLAB3 prerequisites

Use an ordinary `user` session on the designated `user-G5500-V7` host; operator stages and runs, never the agent. Use a private, real checkout on the `/data` filesystem (not inside either sealed donor directory). Tasks 1A and 1B must have their verified receipts under this checkout's `results/rebuttal_experiments`. Stage `scripts/yonsei_dc1/`, `scripts/sclab3/{xattn_o_v1,xattn_o_comp,vqa_rank16}/`, `scripts/rebuttal/standard/`, `experiments/paper_results/scripts/rescore_nextqa_dc_db.py`, `artifacts/yonsei-dc1/scot-remaining/next-oe-a83f8f5.tar.gz`, and `artifacts/yonsei-dc1/order-20261124/{a,warm}/summary-*.json` preserving repo layout. Do not submit any archived `sbatch` wrapper; those select DC1 RTX 3090 partitions. No environment installation or downloads.

- Read the existing sealed `/data/midori/ours-xattn-o-comp-6666-v1/payload`: native Python 3.10, PyTorch 2.2.2+cu121, Transformers 4.30.2, NExT-QA model/data/WordNet and original source/readiness. The authenticated trainer in **that payload** calls `initialize_previous_qv` on the no-O branch. A plain unmodified checkout trainer need not do so.
- VQAv2 needs `/data/midori/ours-vqa-rank16-66666-v1/bundle` plus the **original** SCLAB3 data files referenced by its two pinned `controls/scot-dc1-{train-download-yazzxpc7,eval-download-ot_4qs1e}/export-manifest.json` files. These include full train/val COCO HDF5, not just captions or a smoke cache. Each input is checked by size/content and only read from the existing path. Both VQA arms use the same authenticated rank-8 source and the same four versioned cross-O adapter source files from the NExT donor. `--ours_decoder_cross_o` alone changes the target set from 72 to 84. The supplied rank-16 launcher and weights are never run.
- Select **one currently assigned, independently verified, idle L40S UUID**; never copy a historic ID or assume minor 0/6 is usable. Inspect processes/utilization/memory immediately before starting; do not terminate other jobs. Run from this checkout in Bash:

```bash
set -euo pipefail
: "${CUDA_VISIBLE_DEVICES:?Set exactly one current, assigned GPU UUID}"
export CUDA_VISIBLE_DEVICES PYTHONDONTWRITEBYTECODE=1
PY=/data/midori/ours-xattn-o-comp-6666-v1/payload/python/bin/python3.10
DRIVER=scripts/rebuttal/standard/standard.py
REPORT=scripts/rebuttal/standard/report.py
RESULTS=$PWD/results/rebuttal_experiments
```

The controller requires 56 GiB available RAM and 25 GiB free on `/data` per invocation, rechecks native `preflight.check` before launch and the worker checks the actual CUDA name, BF16 support and single rank. Never reuse old campaign admission receipts. If only another user's allowlisted graphics PID is unreadable, a host administrator can independently confirm/reserve the chosen UUID and use a **reviewed, trusted root-owned non-writable copy** of `scripts/sclab3/xattn_o_comp/allocation.py` in a root-only directory, with the single `CAMPAIGN` constant in that copy set to `rebuttal-standard-task2` (or `rebuttal-standard-task3` / `rebuttal-standard-task4c` for that specific priority), then run `/usr/bin/python3 -I /root/<trusted-copy>.py <allocated-UUID>` in their own admin session. The configured receipt goes in `/run`; it does not launch training or grant SSH/sudo. If a check fails, stop, retain logs, do not relax gates. Each cell refuses to overwrite an existing destination. For a failed cell, save its entire partial directory under an explicitly new failure/attempt name before an operator-approved retry; do not remove a successful run.

## Priority 2 — only after *both* composition controls

Set `AFTER_1B` to the actual verified `$RESULTS/1B_er_comp/<attempt>/comparison.json`; the driver checks its five completed fold certificates and their linked 1A summary. Keep a single GPU and run the arms sequentially. Seeds 20/30 are requested new seeds; seed 10 is an additional **hardware repeat** to enable the requested all-L40S result.

```bash
: "${AFTER_1B:?Set to the verified five-fold 1B comparison.json}"
for seed in 20 30 10; do
  for arm in qv qv_o; do
    "$PY" -B "$DRIVER" task2 nextqa "$seed" "$arm" --after-1b "$AFTER_1B"
  done
done
"$PY" -B "$REPORT" task2
```

For each seed, LR `1e-3`, full 8 tasks in `CW TN TC DL DB DC DO CH` order, all five groups, 3 passes/group. Both top-1 and calibrated policies use the *same* trained bank. Paths: `$RESULTS/task2/nextqa-standard/seed{10,20,30}/{qv,qv_o}/`. `report.py` refuses an incomplete/mixed-hardware pair, different native sources/schedule, or any discrepancy in shared allocated Q/V factors, group/epoch order, actual ordered batches, sampled targets or optimizer LR traces. Report files in `$RESULTS/task2/report/`: `per-seed.csv`, `summary.csv`, `summary.json` (also individual paired +O-minus-Q/V differences), `tables.tex`. Per-seed metrics first, then equal-weight means and **sample SD across 3 independent seeds (`ddof=1`)**, not folds/tasks/questions or the two policy rows. This is descriptive paired evidence, not a claim of statistical significance.

## Priority 3 — only after the verified three-seed report

```bash
for arm in qv qv_o; do
  "$PY" -B "$DRIVER" task3 vqav2 66666 "$arm"
done
"$PY" -B "$REPORT" task3
```

The extra Q/V arm is a full matched L40S hardware control. `seed=66666`, LR `1e-4`, official ten-task order, `batch=80/100`, AdamW, clipping 5, warmup 0.1, 3 passes/group, frozen T5-base, r8/alpha16 and BF16 training. Use exact full-baseline argv (VQA `eval_split=both`); no new LR sweep. Paths: `$RESULTS/task3/vqacl-standard/seed66666/{qv,qv_o}/` (`vqav2-standard` is the protocol). `$RESULTS/task3/report/` has both policies, AP10, acquisition, forgetting and BWT. One seed gives **no SD**, not SD zero. Hand Task 4 the cell root containing `readiness.json`, `run/provenance.json`, `run/snap/ours_stage_*.pth`, and `validation-selection.json`.

## Priority 4C — after Task 3, in the priority-4 window

One new warm reverse NExT-QA training; no warm reverse video weights are authenticated. The controller checks Task 3's matched pair report. Its historical native LR is `1e-4`, seed 10, reverse `CH DO DC DB DL TC TN CW`. Both policies are evaluated.

```bash
"$PY" -B "$DRIVER" task4c nextqa 10 qv
```

For the **other three** reverse banks, obtain a read-only export from the custodian of `/scratch2/faransansj/ours-order-20261124/`. Recover `a/{readiness-nextqa.json,readiness-vqav2.json,sources/{nextqa,vqav2},runs/{A-NQA-STD,A-VQA-STD}}` and `warm/{readiness-vqav2.json,sources/vqav2,runs/A-VQA-STD}`; for each run, require `provenance.json` and `snap/ours_{stage_*,final}.pth`. Copy data files from the already verified local donors, **not** old DC1 symlinks; native source members are verified against the archived manifest. Set `ORDER_EXPORT` to the actual relocated root; no automated DC1 access. If any required trajectory, source or provenance is unavailable, record the missing path, do not train a surrogate or call those cells measured. Each evaluation requires 8 or 10 stage checkpoints, not just `ours_final.pth`.

```bash
: "${ORDER_EXPORT:?Set to the read-only relocated reverse archive root}"
"$PY" -B "$DRIVER" task4c nextqa 10 cold_qv --order-export "$ORDER_EXPORT"
"$PY" -B "$DRIVER" task4c vqav2 66666 cold_qv --order-export "$ORDER_EXPORT"
"$PY" -B "$DRIVER" task4c vqav2 66666 qv --order-export "$ORDER_EXPORT"
"$PY" -B "$REPORT" task4c
```

Reports under `$RESULTS/task4c/report/` label these as **L40S evaluation of historical training**, not all-L40S retraining. Any answer/score differences against historical top-1 are retained separately; an independent native L40S pass is the hard-decoder parity reference. Both sides of each new pair use a fresh native evaluator; archival reverse weights/released validation predictions are not used to substitute for missing runs.

## Scoring and recovery contract

- Per cell: `admission.json`, `launch-admission.json`, `prerequisite.json`, `readiness.json`, `spec.json`, `run/snap/`, `run/provenance.json`, stage JSONL-gzip with question IDs and both raw policy answers, `validation-selection.json` (85 validation candidates, chosen rule, generation settings, final-stage SHA), `val-decisions.jsonl.gz`, `matrices.{json,csv}`, `summary.{json,csv}`, `verification.json` and train/validate/test logs as applicable. No selection on test. Retrospective calibration uses the final stage's validation data, then freezes the rule for the entire chronological test trajectory; it is not online calibration. Keep all weights and receipts on server for 4A/4B; return complete stage prediction files, matrices, policy selection, controls, summaries, logs and rendered tables to the workstation, preserving relative paths and hashes.
- Primary video metrics use native WUPS **including DC and DB** (the released scorer checks `CC`/`CB`). `dc-db-exact-sensitivity.json` separately rescales only the final fixed DC/DB predictions against primary/additional released references; not used for selection or replacing WUPS. AP7 excludes only DB from the **final mean**; no training stages removed. VQA uses native annotator soft score. Acquisition is the mean diagonal; forgetting uses each old task's best pre-final score minus final, not clamped; BWT is final minus diagonal over old tasks. A negative forgetting is legitimate.
- For operator validation use `inspect_archive.py` above, then each priority's `report.py` **after** all its real outputs exist. Reporting checks the matrices, training/eval GPUs, seed/LR/profile, ordered traces, locked validation, paired controls and raw trace checksums before publishing. No synthetic output, CPU dry-run, lockfile, archive-only table, or queued/logged process is a result.
