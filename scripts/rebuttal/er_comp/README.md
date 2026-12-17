# 1B — NExT-QA composition ER on L40S

**Status: operator procedure, not an L40S result. Run only after 1A verifies all five folds.** The published manuscript comparison used five **RTX 3090** ER runs; the L40S public SCoT and Q/V+O runs are not ER. The early SCLAB3 `launch_er_full.py` is a scratch **VQAv2 standard** pilot, and `matched-baseline-lr1e3-20261127/er` is an **LR 1e-3 standard / seed 10** control. Neither can fill this cell. Only the latter's *original frozen readiness index* is reused (decompressed SHA matches all five ER setups).

## Historical anchors, not new results

`experiments/paper_results/logs/baseline_archive/paper-baselines-20261123.Jp3xMl/runs/ER-nextqa-G*/{setup,complete,stage-*}.json` provides the GPU model, arguments, whole-state and checkpoint digests, stage matrices and logs of real current/replay updates. `artifacts/sclab3/xattn-o-comp-20261130/composition-baseline-comparison.json` reports the AP endpoints below. AP6 excludes only **evaluation** on DB, not training. Values are percentages, rounded **here only**.

| Fold | Yonsei RTX 3090 job | Novel AP7 | Novel AP6 | Seen AP7 | Seen AP6 |
|---|---:|---:|---:|---:|---:|
| G0 | 2857419 | 41.481 | 36.258 | 41.660 | 36.425 |
| G1 | 2857423 | 38.593 | 33.430 | 41.317 | 36.327 |
| G2 | 2857427 | 37.972 | 33.183 | 41.243 | 36.283 |
| G3 | 2857431 | 41.645 | 37.309 | 40.259 | 36.202 |
| G4 | 2857435 | 43.156 | 38.578 | 40.194 | 35.403 |
| Unweighted mean | — | **40.569** | **35.751** | **40.935** | **36.128** |

In contrast, the **literature** ER row is 32.20/34.02 Novel/Seen in [VQACL, Table 2, p.7](../../../papers/Zhang_VQACL_A_Novel_Visual_Question_Answering_Continual_Learning_Setting_CVPR_2023_paper.pdf), not the controlled Protocol A replay port or its expected endpoint. See [manuscript Table 7](../../../experiments/paper_results/reports/nextqa-results-paper.en.typ), [protocol](../../../experiments/paper_results/reports/experiment_protocol.md) and [actual trainer](../../../experiments/paper_results/baselines/train.py).

**Protocol.** Preserve the initialized pretrained T5-base weights before training (backbone SHA `8e8b2a78…`; composition whole state `a2f89702…`), then update all 224,540,160 parameters with training dropout. Freezing the backbone or adding rank-8 Q/V adapters would **not** be this ER baseline. Memory 500 **upper bound**, original task/group quotas and shrinking, matched-category separate old-example and current minibatch updates, no distillation/routing/calibration. `CW TN TC DL DB DC DO CH`, CW all five groups; omit the held-out group from subsequent current-task training. Full data, seed 6666, AdamW LR 1e-4, train/eval 80/100, BF16 autocast, clip 5, warmup 0.1, 3 passes per eligible group, native optimizer/scheduler restart each group (33 segments), accumulation 1. The native `--fp16` flag does not imply FP16 arithmetic here. Preserve actual generation (`num_beams=1`, no sampling, maximum length 20; launcher flag `--num_beams 5` is not the effective call). Experts at LR 1e-3 in the follow-up table have a different budget; this is the historical ER recipe with hardware unified, not a matched-LR expert ablation.

**Scorer.** In native `VL-T5/nextqa/nextqa_data.py::VQAEvaluator.evaluate_raw` the exact branch tests `CC/CB`; the released task labels are **DC/DB**, so both receive WUPS at alpha 0. Primary results retain the evaluator's exact punctuation, article/number, tokenization, stopwords, and native reference lookup. `er_site.py` adds a side-channel assignment `self.evalQA[quesId] = float(cur_s)` to a private copy of this pinned scorer. It never changes the score calculation or substitutes exact match. Per-question contributions are checked against the evaluator's actual overall. DB-exclusion is not exact-match rescoring. `group=null` is a separately decoded all-question diagnostic. The held-out group supplies Novel; Seen weights each remaining native group by count then rounds **within task** to two decimals. CW is not on either official composition panel. Use raw group-specific traces, not a split of the ungrouped decodes.

## Local preparation and operator transfer (Bash)

Keep the original checkout, sealed donor, and existing results untouched. No local launch, automatic GPU selection, SLURM, or agent SSH. Check the patch without a GPU or filesystem changes from the checkout root:

```bash
patch --dry-run --batch --fuzz=0 experiments/paper_results/baselines/train.py scripts/rebuttal/er_comp/sclab3.patch
python3 -B scripts/rebuttal/er_comp/compare.py --help
```

Only the operator may stage the following small driver into a **new** private SCLAB3 directory. `ART` here is the historical receipt tree. Do not copy the old optimizer runs, the 2 GB results archive, or the sealed interpreter/model/data; existing `/data/midori/ours-xattn-o-comp-6666-v1/payload` is read-only. The code bundle intentionally preserves repository-relative paths:

```bash
set -euo pipefail
ER_ID=er-$(date -u +%Y%m%dT%H%M%SZ); HOST=user@165.132.172.62
SSH=(-T -o StrictHostKeyChecking=yes -o ForwardAgent=no -o ClearAllForwardings=yes -o ControlPath=none)
ART=experiments/paper_results/logs/baseline_archive/paper-baselines-20261123.Jp3xMl/runs
files=(scripts/rebuttal/er_comp/{run_fold.py,er_site.py,compare.py,sclab3.patch} experiments/paper_results/baselines/train.py
  artifacts/yonsei-dc1/matched-baseline-lr1e3-20261127/er/readiness-nextqa.json.gz
  artifacts/sclab3/xattn-o-comp-20261130/composition-baseline-comparison.json
  "$ART"/ER-nextqa-G[0-4]/{complete,setup,stage-0[0-7]}.json)
tar -cf - "${files[@]}" | ssh "${SSH[@]}" "$HOST" "set -eu; umask 077; cd /data/midori; mkdir driver-$ER_ID; tar --keep-old-files -C driver-$ER_ID -xf -"
printf 'On SCLAB3: export ER_ID=%s\n' "$ER_ID"
```

## Operator on SCLAB3 — after 1A verification only

Use an existing ordinary `user` Bash session. Paste the printed `export ER_ID=…`. Select an **allocated** L40S UUID, not the L40 minor 0 or a previous run's UUID. No other experiment should be started in parallel with this sequence. Complete 1A first; the launcher validates its verified summary identity plus the five `fold.json` hashes. All writes, caches, weights, logs, raw answers and scores are under the new attempt. Allow at least ~36 GB total for the forty retained weight files alone, plus transient space and 17 GiB free headroom. Admission needs 25 GiB free on the actual `/data` filesystem per serial fold and 56 GiB available host RAM. Do not delete prior data to pass a gate.

```bash
set -euo pipefail; umask 077; cd /data/midori
: "${ER_ID:?use the staged attempt ID}"
DRIVER=$PWD/driver-$ER_ID/scripts/rebuttal/er_comp
ASSETS=$PWD/ours-xattn-o-comp-6666-v1/payload; PY=$ASSETS/python/bin/python3.10
RESULTS=$PWD/results/rebuttal_experiments
read -r -p 'Verified 1A attempt ID: ' WARM_ID
PARENT=$RESULTS/task1a_warm_comp/$WARM_ID/summary.json
nvidia-smi; df -h "$RESULTS"; free -h
read -r -p 'Assigned idle L40S UUID: ' UUID
for fold in G0 G1 G2 G3 G4; do
  "$PY" -B "$DRIVER/run_fold.py" "$fold" --attempt "$ER_ID" --results "$RESULTS" \
    --assets "$ASSETS" --after-1a "$PARENT" --gpu-uuid "$UUID"
done
"$PY" -B "$DRIVER/compare.py" "$RESULTS/1B_er_comp/$ER_ID"
```

The GPU gate uses the existing compute/display/executable identity verifier, not utilization alone. If the **sole** refusal is `graphics_unverified` / `proc_exe_permission_denied`, follow the [1A administrator-only receipt procedure](../warm_comp/README.md#only-if-an-assigned-l40s-has-an-unreadable-display-process) using **`1B_er_comp-$ER_ID`** for the campaign literal in both the private copy and the exact-line check, with the allocated ER UUID. Never reuse a 1A/+O receipt, relax the criteria, or run training as root. Receipts expire in ≤1 hour; a later fold may require a fresh one. No `G*/` is created on admission refusal. Resume only unattempted folds. A partial/failed fold is not a result: preserve its directory, inspect `train.log`, `failure.json` and `exit.json`; do not overwrite it or silently mix attempts.

The pinned `sclab3.patch` removes DC1-only checks/paths/SLURM bookkeeping, uses a NExT-only adapter for the native loader factories and adds observation/manifest hooks. It leaves the replay sampling, CE steps, AMP loop and stage generation in the SHA-pinned original trainer. The worker hashes model/data/source resources, checks the pinned interpreter/distribution set, native group definitions, initialization, loader populations, actual native flag equality (except output path), and strictly reloads the final full checkpoint. No historical raw answer is reused as a prediction.

## Compare, verify and return evidence

Each fold has `test-00..07.jsonl.gz` blocks `[task, group_or_null, [[question_id, generated_answer], …]]`; identically keyed `question-scores-*.jsonl.gz` are native WUPS contributions **0–1**, not percentages. `complete.json` carries three native stage matrices (`all/novel/seen`) plus final AP/Forget/BWT. Each checkpoint, score trace, answer trace, replay array and stage is digest-linked; `reload/` holds final regenerated answers/scores. `comparison.csv` lists RTX 3090, new L40S and signed differences for AP7/AP6/BWT, by fold and five-fold mean. `stage_comparison.csv` contains *all* paired native matrix cells; `comparison.json` reports exact matrix equality and maximum absolute deviation, plus replay/update parity per fold. Different folds are not independent seeds. If scores differ, state the actual deltas; a numerical near-match is **not** formal equivalence. Historical small certificates verify old raw digests, but the old five raw output streams are absent locally: without those bytes no old-vs-new generated-answer identity claim is possible. Bitwise-identical weights/predictions across GPUs are not required.

After the full server verifier emitted `comparison.json`, collect **all raw predictions, native scores, matrices, logs and summaries** into a fresh local result scope. If disk is limited, retain the verified weight files on SCLAB3. No removals:

```bash
# Local operator, original checkout, same ER_ID/HOST
set -euo pipefail; : "${ER_ID:?same attempt ID}"; HOST=user@165.132.172.62
REL=results/rebuttal_experiments/1B_er_comp/$ER_ID
mkdir -p "$(dirname "$REL")"; mkdir "$REL"
rsync -a --exclude='*.pth' --exclude='native/' --exclude='tmp/' --exclude='cache/' \
  -e 'ssh -o StrictHostKeyChecking=yes -o ForwardAgent=no -o ClearAllForwardings=yes -o ControlPath=none' \
  "$HOST:/data/midori/$REL/" "$REL/"
python3 -B scripts/rebuttal/er_comp/compare.py --verify-compact "$REL"
```

Compact verification recomputes the JSON/CSVs and joins every new raw answer/score to the original ordered test IDs; it **does not** rehash weights left on SCLAB3. For full local verification use a fresh destination with sufficient space, omit the `*.pth` exclusion, and use `--verify` instead. The five-fold verified comparison is the 1B input to the central report and the gate for proceeding to Priority 2.
