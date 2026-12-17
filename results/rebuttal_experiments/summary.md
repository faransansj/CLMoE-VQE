# L40S rebuttal experiments — execution record

**1A incident (operator logs 13:49 KST, 2026-12-02):** `warm6666-20261202T030444Z` G0–G4 each ended their log with `OSError: AF_UNIX path too long` at 12:09 while holding GPU memory. No confirmed optimizer step or score. Preserve the failed attempt; do not resume or publish its folds. The verified historical bank is Q/V+O, not this missing Q/V control.

Use the [1A recovery procedure](../../scripts/rebuttal/warm_comp/README.md) for a fresh attempt and collect/verify before the next experiment. The [C1 preregistration and scheduling gate](../../docs/experiment-plan.md#2026-12-02-결정-next-qa-c1-visual-freeze-사전-판정) remains separate. In new 1A logs `FIRST_OPTIMIZER_STEP_COMPLETED` means the first optimizer call returned and CUDA synchronized; it is not a completed fold.

## Execution order and release criteria

| Order | Fit / evaluate | Output and acceptance |
|---|---|---|
| 1A — Tables 7, B4, B5 | Fit warm Q/V, **without decoder cross-attention O**, once per G0–G4. NExT-QA composition, seed 6666, LR 0.001. Top-1 and calibrated share each trained bank. | For each policy: Novel and Seen AP₇, AP₆, BWT for every fold, then an equal-weight five-fold mean. Compare to the existing L40S +O bank on the same fold, split, task population and routing policy. |
| 1B — same tables | Fit full-weight, replay-only ER (500 items) on G0–G4, seed 6666, LR 0.0001. **Not** LoRA or SCoT. | Compare unrounded final scores and matrices with the five archived RTX 3090 ER runs; report L40S values, signed per-fold changes and exact agreement separately. A small difference is not proof of equivalence. |
| 2 — Table 5 | Standard NExT-QA warm Q/V vs. Q/V+O, seeds 20 and 30, LR 0.001, matched minibatches, target draws and LR steps per seed. Also repeat the existing seed-10 pair on L40S for an L40S-only three-seed estimate. | For each bank and policy report AP₈, AP₇ without DB, acquisition, forgetting and BWT. Report per-seed values and mean ± **sample** SD (`n=3`); use paired within-seed differences for the adapter contrast. Mean ± SD alone is not a significance test. |
| 3 — VQAv2 adapter ablation | Standard VQAv2, seed 66666, LR 0.0001, rank 8. Pair +O with a hardware- and order-matched Q/V control. Keep the 3090 control as historical. Do not use the rank-16 study as the control. | Soft-score AP₁₀, acquisition, forgetting and BWT for top-1 and independently validation-selected policies. Match the full standard warm **rank-8** protocol, not an unrelated LR pilot. |
| 4A — online calibration | Reload each stage of each standard bank. At stage *t*, use that stage's checkpoint, only the validation examples of types learned through *t*, and the paper's 85-rule grid and tie-break. Freeze the decision before scoring that stage's test predictions. | Keep the validation population, chosen rule and checkpoint digest by stage. Compare online vs. final-validation retrospective rules on identical test items/checkpoints; report acquisition, last-row AP, forgetting and BWT at every prefix. The final selections must agree if validation traces and tie-breaking agree. |
| 4B — Table 8 | One L40S device. Time both policies on base Q/V for each dataset and +O for NExT-QA and VQAv2 (after 3). | Native batched decode: first 100 unshuffled questions per type, warm-up, three synchronized timed repeats on identical IDs (1,000 / 800 per repeat). Report ms/question, questions/s and **actual conditional calls** over all 23,461 / 9,085 test questions; runner-up selections are not second calls. |
| 4C — Table B6 | Train missing reverse warm NExT-QA Q/V (base LR 0.0001, seed 10); evaluate both policies. Reload reverse cold/warm VQAv2 and cold NExT-QA checkpoints for calibration, not new fits. | Fill only certified missing cells; use the reverse task sequence for every diagonal and final-row calculation. Identical forward/reverse seed, scorer and evaluation population. Annotate original training hardware separately from evaluation hardware for reused banks. |

**Fixed training contract.** Experts: VL-T5 with frozen pretrained T5-base, task-specific visual parameters and rank-8/alpha-16 attention adapters; warm-copy prior expert; no answer replay. ER updates all weights and uses exemplar replay. Native AdamW, BF16 training, 80/100 train/eval, three passes per available group, clip norm 5, warmup 0.1, optimizer/scheduler reset at group boundaries. Preserve native evaluation precision and greedy decoding; don't infer dtype or decoding from a CLI flag alone. No trial or reduced subset counts as a result.

**Reporting contract.** Store raw per-question decisions and answers, stage-by-type matrices, resolved config/checkpoint references, model/UUID, logs and JSON/CSV under a unique attempt inside `results/rebuttal_experiments/`. Keep original failures. Generate LaTeX only from complete receipts; round once at presentation, bold the best comparable value within a column (lower forgetting or latency is better). Five folds are not five seeds. Distinguish hardware used to train a saved bank from hardware used for this evaluation.

**Public archive.** Aggregate results, logs and receipts are versioned; the item-level decisions and test predictions/references are not. [item-evidence.sha256](item-evidence.sha256) records the withheld originals at their expected paths. To rerun checks that consume those inputs, restore authorized copies and run `sha256sum --check results/rebuttal_experiments/item-evidence.sha256` from the repository root. A public checkout alone does not contain the raw traces needed for full replay.

## Source-to-experiment mapping

- [VQACL, Zhang et al.](../../papers/Zhang_VQACL_A_Novel_Visual_Question_Answering_Continual_Learning_Setting_CVPR_2023_paper.pdf), §§5.1–5.3, Tables 1–3 (PDF pp. 6–7), Fig. 6 (p. 8): standard AP/forgetting, five held-out groups with separate Novel/Seen scores, ablation and order sensitivity → 1, 2, 3, 4C. Our reverse order is the manuscript's B6 order, not a claim to reproduce Fig. 6's three sequences.
- [QUAD](../../papers/2502.04469v2-QUAD.pdf), §4.1–4.2 Tables 1–2, §5 Table 3 and Fig. 4 (PDF pp. 5–8): same two benchmark families and shared macro AP/forgetting, protocol-specific replay and typewise retention/diagonal analysis → 1–3 and prefix metrics in 4A. Use this paper's native adaptation rather than importing QUAD's distillation into ER.
- [Manuscript methods and Tables 5, 7, 8](../../experiments/paper_results/reports/nextqa-results-paper.en.typ); [Appendix A and B4–B6](../../experiments/paper_results/reports/nextqa-results-appendix.en.typ): exact adapters, rates, policy grid, table populations, reverse order and timing boundary. New seeds, L40S controls and online selection are the requested rebuttal extensions, not external paper defaults. This does not replace the paper's existing component, memory or learning-process analyses.

## Operator handoff and publication

Use the [standard/paired and reverse runbook](../../scripts/rebuttal/standard/OPERATOR.md) for 2, 3 and 4C and the [evaluation runbook](../../scripts/rebuttal/evaluation/README.md) for 4A/4B. The latter identifies the exact missing base-rate stage tensors and the stored final-validation vs. staged-test traces. Later phases run from a private `/data` checkout, not inside the sealed input donor; bring the prior verified receipts into that checkout as specified.

After returning each complete priority's raw predictions, matrices, logs and machine summaries and running its documented receipt checks, append its LaTeX and evidence links here from the local checkout. Each line is for a **separate completed priority**; publication refuses missing inputs and out-of-order releases.

```bash
python3 -B scripts/rebuttal/publish.py 1 --warm "$ID" --er "$ER_ID"
python3 -B scripts/rebuttal/publish.py 2
python3 -B scripts/rebuttal/publish.py 3
python3 -B scripts/rebuttal/publish.py 4 --eval-attempt "$A"
```
