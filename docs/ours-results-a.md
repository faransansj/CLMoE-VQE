# Ours — Protocol A (Phase 2.5)

This report covers only the approved 18 full training runs and 10 evaluation runs for VL-T5 / VQACL–QUAD Protocol A; it makes no B/C/D completion claim. Primary-paper rows and measured campaign rows are labeled separately. Measured SCoT results are not relabeled as paper values or inferred from ours summaries. No smoke measurements are included.

## Definitions and evidence policy

AP is the final-stage task mean. Forget is max-based: for each old task, take its best score from its own stage through the penultimate stage, subtract its final score, then average; negative values are retained. BWT is final minus diagonal, averaged over old tasks, not the negative of max-based Forget. Per-task BWT omits only the last task (which has no later stage). Scores retain the native scorer's scale.

Composition novel/seen metrics exclude task0, whose training included all visual groups: native VQAv2 uses nine tasks and NExT-QA seven. Original stage/task matrices remain intact below; — denotes a structurally unevaluated cell, never zero. The supplementary VQAv2 six-type AP uses exactly q_location, q_count, q_action, q_color, q_type, q_subcategory. It is not native nine-task AP.

Five-fold means are unweighted means of all five composition folds, not seed means or mean±std. Each setting uses one approved seed (VQAv2 66666, NExT-QA standard 10, NExT-QA composition 6666); no significance or multi-seed claim is made. All main runs retain LR 1e-4. LR sensitivity is validation-only and never selects or changes main LR.

Training/reload/frozen-expert/checkpoint attestations are CPU-summary evidence; this local tool recomputes metrics and cross-checks evaluation provenance and native cells, but does not reopen remote checkpoints or reauthenticate their contents. Resource nulls are displayed as ‘not recorded’, not filled. Ignored diagnostic summary entries: 9.

## Primary-paper panels with directly appended measured comparisons

### VQACL — Table 1

Source: [`Zhang_VQACL_A_Novel_Visual_Question_Answering_Continual_Learning_Setting_CVPR_2023_paper.pdf`, Table 1, physical p. 6](../papers/Zhang_VQACL_A_Novel_Visual_Question_Answering_Continual_Learning_Setting_CVPR_2023_paper.pdf#page=6).

VL transformer; VQA v2 memory 5000 / NExT-QA memory 500; standard and novel composition are separate tests.

| Method | VQA standard AP | VQA standard Forget | VQA novel AP | VQA novel Forget | NQA standard AP | NQA standard Forget | NQA novel AP | NQA novel Forget |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Joint | 51.64 | - | 51.10 | - | 35.92 | - | 36.24 | - |
| Vanilla | 14.49 | 30.80 | 11.79 | 27.16 | 11.97 | 26.14 | 12.59 | 28.04 |
| EWC | 15.77 | 30.62 | 12.83 | 28.16 | 13.01 | 24.06 | 11.91 | 27.44 |
| MAS | 20.56 | 11.16 | 23.90 | 6.24 | 18.04 | 10.07 | 21.12 | 10.09 |
| ER | 36.99 | 5.99 | 33.78 | 5.76 | 30.55 | 4.91 | 32.20 | 5.57 |
| DER | 35.35 | 8.62 | 31.52 | 8.59 | 26.17 | 5.12 | 21.56 | 12.68 |
| VS | 34.03 | 8.79 | 32.96 | 5.78 | 28.13 | 4.45 | 29.47 | 6.14 |
| Ours (VQACL paper) | 38.77 | 3.96 | 35.40 | 4.90 | 32.27 | 3.00 | 34.22 | 3.80 |


#### Measured rows appended to this paper panel

Campaign measurements, not newly reproduced VQACL/QUAD comparator rows. Pretrained-T5-preserving BF16/frozen-backbone initialization differs from the original paper condition. Paper numbers above remain untouched; no measured SCoT row is inferred from these ours summaries. Novel AP uses all five folds: VQAv2 supplementary six-type and NExT-QA native seven-type. The six-type forgetting cell is structurally unavailable in this collector and is not filled with nine-task forgetting.

| Method | VQA standard AP | VQA standard Forget | VQA novel AP | VQA novel Forget | NQA standard AP | NQA standard Forget | NQA novel AP | NQA novel Forget |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ours (measured; condition differs) | 40.112 | 0.3355555556 | 35.57033333 | — (6-type Forget not collected) | 19.96209691 | 0.5415335784 | 7.711662479 | 0.3354412604 |

#### Native-denominator measurements for this panel

Separate native composition denominator; never substitute these columns into the VQAv2 six-type panel.

| Dataset | Native novel task denominator | Novel AP | Novel Forget (max) |
| --- | --- | --- | --- |
| VQA | 9 | 39.11311111 | 0.1485 |
| NQA | 7 | 7.711662479 | 0.3354412604 |

### QUAD — Table 1

Source: [`2502.04469v2-QUAD.pdf`, Table 1, physical p. 6](../papers/2502.04469v2-QUAD.pdf#page=6).

Question-only memory for QUAD; question+image memory for replay comparators. Printed VQACL/Vanilla values differ from the VQACL paper and are retained.

| Method | VQA standard AP | VQA standard Forget | VQA novel AP | VQA novel Forget | NQA standard AP | NQA standard Forget | NQA novel AP | NQA novel Forget |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Joint | 51.64 | - | 51.10 | - | 35.92 | - | 36.24 | - |
| Vanilla | 14.92 | 30.80 | 11.79 | 27.16 | 12.68 | 25.94 | 12.59 | 28.04 |
| EWC | 15.77 | 30.62 | 12.83 | 28.16 | 13.01 | 24.06 | 11.91 | 27.44 |
| MAS | 20.56 | 11.16 | 23.90 | 6.24 | 18.04 | 10.07 | 21.12 | 10.09 |
| ER | 36.99 | 5.99 | 33.78 | 5.76 | 30.55 | 4.91 | 32.20 | 5.57 |
| DER | 35.35 | 8.62 | 31.52 | 8.59 | 26.17 | 5.12 | 21.56 | 12.68 |
| VS | 34.03 | 8.79 | 32.96 | 5.78 | 28.13 | 4.45 | 29.47 | 6.14 |
| VQACL | 37.46 | 6.96 | 35.40 | 4.90 | 30.86 | 4.12 | 33.85 | 3.80 |
| QUAD (Ours) | 39.25 | 4.91 | 40.00 | 3.81 | 31.70 | 2.91 | 33.21 | 4.16 |


#### Measured rows appended to this paper panel

Campaign measurements, not newly reproduced VQACL/QUAD comparator rows. Pretrained-T5-preserving BF16/frozen-backbone initialization differs from the original paper condition. Paper numbers above remain untouched; no measured SCoT row is inferred from these ours summaries. Novel AP uses all five folds: VQAv2 supplementary six-type and NExT-QA native seven-type. The six-type forgetting cell is structurally unavailable in this collector and is not filled with nine-task forgetting.

| Method | VQA standard AP | VQA standard Forget | VQA novel AP | VQA novel Forget | NQA standard AP | NQA standard Forget | NQA novel AP | NQA novel Forget |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ours (measured; condition differs) | 40.112 | 0.3355555556 | 35.57033333 | — (6-type Forget not collected) | 19.96209691 | 0.5415335784 | 7.711662479 | 0.3354412604 |

#### Native-denominator measurements for this panel

Separate native composition denominator; never substitute these columns into the VQAv2 six-type panel.

| Dataset | Native novel task denominator | Novel AP | Novel Forget (max) |
| --- | --- | --- | --- |
| VQA | 9 | 39.11311111 | 0.1485 |
| NQA | 7 | 7.711662479 | 0.3354412604 |

### VQACL — Table 2

Source: [`Zhang_VQACL_A_Novel_Visual_Question_Answering_Continual_Learning_Setting_CVPR_2023_paper.pdf`, Table 2, physical p. 7](../papers/Zhang_VQACL_A_Novel_Visual_Question_Answering_Continual_Learning_Setting_CVPR_2023_paper.pdf#page=7).

Five held-out visual groups; Novel/Seen AP (%). 'Ours' in the paper means VQACL, not campaign ours.

| Dataset / method | G1 Novel | G1 Seen | G2 Novel | G2 Seen | G3 Novel | G3 Seen | G4 Novel | G4 Seen | G5 Novel | G5 Seen | Avg Novel | Avg Seen |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| VQAv2 / DER | 30.80 | 29.89 | 32.19 | 33.24 | 34.88 | 34.08 | 29.60 | 30.90 | 30.14 | 32.56 | 31.52 | 32.13 |
| VQAv2 / VS | 33.35 | 33.87 | 33.18 | 32.21 | 34.50 | 33.84 | 31.29 | 33.98 | 32.46 | 33.87 | 32.96 | 33.55 |
| VQAv2 / ER | 34.52 | 37.03 | 33.40 | 35.55 | 34.79 | 34.20 | 33.86 | 35.02 | 32.34 | 35.91 | 33.78 | 35.54 |
| VQAv2 / VQACL | 36.12 | 37.99 | 35.39 | 36.92 | 36.26 | 35.16 | 34.85 | 35.64 | 34.36 | 36.28 | 35.40 | 36.40 |
|  |
| NExT-QA / DER | 27.56 | 26.09 | 26.14 | 24.54 | 23.53 | 26.43 | 9.30 | 9.79 | 21.26 | 23.74 | 21.56 | 21.38 |
| NExT-QA / VS | 31.42 | 30.88 | 29.17 | 31.26 | 25.23 | 26.10 | 30.01 | 29.10 | 31.54 | 31.79 | 29.47 | 29.83 |
| NExT-QA / ER | 31.86 | 34.51 | 32.36 | 35.08 | 29.50 | 34.30 | 33.57 | 33.30 | 33.71 | 32.91 | 32.20 | 34.02 |
| NExT-QA / VQACL | 35.50 | 35.54 | 33.97 | 35.91 | 31.34 | 35.62 | 34.08 | 33.57 | 36.71 | 33.46 | 34.22 | 34.82 |
| VQAv2 / + (VQACL minus ER) | 1.60 | 0.96 | 1.99 | 1.37 | 1.47 | 0.96 | 0.99 | 0.62 | 2.02 | 0.37 | 1.62 | 0.86 |
| NExT-QA / + (VQACL minus ER) | 3.64 | 1.03 | 1.61 | 0.83 | 1.84 | 1.32 | 0.51 | 0.27 | 3.00 | 0.55 | 2.02 | 0.80 |


#### Measured rows appended to this paper panel

Campaign measurements, not newly reproduced VQACL/QUAD comparator rows. Pretrained-T5-preserving BF16/frozen-backbone initialization differs from the original paper condition. Paper numbers above remain untouched; no measured SCoT row is inferred from these ours summaries. VQAv2 uses the separately collected supplementary six-type AP, not native nine-type AP. NExT-QA uses native seven-type AP. Paper Group-1 maps to campaign VQAv2 G1 and NExT-QA G0. Means are five-fold means, not seed means.

| Dataset / method | G1 Novel | G1 Seen | G2 Novel | G2 Seen | G3 Novel | G3 Seen | G4 Novel | G4 Seen | G5 Novel | G5 Seen | Avg Novel | Avg Seen |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| VQAv2 / Ours (measured) | 32.66666667 | 35.15666667 | 35.205 | 38.93333333 | 36.58166667 | 37.48166667 | 36.44833333 | 38.75166667 | 36.95 | 37.54 | 35.57033333 | 37.57266667 |
| NExT-QA / Ours (measured) | 10.23555653 | 11.89285714 | 11.55873932 | 10.37142857 | 9.213439108 | 12.02285714 | 2.281065424 | 2.162857143 | 5.269512017 | 5.687142857 | 7.711662479 | 8.427428571 |

#### Native-denominator fold measurements

Native nine/seven-type values retained separately.

| Dataset | Paper group | Run | Native Novel AP | Native Seen AP |
| --- | --- | --- | --- | --- |
| VQAv2 | 1 | A-VQA-COMP-G1 | 37.44777778 | 38.88666667 |
| VQAv2 | 2 | A-VQA-COMP-G2 | 38.33111111 | 42.00777778 |
| VQAv2 | 3 | A-VQA-COMP-G3 | 39.46222222 | 40.69666667 |
| VQAv2 | 4 | A-VQA-COMP-G4 | 40.14888889 | 41.87444444 |
| VQAv2 | 5 | A-VQA-COMP-G5 | 40.17555556 | 40.6 |
| NExT-QA | 1 | A-NQA-COMP-G0 | 10.23555653 | 11.89285714 |
| NExT-QA | 2 | A-NQA-COMP-G1 | 11.55873932 | 10.37142857 |
| NExT-QA | 3 | A-NQA-COMP-G2 | 9.213439108 | 12.02285714 |
| NExT-QA | 4 | A-NQA-COMP-G3 | 2.281065424 | 2.162857143 |
| NExT-QA | 5 | A-NQA-COMP-G4 | 5.269512017 | 5.687142857 |

### QUAD — Table 2

Source: [`2502.04469v2-QUAD.pdf`, Table 2, physical p. 7](../papers/2502.04469v2-QUAD.pdf#page=7).

Five held-out visual groups. Printed NExT-QA VQACL values differ from VQACL Table 2. Printed means are not recomputed.

| Dataset / method | G1 Novel | G1 Seen | G2 Novel | G2 Seen | G3 Novel | G3 Seen | G4 Novel | G4 Seen | G5 Novel | G5 Seen | Avg Novel | Avg Seen |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| VQAv2 / DER | 30.80 | 29.89 | 32.19 | 33.24 | 34.88 | 34.08 | 29.60 | 30.90 | 30.14 | 32.56 | 31.52 | 32.13 |
| VQAv2 / VS | 33.35 | 33.87 | 33.18 | 32.21 | 34.50 | 33.84 | 31.29 | 33.98 | 32.46 | 33.87 | 32.96 | 33.55 |
| VQAv2 / ER | 34.52 | 37.03 | 33.40 | 35.55 | 34.79 | 34.20 | 33.86 | 35.02 | 32.34 | 35.91 | 33.78 | 35.54 |
| VQAv2 / VQACL | 36.12 | 37.99 | 35.39 | 36.92 | 36.26 | 35.16 | 34.85 | 35.64 | 34.36 | 36.28 | 35.40 | 36.40 |
|  |
| NExT-QA / DER | 27.56 | 26.09 | 26.14 | 24.54 | 23.53 | 26.43 | 9.30 | 9.79 | 21.26 | 23.74 | 21.56 | 21.38 |
| NExT-QA / VS | 31.42 | 30.88 | 29.17 | 31.26 | 25.23 | 26.10 | 30.01 | 29.10 | 31.54 | 31.79 | 29.47 | 29.83 |
| NExT-QA / ER | 31.86 | 34.51 | 32.36 | 35.08 | 29.50 | 34.30 | 33.57 | 33.30 | 33.71 | 32.91 | 32.20 | 34.02 |
| NExT-QA / VQACL | 32.86 | 31.47 | 31.98 | 35.58 | 31.79 | 35.70 | 35.04 | 34.12 | 37.62 | 34.92 | 33.85 | 34.35 |
| NExT-QA / QUAD | 33.42 | 33.92 | 32.02 | 35.42 | 31.78 | 36.36 | 32.98 | 33.34 | 37.84 | 34.06 | 33.21 | 34.62 |
| VQAv2 / QUAD | 39.19 | 41.06 | 38.40 | 39.50 | 43.15 | 39.19 | 40.01 | 40.72 | 39.20 | 40.62 | 40.00 | 40.21 |


#### Measured rows appended to this paper panel

Campaign measurements, not newly reproduced VQACL/QUAD comparator rows. Pretrained-T5-preserving BF16/frozen-backbone initialization differs from the original paper condition. Paper numbers above remain untouched; no measured SCoT row is inferred from these ours summaries. VQAv2 uses the separately collected supplementary six-type AP, not native nine-type AP. NExT-QA uses native seven-type AP. Paper Group-1 maps to campaign VQAv2 G1 and NExT-QA G0. Means are five-fold means, not seed means.

| Dataset / method | G1 Novel | G1 Seen | G2 Novel | G2 Seen | G3 Novel | G3 Seen | G4 Novel | G4 Seen | G5 Novel | G5 Seen | Avg Novel | Avg Seen |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| VQAv2 / Ours (measured) | 32.66666667 | 35.15666667 | 35.205 | 38.93333333 | 36.58166667 | 37.48166667 | 36.44833333 | 38.75166667 | 36.95 | 37.54 | 35.57033333 | 37.57266667 |
| NExT-QA / Ours (measured) | 10.23555653 | 11.89285714 | 11.55873932 | 10.37142857 | 9.213439108 | 12.02285714 | 2.281065424 | 2.162857143 | 5.269512017 | 5.687142857 | 7.711662479 | 8.427428571 |

#### Native-denominator fold measurements

Native nine/seven-type values retained separately.

| Dataset | Paper group | Run | Native Novel AP | Native Seen AP |
| --- | --- | --- | --- | --- |
| VQAv2 | 1 | A-VQA-COMP-G1 | 37.44777778 | 38.88666667 |
| VQAv2 | 2 | A-VQA-COMP-G2 | 38.33111111 | 42.00777778 |
| VQAv2 | 3 | A-VQA-COMP-G3 | 39.46222222 | 40.69666667 |
| VQAv2 | 4 | A-VQA-COMP-G4 | 40.14888889 | 41.87444444 |
| VQAv2 | 5 | A-VQA-COMP-G5 | 40.17555556 | 40.6 |
| NExT-QA | 1 | A-NQA-COMP-G0 | 10.23555653 | 11.89285714 |
| NExT-QA | 2 | A-NQA-COMP-G1 | 11.55873932 | 10.37142857 |
| NExT-QA | 3 | A-NQA-COMP-G2 | 9.213439108 | 12.02285714 |
| NExT-QA | 4 | A-NQA-COMP-G3 | 2.281065424 | 2.162857143 |
| NExT-QA | 5 | A-NQA-COMP-G4 | 5.269512017 | 5.687142857 |

### VQACL — Table 3

Source: [`Zhang_VQACL_A_Novel_Visual_Question_Answering_Continual_Learning_Setting_CVPR_2023_paper.pdf`, Table 3, physical p. 7](../papers/Zhang_VQACL_A_Novel_Visual_Question_Answering_Continual_Learning_Setting_CVPR_2023_paper.pdf#page=7).

NExT-QA components; composition Group-1. Campaign no-expansion/router interventions are not these components.

| Method | Standard AP | Standard Forget | Composition AP | Composition Forget |
| --- | --- | --- | --- | --- |
| Ours w/o SS | 15.07 | 11.79 | 15.49 | 13.23 |
| Ours w/o SI | 30.55 | 4.91 | 31.86 | 7.67 |
| Ours QV-SI | 31.88 | 3.06 | 32.35 | 9.47 |
| Ours (VQACL) | 32.27 | 3.00 | 35.50 | 4.45 |


#### Ours-specific interventions corresponding to this ablation panel

Campaign measurements, not newly reproduced VQACL/QUAD comparator rows. Pretrained-T5-preserving BF16/frozen-backbone initialization differs from the original paper condition. Paper numbers above remain untouched; no measured SCoT row is inferred from these ours summaries. Ours no-expansion is not removal of VQACL SS/SI or QUAD QR/ACD. These are separately approved training interventions; no equivalence to the paper component rows is claimed.

| Run | Native subset | AP | Forget (max) | BWT |
| --- | --- | --- | --- | --- |
| A-NQA-STD | all | 19.96209691 | 0.5415335784 | -0.5091106739 |
| A-NQA-STD-NOEXP | all | 24.71591063 | 11.78914458 | -11.69615164 |
| A-NQA-COMP-G0 | all | 11.52828441 | 0.2096385575 | -0.1005750335 |
| A-NQA-COMP-G0 | novel | 10.23555653 | 0.2990641067 | -0.05464418635 |
| A-NQA-COMP-G0 | seen | 11.89285714 | 0.23 | -0.1166666667 |
| A-NQA-COMP-G0-NOEXP | all | 26.84347894 | 10.32540663 | -10.29546682 |
| A-NQA-COMP-G0-NOEXP | novel | 28.25556805 | 15.83203269 | -15.20879302 |
| A-NQA-COMP-G0-NOEXP | seen | 29.40714286 | 11.51833333 | -11.51833333 |
| Run | Routing variant | Native subset | AP | Forget (max) | BWT |
| --- | --- | --- | --- | --- | --- |
| A-ABL-VQA-STD | native | all | 40.112 | 0.3355555556 | -0.2766666667 |
| A-ABL-VQA-STD | oracle | all | 40.361 | 0 | 0 |
| A-ABL-VQA-STD | image | all | 18.567 | 5.048888889 | -4.036666667 |
| A-ABL-VQA-STD | question | all | 40.11 | 0.3266666667 | -0.2866666667 |
| A-ABL-VQA-STD | random | all | 15.989 | 5.42 | -4.023333333 |
| A-ABL-VQA-STD | uniform | all | 23.59 | 5.247777778 | -3.936666667 |
| A-ABL-VQA-G1 | native | all | 37.217 | 0.4411111111 | -0.4222222222 |
| A-ABL-VQA-G1 | native | novel | 37.44777778 | 0.15125 | -0.12375 |
| A-ABL-VQA-G1 | native | seen | 38.88666667 | 0.21375 | -0.1375 |
| A-ABL-VQA-G1 | oracle | all | 37.311 | 0 | 0 |
| A-ABL-VQA-G1 | oracle | novel | 37.16111111 | 0 | 0 |
| A-ABL-VQA-G1 | oracle | seen | 38.73 | 0 | 0 |
| A-ABL-VQA-G1 | image | all | 17.939 | 5.378888889 | -3.293333333 |
| A-ABL-VQA-G1 | image | novel | 20.26555556 | 2.35125 | 0.91 |
| A-ABL-VQA-G1 | image | seen | 18.20888889 | 4.045 | -2.19375 |
| A-ABL-VQA-G1 | question | all | 37.216 | 0.44 | -0.4188888889 |
| A-ABL-VQA-G1 | question | novel | 37.40666667 | 0.135 | -0.11 |
| A-ABL-VQA-G1 | question | seen | 38.90333333 | 0.1925 | -0.1575 |
| A-ABL-VQA-G1 | random | all | 15.104 | 5.392222222 | -4.038888889 |
| A-ABL-VQA-G1 | random | novel | 15.96555556 | 3.325 | -1.38875 |
| A-ABL-VQA-G1 | random | seen | 15.80888889 | 4.37125 | -2.91625 |
| A-ABL-VQA-G1 | uniform | all | 23.07 | 5.135555556 | -2.967777778 |
| A-ABL-VQA-G1 | uniform | novel | 25.13666667 | 2.31875 | 0.33375 |
| A-ABL-VQA-G1 | uniform | seen | 25.63888889 | 2.4925 | 0.21875 |
| A-ABL-NQA-STD | native | all | 19.96209691 | 0.5415335784 | -0.5091106739 |
| A-ABL-NQA-STD | oracle | all | 20.29958567 | 0 | 0 |
| A-ABL-NQA-STD | image | all | 9.62326234 | 2.291693495 | -2.291693495 |
| A-ABL-NQA-STD | question | all | 19.9814791 | 0.5054567706 | -0.4693422396 |
| A-ABL-NQA-STD | random | all | 9.800452964 | 2.647078389 | -2.640190779 |
| A-ABL-NQA-STD | uniform | all | 9.957247293 | 0.8359064796 | 0.8024123064 |
| A-ABL-NQA-G0 | native | all | 11.52828441 | 0.2096385575 | -0.1005750335 |
| A-ABL-NQA-G0 | native | novel | 10.23555653 | 0.2990641067 | -0.05464418635 |
| A-ABL-NQA-G0 | native | seen | 11.89285714 | 0.23 | -0.1166666667 |
| A-ABL-NQA-G0 | oracle | all | 11.54574136 | 0 | 0 |
| A-ABL-NQA-G0 | oracle | novel | 10.40444488 | 0 | 0 |
| A-ABL-NQA-G0 | oracle | seen | 11.88714286 | 0 | 0 |
| A-ABL-NQA-G0 | image | all | 6.602975067 | 2.960142228 | -2.957372475 |
| A-ABL-NQA-G0 | image | novel | 6.04657614 | 1.856181848 | -1.622358088 |
| A-ABL-NQA-G0 | image | seen | 6.958571429 | 2.658333333 | -2.658333333 |
| A-ABL-NQA-G0 | question | all | 11.56313482 | 0.1676458083 | -0.1263792538 |
| A-ABL-NQA-G0 | question | novel | 10.35307126 | 0.2217104354 | -0.1807681325 |
| A-ABL-NQA-G0 | question | seen | 11.92571429 | 0.18 | -0.1316666667 |
| A-ABL-NQA-G0 | random | all | 6.392620977 | 3.114677139 | -2.929765462 |
| A-ABL-NQA-G0 | random | novel | 6.236972783 | 2.706790218 | -1.819402702 |
| A-ABL-NQA-G0 | random | seen | 6.327142857 | 3.34 | -3.056666667 |
| A-ABL-NQA-G0 | uniform | all | 2.472687492 | 3.810549026 | -3.810549026 |
| A-ABL-NQA-G0 | uniform | novel | 2.096400791 | 2.45711827 | -2.125687388 |
| A-ABL-NQA-G0 | uniform | seen | 2.618571429 | 3.145 | -3.145 |

### QUAD — Tables 3–4

Source: [`2502.04469v2-QUAD.pdf`, Tables 3–4, physical p. 7](../papers/2502.04469v2-QUAD.pdf#page=7).

Component / attention-distillation interventions; not campaign router interventions.

| Method | VQAv2 AP | VQAv2 Forget | NExT-QA AP | NExT-QA Forget |
| --- | --- | --- | --- | --- |
| QR only | 30.72 | 13.74 | 29.04 | 4.58 |
| ACD only | 13.34 | 32.08 | 13.24 | 24.56 |
| QR + ACD (QUAD) | 39.25 | 4.91 | 31.70 | 2.91 |
| QR + Attn-dist (L1) | 34.56 | 7.91 | 30.14 | 5.78 |
| QR + Asym-Attn | 38.15 | 5.57 | 31.18 | 4.13 |


#### Ours-specific interventions corresponding to this ablation panel

Campaign measurements, not newly reproduced VQACL/QUAD comparator rows. Pretrained-T5-preserving BF16/frozen-backbone initialization differs from the original paper condition. Paper numbers above remain untouched; no measured SCoT row is inferred from these ours summaries. Ours no-expansion is not removal of VQACL SS/SI or QUAD QR/ACD. These are separately approved training interventions; no equivalence to the paper component rows is claimed.

| Run | Native subset | AP | Forget (max) | BWT |
| --- | --- | --- | --- | --- |
| A-VQA-STD | all | 40.112 | 0.3355555556 | -0.2766666667 |
| A-VQA-STD-NOEXP | all | 36.624 | 10.37222222 | -10.33777778 |
| A-NQA-STD | all | 19.96209691 | 0.5415335784 | -0.5091106739 |
| A-NQA-STD-NOEXP | all | 24.71591063 | 11.78914458 | -11.69615164 |
| Run | Routing variant | Native subset | AP | Forget (max) | BWT |
| --- | --- | --- | --- | --- | --- |
| A-ABL-VQA-STD | native | all | 40.112 | 0.3355555556 | -0.2766666667 |
| A-ABL-VQA-STD | oracle | all | 40.361 | 0 | 0 |
| A-ABL-VQA-STD | image | all | 18.567 | 5.048888889 | -4.036666667 |
| A-ABL-VQA-STD | question | all | 40.11 | 0.3266666667 | -0.2866666667 |
| A-ABL-VQA-STD | random | all | 15.989 | 5.42 | -4.023333333 |
| A-ABL-VQA-STD | uniform | all | 23.59 | 5.247777778 | -3.936666667 |
| A-ABL-VQA-G1 | native | all | 37.217 | 0.4411111111 | -0.4222222222 |
| A-ABL-VQA-G1 | native | novel | 37.44777778 | 0.15125 | -0.12375 |
| A-ABL-VQA-G1 | native | seen | 38.88666667 | 0.21375 | -0.1375 |
| A-ABL-VQA-G1 | oracle | all | 37.311 | 0 | 0 |
| A-ABL-VQA-G1 | oracle | novel | 37.16111111 | 0 | 0 |
| A-ABL-VQA-G1 | oracle | seen | 38.73 | 0 | 0 |
| A-ABL-VQA-G1 | image | all | 17.939 | 5.378888889 | -3.293333333 |
| A-ABL-VQA-G1 | image | novel | 20.26555556 | 2.35125 | 0.91 |
| A-ABL-VQA-G1 | image | seen | 18.20888889 | 4.045 | -2.19375 |
| A-ABL-VQA-G1 | question | all | 37.216 | 0.44 | -0.4188888889 |
| A-ABL-VQA-G1 | question | novel | 37.40666667 | 0.135 | -0.11 |
| A-ABL-VQA-G1 | question | seen | 38.90333333 | 0.1925 | -0.1575 |
| A-ABL-VQA-G1 | random | all | 15.104 | 5.392222222 | -4.038888889 |
| A-ABL-VQA-G1 | random | novel | 15.96555556 | 3.325 | -1.38875 |
| A-ABL-VQA-G1 | random | seen | 15.80888889 | 4.37125 | -2.91625 |
| A-ABL-VQA-G1 | uniform | all | 23.07 | 5.135555556 | -2.967777778 |
| A-ABL-VQA-G1 | uniform | novel | 25.13666667 | 2.31875 | 0.33375 |
| A-ABL-VQA-G1 | uniform | seen | 25.63888889 | 2.4925 | 0.21875 |
| A-ABL-NQA-STD | native | all | 19.96209691 | 0.5415335784 | -0.5091106739 |
| A-ABL-NQA-STD | oracle | all | 20.29958567 | 0 | 0 |
| A-ABL-NQA-STD | image | all | 9.62326234 | 2.291693495 | -2.291693495 |
| A-ABL-NQA-STD | question | all | 19.9814791 | 0.5054567706 | -0.4693422396 |
| A-ABL-NQA-STD | random | all | 9.800452964 | 2.647078389 | -2.640190779 |
| A-ABL-NQA-STD | uniform | all | 9.957247293 | 0.8359064796 | 0.8024123064 |
| A-ABL-NQA-G0 | native | all | 11.52828441 | 0.2096385575 | -0.1005750335 |
| A-ABL-NQA-G0 | native | novel | 10.23555653 | 0.2990641067 | -0.05464418635 |
| A-ABL-NQA-G0 | native | seen | 11.89285714 | 0.23 | -0.1166666667 |
| A-ABL-NQA-G0 | oracle | all | 11.54574136 | 0 | 0 |
| A-ABL-NQA-G0 | oracle | novel | 10.40444488 | 0 | 0 |
| A-ABL-NQA-G0 | oracle | seen | 11.88714286 | 0 | 0 |
| A-ABL-NQA-G0 | image | all | 6.602975067 | 2.960142228 | -2.957372475 |
| A-ABL-NQA-G0 | image | novel | 6.04657614 | 1.856181848 | -1.622358088 |
| A-ABL-NQA-G0 | image | seen | 6.958571429 | 2.658333333 | -2.658333333 |
| A-ABL-NQA-G0 | question | all | 11.56313482 | 0.1676458083 | -0.1263792538 |
| A-ABL-NQA-G0 | question | novel | 10.35307126 | 0.2217104354 | -0.1807681325 |
| A-ABL-NQA-G0 | question | seen | 11.92571429 | 0.18 | -0.1316666667 |
| A-ABL-NQA-G0 | random | all | 6.392620977 | 3.114677139 | -2.929765462 |
| A-ABL-NQA-G0 | random | novel | 6.236972783 | 2.706790218 | -1.819402702 |
| A-ABL-NQA-G0 | random | seen | 6.327142857 | 3.34 | -3.056666667 |
| A-ABL-NQA-G0 | uniform | all | 2.472687492 | 3.810549026 | -3.810549026 |
| A-ABL-NQA-G0 | uniform | novel | 2.096400791 | 2.45711827 | -2.125687388 |
| A-ABL-NQA-G0 | uniform | seen | 2.618571429 | 3.145 | -3.145 |

## Approved non-execution boundaries

| Paper experiment | Reason / correspondence |
| --- | --- |
| VQACL Fig.6 (p.8) | Vanilla-only order study; no campaign ours row was approved. |
| VQACL Fig.5; QUAD Fig.9 | Method-specific α/β/λ sweeps, not parameters of campaign ours. |
| QUAD Figs.2,6–8 | Method-specific object matching/attention analysis; Fig.2 training subset unspecified. |
| QUAD Tables 5–6 (pp.16–17) | BLIP-2/LLaVA backbone and training settings unspecified; Protocol B is not a substitute. |

Campaign A preserves pretrained T5 with BF16 and frozen backbone, unlike a claim of reproducing the original paper initialization. Native VQAv2 scoring, NExT-QA WUPS, and six-type versus native composition denominators remain distinct. Paper table inconsistencies are preserved, not silently reconciled.

## Standard results — VQACL Table 1 / QUAD Tables 1–2

| Run | Subset | AP | Forget (max) | BWT (diagonal) |
| --- | --- | --- | --- | --- |
| A-VQA-STD | all | 40.112 | 0.3355555556 | -0.2766666667 |
| A-NQA-STD | all | 19.96209691 | 0.5415335784 | -0.5091106739 |

## Composition — all five folds (VQACL Tables 1–2 / QUAD Tables 1–2)

### VQA: native 9-task novel/seen

| Run | Subset | AP | Forget (max) | BWT (diagonal) |
| --- | --- | --- | --- | --- |
| A-VQA-COMP-G1 | all | 37.217 | 0.4411111111 | -0.4222222222 |
| A-VQA-COMP-G1 | novel | 37.44777778 | 0.15125 | -0.12375 |
| A-VQA-COMP-G1 | seen | 38.88666667 | 0.21375 | -0.1375 |
| A-VQA-COMP-G2 | all | 40.182 | 0.3444444444 | -0.2988888889 |
| A-VQA-COMP-G2 | novel | 38.33111111 | 0.26125 | -0.09875 |
| A-VQA-COMP-G2 | seen | 42.00777778 | 0.1425 | -0.0975 |
| A-VQA-COMP-G3 | all | 39.205 | 0.3677777778 | -0.32 |
| A-VQA-COMP-G3 | novel | 39.46222222 | 0.155 | -0.11875 |
| A-VQA-COMP-G3 | seen | 40.69666667 | 0.15125 | -0.08375 |
| A-VQA-COMP-G4 | all | 40.263 | 0.3188888889 | -0.2433333333 |
| A-VQA-COMP-G4 | novel | 40.14888889 | 0.06125 | 0.09375 |
| A-VQA-COMP-G4 | seen | 41.87444444 | 0.11125 | -0.02125 |
| A-VQA-COMP-G5 | all | 39.351 | 0.3155555556 | -0.2733333333 |
| A-VQA-COMP-G5 | novel | 40.17555556 | 0.11375 | 0.04375 |
| A-VQA-COMP-G5 | seen | 40.6 | 0.12625 | -0.07375 |
| VQA five-fold mean | all | 39.2436 | 0.3575555556 | -0.3115555556 |
| VQA five-fold mean | novel | 39.11311111 | 0.1485 | -0.04075 |
| VQA five-fold mean | seen | 40.81311111 | 0.149 | -0.08275 |

### NQA: native 7-task novel/seen

| Run | Subset | AP | Forget (max) | BWT (diagonal) |
| --- | --- | --- | --- | --- |
| A-NQA-COMP-G0 | all | 11.52828441 | 0.2096385575 | -0.1005750335 |
| A-NQA-COMP-G0 | novel | 10.23555653 | 0.2990641067 | -0.05464418635 |
| A-NQA-COMP-G0 | seen | 11.89285714 | 0.23 | -0.1166666667 |
| A-NQA-COMP-G1 | all | 10.51691471 | 0.316744037 | -0.2730046192 |
| A-NQA-COMP-G1 | novel | 11.55873932 | 0.01740807392 | 0.07890206466 |
| A-NQA-COMP-G1 | seen | 10.37142857 | 0.4266666667 | -0.3833333333 |
| A-NQA-COMP-G2 | all | 11.63420898 | 0.3556132955 | -0.3326615749 |
| A-NQA-COMP-G2 | novel | 9.213439108 | 0.5001899711 | -0.4532271642 |
| A-NQA-COMP-G2 | seen | 12.02285714 | 0.4 | -0.3733333333 |
| A-NQA-COMP-G3 | all | 3.193820202 | 0.301003155 | -0.298069381 |
| A-NQA-COMP-G3 | novel | 2.281065424 | 0.5599746832 | -0.5599746832 |
| A-NQA-COMP-G3 | seen | 2.162857143 | 0.215 | -0.1983333333 |
| A-NQA-COMP-G4 | all | 6.141122719 | 0.1638701581 | -0.1227477189 |
| A-NQA-COMP-G4 | novel | 5.269512017 | 0.3005694673 | -0.1937725663 |
| A-NQA-COMP-G4 | seen | 5.687142857 | 0.13 | -0.1033333333 |
| NQA five-fold mean | all | 8.602870206 | 0.2693738406 | -0.2254116655 |
| NQA five-fold mean | novel | 7.711662479 | 0.3354412604 | -0.2365433071 |
| NQA five-fold mean | seen | 8.427428571 | 0.2803333333 | -0.235 |

### Supplementary VQAv2 six-type AP (separate denominator)

| Run | Novel six-type AP | Seen six-type AP |
| --- | --- | --- |
| A-VQA-COMP-G1 | 32.66666667 | 35.15666667 |
| A-VQA-COMP-G2 | 35.205 | 38.93333333 |
| A-VQA-COMP-G3 | 36.58166667 | 37.48166667 |
| A-VQA-COMP-G4 | 36.44833333 | 38.75166667 |
| A-VQA-COMP-G5 | 36.95 | 37.54 |
| VQA five-fold mean | 35.57033333 | 37.57266667 |

## No-expansion training ablation

These are ours-specific conditions, not renamed VQACL/QUAD components. No-expansion continues training one expert; its frozen-expert attestation has no prior expert to protect.

| Run | Subset | AP | Forget (max) | BWT (diagonal) |
| --- | --- | --- | --- | --- |
| A-VQA-STD | all | 40.112 | 0.3355555556 | -0.2766666667 |
| A-VQA-STD-NOEXP | all | 36.624 | 10.37222222 | -10.33777778 |
| A-VQA-COMP-G1 | all | 37.217 | 0.4411111111 | -0.4222222222 |
| A-VQA-COMP-G1 | novel | 37.44777778 | 0.15125 | -0.12375 |
| A-VQA-COMP-G1 | seen | 38.88666667 | 0.21375 | -0.1375 |
| A-VQA-COMP-G1-NOEXP | all | 37.189 | 8.405555556 | -8.405555556 |
| A-VQA-COMP-G1-NOEXP | novel | 38.89555556 | 6.7475 | -6.69625 |
| A-VQA-COMP-G1-NOEXP | seen | 38.77111111 | 9.6825 | -9.6825 |
| A-NQA-STD | all | 19.96209691 | 0.5415335784 | -0.5091106739 |
| A-NQA-STD-NOEXP | all | 24.71591063 | 11.78914458 | -11.69615164 |
| A-NQA-COMP-G0 | all | 11.52828441 | 0.2096385575 | -0.1005750335 |
| A-NQA-COMP-G0 | novel | 10.23555653 | 0.2990641067 | -0.05464418635 |
| A-NQA-COMP-G0 | seen | 11.89285714 | 0.23 | -0.1166666667 |
| A-NQA-COMP-G0-NOEXP | all | 26.84347894 | 10.32540663 | -10.29546682 |
| A-NQA-COMP-G0-NOEXP | novel | 28.25556805 | 15.83203269 | -15.20879302 |
| A-NQA-COMP-G0-NOEXP | seen | 29.40714286 | 11.51833333 | -11.51833333 |

## Routing ablations — six variants at every stage

Native, oracle, image-only, question-only, random and uniform are evaluated without retraining. Routing accuracy is question-weighted, not task-macro; uniform uses expert sentinel -1 and its recorded routing accuracy is not a hard-router selection accuracy.

### A-ABL-VQA-STD

| Run | Subset | AP | Forget (max) | BWT (diagonal) |
| --- | --- | --- | --- | --- |
| native | all | 40.112 | 0.3355555556 | -0.2766666667 |
| oracle | all | 40.361 | 0 | 0 |
| image | all | 18.567 | 5.048888889 | -4.036666667 |
| question | all | 40.11 | 0.3266666667 | -0.2866666667 |
| random | all | 15.989 | 5.42 | -4.023333333 |
| uniform | all | 23.59 | 5.247777778 | -3.936666667 |

### A-ABL-VQA-G1

| Run | Subset | AP | Forget (max) | BWT (diagonal) |
| --- | --- | --- | --- | --- |
| native | all | 37.217 | 0.4411111111 | -0.4222222222 |
| native | novel | 37.44777778 | 0.15125 | -0.12375 |
| native | seen | 38.88666667 | 0.21375 | -0.1375 |
| oracle | all | 37.311 | 0 | 0 |
| oracle | novel | 37.16111111 | 0 | 0 |
| oracle | seen | 38.73 | 0 | 0 |
| image | all | 17.939 | 5.378888889 | -3.293333333 |
| image | novel | 20.26555556 | 2.35125 | 0.91 |
| image | seen | 18.20888889 | 4.045 | -2.19375 |
| question | all | 37.216 | 0.44 | -0.4188888889 |
| question | novel | 37.40666667 | 0.135 | -0.11 |
| question | seen | 38.90333333 | 0.1925 | -0.1575 |
| random | all | 15.104 | 5.392222222 | -4.038888889 |
| random | novel | 15.96555556 | 3.325 | -1.38875 |
| random | seen | 15.80888889 | 4.37125 | -2.91625 |
| uniform | all | 23.07 | 5.135555556 | -2.967777778 |
| uniform | novel | 25.13666667 | 2.31875 | 0.33375 |
| uniform | seen | 25.63888889 | 2.4925 | 0.21875 |

| Variant | Novel six-type AP | Seen six-type AP |
| --- | --- | --- |
| native | 32.66666667 | 35.15666667 |
| oracle | 32.05666667 | 34.85666667 |
| image | 18.61 | 16.275 |
| question | 32.55166667 | 35.24166667 |
| random | 12.195 | 12.495 |
| uniform | 14.67666667 | 15.55166667 |

### A-ABL-NQA-STD

| Run | Subset | AP | Forget (max) | BWT (diagonal) |
| --- | --- | --- | --- | --- |
| native | all | 19.96209691 | 0.5415335784 | -0.5091106739 |
| oracle | all | 20.29958567 | 0 | 0 |
| image | all | 9.62326234 | 2.291693495 | -2.291693495 |
| question | all | 19.9814791 | 0.5054567706 | -0.4693422396 |
| random | all | 9.800452964 | 2.647078389 | -2.640190779 |
| uniform | all | 9.957247293 | 0.8359064796 | 0.8024123064 |

### A-ABL-NQA-G0

| Run | Subset | AP | Forget (max) | BWT (diagonal) |
| --- | --- | --- | --- | --- |
| native | all | 11.52828441 | 0.2096385575 | -0.1005750335 |
| native | novel | 10.23555653 | 0.2990641067 | -0.05464418635 |
| native | seen | 11.89285714 | 0.23 | -0.1166666667 |
| oracle | all | 11.54574136 | 0 | 0 |
| oracle | novel | 10.40444488 | 0 | 0 |
| oracle | seen | 11.88714286 | 0 | 0 |
| image | all | 6.602975067 | 2.960142228 | -2.957372475 |
| image | novel | 6.04657614 | 1.856181848 | -1.622358088 |
| image | seen | 6.958571429 | 2.658333333 | -2.658333333 |
| question | all | 11.56313482 | 0.1676458083 | -0.1263792538 |
| question | novel | 10.35307126 | 0.2217104354 | -0.1807681325 |
| question | seen | 11.92571429 | 0.18 | -0.1316666667 |
| random | all | 6.392620977 | 3.114677139 | -2.929765462 |
| random | novel | 6.236972783 | 2.706790218 | -1.819402702 |
| random | seen | 6.327142857 | 3.34 | -3.056666667 |
| uniform | all | 2.472687492 | 3.810549026 | -3.810549026 |
| uniform | novel | 2.096400791 | 2.45711827 | -2.125687388 |
| uniform | seen | 2.618571429 | 3.145 | -3.145 |

## Router-memory sensitivity — five prefixes

Limits are exemplars per learned task, not replay memory. Total exemplars below are the final-stage prefix capacity (task count × limit), not measured bytes or a promise that all tasks supply that many exemplars. VQAv2 limits 100/200/300/400/500 give capacities 1000–5000; NExT-QA limits 12/25/37/50/62 give 96/200/296/400/496 (integer per-task approximation to nominal 100–500). Full-memory scores are required to equal main training scores exactly.

### A-MEM-VQA-STD

| Prefix/task | Final prefix capacity | Subset | AP | Forget (max) | BWT (diagonal) |
| --- | --- | --- | --- | --- | --- |
| 100 | 1000 | all | 39.423 | 0.7644444444 | -0.7544444444 |
| 200 | 2000 | all | 39.907 | 0.5233333333 | -0.5033333333 |
| 300 | 3000 | all | 40.029 | 0.4633333333 | -0.4244444444 |
| 400 | 4000 | all | 40.064 | 0.3777777778 | -0.3622222222 |
| 500 | 5000 | all | 40.112 | 0.3355555556 | -0.2766666667 |

### A-MEM-VQA-G1

| Prefix/task | Final prefix capacity | Subset | AP | Forget (max) | BWT (diagonal) |
| --- | --- | --- | --- | --- | --- |
| 100 | 1000 | all | 36.749 | 0.9344444444 | -0.91 |
| 100 | 1000 | novel | 37.24888889 | 0.49 | -0.46875 |
| 100 | 1000 | seen | 38.60555556 | 0.31125 | -0.27 |
| 200 | 2000 | all | 36.992 | 0.6577777778 | -0.6577777778 |
| 200 | 2000 | novel | 37.34888889 | 0.30375 | -0.26875 |
| 200 | 2000 | seen | 38.77111111 | 0.2375 | -0.19125 |
| 300 | 3000 | all | 37.169 | 0.5833333333 | -0.58 |
| 300 | 3000 | novel | 37.42 | 0.22875 | -0.21625 |
| 300 | 3000 | seen | 38.95 | 0.24 | -0.21125 |
| 400 | 4000 | all | 37.272 | 0.4011111111 | -0.3922222222 |
| 400 | 4000 | novel | 37.53333333 | 0.12875 | -0.08375 |
| 400 | 4000 | seen | 38.93333333 | 0.09875 | -0.0925 |
| 500 | 5000 | all | 37.217 | 0.4411111111 | -0.4222222222 |
| 500 | 5000 | novel | 37.44777778 | 0.15125 | -0.12375 |
| 500 | 5000 | seen | 38.88666667 | 0.21375 | -0.1375 |

| Prefix/task | Novel six-type AP | Seen six-type AP |
| --- | --- | --- |
| 100 | 32.62166667 | 34.88333333 |
| 200 | 32.715 | 35.045 |
| 300 | 32.67333333 | 35.245 |
| 400 | 32.79 | 35.19166667 |
| 500 | 32.66666667 | 35.15666667 |

### A-MEM-NQA-STD

| Prefix/task | Final prefix capacity | Subset | AP | Forget (max) | BWT (diagonal) |
| --- | --- | --- | --- | --- | --- |
| 12 | 96 | all | 19.3683283 | 0.5482435897 | -0.3275021637 |
| 25 | 200 | all | 19.78519077 | 0.6090449244 | -0.5576037463 |
| 37 | 296 | all | 19.88417785 | 0.5962020188 | -0.5236288667 |
| 50 | 400 | all | 19.90475572 | 0.5985392439 | -0.5244297513 |
| 62 | 496 | all | 19.96209691 | 0.5415335784 | -0.5091106739 |

### A-MEM-NQA-G0

| Prefix/task | Final prefix capacity | Subset | AP | Forget (max) | BWT (diagonal) |
| --- | --- | --- | --- | --- | --- |
| 12 | 96 | all | 10.84621766 | 0.4201733796 | -0.2649518603 |
| 12 | 96 | novel | 9.293368959 | 0.462936797 | -0.3803328628 |
| 12 | 96 | seen | 11.17428571 | 0.4316666667 | -0.2383333333 |
| 25 | 200 | all | 11.42846565 | 0.296461757 | -0.1225945457 |
| 25 | 200 | novel | 9.829335439 | 0.4162044795 | -0.08579143091 |
| 25 | 200 | seen | 11.81571429 | 0.3233333333 | -0.1366666667 |
| 37 | 296 | all | 11.44496941 | 0.3195404433 | -0.2696057911 |
| 37 | 296 | novel | 9.833912007 | 0.5573589423 | -0.2419323867 |
| 37 | 296 | seen | 11.83714286 | 0.36 | -0.3116666667 |
| 50 | 400 | all | 11.39854196 | 0.3109493057 | -0.182863561 |
| 50 | 400 | novel | 9.995032773 | 0.6186971188 | -0.05651998053 |
| 50 | 400 | seen | 11.75571429 | 0.3233333333 | -0.225 |
| 62 | 496 | all | 11.52828441 | 0.2096385575 | -0.1005750335 |
| 62 | 496 | novel | 10.23555653 | 0.2990641067 | -0.05464418635 |
| 62 | 496 | seen | 11.89285714 | 0.23 | -0.1166666667 |

## LR sensitivity — validation AP only

| Run | LR | Split | AP | Role |
| --- | --- | --- | --- | --- |
| A-VQA-STD | 0.0001 | val | 41.186 | fixed main |
| A-VQA-STD-LR3E4 | 0.0003 | val | 45.286 | sensitivity only |
| A-VQA-STD-LR1E3 | 0.001 | val | 47.945 | sensitivity only |

Validation AP exceeds fixed main by at least 2 points for A-VQA-STD-LR3E4, A-VQA-STD-LR1E3; a main-LR change would require separate approval. No change or selection is made here.

## All training stage matrices and per-task BWT

### A-VQA-STD

#### test / all

| Stage / evaluated task | q_recognition | q_location | q_judge | q_commonsense | q_count | q_action | q_color | q_type | q_subcategory | q_causal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| q_recognition | 30.36 | — | — | — | — | — | — | — | — | — |
| q_location | 30.38 | 22 | — | — | — | — | — | — | — | — |
| q_judge | 30.38 | 22 | 68.31 | — | — | — | — | — | — | — |
| q_commonsense | 30.35 | 22 | 68.35 | 67.25 | — | — | — | — | — | — |
| q_count | 30.29 | 22 | 68.29 | 67.29 | 37.61 | — | — | — | — | — |
| q_action | 29.53 | 22 | 68.03 | 67.26 | 37.61 | 51.25 | — | — | — | — |
| q_color | 29.48 | 22 | 67.89 | 67.26 | 37.61 | 51.37 | 48.61 | — | — | — |
| q_type | 29.17 | 22 | 67.75 | 67.33 | 37.57 | 51.57 | 48.61 | 26.24 | — | — |
| q_subcategory | 28.66 | 22 | 67.86 | 66.9 | 37.49 | 51.64 | 48.61 | 26.24 | 44.93 | — |
| q_causal | 28.62 | 22 | 67.91 | 66.59 | 37.53 | 51.83 | 48.61 | 26.24 | 44.74 | 7.05 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| q_recognition | -1.74 |
| q_location | 0 |
| q_judge | -0.4 |
| q_commonsense | -0.66 |
| q_count | -0.08 |
| q_action | 0.58 |
| q_color | 0 |
| q_type | 0 |
| q_subcategory | -0.19 |

#### val / all

| Stage / evaluated task | q_recognition | q_location | q_judge | q_commonsense | q_count | q_action | q_color | q_type | q_subcategory | q_causal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| q_recognition | 31.87 | — | — | — | — | — | — | — | — | — |
| q_location | 31.93 | 25.76 | — | — | — | — | — | — | — | — |
| q_judge | 31.91 | 25.76 | 68.97 | — | — | — | — | — | — | — |
| q_commonsense | 31.85 | 25.76 | 68.82 | 67.83 | — | — | — | — | — | — |
| q_count | 31.89 | 25.6 | 68.78 | 67.83 | 37.75 | — | — | — | — | — |
| q_action | 30.49 | 25.76 | 68.32 | 67.76 | 37.72 | 51.86 | — | — | — | — |
| q_color | 30.73 | 25.6 | 68.27 | 67.76 | 37.76 | 51.76 | 49.37 | — | — | — |
| q_type | 30.53 | 25.6 | 68.23 | 67.83 | 37.76 | 51.7 | 49.37 | 30.59 | — | — |
| q_subcategory | 29.48 | 25.76 | 68.27 | 67.68 | 37.76 | 51.68 | 49.41 | 30.59 | 44.77 | — |
| q_causal | 29.81 | 25.76 | 68.33 | 67.83 | 37.76 | 51.55 | 49.41 | 30.59 | 44.8 | 6.02 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| q_recognition | -2.06 |
| q_location | 0 |
| q_judge | -0.64 |
| q_commonsense | 0 |
| q_count | 0.01 |
| q_action | -0.31 |
| q_color | 0.04 |
| q_type | 0 |
| q_subcategory | 0.03 |

### A-VQA-COMP-G1

#### test / all

| Stage / evaluated task | q_recognition | q_location | q_judge | q_commonsense | q_count | q_action | q_color | q_type | q_subcategory | q_causal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| q_recognition | 30.36 | — | — | — | — | — | — | — | — | — |
| q_location | 30.32 | 18.4 | — | — | — | — | — | — | — | — |
| q_judge | 30.38 | 18.4 | 68.08 | — | — | — | — | — | — | — |
| q_commonsense | 30.28 | 18.38 | 67.96 | 66.46 | — | — | — | — | — | — |
| q_count | 30.29 | 18.4 | 67.94 | 66.46 | 36.73 | — | — | — | — | — |
| q_action | 29.01 | 18.4 | 67.61 | 66.49 | 36.69 | 47.38 | — | — | — | — |
| q_color | 28.7 | 18.4 | 67.54 | 66.4 | 36.73 | 47.22 | 43.57 | — | — | — |
| q_type | 28.36 | 18.23 | 67.48 | 66.31 | 36.73 | 47.19 | 43.57 | 19.03 | — | — |
| q_subcategory | 27.53 | 18.23 | 67.54 | 66.61 | 36.69 | 47.27 | 43.57 | 19.03 | 40.06 | — |
| q_causal | 27.47 | 18.23 | 67.51 | 66.4 | 36.73 | 47.17 | 43.57 | 19.03 | 40.16 | 5.9 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| q_recognition | -2.89 |
| q_location | -0.17 |
| q_judge | -0.57 |
| q_commonsense | -0.06 |
| q_count | 0 |
| q_action | -0.21 |
| q_color | 0 |
| q_type | 0 |
| q_subcategory | 0.1 |

#### test / novel

| Stage / evaluated task | q_recognition | q_location | q_judge | q_commonsense | q_count | q_action | q_color | q_type | q_subcategory | q_causal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| q_recognition | — | — | — | — | — | — | — | — | — | — |
| q_location | — | 15.48 | — | — | — | — | — | — | — | — |
| q_judge | — | 15.48 | 66.25 | — | — | — | — | — | — | — |
| q_commonsense | — | 15.48 | 66.01 | 68.33 | — | — | — | — | — | — |
| q_count | — | 15.48 | 66.07 | 68.33 | 35.66 | — | — | — | — | — |
| q_action | — | 15.48 | 65.79 | 68.33 | 35.66 | 44.78 | — | — | — | — |
| q_color | — | 15.48 | 65.62 | 68.07 | 35.76 | 44.65 | 41.68 | — | — | — |
| q_type | — | 15 | 65.69 | 67.81 | 35.76 | 44.65 | 41.68 | 19.14 | — | — |
| q_subcategory | — | 15 | 65.6 | 67.63 | 35.66 | 44.9 | 41.68 | 19.14 | 39.17 | — |
| q_causal | — | 15 | 65.43 | 68.07 | 35.76 | 44.99 | 41.68 | 19.14 | 39.43 | 7.53 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| q_location | -0.48 |
| q_judge | -0.82 |
| q_commonsense | -0.26 |
| q_count | 0.1 |
| q_action | 0.21 |
| q_color | 0 |
| q_type | 0 |
| q_subcategory | 0.26 |

| Supplementary six-type AP |
| --- |
| 32.66666667 |

#### test / seen

| Stage / evaluated task | q_recognition | q_location | q_judge | q_commonsense | q_count | q_action | q_color | q_type | q_subcategory | q_causal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| q_recognition | — | — | — | — | — | — | — | — | — | — |
| q_location | — | 19.92 | — | — | — | — | — | — | — | — |
| q_judge | — | 19.92 | 69.11 | — | — | — | — | — | — | — |
| q_commonsense | — | 19.9 | 69.06 | 65.44 | — | — | — | — | — | — |
| q_count | — | 19.92 | 69 | 65.44 | 37.33 | — | — | — | — | — |
| q_action | — | 19.92 | 68.64 | 65.49 | 37.27 | 50.01 | — | — | — | — |
| q_color | — | 19.92 | 68.62 | 65.49 | 37.27 | 49.82 | 44.76 | — | — | — |
| q_type | — | 19.92 | 68.49 | 65.49 | 37.27 | 49.76 | 44.76 | 18.97 | — | — |
| q_subcategory | — | 19.92 | 68.63 | 66.05 | 37.27 | 49.68 | 44.76 | 18.97 | 40.66 | — |
| q_causal | — | 19.92 | 68.67 | 65.49 | 37.27 | 49.38 | 44.76 | 18.97 | 40.64 | 4.88 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| q_location | 0 |
| q_judge | -0.44 |
| q_commonsense | 0.05 |
| q_count | -0.06 |
| q_action | -0.63 |
| q_color | 0 |
| q_type | 0 |
| q_subcategory | -0.02 |

| Supplementary six-type AP |
| --- |
| 35.15666667 |

### A-VQA-COMP-G2

#### test / all

| Stage / evaluated task | q_recognition | q_location | q_judge | q_commonsense | q_count | q_action | q_color | q_type | q_subcategory | q_causal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| q_recognition | 30.36 | — | — | — | — | — | — | — | — | — |
| q_location | 30.33 | 23.62 | — | — | — | — | — | — | — | — |
| q_judge | 30.33 | 23.62 | 68.53 | — | — | — | — | — | — | — |
| q_commonsense | 30.27 | 23.62 | 68.51 | 68.1 | — | — | — | — | — | — |
| q_count | 30.25 | 23.62 | 68.47 | 68.15 | 38.42 | — | — | — | — | — |
| q_action | 29.33 | 23.62 | 68.22 | 68.13 | 38.39 | 51.15 | — | — | — | — |
| q_color | 29.31 | 23.62 | 68.17 | 68.22 | 38.39 | 51.37 | 47.78 | — | — | — |
| q_type | 29.07 | 23.62 | 68.02 | 68.13 | 38.39 | 51.28 | 47.78 | 24.79 | — | — |
| q_subcategory | 28.29 | 23.62 | 68 | 67.55 | 38.39 | 51.44 | 47.78 | 24.79 | 44.46 | — |
| q_causal | 28.45 | 23.62 | 67.99 | 67.67 | 38.39 | 51.38 | 47.78 | 24.79 | 44.45 | 7.3 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| q_recognition | -1.91 |
| q_location | 0 |
| q_judge | -0.54 |
| q_commonsense | -0.43 |
| q_count | -0.03 |
| q_action | 0.23 |
| q_color | 0 |
| q_type | 0 |
| q_subcategory | -0.01 |

#### test / novel

| Stage / evaluated task | q_recognition | q_location | q_judge | q_commonsense | q_count | q_action | q_color | q_type | q_subcategory | q_causal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| q_recognition | — | — | — | — | — | — | — | — | — | — |
| q_location | — | 17.73 | — | — | — | — | — | — | — | — |
| q_judge | — | 17.73 | 68.71 | — | — | — | — | — | — | — |
| q_commonsense | — | 17.73 | 68.57 | 65.67 | — | — | — | — | — | — |
| q_count | — | 17.73 | 68.48 | 66.01 | 35.98 | — | — | — | — | — |
| q_action | — | 17.73 | 68.39 | 65.67 | 35.98 | 48.34 | — | — | — | — |
| q_color | — | 17.73 | 68.29 | 66.24 | 35.98 | 47.68 | 50.27 | — | — | — |
| q_type | — | 17.73 | 67.97 | 66.24 | 35.98 | 46.89 | 50.27 | 18.44 | — | — |
| q_subcategory | — | 17.73 | 68.03 | 65.67 | 35.98 | 49.07 | 50.27 | 18.44 | 40.63 | — |
| q_causal | — | 17.73 | 68.08 | 65.67 | 35.98 | 48.81 | 50.27 | 18.44 | 40 | 0 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| q_location | 0 |
| q_judge | -0.63 |
| q_commonsense | 0 |
| q_count | 0 |
| q_action | 0.47 |
| q_color | 0 |
| q_type | 0 |
| q_subcategory | -0.63 |

| Supplementary six-type AP |
| --- |
| 35.205 |

#### test / seen

| Stage / evaluated task | q_recognition | q_location | q_judge | q_commonsense | q_count | q_action | q_color | q_type | q_subcategory | q_causal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| q_recognition | — | — | — | — | — | — | — | — | — | — |
| q_location | — | 24.61 | — | — | — | — | — | — | — | — |
| q_judge | — | 24.61 | 68.5 | — | — | — | — | — | — | — |
| q_commonsense | — | 24.61 | 68.5 | 68.57 | — | — | — | — | — | — |
| q_count | — | 24.61 | 68.47 | 68.57 | 38.9 | — | — | — | — | — |
| q_action | — | 24.61 | 68.2 | 68.6 | 38.86 | 51.5 | — | — | — | — |
| q_color | — | 24.61 | 68.15 | 68.6 | 38.86 | 51.83 | 47.45 | — | — | — |
| q_type | — | 24.61 | 68.03 | 68.49 | 38.86 | 51.83 | 47.45 | 25.84 | — | — |
| q_subcategory | — | 24.61 | 67.99 | 67.92 | 38.86 | 51.74 | 47.45 | 25.84 | 45.04 | — |
| q_causal | — | 24.61 | 67.97 | 68.06 | 38.86 | 51.7 | 47.45 | 25.84 | 45.14 | 8.44 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| q_location | 0 |
| q_judge | -0.53 |
| q_commonsense | -0.51 |
| q_count | -0.04 |
| q_action | 0.2 |
| q_color | 0 |
| q_type | 0 |
| q_subcategory | 0.1 |

| Supplementary six-type AP |
| --- |
| 38.93333333 |

### A-VQA-COMP-G3

#### test / all

| Stage / evaluated task | q_recognition | q_location | q_judge | q_commonsense | q_count | q_action | q_color | q_type | q_subcategory | q_causal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| q_recognition | 30.36 | — | — | — | — | — | — | — | — | — |
| q_location | 30.34 | 21.46 | — | — | — | — | — | — | — | — |
| q_judge | 30.33 | 21.62 | 67.88 | — | — | — | — | — | — | — |
| q_commonsense | 30.3 | 21.6 | 67.83 | 66.41 | — | — | — | — | — | — |
| q_count | 30.25 | 21.77 | 67.77 | 66.41 | 36.79 | — | — | — | — | — |
| q_action | 29.07 | 21.6 | 67.43 | 66.53 | 36.79 | 51.22 | — | — | — | — |
| q_color | 29.02 | 21.6 | 67.37 | 66.44 | 36.79 | 51.09 | 46.38 | — | — | — |
| q_type | 28.78 | 21.46 | 67.3 | 66.44 | 36.78 | 51.2 | 46.38 | 23.55 | — | — |
| q_subcategory | 28.14 | 21.46 | 67.31 | 66.35 | 36.71 | 50.91 | 46.38 | 23.55 | 44.28 | — |
| q_causal | 28.21 | 21.46 | 67.28 | 66.2 | 36.74 | 51.29 | 46.38 | 23.55 | 44.34 | 6.6 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| q_recognition | -2.15 |
| q_location | 0 |
| q_judge | -0.6 |
| q_commonsense | -0.21 |
| q_count | -0.05 |
| q_action | 0.07 |
| q_color | 0 |
| q_type | 0 |
| q_subcategory | 0.06 |

#### test / novel

| Stage / evaluated task | q_recognition | q_location | q_judge | q_commonsense | q_count | q_action | q_color | q_type | q_subcategory | q_causal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| q_recognition | — | — | — | — | — | — | — | — | — | — |
| q_location | — | 20 | — | — | — | — | — | — | — | — |
| q_judge | — | 20 | 68.71 | — | — | — | — | — | — | — |
| q_commonsense | — | 20 | 68.59 | 62.9 | — | — | — | — | — | — |
| q_count | — | 20 | 68.53 | 62.9 | 39.1 | — | — | — | — | — |
| q_action | — | 20 | 68.13 | 62.9 | 39.1 | 51.4 | — | — | — | — |
| q_color | — | 20 | 68.03 | 62.9 | 39.1 | 51.4 | 44.92 | — | — | — |
| q_type | — | 20 | 68.14 | 62.9 | 39.05 | 51.4 | 44.92 | 20.08 | — | — |
| q_subcategory | — | 20 | 67.97 | 63.19 | 38.93 | 50.13 | 44.92 | 20.08 | 44 | — |
| q_causal | — | 20 | 67.9 | 62.77 | 39.05 | 51.4 | 44.92 | 20.08 | 44.04 | 5 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| q_location | 0 |
| q_judge | -0.81 |
| q_commonsense | -0.13 |
| q_count | -0.05 |
| q_action | 0 |
| q_color | 0 |
| q_type | 0 |
| q_subcategory | 0.04 |

| Supplementary six-type AP |
| --- |
| 36.58166667 |

#### test / seen

| Stage / evaluated task | q_recognition | q_location | q_judge | q_commonsense | q_count | q_action | q_color | q_type | q_subcategory | q_causal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| q_recognition | — | — | — | — | — | — | — | — | — | — |
| q_location | — | 21.83 | — | — | — | — | — | — | — | — |
| q_judge | — | 22.03 | 67.65 | — | — | — | — | — | — | — |
| q_commonsense | — | 22.01 | 67.62 | 67.38 | — | — | — | — | — | — |
| q_count | — | 22.22 | 67.56 | 67.38 | 36.14 | — | — | — | — | — |
| q_action | — | 22.01 | 67.23 | 67.53 | 36.14 | 51.19 | — | — | — | — |
| q_color | — | 22.01 | 67.18 | 67.41 | 36.14 | 51.05 | 46.72 | — | — | — |
| q_type | — | 21.83 | 67.07 | 67.41 | 36.14 | 51.17 | 46.72 | 24.55 | — | — |
| q_subcategory | — | 21.83 | 67.13 | 67.23 | 36.09 | 51.01 | 46.72 | 24.55 | 44.35 | — |
| q_causal | — | 21.83 | 67.1 | 67.15 | 36.09 | 51.28 | 46.72 | 24.55 | 44.42 | 7.13 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| q_location | 0 |
| q_judge | -0.55 |
| q_commonsense | -0.23 |
| q_count | -0.05 |
| q_action | 0.09 |
| q_color | 0 |
| q_type | 0 |
| q_subcategory | 0.07 |

| Supplementary six-type AP |
| --- |
| 37.48166667 |

### A-VQA-COMP-G4

#### test / all

| Stage / evaluated task | q_recognition | q_location | q_judge | q_commonsense | q_count | q_action | q_color | q_type | q_subcategory | q_causal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| q_recognition | 30.36 | — | — | — | — | — | — | — | — | — |
| q_location | 30.33 | 21.46 | — | — | — | — | — | — | — | — |
| q_judge | 30.35 | 21.6 | 68.44 | — | — | — | — | — | — | — |
| q_commonsense | 30.34 | 21.44 | 68.4 | 69.31 | — | — | — | — | — | — |
| q_count | 30.33 | 21.6 | 68.42 | 69.31 | 37.46 | — | — | — | — | — |
| q_action | 29.05 | 21.6 | 68.41 | 69.34 | 37.46 | 52.55 | — | — | — | — |
| q_color | 29.19 | 21.44 | 68.35 | 69.34 | 37.42 | 52.86 | 47.97 | — | — | — |
| q_type | 28.78 | 21.44 | 68.28 | 69.25 | 37.42 | 52.65 | 47.97 | 25.5 | — | — |
| q_subcategory | 28.14 | 21.44 | 68.16 | 69.12 | 37.34 | 53.06 | 47.97 | 25.5 | 44.82 | — |
| q_causal | 28.21 | 21.44 | 68.12 | 69.05 | 37.38 | 53.03 | 47.97 | 25.5 | 44.98 | 6.95 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| q_recognition | -2.15 |
| q_location | -0.02 |
| q_judge | -0.32 |
| q_commonsense | -0.26 |
| q_count | -0.08 |
| q_action | 0.48 |
| q_color | 0 |
| q_type | 0 |
| q_subcategory | 0.16 |

#### test / novel

| Stage / evaluated task | q_recognition | q_location | q_judge | q_commonsense | q_count | q_action | q_color | q_type | q_subcategory | q_causal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| q_recognition | — | — | — | — | — | — | — | — | — | — |
| q_location | — | 17.88 | — | — | — | — | — | — | — | — |
| q_judge | — | 17.88 | 69.87 | — | — | — | — | — | — | — |
| q_commonsense | — | 17.88 | 69.87 | 66.69 | — | — | — | — | — | — |
| q_count | — | 17.88 | 69.97 | 66.69 | 36.31 | — | — | — | — | — |
| q_action | — | 17.88 | 69.91 | 66.69 | 36.31 | 54.11 | — | — | — | — |
| q_color | — | 17.88 | 69.97 | 66.69 | 36.31 | 54.59 | 46.54 | — | — | — |
| q_type | — | 17.88 | 69.87 | 66.69 | 36.31 | 54.11 | 46.54 | 20.86 | — | — |
| q_subcategory | — | 17.88 | 69.54 | 67.35 | 36.01 | 54.59 | 46.54 | 20.86 | 42.56 | — |
| q_causal | — | 17.88 | 69.53 | 67.35 | 36.01 | 54.11 | 46.54 | 20.86 | 43.29 | 5.77 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| q_location | 0 |
| q_judge | -0.34 |
| q_commonsense | 0.66 |
| q_count | -0.3 |
| q_action | 0 |
| q_color | 0 |
| q_type | 0 |
| q_subcategory | 0.73 |

| Supplementary six-type AP |
| --- |
| 36.44833333 |

#### test / seen

| Stage / evaluated task | q_recognition | q_location | q_judge | q_commonsense | q_count | q_action | q_color | q_type | q_subcategory | q_causal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| q_recognition | — | — | — | — | — | — | — | — | — | — |
| q_location | — | 22.19 | — | — | — | — | — | — | — | — |
| q_judge | — | 22.37 | 68.21 | — | — | — | — | — | — | — |
| q_commonsense | — | 22.17 | 68.17 | 69.73 | — | — | — | — | — | — |
| q_count | — | 22.37 | 68.17 | 69.73 | 37.62 | — | — | — | — | — |
| q_action | — | 22.37 | 68.17 | 69.76 | 37.62 | 52.27 | — | — | — | — |
| q_color | — | 22.17 | 68.09 | 69.76 | 37.58 | 52.55 | 48.24 | — | — | — |
| q_type | — | 22.17 | 68.02 | 69.65 | 37.58 | 52.39 | 48.24 | 26.38 | — | — |
| q_subcategory | — | 22.17 | 67.94 | 69.4 | 37.54 | 52.78 | 48.24 | 26.38 | 45.27 | — |
| q_causal | — | 22.17 | 67.9 | 69.33 | 37.58 | 52.83 | 48.24 | 26.38 | 45.31 | 7.13 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| q_location | -0.02 |
| q_judge | -0.31 |
| q_commonsense | -0.4 |
| q_count | -0.04 |
| q_action | 0.56 |
| q_color | 0 |
| q_type | 0 |
| q_subcategory | 0.04 |

| Supplementary six-type AP |
| --- |
| 38.75166667 |

### A-VQA-COMP-G5

#### test / all

| Stage / evaluated task | q_recognition | q_location | q_judge | q_commonsense | q_count | q_action | q_color | q_type | q_subcategory | q_causal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| q_recognition | 30.36 | — | — | — | — | — | — | — | — | — |
| q_location | 30.36 | 22.16 | — | — | — | — | — | — | — | — |
| q_judge | 30.36 | 22.31 | 67.89 | — | — | — | — | — | — | — |
| q_commonsense | 30.31 | 22.14 | 67.88 | 66.92 | — | — | — | — | — | — |
| q_count | 30.3 | 22.31 | 67.9 | 67.01 | 36.96 | — | — | — | — | — |
| q_action | 29.26 | 22.31 | 67.9 | 66.89 | 36.96 | 50.65 | — | — | — | — |
| q_color | 29.17 | 22.31 | 67.84 | 66.98 | 36.96 | 50.78 | 47.11 | — | — | — |
| q_type | 28.96 | 22.14 | 67.83 | 66.89 | 36.96 | 50.76 | 47.11 | 24.58 | — | — |
| q_subcategory | 28.2 | 22.14 | 67.79 | 66.81 | 36.92 | 50.53 | 47.11 | 24.58 | 43.49 | — |
| q_causal | 28.37 | 22.14 | 67.68 | 66.81 | 36.92 | 50.7 | 47.11 | 24.58 | 43.35 | 5.85 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| q_recognition | -1.99 |
| q_location | -0.02 |
| q_judge | -0.21 |
| q_commonsense | -0.11 |
| q_count | -0.04 |
| q_action | 0.05 |
| q_color | 0 |
| q_type | 0 |
| q_subcategory | -0.14 |

#### test / novel

| Stage / evaluated task | q_recognition | q_location | q_judge | q_commonsense | q_count | q_action | q_color | q_type | q_subcategory | q_causal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| q_recognition | — | — | — | — | — | — | — | — | — | — |
| q_location | — | 27.65 | — | — | — | — | — | — | — | — |
| q_judge | — | 28.71 | 69.13 | — | — | — | — | — | — | — |
| q_commonsense | — | 27.53 | 69.11 | 71.25 | — | — | — | — | — | — |
| q_count | — | 28.71 | 69.15 | 70.56 | 35.57 | — | — | — | — | — |
| q_action | — | 28.71 | 69.27 | 71.04 | 35.57 | 48.41 | — | — | — | — |
| q_color | — | 28.71 | 69.23 | 71.04 | 35.57 | 47.99 | 46.66 | — | — | — |
| q_type | — | 28.71 | 69.33 | 71.04 | 35.57 | 48.23 | 46.66 | 20.25 | — | — |
| q_subcategory | — | 28.71 | 69.02 | 70.56 | 35.57 | 47.38 | 46.66 | 20.25 | 42.31 | — |
| q_causal | — | 28.71 | 69.32 | 70.56 | 35.57 | 47.99 | 46.66 | 20.25 | 42.52 | 0 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| q_location | 1.06 |
| q_judge | 0.19 |
| q_commonsense | -0.69 |
| q_count | 0 |
| q_action | -0.42 |
| q_color | 0 |
| q_type | 0 |
| q_subcategory | 0.21 |

| Supplementary six-type AP |
| --- |
| 36.95 |

#### test / seen

| Stage / evaluated task | q_recognition | q_location | q_judge | q_commonsense | q_count | q_action | q_color | q_type | q_subcategory | q_causal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| q_recognition | — | — | — | — | — | — | — | — | — | — |
| q_location | — | 21.27 | — | — | — | — | — | — | — | — |
| q_judge | — | 21.27 | 67.69 | — | — | — | — | — | — | — |
| q_commonsense | — | 21.27 | 67.68 | 66.27 | — | — | — | — | — | — |
| q_count | — | 21.27 | 67.69 | 66.48 | 37.18 | — | — | — | — | — |
| q_action | — | 21.27 | 67.67 | 66.27 | 37.18 | 50.95 | — | — | — | — |
| q_color | — | 21.27 | 67.62 | 66.37 | 37.18 | 51.16 | 47.19 | — | — | — |
| q_type | — | 21.08 | 67.59 | 66.26 | 37.18 | 51.11 | 47.19 | 25.32 | — | — |
| q_subcategory | — | 21.08 | 67.59 | 66.25 | 37.14 | 50.96 | 47.19 | 25.32 | 43.62 | — |
| q_causal | — | 21.08 | 67.41 | 66.25 | 37.14 | 51.07 | 47.19 | 25.32 | 43.44 | 6.5 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| q_location | -0.19 |
| q_judge | -0.28 |
| q_commonsense | -0.02 |
| q_count | -0.04 |
| q_action | 0.12 |
| q_color | 0 |
| q_type | 0 |
| q_subcategory | -0.18 |

| Supplementary six-type AP |
| --- |
| 37.54 |

### A-NQA-STD

#### test / all

| Stage / evaluated task | CW | TN | TC | DL | DB | DC | DO | CH |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CW | 10.78188658 | — | — | — | — | — | — | — |
| TN | 10.66647097 | 6.727465184 | — | — | — | — | — | — |
| TC | 10.70234871 | 6.676287937 | 12.9004106 | — | — | — | — | — |
| DL | 10.69108313 | 6.655214744 | 12.43421624 | 8.029044936 | — | — | — | — |
| DB | 10.69108313 | 6.701743766 | 12.47883487 | 8.073258139 | 46.13924892 | — | — | — |
| DC | 10.69108313 | 6.697527085 | 12.42698261 | 8.208689213 | 45.96830875 | 59.31573242 | — | — |
| DO | 10.67042323 | 6.636694658 | 10.6519984 | 8.208689213 | 46.13924892 | 59.36304847 | 10.18674422 | — |
| CH | 10.67502664 | 6.627856244 | 9.311642989 | 8.208689213 | 46.13924892 | 59.34997899 | 10.20431514 | 9.180017134 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| CW | -0.1068599391 |
| TN | -0.09960894048 |
| TC | -3.58876761 |
| DL | 0.1796442773 |
| DB | 0 |
| DC | 0.03424657534 |
| DO | 0.01757091974 |

### A-NQA-COMP-G0

#### test / all

| Stage / evaluated task | CW | TN | TC | DL | DB | DC | DO | CH |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CW | 10.23210844 | — | — | — | — | — | — | — |
| TN | 10.1613896 | 6.861850567 | — | — | — | — | — | — |
| TC | 10.17185906 | 7.284173498 | 12.74911035 | — | — | — | — | — |
| DL | 10.16952046 | 7.239998783 | 12.44922552 | 0.8844588452 | — | — | — | — |
| DB | 10.17096958 | 7.231569456 | 12.54882648 | 0.8928414262 | 46.79556485 | — | — | — |
| DC | 10.17435232 | 7.278724417 | 12.47931982 | 0.7617278809 | 46.79556485 | 0.9448039962 | — | — |
| DO | 10.16663115 | 7.200010112 | 11.95743177 | 0.7253873242 | 47.128304 | 0.8949907957 | 6.736656108 | — |
| CH | 10.16480925 | 7.098669566 | 11.72138172 | 0.7253873242 | 47.05199916 | 0.8949907957 | 6.843290098 | 7.725747402 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| CW | -0.06729918985 |
| TN | 0.236818999 |
| TC | -1.027728624 |
| DL | -0.159071521 |
| DB | 0.2564343122 |
| DC | -0.0498132005 |
| DO | 0.1066339898 |

#### test / novel

| Stage / evaluated task | CW | TN | TC | DL | DB | DC | DO | CH |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CW | — | — | — | — | — | — | — | — |
| TN | — | 5.958465003 | — | — | — | — | — | — |
| TC | — | 6.186739814 | 12.69121322 | — | — | — | — | — |
| DL | — | 6.03380793 | 11.90846514 | 0.7459221983 | — | — | — | — |
| DB | — | 5.958465003 | 11.75848742 | 0.7459221983 | 38.00350371 | — | — | — |
| DC | — | 6.20411882 | 12.06653398 | 0.7459221983 | 38.00350371 | 0.9884704416 | — | — |
| DO | — | 5.958465003 | 11.92250827 | 0.7459221983 | 39.22436942 | 0.9884704416 | 5.733868051 | — |
| CH | — | 5.958465003 | 11.58196621 | 0.7459221983 | 39.22436942 | 0.9884704416 | 5.294384234 | 7.85531818 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| TN | 0 |
| TC | -1.109247006 |
| DL | 0 |
| DB | 1.220865705 |
| DC | 0 |
| DO | -0.4394838169 |

#### test / seen

| Stage / evaluated task | CW | TN | TC | DL | DB | DC | DO | CH |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CW | — | — | — | — | — | — | — | — |
| TN | — | 6.95 | — | — | — | — | — | — |
| TC | — | 7.39 | 12.76 | — | — | — | — | — |
| DL | — | 7.36 | 12.51 | 0.9 | — | — | — | — |
| DB | — | 7.36 | 12.63 | 0.91 | 47.85 | — | — | — |
| DC | — | 7.39 | 12.52 | 0.76 | 47.85 | 0.94 | — | — |
| DO | — | 7.32 | 11.96 | 0.72 | 48.08 | 0.88 | 6.84 | — |
| CH | — | 7.21 | 11.74 | 0.72 | 47.99 | 0.88 | 7 | 7.71 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| TN | 0.26 |
| TC | -1.02 |
| DL | -0.18 |
| DB | 0.14 |
| DC | -0.06 |
| DO | 0.16 |

### A-NQA-COMP-G1

#### test / all

| Stage / evaluated task | CW | TN | TC | DL | DB | DC | DO | CH |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CW | 10.23210844 | — | — | — | — | — | — | — |
| TN | 10.15353842 | 6.260311406 | — | — | — | — | — | — |
| TC | 10.17502345 | 6.536197796 | 12.59109602 | — | — | — | — | — |
| DL | 10.17929429 | 6.330246865 | 12.13719977 | 0.4518448561 | — | — | — | — |
| DB | 10.17951981 | 6.398148379 | 12.15033898 | 0.463370905 | 45.99394681 | — | — | — |
| DC | 10.17879967 | 6.332814854 | 12.18322409 | 0.4172667095 | 45.99394681 | 0.5920257435 | — | — |
| DO | 10.15995337 | 6.258631803 | 10.12965854 | 0.4182249536 | 46.01271029 | 0.5920257435 | 2.531179459 | — |
| CH | 10.16369385 | 6.27173544 | 9.778337294 | 0.4182249536 | 46.01123002 | 0.5920257435 | 3.506233081 | 7.393837304 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| CW | -0.06841458243 |
| TN | 0.01142403331 |
| TC | -2.812758722 |
| DL | -0.03361990255 |
| DB | 0.0172832166 |
| DC | 0 |
| DO | 0.9750536223 |

#### test / novel

| Stage / evaluated task | CW | TN | TC | DL | DB | DC | DO | CH |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CW | — | — | — | — | — | — | — | — |
| TN | — | 7.737630989 | — | — | — | — | — | — |
| TC | — | 8.312428703 | 12.35026402 | — | — | — | — | — |
| DL | — | 7.827503762 | 11.96285528 | 0.8898804647 | — | — | — | — |
| DB | — | 8.315491821 | 11.62685136 | 0.8898804647 | 51.93378938 | — | — | — |
| DC | — | 7.858594588 | 11.73820906 | 0.8898804647 | 51.93378938 | 0.5005209356 | — | — |
| DO | — | 7.714760389 | 10.48510242 | 0.8898804647 | 51.93378938 | 0.5005209356 | 2.05223972 | — |
| CH | — | 7.818940444 | 10.71023231 | 0.8898804647 | 51.93378938 | 0.5005209356 | 4.084374366 | 4.973437347 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| TN | 0.08130945466 |
| TC | -1.640031713 |
| DL | 0 |
| DB | 0 |
| DC | 0 |
| DO | 2.032134646 |

#### test / seen

| Stage / evaluated task | CW | TN | TC | DL | DB | DC | DO | CH |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CW | — | — | — | — | — | — | — | — |
| TN | — | 5.99 | — | — | — | — | — | — |
| TC | — | 6.22 | 12.64 | — | — | — | — | — |
| DL | — | 6.06 | 12.17 | 0.37 | — | — | — | — |
| DB | — | 6.05 | 12.25 | 0.38 | 44.85 | — | — | — |
| DC | — | 6.06 | 12.27 | 0.33 | 44.85 | 0.61 | — | — |
| DO | — | 6 | 10.06 | 0.33 | 44.87 | 0.61 | 2.63 | — |
| CH | — | 5.99 | 9.6 | 0.33 | 44.87 | 0.61 | 3.39 | 7.81 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| TN | 0 |
| TC | -3.04 |
| DL | -0.04 |
| DB | 0.02 |
| DC | 0 |
| DO | 0.76 |

### A-NQA-COMP-G2

#### test / all

| Stage / evaluated task | CW | TN | TC | DL | DB | DC | DO | CH |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CW | 10.23210844 | — | — | — | — | — | — | — |
| TN | 10.17832584 | 7.213719476 | — | — | — | — | — | — |
| TC | 10.17184899 | 7.372175363 | 13.12395373 | — | — | — | — | — |
| DL | 10.16670996 | 7.346256624 | 12.68987136 | 0.6882139314 | — | — | — | — |
| DB | 10.16756284 | 7.352151298 | 12.68616937 | 0.6882139314 | 47.47227917 | — | — | — |
| DC | 10.16156032 | 7.345216519 | 12.55250521 | 0.6904200892 | 47.47227917 | 0.9070615931 | — | — |
| DO | 10.15645395 | 7.245290158 | 11.57485409 | 0.6904200892 | 47.47227917 | 0.8410655885 | 7.351869138 | — |
| CH | 10.15965148 | 7.309475853 | 10.69065978 | 0.6448225332 | 47.49472586 | 0.8467733511 | 7.514465589 | 8.413097415 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| CW | -0.07245695992 |
| TN | 0.09575637679 |
| TC | -2.433293941 |
| DL | -0.04339139818 |
| DB | 0.02244668911 |
| DC | -0.06028824201 |
| DO | 0.1625964512 |

#### test / novel

| Stage / evaluated task | CW | TN | TC | DL | DB | DC | DO | CH |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CW | — | — | — | — | — | — | — | — |
| TN | — | 6.695205344 | — | — | — | — | — | — |
| TC | — | 6.881781173 | 9.655872398 | — | — | — | — | — |
| DL | — | 6.691955349 | 8.116959577 | 0.4207978133 | — | — | — | — |
| DB | — | 6.695205344 | 8.586318746 | 0.4207978133 | 39.29551415 | — | — | — |
| DC | — | 6.976982186 | 8.586318746 | 0.4207978133 | 39.29551415 | 0.853423469 | — | — |
| DO | — | 6.695205344 | 7.462176402 | 0.4207978133 | 39.29551415 | 0.853423469 | 4.288622907 | — |
| CH | — | 6.695205344 | 5.766735455 | 0.4207978133 | 39.29551415 | 0.853423469 | 5.458396865 | 6.004000664 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| TN | 0 |
| TC | -3.889136943 |
| DL | 0 |
| DB | 0 |
| DC | 0 |
| DO | 1.169773958 |

#### test / seen

| Stage / evaluated task | CW | TN | TC | DL | DB | DC | DO | CH |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CW | — | — | — | — | — | — | — | — |
| TN | — | 7.24 | — | — | — | — | — | — |
| TC | — | 7.4 | 13.31 | — | — | — | — | — |
| DL | — | 7.38 | 12.94 | 0.71 | — | — | — | — |
| DB | — | 7.39 | 12.91 | 0.71 | 48.08 | — | — | — |
| DC | — | 7.36 | 12.77 | 0.71 | 48.08 | 0.91 | — | — |
| DO | — | 7.27 | 11.8 | 0.71 | 48.08 | 0.84 | 7.55 | — |
| CH | — | 7.34 | 10.96 | 0.66 | 48.1 | 0.85 | 7.65 | 8.6 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| TN | 0.1 |
| TC | -2.35 |
| DL | -0.05 |
| DB | 0.02 |
| DC | -0.06 |
| DO | 0.1 |

### A-NQA-COMP-G3

#### test / all

| Stage / evaluated task | CW | TN | TC | DL | DB | DC | DO | CH |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CW | 10.23210844 | — | — | — | — | — | — | — |
| TN | 10.14514947 | 3.642723249 | — | — | — | — | — | — |
| TC | 10.13601446 | 3.661059029 | 6.848360514 | — | — | — | — | — |
| DL | 10.13391331 | 3.653158129 | 6.65487751 | 0.3722420863 | — | — | — | — |
| DB | 10.13395161 | 3.645447619 | 6.517669477 | 0.3722365664 | 0.5782879029 | — | — | — |
| DC | 10.13705357 | 3.654802806 | 6.528799858 | 0.3744427242 | 0.5782879029 | 0.5014431437 | — | — |
| DO | 10.13309568 | 3.598719309 | 5.399506093 | 0.3744427242 | 0.5514627238 | 0.5014431437 | 1.141043972 | — |
| CH | 10.13184026 | 3.623547191 | 3.822373298 | 0.3744427242 | 0.7400329023 | 0.5974830255 | 1.940004235 | 4.320837978 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| CW | -0.1002681743 |
| TN | -0.0191760587 |
| TC | -3.025987216 |
| DL | 0.002200637891 |
| DB | 0.1617449994 |
| DC | 0.09603988181 |
| DO | 0.7989602627 |

#### test / novel

| Stage / evaluated task | CW | TN | TC | DL | DB | DC | DO | CH |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CW | — | — | — | — | — | — | — | — |
| TN | — | 3.376239718 | — | — | — | — | — | — |
| TC | — | 3.278967663 | 8.550461296 | — | — | — | — | — |
| DL | — | 3.276305972 | 8.391851711 | 0.3834472249 | — | — | — | — |
| DB | — | 3.238315278 | 8.203865683 | 0.3834472249 | 1.198465233 | — | — | — |
| DC | — | 3.257706397 | 8.251644468 | 0.3834472249 | 1.198465233 | 0.6058790971 | — | — |
| DO | — | 3.271460049 | 5.540765053 | 0.3834472249 | 1.198465233 | 0.6058790971 | 1.073609741 | — |
| CH | — | 3.279498159 | 3.679023093 | 0.3834472249 | 1.198465233 | 0.886315552 | 2.401504947 | 4.13920376 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| TN | -0.09674155836 |
| TC | -4.871438202 |
| DL | 0 |
| DB | 0 |
| DC | 0.2804364549 |
| DO | 1.327895207 |

#### test / seen

| Stage / evaluated task | CW | TN | TC | DL | DB | DC | DO | CH |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CW | — | — | — | — | — | — | — | — |
| TN | — | 3.83 | — | — | — | — | — | — |
| TC | — | 3.93 | 5.86 | — | — | — | — | — |
| DL | — | 3.91 | 5.65 | 0.37 | — | — | — | — |
| DB | — | 3.93 | 5.54 | 0.37 | 0.22 | — | — | — |
| DC | — | 3.93 | 5.53 | 0.37 | 0.22 | 0.45 | — | — |
| DO | — | 3.83 | 5.32 | 0.37 | 0.18 | 0.45 | 1.18 | — |
| CH | — | 3.86 | 3.91 | 0.37 | 0.48 | 0.45 | 1.65 | 4.42 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| TN | 0.03 |
| TC | -1.95 |
| DL | 0 |
| DB | 0.26 |
| DC | 0 |
| DO | 0.47 |

### A-NQA-COMP-G4

#### test / all

| Stage / evaluated task | CW | TN | TC | DL | DB | DC | DO | CH |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CW | 10.23210844 | — | — | — | — | — | — | — |
| TN | 10.165168 | 5.701651794 | — | — | — | — | — | — |
| TC | 10.15945209 | 5.989508868 | 11.28334712 | — | — | — | — | — |
| DL | 10.17254141 | 5.987630085 | 10.86380066 | 0.3123023331 | — | — | — | — |
| DB | 10.16901193 | 5.988266239 | 10.83480899 | 0.3122999674 | 13.15475812 | — | — | — |
| DC | 10.16911451 | 5.970313871 | 10.87108683 | 0.3057228422 | 13.15475812 | 0.8894829251 | — | — |
| DO | 10.15560528 | 5.849083045 | 10.21969818 | 0.310148845 | 13.15475812 | 0.8894829251 | 2.790339022 | — |
| CH | 10.16189582 | 5.857966846 | 9.649755403 | 0.3073405333 | 13.15475812 | 0.8894829251 | 3.483556067 | 5.624226038 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| CW | -0.07021261563 |
| TN | 0.1563150525 |
| TC | -1.633591715 |
| DL | -0.004961799747 |
| DB | 0 |
| DC | 0 |
| DO | 0.6932170455 |

#### test / novel

| Stage / evaluated task | CW | TN | TC | DL | DB | DC | DO | CH |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CW | — | — | — | — | — | — | — | — |
| TN | — | 5.673481201 | — | — | — | — | — | — |
| TC | — | 6.278410605 | 11.10430315 | — | — | — | — | — |
| DL | — | 6.308312816 | 10.56899656 | 0.2702937062 | — | — | — | — |
| DB | — | 6.308312816 | 10.49102068 | 0.2702862535 | 10.22805108 | — | — | — |
| DC | — | 6.232458115 | 10.63277588 | 0.2762434975 | 10.22805108 | 0.8622658799 | — | — |
| DO | — | 5.918825507 | 10.30344121 | 0.2762434975 | 10.22805108 | 0.8622658799 | 3.212997925 | — |
| CH | — | 5.92061757 | 9.226510774 | 0.2762434975 | 10.22805108 | 0.8622658799 | 3.675068741 | 6.697826577 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| TN | 0.2471363686 |
| TC | -1.877792374 |
| DL | 0.00594979137 |
| DB | 0 |
| DC | 0 |
| DO | 0.4620708162 |

#### test / seen

| Stage / evaluated task | CW | TN | TC | DL | DB | DC | DO | CH |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CW | — | — | — | — | — | — | — | — |
| TN | — | 5.71 | — | — | — | — | — | — |
| TC | — | 5.87 | 11.37 | — | — | — | — | — |
| DL | — | 5.85 | 11.01 | 0.33 | — | — | — | — |
| DB | — | 5.85 | 11 | 0.33 | 14.39 | — | — | — |
| DC | — | 5.86 | 10.99 | 0.32 | 14.39 | 0.9 | — | — |
| DO | — | 5.82 | 10.18 | 0.33 | 14.39 | 0.9 | 2.62 | — |
| CH | — | 5.83 | 9.85 | 0.32 | 14.39 | 0.9 | 3.41 | 5.11 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| TN | 0.12 |
| TC | -1.52 |
| DL | -0.01 |
| DB | 0 |
| DC | 0 |
| DO | 0.79 |

### A-VQA-STD-NOEXP

#### test / all

| Stage / evaluated task | q_recognition | q_location | q_judge | q_commonsense | q_count | q_action | q_color | q_type | q_subcategory | q_causal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| q_recognition | 30.36 | — | — | — | — | — | — | — | — | — |
| q_location | 23.91 | 31.95 | — | — | — | — | — | — | — | — |
| q_judge | 1.59 | 1.52 | 69.72 | — | — | — | — | — | — | — |
| q_commonsense | 1.44 | 1.03 | 68.94 | 69.25 | — | — | — | — | — | — |
| q_count | 6.5 | 4.17 | 61.65 | 68.26 | 40.09 | — | — | — | — | — |
| q_action | 21.54 | 14.65 | 67.38 | 69.56 | 25.46 | 60.47 | — | — | — | — |
| q_color | 12.89 | 6.78 | 62.46 | 62.05 | 29.89 | 49.12 | 55.59 | — | — | — |
| q_type | 24.72 | 19.64 | 62.16 | 62.95 | 28.1 | 53.46 | 41.39 | 37.6 | — | — |
| q_subcategory | 25.55 | 28.04 | 67.04 | 68.55 | 31.17 | 54.87 | 43.17 | 32.58 | 52.45 | — |
| q_causal | 21.18 | 21.05 | 60.41 | 68.3 | 23.23 | 49.23 | 38.73 | 25.42 | 46.89 | 11.8 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| q_recognition | -9.18 |
| q_location | -10.9 |
| q_judge | -9.31 |
| q_commonsense | -0.95 |
| q_count | -16.86 |
| q_action | -11.24 |
| q_color | -16.86 |
| q_type | -12.18 |
| q_subcategory | -5.56 |

### A-VQA-COMP-G1-NOEXP

#### test / all

| Stage / evaluated task | q_recognition | q_location | q_judge | q_commonsense | q_count | q_action | q_color | q_type | q_subcategory | q_causal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| q_recognition | 30.36 | — | — | — | — | — | — | — | — | — |
| q_location | 24.99 | 29.51 | — | — | — | — | — | — | — | — |
| q_judge | 1.15 | 0.64 | 68.91 | — | — | — | — | — | — | — |
| q_commonsense | 1.45 | 0.79 | 68.49 | 70.6 | — | — | — | — | — | — |
| q_count | 6.65 | 3.03 | 62.96 | 68.06 | 39.15 | — | — | — | — | — |
| q_action | 20.57 | 10.9 | 67.42 | 68.99 | 29.63 | 58.24 | — | — | — | — |
| q_color | 13.77 | 6.96 | 65.14 | 67.66 | 26.88 | 47.9 | 53.38 | — | — | — |
| q_type | 24.64 | 18.97 | 60.61 | 60.75 | 23.89 | 51.76 | 42.27 | 35.87 | — | — |
| q_subcategory | 24.29 | 25.5 | 66.47 | 65.64 | 33.13 | 54.96 | 38.96 | 31.46 | 50.12 | — |
| q_causal | 22.23 | 21.95 | 61.01 | 68.35 | 27.29 | 49.47 | 39.78 | 24.05 | 46.36 | 11.4 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| q_recognition | -8.13 |
| q_location | -7.56 |
| q_judge | -7.9 |
| q_commonsense | -2.25 |
| q_count | -11.86 |
| q_action | -8.77 |
| q_color | -13.6 |
| q_type | -11.82 |
| q_subcategory | -3.76 |

#### test / novel

| Stage / evaluated task | q_recognition | q_location | q_judge | q_commonsense | q_count | q_action | q_color | q_type | q_subcategory | q_causal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| q_recognition | — | — | — | — | — | — | — | — | — | — |
| q_location | — | 26.62 | — | — | — | — | — | — | — | — |
| q_judge | — | 0.43 | 67.06 | — | — | — | — | — | — | — |
| q_commonsense | — | 0.71 | 67.47 | 70.18 | — | — | — | — | — | — |
| q_count | — | 2.1 | 63.55 | 65.99 | 38.25 | — | — | — | — | — |
| q_action | — | 10.62 | 65.6 | 67.12 | 29.6 | 55.32 | — | — | — | — |
| q_color | — | 4.1 | 63.55 | 64.42 | 25.61 | 47.15 | 52.06 | — | — | — |
| q_type | — | 17.38 | 59.54 | 57.99 | 22.53 | 51.14 | 37.91 | 35.43 | — | — |
| q_subcategory | — | 24.48 | 65.08 | 64.81 | 35.08 | 54.52 | 35.56 | 30.08 | 46.24 | — |
| q_causal | — | 19.29 | 62.8 | 68.17 | 29.25 | 51.13 | 37.01 | 25.21 | 44.73 | 12.47 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| q_location | -7.33 |
| q_judge | -4.26 |
| q_commonsense | -2.01 |
| q_count | -9 |
| q_action | -4.19 |
| q_color | -15.05 |
| q_type | -10.22 |
| q_subcategory | -1.51 |

| Supplementary six-type AP |
| --- |
| 34.43666667 |

#### test / seen

| Stage / evaluated task | q_recognition | q_location | q_judge | q_commonsense | q_count | q_action | q_color | q_type | q_subcategory | q_causal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| q_recognition | — | — | — | — | — | — | — | — | — | — |
| q_location | — | 31.02 | — | — | — | — | — | — | — | — |
| q_judge | — | 0.75 | 69.96 | — | — | — | — | — | — | — |
| q_commonsense | — | 0.82 | 69.06 | 70.83 | — | — | — | — | — | — |
| q_count | — | 3.52 | 62.62 | 69.2 | 39.65 | — | — | — | — | — |
| q_action | — | 11.05 | 68.44 | 70.02 | 29.64 | 61.22 | — | — | — | — |
| q_color | — | 8.45 | 66.03 | 69.44 | 27.58 | 48.66 | 54.2 | — | — | — |
| q_type | — | 19.8 | 61.21 | 62.25 | 24.64 | 52.4 | 45.01 | 36.08 | — | — |
| q_subcategory | — | 26.03 | 67.26 | 66.09 | 32.05 | 55.4 | 41.1 | 32.14 | 52.71 | — |
| q_causal | — | 23.34 | 59.99 | 68.45 | 26.2 | 47.79 | 41.52 | 23.48 | 47.44 | 10.73 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| q_location | -7.68 |
| q_judge | -9.97 |
| q_commonsense | -2.38 |
| q_count | -13.45 |
| q_action | -13.43 |
| q_color | -12.68 |
| q_type | -12.6 |
| q_subcategory | -5.27 |

| Supplementary six-type AP |
| --- |
| 34.96166667 |

### A-NQA-STD-NOEXP

#### test / all

| Stage / evaluated task | CW | TN | TC | DL | DB | DC | DO | CH |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CW | 10.78188658 | — | — | — | — | — | — | — |
| TN | 8.665563584 | 8.700057986 | — | — | — | — | — | — |
| TC | 9.449844156 | 9.351008547 | 21.0403 | — | — | — | — | — |
| DL | 8.30635314 | 8.456958578 | 17.69163802 | 25.9462467 | — | — | — | — |
| DB | 10.51102223 | 7.926260968 | 11.33145108 | 8.231573786 | 67.41487641 | — | — | — |
| DC | 8.590627549 | 7.932086482 | 17.5451932 | 22.66431575 | 63.79225554 | 91.58889459 | — | — |
| DO | 8.874645248 | 8.473157967 | 20.73873168 | 22.92567272 | 43.33374868 | 90.59971919 | 40.61141126 | — |
| CH | 9.815997376 | 8.563475029 | 17.04523067 | 9.013088932 | 25.75128246 | 86.24136757 | 27.78016997 | 13.51667304 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| CW | -0.9658892073 |
| TN | -0.1365829564 |
| TC | -3.995069328 |
| DL | -16.93315777 |
| DB | -41.66359394 |
| DC | -5.347527013 |
| DO | -12.83124129 |

### A-NQA-COMP-G0-NOEXP

#### test / all

| Stage / evaluated task | CW | TN | TC | DL | DB | DC | DO | CH |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CW | 10.23210844 | — | — | — | — | — | — | — |
| TN | 8.983472892 | 9.78688955 | — | — | — | — | — | — |
| TC | 9.284818666 | 9.25986853 | 20.54427614 | — | — | — | — | — |
| DL | 8.871464423 | 8.088714155 | 19.34440142 | 36.59405513 | — | — | — | — |
| DB | 8.265920708 | 7.943418088 | 11.41537445 | 8.145913674 | 62.93748075 | — | — | — |
| DC | 8.403813789 | 7.841558265 | 13.8300001 | 14.70591908 | 46.96476031 | 90.3217713 | — | — |
| DO | 8.404317251 | 8.739011927 | 20.75385481 | 27.88602566 | 26.6023972 | 87.20157897 | 42.60789189 | — |
| CH | 9.753040125 | 9.00724234 | 17.92095473 | 17.44914125 | 28.0264745 | 83.58059471 | 35.21875783 | 13.79162603 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| CW | -0.4790683104 |
| TN | -0.7796472108 |
| TC | -2.623321409 |
| DL | -19.14491388 |
| DB | -34.91100625 |
| DC | -6.741176592 |
| DO | -7.389134066 |

#### test / novel

| Stage / evaluated task | CW | TN | TC | DL | DB | DC | DO | CH |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CW | — | — | — | — | — | — | — | — |
| TN | — | 9.459308903 | — | — | — | — | — | — |
| TC | — | 7.886120146 | 17.86857034 | — | — | — | — | — |
| DL | — | 7.505575106 | 18.35687613 | 53.53145111 | — | — | — | — |
| DB | — | 7.056700423 | 10.58161631 | 6.789486039 | 57.63972401 | — | — | — |
| DC | — | 7.368006837 | 13.63168017 | 13.04977781 | 49.71965383 | 90.38461538 | — | — |
| DO | — | 10.27597964 | 20.150312 | 26.92293491 | 23.58221147 | 91.02564103 | 44.49553634 | — |
| CH | — | 7.463069169 | 15.31823433 | 17.28756581 | 25.27042216 | 80.84906546 | 35.93809102 | 15.6625284 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| TN | -1.996239734 |
| TC | -2.550336018 |
| DL | -36.2438853 |
| DB | -32.36930185 |
| DC | -9.53554992 |
| DO | -8.557445321 |

#### test / seen

| Stage / evaluated task | CW | TN | TC | DL | DB | DC | DO | CH |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CW | — | — | — | — | — | — | — | — |
| TN | — | 9.82 | — | — | — | — | — | — |
| TC | — | 9.4 | 20.83 | — | — | — | — | — |
| DL | — | 8.15 | 19.45 | 34.41 | — | — | — | — |
| DB | — | 8.03 | 11.51 | 8.32 | 63.57 | — | — | — |
| DC | — | 7.89 | 13.85 | 14.92 | 46.63 | 90.31 | — | — |
| DO | — | 8.59 | 20.82 | 28.01 | 26.96 | 86.74 | 42.42 | — |
| CH | — | 9.16 | 18.2 | 17.47 | 28.36 | 83.91 | 35.15 | 13.6 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| TN | -0.66 |
| TC | -2.63 |
| DL | -16.94 |
| DB | -35.21 |
| DC | -6.4 |
| DO | -7.27 |

### A-VQA-STD-LR3E4

#### val / all

| Stage / evaluated task | q_recognition | q_location | q_judge | q_commonsense | q_count | q_action | q_color | q_type | q_subcategory | q_causal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| q_recognition | 34.57 | — | — | — | — | — | — | — | — | — |
| q_location | 34.64 | 29.9 | — | — | — | — | — | — | — | — |
| q_judge | 34.62 | 29.9 | 70.5 | — | — | — | — | — | — | — |
| q_commonsense | 34.52 | 29.74 | 70.51 | 68.52 | — | — | — | — | — | — |
| q_count | 34.53 | 29.57 | 70.45 | 68.52 | 41.76 | — | — | — | — | — |
| q_action | 33.69 | 29.74 | 70.38 | 68.58 | 41.74 | 56.02 | — | — | — | — |
| q_color | 34.01 | 29.57 | 70.31 | 68.58 | 41.74 | 56.02 | 54.28 | — | — | — |
| q_type | 33.92 | 29.57 | 70.21 | 68.52 | 41.74 | 55.95 | 54.28 | 38.27 | — | — |
| q_subcategory | 33.51 | 29.74 | 70.24 | 68.66 | 41.7 | 56.02 | 54.28 | 38.27 | 48.1 | — |
| q_causal | 33.67 | 29.74 | 70.15 | 68.69 | 41.7 | 55.91 | 54.28 | 38.27 | 47.85 | 12.6 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| q_recognition | -0.9 |
| q_location | -0.16 |
| q_judge | -0.35 |
| q_commonsense | 0.17 |
| q_count | -0.06 |
| q_action | -0.11 |
| q_color | 0 |
| q_type | 0 |
| q_subcategory | -0.25 |

### A-VQA-STD-LR1E3

#### val / all

| Stage / evaluated task | q_recognition | q_location | q_judge | q_commonsense | q_count | q_action | q_color | q_type | q_subcategory | q_causal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| q_recognition | 36.39 | — | — | — | — | — | — | — | — | — |
| q_location | 36.48 | 32.21 | — | — | — | — | — | — | — | — |
| q_judge | 36.44 | 32.21 | 74.46 | — | — | — | — | — | — | — |
| q_commonsense | 36.32 | 32.21 | 74.43 | 71.88 | — | — | — | — | — | — |
| q_count | 36.44 | 32.05 | 74.37 | 71.88 | 42.72 | — | — | — | — | — |
| q_action | 36 | 32.21 | 73.91 | 71.81 | 42.7 | 60.37 | — | — | — | — |
| q_color | 36.39 | 32.05 | 73.8 | 71.81 | 42.7 | 60.3 | 58.28 | — | — | — |
| q_type | 36.28 | 32.05 | 73.73 | 71.88 | 42.7 | 60.19 | 58.28 | 42.84 | — | — |
| q_subcategory | 35.94 | 32.21 | 73.88 | 71.86 | 42.7 | 60.06 | 58.32 | 42.84 | 48.52 | — |
| q_causal | 35.96 | 32.05 | 73.73 | 72.01 | 42.7 | 60.15 | 58.32 | 42.84 | 48.4 | 13.29 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| q_recognition | -0.43 |
| q_location | -0.16 |
| q_judge | -0.73 |
| q_commonsense | 0.13 |
| q_count | -0.02 |
| q_action | -0.22 |
| q_color | 0.04 |
| q_type | 0 |
| q_subcategory | -0.12 |

## Evaluation learning curves, matrices and routing histograms

Transfer retains the entire T×T matrix including future tasks; reported AP/Forget/BWT are computed only from its lower triangle. No unmeasured pre-training baseline or forward-transfer metric is inferred. Routing and memory matrices retain seen-task cells.

### A-XFER-VQA (transfer)

#### native

| Run | Subset | AP | Forget (max) | BWT (diagonal) |
| --- | --- | --- | --- | --- |
| native | all | 40.112 | 0.3355555556 | -0.2766666667 |

##### all

| Stage / evaluated task | q_recognition | q_location | q_judge | q_commonsense | q_count | q_action | q_color | q_type | q_subcategory | q_causal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| q_recognition | 30.36 | 18.09 | 5.98 | 8.78 | 29.32 | 18.02 | 31.73 | 28.71 | 24.48 | 7.4 |
| q_location | 30.38 | 22 | 5.64 | 8.15 | 29.3 | 18.02 | 31.73 | 28.71 | 24.03 | 7.25 |
| q_judge | 30.38 | 22 | 68.31 | 66.67 | 29.26 | 57.13 | 31.73 | 28.71 | 43.98 | 6.85 |
| q_commonsense | 30.35 | 22 | 68.35 | 67.25 | 27.79 | 57.13 | 31.73 | 28.71 | 43.25 | 5.95 |
| q_count | 30.29 | 22 | 68.29 | 67.29 | 37.61 | 57.13 | 31.73 | 28.81 | 43.1 | 6.2 |
| q_action | 29.53 | 22 | 68.03 | 67.26 | 37.61 | 51.25 | 31.61 | 28.78 | 42.67 | 5.65 |
| q_color | 29.48 | 22 | 67.89 | 67.26 | 37.61 | 51.37 | 48.61 | 28.35 | 42.78 | 5.05 |
| q_type | 29.17 | 22 | 67.75 | 67.33 | 37.57 | 51.57 | 48.61 | 26.24 | 41.7 | 5.2 |
| q_subcategory | 28.66 | 22 | 67.86 | 66.9 | 37.49 | 51.64 | 48.61 | 26.24 | 44.93 | 4.15 |
| q_causal | 28.62 | 22 | 67.91 | 66.59 | 37.53 | 51.83 | 48.61 | 26.24 | 44.74 | 7.05 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| q_recognition | -1.74 |
| q_location | 0 |
| q_judge | -0.4 |
| q_commonsense | -0.66 |
| q_count | -0.08 |
| q_action | 0.58 |
| q_color | 0 |
| q_type | 0 |
| q_subcategory | -0.19 |

| Stage | Question-weighted routing accuracy |
| --- | --- |
| q_recognition | 0.2398874728 |
| q_location | 0.2648650953 |
| q_judge | 0.5714163932 |
| q_commonsense | 0.6142960658 |
| q_count | 0.7231149567 |
| q_action | 0.7425940923 |
| q_color | 0.8270747197 |
| q_type | 0.8670133413 |
| q_subcategory | 0.8857678701 |
| q_causal | 0.8931844337 |

| Stage | Evaluated task | Expert | Question count |
| --- | --- | --- | --- |
| q_recognition | q_recognition | 0 | 5628 |
| q_recognition | q_location | 0 | 611 |
| q_recognition | q_judge | 0 | 7194 |
| q_recognition | q_commonsense | 0 | 1100 |
| q_recognition | q_count | 0 | 2658 |
| q_recognition | q_action | 0 | 1373 |
| q_recognition | q_color | 0 | 2192 |
| q_recognition | q_type | 0 | 1089 |
| q_recognition | q_subcategory | 0 | 1416 |
| q_recognition | q_causal | 0 | 200 |
| q_location | q_recognition | 0 | 5604 |
| q_location | q_recognition | 1 | 24 |
| q_location | q_location | 1 | 610 |
| q_location | q_location | 0 | 1 |
| q_location | q_judge | 0 | 6755 |
| q_location | q_judge | 1 | 439 |
| q_location | q_commonsense | 1 | 33 |
| q_location | q_commonsense | 0 | 1067 |
| q_location | q_count | 0 | 2656 |
| q_location | q_count | 1 | 2 |
| q_location | q_action | 0 | 1370 |
| q_location | q_action | 1 | 3 |
| q_location | q_color | 0 | 2192 |
| q_location | q_type | 1 | 6 |
| q_location | q_type | 0 | 1083 |
| q_location | q_subcategory | 1 | 212 |
| q_location | q_subcategory | 0 | 1204 |
| q_location | q_causal | 0 | 190 |
| q_location | q_causal | 1 | 10 |
| q_judge | q_recognition | 0 | 5603 |
| q_judge | q_recognition | 1 | 24 |
| q_judge | q_recognition | 2 | 1 |
| q_judge | q_location | 1 | 609 |
| q_judge | q_location | 0 | 2 |
| q_judge | q_judge | 2 | 7194 |
| q_judge | q_commonsense | 2 | 1089 |
| q_judge | q_commonsense | 0 | 10 |
| q_judge | q_commonsense | 1 | 1 |
| q_judge | q_count | 0 | 2649 |
| q_judge | q_count | 1 | 3 |
| q_judge | q_count | 2 | 6 |
| q_judge | q_action | 0 | 483 |
| q_judge | q_action | 2 | 890 |
| q_judge | q_color | 0 | 2192 |
| q_judge | q_type | 1 | 3 |
| q_judge | q_type | 0 | 1086 |
| q_judge | q_subcategory | 1 | 206 |
| q_judge | q_subcategory | 2 | 495 |
| q_judge | q_subcategory | 0 | 715 |
| q_judge | q_causal | 0 | 104 |
| q_judge | q_causal | 2 | 88 |
| q_judge | q_causal | 1 | 8 |
| q_commonsense | q_recognition | 0 | 5591 |
| q_commonsense | q_recognition | 1 | 21 |
| q_commonsense | q_recognition | 3 | 16 |
| q_commonsense | q_location | 1 | 609 |
| q_commonsense | q_location | 0 | 2 |
| q_commonsense | q_judge | 2 | 7114 |
| q_commonsense | q_judge | 3 | 80 |
| q_commonsense | q_commonsense | 3 | 1098 |
| q_commonsense | q_commonsense | 2 | 1 |
| q_commonsense | q_commonsense | 0 | 1 |
| q_commonsense | q_count | 0 | 2556 |
| q_commonsense | q_count | 3 | 99 |
| q_commonsense | q_count | 1 | 2 |
| q_commonsense | q_count | 2 | 1 |
| q_commonsense | q_action | 0 | 483 |
| q_commonsense | q_action | 2 | 888 |
| q_commonsense | q_action | 3 | 2 |
| q_commonsense | q_color | 0 | 2192 |
| q_commonsense | q_type | 1 | 2 |
| q_commonsense | q_type | 0 | 1087 |
| q_commonsense | q_subcategory | 1 | 204 |
| q_commonsense | q_subcategory | 3 | 496 |
| q_commonsense | q_subcategory | 0 | 692 |
| q_commonsense | q_subcategory | 2 | 24 |
| q_commonsense | q_causal | 3 | 49 |
| q_commonsense | q_causal | 0 | 106 |
| q_commonsense | q_causal | 2 | 29 |
| q_commonsense | q_causal | 1 | 16 |
| q_count | q_recognition | 0 | 5560 |
| q_count | q_recognition | 1 | 23 |
| q_count | q_recognition | 4 | 28 |
| q_count | q_recognition | 3 | 17 |
| q_count | q_location | 1 | 609 |
| q_count | q_location | 0 | 2 |
| q_count | q_judge | 2 | 7101 |
| q_count | q_judge | 3 | 89 |
| q_count | q_judge | 4 | 4 |
| q_count | q_commonsense | 3 | 1098 |
| q_count | q_commonsense | 0 | 2 |
| q_count | q_count | 4 | 2597 |
| q_count | q_count | 0 | 61 |
| q_count | q_action | 0 | 484 |
| q_count | q_action | 2 | 884 |
| q_count | q_action | 3 | 5 |
| q_count | q_color | 0 | 2192 |
| q_count | q_type | 1 | 9 |
| q_count | q_type | 0 | 1080 |
| q_count | q_subcategory | 1 | 212 |
| q_count | q_subcategory | 3 | 499 |
| q_count | q_subcategory | 0 | 668 |
| q_count | q_subcategory | 2 | 25 |
| q_count | q_subcategory | 4 | 12 |
| q_count | q_causal | 3 | 55 |
| q_count | q_causal | 1 | 20 |
| q_count | q_causal | 0 | 91 |
| q_count | q_causal | 2 | 30 |
| q_count | q_causal | 4 | 4 |
| q_action | q_recognition | 0 | 5297 |
| q_action | q_recognition | 1 | 23 |
| q_action | q_recognition | 5 | 259 |
| q_action | q_recognition | 4 | 29 |
| q_action | q_recognition | 3 | 20 |
| q_action | q_location | 1 | 608 |
| q_action | q_location | 0 | 3 |
| q_action | q_judge | 2 | 6496 |
| q_action | q_judge | 5 | 568 |
| q_action | q_judge | 3 | 119 |
| q_action | q_judge | 4 | 10 |
| q_action | q_judge | 0 | 1 |
| q_action | q_commonsense | 3 | 1098 |
| q_action | q_commonsense | 0 | 2 |
| q_action | q_count | 4 | 2602 |
| q_action | q_count | 0 | 56 |
| q_action | q_action | 5 | 1321 |
| q_action | q_action | 2 | 32 |
| q_action | q_action | 0 | 20 |
| q_action | q_color | 0 | 2176 |
| q_action | q_color | 5 | 15 |
| q_action | q_color | 3 | 1 |
| q_action | q_type | 1 | 7 |
| q_action | q_type | 0 | 1080 |
| q_action | q_type | 5 | 2 |
| q_action | q_subcategory | 1 | 217 |
| q_action | q_subcategory | 3 | 496 |
| q_action | q_subcategory | 0 | 656 |
| q_action | q_subcategory | 2 | 19 |
| q_action | q_subcategory | 4 | 14 |
| q_action | q_subcategory | 5 | 14 |
| q_action | q_causal | 3 | 45 |
| q_action | q_causal | 0 | 75 |
| q_action | q_causal | 5 | 41 |
| q_action | q_causal | 2 | 24 |
| q_action | q_causal | 4 | 4 |
| q_action | q_causal | 1 | 11 |
| q_color | q_recognition | 0 | 5096 |
| q_color | q_recognition | 1 | 38 |
| q_color | q_recognition | 6 | 182 |
| q_color | q_recognition | 5 | 253 |
| q_color | q_recognition | 4 | 34 |
| q_color | q_recognition | 3 | 25 |
| q_color | q_location | 1 | 609 |
| q_color | q_location | 0 | 2 |
| q_color | q_judge | 2 | 6484 |
| q_color | q_judge | 3 | 124 |
| q_color | q_judge | 5 | 566 |
| q_color | q_judge | 0 | 1 |
| q_color | q_judge | 6 | 6 |
| q_color | q_judge | 4 | 13 |
| q_color | q_commonsense | 3 | 1098 |
| q_color | q_commonsense | 0 | 2 |
| q_color | q_count | 4 | 2609 |
| q_color | q_count | 0 | 48 |
| q_color | q_count | 6 | 1 |
| q_color | q_action | 5 | 1316 |
| q_color | q_action | 2 | 32 |
| q_color | q_action | 3 | 1 |
| q_color | q_action | 0 | 24 |
| q_color | q_color | 6 | 2192 |
| q_color | q_type | 1 | 23 |
| q_color | q_type | 0 | 1031 |
| q_color | q_type | 6 | 15 |
| q_color | q_type | 5 | 20 |
| q_color | q_subcategory | 1 | 226 |
| q_color | q_subcategory | 3 | 493 |
| q_color | q_subcategory | 0 | 626 |
| q_color | q_subcategory | 6 | 18 |
| q_color | q_subcategory | 2 | 20 |
| q_color | q_subcategory | 4 | 13 |
| q_color | q_subcategory | 5 | 20 |
| q_color | q_causal | 0 | 90 |
| q_color | q_causal | 3 | 44 |
| q_color | q_causal | 5 | 35 |
| q_color | q_causal | 2 | 16 |
| q_color | q_causal | 4 | 4 |
| q_color | q_causal | 6 | 1 |
| q_color | q_causal | 1 | 10 |
| q_type | q_recognition | 0 | 4951 |
| q_type | q_recognition | 1 | 42 |
| q_type | q_recognition | 7 | 116 |
| q_type | q_recognition | 6 | 199 |
| q_type | q_recognition | 5 | 250 |
| q_type | q_recognition | 4 | 35 |
| q_type | q_recognition | 3 | 35 |
| q_type | q_location | 1 | 610 |
| q_type | q_location | 0 | 1 |
| q_type | q_judge | 2 | 6477 |
| q_type | q_judge | 3 | 129 |
| q_type | q_judge | 5 | 561 |
| q_type | q_judge | 0 | 4 |
| q_type | q_judge | 7 | 3 |
| q_type | q_judge | 6 | 6 |
| q_type | q_judge | 4 | 14 |
| q_type | q_commonsense | 3 | 1098 |
| q_type | q_commonsense | 0 | 2 |
| q_type | q_count | 4 | 2612 |
| q_type | q_count | 0 | 44 |
| q_type | q_count | 5 | 1 |
| q_type | q_count | 6 | 1 |
| q_type | q_action | 5 | 1312 |
| q_type | q_action | 0 | 28 |
| q_type | q_action | 2 | 31 |
| q_type | q_action | 3 | 1 |
| q_type | q_action | 6 | 1 |
| q_type | q_color | 6 | 2192 |
| q_type | q_type | 7 | 1089 |
| q_type | q_subcategory | 1 | 223 |
| q_type | q_subcategory | 3 | 501 |
| q_type | q_subcategory | 0 | 539 |
| q_type | q_subcategory | 7 | 85 |
| q_type | q_subcategory | 4 | 16 |
| q_type | q_subcategory | 2 | 18 |
| q_type | q_subcategory | 6 | 15 |
| q_type | q_subcategory | 5 | 19 |
| q_type | q_causal | 0 | 98 |
| q_type | q_causal | 3 | 43 |
| q_type | q_causal | 5 | 30 |
| q_type | q_causal | 2 | 11 |
| q_type | q_causal | 4 | 5 |
| q_type | q_causal | 6 | 1 |
| q_type | q_causal | 7 | 2 |
| q_type | q_causal | 1 | 10 |
| q_subcategory | q_recognition | 0 | 4592 |
| q_subcategory | q_recognition | 1 | 38 |
| q_subcategory | q_recognition | 7 | 106 |
| q_subcategory | q_recognition | 6 | 212 |
| q_subcategory | q_recognition | 5 | 262 |
| q_subcategory | q_recognition | 8 | 361 |
| q_subcategory | q_recognition | 4 | 38 |
| q_subcategory | q_recognition | 3 | 19 |
| q_subcategory | q_location | 1 | 610 |
| q_subcategory | q_location | 0 | 1 |
| q_subcategory | q_judge | 2 | 6470 |
| q_subcategory | q_judge | 3 | 78 |
| q_subcategory | q_judge | 5 | 551 |
| q_subcategory | q_judge | 8 | 67 |
| q_subcategory | q_judge | 0 | 1 |
| q_subcategory | q_judge | 7 | 6 |
| q_subcategory | q_judge | 6 | 6 |
| q_subcategory | q_judge | 4 | 15 |
| q_subcategory | q_commonsense | 3 | 1055 |
| q_subcategory | q_commonsense | 8 | 37 |
| q_subcategory | q_commonsense | 6 | 2 |
| q_subcategory | q_commonsense | 2 | 2 |
| q_subcategory | q_commonsense | 5 | 3 |
| q_subcategory | q_commonsense | 0 | 1 |
| q_subcategory | q_count | 4 | 2623 |
| q_subcategory | q_count | 0 | 28 |
| q_subcategory | q_count | 5 | 1 |
| q_subcategory | q_count | 8 | 4 |
| q_subcategory | q_count | 6 | 2 |
| q_subcategory | q_action | 5 | 1311 |
| q_subcategory | q_action | 2 | 35 |
| q_subcategory | q_action | 0 | 23 |
| q_subcategory | q_action | 3 | 2 |
| q_subcategory | q_action | 8 | 1 |
| q_subcategory | q_action | 6 | 1 |
| q_subcategory | q_color | 6 | 2192 |
| q_subcategory | q_type | 7 | 1089 |
| q_subcategory | q_subcategory | 1 | 141 |
| q_subcategory | q_subcategory | 8 | 839 |
| q_subcategory | q_subcategory | 0 | 132 |
| q_subcategory | q_subcategory | 3 | 225 |
| q_subcategory | q_subcategory | 7 | 40 |
| q_subcategory | q_subcategory | 6 | 11 |
| q_subcategory | q_subcategory | 4 | 9 |
| q_subcategory | q_subcategory | 5 | 10 |
| q_subcategory | q_subcategory | 2 | 9 |
| q_subcategory | q_causal | 8 | 171 |
| q_subcategory | q_causal | 3 | 5 |
| q_subcategory | q_causal | 0 | 12 |
| q_subcategory | q_causal | 6 | 1 |
| q_subcategory | q_causal | 7 | 2 |
| q_subcategory | q_causal | 5 | 6 |
| q_subcategory | q_causal | 2 | 1 |
| q_subcategory | q_causal | 1 | 1 |
| q_subcategory | q_causal | 4 | 1 |
| q_causal | q_recognition | 0 | 4612 |
| q_causal | q_recognition | 1 | 40 |
| q_causal | q_recognition | 7 | 104 |
| q_causal | q_recognition | 6 | 224 |
| q_causal | q_recognition | 9 | 8 |
| q_causal | q_recognition | 5 | 232 |
| q_causal | q_recognition | 8 | 351 |
| q_causal | q_recognition | 4 | 39 |
| q_causal | q_recognition | 3 | 18 |
| q_causal | q_location | 1 | 610 |
| q_causal | q_location | 0 | 1 |
| q_causal | q_judge | 2 | 6474 |
| q_causal | q_judge | 3 | 101 |
| q_causal | q_judge | 5 | 520 |
| q_causal | q_judge | 8 | 67 |
| q_causal | q_judge | 4 | 18 |
| q_causal | q_judge | 7 | 6 |
| q_causal | q_judge | 0 | 1 |
| q_causal | q_judge | 6 | 7 |
| q_causal | q_commonsense | 3 | 1061 |
| q_causal | q_commonsense | 8 | 31 |
| q_causal | q_commonsense | 6 | 2 |
| q_causal | q_commonsense | 5 | 3 |
| q_causal | q_commonsense | 0 | 2 |
| q_causal | q_commonsense | 2 | 1 |
| q_causal | q_count | 4 | 2619 |
| q_causal | q_count | 0 | 33 |
| q_causal | q_count | 5 | 1 |
| q_causal | q_count | 6 | 2 |
| q_causal | q_count | 8 | 3 |
| q_causal | q_action | 5 | 1297 |
| q_causal | q_action | 2 | 48 |
| q_causal | q_action | 0 | 26 |
| q_causal | q_action | 3 | 1 |
| q_causal | q_action | 8 | 1 |
| q_causal | q_color | 6 | 2192 |
| q_causal | q_type | 7 | 1089 |
| q_causal | q_subcategory | 1 | 160 |
| q_causal | q_subcategory | 8 | 803 |
| q_causal | q_subcategory | 0 | 135 |
| q_causal | q_subcategory | 3 | 236 |
| q_causal | q_subcategory | 7 | 40 |
| q_causal | q_subcategory | 2 | 13 |
| q_causal | q_subcategory | 6 | 11 |
| q_causal | q_subcategory | 4 | 9 |
| q_causal | q_subcategory | 5 | 8 |
| q_causal | q_subcategory | 9 | 1 |
| q_causal | q_causal | 9 | 198 |
| q_causal | q_causal | 7 | 2 |

### A-XFER-NQA (transfer)

#### native

| Run | Subset | AP | Forget (max) | BWT (diagonal) |
| --- | --- | --- | --- | --- |
| native | all | 19.96209691 | 0.5415335784 | -0.5091106739 |

##### all

| Stage / evaluated task | CW | TN | TC | DL | DB | DC | DO | CH |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CW | 10.78188658 | 7.235923306 | 13.29705336 | 9.310510132 | 19.51717288 | 17.00320929 | 11.90304056 | 8.252230006 |
| TN | 10.66647097 | 6.727465184 | 8.300432752 | 9.374610302 | 16.10244661 | 15.39532928 | 10.52176371 | 7.36686568 |
| TC | 10.70234871 | 6.676287937 | 12.9004106 | 12.99632913 | 15.5169051 | 18.19747702 | 12.38086032 | 7.130675034 |
| DL | 10.69108313 | 6.655214744 | 12.43421624 | 8.029044936 | 11.44657304 | 12.716895 | 11.11653302 | 6.964453072 |
| DB | 10.69108313 | 6.701743766 | 12.47883487 | 8.073258139 | 46.13924892 | 14.99414074 | 11.00855755 | 6.765507345 |
| DC | 10.69108313 | 6.697527085 | 12.42698261 | 8.208689213 | 45.96830875 | 59.31573242 | 11.79523135 | 6.934929387 |
| DO | 10.67042323 | 6.636694658 | 10.6519984 | 8.208689213 | 46.13924892 | 59.36304847 | 10.18674422 | 6.637402577 |
| CH | 10.67502664 | 6.627856244 | 9.311642989 | 8.208689213 | 46.13924892 | 59.34997899 | 10.20431514 | 9.180017134 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| CW | -0.1068599391 |
| TN | -0.09960894048 |
| TC | -3.58876761 |
| DL | 0.1796442773 |
| DB | 0 |
| DC | 0.03424657534 |
| DO | 0.01757091974 |

| Stage | Question-weighted routing accuracy |
| --- | --- |
| CW | 0.3668684645 |
| TN | 0.5161254816 |
| TC | 0.6234452394 |
| DL | 0.6734177215 |
| DB | 0.72669235 |
| DC | 0.7675288938 |
| DO | 0.8079251513 |
| CH | 0.9100715465 |

| Stage | Evaluated task | Expert | Question count |
| --- | --- | --- | --- |
| CW | CW | 0 | 3333 |
| CW | TN | 0 | 1399 |
| CW | TC | 0 | 1165 |
| CW | DL | 0 | 482 |
| CW | DB | 0 | 495 |
| CW | DC | 0 | 365 |
| CW | DO | 0 | 672 |
| CW | CH | 0 | 1174 |
| TN | CW | 0 | 3302 |
| TN | CW | 1 | 31 |
| TN | TN | 1 | 1387 |
| TN | TN | 0 | 12 |
| TN | TC | 1 | 1092 |
| TN | TC | 0 | 73 |
| TN | DL | 0 | 428 |
| TN | DL | 1 | 54 |
| TN | DB | 1 | 175 |
| TN | DB | 0 | 320 |
| TN | DC | 0 | 218 |
| TN | DC | 1 | 147 |
| TN | DO | 1 | 527 |
| TN | DO | 0 | 145 |
| TN | CH | 1 | 705 |
| TN | CH | 0 | 469 |
| TC | CW | 0 | 3300 |
| TC | CW | 2 | 20 |
| TC | CW | 1 | 13 |
| TC | TN | 1 | 1346 |
| TC | TN | 2 | 41 |
| TC | TN | 0 | 12 |
| TC | TC | 2 | 1018 |
| TC | TC | 1 | 138 |
| TC | TC | 0 | 9 |
| TC | DL | 2 | 482 |
| TC | DB | 2 | 421 |
| TC | DB | 0 | 68 |
| TC | DB | 1 | 6 |
| TC | DC | 2 | 353 |
| TC | DC | 1 | 6 |
| TC | DC | 0 | 6 |
| TC | DO | 2 | 630 |
| TC | DO | 0 | 32 |
| TC | DO | 1 | 10 |
| TC | CH | 1 | 70 |
| TC | CH | 0 | 223 |
| TC | CH | 2 | 881 |
| DL | CW | 0 | 3303 |
| DL | CW | 2 | 18 |
| DL | CW | 3 | 1 |
| DL | CW | 1 | 11 |
| DL | TN | 1 | 1349 |
| DL | TN | 2 | 37 |
| DL | TN | 0 | 12 |
| DL | TN | 3 | 1 |
| DL | TC | 2 | 984 |
| DL | TC | 1 | 140 |
| DL | TC | 3 | 34 |
| DL | TC | 0 | 7 |
| DL | DL | 3 | 482 |
| DL | DB | 3 | 171 |
| DL | DB | 2 | 218 |
| DL | DB | 0 | 96 |
| DL | DB | 1 | 10 |
| DL | DC | 3 | 116 |
| DL | DC | 2 | 234 |
| DL | DC | 1 | 9 |
| DL | DC | 0 | 6 |
| DL | DO | 3 | 92 |
| DL | DO | 2 | 528 |
| DL | DO | 0 | 34 |
| DL | DO | 1 | 18 |
| DL | CH | 1 | 110 |
| DL | CH | 0 | 262 |
| DL | CH | 2 | 683 |
| DL | CH | 3 | 119 |
| DB | CW | 0 | 3303 |
| DB | CW | 2 | 18 |
| DB | CW | 3 | 1 |
| DB | CW | 1 | 11 |
| DB | TN | 1 | 1355 |
| DB | TN | 2 | 26 |
| DB | TN | 0 | 11 |
| DB | TN | 4 | 5 |
| DB | TN | 3 | 2 |
| DB | TC | 2 | 970 |
| DB | TC | 1 | 146 |
| DB | TC | 3 | 29 |
| DB | TC | 4 | 13 |
| DB | TC | 0 | 7 |
| DB | DL | 3 | 481 |
| DB | DL | 4 | 1 |
| DB | DB | 4 | 493 |
| DB | DB | 2 | 1 |
| DB | DB | 0 | 1 |
| DB | DC | 4 | 77 |
| DB | DC | 2 | 204 |
| DB | DC | 1 | 7 |
| DB | DC | 3 | 71 |
| DB | DC | 0 | 6 |
| DB | DO | 3 | 64 |
| DB | DO | 2 | 510 |
| DB | DO | 0 | 28 |
| DB | DO | 1 | 20 |
| DB | DO | 4 | 50 |
| DB | CH | 1 | 103 |
| DB | CH | 0 | 231 |
| DB | CH | 2 | 654 |
| DB | CH | 3 | 99 |
| DB | CH | 4 | 87 |
| DC | CW | 0 | 3303 |
| DC | CW | 2 | 18 |
| DC | CW | 3 | 1 |
| DC | CW | 1 | 11 |
| DC | TN | 1 | 1363 |
| DC | TN | 2 | 21 |
| DC | TN | 0 | 11 |
| DC | TN | 4 | 4 |
| DC | TC | 2 | 969 |
| DC | TC | 1 | 153 |
| DC | TC | 3 | 26 |
| DC | TC | 4 | 10 |
| DC | TC | 0 | 7 |
| DC | DL | 3 | 481 |
| DC | DL | 5 | 1 |
| DC | DB | 4 | 492 |
| DC | DB | 2 | 2 |
| DC | DB | 0 | 1 |
| DC | DC | 5 | 365 |
| DC | DO | 3 | 55 |
| DC | DO | 2 | 499 |
| DC | DO | 5 | 31 |
| DC | DO | 0 | 29 |
| DC | DO | 1 | 19 |
| DC | DO | 4 | 39 |
| DC | CH | 1 | 118 |
| DC | CH | 0 | 243 |
| DC | CH | 5 | 9 |
| DC | CH | 2 | 632 |
| DC | CH | 3 | 94 |
| DC | CH | 4 | 78 |
| DO | CW | 0 | 3303 |
| DO | CW | 6 | 9 |
| DO | CW | 2 | 12 |
| DO | CW | 1 | 9 |
| DO | TN | 1 | 1362 |
| DO | TN | 2 | 18 |
| DO | TN | 0 | 11 |
| DO | TN | 6 | 4 |
| DO | TN | 3 | 1 |
| DO | TN | 4 | 3 |
| DO | TC | 2 | 828 |
| DO | TC | 6 | 143 |
| DO | TC | 1 | 159 |
| DO | TC | 3 | 20 |
| DO | TC | 4 | 9 |
| DO | TC | 0 | 6 |
| DO | DL | 3 | 481 |
| DO | DL | 5 | 1 |
| DO | DB | 4 | 493 |
| DO | DB | 2 | 1 |
| DO | DB | 0 | 1 |
| DO | DC | 5 | 364 |
| DO | DC | 2 | 1 |
| DO | DO | 6 | 509 |
| DO | DO | 2 | 107 |
| DO | DO | 4 | 18 |
| DO | DO | 3 | 14 |
| DO | DO | 5 | 10 |
| DO | DO | 0 | 4 |
| DO | DO | 1 | 10 |
| DO | CH | 1 | 83 |
| DO | CH | 0 | 154 |
| DO | CH | 5 | 8 |
| DO | CH | 6 | 456 |
| DO | CH | 4 | 57 |
| DO | CH | 2 | 368 |
| DO | CH | 3 | 48 |
| CH | CW | 0 | 3303 |
| CH | CW | 6 | 6 |
| CH | CW | 1 | 10 |
| CH | CW | 2 | 9 |
| CH | CW | 7 | 4 |
| CH | CW | 3 | 1 |
| CH | TN | 1 | 1361 |
| CH | TN | 2 | 14 |
| CH | TN | 7 | 6 |
| CH | TN | 0 | 11 |
| CH | TN | 6 | 3 |
| CH | TN | 3 | 1 |
| CH | TN | 4 | 3 |
| CH | TC | 2 | 726 |
| CH | TC | 6 | 103 |
| CH | TC | 1 | 168 |
| CH | TC | 7 | 143 |
| CH | TC | 3 | 16 |
| CH | TC | 4 | 7 |
| CH | TC | 0 | 2 |
| CH | DL | 3 | 481 |
| CH | DL | 5 | 1 |
| CH | DB | 4 | 493 |
| CH | DB | 2 | 1 |
| CH | DB | 0 | 1 |
| CH | DC | 5 | 364 |
| CH | DC | 7 | 1 |
| CH | DO | 6 | 436 |
| CH | DO | 2 | 68 |
| CH | DO | 7 | 124 |
| CH | DO | 5 | 9 |
| CH | DO | 3 | 9 |
| CH | DO | 4 | 16 |
| CH | DO | 0 | 3 |
| CH | DO | 1 | 7 |
| CH | CH | 7 | 1104 |
| CH | CH | 2 | 24 |
| CH | CH | 6 | 15 |
| CH | CH | 1 | 14 |
| CH | CH | 0 | 13 |
| CH | CH | 3 | 3 |
| CH | CH | 5 | 1 |

### A-ABL-VQA-STD (routing)

#### native

| Run | Subset | AP | Forget (max) | BWT (diagonal) |
| --- | --- | --- | --- | --- |
| native | all | 40.112 | 0.3355555556 | -0.2766666667 |

##### all

| Stage / evaluated task | q_recognition | q_location | q_judge | q_commonsense | q_count | q_action | q_color | q_type | q_subcategory | q_causal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| q_recognition | 30.36 | — | — | — | — | — | — | — | — | — |
| q_location | 30.38 | 22 | — | — | — | — | — | — | — | — |
| q_judge | 30.38 | 22 | 68.31 | — | — | — | — | — | — | — |
| q_commonsense | 30.35 | 22 | 68.35 | 67.25 | — | — | — | — | — | — |
| q_count | 30.29 | 22 | 68.29 | 67.29 | 37.61 | — | — | — | — | — |
| q_action | 29.53 | 22 | 68.03 | 67.26 | 37.61 | 51.25 | — | — | — | — |
| q_color | 29.48 | 22 | 67.89 | 67.26 | 37.61 | 51.37 | 48.61 | — | — | — |
| q_type | 29.17 | 22 | 67.75 | 67.33 | 37.57 | 51.57 | 48.61 | 26.24 | — | — |
| q_subcategory | 28.66 | 22 | 67.86 | 66.9 | 37.49 | 51.64 | 48.61 | 26.24 | 44.93 | — |
| q_causal | 28.62 | 22 | 67.91 | 66.59 | 37.53 | 51.83 | 48.61 | 26.24 | 44.74 | 7.05 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| q_recognition | -1.74 |
| q_location | 0 |
| q_judge | -0.4 |
| q_commonsense | -0.66 |
| q_count | -0.08 |
| q_action | 0.58 |
| q_color | 0 |
| q_type | 0 |
| q_subcategory | -0.19 |

| Stage | Question-weighted routing accuracy |
| --- | --- |
| q_recognition | 1 |
| q_location | 0.9959929476 |
| q_judge | 0.9979900246 |
| q_commonsense | 0.991674121 |
| q_count | 0.9868535862 |
| q_action | 0.9384830855 |
| q_color | 0.9348622085 |
| q_type | 0.9311512932 |
| q_subcategory | 0.8933837754 |
| q_causal | 0.8931844337 |

| Stage | Evaluated task | Expert | Question count |
| --- | --- | --- | --- |
| q_recognition | q_recognition | 0 | 5628 |
| q_location | q_recognition | 0 | 5604 |
| q_location | q_recognition | 1 | 24 |
| q_location | q_location | 1 | 610 |
| q_location | q_location | 0 | 1 |
| q_judge | q_recognition | 0 | 5603 |
| q_judge | q_recognition | 1 | 24 |
| q_judge | q_recognition | 2 | 1 |
| q_judge | q_location | 1 | 609 |
| q_judge | q_location | 0 | 2 |
| q_judge | q_judge | 2 | 7194 |
| q_commonsense | q_recognition | 0 | 5591 |
| q_commonsense | q_recognition | 1 | 21 |
| q_commonsense | q_recognition | 3 | 16 |
| q_commonsense | q_location | 1 | 609 |
| q_commonsense | q_location | 0 | 2 |
| q_commonsense | q_judge | 2 | 7114 |
| q_commonsense | q_judge | 3 | 80 |
| q_commonsense | q_commonsense | 3 | 1098 |
| q_commonsense | q_commonsense | 2 | 1 |
| q_commonsense | q_commonsense | 0 | 1 |
| q_count | q_recognition | 0 | 5560 |
| q_count | q_recognition | 1 | 23 |
| q_count | q_recognition | 4 | 28 |
| q_count | q_recognition | 3 | 17 |
| q_count | q_location | 1 | 609 |
| q_count | q_location | 0 | 2 |
| q_count | q_judge | 2 | 7101 |
| q_count | q_judge | 3 | 89 |
| q_count | q_judge | 4 | 4 |
| q_count | q_commonsense | 3 | 1098 |
| q_count | q_commonsense | 0 | 2 |
| q_count | q_count | 4 | 2597 |
| q_count | q_count | 0 | 61 |
| q_action | q_recognition | 0 | 5297 |
| q_action | q_recognition | 1 | 23 |
| q_action | q_recognition | 5 | 259 |
| q_action | q_recognition | 4 | 29 |
| q_action | q_recognition | 3 | 20 |
| q_action | q_location | 1 | 608 |
| q_action | q_location | 0 | 3 |
| q_action | q_judge | 2 | 6496 |
| q_action | q_judge | 5 | 568 |
| q_action | q_judge | 3 | 119 |
| q_action | q_judge | 4 | 10 |
| q_action | q_judge | 0 | 1 |
| q_action | q_commonsense | 3 | 1098 |
| q_action | q_commonsense | 0 | 2 |
| q_action | q_count | 4 | 2602 |
| q_action | q_count | 0 | 56 |
| q_action | q_action | 5 | 1321 |
| q_action | q_action | 2 | 32 |
| q_action | q_action | 0 | 20 |
| q_color | q_recognition | 0 | 5096 |
| q_color | q_recognition | 1 | 38 |
| q_color | q_recognition | 6 | 182 |
| q_color | q_recognition | 5 | 253 |
| q_color | q_recognition | 4 | 34 |
| q_color | q_recognition | 3 | 25 |
| q_color | q_location | 1 | 609 |
| q_color | q_location | 0 | 2 |
| q_color | q_judge | 2 | 6484 |
| q_color | q_judge | 3 | 124 |
| q_color | q_judge | 5 | 566 |
| q_color | q_judge | 0 | 1 |
| q_color | q_judge | 6 | 6 |
| q_color | q_judge | 4 | 13 |
| q_color | q_commonsense | 3 | 1098 |
| q_color | q_commonsense | 0 | 2 |
| q_color | q_count | 4 | 2609 |
| q_color | q_count | 0 | 48 |
| q_color | q_count | 6 | 1 |
| q_color | q_action | 5 | 1316 |
| q_color | q_action | 2 | 32 |
| q_color | q_action | 3 | 1 |
| q_color | q_action | 0 | 24 |
| q_color | q_color | 6 | 2192 |
| q_type | q_recognition | 0 | 4951 |
| q_type | q_recognition | 1 | 42 |
| q_type | q_recognition | 7 | 116 |
| q_type | q_recognition | 6 | 199 |
| q_type | q_recognition | 5 | 250 |
| q_type | q_recognition | 4 | 35 |
| q_type | q_recognition | 3 | 35 |
| q_type | q_location | 1 | 610 |
| q_type | q_location | 0 | 1 |
| q_type | q_judge | 2 | 6477 |
| q_type | q_judge | 3 | 129 |
| q_type | q_judge | 5 | 561 |
| q_type | q_judge | 0 | 4 |
| q_type | q_judge | 7 | 3 |
| q_type | q_judge | 6 | 6 |
| q_type | q_judge | 4 | 14 |
| q_type | q_commonsense | 3 | 1098 |
| q_type | q_commonsense | 0 | 2 |
| q_type | q_count | 4 | 2612 |
| q_type | q_count | 0 | 44 |
| q_type | q_count | 5 | 1 |
| q_type | q_count | 6 | 1 |
| q_type | q_action | 5 | 1312 |
| q_type | q_action | 0 | 28 |
| q_type | q_action | 2 | 31 |
| q_type | q_action | 3 | 1 |
| q_type | q_action | 6 | 1 |
| q_type | q_color | 6 | 2192 |
| q_type | q_type | 7 | 1089 |
| q_subcategory | q_recognition | 0 | 4592 |
| q_subcategory | q_recognition | 1 | 38 |
| q_subcategory | q_recognition | 7 | 106 |
| q_subcategory | q_recognition | 6 | 212 |
| q_subcategory | q_recognition | 5 | 262 |
| q_subcategory | q_recognition | 8 | 361 |
| q_subcategory | q_recognition | 4 | 38 |
| q_subcategory | q_recognition | 3 | 19 |
| q_subcategory | q_location | 1 | 610 |
| q_subcategory | q_location | 0 | 1 |
| q_subcategory | q_judge | 2 | 6470 |
| q_subcategory | q_judge | 3 | 78 |
| q_subcategory | q_judge | 5 | 551 |
| q_subcategory | q_judge | 8 | 67 |
| q_subcategory | q_judge | 0 | 1 |
| q_subcategory | q_judge | 7 | 6 |
| q_subcategory | q_judge | 6 | 6 |
| q_subcategory | q_judge | 4 | 15 |
| q_subcategory | q_commonsense | 3 | 1055 |
| q_subcategory | q_commonsense | 8 | 37 |
| q_subcategory | q_commonsense | 6 | 2 |
| q_subcategory | q_commonsense | 2 | 2 |
| q_subcategory | q_commonsense | 5 | 3 |
| q_subcategory | q_commonsense | 0 | 1 |
| q_subcategory | q_count | 4 | 2623 |
| q_subcategory | q_count | 0 | 28 |
| q_subcategory | q_count | 5 | 1 |
| q_subcategory | q_count | 8 | 4 |
| q_subcategory | q_count | 6 | 2 |
| q_subcategory | q_action | 5 | 1311 |
| q_subcategory | q_action | 2 | 35 |
| q_subcategory | q_action | 0 | 23 |
| q_subcategory | q_action | 3 | 2 |
| q_subcategory | q_action | 8 | 1 |
| q_subcategory | q_action | 6 | 1 |
| q_subcategory | q_color | 6 | 2192 |
| q_subcategory | q_type | 7 | 1089 |
| q_subcategory | q_subcategory | 1 | 141 |
| q_subcategory | q_subcategory | 8 | 839 |
| q_subcategory | q_subcategory | 0 | 132 |
| q_subcategory | q_subcategory | 3 | 225 |
| q_subcategory | q_subcategory | 7 | 40 |
| q_subcategory | q_subcategory | 6 | 11 |
| q_subcategory | q_subcategory | 4 | 9 |
| q_subcategory | q_subcategory | 5 | 10 |
| q_subcategory | q_subcategory | 2 | 9 |
| q_causal | q_recognition | 0 | 4612 |
| q_causal | q_recognition | 1 | 40 |
| q_causal | q_recognition | 7 | 104 |
| q_causal | q_recognition | 6 | 224 |
| q_causal | q_recognition | 9 | 8 |
| q_causal | q_recognition | 5 | 232 |
| q_causal | q_recognition | 8 | 351 |
| q_causal | q_recognition | 4 | 39 |
| q_causal | q_recognition | 3 | 18 |
| q_causal | q_location | 1 | 610 |
| q_causal | q_location | 0 | 1 |
| q_causal | q_judge | 2 | 6474 |
| q_causal | q_judge | 3 | 101 |
| q_causal | q_judge | 5 | 520 |
| q_causal | q_judge | 8 | 67 |
| q_causal | q_judge | 4 | 18 |
| q_causal | q_judge | 7 | 6 |
| q_causal | q_judge | 0 | 1 |
| q_causal | q_judge | 6 | 7 |
| q_causal | q_commonsense | 3 | 1061 |
| q_causal | q_commonsense | 8 | 31 |
| q_causal | q_commonsense | 6 | 2 |
| q_causal | q_commonsense | 5 | 3 |
| q_causal | q_commonsense | 0 | 2 |
| q_causal | q_commonsense | 2 | 1 |
| q_causal | q_count | 4 | 2619 |
| q_causal | q_count | 0 | 33 |
| q_causal | q_count | 5 | 1 |
| q_causal | q_count | 6 | 2 |
| q_causal | q_count | 8 | 3 |
| q_causal | q_action | 5 | 1297 |
| q_causal | q_action | 2 | 48 |
| q_causal | q_action | 0 | 26 |
| q_causal | q_action | 3 | 1 |
| q_causal | q_action | 8 | 1 |
| q_causal | q_color | 6 | 2192 |
| q_causal | q_type | 7 | 1089 |
| q_causal | q_subcategory | 1 | 160 |
| q_causal | q_subcategory | 8 | 803 |
| q_causal | q_subcategory | 0 | 135 |
| q_causal | q_subcategory | 3 | 236 |
| q_causal | q_subcategory | 7 | 40 |
| q_causal | q_subcategory | 2 | 13 |
| q_causal | q_subcategory | 6 | 11 |
| q_causal | q_subcategory | 4 | 9 |
| q_causal | q_subcategory | 5 | 8 |
| q_causal | q_subcategory | 9 | 1 |
| q_causal | q_causal | 9 | 198 |
| q_causal | q_causal | 7 | 2 |

#### oracle

| Run | Subset | AP | Forget (max) | BWT (diagonal) |
| --- | --- | --- | --- | --- |
| oracle | all | 40.361 | 0 | 0 |

##### all

| Stage / evaluated task | q_recognition | q_location | q_judge | q_commonsense | q_count | q_action | q_color | q_type | q_subcategory | q_causal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| q_recognition | 30.36 | — | — | — | — | — | — | — | — | — |
| q_location | 30.36 | 22 | — | — | — | — | — | — | — | — |
| q_judge | 30.36 | 22 | 68.31 | — | — | — | — | — | — | — |
| q_commonsense | 30.36 | 22 | 68.31 | 67.41 | — | — | — | — | — | — |
| q_count | 30.36 | 22 | 68.31 | 67.41 | 37.54 | — | — | — | — | — |
| q_action | 30.36 | 22 | 68.31 | 67.41 | 37.54 | 51.3 | — | — | — | — |
| q_color | 30.36 | 22 | 68.31 | 67.41 | 37.54 | 51.3 | 48.61 | — | — | — |
| q_type | 30.36 | 22 | 68.31 | 67.41 | 37.54 | 51.3 | 48.61 | 26.24 | — | — |
| q_subcategory | 30.36 | 22 | 68.31 | 67.41 | 37.54 | 51.3 | 48.61 | 26.24 | 45.29 | — |
| q_causal | 30.36 | 22 | 68.31 | 67.41 | 37.54 | 51.3 | 48.61 | 26.24 | 45.29 | 6.55 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| q_recognition | 0 |
| q_location | 0 |
| q_judge | 0 |
| q_commonsense | 0 |
| q_count | 0 |
| q_action | 0 |
| q_color | 0 |
| q_type | 0 |
| q_subcategory | 0 |

| Stage | Question-weighted routing accuracy |
| --- | --- |
| q_recognition | 1 |
| q_location | 1 |
| q_judge | 1 |
| q_commonsense | 1 |
| q_count | 1 |
| q_action | 1 |
| q_color | 1 |
| q_type | 1 |
| q_subcategory | 1 |
| q_causal | 1 |

| Stage | Evaluated task | Expert | Question count |
| --- | --- | --- | --- |
| q_recognition | q_recognition | 0 | 5628 |
| q_location | q_recognition | 0 | 5628 |
| q_location | q_location | 1 | 611 |
| q_judge | q_recognition | 0 | 5628 |
| q_judge | q_location | 1 | 611 |
| q_judge | q_judge | 2 | 7194 |
| q_commonsense | q_recognition | 0 | 5628 |
| q_commonsense | q_location | 1 | 611 |
| q_commonsense | q_judge | 2 | 7194 |
| q_commonsense | q_commonsense | 3 | 1100 |
| q_count | q_recognition | 0 | 5628 |
| q_count | q_location | 1 | 611 |
| q_count | q_judge | 2 | 7194 |
| q_count | q_commonsense | 3 | 1100 |
| q_count | q_count | 4 | 2658 |
| q_action | q_recognition | 0 | 5628 |
| q_action | q_location | 1 | 611 |
| q_action | q_judge | 2 | 7194 |
| q_action | q_commonsense | 3 | 1100 |
| q_action | q_count | 4 | 2658 |
| q_action | q_action | 5 | 1373 |
| q_color | q_recognition | 0 | 5628 |
| q_color | q_location | 1 | 611 |
| q_color | q_judge | 2 | 7194 |
| q_color | q_commonsense | 3 | 1100 |
| q_color | q_count | 4 | 2658 |
| q_color | q_action | 5 | 1373 |
| q_color | q_color | 6 | 2192 |
| q_type | q_recognition | 0 | 5628 |
| q_type | q_location | 1 | 611 |
| q_type | q_judge | 2 | 7194 |
| q_type | q_commonsense | 3 | 1100 |
| q_type | q_count | 4 | 2658 |
| q_type | q_action | 5 | 1373 |
| q_type | q_color | 6 | 2192 |
| q_type | q_type | 7 | 1089 |
| q_subcategory | q_recognition | 0 | 5628 |
| q_subcategory | q_location | 1 | 611 |
| q_subcategory | q_judge | 2 | 7194 |
| q_subcategory | q_commonsense | 3 | 1100 |
| q_subcategory | q_count | 4 | 2658 |
| q_subcategory | q_action | 5 | 1373 |
| q_subcategory | q_color | 6 | 2192 |
| q_subcategory | q_type | 7 | 1089 |
| q_subcategory | q_subcategory | 8 | 1416 |
| q_causal | q_recognition | 0 | 5628 |
| q_causal | q_location | 1 | 611 |
| q_causal | q_judge | 2 | 7194 |
| q_causal | q_commonsense | 3 | 1100 |
| q_causal | q_count | 4 | 2658 |
| q_causal | q_action | 5 | 1373 |
| q_causal | q_color | 6 | 2192 |
| q_causal | q_type | 7 | 1089 |
| q_causal | q_subcategory | 8 | 1416 |
| q_causal | q_causal | 9 | 200 |

#### image

| Run | Subset | AP | Forget (max) | BWT (diagonal) |
| --- | --- | --- | --- | --- |
| image | all | 18.567 | 5.048888889 | -4.036666667 |

##### all

| Stage / evaluated task | q_recognition | q_location | q_judge | q_commonsense | q_count | q_action | q_color | q_type | q_subcategory | q_causal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| q_recognition | 30.36 | — | — | — | — | — | — | — | — | — |
| q_location | 21.32 | 19.92 | — | — | — | — | — | — | — | — |
| q_judge | 13.74 | 16.38 | 27.47 | — | — | — | — | — | — | — |
| q_commonsense | 9.85 | 14.27 | 34.61 | 36.64 | — | — | — | — | — | — |
| q_count | 7.89 | 12.41 | 26.96 | 29.16 | 14.41 | — | — | — | — | — |
| q_action | 8.5 | 11.52 | 33.62 | 37.8 | 11.46 | 41.09 | — | — | — | — |
| q_color | 7.5 | 10.54 | 30.08 | 33.85 | 10.58 | 37.91 | 15.31 | — | — | — |
| q_type | 8.72 | 10.15 | 26.52 | 29.23 | 9.71 | 37.26 | 15.69 | 10.27 | — | — |
| q_subcategory | 9.58 | 11.52 | 30.67 | 33.72 | 11.4 | 38.29 | 15.53 | 10.7 | 21.83 | — |
| q_causal | 9.36 | 11.52 | 31.05 | 33.87 | 10.6 | 38.45 | 14.53 | 10.37 | 21.22 | 4.7 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| q_recognition | -21 |
| q_location | -8.4 |
| q_judge | 3.58 |
| q_commonsense | -2.77 |
| q_count | -3.81 |
| q_action | -2.64 |
| q_color | -0.78 |
| q_type | 0.1 |
| q_subcategory | -0.61 |

| Stage | Question-weighted routing accuracy |
| --- | --- |
| q_recognition | 1 |
| q_location | 0.6109953518 |
| q_judge | 0.3859152833 |
| q_commonsense | 0.2786761164 |
| q_count | 0.2292478623 |
| q_action | 0.2023809524 |
| q_color | 0.1819232993 |
| q_type | 0.1628290227 |
| q_subcategory | 0.1445767594 |
| q_causal | 0.1354162227 |

| Stage | Evaluated task | Expert | Question count |
| --- | --- | --- | --- |
| q_recognition | q_recognition | 0 | 5628 |
| q_location | q_recognition | 0 | 3497 |
| q_location | q_recognition | 1 | 2131 |
| q_location | q_location | 1 | 315 |
| q_location | q_location | 0 | 296 |
| q_judge | q_recognition | 0 | 2339 |
| q_judge | q_recognition | 1 | 1448 |
| q_judge | q_recognition | 2 | 1841 |
| q_judge | q_location | 2 | 196 |
| q_judge | q_location | 0 | 195 |
| q_judge | q_location | 1 | 220 |
| q_judge | q_judge | 0 | 2389 |
| q_judge | q_judge | 1 | 2180 |
| q_judge | q_judge | 2 | 2625 |
| q_commonsense | q_recognition | 0 | 1601 |
| q_commonsense | q_recognition | 1 | 1201 |
| q_commonsense | q_recognition | 2 | 1378 |
| q_commonsense | q_recognition | 3 | 1448 |
| q_commonsense | q_location | 2 | 149 |
| q_commonsense | q_location | 0 | 147 |
| q_commonsense | q_location | 3 | 120 |
| q_commonsense | q_location | 1 | 195 |
| q_commonsense | q_judge | 0 | 1720 |
| q_commonsense | q_judge | 1 | 1878 |
| q_commonsense | q_judge | 3 | 1644 |
| q_commonsense | q_judge | 2 | 1952 |
| q_commonsense | q_commonsense | 1 | 255 |
| q_commonsense | q_commonsense | 2 | 252 |
| q_commonsense | q_commonsense | 0 | 291 |
| q_commonsense | q_commonsense | 3 | 302 |
| q_count | q_recognition | 2 | 1085 |
| q_count | q_recognition | 1 | 972 |
| q_count | q_recognition | 0 | 1253 |
| q_count | q_recognition | 4 | 1077 |
| q_count | q_recognition | 3 | 1241 |
| q_count | q_location | 2 | 113 |
| q_count | q_location | 0 | 117 |
| q_count | q_location | 3 | 94 |
| q_count | q_location | 1 | 172 |
| q_count | q_location | 4 | 115 |
| q_count | q_judge | 0 | 1339 |
| q_count | q_judge | 1 | 1504 |
| q_count | q_judge | 3 | 1319 |
| q_count | q_judge | 2 | 1471 |
| q_count | q_judge | 4 | 1561 |
| q_count | q_commonsense | 1 | 212 |
| q_count | q_commonsense | 4 | 203 |
| q_count | q_commonsense | 0 | 245 |
| q_count | q_commonsense | 3 | 255 |
| q_count | q_commonsense | 2 | 185 |
| q_count | q_count | 0 | 440 |
| q_count | q_count | 1 | 488 |
| q_count | q_count | 4 | 790 |
| q_count | q_count | 3 | 445 |
| q_count | q_count | 2 | 495 |
| q_action | q_recognition | 5 | 1391 |
| q_action | q_recognition | 1 | 894 |
| q_action | q_recognition | 2 | 803 |
| q_action | q_recognition | 0 | 760 |
| q_action | q_recognition | 4 | 855 |
| q_action | q_recognition | 3 | 925 |
| q_action | q_location | 2 | 96 |
| q_action | q_location | 0 | 71 |
| q_action | q_location | 3 | 74 |
| q_action | q_location | 1 | 159 |
| q_action | q_location | 4 | 94 |
| q_action | q_location | 5 | 117 |
| q_action | q_judge | 5 | 1443 |
| q_action | q_judge | 1 | 1434 |
| q_action | q_judge | 2 | 1097 |
| q_action | q_judge | 0 | 828 |
| q_action | q_judge | 3 | 1027 |
| q_action | q_judge | 4 | 1365 |
| q_action | q_commonsense | 1 | 199 |
| q_action | q_commonsense | 5 | 262 |
| q_action | q_commonsense | 0 | 134 |
| q_action | q_commonsense | 3 | 183 |
| q_action | q_commonsense | 4 | 174 |
| q_action | q_commonsense | 2 | 148 |
| q_action | q_count | 5 | 492 |
| q_action | q_count | 1 | 464 |
| q_action | q_count | 0 | 290 |
| q_action | q_count | 4 | 674 |
| q_action | q_count | 3 | 342 |
| q_action | q_count | 2 | 396 |
| q_action | q_action | 5 | 884 |
| q_action | q_action | 4 | 171 |
| q_action | q_action | 3 | 98 |
| q_action | q_action | 1 | 54 |
| q_action | q_action | 2 | 84 |
| q_action | q_action | 0 | 82 |
| q_color | q_recognition | 5 | 1275 |
| q_color | q_recognition | 1 | 762 |
| q_color | q_recognition | 2 | 754 |
| q_color | q_recognition | 0 | 620 |
| q_color | q_recognition | 4 | 793 |
| q_color | q_recognition | 3 | 697 |
| q_color | q_recognition | 6 | 727 |
| q_color | q_location | 2 | 89 |
| q_color | q_location | 0 | 48 |
| q_color | q_location | 3 | 61 |
| q_color | q_location | 6 | 70 |
| q_color | q_location | 4 | 93 |
| q_color | q_location | 1 | 140 |
| q_color | q_location | 5 | 110 |
| q_color | q_judge | 5 | 1346 |
| q_color | q_judge | 1 | 1233 |
| q_color | q_judge | 2 | 1027 |
| q_color | q_judge | 4 | 1256 |
| q_color | q_judge | 3 | 827 |
| q_color | q_judge | 0 | 702 |
| q_color | q_judge | 6 | 803 |
| q_color | q_commonsense | 1 | 178 |
| q_color | q_commonsense | 5 | 245 |
| q_color | q_commonsense | 4 | 153 |
| q_color | q_commonsense | 0 | 103 |
| q_color | q_commonsense | 3 | 147 |
| q_color | q_commonsense | 6 | 138 |
| q_color | q_commonsense | 2 | 136 |
| q_color | q_count | 5 | 455 |
| q_color | q_count | 1 | 416 |
| q_color | q_count | 4 | 630 |
| q_color | q_count | 0 | 241 |
| q_color | q_count | 3 | 278 |
| q_color | q_count | 2 | 370 |
| q_color | q_count | 6 | 268 |
| q_color | q_action | 5 | 840 |
| q_color | q_action | 4 | 155 |
| q_color | q_action | 3 | 82 |
| q_color | q_action | 1 | 49 |
| q_color | q_action | 2 | 76 |
| q_color | q_action | 6 | 101 |
| q_color | q_action | 0 | 70 |
| q_color | q_color | 5 | 554 |
| q_color | q_color | 1 | 326 |
| q_color | q_color | 2 | 243 |
| q_color | q_color | 4 | 303 |
| q_color | q_color | 0 | 202 |
| q_color | q_color | 3 | 192 |
| q_color | q_color | 6 | 372 |
| q_type | q_recognition | 5 | 1262 |
| q_type | q_recognition | 1 | 590 |
| q_type | q_recognition | 2 | 577 |
| q_type | q_recognition | 0 | 471 |
| q_type | q_recognition | 4 | 756 |
| q_type | q_recognition | 3 | 551 |
| q_type | q_recognition | 6 | 630 |
| q_type | q_recognition | 7 | 791 |
| q_type | q_location | 2 | 77 |
| q_type | q_location | 0 | 47 |
| q_type | q_location | 3 | 46 |
| q_type | q_location | 7 | 65 |
| q_type | q_location | 6 | 61 |
| q_type | q_location | 4 | 85 |
| q_type | q_location | 1 | 126 |
| q_type | q_location | 5 | 104 |
| q_type | q_judge | 5 | 1328 |
| q_type | q_judge | 1 | 1056 |
| q_type | q_judge | 2 | 831 |
| q_type | q_judge | 7 | 924 |
| q_type | q_judge | 3 | 646 |
| q_type | q_judge | 0 | 528 |
| q_type | q_judge | 6 | 676 |
| q_type | q_judge | 4 | 1205 |
| q_type | q_commonsense | 1 | 140 |
| q_type | q_commonsense | 5 | 244 |
| q_type | q_commonsense | 7 | 174 |
| q_type | q_commonsense | 0 | 76 |
| q_type | q_commonsense | 3 | 120 |
| q_type | q_commonsense | 4 | 140 |
| q_type | q_commonsense | 6 | 110 |
| q_type | q_commonsense | 2 | 96 |
| q_type | q_count | 5 | 453 |
| q_type | q_count | 1 | 343 |
| q_type | q_count | 7 | 356 |
| q_type | q_count | 0 | 196 |
| q_type | q_count | 4 | 604 |
| q_type | q_count | 3 | 216 |
| q_type | q_count | 6 | 221 |
| q_type | q_count | 2 | 269 |
| q_type | q_action | 5 | 826 |
| q_type | q_action | 4 | 144 |
| q_type | q_action | 3 | 70 |
| q_type | q_action | 1 | 47 |
| q_type | q_action | 7 | 69 |
| q_type | q_action | 2 | 62 |
| q_type | q_action | 6 | 86 |
| q_type | q_action | 0 | 69 |
| q_type | q_color | 5 | 555 |
| q_type | q_color | 1 | 277 |
| q_type | q_color | 2 | 191 |
| q_type | q_color | 7 | 231 |
| q_type | q_color | 0 | 167 |
| q_type | q_color | 3 | 157 |
| q_type | q_color | 4 | 302 |
| q_type | q_color | 6 | 312 |
| q_type | q_type | 1 | 135 |
| q_type | q_type | 7 | 267 |
| q_type | q_type | 3 | 99 |
| q_type | q_type | 5 | 173 |
| q_type | q_type | 4 | 143 |
| q_type | q_type | 0 | 71 |
| q_type | q_type | 6 | 93 |
| q_type | q_type | 2 | 108 |
| q_subcategory | q_recognition | 5 | 1189 |
| q_subcategory | q_recognition | 1 | 538 |
| q_subcategory | q_recognition | 2 | 497 |
| q_subcategory | q_recognition | 0 | 377 |
| q_subcategory | q_recognition | 4 | 692 |
| q_subcategory | q_recognition | 3 | 493 |
| q_subcategory | q_recognition | 6 | 495 |
| q_subcategory | q_recognition | 7 | 747 |
| q_subcategory | q_recognition | 8 | 600 |
| q_subcategory | q_location | 2 | 63 |
| q_subcategory | q_location | 0 | 37 |
| q_subcategory | q_location | 8 | 65 |
| q_subcategory | q_location | 7 | 64 |
| q_subcategory | q_location | 6 | 49 |
| q_subcategory | q_location | 4 | 84 |
| q_subcategory | q_location | 1 | 118 |
| q_subcategory | q_location | 3 | 35 |
| q_subcategory | q_location | 5 | 96 |
| q_subcategory | q_judge | 8 | 742 |
| q_subcategory | q_judge | 1 | 939 |
| q_subcategory | q_judge | 5 | 1267 |
| q_subcategory | q_judge | 2 | 680 |
| q_subcategory | q_judge | 4 | 1128 |
| q_subcategory | q_judge | 3 | 593 |
| q_subcategory | q_judge | 0 | 431 |
| q_subcategory | q_judge | 6 | 578 |
| q_subcategory | q_judge | 7 | 836 |
| q_subcategory | q_commonsense | 1 | 123 |
| q_subcategory | q_commonsense | 8 | 117 |
| q_subcategory | q_commonsense | 4 | 127 |
| q_subcategory | q_commonsense | 0 | 65 |
| q_subcategory | q_commonsense | 3 | 116 |
| q_subcategory | q_commonsense | 5 | 229 |
| q_subcategory | q_commonsense | 7 | 153 |
| q_subcategory | q_commonsense | 6 | 93 |
| q_subcategory | q_commonsense | 2 | 77 |
| q_subcategory | q_count | 8 | 282 |
| q_subcategory | q_count | 1 | 313 |
| q_subcategory | q_count | 4 | 551 |
| q_subcategory | q_count | 0 | 156 |
| q_subcategory | q_count | 5 | 437 |
| q_subcategory | q_count | 3 | 203 |
| q_subcategory | q_count | 6 | 176 |
| q_subcategory | q_count | 7 | 321 |
| q_subcategory | q_count | 2 | 219 |
| q_subcategory | q_action | 5 | 801 |
| q_subcategory | q_action | 4 | 138 |
| q_subcategory | q_action | 3 | 61 |
| q_subcategory | q_action | 1 | 43 |
| q_subcategory | q_action | 7 | 67 |
| q_subcategory | q_action | 2 | 47 |
| q_subcategory | q_action | 6 | 71 |
| q_subcategory | q_action | 8 | 89 |
| q_subcategory | q_action | 0 | 56 |
| q_subcategory | q_color | 8 | 216 |
| q_subcategory | q_color | 1 | 252 |
| q_subcategory | q_color | 2 | 166 |
| q_subcategory | q_color | 4 | 270 |
| q_subcategory | q_color | 0 | 138 |
| q_subcategory | q_color | 3 | 144 |
| q_subcategory | q_color | 5 | 510 |
| q_subcategory | q_color | 7 | 228 |
| q_subcategory | q_color | 6 | 268 |
| q_subcategory | q_type | 1 | 120 |
| q_subcategory | q_type | 4 | 140 |
| q_subcategory | q_type | 3 | 93 |
| q_subcategory | q_type | 5 | 163 |
| q_subcategory | q_type | 7 | 250 |
| q_subcategory | q_type | 6 | 81 |
| q_subcategory | q_type | 2 | 97 |
| q_subcategory | q_type | 8 | 92 |
| q_subcategory | q_type | 0 | 53 |
| q_subcategory | q_subcategory | 5 | 326 |
| q_subcategory | q_subcategory | 8 | 202 |
| q_subcategory | q_subcategory | 2 | 125 |
| q_subcategory | q_subcategory | 4 | 157 |
| q_subcategory | q_subcategory | 3 | 113 |
| q_subcategory | q_subcategory | 6 | 117 |
| q_subcategory | q_subcategory | 1 | 131 |
| q_subcategory | q_subcategory | 7 | 156 |
| q_subcategory | q_subcategory | 0 | 89 |
| q_causal | q_recognition | 5 | 1132 |
| q_causal | q_recognition | 1 | 501 |
| q_causal | q_recognition | 2 | 460 |
| q_causal | q_recognition | 9 | 340 |
| q_causal | q_recognition | 4 | 623 |
| q_causal | q_recognition | 3 | 471 |
| q_causal | q_recognition | 6 | 440 |
| q_causal | q_recognition | 7 | 751 |
| q_causal | q_recognition | 0 | 367 |
| q_causal | q_recognition | 8 | 543 |
| q_causal | q_location | 2 | 60 |
| q_causal | q_location | 0 | 32 |
| q_causal | q_location | 8 | 65 |
| q_causal | q_location | 7 | 67 |
| q_causal | q_location | 6 | 46 |
| q_causal | q_location | 4 | 73 |
| q_causal | q_location | 1 | 116 |
| q_causal | q_location | 3 | 31 |
| q_causal | q_location | 9 | 27 |
| q_causal | q_location | 5 | 94 |
| q_causal | q_judge | 8 | 689 |
| q_causal | q_judge | 1 | 877 |
| q_causal | q_judge | 5 | 1180 |
| q_causal | q_judge | 2 | 641 |
| q_causal | q_judge | 9 | 449 |
| q_causal | q_judge | 3 | 563 |
| q_causal | q_judge | 6 | 488 |
| q_causal | q_judge | 4 | 1025 |
| q_causal | q_judge | 7 | 849 |
| q_causal | q_judge | 0 | 433 |
| q_causal | q_commonsense | 1 | 122 |
| q_causal | q_commonsense | 8 | 97 |
| q_causal | q_commonsense | 9 | 81 |
| q_causal | q_commonsense | 3 | 98 |
| q_causal | q_commonsense | 5 | 216 |
| q_causal | q_commonsense | 4 | 115 |
| q_causal | q_commonsense | 7 | 153 |
| q_causal | q_commonsense | 0 | 64 |
| q_causal | q_commonsense | 6 | 85 |
| q_causal | q_commonsense | 2 | 69 |
| q_causal | q_count | 8 | 258 |
| q_causal | q_count | 1 | 296 |
| q_causal | q_count | 9 | 146 |
| q_causal | q_count | 4 | 506 |
| q_causal | q_count | 5 | 418 |
| q_causal | q_count | 3 | 187 |
| q_causal | q_count | 6 | 160 |
| q_causal | q_count | 7 | 320 |
| q_causal | q_count | 2 | 212 |
| q_causal | q_count | 0 | 155 |
| q_causal | q_action | 5 | 773 |
| q_causal | q_action | 4 | 128 |
| q_causal | q_action | 3 | 55 |
| q_causal | q_action | 1 | 39 |
| q_causal | q_action | 7 | 59 |
| q_causal | q_action | 2 | 42 |
| q_causal | q_action | 6 | 54 |
| q_causal | q_action | 8 | 88 |
| q_causal | q_action | 0 | 47 |
| q_causal | q_action | 9 | 88 |
| q_causal | q_color | 8 | 192 |
| q_causal | q_color | 1 | 237 |
| q_causal | q_color | 2 | 152 |
| q_causal | q_color | 9 | 142 |
| q_causal | q_color | 3 | 138 |
| q_causal | q_color | 5 | 470 |
| q_causal | q_color | 7 | 234 |
| q_causal | q_color | 0 | 137 |
| q_causal | q_color | 6 | 239 |
| q_causal | q_color | 4 | 251 |
| q_causal | q_type | 1 | 111 |
| q_causal | q_type | 9 | 63 |
| q_causal | q_type | 3 | 87 |
| q_causal | q_type | 5 | 153 |
| q_causal | q_type | 7 | 245 |
| q_causal | q_type | 4 | 128 |
| q_causal | q_type | 6 | 73 |
| q_causal | q_type | 2 | 94 |
| q_causal | q_type | 8 | 81 |
| q_causal | q_type | 0 | 54 |
| q_causal | q_subcategory | 5 | 321 |
| q_causal | q_subcategory | 8 | 181 |
| q_causal | q_subcategory | 2 | 117 |
| q_causal | q_subcategory | 4 | 145 |
| q_causal | q_subcategory | 1 | 120 |
| q_causal | q_subcategory | 3 | 108 |
| q_causal | q_subcategory | 6 | 100 |
| q_causal | q_subcategory | 9 | 83 |
| q_causal | q_subcategory | 7 | 147 |
| q_causal | q_subcategory | 0 | 94 |
| q_causal | q_causal | 5 | 43 |
| q_causal | q_causal | 6 | 15 |
| q_causal | q_causal | 0 | 10 |
| q_causal | q_causal | 4 | 35 |
| q_causal | q_causal | 8 | 18 |
| q_causal | q_causal | 2 | 12 |
| q_causal | q_causal | 7 | 25 |
| q_causal | q_causal | 3 | 18 |
| q_causal | q_causal | 9 | 11 |
| q_causal | q_causal | 1 | 13 |

#### question

| Run | Subset | AP | Forget (max) | BWT (diagonal) |
| --- | --- | --- | --- | --- |
| question | all | 40.11 | 0.3266666667 | -0.2866666667 |

##### all

| Stage / evaluated task | q_recognition | q_location | q_judge | q_commonsense | q_count | q_action | q_color | q_type | q_subcategory | q_causal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| q_recognition | 30.36 | — | — | — | — | — | — | — | — | — |
| q_location | 30.39 | 22 | — | — | — | — | — | — | — | — |
| q_judge | 30.4 | 22 | 68.31 | — | — | — | — | — | — | — |
| q_commonsense | 30.35 | 22 | 68.33 | 67.23 | — | — | — | — | — | — |
| q_count | 30.29 | 22 | 68.33 | 67.23 | 37.61 | — | — | — | — | — |
| q_action | 29.46 | 22 | 67.97 | 67.26 | 37.61 | 51.44 | — | — | — | — |
| q_color | 29.54 | 22 | 67.97 | 67.26 | 37.61 | 51.54 | 48.61 | — | — | — |
| q_type | 29.29 | 22 | 67.87 | 67.26 | 37.61 | 51.57 | 48.61 | 26.24 | — | — |
| q_subcategory | 28.75 | 22 | 67.83 | 66.82 | 37.53 | 51.71 | 48.61 | 26.24 | 44.83 | — |
| q_causal | 28.69 | 22 | 67.95 | 66.74 | 37.53 | 51.49 | 48.61 | 26.24 | 44.8 | 7.05 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| q_recognition | -1.67 |
| q_location | 0 |
| q_judge | -0.36 |
| q_commonsense | -0.49 |
| q_count | -0.08 |
| q_action | 0.05 |
| q_color | 0 |
| q_type | 0 |
| q_subcategory | -0.03 |

| Stage | Question-weighted routing accuracy |
| --- | --- |
| q_recognition | 1 |
| q_location | 0.9961532297 |
| q_judge | 0.9982877987 |
| q_commonsense | 0.9920181656 |
| q_count | 0.9880751556 |
| q_action | 0.940206852 |
| q_color | 0.9378011177 |
| q_type | 0.9337148089 |
| q_subcategory | 0.8967800181 |
| q_causal | 0.8967222199 |

| Stage | Evaluated task | Expert | Question count |
| --- | --- | --- | --- |
| q_recognition | q_recognition | 0 | 5628 |
| q_location | q_recognition | 0 | 5606 |
| q_location | q_recognition | 1 | 22 |
| q_location | q_location | 1 | 609 |
| q_location | q_location | 0 | 2 |
| q_judge | q_recognition | 0 | 5607 |
| q_judge | q_recognition | 1 | 20 |
| q_judge | q_recognition | 2 | 1 |
| q_judge | q_location | 1 | 609 |
| q_judge | q_location | 0 | 2 |
| q_judge | q_judge | 2 | 7194 |
| q_commonsense | q_recognition | 0 | 5589 |
| q_commonsense | q_recognition | 1 | 20 |
| q_commonsense | q_recognition | 3 | 19 |
| q_commonsense | q_location | 1 | 606 |
| q_commonsense | q_location | 0 | 5 |
| q_commonsense | q_judge | 2 | 7125 |
| q_commonsense | q_judge | 3 | 69 |
| q_commonsense | q_commonsense | 3 | 1097 |
| q_commonsense | q_commonsense | 2 | 1 |
| q_commonsense | q_commonsense | 0 | 2 |
| q_count | q_recognition | 0 | 5562 |
| q_count | q_recognition | 1 | 20 |
| q_count | q_recognition | 4 | 27 |
| q_count | q_recognition | 3 | 18 |
| q_count | q_recognition | 2 | 1 |
| q_count | q_location | 1 | 606 |
| q_count | q_location | 0 | 5 |
| q_count | q_judge | 2 | 7125 |
| q_count | q_judge | 3 | 68 |
| q_count | q_judge | 4 | 1 |
| q_count | q_commonsense | 3 | 1097 |
| q_count | q_commonsense | 2 | 1 |
| q_count | q_commonsense | 0 | 2 |
| q_count | q_count | 4 | 2596 |
| q_count | q_count | 0 | 62 |
| q_action | q_recognition | 0 | 5305 |
| q_action | q_recognition | 1 | 25 |
| q_action | q_recognition | 5 | 249 |
| q_action | q_recognition | 4 | 29 |
| q_action | q_recognition | 3 | 20 |
| q_action | q_location | 1 | 605 |
| q_action | q_location | 0 | 6 |
| q_action | q_judge | 2 | 6521 |
| q_action | q_judge | 5 | 552 |
| q_action | q_judge | 3 | 110 |
| q_action | q_judge | 0 | 2 |
| q_action | q_judge | 4 | 9 |
| q_action | q_commonsense | 3 | 1097 |
| q_action | q_commonsense | 0 | 2 |
| q_action | q_commonsense | 5 | 1 |
| q_action | q_count | 4 | 2600 |
| q_action | q_count | 0 | 58 |
| q_action | q_action | 5 | 1326 |
| q_action | q_action | 2 | 26 |
| q_action | q_action | 0 | 21 |
| q_color | q_recognition | 0 | 5128 |
| q_color | q_recognition | 1 | 38 |
| q_color | q_recognition | 6 | 168 |
| q_color | q_recognition | 5 | 240 |
| q_color | q_recognition | 4 | 32 |
| q_color | q_recognition | 3 | 22 |
| q_color | q_location | 1 | 607 |
| q_color | q_location | 0 | 4 |
| q_color | q_judge | 2 | 6510 |
| q_color | q_judge | 5 | 553 |
| q_color | q_judge | 3 | 112 |
| q_color | q_judge | 0 | 3 |
| q_color | q_judge | 4 | 13 |
| q_color | q_judge | 6 | 3 |
| q_color | q_commonsense | 3 | 1098 |
| q_color | q_commonsense | 0 | 2 |
| q_color | q_count | 4 | 2608 |
| q_color | q_count | 0 | 49 |
| q_color | q_count | 5 | 1 |
| q_color | q_action | 5 | 1322 |
| q_color | q_action | 0 | 24 |
| q_color | q_action | 2 | 27 |
| q_color | q_color | 6 | 2192 |
| q_type | q_recognition | 0 | 4983 |
| q_type | q_recognition | 1 | 35 |
| q_type | q_recognition | 6 | 193 |
| q_type | q_recognition | 7 | 113 |
| q_type | q_recognition | 5 | 237 |
| q_type | q_recognition | 4 | 33 |
| q_type | q_recognition | 3 | 34 |
| q_type | q_location | 1 | 610 |
| q_type | q_location | 0 | 1 |
| q_type | q_judge | 2 | 6494 |
| q_type | q_judge | 5 | 554 |
| q_type | q_judge | 3 | 122 |
| q_type | q_judge | 0 | 2 |
| q_type | q_judge | 7 | 5 |
| q_type | q_judge | 4 | 14 |
| q_type | q_judge | 6 | 3 |
| q_type | q_commonsense | 3 | 1098 |
| q_type | q_commonsense | 0 | 2 |
| q_type | q_count | 4 | 2610 |
| q_type | q_count | 0 | 48 |
| q_type | q_action | 5 | 1321 |
| q_type | q_action | 0 | 26 |
| q_type | q_action | 2 | 24 |
| q_type | q_action | 6 | 2 |
| q_type | q_color | 6 | 2192 |
| q_type | q_type | 7 | 1089 |
| q_subcategory | q_recognition | 0 | 4629 |
| q_subcategory | q_recognition | 1 | 47 |
| q_subcategory | q_recognition | 6 | 218 |
| q_subcategory | q_recognition | 7 | 111 |
| q_subcategory | q_recognition | 5 | 240 |
| q_subcategory | q_recognition | 8 | 330 |
| q_subcategory | q_recognition | 4 | 34 |
| q_subcategory | q_recognition | 3 | 19 |
| q_subcategory | q_location | 1 | 610 |
| q_subcategory | q_location | 0 | 1 |
| q_subcategory | q_judge | 2 | 6494 |
| q_subcategory | q_judge | 5 | 548 |
| q_subcategory | q_judge | 3 | 63 |
| q_subcategory | q_judge | 8 | 63 |
| q_subcategory | q_judge | 7 | 5 |
| q_subcategory | q_judge | 0 | 1 |
| q_subcategory | q_judge | 4 | 14 |
| q_subcategory | q_judge | 6 | 6 |
| q_subcategory | q_commonsense | 3 | 1056 |
| q_subcategory | q_commonsense | 8 | 37 |
| q_subcategory | q_commonsense | 6 | 2 |
| q_subcategory | q_commonsense | 5 | 3 |
| q_subcategory | q_commonsense | 2 | 1 |
| q_subcategory | q_commonsense | 0 | 1 |
| q_subcategory | q_count | 4 | 2619 |
| q_subcategory | q_count | 0 | 33 |
| q_subcategory | q_count | 5 | 1 |
| q_subcategory | q_count | 6 | 1 |
| q_subcategory | q_count | 8 | 4 |
| q_subcategory | q_action | 5 | 1321 |
| q_subcategory | q_action | 0 | 20 |
| q_subcategory | q_action | 2 | 29 |
| q_subcategory | q_action | 6 | 2 |
| q_subcategory | q_action | 8 | 1 |
| q_subcategory | q_color | 6 | 2192 |
| q_subcategory | q_type | 7 | 1089 |
| q_subcategory | q_subcategory | 1 | 149 |
| q_subcategory | q_subcategory | 8 | 850 |
| q_subcategory | q_subcategory | 0 | 115 |
| q_subcategory | q_subcategory | 3 | 221 |
| q_subcategory | q_subcategory | 7 | 41 |
| q_subcategory | q_subcategory | 6 | 11 |
| q_subcategory | q_subcategory | 4 | 10 |
| q_subcategory | q_subcategory | 5 | 9 |
| q_subcategory | q_subcategory | 2 | 10 |
| q_causal | q_recognition | 0 | 4651 |
| q_causal | q_recognition | 1 | 47 |
| q_causal | q_recognition | 6 | 228 |
| q_causal | q_recognition | 7 | 113 |
| q_causal | q_recognition | 5 | 218 |
| q_causal | q_recognition | 8 | 315 |
| q_causal | q_recognition | 4 | 34 |
| q_causal | q_recognition | 3 | 17 |
| q_causal | q_recognition | 9 | 5 |
| q_causal | q_location | 1 | 610 |
| q_causal | q_location | 0 | 1 |
| q_causal | q_judge | 2 | 6498 |
| q_causal | q_judge | 5 | 517 |
| q_causal | q_judge | 3 | 87 |
| q_causal | q_judge | 8 | 63 |
| q_causal | q_judge | 4 | 16 |
| q_causal | q_judge | 7 | 5 |
| q_causal | q_judge | 0 | 1 |
| q_causal | q_judge | 6 | 6 |
| q_causal | q_judge | 9 | 1 |
| q_causal | q_commonsense | 3 | 1069 |
| q_causal | q_commonsense | 8 | 25 |
| q_causal | q_commonsense | 6 | 2 |
| q_causal | q_commonsense | 5 | 2 |
| q_causal | q_commonsense | 2 | 1 |
| q_causal | q_commonsense | 0 | 1 |
| q_causal | q_count | 4 | 2616 |
| q_causal | q_count | 0 | 35 |
| q_causal | q_count | 5 | 1 |
| q_causal | q_count | 6 | 2 |
| q_causal | q_count | 8 | 4 |
| q_causal | q_action | 5 | 1312 |
| q_causal | q_action | 2 | 34 |
| q_causal | q_action | 0 | 24 |
| q_causal | q_action | 6 | 2 |
| q_causal | q_action | 8 | 1 |
| q_causal | q_color | 6 | 2192 |
| q_causal | q_type | 7 | 1089 |
| q_causal | q_subcategory | 1 | 170 |
| q_causal | q_subcategory | 8 | 803 |
| q_causal | q_subcategory | 0 | 126 |
| q_causal | q_subcategory | 3 | 234 |
| q_causal | q_subcategory | 7 | 42 |
| q_causal | q_subcategory | 6 | 11 |
| q_causal | q_subcategory | 4 | 10 |
| q_causal | q_subcategory | 2 | 11 |
| q_causal | q_subcategory | 5 | 8 |
| q_causal | q_subcategory | 9 | 1 |
| q_causal | q_causal | 9 | 198 |
| q_causal | q_causal | 7 | 2 |

#### random

| Run | Subset | AP | Forget (max) | BWT (diagonal) |
| --- | --- | --- | --- | --- |
| random | all | 15.989 | 5.42 | -4.023333333 |

##### all

| Stage / evaluated task | q_recognition | q_location | q_judge | q_commonsense | q_count | q_action | q_color | q_type | q_subcategory | q_causal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| q_recognition | 30.36 | — | — | — | — | — | — | — | — | — |
| q_location | 16.93 | 20.82 | — | — | — | — | — | — | — | — |
| q_judge | 11.39 | 12.93 | 25.02 | — | — | — | — | — | — | — |
| q_commonsense | 8.55 | 11.24 | 34.68 | 34.42 | — | — | — | — | — | — |
| q_count | 6.56 | 7.81 | 27.7 | 28.35 | 13.81 | — | — | — | — | — |
| q_action | 7.44 | 7.4 | 33.92 | 35.26 | 11.28 | 26.62 | — | — | — | — |
| q_color | 6.4 | 5.78 | 28.59 | 30.94 | 10.11 | 22.07 | 15 | — | — | — |
| q_type | 7.56 | 7.46 | 24.7 | 25.43 | 9 | 19.81 | 15.86 | 8.65 | — | — |
| q_subcategory | 8.1 | 8.67 | 30.01 | 28.78 | 10.77 | 23.28 | 16.35 | 9.37 | 19 | — |
| q_causal | 7.49 | 7.97 | 30.19 | 33.3 | 9.38 | 24.16 | 15.46 | 9.75 | 19.79 | 2.4 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| q_recognition | -22.87 |
| q_location | -12.85 |
| q_judge | 5.17 |
| q_commonsense | -1.12 |
| q_count | -4.43 |
| q_action | -2.46 |
| q_color | 0.46 |
| q_type | 1.1 |
| q_subcategory | 0.79 |

| Stage | Question-weighted routing accuracy |
| --- | --- |
| q_recognition | 1 |
| q_location | 0.4992787306 |
| q_judge | 0.3318692772 |
| q_commonsense | 0.2483313837 |
| q_count | 0.1981269269 |
| q_action | 0.1672592114 |
| q_color | 0.140489497 |
| q_type | 0.1251544976 |
| q_subcategory | 0.1121189975 |
| q_causal | 0.09999573761 |

| Stage | Evaluated task | Expert | Question count |
| --- | --- | --- | --- |
| q_recognition | q_recognition | 0 | 5628 |
| q_location | q_recognition | 0 | 2813 |
| q_location | q_recognition | 1 | 2815 |
| q_location | q_location | 0 | 309 |
| q_location | q_location | 1 | 302 |
| q_judge | q_recognition | 2 | 1917 |
| q_judge | q_recognition | 1 | 1905 |
| q_judge | q_recognition | 0 | 1806 |
| q_judge | q_location | 2 | 221 |
| q_judge | q_location | 1 | 204 |
| q_judge | q_location | 0 | 186 |
| q_judge | q_judge | 2 | 2448 |
| q_judge | q_judge | 1 | 2429 |
| q_judge | q_judge | 0 | 2317 |
| q_commonsense | q_recognition | 2 | 1373 |
| q_commonsense | q_recognition | 0 | 1440 |
| q_commonsense | q_recognition | 3 | 1421 |
| q_commonsense | q_recognition | 1 | 1394 |
| q_commonsense | q_location | 2 | 155 |
| q_commonsense | q_location | 0 | 154 |
| q_commonsense | q_location | 3 | 140 |
| q_commonsense | q_location | 1 | 162 |
| q_commonsense | q_judge | 2 | 1749 |
| q_commonsense | q_judge | 0 | 1846 |
| q_commonsense | q_judge | 3 | 1811 |
| q_commonsense | q_judge | 1 | 1788 |
| q_commonsense | q_commonsense | 2 | 272 |
| q_commonsense | q_commonsense | 0 | 276 |
| q_commonsense | q_commonsense | 3 | 258 |
| q_commonsense | q_commonsense | 1 | 294 |
| q_count | q_recognition | 2 | 1132 |
| q_count | q_recognition | 1 | 1099 |
| q_count | q_recognition | 4 | 1191 |
| q_count | q_recognition | 3 | 1142 |
| q_count | q_recognition | 0 | 1064 |
| q_count | q_location | 2 | 111 |
| q_count | q_location | 1 | 112 |
| q_count | q_location | 4 | 123 |
| q_count | q_location | 3 | 137 |
| q_count | q_location | 0 | 128 |
| q_count | q_judge | 2 | 1444 |
| q_count | q_judge | 1 | 1462 |
| q_count | q_judge | 4 | 1477 |
| q_count | q_judge | 3 | 1432 |
| q_count | q_judge | 0 | 1379 |
| q_count | q_commonsense | 2 | 212 |
| q_count | q_commonsense | 1 | 196 |
| q_count | q_commonsense | 4 | 237 |
| q_count | q_commonsense | 3 | 229 |
| q_count | q_commonsense | 0 | 226 |
| q_count | q_count | 2 | 529 |
| q_count | q_count | 1 | 497 |
| q_count | q_count | 4 | 557 |
| q_count | q_count | 3 | 544 |
| q_count | q_count | 0 | 531 |
| q_action | q_recognition | 2 | 958 |
| q_action | q_recognition | 4 | 960 |
| q_action | q_recognition | 3 | 911 |
| q_action | q_recognition | 0 | 895 |
| q_action | q_recognition | 5 | 959 |
| q_action | q_recognition | 1 | 945 |
| q_action | q_location | 2 | 123 |
| q_action | q_location | 4 | 96 |
| q_action | q_location | 3 | 96 |
| q_action | q_location | 0 | 90 |
| q_action | q_location | 5 | 98 |
| q_action | q_location | 1 | 108 |
| q_action | q_judge | 2 | 1235 |
| q_action | q_judge | 4 | 1230 |
| q_action | q_judge | 3 | 1187 |
| q_action | q_judge | 0 | 1130 |
| q_action | q_judge | 5 | 1213 |
| q_action | q_judge | 1 | 1199 |
| q_action | q_commonsense | 2 | 197 |
| q_action | q_commonsense | 4 | 183 |
| q_action | q_commonsense | 3 | 174 |
| q_action | q_commonsense | 0 | 168 |
| q_action | q_commonsense | 5 | 189 |
| q_action | q_commonsense | 1 | 189 |
| q_action | q_count | 2 | 435 |
| q_action | q_count | 4 | 462 |
| q_action | q_count | 3 | 432 |
| q_action | q_count | 0 | 424 |
| q_action | q_count | 5 | 469 |
| q_action | q_count | 1 | 436 |
| q_action | q_action | 2 | 237 |
| q_action | q_action | 4 | 239 |
| q_action | q_action | 3 | 222 |
| q_action | q_action | 0 | 214 |
| q_action | q_action | 5 | 231 |
| q_action | q_action | 1 | 230 |
| q_color | q_recognition | 3 | 829 |
| q_color | q_recognition | 0 | 792 |
| q_color | q_recognition | 2 | 756 |
| q_color | q_recognition | 6 | 785 |
| q_color | q_recognition | 5 | 812 |
| q_color | q_recognition | 1 | 809 |
| q_color | q_recognition | 4 | 845 |
| q_color | q_location | 3 | 74 |
| q_color | q_location | 0 | 92 |
| q_color | q_location | 2 | 87 |
| q_color | q_location | 6 | 97 |
| q_color | q_location | 5 | 90 |
| q_color | q_location | 1 | 73 |
| q_color | q_location | 4 | 98 |
| q_color | q_judge | 3 | 1037 |
| q_color | q_judge | 0 | 1026 |
| q_color | q_judge | 2 | 974 |
| q_color | q_judge | 6 | 998 |
| q_color | q_judge | 5 | 1038 |
| q_color | q_judge | 1 | 1036 |
| q_color | q_judge | 4 | 1085 |
| q_color | q_commonsense | 3 | 157 |
| q_color | q_commonsense | 0 | 163 |
| q_color | q_commonsense | 2 | 154 |
| q_color | q_commonsense | 6 | 157 |
| q_color | q_commonsense | 5 | 159 |
| q_color | q_commonsense | 1 | 139 |
| q_color | q_commonsense | 4 | 171 |
| q_color | q_count | 3 | 390 |
| q_color | q_count | 0 | 371 |
| q_color | q_count | 2 | 353 |
| q_color | q_count | 6 | 385 |
| q_color | q_count | 5 | 388 |
| q_color | q_count | 1 | 367 |
| q_color | q_count | 4 | 404 |
| q_color | q_action | 3 | 200 |
| q_color | q_action | 0 | 201 |
| q_color | q_action | 2 | 184 |
| q_color | q_action | 6 | 200 |
| q_color | q_action | 5 | 206 |
| q_color | q_action | 1 | 177 |
| q_color | q_action | 4 | 205 |
| q_color | q_color | 3 | 316 |
| q_color | q_color | 0 | 319 |
| q_color | q_color | 2 | 296 |
| q_color | q_color | 6 | 310 |
| q_color | q_color | 5 | 319 |
| q_color | q_color | 1 | 307 |
| q_color | q_color | 4 | 325 |
| q_type | q_recognition | 2 | 696 |
| q_type | q_recognition | 4 | 710 |
| q_type | q_recognition | 3 | 662 |
| q_type | q_recognition | 1 | 743 |
| q_type | q_recognition | 0 | 730 |
| q_type | q_recognition | 6 | 677 |
| q_type | q_recognition | 7 | 759 |
| q_type | q_recognition | 5 | 651 |
| q_type | q_location | 2 | 74 |
| q_type | q_location | 4 | 77 |
| q_type | q_location | 3 | 68 |
| q_type | q_location | 1 | 79 |
| q_type | q_location | 0 | 77 |
| q_type | q_location | 6 | 81 |
| q_type | q_location | 7 | 72 |
| q_type | q_location | 5 | 83 |
| q_type | q_judge | 2 | 869 |
| q_type | q_judge | 4 | 908 |
| q_type | q_judge | 3 | 864 |
| q_type | q_judge | 1 | 930 |
| q_type | q_judge | 0 | 938 |
| q_type | q_judge | 6 | 880 |
| q_type | q_judge | 7 | 947 |
| q_type | q_judge | 5 | 858 |
| q_type | q_commonsense | 2 | 129 |
| q_type | q_commonsense | 4 | 148 |
| q_type | q_commonsense | 3 | 122 |
| q_type | q_commonsense | 1 | 148 |
| q_type | q_commonsense | 0 | 128 |
| q_type | q_commonsense | 6 | 143 |
| q_type | q_commonsense | 7 | 136 |
| q_type | q_commonsense | 5 | 146 |
| q_type | q_count | 2 | 331 |
| q_type | q_count | 4 | 351 |
| q_type | q_count | 3 | 309 |
| q_type | q_count | 1 | 342 |
| q_type | q_count | 0 | 315 |
| q_type | q_count | 6 | 324 |
| q_type | q_count | 7 | 368 |
| q_type | q_count | 5 | 318 |
| q_type | q_action | 2 | 172 |
| q_type | q_action | 4 | 178 |
| q_type | q_action | 3 | 153 |
| q_type | q_action | 1 | 182 |
| q_type | q_action | 0 | 162 |
| q_type | q_action | 6 | 178 |
| q_type | q_action | 7 | 172 |
| q_type | q_action | 5 | 176 |
| q_type | q_color | 2 | 266 |
| q_type | q_color | 4 | 290 |
| q_type | q_color | 3 | 258 |
| q_type | q_color | 1 | 281 |
| q_type | q_color | 0 | 260 |
| q_type | q_color | 6 | 272 |
| q_type | q_color | 7 | 302 |
| q_type | q_color | 5 | 263 |
| q_type | q_type | 2 | 126 |
| q_type | q_type | 4 | 148 |
| q_type | q_type | 3 | 120 |
| q_type | q_type | 1 | 146 |
| q_type | q_type | 0 | 128 |
| q_type | q_type | 6 | 141 |
| q_type | q_type | 7 | 135 |
| q_type | q_type | 5 | 145 |
| q_subcategory | q_recognition | 2 | 673 |
| q_subcategory | q_recognition | 4 | 616 |
| q_subcategory | q_recognition | 7 | 631 |
| q_subcategory | q_recognition | 3 | 592 |
| q_subcategory | q_recognition | 0 | 617 |
| q_subcategory | q_recognition | 8 | 605 |
| q_subcategory | q_recognition | 1 | 658 |
| q_subcategory | q_recognition | 6 | 597 |
| q_subcategory | q_recognition | 5 | 639 |
| q_subcategory | q_location | 2 | 77 |
| q_subcategory | q_location | 4 | 63 |
| q_subcategory | q_location | 7 | 71 |
| q_subcategory | q_location | 3 | 54 |
| q_subcategory | q_location | 0 | 69 |
| q_subcategory | q_location | 8 | 78 |
| q_subcategory | q_location | 1 | 70 |
| q_subcategory | q_location | 6 | 63 |
| q_subcategory | q_location | 5 | 66 |
| q_subcategory | q_judge | 2 | 857 |
| q_subcategory | q_judge | 4 | 797 |
| q_subcategory | q_judge | 7 | 795 |
| q_subcategory | q_judge | 3 | 749 |
| q_subcategory | q_judge | 0 | 801 |
| q_subcategory | q_judge | 8 | 777 |
| q_subcategory | q_judge | 1 | 837 |
| q_subcategory | q_judge | 6 | 767 |
| q_subcategory | q_judge | 5 | 814 |
| q_subcategory | q_commonsense | 2 | 139 |
| q_subcategory | q_commonsense | 4 | 134 |
| q_subcategory | q_commonsense | 7 | 117 |
| q_subcategory | q_commonsense | 3 | 103 |
| q_subcategory | q_commonsense | 0 | 121 |
| q_subcategory | q_commonsense | 8 | 124 |
| q_subcategory | q_commonsense | 1 | 121 |
| q_subcategory | q_commonsense | 6 | 118 |
| q_subcategory | q_commonsense | 5 | 123 |
| q_subcategory | q_count | 2 | 315 |
| q_subcategory | q_count | 4 | 301 |
| q_subcategory | q_count | 7 | 282 |
| q_subcategory | q_count | 3 | 265 |
| q_subcategory | q_count | 0 | 303 |
| q_subcategory | q_count | 8 | 283 |
| q_subcategory | q_count | 1 | 315 |
| q_subcategory | q_count | 6 | 288 |
| q_subcategory | q_count | 5 | 306 |
| q_subcategory | q_action | 2 | 173 |
| q_subcategory | q_action | 4 | 156 |
| q_subcategory | q_action | 7 | 154 |
| q_subcategory | q_action | 3 | 145 |
| q_subcategory | q_action | 0 | 146 |
| q_subcategory | q_action | 8 | 152 |
| q_subcategory | q_action | 1 | 159 |
| q_subcategory | q_action | 6 | 145 |
| q_subcategory | q_action | 5 | 143 |
| q_subcategory | q_color | 2 | 256 |
| q_subcategory | q_color | 4 | 254 |
| q_subcategory | q_color | 7 | 235 |
| q_subcategory | q_color | 3 | 221 |
| q_subcategory | q_color | 0 | 239 |
| q_subcategory | q_color | 8 | 233 |
| q_subcategory | q_color | 1 | 259 |
| q_subcategory | q_color | 6 | 243 |
| q_subcategory | q_color | 5 | 252 |
| q_subcategory | q_type | 2 | 135 |
| q_subcategory | q_type | 4 | 131 |
| q_subcategory | q_type | 7 | 117 |
| q_subcategory | q_type | 3 | 102 |
| q_subcategory | q_type | 0 | 120 |
| q_subcategory | q_type | 8 | 123 |
| q_subcategory | q_type | 1 | 121 |
| q_subcategory | q_type | 6 | 118 |
| q_subcategory | q_type | 5 | 122 |
| q_subcategory | q_subcategory | 2 | 180 |
| q_subcategory | q_subcategory | 4 | 160 |
| q_subcategory | q_subcategory | 7 | 159 |
| q_subcategory | q_subcategory | 3 | 146 |
| q_subcategory | q_subcategory | 0 | 148 |
| q_subcategory | q_subcategory | 8 | 157 |
| q_subcategory | q_subcategory | 1 | 163 |
| q_subcategory | q_subcategory | 6 | 153 |
| q_subcategory | q_subcategory | 5 | 150 |
| q_causal | q_recognition | 2 | 564 |
| q_causal | q_recognition | 6 | 547 |
| q_causal | q_recognition | 4 | 597 |
| q_causal | q_recognition | 3 | 586 |
| q_causal | q_recognition | 0 | 549 |
| q_causal | q_recognition | 7 | 568 |
| q_causal | q_recognition | 8 | 556 |
| q_causal | q_recognition | 5 | 515 |
| q_causal | q_recognition | 9 | 594 |
| q_causal | q_recognition | 1 | 552 |
| q_causal | q_location | 2 | 55 |
| q_causal | q_location | 6 | 55 |
| q_causal | q_location | 4 | 59 |
| q_causal | q_location | 3 | 70 |
| q_causal | q_location | 0 | 73 |
| q_causal | q_location | 7 | 56 |
| q_causal | q_location | 8 | 67 |
| q_causal | q_location | 5 | 55 |
| q_causal | q_location | 9 | 64 |
| q_causal | q_location | 1 | 57 |
| q_causal | q_judge | 2 | 727 |
| q_causal | q_judge | 6 | 720 |
| q_causal | q_judge | 4 | 743 |
| q_causal | q_judge | 3 | 730 |
| q_causal | q_judge | 0 | 703 |
| q_causal | q_judge | 7 | 717 |
| q_causal | q_judge | 8 | 702 |
| q_causal | q_judge | 5 | 676 |
| q_causal | q_judge | 9 | 734 |
| q_causal | q_judge | 1 | 742 |
| q_causal | q_commonsense | 2 | 106 |
| q_causal | q_commonsense | 6 | 99 |
| q_causal | q_commonsense | 4 | 114 |
| q_causal | q_commonsense | 3 | 119 |
| q_causal | q_commonsense | 0 | 119 |
| q_causal | q_commonsense | 7 | 106 |
| q_causal | q_commonsense | 8 | 110 |
| q_causal | q_commonsense | 5 | 107 |
| q_causal | q_commonsense | 9 | 123 |
| q_causal | q_commonsense | 1 | 97 |
| q_causal | q_count | 2 | 257 |
| q_causal | q_count | 6 | 257 |
| q_causal | q_count | 4 | 281 |
| q_causal | q_count | 3 | 291 |
| q_causal | q_count | 0 | 273 |
| q_causal | q_count | 7 | 272 |
| q_causal | q_count | 8 | 253 |
| q_causal | q_count | 5 | 258 |
| q_causal | q_count | 9 | 276 |
| q_causal | q_count | 1 | 240 |
| q_causal | q_action | 2 | 137 |
| q_causal | q_action | 6 | 125 |
| q_causal | q_action | 4 | 145 |
| q_causal | q_action | 3 | 147 |
| q_causal | q_action | 0 | 145 |
| q_causal | q_action | 7 | 130 |
| q_causal | q_action | 8 | 138 |
| q_causal | q_action | 5 | 132 |
| q_causal | q_action | 9 | 154 |
| q_causal | q_action | 1 | 120 |
| q_causal | q_color | 2 | 207 |
| q_causal | q_color | 6 | 212 |
| q_causal | q_color | 4 | 228 |
| q_causal | q_color | 3 | 235 |
| q_causal | q_color | 0 | 224 |
| q_causal | q_color | 7 | 225 |
| q_causal | q_color | 8 | 217 |
| q_causal | q_color | 5 | 209 |
| q_causal | q_color | 9 | 234 |
| q_causal | q_color | 1 | 201 |
| q_causal | q_type | 2 | 106 |
| q_causal | q_type | 6 | 97 |
| q_causal | q_type | 4 | 113 |
| q_causal | q_type | 3 | 118 |
| q_causal | q_type | 0 | 119 |
| q_causal | q_type | 7 | 105 |
| q_causal | q_type | 8 | 108 |
| q_causal | q_type | 5 | 106 |
| q_causal | q_type | 9 | 121 |
| q_causal | q_type | 1 | 96 |
| q_causal | q_subcategory | 2 | 141 |
| q_causal | q_subcategory | 6 | 134 |
| q_causal | q_subcategory | 4 | 148 |
| q_causal | q_subcategory | 3 | 150 |
| q_causal | q_subcategory | 0 | 155 |
| q_causal | q_subcategory | 7 | 130 |
| q_causal | q_subcategory | 8 | 141 |
| q_causal | q_subcategory | 5 | 136 |
| q_causal | q_subcategory | 9 | 157 |
| q_causal | q_subcategory | 1 | 124 |
| q_causal | q_causal | 2 | 17 |
| q_causal | q_causal | 6 | 24 |
| q_causal | q_causal | 4 | 20 |
| q_causal | q_causal | 3 | 20 |
| q_causal | q_causal | 0 | 18 |
| q_causal | q_causal | 7 | 15 |
| q_causal | q_causal | 8 | 21 |
| q_causal | q_causal | 5 | 19 |
| q_causal | q_causal | 9 | 23 |
| q_causal | q_causal | 1 | 23 |

#### uniform

| Run | Subset | AP | Forget (max) | BWT (diagonal) |
| --- | --- | --- | --- | --- |
| uniform | all | 23.59 | 5.247777778 | -3.936666667 |

##### all

| Stage / evaluated task | q_recognition | q_location | q_judge | q_commonsense | q_count | q_action | q_color | q_type | q_subcategory | q_causal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| q_recognition | 30.36 | — | — | — | — | — | — | — | — | — |
| q_location | 18.32 | 16.17 | — | — | — | — | — | — | — | — |
| q_judge | 8.67 | 9.79 | 55.92 | — | — | — | — | — | — | — |
| q_commonsense | 1.82 | 1.59 | 62.32 | 67.25 | — | — | — | — | — | — |
| q_count | 1.21 | 2.41 | 60.92 | 67.26 | 2.91 | — | — | — | — | — |
| q_action | 1.18 | 2.26 | 61.55 | 67.69 | 0.8 | 38.67 | — | — | — | — |
| q_color | 1.35 | 1.96 | 62.12 | 67.46 | 0.79 | 38.75 | 24.35 | — | — | — |
| q_type | 1.96 | 1.28 | 61.89 | 65.36 | 1.4 | 40.32 | 25.68 | 1.83 | — | — |
| q_subcategory | 2.7 | 1.57 | 62.01 | 66.71 | 1.85 | 40.03 | 26.51 | 2.98 | 24.92 | — |
| q_causal | 2.48 | 1.57 | 62.05 | 66.64 | 0.71 | 39.75 | 27.42 | 1.83 | 24.5 | 8.95 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| q_recognition | -27.88 |
| q_location | -14.6 |
| q_judge | 6.13 |
| q_commonsense | -0.61 |
| q_count | -2.2 |
| q_action | 1.08 |
| q_color | 3.07 |
| q_type | 0 |
| q_subcategory | -0.42 |

| Stage | Question-weighted routing accuracy |
| --- | --- |
| q_recognition | 0 |
| q_location | 0 |
| q_judge | 0 |
| q_commonsense | 0 |
| q_count | 0 |
| q_action | 0 |
| q_color | 0 |
| q_type | 0 |
| q_subcategory | 0 |
| q_causal | 0 |

| Stage | Evaluated task | Expert | Question count |
| --- | --- | --- | --- |
| q_recognition | q_recognition | -1 | 5628 |
| q_location | q_recognition | -1 | 5628 |
| q_location | q_location | -1 | 611 |
| q_judge | q_recognition | -1 | 5628 |
| q_judge | q_location | -1 | 611 |
| q_judge | q_judge | -1 | 7194 |
| q_commonsense | q_recognition | -1 | 5628 |
| q_commonsense | q_location | -1 | 611 |
| q_commonsense | q_judge | -1 | 7194 |
| q_commonsense | q_commonsense | -1 | 1100 |
| q_count | q_recognition | -1 | 5628 |
| q_count | q_location | -1 | 611 |
| q_count | q_judge | -1 | 7194 |
| q_count | q_commonsense | -1 | 1100 |
| q_count | q_count | -1 | 2658 |
| q_action | q_recognition | -1 | 5628 |
| q_action | q_location | -1 | 611 |
| q_action | q_judge | -1 | 7194 |
| q_action | q_commonsense | -1 | 1100 |
| q_action | q_count | -1 | 2658 |
| q_action | q_action | -1 | 1373 |
| q_color | q_recognition | -1 | 5628 |
| q_color | q_location | -1 | 611 |
| q_color | q_judge | -1 | 7194 |
| q_color | q_commonsense | -1 | 1100 |
| q_color | q_count | -1 | 2658 |
| q_color | q_action | -1 | 1373 |
| q_color | q_color | -1 | 2192 |
| q_type | q_recognition | -1 | 5628 |
| q_type | q_location | -1 | 611 |
| q_type | q_judge | -1 | 7194 |
| q_type | q_commonsense | -1 | 1100 |
| q_type | q_count | -1 | 2658 |
| q_type | q_action | -1 | 1373 |
| q_type | q_color | -1 | 2192 |
| q_type | q_type | -1 | 1089 |
| q_subcategory | q_recognition | -1 | 5628 |
| q_subcategory | q_location | -1 | 611 |
| q_subcategory | q_judge | -1 | 7194 |
| q_subcategory | q_commonsense | -1 | 1100 |
| q_subcategory | q_count | -1 | 2658 |
| q_subcategory | q_action | -1 | 1373 |
| q_subcategory | q_color | -1 | 2192 |
| q_subcategory | q_type | -1 | 1089 |
| q_subcategory | q_subcategory | -1 | 1416 |
| q_causal | q_recognition | -1 | 5628 |
| q_causal | q_location | -1 | 611 |
| q_causal | q_judge | -1 | 7194 |
| q_causal | q_commonsense | -1 | 1100 |
| q_causal | q_count | -1 | 2658 |
| q_causal | q_action | -1 | 1373 |
| q_causal | q_color | -1 | 2192 |
| q_causal | q_type | -1 | 1089 |
| q_causal | q_subcategory | -1 | 1416 |
| q_causal | q_causal | -1 | 200 |

### A-ABL-VQA-G1 (routing)

#### native

| Run | Subset | AP | Forget (max) | BWT (diagonal) |
| --- | --- | --- | --- | --- |
| native | all | 37.217 | 0.4411111111 | -0.4222222222 |
| native | novel | 37.44777778 | 0.15125 | -0.12375 |
| native | seen | 38.88666667 | 0.21375 | -0.1375 |

##### all

| Stage / evaluated task | q_recognition | q_location | q_judge | q_commonsense | q_count | q_action | q_color | q_type | q_subcategory | q_causal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| q_recognition | 30.36 | — | — | — | — | — | — | — | — | — |
| q_location | 30.32 | 18.4 | — | — | — | — | — | — | — | — |
| q_judge | 30.38 | 18.4 | 68.08 | — | — | — | — | — | — | — |
| q_commonsense | 30.28 | 18.38 | 67.96 | 66.46 | — | — | — | — | — | — |
| q_count | 30.29 | 18.4 | 67.94 | 66.46 | 36.73 | — | — | — | — | — |
| q_action | 29.01 | 18.4 | 67.61 | 66.49 | 36.69 | 47.38 | — | — | — | — |
| q_color | 28.7 | 18.4 | 67.54 | 66.4 | 36.73 | 47.22 | 43.57 | — | — | — |
| q_type | 28.36 | 18.23 | 67.48 | 66.31 | 36.73 | 47.19 | 43.57 | 19.03 | — | — |
| q_subcategory | 27.53 | 18.23 | 67.54 | 66.61 | 36.69 | 47.27 | 43.57 | 19.03 | 40.06 | — |
| q_causal | 27.47 | 18.23 | 67.51 | 66.4 | 36.73 | 47.17 | 43.57 | 19.03 | 40.16 | 5.9 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| q_recognition | -2.89 |
| q_location | -0.17 |
| q_judge | -0.57 |
| q_commonsense | -0.06 |
| q_count | 0 |
| q_action | -0.21 |
| q_color | 0 |
| q_type | 0 |
| q_subcategory | 0.1 |

##### novel

| Stage / evaluated task | q_recognition | q_location | q_judge | q_commonsense | q_count | q_action | q_color | q_type | q_subcategory | q_causal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| q_recognition | — | — | — | — | — | — | — | — | — | — |
| q_location | — | 15.48 | — | — | — | — | — | — | — | — |
| q_judge | — | 15.48 | 66.25 | — | — | — | — | — | — | — |
| q_commonsense | — | 15.48 | 66.01 | 68.33 | — | — | — | — | — | — |
| q_count | — | 15.48 | 66.07 | 68.33 | 35.66 | — | — | — | — | — |
| q_action | — | 15.48 | 65.79 | 68.33 | 35.66 | 44.78 | — | — | — | — |
| q_color | — | 15.48 | 65.62 | 68.07 | 35.76 | 44.65 | 41.68 | — | — | — |
| q_type | — | 15 | 65.69 | 67.81 | 35.76 | 44.65 | 41.68 | 19.14 | — | — |
| q_subcategory | — | 15 | 65.6 | 67.63 | 35.66 | 44.9 | 41.68 | 19.14 | 39.17 | — |
| q_causal | — | 15 | 65.43 | 68.07 | 35.76 | 44.99 | 41.68 | 19.14 | 39.43 | 7.53 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| q_location | -0.48 |
| q_judge | -0.82 |
| q_commonsense | -0.26 |
| q_count | 0.1 |
| q_action | 0.21 |
| q_color | 0 |
| q_type | 0 |
| q_subcategory | 0.26 |

##### seen

| Stage / evaluated task | q_recognition | q_location | q_judge | q_commonsense | q_count | q_action | q_color | q_type | q_subcategory | q_causal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| q_recognition | — | — | — | — | — | — | — | — | — | — |
| q_location | — | 19.92 | — | — | — | — | — | — | — | — |
| q_judge | — | 19.92 | 69.11 | — | — | — | — | — | — | — |
| q_commonsense | — | 19.9 | 69.06 | 65.44 | — | — | — | — | — | — |
| q_count | — | 19.92 | 69 | 65.44 | 37.33 | — | — | — | — | — |
| q_action | — | 19.92 | 68.64 | 65.49 | 37.27 | 50.01 | — | — | — | — |
| q_color | — | 19.92 | 68.62 | 65.49 | 37.27 | 49.82 | 44.76 | — | — | — |
| q_type | — | 19.92 | 68.49 | 65.49 | 37.27 | 49.76 | 44.76 | 18.97 | — | — |
| q_subcategory | — | 19.92 | 68.63 | 66.05 | 37.27 | 49.68 | 44.76 | 18.97 | 40.66 | — |
| q_causal | — | 19.92 | 68.67 | 65.49 | 37.27 | 49.38 | 44.76 | 18.97 | 40.64 | 4.88 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| q_location | 0 |
| q_judge | -0.44 |
| q_commonsense | 0.05 |
| q_count | -0.06 |
| q_action | -0.63 |
| q_color | 0 |
| q_type | 0 |
| q_subcategory | -0.02 |

| Stage | Question-weighted routing accuracy |
| --- | --- |
| q_recognition | 1 |
| q_location | 0.9953518192 |
| q_judge | 0.9982133552 |
| q_commonsense | 0.9902291337 |
| q_count | 0.9860392066 |
| q_action | 0.9388062917 |
| q_color | 0.9358257853 |
| q_type | 0.931700618 |
| q_subcategory | 0.8943725549 |
| q_causal | 0.8945483995 |

| Stage | Evaluated task | Expert | Question count |
| --- | --- | --- | --- |
| q_recognition | q_recognition | 0 | 5628 |
| q_location | q_recognition | 0 | 5601 |
| q_location | q_recognition | 1 | 27 |
| q_location | q_location | 1 | 609 |
| q_location | q_location | 0 | 2 |
| q_judge | q_recognition | 0 | 5606 |
| q_judge | q_recognition | 1 | 21 |
| q_judge | q_recognition | 2 | 1 |
| q_judge | q_location | 1 | 609 |
| q_judge | q_location | 0 | 2 |
| q_judge | q_judge | 2 | 7194 |
| q_commonsense | q_recognition | 0 | 5585 |
| q_commonsense | q_recognition | 1 | 21 |
| q_commonsense | q_recognition | 3 | 22 |
| q_commonsense | q_location | 1 | 607 |
| q_commonsense | q_location | 0 | 4 |
| q_commonsense | q_judge | 2 | 7101 |
| q_commonsense | q_judge | 3 | 92 |
| q_commonsense | q_judge | 0 | 1 |
| q_commonsense | q_commonsense | 3 | 1098 |
| q_commonsense | q_commonsense | 2 | 1 |
| q_commonsense | q_commonsense | 0 | 1 |
| q_count | q_recognition | 0 | 5555 |
| q_count | q_recognition | 1 | 21 |
| q_count | q_recognition | 4 | 29 |
| q_count | q_recognition | 3 | 21 |
| q_count | q_recognition | 2 | 2 |
| q_count | q_location | 1 | 609 |
| q_count | q_location | 0 | 2 |
| q_count | q_judge | 2 | 7093 |
| q_count | q_judge | 3 | 98 |
| q_count | q_judge | 4 | 3 |
| q_count | q_commonsense | 3 | 1098 |
| q_count | q_commonsense | 2 | 1 |
| q_count | q_commonsense | 0 | 1 |
| q_count | q_count | 4 | 2596 |
| q_count | q_count | 0 | 62 |
| q_action | q_recognition | 0 | 5306 |
| q_action | q_recognition | 1 | 25 |
| q_action | q_recognition | 5 | 241 |
| q_action | q_recognition | 4 | 30 |
| q_action | q_recognition | 3 | 26 |
| q_action | q_location | 1 | 609 |
| q_action | q_location | 0 | 2 |
| q_action | q_judge | 2 | 6532 |
| q_action | q_judge | 5 | 544 |
| q_action | q_judge | 3 | 107 |
| q_action | q_judge | 0 | 5 |
| q_action | q_judge | 1 | 1 |
| q_action | q_judge | 4 | 5 |
| q_action | q_commonsense | 3 | 1097 |
| q_action | q_commonsense | 2 | 2 |
| q_action | q_commonsense | 5 | 1 |
| q_action | q_count | 4 | 2596 |
| q_action | q_count | 0 | 61 |
| q_action | q_count | 5 | 1 |
| q_action | q_action | 5 | 1288 |
| q_action | q_action | 0 | 35 |
| q_action | q_action | 2 | 48 |
| q_action | q_action | 3 | 2 |
| q_color | q_recognition | 0 | 5106 |
| q_color | q_recognition | 1 | 33 |
| q_color | q_recognition | 6 | 176 |
| q_color | q_recognition | 5 | 247 |
| q_color | q_recognition | 4 | 32 |
| q_color | q_recognition | 3 | 34 |
| q_color | q_location | 1 | 609 |
| q_color | q_location | 0 | 2 |
| q_color | q_judge | 2 | 6534 |
| q_color | q_judge | 5 | 537 |
| q_color | q_judge | 3 | 111 |
| q_color | q_judge | 0 | 4 |
| q_color | q_judge | 6 | 3 |
| q_color | q_judge | 4 | 5 |
| q_color | q_commonsense | 3 | 1096 |
| q_color | q_commonsense | 2 | 2 |
| q_color | q_commonsense | 0 | 1 |
| q_color | q_commonsense | 5 | 1 |
| q_color | q_count | 4 | 2598 |
| q_color | q_count | 6 | 3 |
| q_color | q_count | 0 | 56 |
| q_color | q_count | 5 | 1 |
| q_color | q_action | 5 | 1289 |
| q_color | q_action | 0 | 35 |
| q_color | q_action | 2 | 46 |
| q_color | q_action | 6 | 2 |
| q_color | q_action | 3 | 1 |
| q_color | q_color | 6 | 2192 |
| q_type | q_recognition | 0 | 4953 |
| q_type | q_recognition | 1 | 36 |
| q_type | q_recognition | 6 | 201 |
| q_type | q_recognition | 7 | 110 |
| q_type | q_recognition | 5 | 250 |
| q_type | q_recognition | 4 | 33 |
| q_type | q_recognition | 3 | 45 |
| q_type | q_location | 1 | 610 |
| q_type | q_location | 0 | 1 |
| q_type | q_judge | 2 | 6533 |
| q_type | q_judge | 5 | 539 |
| q_type | q_judge | 3 | 102 |
| q_type | q_judge | 7 | 3 |
| q_type | q_judge | 0 | 3 |
| q_type | q_judge | 4 | 10 |
| q_type | q_judge | 6 | 4 |
| q_type | q_commonsense | 3 | 1096 |
| q_type | q_commonsense | 2 | 2 |
| q_type | q_commonsense | 0 | 1 |
| q_type | q_commonsense | 6 | 1 |
| q_type | q_count | 4 | 2598 |
| q_type | q_count | 6 | 3 |
| q_type | q_count | 0 | 56 |
| q_type | q_count | 5 | 1 |
| q_type | q_action | 5 | 1282 |
| q_type | q_action | 2 | 47 |
| q_type | q_action | 0 | 40 |
| q_type | q_action | 6 | 2 |
| q_type | q_action | 3 | 2 |
| q_type | q_color | 6 | 2192 |
| q_type | q_type | 7 | 1089 |
| q_subcategory | q_recognition | 0 | 4637 |
| q_subcategory | q_recognition | 1 | 31 |
| q_subcategory | q_recognition | 6 | 211 |
| q_subcategory | q_recognition | 7 | 108 |
| q_subcategory | q_recognition | 5 | 260 |
| q_subcategory | q_recognition | 8 | 323 |
| q_subcategory | q_recognition | 4 | 34 |
| q_subcategory | q_recognition | 3 | 24 |
| q_subcategory | q_location | 1 | 610 |
| q_subcategory | q_location | 0 | 1 |
| q_subcategory | q_judge | 2 | 6520 |
| q_subcategory | q_judge | 5 | 517 |
| q_subcategory | q_judge | 3 | 39 |
| q_subcategory | q_judge | 8 | 95 |
| q_subcategory | q_judge | 7 | 5 |
| q_subcategory | q_judge | 0 | 2 |
| q_subcategory | q_judge | 4 | 9 |
| q_subcategory | q_judge | 6 | 6 |
| q_subcategory | q_judge | 1 | 1 |
| q_subcategory | q_commonsense | 3 | 1054 |
| q_subcategory | q_commonsense | 8 | 38 |
| q_subcategory | q_commonsense | 6 | 2 |
| q_subcategory | q_commonsense | 2 | 4 |
| q_subcategory | q_commonsense | 5 | 2 |
| q_subcategory | q_count | 4 | 2600 |
| q_subcategory | q_count | 6 | 3 |
| q_subcategory | q_count | 0 | 51 |
| q_subcategory | q_count | 5 | 1 |
| q_subcategory | q_count | 8 | 3 |
| q_subcategory | q_action | 5 | 1280 |
| q_subcategory | q_action | 2 | 52 |
| q_subcategory | q_action | 0 | 36 |
| q_subcategory | q_action | 8 | 3 |
| q_subcategory | q_action | 6 | 2 |
| q_subcategory | q_color | 6 | 2192 |
| q_subcategory | q_type | 7 | 1089 |
| q_subcategory | q_subcategory | 1 | 162 |
| q_subcategory | q_subcategory | 8 | 822 |
| q_subcategory | q_subcategory | 0 | 150 |
| q_subcategory | q_subcategory | 3 | 203 |
| q_subcategory | q_subcategory | 7 | 41 |
| q_subcategory | q_subcategory | 6 | 10 |
| q_subcategory | q_subcategory | 4 | 8 |
| q_subcategory | q_subcategory | 2 | 8 |
| q_subcategory | q_subcategory | 5 | 12 |
| q_causal | q_recognition | 0 | 4647 |
| q_causal | q_recognition | 1 | 31 |
| q_causal | q_recognition | 6 | 218 |
| q_causal | q_recognition | 7 | 112 |
| q_causal | q_recognition | 5 | 239 |
| q_causal | q_recognition | 9 | 9 |
| q_causal | q_recognition | 8 | 316 |
| q_causal | q_recognition | 4 | 36 |
| q_causal | q_recognition | 3 | 20 |
| q_causal | q_location | 1 | 610 |
| q_causal | q_location | 0 | 1 |
| q_causal | q_judge | 2 | 6531 |
| q_causal | q_judge | 5 | 506 |
| q_causal | q_judge | 3 | 43 |
| q_causal | q_judge | 8 | 89 |
| q_causal | q_judge | 7 | 5 |
| q_causal | q_judge | 0 | 3 |
| q_causal | q_judge | 4 | 8 |
| q_causal | q_judge | 6 | 6 |
| q_causal | q_judge | 9 | 1 |
| q_causal | q_judge | 1 | 2 |
| q_causal | q_commonsense | 3 | 1068 |
| q_causal | q_commonsense | 8 | 26 |
| q_causal | q_commonsense | 6 | 2 |
| q_causal | q_commonsense | 2 | 3 |
| q_causal | q_commonsense | 5 | 1 |
| q_causal | q_count | 4 | 2600 |
| q_causal | q_count | 6 | 4 |
| q_causal | q_count | 0 | 53 |
| q_causal | q_count | 5 | 1 |
| q_causal | q_action | 5 | 1268 |
| q_causal | q_action | 2 | 57 |
| q_causal | q_action | 0 | 42 |
| q_causal | q_action | 8 | 4 |
| q_causal | q_action | 6 | 2 |
| q_causal | q_color | 6 | 2192 |
| q_causal | q_type | 7 | 1089 |
| q_causal | q_subcategory | 1 | 177 |
| q_causal | q_subcategory | 8 | 783 |
| q_causal | q_subcategory | 0 | 158 |
| q_causal | q_subcategory | 3 | 220 |
| q_causal | q_subcategory | 7 | 41 |
| q_causal | q_subcategory | 6 | 11 |
| q_causal | q_subcategory | 4 | 9 |
| q_causal | q_subcategory | 2 | 7 |
| q_causal | q_subcategory | 5 | 9 |
| q_causal | q_subcategory | 9 | 1 |
| q_causal | q_causal | 9 | 199 |
| q_causal | q_causal | 7 | 1 |

#### oracle

| Run | Subset | AP | Forget (max) | BWT (diagonal) |
| --- | --- | --- | --- | --- |
| oracle | all | 37.311 | 0 | 0 |
| oracle | novel | 37.16111111 | 0 | 0 |
| oracle | seen | 38.73 | 0 | 0 |

##### all

| Stage / evaluated task | q_recognition | q_location | q_judge | q_commonsense | q_count | q_action | q_color | q_type | q_subcategory | q_causal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| q_recognition | 30.36 | — | — | — | — | — | — | — | — | — |
| q_location | 30.36 | 18.23 | — | — | — | — | — | — | — | — |
| q_judge | 30.36 | 18.23 | 68.08 | — | — | — | — | — | — | — |
| q_commonsense | 30.36 | 18.23 | 68.08 | 66.46 | — | — | — | — | — | — |
| q_count | 30.36 | 18.23 | 68.08 | 66.46 | 36.65 | — | — | — | — | — |
| q_action | 30.36 | 18.23 | 68.08 | 66.46 | 36.65 | 46.45 | — | — | — | — |
| q_color | 30.36 | 18.23 | 68.08 | 66.46 | 36.65 | 46.45 | 43.57 | — | — | — |
| q_type | 30.36 | 18.23 | 68.08 | 66.46 | 36.65 | 46.45 | 43.57 | 19.03 | — | — |
| q_subcategory | 30.36 | 18.23 | 68.08 | 66.46 | 36.65 | 46.45 | 43.57 | 19.03 | 38.38 | — |
| q_causal | 30.36 | 18.23 | 68.08 | 66.46 | 36.65 | 46.45 | 43.57 | 19.03 | 38.38 | 5.9 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| q_recognition | 0 |
| q_location | 0 |
| q_judge | 0 |
| q_commonsense | 0 |
| q_count | 0 |
| q_action | 0 |
| q_color | 0 |
| q_type | 0 |
| q_subcategory | 0 |

##### novel

| Stage / evaluated task | q_recognition | q_location | q_judge | q_commonsense | q_count | q_action | q_color | q_type | q_subcategory | q_causal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| q_recognition | — | — | — | — | — | — | — | — | — | — |
| q_location | — | 15 | — | — | — | — | — | — | — | — |
| q_judge | — | 15 | 66.25 | — | — | — | — | — | — | — |
| q_commonsense | — | 15 | 66.25 | 68.33 | — | — | — | — | — | — |
| q_count | — | 15 | 66.25 | 68.33 | 35.56 | — | — | — | — | — |
| q_action | — | 15 | 66.25 | 68.33 | 35.56 | 44.1 | — | — | — | — |
| q_color | — | 15 | 66.25 | 68.33 | 35.56 | 44.1 | 41.68 | — | — | — |
| q_type | — | 15 | 66.25 | 68.33 | 35.56 | 44.1 | 41.68 | 19.14 | — | — |
| q_subcategory | — | 15 | 66.25 | 68.33 | 35.56 | 44.1 | 41.68 | 19.14 | 36.86 | — |
| q_causal | — | 15 | 66.25 | 68.33 | 35.56 | 44.1 | 41.68 | 19.14 | 36.86 | 7.53 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| q_location | 0 |
| q_judge | 0 |
| q_commonsense | 0 |
| q_count | 0 |
| q_action | 0 |
| q_color | 0 |
| q_type | 0 |
| q_subcategory | 0 |

##### seen

| Stage / evaluated task | q_recognition | q_location | q_judge | q_commonsense | q_count | q_action | q_color | q_type | q_subcategory | q_causal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| q_recognition | — | — | — | — | — | — | — | — | — | — |
| q_location | — | 19.92 | — | — | — | — | — | — | — | — |
| q_judge | — | 19.92 | 69.11 | — | — | — | — | — | — | — |
| q_commonsense | — | 19.92 | 69.11 | 65.44 | — | — | — | — | — | — |
| q_count | — | 19.92 | 69.11 | 65.44 | 37.25 | — | — | — | — | — |
| q_action | — | 19.92 | 69.11 | 65.44 | 37.25 | 48.84 | — | — | — | — |
| q_color | — | 19.92 | 69.11 | 65.44 | 37.25 | 48.84 | 44.76 | — | — | — |
| q_type | — | 19.92 | 69.11 | 65.44 | 37.25 | 48.84 | 44.76 | 18.97 | — | — |
| q_subcategory | — | 19.92 | 69.11 | 65.44 | 37.25 | 48.84 | 44.76 | 18.97 | 39.4 | — |
| q_causal | — | 19.92 | 69.11 | 65.44 | 37.25 | 48.84 | 44.76 | 18.97 | 39.4 | 4.88 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| q_location | 0 |
| q_judge | 0 |
| q_commonsense | 0 |
| q_count | 0 |
| q_action | 0 |
| q_color | 0 |
| q_type | 0 |
| q_subcategory | 0 |

| Stage | Question-weighted routing accuracy |
| --- | --- |
| q_recognition | 1 |
| q_location | 1 |
| q_judge | 1 |
| q_commonsense | 1 |
| q_count | 1 |
| q_action | 1 |
| q_color | 1 |
| q_type | 1 |
| q_subcategory | 1 |
| q_causal | 1 |

| Stage | Evaluated task | Expert | Question count |
| --- | --- | --- | --- |
| q_recognition | q_recognition | 0 | 5628 |
| q_location | q_recognition | 0 | 5628 |
| q_location | q_location | 1 | 611 |
| q_judge | q_recognition | 0 | 5628 |
| q_judge | q_location | 1 | 611 |
| q_judge | q_judge | 2 | 7194 |
| q_commonsense | q_recognition | 0 | 5628 |
| q_commonsense | q_location | 1 | 611 |
| q_commonsense | q_judge | 2 | 7194 |
| q_commonsense | q_commonsense | 3 | 1100 |
| q_count | q_recognition | 0 | 5628 |
| q_count | q_location | 1 | 611 |
| q_count | q_judge | 2 | 7194 |
| q_count | q_commonsense | 3 | 1100 |
| q_count | q_count | 4 | 2658 |
| q_action | q_recognition | 0 | 5628 |
| q_action | q_location | 1 | 611 |
| q_action | q_judge | 2 | 7194 |
| q_action | q_commonsense | 3 | 1100 |
| q_action | q_count | 4 | 2658 |
| q_action | q_action | 5 | 1373 |
| q_color | q_recognition | 0 | 5628 |
| q_color | q_location | 1 | 611 |
| q_color | q_judge | 2 | 7194 |
| q_color | q_commonsense | 3 | 1100 |
| q_color | q_count | 4 | 2658 |
| q_color | q_action | 5 | 1373 |
| q_color | q_color | 6 | 2192 |
| q_type | q_recognition | 0 | 5628 |
| q_type | q_location | 1 | 611 |
| q_type | q_judge | 2 | 7194 |
| q_type | q_commonsense | 3 | 1100 |
| q_type | q_count | 4 | 2658 |
| q_type | q_action | 5 | 1373 |
| q_type | q_color | 6 | 2192 |
| q_type | q_type | 7 | 1089 |
| q_subcategory | q_recognition | 0 | 5628 |
| q_subcategory | q_location | 1 | 611 |
| q_subcategory | q_judge | 2 | 7194 |
| q_subcategory | q_commonsense | 3 | 1100 |
| q_subcategory | q_count | 4 | 2658 |
| q_subcategory | q_action | 5 | 1373 |
| q_subcategory | q_color | 6 | 2192 |
| q_subcategory | q_type | 7 | 1089 |
| q_subcategory | q_subcategory | 8 | 1416 |
| q_causal | q_recognition | 0 | 5628 |
| q_causal | q_location | 1 | 611 |
| q_causal | q_judge | 2 | 7194 |
| q_causal | q_commonsense | 3 | 1100 |
| q_causal | q_count | 4 | 2658 |
| q_causal | q_action | 5 | 1373 |
| q_causal | q_color | 6 | 2192 |
| q_causal | q_type | 7 | 1089 |
| q_causal | q_subcategory | 8 | 1416 |
| q_causal | q_causal | 9 | 200 |

#### image

| Run | Subset | AP | Forget (max) | BWT (diagonal) |
| --- | --- | --- | --- | --- |
| image | all | 17.939 | 5.378888889 | -3.293333333 |
| image | novel | 20.26555556 | 2.35125 | 0.91 |
| image | seen | 18.20888889 | 4.045 | -2.19375 |

##### all

| Stage / evaluated task | q_recognition | q_location | q_judge | q_commonsense | q_count | q_action | q_color | q_type | q_subcategory | q_causal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| q_recognition | 30.36 | — | — | — | — | — | — | — | — | — |
| q_location | 19.94 | 18.54 | — | — | — | — | — | — | — | — |
| q_judge | 16.79 | 14.86 | 23.99 | — | — | — | — | — | — | — |
| q_commonsense | 13.63 | 12.8 | 30.75 | 31.34 | — | — | — | — | — | — |
| q_count | 12.48 | 12.31 | 24.79 | 25.87 | 17.31 | — | — | — | — | — |
| q_action | 9.17 | 10.11 | 34.45 | 37.32 | 12.18 | 37.77 | — | — | — | — |
| q_color | 8.94 | 10.79 | 30.34 | 33.35 | 11.25 | 36.6 | 17.54 | — | — | — |
| q_type | 9.64 | 9.85 | 26.59 | 28.26 | 9.91 | 36.13 | 18.99 | 8.95 | — | — |
| q_subcategory | 9.7 | 9.72 | 29.21 | 30.64 | 10.84 | 37.39 | 19.38 | 9.44 | 18.28 | — |
| q_causal | 9.55 | 9.44 | 30.26 | 32.65 | 10.09 | 37.06 | 18.25 | 9.07 | 18.07 | 4.95 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| q_recognition | -20.81 |
| q_location | -9.1 |
| q_judge | 6.27 |
| q_commonsense | 1.31 |
| q_count | -7.22 |
| q_action | -0.71 |
| q_color | 0.71 |
| q_type | 0.12 |
| q_subcategory | -0.21 |

##### novel

| Stage / evaluated task | q_recognition | q_location | q_judge | q_commonsense | q_count | q_action | q_color | q_type | q_subcategory | q_causal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| q_recognition | — | — | — | — | — | — | — | — | — | — |
| q_location | — | 16.86 | — | — | — | — | — | — | — | — |
| q_judge | — | 13.9 | 15.33 | — | — | — | — | — | — | — |
| q_commonsense | — | 13.33 | 20.48 | 24.27 | — | — | — | — | — | — |
| q_count | — | 13.48 | 17.44 | 19.72 | 23.05 | — | — | — | — | — |
| q_action | — | 11.48 | 30.04 | 33.5 | 15.03 | 34.97 | — | — | — | — |
| q_color | — | 12.67 | 27.22 | 31.21 | 13.62 | 34.22 | 20.84 | — | — | — |
| q_type | — | 12.67 | 26.56 | 28.74 | 11.94 | 33.64 | 21.42 | 12.28 | — | — |
| q_subcategory | — | 11.71 | 29.21 | 31.9 | 13.01 | 35.03 | 22.01 | 13.2 | 21.8 | — |
| q_causal | — | 11.43 | 30.96 | 34.06 | 11.45 | 34.12 | 21.84 | 11.92 | 20.9 | 5.71 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| q_location | -5.43 |
| q_judge | 15.63 |
| q_commonsense | 9.79 |
| q_count | -11.6 |
| q_action | -0.85 |
| q_color | 1 |
| q_type | -0.36 |
| q_subcategory | -0.9 |

##### seen

| Stage / evaluated task | q_recognition | q_location | q_judge | q_commonsense | q_count | q_action | q_color | q_type | q_subcategory | q_causal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| q_recognition | — | — | — | — | — | — | — | — | — | — |
| q_location | — | 19.43 | — | — | — | — | — | — | — | — |
| q_judge | — | 15.36 | 28.87 | — | — | — | — | — | — | — |
| q_commonsense | — | 12.52 | 36.53 | 35.2 | — | — | — | — | — | — |
| q_count | — | 11.69 | 28.92 | 29.24 | 14.13 | — | — | — | — | — |
| q_action | — | 9.4 | 36.93 | 39.41 | 10.6 | 40.62 | — | — | — | — |
| q_color | — | 9.8 | 32.09 | 34.53 | 9.94 | 39.01 | 15.46 | — | — | — |
| q_type | — | 8.38 | 26.61 | 28 | 8.78 | 38.65 | 17.47 | 7.31 | — | — |
| q_subcategory | — | 8.68 | 29.2 | 29.95 | 9.63 | 39.78 | 17.72 | 7.59 | 15.94 | — |
| q_causal | — | 8.4 | 29.87 | 31.89 | 9.33 | 40.06 | 16 | 7.67 | 16.19 | 4.47 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| q_location | -11.03 |
| q_judge | 1 |
| q_commonsense | -3.31 |
| q_count | -4.8 |
| q_action | -0.56 |
| q_color | 0.54 |
| q_type | 0.36 |
| q_subcategory | 0.25 |

| Stage | Question-weighted routing accuracy |
| --- | --- |
| q_recognition | 1 |
| q_location | 0.5940054496 |
| q_judge | 0.3888930246 |
| q_commonsense | 0.298286658 |
| q_count | 0.2498400326 |
| q_action | 0.2204804999 |
| q_color | 0.1918963191 |
| q_type | 0.1724879835 |
| q_subcategory | 0.1568290271 |
| q_causal | 0.1424917949 |

| Stage | Evaluated task | Expert | Question count |
| --- | --- | --- | --- |
| q_recognition | q_recognition | 0 | 5628 |
| q_location | q_recognition | 0 | 3386 |
| q_location | q_recognition | 1 | 2242 |
| q_location | q_location | 1 | 320 |
| q_location | q_location | 0 | 291 |
| q_judge | q_recognition | 0 | 2823 |
| q_judge | q_recognition | 1 | 1370 |
| q_judge | q_recognition | 2 | 1435 |
| q_judge | q_location | 2 | 154 |
| q_judge | q_location | 0 | 243 |
| q_judge | q_location | 1 | 214 |
| q_judge | q_judge | 0 | 3107 |
| q_judge | q_judge | 1 | 1900 |
| q_judge | q_judge | 2 | 2187 |
| q_commonsense | q_recognition | 0 | 2303 |
| q_commonsense | q_recognition | 1 | 1089 |
| q_commonsense | q_recognition | 2 | 1010 |
| q_commonsense | q_recognition | 3 | 1226 |
| q_commonsense | q_location | 2 | 118 |
| q_commonsense | q_location | 0 | 204 |
| q_commonsense | q_location | 3 | 107 |
| q_commonsense | q_location | 1 | 182 |
| q_commonsense | q_judge | 1 | 1524 |
| q_commonsense | q_judge | 3 | 1479 |
| q_commonsense | q_judge | 2 | 1616 |
| q_commonsense | q_judge | 0 | 2575 |
| q_commonsense | q_commonsense | 1 | 227 |
| q_commonsense | q_commonsense | 0 | 422 |
| q_commonsense | q_commonsense | 3 | 234 |
| q_commonsense | q_commonsense | 2 | 217 |
| q_count | q_recognition | 0 | 2079 |
| q_count | q_recognition | 1 | 905 |
| q_count | q_recognition | 2 | 755 |
| q_count | q_recognition | 4 | 801 |
| q_count | q_recognition | 3 | 1088 |
| q_count | q_location | 2 | 93 |
| q_count | q_location | 0 | 179 |
| q_count | q_location | 3 | 95 |
| q_count | q_location | 4 | 80 |
| q_count | q_location | 1 | 164 |
| q_count | q_judge | 0 | 2286 |
| q_count | q_judge | 1 | 1275 |
| q_count | q_judge | 3 | 1278 |
| q_count | q_judge | 2 | 1214 |
| q_count | q_judge | 4 | 1141 |
| q_count | q_commonsense | 1 | 200 |
| q_count | q_commonsense | 0 | 360 |
| q_count | q_commonsense | 4 | 159 |
| q_count | q_commonsense | 3 | 221 |
| q_count | q_commonsense | 2 | 160 |
| q_count | q_count | 0 | 843 |
| q_count | q_count | 1 | 425 |
| q_count | q_count | 4 | 617 |
| q_count | q_count | 2 | 383 |
| q_count | q_count | 3 | 390 |
| q_action | q_recognition | 0 | 1177 |
| q_action | q_recognition | 1 | 721 |
| q_action | q_recognition | 2 | 667 |
| q_action | q_recognition | 5 | 1516 |
| q_action | q_recognition | 3 | 827 |
| q_action | q_recognition | 4 | 720 |
| q_action | q_location | 2 | 78 |
| q_action | q_location | 0 | 104 |
| q_action | q_location | 3 | 83 |
| q_action | q_location | 4 | 75 |
| q_action | q_location | 5 | 129 |
| q_action | q_location | 1 | 142 |
| q_action | q_judge | 0 | 1324 |
| q_action | q_judge | 1 | 1089 |
| q_action | q_judge | 5 | 1542 |
| q_action | q_judge | 2 | 1129 |
| q_action | q_judge | 4 | 1064 |
| q_action | q_judge | 3 | 1046 |
| q_action | q_commonsense | 1 | 159 |
| q_action | q_commonsense | 5 | 288 |
| q_action | q_commonsense | 4 | 151 |
| q_action | q_commonsense | 0 | 194 |
| q_action | q_commonsense | 3 | 161 |
| q_action | q_commonsense | 2 | 147 |
| q_action | q_count | 0 | 497 |
| q_action | q_count | 1 | 375 |
| q_action | q_count | 5 | 531 |
| q_action | q_count | 4 | 573 |
| q_action | q_count | 2 | 347 |
| q_action | q_count | 3 | 335 |
| q_action | q_action | 5 | 911 |
| q_action | q_action | 4 | 64 |
| q_action | q_action | 1 | 48 |
| q_action | q_action | 2 | 54 |
| q_action | q_action | 0 | 264 |
| q_action | q_action | 3 | 32 |
| q_color | q_recognition | 0 | 1093 |
| q_color | q_recognition | 1 | 604 |
| q_color | q_recognition | 6 | 634 |
| q_color | q_recognition | 5 | 1410 |
| q_color | q_recognition | 3 | 741 |
| q_color | q_recognition | 2 | 507 |
| q_color | q_recognition | 4 | 639 |
| q_color | q_location | 2 | 57 |
| q_color | q_location | 0 | 96 |
| q_color | q_location | 3 | 68 |
| q_color | q_location | 6 | 75 |
| q_color | q_location | 4 | 66 |
| q_color | q_location | 5 | 116 |
| q_color | q_location | 1 | 133 |
| q_color | q_judge | 0 | 1279 |
| q_color | q_judge | 1 | 919 |
| q_color | q_judge | 5 | 1472 |
| q_color | q_judge | 2 | 886 |
| q_color | q_judge | 4 | 951 |
| q_color | q_judge | 6 | 796 |
| q_color | q_judge | 3 | 891 |
| q_color | q_commonsense | 1 | 130 |
| q_color | q_commonsense | 5 | 273 |
| q_color | q_commonsense | 4 | 131 |
| q_color | q_commonsense | 0 | 176 |
| q_color | q_commonsense | 3 | 148 |
| q_color | q_commonsense | 2 | 109 |
| q_color | q_commonsense | 6 | 133 |
| q_color | q_count | 0 | 464 |
| q_color | q_count | 1 | 326 |
| q_color | q_count | 5 | 506 |
| q_color | q_count | 4 | 527 |
| q_color | q_count | 6 | 258 |
| q_color | q_count | 3 | 301 |
| q_color | q_count | 2 | 276 |
| q_color | q_action | 5 | 882 |
| q_color | q_action | 4 | 66 |
| q_color | q_action | 1 | 39 |
| q_color | q_action | 6 | 43 |
| q_color | q_action | 0 | 263 |
| q_color | q_action | 2 | 47 |
| q_color | q_action | 3 | 33 |
| q_color | q_color | 0 | 424 |
| q_color | q_color | 1 | 245 |
| q_color | q_color | 2 | 195 |
| q_color | q_color | 4 | 201 |
| q_color | q_color | 6 | 314 |
| q_color | q_color | 5 | 587 |
| q_color | q_color | 3 | 226 |
| q_type | q_recognition | 0 | 992 |
| q_type | q_recognition | 1 | 487 |
| q_type | q_recognition | 6 | 564 |
| q_type | q_recognition | 5 | 1415 |
| q_type | q_recognition | 3 | 506 |
| q_type | q_recognition | 2 | 394 |
| q_type | q_recognition | 7 | 772 |
| q_type | q_recognition | 4 | 498 |
| q_type | q_location | 2 | 51 |
| q_type | q_location | 0 | 87 |
| q_type | q_location | 3 | 52 |
| q_type | q_location | 7 | 72 |
| q_type | q_location | 4 | 56 |
| q_type | q_location | 5 | 117 |
| q_type | q_location | 1 | 111 |
| q_type | q_location | 6 | 65 |
| q_type | q_judge | 0 | 1192 |
| q_type | q_judge | 1 | 754 |
| q_type | q_judge | 5 | 1478 |
| q_type | q_judge | 2 | 714 |
| q_type | q_judge | 7 | 924 |
| q_type | q_judge | 6 | 697 |
| q_type | q_judge | 4 | 784 |
| q_type | q_judge | 3 | 651 |
| q_type | q_commonsense | 1 | 107 |
| q_type | q_commonsense | 5 | 272 |
| q_type | q_commonsense | 7 | 161 |
| q_type | q_commonsense | 0 | 164 |
| q_type | q_commonsense | 3 | 101 |
| q_type | q_commonsense | 4 | 100 |
| q_type | q_commonsense | 2 | 72 |
| q_type | q_commonsense | 6 | 123 |
| q_type | q_count | 0 | 445 |
| q_type | q_count | 1 | 281 |
| q_type | q_count | 5 | 503 |
| q_type | q_count | 7 | 307 |
| q_type | q_count | 6 | 237 |
| q_type | q_count | 3 | 219 |
| q_type | q_count | 2 | 226 |
| q_type | q_count | 4 | 440 |
| q_type | q_action | 5 | 889 |
| q_type | q_action | 4 | 55 |
| q_type | q_action | 1 | 38 |
| q_type | q_action | 6 | 33 |
| q_type | q_action | 0 | 256 |
| q_type | q_action | 2 | 37 |
| q_type | q_action | 3 | 26 |
| q_type | q_action | 7 | 39 |
| q_type | q_color | 0 | 390 |
| q_type | q_color | 1 | 218 |
| q_type | q_color | 2 | 151 |
| q_type | q_color | 7 | 235 |
| q_type | q_color | 6 | 289 |
| q_type | q_color | 4 | 161 |
| q_type | q_color | 5 | 588 |
| q_type | q_color | 3 | 160 |
| q_type | q_type | 1 | 97 |
| q_type | q_type | 7 | 232 |
| q_type | q_type | 6 | 94 |
| q_type | q_type | 0 | 146 |
| q_type | q_type | 5 | 207 |
| q_type | q_type | 3 | 126 |
| q_type | q_type | 2 | 95 |
| q_type | q_type | 4 | 92 |
| q_subcategory | q_recognition | 0 | 913 |
| q_subcategory | q_recognition | 1 | 463 |
| q_subcategory | q_recognition | 2 | 367 |
| q_subcategory | q_recognition | 5 | 1344 |
| q_subcategory | q_recognition | 3 | 458 |
| q_subcategory | q_recognition | 6 | 508 |
| q_subcategory | q_recognition | 7 | 738 |
| q_subcategory | q_recognition | 4 | 439 |
| q_subcategory | q_recognition | 8 | 398 |
| q_subcategory | q_location | 2 | 44 |
| q_subcategory | q_location | 0 | 82 |
| q_subcategory | q_location | 3 | 45 |
| q_subcategory | q_location | 7 | 67 |
| q_subcategory | q_location | 4 | 49 |
| q_subcategory | q_location | 5 | 107 |
| q_subcategory | q_location | 1 | 107 |
| q_subcategory | q_location | 6 | 55 |
| q_subcategory | q_location | 8 | 55 |
| q_subcategory | q_judge | 8 | 499 |
| q_subcategory | q_judge | 1 | 732 |
| q_subcategory | q_judge | 5 | 1429 |
| q_subcategory | q_judge | 2 | 677 |
| q_subcategory | q_judge | 7 | 868 |
| q_subcategory | q_judge | 6 | 620 |
| q_subcategory | q_judge | 0 | 1110 |
| q_subcategory | q_judge | 4 | 683 |
| q_subcategory | q_judge | 3 | 576 |
| q_subcategory | q_commonsense | 1 | 105 |
| q_subcategory | q_commonsense | 5 | 262 |
| q_subcategory | q_commonsense | 7 | 155 |
| q_subcategory | q_commonsense | 0 | 154 |
| q_subcategory | q_commonsense | 3 | 90 |
| q_subcategory | q_commonsense | 4 | 92 |
| q_subcategory | q_commonsense | 8 | 63 |
| q_subcategory | q_commonsense | 6 | 111 |
| q_subcategory | q_commonsense | 2 | 68 |
| q_subcategory | q_count | 8 | 168 |
| q_subcategory | q_count | 1 | 275 |
| q_subcategory | q_count | 5 | 510 |
| q_subcategory | q_count | 7 | 294 |
| q_subcategory | q_count | 0 | 419 |
| q_subcategory | q_count | 6 | 220 |
| q_subcategory | q_count | 3 | 191 |
| q_subcategory | q_count | 2 | 208 |
| q_subcategory | q_count | 4 | 373 |
| q_subcategory | q_action | 5 | 869 |
| q_subcategory | q_action | 4 | 46 |
| q_subcategory | q_action | 1 | 36 |
| q_subcategory | q_action | 6 | 30 |
| q_subcategory | q_action | 0 | 249 |
| q_subcategory | q_action | 2 | 38 |
| q_subcategory | q_action | 3 | 24 |
| q_subcategory | q_action | 7 | 34 |
| q_subcategory | q_action | 8 | 47 |
| q_subcategory | q_color | 8 | 152 |
| q_subcategory | q_color | 1 | 214 |
| q_subcategory | q_color | 2 | 142 |
| q_subcategory | q_color | 7 | 222 |
| q_subcategory | q_color | 0 | 361 |
| q_subcategory | q_color | 4 | 136 |
| q_subcategory | q_color | 5 | 561 |
| q_subcategory | q_color | 6 | 259 |
| q_subcategory | q_color | 3 | 145 |
| q_subcategory | q_type | 1 | 91 |
| q_subcategory | q_type | 7 | 228 |
| q_subcategory | q_type | 6 | 85 |
| q_subcategory | q_type | 0 | 143 |
| q_subcategory | q_type | 5 | 197 |
| q_subcategory | q_type | 3 | 113 |
| q_subcategory | q_type | 2 | 86 |
| q_subcategory | q_type | 8 | 68 |
| q_subcategory | q_type | 4 | 78 |
| q_subcategory | q_subcategory | 0 | 256 |
| q_subcategory | q_subcategory | 8 | 132 |
| q_subcategory | q_subcategory | 5 | 317 |
| q_subcategory | q_subcategory | 2 | 108 |
| q_subcategory | q_subcategory | 3 | 109 |
| q_subcategory | q_subcategory | 4 | 91 |
| q_subcategory | q_subcategory | 1 | 116 |
| q_subcategory | q_subcategory | 7 | 168 |
| q_subcategory | q_subcategory | 6 | 119 |
| q_causal | q_recognition | 0 | 862 |
| q_causal | q_recognition | 1 | 460 |
| q_causal | q_recognition | 2 | 293 |
| q_causal | q_recognition | 5 | 1286 |
| q_causal | q_recognition | 9 | 438 |
| q_causal | q_recognition | 6 | 420 |
| q_causal | q_recognition | 3 | 399 |
| q_causal | q_recognition | 7 | 703 |
| q_causal | q_recognition | 4 | 409 |
| q_causal | q_recognition | 8 | 358 |
| q_causal | q_location | 2 | 36 |
| q_causal | q_location | 0 | 77 |
| q_causal | q_location | 3 | 37 |
| q_causal | q_location | 7 | 62 |
| q_causal | q_location | 4 | 47 |
| q_causal | q_location | 5 | 105 |
| q_causal | q_location | 1 | 108 |
| q_causal | q_location | 6 | 46 |
| q_causal | q_location | 9 | 49 |
| q_causal | q_location | 8 | 44 |
| q_causal | q_judge | 8 | 468 |
| q_causal | q_judge | 1 | 702 |
| q_causal | q_judge | 5 | 1383 |
| q_causal | q_judge | 2 | 526 |
| q_causal | q_judge | 7 | 821 |
| q_causal | q_judge | 6 | 527 |
| q_causal | q_judge | 4 | 630 |
| q_causal | q_judge | 9 | 639 |
| q_causal | q_judge | 0 | 1015 |
| q_causal | q_judge | 3 | 483 |
| q_causal | q_commonsense | 1 | 101 |
| q_causal | q_commonsense | 5 | 252 |
| q_causal | q_commonsense | 7 | 154 |
| q_causal | q_commonsense | 9 | 76 |
| q_causal | q_commonsense | 3 | 75 |
| q_causal | q_commonsense | 4 | 83 |
| q_causal | q_commonsense | 8 | 60 |
| q_causal | q_commonsense | 6 | 99 |
| q_causal | q_commonsense | 0 | 142 |
| q_causal | q_commonsense | 2 | 58 |
| q_causal | q_count | 8 | 159 |
| q_causal | q_count | 1 | 267 |
| q_causal | q_count | 5 | 480 |
| q_causal | q_count | 7 | 277 |
| q_causal | q_count | 9 | 221 |
| q_causal | q_count | 6 | 192 |
| q_causal | q_count | 0 | 381 |
| q_causal | q_count | 3 | 162 |
| q_causal | q_count | 2 | 168 |
| q_causal | q_count | 4 | 351 |
| q_causal | q_action | 5 | 843 |
| q_causal | q_action | 4 | 43 |
| q_causal | q_action | 1 | 33 |
| q_causal | q_action | 6 | 21 |
| q_causal | q_action | 0 | 229 |
| q_causal | q_action | 2 | 34 |
| q_causal | q_action | 3 | 22 |
| q_causal | q_action | 7 | 33 |
| q_causal | q_action | 8 | 37 |
| q_causal | q_action | 9 | 78 |
| q_causal | q_color | 8 | 146 |
| q_causal | q_color | 1 | 207 |
| q_causal | q_color | 2 | 107 |
| q_causal | q_color | 7 | 204 |
| q_causal | q_color | 4 | 129 |
| q_causal | q_color | 5 | 532 |
| q_causal | q_color | 6 | 223 |
| q_causal | q_color | 3 | 127 |
| q_causal | q_color | 0 | 331 |
| q_causal | q_color | 9 | 186 |
| q_causal | q_type | 1 | 87 |
| q_causal | q_type | 7 | 218 |
| q_causal | q_type | 6 | 70 |
| q_causal | q_type | 9 | 86 |
| q_causal | q_type | 0 | 130 |
| q_causal | q_type | 5 | 190 |
| q_causal | q_type | 3 | 103 |
| q_causal | q_type | 2 | 67 |
| q_causal | q_type | 8 | 61 |
| q_causal | q_type | 4 | 77 |
| q_causal | q_subcategory | 0 | 244 |
| q_causal | q_subcategory | 8 | 116 |
| q_causal | q_subcategory | 5 | 307 |
| q_causal | q_subcategory | 2 | 81 |
| q_causal | q_subcategory | 9 | 113 |
| q_causal | q_subcategory | 3 | 97 |
| q_causal | q_subcategory | 4 | 87 |
| q_causal | q_subcategory | 1 | 113 |
| q_causal | q_subcategory | 7 | 163 |
| q_causal | q_subcategory | 6 | 95 |
| q_causal | q_causal | 5 | 49 |
| q_causal | q_causal | 4 | 13 |
| q_causal | q_causal | 0 | 34 |
| q_causal | q_causal | 2 | 9 |
| q_causal | q_causal | 6 | 12 |
| q_causal | q_causal | 3 | 19 |
| q_causal | q_causal | 8 | 14 |
| q_causal | q_causal | 1 | 15 |
| q_causal | q_causal | 9 | 21 |
| q_causal | q_causal | 7 | 14 |

#### question

| Run | Subset | AP | Forget (max) | BWT (diagonal) |
| --- | --- | --- | --- | --- |
| question | all | 37.216 | 0.44 | -0.4188888889 |
| question | novel | 37.40666667 | 0.135 | -0.11 |
| question | seen | 38.90333333 | 0.1925 | -0.1575 |

##### all

| Stage / evaluated task | q_recognition | q_location | q_judge | q_commonsense | q_count | q_action | q_color | q_type | q_subcategory | q_causal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| q_recognition | 30.36 | — | — | — | — | — | — | — | — | — |
| q_location | 30.34 | 18.4 | — | — | — | — | — | — | — | — |
| q_judge | 30.37 | 18.54 | 68.08 | — | — | — | — | — | — | — |
| q_commonsense | 30.28 | 18.54 | 67.97 | 66.46 | — | — | — | — | — | — |
| q_count | 30.24 | 18.54 | 67.97 | 66.44 | 36.73 | — | — | — | — | — |
| q_action | 28.9 | 18.54 | 67.58 | 66.37 | 36.73 | 47.2 | — | — | — | — |
| q_color | 28.76 | 18.4 | 67.53 | 66.46 | 36.77 | 47.01 | 43.57 | — | — | — |
| q_type | 28.44 | 18.23 | 67.56 | 66.31 | 36.77 | 47.13 | 43.57 | 19.03 | — | — |
| q_subcategory | 27.46 | 18.23 | 67.43 | 66.34 | 36.73 | 47.01 | 43.57 | 19.03 | 40.2 | — |
| q_causal | 27.6 | 18.23 | 67.47 | 66.31 | 36.73 | 47.1 | 43.57 | 19.03 | 40.22 | 5.9 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| q_recognition | -2.76 |
| q_location | -0.17 |
| q_judge | -0.61 |
| q_commonsense | -0.15 |
| q_count | 0 |
| q_action | -0.1 |
| q_color | 0 |
| q_type | 0 |
| q_subcategory | 0.02 |

##### novel

| Stage / evaluated task | q_recognition | q_location | q_judge | q_commonsense | q_count | q_action | q_color | q_type | q_subcategory | q_causal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| q_recognition | — | — | — | — | — | — | — | — | — | — |
| q_location | — | 15.48 | — | — | — | — | — | — | — | — |
| q_judge | — | 15.48 | 66.25 | — | — | — | — | — | — | — |
| q_commonsense | — | 15.48 | 66.13 | 68.33 | — | — | — | — | — | — |
| q_count | — | 15.48 | 66.18 | 68.33 | 35.66 | — | — | — | — | — |
| q_action | — | 15.48 | 65.82 | 68.33 | 35.66 | 44.48 | — | — | — | — |
| q_color | — | 15.48 | 65.83 | 68.33 | 35.76 | 44.44 | 41.68 | — | — | — |
| q_type | — | 15 | 65.85 | 68.07 | 35.76 | 44.52 | 41.68 | 19.14 | — | — |
| q_subcategory | — | 15 | 65.63 | 67.89 | 35.76 | 44.58 | 41.68 | 19.14 | 38.99 | — |
| q_causal | — | 15 | 65.75 | 68.07 | 35.76 | 44.77 | 41.68 | 19.14 | 38.96 | 7.53 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| q_location | -0.48 |
| q_judge | -0.5 |
| q_commonsense | -0.26 |
| q_count | 0.1 |
| q_action | 0.29 |
| q_color | 0 |
| q_type | 0 |
| q_subcategory | -0.03 |

##### seen

| Stage / evaluated task | q_recognition | q_location | q_judge | q_commonsense | q_count | q_action | q_color | q_type | q_subcategory | q_causal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| q_recognition | — | — | — | — | — | — | — | — | — | — |
| q_location | — | 19.92 | — | — | — | — | — | — | — | — |
| q_judge | — | 20.15 | 69.11 | — | — | — | — | — | — | — |
| q_commonsense | — | 20.15 | 69 | 65.44 | — | — | — | — | — | — |
| q_count | — | 20.15 | 68.97 | 65.4 | 37.33 | — | — | — | — | — |
| q_action | — | 20.15 | 68.57 | 65.3 | 37.33 | 49.97 | — | — | — | — |
| q_color | — | 19.92 | 68.49 | 65.44 | 37.33 | 49.63 | 44.76 | — | — | — |
| q_type | — | 19.92 | 68.52 | 65.34 | 37.33 | 49.78 | 44.76 | 18.97 | — | — |
| q_subcategory | — | 19.92 | 68.44 | 65.49 | 37.27 | 49.49 | 44.76 | 18.97 | 41.01 | — |
| q_causal | — | 19.92 | 68.45 | 65.35 | 37.27 | 49.47 | 44.76 | 18.97 | 41.06 | 4.88 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| q_location | 0 |
| q_judge | -0.66 |
| q_commonsense | -0.09 |
| q_count | -0.06 |
| q_action | -0.5 |
| q_color | 0 |
| q_type | 0 |
| q_subcategory | 0.05 |

| Stage | Question-weighted routing accuracy |
| --- | --- |
| q_recognition | 1 |
| q_location | 0.9958326655 |
| q_judge | 0.9981389116 |
| q_commonsense | 0.9911236496 |
| q_count | 0.9867372462 |
| q_action | 0.9405839259 |
| q_color | 0.9361148584 |
| q_type | 0.9334859236 |
| q_subcategory | 0.8943725549 |
| q_causal | 0.8953582541 |

| Stage | Evaluated task | Expert | Question count |
| --- | --- | --- | --- |
| q_recognition | q_recognition | 0 | 5628 |
| q_location | q_recognition | 0 | 5604 |
| q_location | q_recognition | 1 | 24 |
| q_location | q_location | 1 | 609 |
| q_location | q_location | 0 | 2 |
| q_judge | q_recognition | 0 | 5606 |
| q_judge | q_recognition | 1 | 21 |
| q_judge | q_recognition | 2 | 1 |
| q_judge | q_location | 1 | 608 |
| q_judge | q_location | 0 | 3 |
| q_judge | q_judge | 2 | 7194 |
| q_commonsense | q_recognition | 0 | 5582 |
| q_commonsense | q_recognition | 1 | 21 |
| q_commonsense | q_recognition | 3 | 24 |
| q_commonsense | q_recognition | 2 | 1 |
| q_commonsense | q_location | 1 | 608 |
| q_commonsense | q_location | 0 | 3 |
| q_commonsense | q_judge | 2 | 7116 |
| q_commonsense | q_judge | 3 | 77 |
| q_commonsense | q_judge | 0 | 1 |
| q_commonsense | q_commonsense | 3 | 1098 |
| q_commonsense | q_commonsense | 2 | 1 |
| q_commonsense | q_commonsense | 0 | 1 |
| q_count | q_recognition | 0 | 5554 |
| q_count | q_recognition | 1 | 22 |
| q_count | q_recognition | 4 | 29 |
| q_count | q_recognition | 3 | 21 |
| q_count | q_recognition | 2 | 2 |
| q_count | q_location | 1 | 608 |
| q_count | q_location | 0 | 3 |
| q_count | q_judge | 2 | 7108 |
| q_count | q_judge | 3 | 84 |
| q_count | q_judge | 4 | 2 |
| q_count | q_commonsense | 3 | 1097 |
| q_count | q_commonsense | 2 | 1 |
| q_count | q_commonsense | 0 | 2 |
| q_count | q_count | 4 | 2596 |
| q_count | q_count | 0 | 62 |
| q_action | q_recognition | 0 | 5301 |
| q_action | q_recognition | 1 | 24 |
| q_action | q_recognition | 5 | 250 |
| q_action | q_recognition | 3 | 23 |
| q_action | q_recognition | 4 | 30 |
| q_action | q_location | 1 | 608 |
| q_action | q_location | 0 | 3 |
| q_action | q_judge | 2 | 6542 |
| q_action | q_judge | 5 | 548 |
| q_action | q_judge | 3 | 95 |
| q_action | q_judge | 0 | 3 |
| q_action | q_judge | 4 | 6 |
| q_action | q_commonsense | 3 | 1097 |
| q_action | q_commonsense | 2 | 1 |
| q_action | q_commonsense | 0 | 2 |
| q_action | q_count | 4 | 2596 |
| q_action | q_count | 0 | 62 |
| q_action | q_action | 5 | 1317 |
| q_action | q_action | 0 | 28 |
| q_action | q_action | 2 | 27 |
| q_action | q_action | 3 | 1 |
| q_color | q_recognition | 0 | 5084 |
| q_color | q_recognition | 1 | 37 |
| q_color | q_recognition | 6 | 182 |
| q_color | q_recognition | 5 | 262 |
| q_color | q_recognition | 4 | 33 |
| q_color | q_recognition | 3 | 30 |
| q_color | q_location | 1 | 609 |
| q_color | q_location | 0 | 2 |
| q_color | q_judge | 2 | 6534 |
| q_color | q_judge | 5 | 552 |
| q_color | q_judge | 3 | 97 |
| q_color | q_judge | 0 | 1 |
| q_color | q_judge | 6 | 3 |
| q_color | q_judge | 4 | 7 |
| q_color | q_commonsense | 3 | 1098 |
| q_color | q_commonsense | 2 | 1 |
| q_color | q_commonsense | 0 | 1 |
| q_color | q_count | 4 | 2599 |
| q_color | q_count | 6 | 3 |
| q_color | q_count | 0 | 56 |
| q_color | q_action | 5 | 1314 |
| q_color | q_action | 2 | 30 |
| q_color | q_action | 0 | 26 |
| q_color | q_action | 6 | 2 |
| q_color | q_action | 3 | 1 |
| q_color | q_color | 6 | 2192 |
| q_type | q_recognition | 0 | 4960 |
| q_type | q_recognition | 1 | 33 |
| q_type | q_recognition | 6 | 197 |
| q_type | q_recognition | 7 | 108 |
| q_type | q_recognition | 5 | 252 |
| q_type | q_recognition | 4 | 32 |
| q_type | q_recognition | 3 | 46 |
| q_type | q_location | 1 | 610 |
| q_type | q_location | 0 | 1 |
| q_type | q_judge | 2 | 6538 |
| q_type | q_judge | 5 | 545 |
| q_type | q_judge | 3 | 96 |
| q_type | q_judge | 0 | 1 |
| q_type | q_judge | 6 | 3 |
| q_type | q_judge | 4 | 8 |
| q_type | q_judge | 7 | 3 |
| q_type | q_commonsense | 3 | 1097 |
| q_type | q_commonsense | 2 | 1 |
| q_type | q_commonsense | 0 | 2 |
| q_type | q_count | 4 | 2599 |
| q_type | q_count | 6 | 3 |
| q_type | q_count | 0 | 56 |
| q_type | q_action | 5 | 1307 |
| q_type | q_action | 2 | 36 |
| q_type | q_action | 0 | 27 |
| q_type | q_action | 6 | 2 |
| q_type | q_action | 3 | 1 |
| q_type | q_color | 6 | 2192 |
| q_type | q_type | 7 | 1089 |
| q_subcategory | q_recognition | 0 | 4593 |
| q_subcategory | q_recognition | 1 | 29 |
| q_subcategory | q_recognition | 6 | 211 |
| q_subcategory | q_recognition | 7 | 101 |
| q_subcategory | q_recognition | 5 | 280 |
| q_subcategory | q_recognition | 8 | 358 |
| q_subcategory | q_recognition | 4 | 33 |
| q_subcategory | q_recognition | 3 | 23 |
| q_subcategory | q_location | 1 | 610 |
| q_subcategory | q_location | 0 | 1 |
| q_subcategory | q_judge | 2 | 6525 |
| q_subcategory | q_judge | 5 | 529 |
| q_subcategory | q_judge | 8 | 98 |
| q_subcategory | q_judge | 3 | 26 |
| q_subcategory | q_judge | 0 | 1 |
| q_subcategory | q_judge | 6 | 5 |
| q_subcategory | q_judge | 7 | 3 |
| q_subcategory | q_judge | 4 | 7 |
| q_subcategory | q_commonsense | 3 | 1060 |
| q_subcategory | q_commonsense | 8 | 34 |
| q_subcategory | q_commonsense | 6 | 2 |
| q_subcategory | q_commonsense | 2 | 2 |
| q_subcategory | q_commonsense | 5 | 1 |
| q_subcategory | q_commonsense | 0 | 1 |
| q_subcategory | q_count | 4 | 2603 |
| q_subcategory | q_count | 6 | 4 |
| q_subcategory | q_count | 0 | 50 |
| q_subcategory | q_count | 5 | 1 |
| q_subcategory | q_action | 5 | 1310 |
| q_subcategory | q_action | 2 | 39 |
| q_subcategory | q_action | 0 | 19 |
| q_subcategory | q_action | 8 | 3 |
| q_subcategory | q_action | 6 | 2 |
| q_subcategory | q_color | 6 | 2192 |
| q_subcategory | q_type | 7 | 1089 |
| q_subcategory | q_subcategory | 1 | 167 |
| q_subcategory | q_subcategory | 8 | 822 |
| q_subcategory | q_subcategory | 0 | 133 |
| q_subcategory | q_subcategory | 3 | 212 |
| q_subcategory | q_subcategory | 7 | 44 |
| q_subcategory | q_subcategory | 6 | 10 |
| q_subcategory | q_subcategory | 4 | 9 |
| q_subcategory | q_subcategory | 5 | 10 |
| q_subcategory | q_subcategory | 2 | 9 |
| q_causal | q_recognition | 0 | 4630 |
| q_causal | q_recognition | 1 | 32 |
| q_causal | q_recognition | 6 | 222 |
| q_causal | q_recognition | 7 | 107 |
| q_causal | q_recognition | 8 | 324 |
| q_causal | q_recognition | 5 | 249 |
| q_causal | q_recognition | 4 | 34 |
| q_causal | q_recognition | 3 | 24 |
| q_causal | q_recognition | 9 | 6 |
| q_causal | q_location | 1 | 610 |
| q_causal | q_location | 0 | 1 |
| q_causal | q_judge | 2 | 6531 |
| q_causal | q_judge | 5 | 514 |
| q_causal | q_judge | 3 | 39 |
| q_causal | q_judge | 8 | 92 |
| q_causal | q_judge | 7 | 5 |
| q_causal | q_judge | 0 | 3 |
| q_causal | q_judge | 6 | 4 |
| q_causal | q_judge | 4 | 6 |
| q_causal | q_commonsense | 3 | 1067 |
| q_causal | q_commonsense | 8 | 28 |
| q_causal | q_commonsense | 6 | 2 |
| q_causal | q_commonsense | 2 | 1 |
| q_causal | q_commonsense | 5 | 1 |
| q_causal | q_commonsense | 0 | 1 |
| q_causal | q_count | 4 | 2601 |
| q_causal | q_count | 6 | 4 |
| q_causal | q_count | 0 | 51 |
| q_causal | q_count | 5 | 1 |
| q_causal | q_count | 8 | 1 |
| q_causal | q_action | 5 | 1294 |
| q_causal | q_action | 2 | 52 |
| q_causal | q_action | 8 | 4 |
| q_causal | q_action | 0 | 21 |
| q_causal | q_action | 6 | 2 |
| q_causal | q_color | 6 | 2192 |
| q_causal | q_type | 7 | 1089 |
| q_causal | q_subcategory | 1 | 177 |
| q_causal | q_subcategory | 8 | 793 |
| q_causal | q_subcategory | 0 | 146 |
| q_causal | q_subcategory | 3 | 217 |
| q_causal | q_subcategory | 7 | 44 |
| q_causal | q_subcategory | 6 | 12 |
| q_causal | q_subcategory | 4 | 10 |
| q_causal | q_subcategory | 2 | 8 |
| q_causal | q_subcategory | 5 | 8 |
| q_causal | q_subcategory | 9 | 1 |
| q_causal | q_causal | 9 | 199 |
| q_causal | q_causal | 7 | 1 |

#### random

| Run | Subset | AP | Forget (max) | BWT (diagonal) |
| --- | --- | --- | --- | --- |
| random | all | 15.104 | 5.392222222 | -4.038888889 |
| random | novel | 15.96555556 | 3.325 | -1.38875 |
| random | seen | 15.80888889 | 4.37125 | -2.91625 |

##### all

| Stage / evaluated task | q_recognition | q_location | q_judge | q_commonsense | q_count | q_action | q_color | q_type | q_subcategory | q_causal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| q_recognition | 30.36 | — | — | — | — | — | — | — | — | — |
| q_location | 16.49 | 18.43 | — | — | — | — | — | — | — | — |
| q_judge | 11.06 | 10.36 | 25.03 | — | — | — | — | — | — | — |
| q_commonsense | 8.31 | 10.18 | 34.59 | 34.31 | — | — | — | — | — | — |
| q_count | 6.34 | 7.45 | 27.76 | 27.45 | 13.99 | — | — | — | — | — |
| q_action | 6.65 | 4.93 | 33.59 | 34.92 | 11.08 | 25.67 | — | — | — | — |
| q_color | 5.7 | 4.93 | 28.31 | 29.05 | 10.11 | 21.83 | 12.87 | — | — | — |
| q_type | 6.35 | 6.04 | 24.48 | 24.99 | 8.96 | 18.23 | 13.67 | 7 | — | — |
| q_subcategory | 6.52 | 5.66 | 29.44 | 29.58 | 10.29 | 21.22 | 14.83 | 7.05 | 16.43 | — |
| q_causal | 6.12 | 5.6 | 30.61 | 33.68 | 9.65 | 22.94 | 13.45 | 7.06 | 18.63 | 3.3 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| q_recognition | -24.24 |
| q_location | -12.83 |
| q_judge | 5.58 |
| q_commonsense | -0.63 |
| q_count | -4.34 |
| q_action | -2.73 |
| q_color | 0.58 |
| q_type | 0.06 |
| q_subcategory | 2.2 |

##### novel

| Stage / evaluated task | q_recognition | q_location | q_judge | q_commonsense | q_count | q_action | q_color | q_type | q_subcategory | q_causal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| q_recognition | — | — | — | — | — | — | — | — | — | — |
| q_location | — | 16.81 | — | — | — | — | — | — | — | — |
| q_judge | — | 11.76 | 24.41 | — | — | — | — | — | — | — |
| q_commonsense | — | 9.76 | 33.8 | 36.12 | — | — | — | — | — | — |
| q_count | — | 7.57 | 26.77 | 30.41 | 15.54 | — | — | — | — | — |
| q_action | — | 6.62 | 33.5 | 39.23 | 10.4 | 23.51 | — | — | — | — |
| q_color | — | 4.86 | 28.89 | 30.33 | 9.42 | 21.34 | 12.03 | — | — | — |
| q_type | — | 4.38 | 24.03 | 28.3 | 8.61 | 15.72 | 14.85 | 6.07 | — | — |
| q_subcategory | — | 4.71 | 28.97 | 31.93 | 10.04 | 20.33 | 14.15 | 6.24 | 15.25 | — |
| q_causal | — | 5.62 | 30.34 | 35.12 | 11.37 | 24.83 | 11.82 | 6.63 | 12.9 | 5.06 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| q_location | -11.19 |
| q_judge | 5.93 |
| q_commonsense | -1 |
| q_count | -4.17 |
| q_action | 1.32 |
| q_color | -0.21 |
| q_type | 0.56 |
| q_subcategory | -2.35 |

##### seen

| Stage / evaluated task | q_recognition | q_location | q_judge | q_commonsense | q_count | q_action | q_color | q_type | q_subcategory | q_causal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| q_recognition | — | — | — | — | — | — | — | — | — | — |
| q_location | — | 19.08 | — | — | — | — | — | — | — | — |
| q_judge | — | 14.34 | 25.6 | — | — | — | — | — | — | — |
| q_commonsense | — | 10.52 | 33.41 | 35.62 | — | — | — | — | — | — |
| q_count | — | 7.36 | 27.38 | 24.88 | 13.39 | — | — | — | — | — |
| q_action | — | 7.08 | 33.88 | 36.49 | 8.8 | 26.66 | — | — | — | — |
| q_color | — | 4.34 | 28.96 | 27.8 | 10.33 | 20.22 | 15.08 | — | — | — |
| q_type | — | 4.79 | 24.87 | 27.33 | 7.65 | 18.49 | 12.86 | 7.08 | — | — |
| q_subcategory | — | 4.34 | 29.19 | 28.34 | 11.22 | 21 | 15.87 | 8.78 | 18.38 | — |
| q_causal | — | 5.41 | 31.34 | 31.25 | 9.73 | 22.72 | 13.23 | 5.25 | 18.63 | 4.72 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| q_location | -13.67 |
| q_judge | 5.74 |
| q_commonsense | -4.37 |
| q_count | -3.66 |
| q_action | -3.94 |
| q_color | -1.85 |
| q_type | -1.83 |
| q_subcategory | 0.25 |

| Stage | Question-weighted routing accuracy |
| --- | --- |
| q_recognition | 1 |
| q_location | 0.4992787306 |
| q_judge | 0.3318692772 |
| q_commonsense | 0.2483313837 |
| q_count | 0.1981269269 |
| q_action | 0.1672592114 |
| q_color | 0.140489497 |
| q_type | 0.1251544976 |
| q_subcategory | 0.1121189975 |
| q_causal | 0.09999573761 |

| Stage | Evaluated task | Expert | Question count |
| --- | --- | --- | --- |
| q_recognition | q_recognition | 0 | 5628 |
| q_location | q_recognition | 0 | 2813 |
| q_location | q_recognition | 1 | 2815 |
| q_location | q_location | 0 | 309 |
| q_location | q_location | 1 | 302 |
| q_judge | q_recognition | 2 | 1917 |
| q_judge | q_recognition | 1 | 1905 |
| q_judge | q_recognition | 0 | 1806 |
| q_judge | q_location | 2 | 221 |
| q_judge | q_location | 1 | 204 |
| q_judge | q_location | 0 | 186 |
| q_judge | q_judge | 2 | 2448 |
| q_judge | q_judge | 1 | 2429 |
| q_judge | q_judge | 0 | 2317 |
| q_commonsense | q_recognition | 2 | 1373 |
| q_commonsense | q_recognition | 0 | 1440 |
| q_commonsense | q_recognition | 3 | 1421 |
| q_commonsense | q_recognition | 1 | 1394 |
| q_commonsense | q_location | 2 | 155 |
| q_commonsense | q_location | 0 | 154 |
| q_commonsense | q_location | 3 | 140 |
| q_commonsense | q_location | 1 | 162 |
| q_commonsense | q_judge | 2 | 1749 |
| q_commonsense | q_judge | 0 | 1846 |
| q_commonsense | q_judge | 3 | 1811 |
| q_commonsense | q_judge | 1 | 1788 |
| q_commonsense | q_commonsense | 2 | 272 |
| q_commonsense | q_commonsense | 0 | 276 |
| q_commonsense | q_commonsense | 3 | 258 |
| q_commonsense | q_commonsense | 1 | 294 |
| q_count | q_recognition | 2 | 1132 |
| q_count | q_recognition | 1 | 1099 |
| q_count | q_recognition | 4 | 1191 |
| q_count | q_recognition | 3 | 1142 |
| q_count | q_recognition | 0 | 1064 |
| q_count | q_location | 2 | 111 |
| q_count | q_location | 1 | 112 |
| q_count | q_location | 4 | 123 |
| q_count | q_location | 3 | 137 |
| q_count | q_location | 0 | 128 |
| q_count | q_judge | 2 | 1444 |
| q_count | q_judge | 1 | 1462 |
| q_count | q_judge | 4 | 1477 |
| q_count | q_judge | 3 | 1432 |
| q_count | q_judge | 0 | 1379 |
| q_count | q_commonsense | 2 | 212 |
| q_count | q_commonsense | 1 | 196 |
| q_count | q_commonsense | 4 | 237 |
| q_count | q_commonsense | 3 | 229 |
| q_count | q_commonsense | 0 | 226 |
| q_count | q_count | 2 | 529 |
| q_count | q_count | 1 | 497 |
| q_count | q_count | 4 | 557 |
| q_count | q_count | 3 | 544 |
| q_count | q_count | 0 | 531 |
| q_action | q_recognition | 2 | 958 |
| q_action | q_recognition | 4 | 960 |
| q_action | q_recognition | 3 | 911 |
| q_action | q_recognition | 0 | 895 |
| q_action | q_recognition | 5 | 959 |
| q_action | q_recognition | 1 | 945 |
| q_action | q_location | 2 | 123 |
| q_action | q_location | 4 | 96 |
| q_action | q_location | 3 | 96 |
| q_action | q_location | 0 | 90 |
| q_action | q_location | 5 | 98 |
| q_action | q_location | 1 | 108 |
| q_action | q_judge | 2 | 1235 |
| q_action | q_judge | 4 | 1230 |
| q_action | q_judge | 3 | 1187 |
| q_action | q_judge | 0 | 1130 |
| q_action | q_judge | 5 | 1213 |
| q_action | q_judge | 1 | 1199 |
| q_action | q_commonsense | 2 | 197 |
| q_action | q_commonsense | 4 | 183 |
| q_action | q_commonsense | 3 | 174 |
| q_action | q_commonsense | 0 | 168 |
| q_action | q_commonsense | 5 | 189 |
| q_action | q_commonsense | 1 | 189 |
| q_action | q_count | 2 | 435 |
| q_action | q_count | 4 | 462 |
| q_action | q_count | 3 | 432 |
| q_action | q_count | 0 | 424 |
| q_action | q_count | 5 | 469 |
| q_action | q_count | 1 | 436 |
| q_action | q_action | 2 | 237 |
| q_action | q_action | 4 | 239 |
| q_action | q_action | 3 | 222 |
| q_action | q_action | 0 | 214 |
| q_action | q_action | 5 | 231 |
| q_action | q_action | 1 | 230 |
| q_color | q_recognition | 3 | 829 |
| q_color | q_recognition | 0 | 792 |
| q_color | q_recognition | 2 | 756 |
| q_color | q_recognition | 6 | 785 |
| q_color | q_recognition | 5 | 812 |
| q_color | q_recognition | 1 | 809 |
| q_color | q_recognition | 4 | 845 |
| q_color | q_location | 3 | 74 |
| q_color | q_location | 0 | 92 |
| q_color | q_location | 2 | 87 |
| q_color | q_location | 6 | 97 |
| q_color | q_location | 5 | 90 |
| q_color | q_location | 1 | 73 |
| q_color | q_location | 4 | 98 |
| q_color | q_judge | 3 | 1037 |
| q_color | q_judge | 0 | 1026 |
| q_color | q_judge | 2 | 974 |
| q_color | q_judge | 6 | 998 |
| q_color | q_judge | 5 | 1038 |
| q_color | q_judge | 1 | 1036 |
| q_color | q_judge | 4 | 1085 |
| q_color | q_commonsense | 3 | 157 |
| q_color | q_commonsense | 0 | 163 |
| q_color | q_commonsense | 2 | 154 |
| q_color | q_commonsense | 6 | 157 |
| q_color | q_commonsense | 5 | 159 |
| q_color | q_commonsense | 1 | 139 |
| q_color | q_commonsense | 4 | 171 |
| q_color | q_count | 3 | 390 |
| q_color | q_count | 0 | 371 |
| q_color | q_count | 2 | 353 |
| q_color | q_count | 6 | 385 |
| q_color | q_count | 5 | 388 |
| q_color | q_count | 1 | 367 |
| q_color | q_count | 4 | 404 |
| q_color | q_action | 3 | 200 |
| q_color | q_action | 0 | 201 |
| q_color | q_action | 2 | 184 |
| q_color | q_action | 6 | 200 |
| q_color | q_action | 5 | 206 |
| q_color | q_action | 1 | 177 |
| q_color | q_action | 4 | 205 |
| q_color | q_color | 3 | 316 |
| q_color | q_color | 0 | 319 |
| q_color | q_color | 2 | 296 |
| q_color | q_color | 6 | 310 |
| q_color | q_color | 5 | 319 |
| q_color | q_color | 1 | 307 |
| q_color | q_color | 4 | 325 |
| q_type | q_recognition | 2 | 696 |
| q_type | q_recognition | 4 | 710 |
| q_type | q_recognition | 3 | 662 |
| q_type | q_recognition | 1 | 743 |
| q_type | q_recognition | 0 | 730 |
| q_type | q_recognition | 6 | 677 |
| q_type | q_recognition | 7 | 759 |
| q_type | q_recognition | 5 | 651 |
| q_type | q_location | 2 | 74 |
| q_type | q_location | 4 | 77 |
| q_type | q_location | 3 | 68 |
| q_type | q_location | 1 | 79 |
| q_type | q_location | 0 | 77 |
| q_type | q_location | 6 | 81 |
| q_type | q_location | 7 | 72 |
| q_type | q_location | 5 | 83 |
| q_type | q_judge | 2 | 869 |
| q_type | q_judge | 4 | 908 |
| q_type | q_judge | 3 | 864 |
| q_type | q_judge | 1 | 930 |
| q_type | q_judge | 0 | 938 |
| q_type | q_judge | 6 | 880 |
| q_type | q_judge | 7 | 947 |
| q_type | q_judge | 5 | 858 |
| q_type | q_commonsense | 2 | 129 |
| q_type | q_commonsense | 4 | 148 |
| q_type | q_commonsense | 3 | 122 |
| q_type | q_commonsense | 1 | 148 |
| q_type | q_commonsense | 0 | 128 |
| q_type | q_commonsense | 6 | 143 |
| q_type | q_commonsense | 7 | 136 |
| q_type | q_commonsense | 5 | 146 |
| q_type | q_count | 2 | 331 |
| q_type | q_count | 4 | 351 |
| q_type | q_count | 3 | 309 |
| q_type | q_count | 1 | 342 |
| q_type | q_count | 0 | 315 |
| q_type | q_count | 6 | 324 |
| q_type | q_count | 7 | 368 |
| q_type | q_count | 5 | 318 |
| q_type | q_action | 2 | 172 |
| q_type | q_action | 4 | 178 |
| q_type | q_action | 3 | 153 |
| q_type | q_action | 1 | 182 |
| q_type | q_action | 0 | 162 |
| q_type | q_action | 6 | 178 |
| q_type | q_action | 7 | 172 |
| q_type | q_action | 5 | 176 |
| q_type | q_color | 2 | 266 |
| q_type | q_color | 4 | 290 |
| q_type | q_color | 3 | 258 |
| q_type | q_color | 1 | 281 |
| q_type | q_color | 0 | 260 |
| q_type | q_color | 6 | 272 |
| q_type | q_color | 7 | 302 |
| q_type | q_color | 5 | 263 |
| q_type | q_type | 2 | 126 |
| q_type | q_type | 4 | 148 |
| q_type | q_type | 3 | 120 |
| q_type | q_type | 1 | 146 |
| q_type | q_type | 0 | 128 |
| q_type | q_type | 6 | 141 |
| q_type | q_type | 7 | 135 |
| q_type | q_type | 5 | 145 |
| q_subcategory | q_recognition | 2 | 673 |
| q_subcategory | q_recognition | 4 | 616 |
| q_subcategory | q_recognition | 7 | 631 |
| q_subcategory | q_recognition | 3 | 592 |
| q_subcategory | q_recognition | 0 | 617 |
| q_subcategory | q_recognition | 8 | 605 |
| q_subcategory | q_recognition | 1 | 658 |
| q_subcategory | q_recognition | 6 | 597 |
| q_subcategory | q_recognition | 5 | 639 |
| q_subcategory | q_location | 2 | 77 |
| q_subcategory | q_location | 4 | 63 |
| q_subcategory | q_location | 7 | 71 |
| q_subcategory | q_location | 3 | 54 |
| q_subcategory | q_location | 0 | 69 |
| q_subcategory | q_location | 8 | 78 |
| q_subcategory | q_location | 1 | 70 |
| q_subcategory | q_location | 6 | 63 |
| q_subcategory | q_location | 5 | 66 |
| q_subcategory | q_judge | 2 | 857 |
| q_subcategory | q_judge | 4 | 797 |
| q_subcategory | q_judge | 7 | 795 |
| q_subcategory | q_judge | 3 | 749 |
| q_subcategory | q_judge | 0 | 801 |
| q_subcategory | q_judge | 8 | 777 |
| q_subcategory | q_judge | 1 | 837 |
| q_subcategory | q_judge | 6 | 767 |
| q_subcategory | q_judge | 5 | 814 |
| q_subcategory | q_commonsense | 2 | 139 |
| q_subcategory | q_commonsense | 4 | 134 |
| q_subcategory | q_commonsense | 7 | 117 |
| q_subcategory | q_commonsense | 3 | 103 |
| q_subcategory | q_commonsense | 0 | 121 |
| q_subcategory | q_commonsense | 8 | 124 |
| q_subcategory | q_commonsense | 1 | 121 |
| q_subcategory | q_commonsense | 6 | 118 |
| q_subcategory | q_commonsense | 5 | 123 |
| q_subcategory | q_count | 2 | 315 |
| q_subcategory | q_count | 4 | 301 |
| q_subcategory | q_count | 7 | 282 |
| q_subcategory | q_count | 3 | 265 |
| q_subcategory | q_count | 0 | 303 |
| q_subcategory | q_count | 8 | 283 |
| q_subcategory | q_count | 1 | 315 |
| q_subcategory | q_count | 6 | 288 |
| q_subcategory | q_count | 5 | 306 |
| q_subcategory | q_action | 2 | 173 |
| q_subcategory | q_action | 4 | 156 |
| q_subcategory | q_action | 7 | 154 |
| q_subcategory | q_action | 3 | 145 |
| q_subcategory | q_action | 0 | 146 |
| q_subcategory | q_action | 8 | 152 |
| q_subcategory | q_action | 1 | 159 |
| q_subcategory | q_action | 6 | 145 |
| q_subcategory | q_action | 5 | 143 |
| q_subcategory | q_color | 2 | 256 |
| q_subcategory | q_color | 4 | 254 |
| q_subcategory | q_color | 7 | 235 |
| q_subcategory | q_color | 3 | 221 |
| q_subcategory | q_color | 0 | 239 |
| q_subcategory | q_color | 8 | 233 |
| q_subcategory | q_color | 1 | 259 |
| q_subcategory | q_color | 6 | 243 |
| q_subcategory | q_color | 5 | 252 |
| q_subcategory | q_type | 2 | 135 |
| q_subcategory | q_type | 4 | 131 |
| q_subcategory | q_type | 7 | 117 |
| q_subcategory | q_type | 3 | 102 |
| q_subcategory | q_type | 0 | 120 |
| q_subcategory | q_type | 8 | 123 |
| q_subcategory | q_type | 1 | 121 |
| q_subcategory | q_type | 6 | 118 |
| q_subcategory | q_type | 5 | 122 |
| q_subcategory | q_subcategory | 2 | 180 |
| q_subcategory | q_subcategory | 4 | 160 |
| q_subcategory | q_subcategory | 7 | 159 |
| q_subcategory | q_subcategory | 3 | 146 |
| q_subcategory | q_subcategory | 0 | 148 |
| q_subcategory | q_subcategory | 8 | 157 |
| q_subcategory | q_subcategory | 1 | 163 |
| q_subcategory | q_subcategory | 6 | 153 |
| q_subcategory | q_subcategory | 5 | 150 |
| q_causal | q_recognition | 2 | 564 |
| q_causal | q_recognition | 6 | 547 |
| q_causal | q_recognition | 4 | 597 |
| q_causal | q_recognition | 3 | 586 |
| q_causal | q_recognition | 0 | 549 |
| q_causal | q_recognition | 7 | 568 |
| q_causal | q_recognition | 8 | 556 |
| q_causal | q_recognition | 5 | 515 |
| q_causal | q_recognition | 9 | 594 |
| q_causal | q_recognition | 1 | 552 |
| q_causal | q_location | 2 | 55 |
| q_causal | q_location | 6 | 55 |
| q_causal | q_location | 4 | 59 |
| q_causal | q_location | 3 | 70 |
| q_causal | q_location | 0 | 73 |
| q_causal | q_location | 7 | 56 |
| q_causal | q_location | 8 | 67 |
| q_causal | q_location | 5 | 55 |
| q_causal | q_location | 9 | 64 |
| q_causal | q_location | 1 | 57 |
| q_causal | q_judge | 2 | 727 |
| q_causal | q_judge | 6 | 720 |
| q_causal | q_judge | 4 | 743 |
| q_causal | q_judge | 3 | 730 |
| q_causal | q_judge | 0 | 703 |
| q_causal | q_judge | 7 | 717 |
| q_causal | q_judge | 8 | 702 |
| q_causal | q_judge | 5 | 676 |
| q_causal | q_judge | 9 | 734 |
| q_causal | q_judge | 1 | 742 |
| q_causal | q_commonsense | 2 | 106 |
| q_causal | q_commonsense | 6 | 99 |
| q_causal | q_commonsense | 4 | 114 |
| q_causal | q_commonsense | 3 | 119 |
| q_causal | q_commonsense | 0 | 119 |
| q_causal | q_commonsense | 7 | 106 |
| q_causal | q_commonsense | 8 | 110 |
| q_causal | q_commonsense | 5 | 107 |
| q_causal | q_commonsense | 9 | 123 |
| q_causal | q_commonsense | 1 | 97 |
| q_causal | q_count | 2 | 257 |
| q_causal | q_count | 6 | 257 |
| q_causal | q_count | 4 | 281 |
| q_causal | q_count | 3 | 291 |
| q_causal | q_count | 0 | 273 |
| q_causal | q_count | 7 | 272 |
| q_causal | q_count | 8 | 253 |
| q_causal | q_count | 5 | 258 |
| q_causal | q_count | 9 | 276 |
| q_causal | q_count | 1 | 240 |
| q_causal | q_action | 2 | 137 |
| q_causal | q_action | 6 | 125 |
| q_causal | q_action | 4 | 145 |
| q_causal | q_action | 3 | 147 |
| q_causal | q_action | 0 | 145 |
| q_causal | q_action | 7 | 130 |
| q_causal | q_action | 8 | 138 |
| q_causal | q_action | 5 | 132 |
| q_causal | q_action | 9 | 154 |
| q_causal | q_action | 1 | 120 |
| q_causal | q_color | 2 | 207 |
| q_causal | q_color | 6 | 212 |
| q_causal | q_color | 4 | 228 |
| q_causal | q_color | 3 | 235 |
| q_causal | q_color | 0 | 224 |
| q_causal | q_color | 7 | 225 |
| q_causal | q_color | 8 | 217 |
| q_causal | q_color | 5 | 209 |
| q_causal | q_color | 9 | 234 |
| q_causal | q_color | 1 | 201 |
| q_causal | q_type | 2 | 106 |
| q_causal | q_type | 6 | 97 |
| q_causal | q_type | 4 | 113 |
| q_causal | q_type | 3 | 118 |
| q_causal | q_type | 0 | 119 |
| q_causal | q_type | 7 | 105 |
| q_causal | q_type | 8 | 108 |
| q_causal | q_type | 5 | 106 |
| q_causal | q_type | 9 | 121 |
| q_causal | q_type | 1 | 96 |
| q_causal | q_subcategory | 2 | 141 |
| q_causal | q_subcategory | 6 | 134 |
| q_causal | q_subcategory | 4 | 148 |
| q_causal | q_subcategory | 3 | 150 |
| q_causal | q_subcategory | 0 | 155 |
| q_causal | q_subcategory | 7 | 130 |
| q_causal | q_subcategory | 8 | 141 |
| q_causal | q_subcategory | 5 | 136 |
| q_causal | q_subcategory | 9 | 157 |
| q_causal | q_subcategory | 1 | 124 |
| q_causal | q_causal | 2 | 17 |
| q_causal | q_causal | 6 | 24 |
| q_causal | q_causal | 4 | 20 |
| q_causal | q_causal | 3 | 20 |
| q_causal | q_causal | 0 | 18 |
| q_causal | q_causal | 7 | 15 |
| q_causal | q_causal | 8 | 21 |
| q_causal | q_causal | 5 | 19 |
| q_causal | q_causal | 9 | 23 |
| q_causal | q_causal | 1 | 23 |

#### uniform

| Run | Subset | AP | Forget (max) | BWT (diagonal) |
| --- | --- | --- | --- | --- |
| uniform | all | 23.07 | 5.135555556 | -2.967777778 |
| uniform | novel | 25.13666667 | 2.31875 | 0.33375 |
| uniform | seen | 25.63888889 | 2.4925 | 0.21875 |

##### all

| Stage / evaluated task | q_recognition | q_location | q_judge | q_commonsense | q_count | q_action | q_color | q_type | q_subcategory | q_causal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| q_recognition | 30.36 | — | — | — | — | — | — | — | — | — |
| q_location | 17.22 | 14.68 | — | — | — | — | — | — | — | — |
| q_judge | 5.54 | 5.71 | 54.04 | — | — | — | — | — | — | — |
| q_commonsense | 1.25 | 1.77 | 59.97 | 66.26 | — | — | — | — | — | — |
| q_count | 0.93 | 1.67 | 60.76 | 65.89 | 1.82 | — | — | — | — | — |
| q_action | 0.93 | 1.33 | 60.75 | 66.48 | 0.56 | 38.27 | — | — | — | — |
| q_color | 1.06 | 1.87 | 60.61 | 67 | 0.57 | 38.12 | 17.02 | — | — | — |
| q_type | 1.42 | 1.08 | 60.53 | 67.62 | 0.92 | 39.04 | 25.18 | 1.18 | — | — |
| q_subcategory | 1.69 | 0.88 | 61.07 | 67.72 | 1.14 | 39.18 | 26.59 | 1.72 | 24.78 | — |
| q_causal | 1.54 | 0.98 | 61.2 | 67.53 | 0.64 | 38.57 | 25.26 | 1.38 | 24.6 | 9 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| q_recognition | -28.82 |
| q_location | -13.7 |
| q_judge | 7.16 |
| q_commonsense | 1.27 |
| q_count | -1.18 |
| q_action | 0.3 |
| q_color | 8.24 |
| q_type | 0.2 |
| q_subcategory | -0.18 |

##### novel

| Stage / evaluated task | q_recognition | q_location | q_judge | q_commonsense | q_count | q_action | q_color | q_type | q_subcategory | q_causal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| q_recognition | — | — | — | — | — | — | — | — | — | — |
| q_location | — | 13.9 | — | — | — | — | — | — | — | — |
| q_judge | — | 3.81 | 52.3 | — | — | — | — | — | — | — |
| q_commonsense | — | 1.71 | 61.57 | 68.05 | — | — | — | — | — | — |
| q_count | — | 1.86 | 61.84 | 67.17 | 1.48 | — | — | — | — | — |
| q_action | — | 1.57 | 61.68 | 66.92 | 0.46 | 39.1 | — | — | — | — |
| q_color | — | 2 | 61 | 68.82 | 0.57 | 38.57 | 16.56 | — | — | — |
| q_type | — | 1 | 60.21 | 68.43 | 1.04 | 38.87 | 24.74 | 1.23 | — | — |
| q_subcategory | — | 0.86 | 59.1 | 66.94 | 1.26 | 39.55 | 26.55 | 1.7 | 20.94 | — |
| q_causal | — | 0.86 | 59.66 | 68.51 | 0.92 | 39.61 | 24.91 | 1.23 | 20.53 | 10 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| q_location | -13.04 |
| q_judge | 7.36 |
| q_commonsense | 0.46 |
| q_count | -0.56 |
| q_action | 0.51 |
| q_color | 8.35 |
| q_type | 0 |
| q_subcategory | -0.41 |

##### seen

| Stage / evaluated task | q_recognition | q_location | q_judge | q_commonsense | q_count | q_action | q_color | q_type | q_subcategory | q_causal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| q_recognition | — | — | — | — | — | — | — | — | — | — |
| q_location | — | 15.09 | — | — | — | — | — | — | — | — |
| q_judge | — | 6.71 | 55.02 | — | — | — | — | — | — | — |
| q_commonsense | — | 1.8 | 59.07 | 65.29 | — | — | — | — | — | — |
| q_count | — | 1.57 | 60.15 | 65.19 | 2.01 | — | — | — | — | — |
| q_action | — | 1.2 | 60.23 | 66.24 | 0.62 | 37.41 | — | — | — | — |
| q_color | — | 1.8 | 60.4 | 66.01 | 0.57 | 37.66 | 17.31 | — | — | — |
| q_type | — | 1.12 | 60.72 | 67.17 | 0.85 | 39.21 | 25.46 | 1.15 | — | — |
| q_subcategory | — | 0.9 | 62.18 | 68.14 | 1.07 | 38.8 | 26.62 | 1.72 | 27.34 | — |
| q_causal | — | 1.05 | 62.07 | 66.99 | 0.49 | 37.52 | 25.48 | 1.45 | 27.32 | 8.38 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| q_location | -14.04 |
| q_judge | 7.05 |
| q_commonsense | 1.7 |
| q_count | -1.52 |
| q_action | 0.11 |
| q_color | 8.17 |
| q_type | 0.3 |
| q_subcategory | -0.02 |

| Stage | Question-weighted routing accuracy |
| --- | --- |
| q_recognition | 0 |
| q_location | 0 |
| q_judge | 0 |
| q_commonsense | 0 |
| q_count | 0 |
| q_action | 0 |
| q_color | 0 |
| q_type | 0 |
| q_subcategory | 0 |
| q_causal | 0 |

| Stage | Evaluated task | Expert | Question count |
| --- | --- | --- | --- |
| q_recognition | q_recognition | -1 | 5628 |
| q_location | q_recognition | -1 | 5628 |
| q_location | q_location | -1 | 611 |
| q_judge | q_recognition | -1 | 5628 |
| q_judge | q_location | -1 | 611 |
| q_judge | q_judge | -1 | 7194 |
| q_commonsense | q_recognition | -1 | 5628 |
| q_commonsense | q_location | -1 | 611 |
| q_commonsense | q_judge | -1 | 7194 |
| q_commonsense | q_commonsense | -1 | 1100 |
| q_count | q_recognition | -1 | 5628 |
| q_count | q_location | -1 | 611 |
| q_count | q_judge | -1 | 7194 |
| q_count | q_commonsense | -1 | 1100 |
| q_count | q_count | -1 | 2658 |
| q_action | q_recognition | -1 | 5628 |
| q_action | q_location | -1 | 611 |
| q_action | q_judge | -1 | 7194 |
| q_action | q_commonsense | -1 | 1100 |
| q_action | q_count | -1 | 2658 |
| q_action | q_action | -1 | 1373 |
| q_color | q_recognition | -1 | 5628 |
| q_color | q_location | -1 | 611 |
| q_color | q_judge | -1 | 7194 |
| q_color | q_commonsense | -1 | 1100 |
| q_color | q_count | -1 | 2658 |
| q_color | q_action | -1 | 1373 |
| q_color | q_color | -1 | 2192 |
| q_type | q_recognition | -1 | 5628 |
| q_type | q_location | -1 | 611 |
| q_type | q_judge | -1 | 7194 |
| q_type | q_commonsense | -1 | 1100 |
| q_type | q_count | -1 | 2658 |
| q_type | q_action | -1 | 1373 |
| q_type | q_color | -1 | 2192 |
| q_type | q_type | -1 | 1089 |
| q_subcategory | q_recognition | -1 | 5628 |
| q_subcategory | q_location | -1 | 611 |
| q_subcategory | q_judge | -1 | 7194 |
| q_subcategory | q_commonsense | -1 | 1100 |
| q_subcategory | q_count | -1 | 2658 |
| q_subcategory | q_action | -1 | 1373 |
| q_subcategory | q_color | -1 | 2192 |
| q_subcategory | q_type | -1 | 1089 |
| q_subcategory | q_subcategory | -1 | 1416 |
| q_causal | q_recognition | -1 | 5628 |
| q_causal | q_location | -1 | 611 |
| q_causal | q_judge | -1 | 7194 |
| q_causal | q_commonsense | -1 | 1100 |
| q_causal | q_count | -1 | 2658 |
| q_causal | q_action | -1 | 1373 |
| q_causal | q_color | -1 | 2192 |
| q_causal | q_type | -1 | 1089 |
| q_causal | q_subcategory | -1 | 1416 |
| q_causal | q_causal | -1 | 200 |

### A-ABL-NQA-STD (routing)

#### native

| Run | Subset | AP | Forget (max) | BWT (diagonal) |
| --- | --- | --- | --- | --- |
| native | all | 19.96209691 | 0.5415335784 | -0.5091106739 |

##### all

| Stage / evaluated task | CW | TN | TC | DL | DB | DC | DO | CH |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CW | 10.78188658 | — | — | — | — | — | — | — |
| TN | 10.66647097 | 6.727465184 | — | — | — | — | — | — |
| TC | 10.70234871 | 6.676287937 | 12.9004106 | — | — | — | — | — |
| DL | 10.69108313 | 6.655214744 | 12.43421624 | 8.029044936 | — | — | — | — |
| DB | 10.69108313 | 6.701743766 | 12.47883487 | 8.073258139 | 46.13924892 | — | — | — |
| DC | 10.69108313 | 6.697527085 | 12.42698261 | 8.208689213 | 45.96830875 | 59.31573242 | — | — |
| DO | 10.67042323 | 6.636694658 | 10.6519984 | 8.208689213 | 46.13924892 | 59.36304847 | 10.18674422 | — |
| CH | 10.67502664 | 6.627856244 | 9.311642989 | 8.208689213 | 46.13924892 | 59.34997899 | 10.20431514 | 9.180017134 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| CW | -0.1068599391 |
| TN | -0.09960894048 |
| TC | -3.58876761 |
| DL | 0.1796442773 |
| DB | 0 |
| DC | 0.03424657534 |
| DO | 0.01757091974 |

| Stage | Question-weighted routing accuracy |
| --- | --- |
| CW | 1 |
| TN | 0.9909129332 |
| TC | 0.9604883839 |
| DL | 0.959084496 |
| DB | 0.9604306081 |
| DC | 0.9632545932 |
| DO | 0.92782202 |
| CH | 0.9100715465 |

| Stage | Evaluated task | Expert | Question count |
| --- | --- | --- | --- |
| CW | CW | 0 | 3333 |
| TN | CW | 0 | 3302 |
| TN | CW | 1 | 31 |
| TN | TN | 1 | 1387 |
| TN | TN | 0 | 12 |
| TC | CW | 0 | 3300 |
| TC | CW | 2 | 20 |
| TC | CW | 1 | 13 |
| TC | TN | 1 | 1346 |
| TC | TN | 2 | 41 |
| TC | TN | 0 | 12 |
| TC | TC | 2 | 1018 |
| TC | TC | 1 | 138 |
| TC | TC | 0 | 9 |
| DL | CW | 0 | 3303 |
| DL | CW | 2 | 18 |
| DL | CW | 3 | 1 |
| DL | CW | 1 | 11 |
| DL | TN | 1 | 1349 |
| DL | TN | 2 | 37 |
| DL | TN | 0 | 12 |
| DL | TN | 3 | 1 |
| DL | TC | 2 | 984 |
| DL | TC | 1 | 140 |
| DL | TC | 3 | 34 |
| DL | TC | 0 | 7 |
| DL | DL | 3 | 482 |
| DB | CW | 0 | 3303 |
| DB | CW | 2 | 18 |
| DB | CW | 3 | 1 |
| DB | CW | 1 | 11 |
| DB | TN | 1 | 1355 |
| DB | TN | 2 | 26 |
| DB | TN | 0 | 11 |
| DB | TN | 4 | 5 |
| DB | TN | 3 | 2 |
| DB | TC | 2 | 970 |
| DB | TC | 1 | 146 |
| DB | TC | 3 | 29 |
| DB | TC | 4 | 13 |
| DB | TC | 0 | 7 |
| DB | DL | 3 | 481 |
| DB | DL | 4 | 1 |
| DB | DB | 4 | 493 |
| DB | DB | 2 | 1 |
| DB | DB | 0 | 1 |
| DC | CW | 0 | 3303 |
| DC | CW | 2 | 18 |
| DC | CW | 3 | 1 |
| DC | CW | 1 | 11 |
| DC | TN | 1 | 1363 |
| DC | TN | 2 | 21 |
| DC | TN | 0 | 11 |
| DC | TN | 4 | 4 |
| DC | TC | 2 | 969 |
| DC | TC | 1 | 153 |
| DC | TC | 3 | 26 |
| DC | TC | 4 | 10 |
| DC | TC | 0 | 7 |
| DC | DL | 3 | 481 |
| DC | DL | 5 | 1 |
| DC | DB | 4 | 492 |
| DC | DB | 2 | 2 |
| DC | DB | 0 | 1 |
| DC | DC | 5 | 365 |
| DO | CW | 0 | 3303 |
| DO | CW | 6 | 9 |
| DO | CW | 2 | 12 |
| DO | CW | 1 | 9 |
| DO | TN | 1 | 1362 |
| DO | TN | 2 | 18 |
| DO | TN | 0 | 11 |
| DO | TN | 6 | 4 |
| DO | TN | 3 | 1 |
| DO | TN | 4 | 3 |
| DO | TC | 2 | 828 |
| DO | TC | 6 | 143 |
| DO | TC | 1 | 159 |
| DO | TC | 3 | 20 |
| DO | TC | 4 | 9 |
| DO | TC | 0 | 6 |
| DO | DL | 3 | 481 |
| DO | DL | 5 | 1 |
| DO | DB | 4 | 493 |
| DO | DB | 2 | 1 |
| DO | DB | 0 | 1 |
| DO | DC | 5 | 364 |
| DO | DC | 2 | 1 |
| DO | DO | 6 | 509 |
| DO | DO | 2 | 107 |
| DO | DO | 4 | 18 |
| DO | DO | 3 | 14 |
| DO | DO | 5 | 10 |
| DO | DO | 0 | 4 |
| DO | DO | 1 | 10 |
| CH | CW | 0 | 3303 |
| CH | CW | 6 | 6 |
| CH | CW | 1 | 10 |
| CH | CW | 2 | 9 |
| CH | CW | 7 | 4 |
| CH | CW | 3 | 1 |
| CH | TN | 1 | 1361 |
| CH | TN | 2 | 14 |
| CH | TN | 7 | 6 |
| CH | TN | 0 | 11 |
| CH | TN | 6 | 3 |
| CH | TN | 3 | 1 |
| CH | TN | 4 | 3 |
| CH | TC | 2 | 726 |
| CH | TC | 6 | 103 |
| CH | TC | 1 | 168 |
| CH | TC | 7 | 143 |
| CH | TC | 3 | 16 |
| CH | TC | 4 | 7 |
| CH | TC | 0 | 2 |
| CH | DL | 3 | 481 |
| CH | DL | 5 | 1 |
| CH | DB | 4 | 493 |
| CH | DB | 2 | 1 |
| CH | DB | 0 | 1 |
| CH | DC | 5 | 364 |
| CH | DC | 7 | 1 |
| CH | DO | 6 | 436 |
| CH | DO | 2 | 68 |
| CH | DO | 7 | 124 |
| CH | DO | 5 | 9 |
| CH | DO | 3 | 9 |
| CH | DO | 4 | 16 |
| CH | DO | 0 | 3 |
| CH | DO | 1 | 7 |
| CH | CH | 7 | 1104 |
| CH | CH | 2 | 24 |
| CH | CH | 6 | 15 |
| CH | CH | 1 | 14 |
| CH | CH | 0 | 13 |
| CH | CH | 3 | 3 |
| CH | CH | 5 | 1 |

#### oracle

| Run | Subset | AP | Forget (max) | BWT (diagonal) |
| --- | --- | --- | --- | --- |
| oracle | all | 20.29958567 | 0 | 0 |

##### all

| Stage / evaluated task | CW | TN | TC | DL | DB | DC | DO | CH |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CW | 10.78188658 | — | — | — | — | — | — | — |
| TN | 10.78188658 | 6.736528657 | — | — | — | — | — | — |
| TC | 10.78188658 | 6.736528657 | 12.76050949 | — | — | — | — | — |
| DL | 10.78188658 | 6.736528657 | 12.76050949 | 8.029044936 | — | — | — | — |
| DB | 10.78188658 | 6.736528657 | 12.76050949 | 8.029044936 | 46.1065331 | — | — | — |
| DC | 10.78188658 | 6.736528657 | 12.76050949 | 8.029044936 | 46.1065331 | 59.31573242 | — | — |
| DO | 10.78188658 | 6.736528657 | 12.76050949 | 8.029044936 | 46.1065331 | 59.31573242 | 9.599544947 | — |
| CH | 10.78188658 | 6.736528657 | 12.76050949 | 8.029044936 | 46.1065331 | 59.31573242 | 9.599544947 | 9.066905252 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| CW | 0 |
| TN | 0 |
| TC | 0 |
| DL | 0 |
| DB | 0 |
| DC | 0 |
| DO | 0 |

| Stage | Question-weighted routing accuracy |
| --- | --- |
| CW | 1 |
| TN | 1 |
| TC | 1 |
| DL | 1 |
| DB | 1 |
| DC | 1 |
| DO | 1 |
| CH | 1 |

| Stage | Evaluated task | Expert | Question count |
| --- | --- | --- | --- |
| CW | CW | 0 | 3333 |
| TN | CW | 0 | 3333 |
| TN | TN | 1 | 1399 |
| TC | CW | 0 | 3333 |
| TC | TN | 1 | 1399 |
| TC | TC | 2 | 1165 |
| DL | CW | 0 | 3333 |
| DL | TN | 1 | 1399 |
| DL | TC | 2 | 1165 |
| DL | DL | 3 | 482 |
| DB | CW | 0 | 3333 |
| DB | TN | 1 | 1399 |
| DB | TC | 2 | 1165 |
| DB | DL | 3 | 482 |
| DB | DB | 4 | 495 |
| DC | CW | 0 | 3333 |
| DC | TN | 1 | 1399 |
| DC | TC | 2 | 1165 |
| DC | DL | 3 | 482 |
| DC | DB | 4 | 495 |
| DC | DC | 5 | 365 |
| DO | CW | 0 | 3333 |
| DO | TN | 1 | 1399 |
| DO | TC | 2 | 1165 |
| DO | DL | 3 | 482 |
| DO | DB | 4 | 495 |
| DO | DC | 5 | 365 |
| DO | DO | 6 | 672 |
| CH | CW | 0 | 3333 |
| CH | TN | 1 | 1399 |
| CH | TC | 2 | 1165 |
| CH | DL | 3 | 482 |
| CH | DB | 4 | 495 |
| CH | DC | 5 | 365 |
| CH | DO | 6 | 672 |
| CH | CH | 7 | 1174 |

#### image

| Run | Subset | AP | Forget (max) | BWT (diagonal) |
| --- | --- | --- | --- | --- |
| image | all | 9.62326234 | 2.291693495 | -2.291693495 |

##### all

| Stage / evaluated task | CW | TN | TC | DL | DB | DC | DO | CH |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CW | 10.78188658 | — | — | — | — | — | — | — |
| TN | 8.570040936 | 7.096749169 | — | — | — | — | — | — |
| TC | 8.199196191 | 6.998737287 | 11.7002259 | — | — | — | — | — |
| DL | 6.799538353 | 5.793060689 | 9.757975791 | 8.902843596 | — | — | — | — |
| DB | 6.678370059 | 5.560692773 | 9.525532788 | 8.546758581 | 18.40888949 | — | — | — |
| DC | 6.050432275 | 4.944843536 | 8.849684654 | 8.010438658 | 16.56087576 | 19.78114458 | — | — |
| DO | 5.695722612 | 4.937826342 | 8.599285657 | 8.562558317 | 13.18805195 | 19.23271123 | 10.21582457 | — |
| CH | 5.687476981 | 4.932039282 | 8.32853616 | 8.732654545 | 13.04382215 | 20.06524417 | 10.05593613 | 6.1403893 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| CW | -5.094409602 |
| TN | -2.164709887 |
| TC | -3.371689738 |
| DL | -0.1701890516 |
| DB | -5.36506734 |
| DC | 0.2840995924 |
| DO | -0.1598884379 |

| Stage | Question-weighted routing accuracy |
| --- | --- |
| CW | 1 |
| TN | 0.4928148774 |
| TC | 0.3518738342 |
| DL | 0.2762188431 |
| DB | 0.2246144894 |
| DC | 0.1899433623 |
| DO | 0.1586398685 |
| CH | 0.1376995047 |

| Stage | Evaluated task | Expert | Question count |
| --- | --- | --- | --- |
| CW | CW | 0 | 3333 |
| TN | CW | 0 | 1533 |
| TN | CW | 1 | 1800 |
| TN | TN | 1 | 799 |
| TN | TN | 0 | 600 |
| TC | CW | 0 | 1144 |
| TC | CW | 2 | 1044 |
| TC | CW | 1 | 1145 |
| TC | TN | 1 | 530 |
| TC | TN | 2 | 417 |
| TC | TN | 0 | 452 |
| TC | TC | 1 | 376 |
| TC | TC | 0 | 388 |
| TC | TC | 2 | 401 |
| DL | CW | 0 | 905 |
| DL | CW | 2 | 966 |
| DL | CW | 3 | 716 |
| DL | CW | 1 | 746 |
| DL | TN | 1 | 374 |
| DL | TN | 2 | 385 |
| DL | TN | 3 | 300 |
| DL | TN | 0 | 340 |
| DL | TC | 3 | 216 |
| DL | TC | 0 | 308 |
| DL | TC | 1 | 261 |
| DL | TC | 2 | 380 |
| DL | DL | 2 | 132 |
| DL | DL | 1 | 128 |
| DL | DL | 3 | 103 |
| DL | DL | 0 | 119 |
| DB | CW | 0 | 730 |
| DB | CW | 4 | 546 |
| DB | CW | 2 | 797 |
| DB | CW | 3 | 604 |
| DB | CW | 1 | 656 |
| DB | TN | 4 | 247 |
| DB | TN | 2 | 322 |
| DB | TN | 1 | 325 |
| DB | TN | 3 | 241 |
| DB | TN | 0 | 264 |
| DB | TC | 3 | 177 |
| DB | TC | 0 | 238 |
| DB | TC | 1 | 232 |
| DB | TC | 2 | 328 |
| DB | TC | 4 | 190 |
| DB | DL | 2 | 106 |
| DB | DL | 4 | 83 |
| DB | DL | 1 | 111 |
| DB | DL | 0 | 99 |
| DB | DL | 3 | 83 |
| DB | DB | 3 | 90 |
| DB | DB | 1 | 93 |
| DB | DB | 2 | 115 |
| DB | DB | 0 | 119 |
| DB | DB | 4 | 78 |
| DC | CW | 0 | 597 |
| DC | CW | 4 | 483 |
| DC | CW | 5 | 501 |
| DC | CW | 2 | 712 |
| DC | CW | 3 | 501 |
| DC | CW | 1 | 539 |
| DC | TN | 4 | 220 |
| DC | TN | 2 | 300 |
| DC | TN | 1 | 265 |
| DC | TN | 3 | 195 |
| DC | TN | 5 | 203 |
| DC | TN | 0 | 216 |
| DC | TC | 3 | 142 |
| DC | TC | 0 | 187 |
| DC | TC | 5 | 173 |
| DC | TC | 1 | 185 |
| DC | TC | 2 | 315 |
| DC | TC | 4 | 163 |
| DC | DL | 2 | 95 |
| DC | DL | 4 | 65 |
| DC | DL | 1 | 94 |
| DC | DL | 0 | 81 |
| DC | DL | 3 | 72 |
| DC | DL | 5 | 75 |
| DC | DB | 3 | 71 |
| DC | DB | 1 | 79 |
| DC | DB | 5 | 75 |
| DC | DB | 2 | 99 |
| DC | DB | 0 | 101 |
| DC | DB | 4 | 70 |
| DC | DC | 0 | 71 |
| DC | DC | 5 | 56 |
| DC | DC | 4 | 53 |
| DC | DC | 3 | 43 |
| DC | DC | 2 | 85 |
| DC | DC | 1 | 57 |
| DO | CW | 0 | 459 |
| DO | CW | 6 | 598 |
| DO | CW | 5 | 421 |
| DO | CW | 4 | 354 |
| DO | CW | 2 | 610 |
| DO | CW | 3 | 414 |
| DO | CW | 1 | 477 |
| DO | TN | 6 | 233 |
| DO | TN | 1 | 235 |
| DO | TN | 2 | 250 |
| DO | TN | 3 | 162 |
| DO | TN | 5 | 179 |
| DO | TN | 0 | 171 |
| DO | TN | 4 | 169 |
| DO | TC | 1 | 165 |
| DO | TC | 6 | 186 |
| DO | TC | 5 | 143 |
| DO | TC | 2 | 278 |
| DO | TC | 3 | 127 |
| DO | TC | 4 | 117 |
| DO | TC | 0 | 149 |
| DO | DL | 6 | 89 |
| DO | DL | 4 | 48 |
| DO | DL | 1 | 79 |
| DO | DL | 0 | 62 |
| DO | DL | 3 | 57 |
| DO | DL | 5 | 63 |
| DO | DL | 2 | 84 |
| DO | DB | 3 | 57 |
| DO | DB | 1 | 72 |
| DO | DB | 5 | 63 |
| DO | DB | 2 | 85 |
| DO | DB | 6 | 103 |
| DO | DB | 4 | 48 |
| DO | DB | 0 | 67 |
| DO | DC | 0 | 52 |
| DO | DC | 5 | 46 |
| DO | DC | 6 | 71 |
| DO | DC | 3 | 33 |
| DO | DC | 4 | 36 |
| DO | DC | 2 | 74 |
| DO | DC | 1 | 53 |
| DO | DO | 2 | 136 |
| DO | DO | 1 | 76 |
| DO | DO | 5 | 84 |
| DO | DO | 6 | 132 |
| DO | DO | 0 | 91 |
| DO | DO | 3 | 80 |
| DO | DO | 4 | 73 |
| CH | CW | 0 | 422 |
| CH | CW | 6 | 556 |
| CH | CW | 5 | 412 |
| CH | CW | 4 | 293 |
| CH | CW | 7 | 337 |
| CH | CW | 2 | 514 |
| CH | CW | 3 | 387 |
| CH | CW | 1 | 412 |
| CH | TN | 6 | 226 |
| CH | TN | 1 | 207 |
| CH | TN | 2 | 212 |
| CH | TN | 3 | 149 |
| CH | TN | 5 | 179 |
| CH | TN | 0 | 149 |
| CH | TN | 4 | 145 |
| CH | TN | 7 | 132 |
| CH | TC | 7 | 127 |
| CH | TC | 6 | 172 |
| CH | TC | 5 | 135 |
| CH | TC | 1 | 137 |
| CH | TC | 2 | 246 |
| CH | TC | 3 | 120 |
| CH | TC | 4 | 96 |
| CH | TC | 0 | 132 |
| CH | DL | 6 | 81 |
| CH | DL | 4 | 42 |
| CH | DL | 1 | 70 |
| CH | DL | 0 | 57 |
| CH | DL | 3 | 50 |
| CH | DL | 7 | 52 |
| CH | DL | 5 | 61 |
| CH | DL | 2 | 69 |
| CH | DB | 3 | 48 |
| CH | DB | 1 | 73 |
| CH | DB | 5 | 64 |
| CH | DB | 2 | 70 |
| CH | DB | 6 | 100 |
| CH | DB | 4 | 42 |
| CH | DB | 7 | 38 |
| CH | DB | 0 | 60 |
| CH | DC | 0 | 51 |
| CH | DC | 5 | 45 |
| CH | DC | 6 | 69 |
| CH | DC | 3 | 30 |
| CH | DC | 4 | 31 |
| CH | DC | 2 | 67 |
| CH | DC | 7 | 28 |
| CH | DC | 1 | 44 |
| CH | DO | 2 | 120 |
| CH | DO | 1 | 73 |
| CH | DO | 7 | 61 |
| CH | DO | 6 | 117 |
| CH | DO | 0 | 80 |
| CH | DO | 3 | 78 |
| CH | DO | 4 | 65 |
| CH | DO | 5 | 78 |
| CH | CH | 2 | 182 |
| CH | CH | 7 | 122 |
| CH | CH | 0 | 159 |
| CH | CH | 6 | 208 |
| CH | CH | 3 | 113 |
| CH | CH | 1 | 142 |
| CH | CH | 5 | 133 |
| CH | CH | 4 | 115 |

#### question

| Run | Subset | AP | Forget (max) | BWT (diagonal) |
| --- | --- | --- | --- | --- |
| question | all | 19.9814791 | 0.5054567706 | -0.4693422396 |

##### all

| Stage / evaluated task | CW | TN | TC | DL | DB | DC | DO | CH |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CW | 10.78188658 | — | — | — | — | — | — | — |
| TN | 10.70014644 | 6.726427761 | — | — | — | — | — | — |
| TC | 10.71725207 | 6.704864698 | 12.87540018 | — | — | — | — | — |
| DL | 10.72064385 | 6.707311885 | 12.56907859 | 7.990686992 | — | — | — | — |
| DB | 10.71557533 | 6.734971452 | 12.57107383 | 8.034900195 | 45.96830875 | — | — | — |
| DC | 10.71557533 | 6.728492889 | 12.5597662 | 8.170331269 | 45.96830875 | 59.31573242 | — | — |
| DO | 10.68630952 | 6.63704541 | 11.48280825 | 8.170331269 | 46.0329225 | 59.31573242 | 10.27695297 | — |
| CH | 10.68775178 | 6.602977241 | 9.577878186 | 8.208689213 | 46.0329225 | 59.34997899 | 10.18980206 | 9.201832798 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| CW | -0.09413480699 |
| TN | -0.1234505196 |
| TC | -3.29752199 |
| DL | 0.2180022213 |
| DB | 0.06461374882 |
| DC | 0.03424657534 |
| DO | -0.08715090599 |

| Stage | Question-weighted routing accuracy |
| --- | --- |
| CW | 1 |
| TN | 0.9923922232 |
| TC | 0.97134136 |
| DL | 0.9681768302 |
| DB | 0.9693046261 |
| DC | 0.9697472027 |
| DO | 0.9400834281 |
| CH | 0.9199779857 |

| Stage | Evaluated task | Expert | Question count |
| --- | --- | --- | --- |
| CW | CW | 0 | 3333 |
| TN | CW | 0 | 3308 |
| TN | CW | 1 | 25 |
| TN | TN | 1 | 1388 |
| TN | TN | 0 | 11 |
| TC | CW | 0 | 3305 |
| TC | CW | 2 | 20 |
| TC | CW | 1 | 8 |
| TC | TN | 1 | 1365 |
| TC | TN | 2 | 23 |
| TC | TN | 0 | 11 |
| TC | TC | 2 | 1058 |
| TC | TC | 1 | 101 |
| TC | TC | 0 | 6 |
| DL | CW | 0 | 3304 |
| DL | CW | 2 | 21 |
| DL | CW | 1 | 7 |
| DL | CW | 3 | 1 |
| DL | TN | 1 | 1368 |
| DL | TN | 2 | 20 |
| DL | TN | 0 | 11 |
| DL | TC | 2 | 1023 |
| DL | TC | 1 | 98 |
| DL | TC | 3 | 36 |
| DL | TC | 0 | 8 |
| DL | DL | 3 | 481 |
| DL | DL | 2 | 1 |
| DB | CW | 0 | 3305 |
| DB | CW | 2 | 19 |
| DB | CW | 1 | 8 |
| DB | CW | 3 | 1 |
| DB | TN | 1 | 1367 |
| DB | TN | 2 | 16 |
| DB | TN | 0 | 11 |
| DB | TN | 4 | 4 |
| DB | TN | 3 | 1 |
| DB | TC | 2 | 1019 |
| DB | TC | 1 | 109 |
| DB | TC | 3 | 22 |
| DB | TC | 4 | 10 |
| DB | TC | 0 | 5 |
| DB | DL | 3 | 480 |
| DB | DL | 4 | 1 |
| DB | DL | 2 | 1 |
| DB | DB | 4 | 492 |
| DB | DB | 2 | 2 |
| DB | DB | 0 | 1 |
| DC | CW | 0 | 3305 |
| DC | CW | 2 | 19 |
| DC | CW | 1 | 8 |
| DC | CW | 3 | 1 |
| DC | TN | 1 | 1369 |
| DC | TN | 2 | 16 |
| DC | TN | 0 | 11 |
| DC | TN | 4 | 3 |
| DC | TC | 2 | 1009 |
| DC | TC | 1 | 117 |
| DC | TC | 3 | 23 |
| DC | TC | 5 | 1 |
| DC | TC | 4 | 10 |
| DC | TC | 0 | 5 |
| DC | DL | 3 | 480 |
| DC | DL | 5 | 1 |
| DC | DL | 2 | 1 |
| DC | DB | 4 | 492 |
| DC | DB | 2 | 2 |
| DC | DB | 0 | 1 |
| DC | DC | 5 | 365 |
| DO | CW | 0 | 3305 |
| DO | CW | 6 | 11 |
| DO | CW | 1 | 9 |
| DO | CW | 2 | 8 |
| DO | TN | 1 | 1372 |
| DO | TN | 2 | 9 |
| DO | TN | 0 | 11 |
| DO | TN | 6 | 3 |
| DO | TN | 4 | 3 |
| DO | TN | 3 | 1 |
| DO | TC | 2 | 870 |
| DO | TC | 6 | 127 |
| DO | TC | 1 | 136 |
| DO | TC | 3 | 19 |
| DO | TC | 4 | 9 |
| DO | TC | 0 | 4 |
| DO | DL | 3 | 480 |
| DO | DL | 5 | 1 |
| DO | DL | 2 | 1 |
| DO | DB | 4 | 493 |
| DO | DB | 2 | 1 |
| DO | DB | 6 | 1 |
| DO | DC | 5 | 365 |
| DO | DO | 6 | 552 |
| DO | DO | 2 | 76 |
| DO | DO | 4 | 19 |
| DO | DO | 5 | 9 |
| DO | DO | 3 | 2 |
| DO | DO | 0 | 4 |
| DO | DO | 1 | 10 |
| CH | CW | 0 | 3305 |
| CH | CW | 6 | 7 |
| CH | CW | 1 | 9 |
| CH | CW | 2 | 7 |
| CH | CW | 7 | 4 |
| CH | CW | 3 | 1 |
| CH | TN | 1 | 1370 |
| CH | TN | 2 | 8 |
| CH | TN | 7 | 2 |
| CH | TN | 0 | 11 |
| CH | TN | 6 | 3 |
| CH | TN | 4 | 3 |
| CH | TN | 3 | 2 |
| CH | TC | 2 | 757 |
| CH | TC | 6 | 92 |
| CH | TC | 1 | 145 |
| CH | TC | 7 | 143 |
| CH | TC | 3 | 19 |
| CH | TC | 4 | 7 |
| CH | TC | 0 | 2 |
| CH | DL | 3 | 481 |
| CH | DL | 5 | 1 |
| CH | DB | 4 | 493 |
| CH | DB | 2 | 1 |
| CH | DB | 6 | 1 |
| CH | DC | 5 | 364 |
| CH | DC | 7 | 1 |
| CH | DO | 6 | 460 |
| CH | DO | 7 | 126 |
| CH | DO | 1 | 7 |
| CH | DO | 2 | 49 |
| CH | DO | 5 | 9 |
| CH | DO | 3 | 2 |
| CH | DO | 4 | 16 |
| CH | DO | 0 | 3 |
| CH | CH | 7 | 1128 |
| CH | CH | 2 | 20 |
| CH | CH | 0 | 5 |
| CH | CH | 6 | 10 |
| CH | CH | 1 | 8 |
| CH | CH | 3 | 2 |
| CH | CH | 5 | 1 |

#### random

| Run | Subset | AP | Forget (max) | BWT (diagonal) |
| --- | --- | --- | --- | --- |
| random | all | 9.800452964 | 2.647078389 | -2.640190779 |

##### all

| Stage / evaluated task | CW | TN | TC | DL | DB | DC | DO | CH |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CW | 10.78188658 | — | — | — | — | — | — | — |
| TN | 8.793201659 | 7.081881974 | — | — | — | — | — | — |
| TC | 7.9521452 | 6.519158683 | 11.43876784 | — | — | — | — | — |
| DL | 6.371564841 | 5.327199635 | 8.851265893 | 8.559022183 | — | — | — | — |
| DB | 6.155848492 | 4.999522831 | 8.892976663 | 8.501752262 | 20.75764292 | — | — | — |
| DC | 5.626816891 | 4.657662052 | 7.697087019 | 7.822918692 | 14.40633 | 22.28234837 | — | — |
| DO | 5.675847045 | 4.391743878 | 8.108779555 | 8.60723545 | 16.34645717 | 20.56128454 | 9.91876236 | — |
| CH | 5.50059958 | 4.644076084 | 8.132250542 | 7.566980077 | 15.65637732 | 22.17368243 | 8.665010734 | 6.064646947 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| CW | -5.281287004 |
| TN | -2.43780589 |
| TC | -3.306517298 |
| DL | -0.9920421061 |
| DB | -5.101265595 |
| DC | -0.1086659377 |
| DO | -1.253751625 |

| Stage | Question-weighted routing accuracy |
| --- | --- |
| CW | 1 |
| TN | 0.4976754015 |
| TC | 0.3310157707 |
| DL | 0.2506662486 |
| DB | 0.1974105324 |
| DC | 0.1636966432 |
| DO | 0.1419542409 |
| CH | 0.1197578426 |

| Stage | Evaluated task | Expert | Question count |
| --- | --- | --- | --- |
| CW | CW | 0 | 3333 |
| TN | CW | 1 | 1691 |
| TN | CW | 0 | 1642 |
| TN | TN | 1 | 713 |
| TN | TN | 0 | 686 |
| TC | CW | 2 | 1171 |
| TC | CW | 0 | 1070 |
| TC | CW | 1 | 1092 |
| TC | TN | 2 | 509 |
| TC | TN | 0 | 441 |
| TC | TN | 1 | 449 |
| TC | TC | 2 | 433 |
| TC | TC | 0 | 357 |
| TC | TC | 1 | 375 |
| DL | CW | 1 | 836 |
| DL | CW | 0 | 832 |
| DL | CW | 3 | 855 |
| DL | CW | 2 | 810 |
| DL | TN | 1 | 364 |
| DL | TN | 0 | 346 |
| DL | TN | 3 | 349 |
| DL | TN | 2 | 340 |
| DL | TC | 1 | 305 |
| DL | TC | 0 | 289 |
| DL | TC | 3 | 287 |
| DL | TC | 2 | 284 |
| DL | DL | 1 | 128 |
| DL | DL | 0 | 126 |
| DL | DL | 3 | 119 |
| DL | DL | 2 | 109 |
| DB | CW | 2 | 648 |
| DB | CW | 0 | 655 |
| DB | CW | 1 | 672 |
| DB | CW | 3 | 658 |
| DB | CW | 4 | 700 |
| DB | TN | 2 | 278 |
| DB | TN | 0 | 276 |
| DB | TN | 1 | 269 |
| DB | TN | 3 | 263 |
| DB | TN | 4 | 313 |
| DB | TC | 2 | 230 |
| DB | TC | 0 | 233 |
| DB | TC | 1 | 210 |
| DB | TC | 3 | 219 |
| DB | TC | 4 | 273 |
| DB | DL | 2 | 102 |
| DB | DL | 0 | 89 |
| DB | DL | 1 | 91 |
| DB | DL | 3 | 89 |
| DB | DL | 4 | 111 |
| DB | DB | 2 | 104 |
| DB | DB | 0 | 93 |
| DB | DB | 1 | 91 |
| DB | DB | 3 | 93 |
| DB | DB | 4 | 114 |
| DC | CW | 5 | 597 |
| DC | CW | 3 | 547 |
| DC | CW | 0 | 523 |
| DC | CW | 1 | 547 |
| DC | CW | 4 | 545 |
| DC | CW | 2 | 574 |
| DC | TN | 5 | 252 |
| DC | TN | 3 | 230 |
| DC | TN | 0 | 211 |
| DC | TN | 1 | 231 |
| DC | TN | 4 | 218 |
| DC | TN | 2 | 257 |
| DC | TC | 5 | 218 |
| DC | TC | 3 | 180 |
| DC | TC | 0 | 177 |
| DC | TC | 1 | 194 |
| DC | TC | 4 | 181 |
| DC | TC | 2 | 215 |
| DC | DL | 5 | 95 |
| DC | DL | 3 | 72 |
| DC | DL | 0 | 71 |
| DC | DL | 1 | 80 |
| DC | DL | 4 | 76 |
| DC | DL | 2 | 88 |
| DC | DB | 5 | 96 |
| DC | DB | 3 | 75 |
| DC | DB | 0 | 76 |
| DC | DB | 1 | 80 |
| DC | DB | 4 | 79 |
| DC | DB | 2 | 89 |
| DC | DC | 5 | 65 |
| DC | DC | 3 | 48 |
| DC | DC | 0 | 57 |
| DC | DC | 1 | 66 |
| DC | DC | 4 | 63 |
| DC | DC | 2 | 66 |
| DO | CW | 2 | 472 |
| DO | CW | 0 | 459 |
| DO | CW | 4 | 498 |
| DO | CW | 1 | 467 |
| DO | CW | 6 | 482 |
| DO | CW | 5 | 475 |
| DO | CW | 3 | 480 |
| DO | TN | 2 | 215 |
| DO | TN | 0 | 189 |
| DO | TN | 4 | 216 |
| DO | TN | 1 | 198 |
| DO | TN | 6 | 196 |
| DO | TN | 5 | 188 |
| DO | TN | 3 | 197 |
| DO | TC | 2 | 177 |
| DO | TC | 0 | 154 |
| DO | TC | 4 | 178 |
| DO | TC | 1 | 168 |
| DO | TC | 6 | 164 |
| DO | TC | 5 | 154 |
| DO | TC | 3 | 170 |
| DO | DL | 2 | 83 |
| DO | DL | 0 | 66 |
| DO | DL | 4 | 87 |
| DO | DL | 1 | 57 |
| DO | DL | 6 | 56 |
| DO | DL | 5 | 63 |
| DO | DL | 3 | 70 |
| DO | DB | 2 | 84 |
| DO | DB | 0 | 67 |
| DO | DB | 4 | 89 |
| DO | DB | 1 | 58 |
| DO | DB | 6 | 57 |
| DO | DB | 5 | 67 |
| DO | DB | 3 | 73 |
| DO | DC | 2 | 59 |
| DO | DC | 0 | 51 |
| DO | DC | 4 | 69 |
| DO | DC | 1 | 41 |
| DO | DC | 6 | 45 |
| DO | DC | 5 | 43 |
| DO | DC | 3 | 57 |
| DO | DO | 2 | 115 |
| DO | DO | 0 | 88 |
| DO | DO | 4 | 114 |
| DO | DO | 1 | 83 |
| DO | DO | 6 | 87 |
| DO | DO | 5 | 86 |
| DO | DO | 3 | 99 |
| CH | CW | 1 | 416 |
| CH | CW | 5 | 420 |
| CH | CW | 4 | 439 |
| CH | CW | 7 | 383 |
| CH | CW | 0 | 393 |
| CH | CW | 3 | 472 |
| CH | CW | 2 | 416 |
| CH | CW | 6 | 394 |
| CH | TN | 1 | 174 |
| CH | TN | 5 | 190 |
| CH | TN | 4 | 167 |
| CH | TN | 7 | 153 |
| CH | TN | 0 | 179 |
| CH | TN | 3 | 196 |
| CH | TN | 2 | 175 |
| CH | TN | 6 | 165 |
| CH | TC | 1 | 146 |
| CH | TC | 5 | 159 |
| CH | TC | 4 | 136 |
| CH | TC | 7 | 123 |
| CH | TC | 0 | 153 |
| CH | TC | 3 | 164 |
| CH | TC | 2 | 149 |
| CH | TC | 6 | 135 |
| CH | DL | 1 | 58 |
| CH | DL | 5 | 70 |
| CH | DL | 4 | 54 |
| CH | DL | 7 | 48 |
| CH | DL | 0 | 72 |
| CH | DL | 3 | 71 |
| CH | DL | 2 | 56 |
| CH | DL | 6 | 53 |
| CH | DB | 1 | 61 |
| CH | DB | 5 | 71 |
| CH | DB | 4 | 58 |
| CH | DB | 7 | 48 |
| CH | DB | 0 | 73 |
| CH | DB | 3 | 71 |
| CH | DB | 2 | 57 |
| CH | DB | 6 | 56 |
| CH | DC | 1 | 45 |
| CH | DC | 5 | 47 |
| CH | DC | 4 | 45 |
| CH | DC | 7 | 33 |
| CH | DC | 0 | 57 |
| CH | DC | 3 | 54 |
| CH | DC | 2 | 44 |
| CH | DC | 6 | 40 |
| CH | DO | 1 | 81 |
| CH | DO | 5 | 97 |
| CH | DO | 4 | 83 |
| CH | DO | 7 | 73 |
| CH | DO | 0 | 99 |
| CH | DO | 3 | 87 |
| CH | DO | 2 | 79 |
| CH | DO | 6 | 73 |
| CH | CH | 1 | 147 |
| CH | CH | 5 | 161 |
| CH | CH | 4 | 138 |
| CH | CH | 7 | 123 |
| CH | CH | 0 | 153 |
| CH | CH | 3 | 166 |
| CH | CH | 2 | 149 |
| CH | CH | 6 | 137 |

#### uniform

| Run | Subset | AP | Forget (max) | BWT (diagonal) |
| --- | --- | --- | --- | --- |
| uniform | all | 9.957247293 | 0.8359064796 | 0.8024123064 |

##### all

| Stage / evaluated task | CW | TN | TC | DL | DB | DC | DO | CH |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CW | 10.78188658 | — | — | — | — | — | — | — |
| TN | 6.846147912 | 5.8490591 | — | — | — | — | — | — |
| TC | 3.669009297 | 3.97494086 | 4.963902863 | — | — | — | — | — |
| DL | 2.990468642 | 2.874809816 | 4.736256455 | 4.101916875 | — | — | — | — |
| DB | 3.671668981 | 3.482009876 | 5.142060077 | 4.64906204 | 11.63703636 | — | — | — |
| DC | 4.70706139 | 3.740816776 | 6.281061031 | 6.799633898 | 13.6242323 | 23.84657422 | — | — |
| DO | 5.648373125 | 4.305431056 | 7.341553912 | 9.008307009 | 15.82122668 | 23.72593205 | 7.693240165 | — |
| CH | 5.33770914 | 4.292989521 | 7.026241495 | 7.751023774 | 15.62939051 | 26.80571294 | 7.647434932 | 5.167476035 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| CW | -5.444177444 |
| TN | -1.556069579 |
| TC | 2.062338632 |
| DL | 3.649106899 |
| DB | 3.992354149 |
| DC | 2.959138721 |
| DO | -0.04580523323 |

| Stage | Question-weighted routing accuracy |
| --- | --- |
| CW | 0 |
| TN | 0 |
| TC | 0 |
| DL | 0 |
| DB | 0 |
| DC | 0 |
| DO | 0 |
| CH | 0 |

| Stage | Evaluated task | Expert | Question count |
| --- | --- | --- | --- |
| CW | CW | -1 | 3333 |
| TN | CW | -1 | 3333 |
| TN | TN | -1 | 1399 |
| TC | CW | -1 | 3333 |
| TC | TN | -1 | 1399 |
| TC | TC | -1 | 1165 |
| DL | CW | -1 | 3333 |
| DL | TN | -1 | 1399 |
| DL | TC | -1 | 1165 |
| DL | DL | -1 | 482 |
| DB | CW | -1 | 3333 |
| DB | TN | -1 | 1399 |
| DB | TC | -1 | 1165 |
| DB | DL | -1 | 482 |
| DB | DB | -1 | 495 |
| DC | CW | -1 | 3333 |
| DC | TN | -1 | 1399 |
| DC | TC | -1 | 1165 |
| DC | DL | -1 | 482 |
| DC | DB | -1 | 495 |
| DC | DC | -1 | 365 |
| DO | CW | -1 | 3333 |
| DO | TN | -1 | 1399 |
| DO | TC | -1 | 1165 |
| DO | DL | -1 | 482 |
| DO | DB | -1 | 495 |
| DO | DC | -1 | 365 |
| DO | DO | -1 | 672 |
| CH | CW | -1 | 3333 |
| CH | TN | -1 | 1399 |
| CH | TC | -1 | 1165 |
| CH | DL | -1 | 482 |
| CH | DB | -1 | 495 |
| CH | DC | -1 | 365 |
| CH | DO | -1 | 672 |
| CH | CH | -1 | 1174 |

### A-ABL-NQA-G0 (routing)

#### native

| Run | Subset | AP | Forget (max) | BWT (diagonal) |
| --- | --- | --- | --- | --- |
| native | all | 11.52828441 | 0.2096385575 | -0.1005750335 |
| native | novel | 10.23555653 | 0.2990641067 | -0.05464418635 |
| native | seen | 11.89285714 | 0.23 | -0.1166666667 |

##### all

| Stage / evaluated task | CW | TN | TC | DL | DB | DC | DO | CH |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CW | 10.23210844 | — | — | — | — | — | — | — |
| TN | 10.1613896 | 6.861850567 | — | — | — | — | — | — |
| TC | 10.17185906 | 7.284173498 | 12.74911035 | — | — | — | — | — |
| DL | 10.16952046 | 7.239998783 | 12.44922552 | 0.8844588452 | — | — | — | — |
| DB | 10.17096958 | 7.231569456 | 12.54882648 | 0.8928414262 | 46.79556485 | — | — | — |
| DC | 10.17435232 | 7.278724417 | 12.47931982 | 0.7617278809 | 46.79556485 | 0.9448039962 | — | — |
| DO | 10.16663115 | 7.200010112 | 11.95743177 | 0.7253873242 | 47.128304 | 0.8949907957 | 6.736656108 | — |
| CH | 10.16480925 | 7.098669566 | 11.72138172 | 0.7253873242 | 47.05199916 | 0.8949907957 | 6.843290098 | 7.725747402 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| CW | -0.06729918985 |
| TN | 0.236818999 |
| TC | -1.027728624 |
| DL | -0.159071521 |
| DB | 0.2564343122 |
| DC | -0.0498132005 |
| DO | 0.1066339898 |

##### novel

| Stage / evaluated task | CW | TN | TC | DL | DB | DC | DO | CH |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CW | — | — | — | — | — | — | — | — |
| TN | — | 5.958465003 | — | — | — | — | — | — |
| TC | — | 6.186739814 | 12.69121322 | — | — | — | — | — |
| DL | — | 6.03380793 | 11.90846514 | 0.7459221983 | — | — | — | — |
| DB | — | 5.958465003 | 11.75848742 | 0.7459221983 | 38.00350371 | — | — | — |
| DC | — | 6.20411882 | 12.06653398 | 0.7459221983 | 38.00350371 | 0.9884704416 | — | — |
| DO | — | 5.958465003 | 11.92250827 | 0.7459221983 | 39.22436942 | 0.9884704416 | 5.733868051 | — |
| CH | — | 5.958465003 | 11.58196621 | 0.7459221983 | 39.22436942 | 0.9884704416 | 5.294384234 | 7.85531818 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| TN | 0 |
| TC | -1.109247006 |
| DL | 0 |
| DB | 1.220865705 |
| DC | 0 |
| DO | -0.4394838169 |

##### seen

| Stage / evaluated task | CW | TN | TC | DL | DB | DC | DO | CH |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CW | — | — | — | — | — | — | — | — |
| TN | — | 6.95 | — | — | — | — | — | — |
| TC | — | 7.39 | 12.76 | — | — | — | — | — |
| DL | — | 7.36 | 12.51 | 0.9 | — | — | — | — |
| DB | — | 7.36 | 12.63 | 0.91 | 47.85 | — | — | — |
| DC | — | 7.39 | 12.52 | 0.76 | 47.85 | 0.94 | — | — |
| DO | — | 7.32 | 11.96 | 0.72 | 48.08 | 0.88 | 6.84 | — |
| CH | — | 7.21 | 11.74 | 0.72 | 47.99 | 0.88 | 7 | 7.71 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| TN | 0.26 |
| TC | -1.02 |
| DL | -0.18 |
| DB | 0.14 |
| DC | -0.06 |
| DO | 0.16 |

| Stage | Question-weighted routing accuracy |
| --- | --- |
| CW | 1 |
| TN | 0.9917582418 |
| TC | 0.9465830083 |
| DL | 0.9401160056 |
| DB | 0.9423916206 |
| DC | 0.9459870148 |
| DO | 0.9204904563 |
| CH | 0.9075399009 |

| Stage | Evaluated task | Expert | Question count |
| --- | --- | --- | --- |
| CW | CW | 0 | 3333 |
| TN | CW | 0 | 3304 |
| TN | CW | 1 | 29 |
| TN | TN | 1 | 1389 |
| TN | TN | 0 | 10 |
| TC | CW | 0 | 3302 |
| TC | CW | 2 | 22 |
| TC | CW | 1 | 9 |
| TC | TN | 1 | 1314 |
| TC | TN | 2 | 75 |
| TC | TN | 0 | 10 |
| TC | TC | 1 | 191 |
| TC | TC | 2 | 966 |
| TC | TC | 0 | 8 |
| DL | CW | 0 | 3303 |
| DL | CW | 2 | 20 |
| DL | CW | 1 | 8 |
| DL | CW | 3 | 2 |
| DL | TN | 1 | 1314 |
| DL | TN | 2 | 73 |
| DL | TN | 0 | 11 |
| DL | TN | 3 | 1 |
| DL | TC | 1 | 211 |
| DL | TC | 2 | 902 |
| DL | TC | 3 | 45 |
| DL | TC | 0 | 7 |
| DL | DL | 3 | 478 |
| DL | DL | 2 | 3 |
| DL | DL | 1 | 1 |
| DB | CW | 0 | 3303 |
| DB | CW | 2 | 19 |
| DB | CW | 1 | 9 |
| DB | CW | 3 | 2 |
| DB | TN | 1 | 1330 |
| DB | TN | 2 | 55 |
| DB | TN | 0 | 11 |
| DB | TN | 3 | 1 |
| DB | TN | 4 | 2 |
| DB | TC | 1 | 225 |
| DB | TC | 2 | 878 |
| DB | TC | 3 | 42 |
| DB | TC | 4 | 11 |
| DB | TC | 0 | 9 |
| DB | DL | 3 | 478 |
| DB | DL | 4 | 1 |
| DB | DL | 2 | 2 |
| DB | DL | 1 | 1 |
| DB | DB | 4 | 489 |
| DB | DB | 0 | 3 |
| DB | DB | 2 | 3 |
| DC | CW | 0 | 3304 |
| DC | CW | 2 | 18 |
| DC | CW | 1 | 10 |
| DC | CW | 3 | 1 |
| DC | TN | 1 | 1333 |
| DC | TN | 2 | 51 |
| DC | TN | 0 | 11 |
| DC | TN | 3 | 1 |
| DC | TN | 4 | 3 |
| DC | TC | 1 | 230 |
| DC | TC | 2 | 879 |
| DC | TC | 3 | 38 |
| DC | TC | 5 | 1 |
| DC | TC | 4 | 9 |
| DC | TC | 0 | 8 |
| DC | DL | 3 | 479 |
| DC | DL | 5 | 1 |
| DC | DL | 2 | 1 |
| DC | DL | 1 | 1 |
| DC | DB | 4 | 489 |
| DC | DB | 0 | 3 |
| DC | DB | 2 | 3 |
| DC | DC | 5 | 364 |
| DC | DC | 2 | 1 |
| DO | CW | 0 | 3304 |
| DO | CW | 2 | 11 |
| DO | CW | 1 | 8 |
| DO | CW | 6 | 9 |
| DO | CW | 3 | 1 |
| DO | TN | 1 | 1344 |
| DO | TN | 2 | 36 |
| DO | TN | 6 | 5 |
| DO | TN | 0 | 11 |
| DO | TN | 3 | 1 |
| DO | TN | 4 | 2 |
| DO | TC | 1 | 237 |
| DO | TC | 6 | 139 |
| DO | TC | 2 | 754 |
| DO | TC | 3 | 22 |
| DO | TC | 4 | 6 |
| DO | TC | 0 | 7 |
| DO | DL | 3 | 480 |
| DO | DL | 5 | 1 |
| DO | DL | 2 | 1 |
| DO | DB | 4 | 491 |
| DO | DB | 0 | 2 |
| DO | DB | 2 | 2 |
| DO | DC | 5 | 365 |
| DO | DO | 6 | 544 |
| DO | DO | 2 | 55 |
| DO | DO | 1 | 24 |
| DO | DO | 4 | 24 |
| DO | DO | 0 | 11 |
| DO | DO | 5 | 8 |
| DO | DO | 3 | 6 |
| CH | CW | 0 | 3304 |
| CH | CW | 2 | 11 |
| CH | CW | 1 | 9 |
| CH | CW | 7 | 3 |
| CH | CW | 6 | 5 |
| CH | CW | 3 | 1 |
| CH | TN | 1 | 1346 |
| CH | TN | 2 | 26 |
| CH | TN | 6 | 4 |
| CH | TN | 7 | 8 |
| CH | TN | 0 | 12 |
| CH | TN | 3 | 1 |
| CH | TN | 4 | 2 |
| CH | TC | 1 | 252 |
| CH | TC | 6 | 113 |
| CH | TC | 2 | 703 |
| CH | TC | 7 | 69 |
| CH | TC | 3 | 21 |
| CH | TC | 4 | 5 |
| CH | TC | 0 | 2 |
| CH | DL | 3 | 480 |
| CH | DL | 5 | 1 |
| CH | DL | 2 | 1 |
| CH | DB | 4 | 492 |
| CH | DB | 2 | 2 |
| CH | DB | 0 | 1 |
| CH | DC | 5 | 365 |
| CH | DO | 6 | 461 |
| CH | DO | 7 | 115 |
| CH | DO | 2 | 30 |
| CH | DO | 1 | 22 |
| CH | DO | 0 | 8 |
| CH | DO | 5 | 8 |
| CH | DO | 4 | 23 |
| CH | DO | 3 | 5 |
| CH | CH | 7 | 1094 |
| CH | CH | 2 | 37 |
| CH | CH | 6 | 14 |
| CH | CH | 0 | 17 |
| CH | CH | 1 | 10 |
| CH | CH | 3 | 1 |
| CH | CH | 5 | 1 |

#### oracle

| Run | Subset | AP | Forget (max) | BWT (diagonal) |
| --- | --- | --- | --- | --- |
| oracle | all | 11.54574136 | 0 | 0 |
| oracle | novel | 10.40444488 | 0 | 0 |
| oracle | seen | 11.88714286 | 0 | 0 |

##### all

| Stage / evaluated task | CW | TN | TC | DL | DB | DC | DO | CH |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CW | 10.23210844 | — | — | — | — | — | — | — |
| TN | 10.23210844 | 6.804090839 | — | — | — | — | — | — |
| TC | 10.23210844 | 6.804090839 | 12.50143034 | — | — | — | — | — |
| DL | 10.23210844 | 6.804090839 | 12.50143034 | 0.7187070772 | — | — | — | — |
| DB | 10.23210844 | 6.804090839 | 12.50143034 | 0.7187070772 | 47.27410324 | — | — | — |
| DC | 10.23210844 | 6.804090839 | 12.50143034 | 0.7187070772 | 47.27410324 | 0.8949907957 | — | — |
| DO | 10.23210844 | 6.804090839 | 12.50143034 | 0.7187070772 | 47.27410324 | 0.8949907957 | 6.157755218 | — |
| CH | 10.23210844 | 6.804090839 | 12.50143034 | 0.7187070772 | 47.27410324 | 0.8949907957 | 6.157755218 | 7.782744951 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| CW | 0 |
| TN | 0 |
| TC | 0 |
| DL | 0 |
| DB | 0 |
| DC | 0 |
| DO | 0 |

##### novel

| Stage / evaluated task | CW | TN | TC | DL | DB | DC | DO | CH |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CW | — | — | — | — | — | — | — | — |
| TN | — | 5.91723639 | — | — | — | — | — | — |
| TC | — | 5.91723639 | 12.7804482 | — | — | — | — | — |
| DL | — | 5.91723639 | 12.7804482 | 0.7459221983 | — | — | — | — |
| DB | — | 5.91723639 | 12.7804482 | 0.7459221983 | 39.22436942 | — | — | — |
| DC | — | 5.91723639 | 12.7804482 | 0.7459221983 | 39.22436942 | 0.9884704416 | — | — |
| DO | — | 5.91723639 | 12.7804482 | 0.7459221983 | 39.22436942 | 0.9884704416 | 5.186434477 | — |
| CH | — | 5.91723639 | 12.7804482 | 0.7459221983 | 39.22436942 | 0.9884704416 | 5.186434477 | 7.988233004 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| TN | 0 |
| TC | 0 |
| DL | 0 |
| DB | 0 |
| DC | 0 |
| DO | 0 |

##### seen

| Stage / evaluated task | CW | TN | TC | DL | DB | DC | DO | CH |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CW | — | — | — | — | — | — | — | — |
| TN | — | 6.89 | — | — | — | — | — | — |
| TC | — | 6.89 | 12.47 | — | — | — | — | — |
| DL | — | 6.89 | 12.47 | 0.72 | — | — | — | — |
| DB | — | 6.89 | 12.47 | 0.72 | 48.24 | — | — | — |
| DC | — | 6.89 | 12.47 | 0.72 | 48.24 | 0.88 | — | — |
| DO | — | 6.89 | 12.47 | 0.72 | 48.24 | 0.88 | 6.25 | — |
| CH | — | 6.89 | 12.47 | 0.72 | 48.24 | 0.88 | 6.25 | 7.76 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| TN | 0 |
| TC | 0 |
| DL | 0 |
| DB | 0 |
| DC | 0 |
| DO | 0 |

| Stage | Question-weighted routing accuracy |
| --- | --- |
| CW | 1 |
| TN | 1 |
| TC | 1 |
| DL | 1 |
| DB | 1 |
| DC | 1 |
| DO | 1 |
| CH | 1 |

| Stage | Evaluated task | Expert | Question count |
| --- | --- | --- | --- |
| CW | CW | 0 | 3333 |
| TN | CW | 0 | 3333 |
| TN | TN | 1 | 1399 |
| TC | CW | 0 | 3333 |
| TC | TN | 1 | 1399 |
| TC | TC | 2 | 1165 |
| DL | CW | 0 | 3333 |
| DL | TN | 1 | 1399 |
| DL | TC | 2 | 1165 |
| DL | DL | 3 | 482 |
| DB | CW | 0 | 3333 |
| DB | TN | 1 | 1399 |
| DB | TC | 2 | 1165 |
| DB | DL | 3 | 482 |
| DB | DB | 4 | 495 |
| DC | CW | 0 | 3333 |
| DC | TN | 1 | 1399 |
| DC | TC | 2 | 1165 |
| DC | DL | 3 | 482 |
| DC | DB | 4 | 495 |
| DC | DC | 5 | 365 |
| DO | CW | 0 | 3333 |
| DO | TN | 1 | 1399 |
| DO | TC | 2 | 1165 |
| DO | DL | 3 | 482 |
| DO | DB | 4 | 495 |
| DO | DC | 5 | 365 |
| DO | DO | 6 | 672 |
| CH | CW | 0 | 3333 |
| CH | TN | 1 | 1399 |
| CH | TC | 2 | 1165 |
| CH | DL | 3 | 482 |
| CH | DB | 4 | 495 |
| CH | DC | 5 | 365 |
| CH | DO | 6 | 672 |
| CH | CH | 7 | 1174 |

#### image

| Run | Subset | AP | Forget (max) | BWT (diagonal) |
| --- | --- | --- | --- | --- |
| image | all | 6.602975067 | 2.960142228 | -2.957372475 |
| image | novel | 6.04657614 | 1.856181848 | -1.622358088 |
| image | seen | 6.958571429 | 2.658333333 | -2.658333333 |

##### all

| Stage / evaluated task | CW | TN | TC | DL | DB | DC | DO | CH |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CW | 10.23210844 | — | — | — | — | — | — | — |
| TN | 7.922320427 | 7.012700178 | — | — | — | — | — | — |
| TC | 7.686447374 | 6.550854849 | 10.6724183 | — | — | — | — | — |
| DL | 6.118811267 | 5.099554459 | 8.537886491 | 6.012942378 | — | — | — | — |
| DB | 6.165003133 | 4.796618987 | 8.397414662 | 6.032330648 | 18.68453916 | — | — | — |
| DC | 4.708729834 | 3.891072319 | 6.41473368 | 5.015628608 | 15.1288928 | 9.752135464 | — | — |
| DO | 4.407014952 | 3.843892843 | 6.055550703 | 4.424463873 | 12.71269525 | 9.256224132 | 6.175378553 | — |
| CH | 4.813548098 | 4.364806251 | 6.060202007 | 4.360783084 | 12.48726301 | 8.99361661 | 6.76039608 | 4.983185398 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| CW | -5.418560337 |
| TN | -2.647893927 |
| TC | -4.612216291 |
| DL | -1.652159294 |
| DB | -6.197276148 |
| DC | -0.7585188543 |
| DO | 0.5850175268 |

##### novel

| Stage / evaluated task | CW | TN | TC | DL | DB | DC | DO | CH |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CW | — | — | — | — | — | — | — | — |
| TN | — | 6.472400749 | — | — | — | — | — | — |
| TC | — | 6.102211532 | 12.07717279 | — | — | — | — | — |
| DL | — | 3.549197528 | 9.561980907 | 3.662065639 | — | — | — | — |
| DB | — | 3.166372013 | 8.38769033 | 4.223385238 | 11.30855483 | — | — | — |
| DC | — | 2.876368728 | 6.463217186 | 3.874647581 | 9.598757498 | 7.933616598 | — | — |
| DO | — | 2.683135094 | 5.776768568 | 3.055260397 | 9.389302914 | 8.775239563 | 4.131936699 | — |
| CH | — | 3.049345722 | 5.514313798 | 3.149622086 | 9.682529026 | 7.225980928 | 7.229807213 | 6.47443421 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| TN | -3.423055026 |
| TC | -6.562858988 |
| DL | -0.5124435525 |
| DB | -1.626025805 |
| DC | -0.7076356695 |
| DO | 3.097870514 |

##### seen

| Stage / evaluated task | CW | TN | TC | DL | DB | DC | DO | CH |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CW | — | — | — | — | — | — | — | — |
| TN | — | 7.07 | — | — | — | — | — | — |
| TC | — | 6.6 | 10.52 | — | — | — | — | — |
| DL | — | 5.25 | 8.43 | 6.32 | — | — | — | — |
| DB | — | 4.96 | 8.4 | 6.27 | 19.57 | — | — | — |
| DC | — | 3.99 | 6.41 | 5.16 | 15.79 | 9.97 | — | — |
| DO | — | 3.96 | 6.09 | 4.6 | 13.11 | 9.31 | 6.38 | — |
| CH | — | 4.5 | 6.12 | 4.52 | 12.82 | 9.21 | 6.71 | 4.83 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| TN | -2.57 |
| TC | -4.4 |
| DL | -1.8 |
| DB | -6.75 |
| DC | -0.76 |
| DO | 0.33 |

| Stage | Question-weighted routing accuracy |
| --- | --- |
| CW | 1 |
| TN | 0.5198647506 |
| TC | 0.3408512803 |
| DL | 0.2519203637 |
| DB | 0.1864998545 |
| DC | 0.1471197679 |
| DO | 0.133105802 |
| CH | 0.1225096313 |

| Stage | Evaluated task | Expert | Question count |
| --- | --- | --- | --- |
| CW | CW | 0 | 3333 |
| TN | CW | 0 | 1722 |
| TN | CW | 1 | 1611 |
| TN | TN | 0 | 661 |
| TN | TN | 1 | 738 |
| TC | CW | 2 | 1233 |
| TC | CW | 1 | 951 |
| TC | CW | 0 | 1149 |
| TC | TN | 1 | 422 |
| TC | TN | 0 | 418 |
| TC | TN | 2 | 559 |
| TC | TC | 0 | 377 |
| TC | TC | 1 | 349 |
| TC | TC | 2 | 439 |
| DL | CW | 2 | 1025 |
| DL | CW | 1 | 762 |
| DL | CW | 0 | 790 |
| DL | CW | 3 | 756 |
| DL | TN | 3 | 322 |
| DL | TN | 0 | 269 |
| DL | TN | 2 | 460 |
| DL | TN | 1 | 348 |
| DL | TC | 0 | 265 |
| DL | TC | 1 | 304 |
| DL | TC | 2 | 356 |
| DL | TC | 3 | 240 |
| DL | DL | 2 | 144 |
| DL | DL | 1 | 121 |
| DL | DL | 0 | 104 |
| DL | DL | 3 | 113 |
| DB | CW | 2 | 796 |
| DB | CW | 4 | 824 |
| DB | CW | 0 | 551 |
| DB | CW | 1 | 567 |
| DB | CW | 3 | 595 |
| DB | TN | 1 | 253 |
| DB | TN | 0 | 189 |
| DB | TN | 4 | 331 |
| DB | TN | 3 | 283 |
| DB | TN | 2 | 343 |
| DB | TC | 0 | 184 |
| DB | TC | 1 | 222 |
| DB | TC | 2 | 253 |
| DB | TC | 3 | 197 |
| DB | TC | 4 | 309 |
| DB | DL | 2 | 105 |
| DB | DL | 4 | 120 |
| DB | DL | 0 | 75 |
| DB | DL | 1 | 90 |
| DB | DL | 3 | 92 |
| DB | DB | 4 | 133 |
| DB | DB | 3 | 80 |
| DB | DB | 2 | 135 |
| DB | DB | 1 | 75 |
| DB | DB | 0 | 72 |
| DC | CW | 2 | 455 |
| DC | CW | 5 | 692 |
| DC | CW | 4 | 715 |
| DC | CW | 1 | 504 |
| DC | CW | 0 | 410 |
| DC | CW | 3 | 557 |
| DC | TN | 3 | 271 |
| DC | TN | 5 | 270 |
| DC | TN | 4 | 302 |
| DC | TN | 1 | 227 |
| DC | TN | 2 | 181 |
| DC | TN | 0 | 148 |
| DC | TC | 0 | 141 |
| DC | TC | 1 | 185 |
| DC | TC | 4 | 272 |
| DC | TC | 3 | 204 |
| DC | TC | 2 | 152 |
| DC | TC | 5 | 211 |
| DC | DL | 3 | 87 |
| DC | DL | 4 | 105 |
| DC | DL | 0 | 52 |
| DC | DL | 1 | 76 |
| DC | DL | 5 | 90 |
| DC | DL | 2 | 72 |
| DC | DB | 4 | 115 |
| DC | DB | 3 | 76 |
| DC | DB | 2 | 67 |
| DC | DB | 5 | 125 |
| DC | DB | 0 | 53 |
| DC | DB | 1 | 59 |
| DC | DC | 0 | 43 |
| DC | DC | 5 | 74 |
| DC | DC | 1 | 58 |
| DC | DC | 4 | 83 |
| DC | DC | 2 | 44 |
| DC | DC | 3 | 63 |
| DO | CW | 2 | 402 |
| DO | CW | 5 | 570 |
| DO | CW | 6 | 450 |
| DO | CW | 4 | 547 |
| DO | CW | 1 | 431 |
| DO | CW | 0 | 393 |
| DO | CW | 3 | 540 |
| DO | TN | 6 | 196 |
| DO | TN | 5 | 214 |
| DO | TN | 3 | 261 |
| DO | TN | 4 | 225 |
| DO | TN | 1 | 196 |
| DO | TN | 2 | 158 |
| DO | TN | 0 | 149 |
| DO | TC | 0 | 143 |
| DO | TC | 1 | 159 |
| DO | TC | 4 | 208 |
| DO | TC | 3 | 196 |
| DO | TC | 6 | 170 |
| DO | TC | 2 | 129 |
| DO | TC | 5 | 160 |
| DO | DL | 3 | 78 |
| DO | DL | 6 | 64 |
| DO | DL | 4 | 82 |
| DO | DL | 0 | 48 |
| DO | DL | 1 | 69 |
| DO | DL | 5 | 79 |
| DO | DL | 2 | 62 |
| DO | DB | 4 | 89 |
| DO | DB | 3 | 70 |
| DO | DB | 6 | 73 |
| DO | DB | 2 | 65 |
| DO | DB | 5 | 92 |
| DO | DB | 0 | 52 |
| DO | DB | 1 | 54 |
| DO | DC | 0 | 38 |
| DO | DC | 5 | 64 |
| DO | DC | 1 | 54 |
| DO | DC | 4 | 68 |
| DO | DC | 6 | 45 |
| DO | DC | 3 | 57 |
| DO | DC | 2 | 39 |
| DO | DO | 3 | 89 |
| DO | DO | 2 | 85 |
| DO | DO | 6 | 104 |
| DO | DO | 5 | 110 |
| DO | DO | 0 | 62 |
| DO | DO | 4 | 109 |
| DO | DO | 1 | 113 |
| CH | CW | 2 | 352 |
| CH | CW | 5 | 444 |
| CH | CW | 6 | 371 |
| CH | CW | 4 | 535 |
| CH | CW | 1 | 433 |
| CH | CW | 7 | 390 |
| CH | CW | 0 | 362 |
| CH | CW | 3 | 446 |
| CH | TN | 6 | 161 |
| CH | TN | 5 | 164 |
| CH | TN | 7 | 177 |
| CH | TN | 3 | 214 |
| CH | TN | 4 | 215 |
| CH | TN | 1 | 198 |
| CH | TN | 2 | 140 |
| CH | TN | 0 | 130 |
| CH | TC | 0 | 125 |
| CH | TC | 1 | 158 |
| CH | TC | 4 | 199 |
| CH | TC | 7 | 128 |
| CH | TC | 3 | 151 |
| CH | TC | 6 | 147 |
| CH | TC | 2 | 123 |
| CH | TC | 5 | 134 |
| CH | DL | 2 | 53 |
| CH | DL | 6 | 50 |
| CH | DL | 4 | 78 |
| CH | DL | 7 | 61 |
| CH | DL | 1 | 67 |
| CH | DL | 5 | 63 |
| CH | DL | 3 | 64 |
| CH | DL | 0 | 46 |
| CH | DB | 4 | 78 |
| CH | DB | 3 | 56 |
| CH | DB | 6 | 68 |
| CH | DB | 2 | 59 |
| CH | DB | 7 | 75 |
| CH | DB | 0 | 53 |
| CH | DB | 1 | 49 |
| CH | DB | 5 | 57 |
| CH | DC | 0 | 35 |
| CH | DC | 7 | 49 |
| CH | DC | 5 | 49 |
| CH | DC | 1 | 54 |
| CH | DC | 4 | 64 |
| CH | DC | 6 | 36 |
| CH | DC | 3 | 43 |
| CH | DC | 2 | 35 |
| CH | DO | 3 | 79 |
| CH | DO | 2 | 74 |
| CH | DO | 6 | 84 |
| CH | DO | 5 | 85 |
| CH | DO | 0 | 64 |
| CH | DO | 7 | 74 |
| CH | DO | 4 | 103 |
| CH | DO | 1 | 109 |
| CH | CH | 4 | 193 |
| CH | CH | 3 | 161 |
| CH | CH | 7 | 155 |
| CH | CH | 6 | 137 |
| CH | CH | 5 | 133 |
| CH | CH | 2 | 125 |
| CH | CH | 0 | 116 |
| CH | CH | 1 | 154 |

#### question

| Run | Subset | AP | Forget (max) | BWT (diagonal) |
| --- | --- | --- | --- | --- |
| question | all | 11.56313482 | 0.1676458083 | -0.1263792538 |
| question | novel | 10.35307126 | 0.2217104354 | -0.1807681325 |
| question | seen | 11.92571429 | 0.18 | -0.1316666667 |

##### all

| Stage / evaluated task | CW | TN | TC | DL | DB | DC | DO | CH |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CW | 10.23210844 | — | — | — | — | — | — | — |
| TN | 10.16393094 | 6.861535693 | — | — | — | — | — | — |
| TC | 10.16498317 | 7.142018994 | 12.80396603 | — | — | — | — | — |
| DL | 10.16480512 | 7.065957855 | 12.58471344 | 0.797558503 | — | — | — | — |
| DB | 10.16505319 | 7.051914859 | 12.60540657 | 0.805941084 | 47.29924417 | — | — | — |
| DC | 10.16662731 | 7.055721837 | 12.63483221 | 0.7617278809 | 47.29924417 | 0.8949907957 | — | — |
| DO | 10.1534617 | 7.083219233 | 12.23813407 | 0.7253873242 | 47.128304 | 0.8949907957 | 6.686382288 | — |
| CH | 10.15745957 | 7.040343458 | 11.96304669 | 0.7253873242 | 47.05199916 | 0.8949907957 | 6.857904148 | 7.8139474 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| CW | -0.07464887006 |
| TN | 0.178807765 |
| TC | -0.8409193375 |
| DL | -0.07217117881 |
| DB | -0.247245015 |
| DC | 0 |
| DO | 0.1715218601 |

##### novel

| Stage / evaluated task | CW | TN | TC | DL | DB | DC | DO | CH |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CW | — | — | — | — | — | — | — | — |
| TN | — | 5.958465003 | — | — | — | — | — | — |
| TC | — | 6.20411882 | 12.77139659 | — | — | — | — | — |
| DL | — | 6.040421686 | 12.2641508 | 0.7459221983 | — | — | — | — |
| DB | — | 6.014185296 | 12.48142498 | 0.7459221983 | 39.22436942 | — | — | — |
| DC | — | 6.20411882 | 12.36948718 | 0.7459221983 | 39.22436942 | 0.9884704416 | — | — |
| DO | — | 5.958465003 | 12.19225832 | 0.7459221983 | 39.22436942 | 0.9884704416 | 6.009437649 | — |
| CH | — | 5.958465003 | 11.99048692 | 0.7459221983 | 39.22436942 | 0.9884704416 | 5.70573853 | 7.85804629 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| TN | 0 |
| TC | -0.7809096767 |
| DL | 0 |
| DB | 0 |
| DC | 0 |
| DO | -0.3036991184 |

##### seen

| Stage / evaluated task | CW | TN | TC | DL | DB | DC | DO | CH |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CW | — | — | — | — | — | — | — | — |
| TN | — | 6.95 | — | — | — | — | — | — |
| TC | — | 7.23 | 12.81 | — | — | — | — | — |
| DL | — | 7.17 | 12.62 | 0.8 | — | — | — | — |
| DB | — | 7.15 | 12.62 | 0.81 | 48.27 | — | — | — |
| DC | — | 7.14 | 12.66 | 0.76 | 48.27 | 0.88 | — | — |
| DO | — | 7.19 | 12.24 | 0.72 | 48.08 | 0.88 | 6.75 | — |
| CH | — | 7.15 | 11.96 | 0.72 | 47.99 | 0.88 | 6.97 | 7.81 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| TN | 0.2 |
| TC | -0.85 |
| DL | -0.08 |
| DB | -0.28 |
| DC | 0 |
| DO | 0.22 |

| Stage | Question-weighted routing accuracy |
| --- | --- |
| CW | 1 |
| TN | 0.992180896 |
| TC | 0.9589621842 |
| DL | 0.9495218686 |
| DB | 0.9498108816 |
| DC | 0.951098218 |
| DO | 0.92782202 |
| CH | 0.9146945515 |

| Stage | Evaluated task | Expert | Question count |
| --- | --- | --- | --- |
| CW | CW | 0 | 3333 |
| TN | CW | 0 | 3307 |
| TN | CW | 1 | 26 |
| TN | TN | 1 | 1388 |
| TN | TN | 0 | 11 |
| TC | CW | 0 | 3305 |
| TC | CW | 2 | 19 |
| TC | CW | 1 | 9 |
| TC | TN | 1 | 1338 |
| TC | TN | 2 | 49 |
| TC | TN | 0 | 12 |
| TC | TC | 1 | 149 |
| TC | TC | 2 | 1012 |
| TC | TC | 0 | 4 |
| DL | CW | 0 | 3305 |
| DL | CW | 2 | 15 |
| DL | CW | 1 | 10 |
| DL | CW | 3 | 3 |
| DL | TN | 1 | 1334 |
| DL | TN | 2 | 54 |
| DL | TN | 0 | 11 |
| DL | TC | 1 | 184 |
| DL | TC | 2 | 939 |
| DL | TC | 3 | 34 |
| DL | TC | 0 | 8 |
| DL | DL | 3 | 479 |
| DL | DL | 2 | 2 |
| DL | DL | 1 | 1 |
| DB | CW | 0 | 3305 |
| DB | CW | 2 | 14 |
| DB | CW | 1 | 12 |
| DB | CW | 3 | 2 |
| DB | TN | 1 | 1339 |
| DB | TN | 2 | 45 |
| DB | TN | 0 | 11 |
| DB | TN | 4 | 4 |
| DB | TC | 1 | 205 |
| DB | TC | 2 | 914 |
| DB | TC | 3 | 28 |
| DB | TC | 4 | 11 |
| DB | TC | 0 | 7 |
| DB | DL | 3 | 479 |
| DB | DL | 4 | 1 |
| DB | DL | 2 | 1 |
| DB | DL | 1 | 1 |
| DB | DB | 4 | 492 |
| DB | DB | 0 | 2 |
| DB | DB | 2 | 1 |
| DC | CW | 0 | 3305 |
| DC | CW | 2 | 14 |
| DC | CW | 1 | 13 |
| DC | CW | 3 | 1 |
| DC | TN | 1 | 1340 |
| DC | TN | 2 | 45 |
| DC | TN | 0 | 11 |
| DC | TN | 4 | 3 |
| DC | TC | 1 | 214 |
| DC | TC | 2 | 904 |
| DC | TC | 3 | 29 |
| DC | TC | 5 | 1 |
| DC | TC | 4 | 10 |
| DC | TC | 0 | 7 |
| DC | DL | 3 | 479 |
| DC | DL | 5 | 1 |
| DC | DL | 2 | 1 |
| DC | DL | 1 | 1 |
| DC | DB | 4 | 492 |
| DC | DB | 0 | 2 |
| DC | DB | 2 | 1 |
| DC | DC | 5 | 365 |
| DO | CW | 0 | 3305 |
| DO | CW | 6 | 11 |
| DO | CW | 1 | 10 |
| DO | CW | 3 | 1 |
| DO | CW | 2 | 6 |
| DO | TN | 1 | 1349 |
| DO | TN | 2 | 32 |
| DO | TN | 0 | 11 |
| DO | TN | 6 | 3 |
| DO | TN | 4 | 4 |
| DO | TC | 1 | 223 |
| DO | TC | 6 | 115 |
| DO | TC | 2 | 795 |
| DO | TC | 3 | 20 |
| DO | TC | 4 | 7 |
| DO | TC | 0 | 5 |
| DO | DL | 3 | 480 |
| DO | DL | 5 | 1 |
| DO | DL | 2 | 1 |
| DO | DB | 4 | 491 |
| DO | DB | 0 | 2 |
| DO | DB | 2 | 2 |
| DO | DC | 5 | 365 |
| DO | DO | 6 | 555 |
| DO | DO | 2 | 53 |
| DO | DO | 1 | 19 |
| DO | DO | 4 | 23 |
| DO | DO | 0 | 8 |
| DO | DO | 5 | 8 |
| DO | DO | 3 | 6 |
| CH | CW | 0 | 3305 |
| CH | CW | 6 | 6 |
| CH | CW | 1 | 10 |
| CH | CW | 2 | 8 |
| CH | CW | 7 | 3 |
| CH | CW | 3 | 1 |
| CH | TN | 1 | 1356 |
| CH | TN | 7 | 3 |
| CH | TN | 2 | 21 |
| CH | TN | 0 | 11 |
| CH | TN | 6 | 3 |
| CH | TN | 4 | 4 |
| CH | TN | 3 | 1 |
| CH | TC | 1 | 247 |
| CH | TC | 6 | 91 |
| CH | TC | 2 | 741 |
| CH | TC | 7 | 60 |
| CH | TC | 3 | 17 |
| CH | TC | 4 | 6 |
| CH | TC | 0 | 3 |
| CH | DL | 3 | 480 |
| CH | DL | 5 | 1 |
| CH | DL | 2 | 1 |
| CH | DB | 4 | 492 |
| CH | DB | 2 | 2 |
| CH | DB | 0 | 1 |
| CH | DC | 5 | 365 |
| CH | DO | 6 | 461 |
| CH | DO | 7 | 127 |
| CH | DO | 1 | 18 |
| CH | DO | 2 | 24 |
| CH | DO | 0 | 7 |
| CH | DO | 5 | 8 |
| CH | DO | 4 | 23 |
| CH | DO | 3 | 4 |
| CH | CH | 7 | 1110 |
| CH | CH | 2 | 32 |
| CH | CH | 0 | 17 |
| CH | CH | 1 | 9 |
| CH | CH | 3 | 1 |
| CH | CH | 5 | 1 |
| CH | CH | 6 | 4 |

#### random

| Run | Subset | AP | Forget (max) | BWT (diagonal) |
| --- | --- | --- | --- | --- |
| random | all | 6.392620977 | 3.114677139 | -2.929765462 |
| random | novel | 6.236972783 | 2.706790218 | -1.819402702 |
| random | seen | 6.327142857 | 3.34 | -3.056666667 |

##### all

| Stage / evaluated task | CW | TN | TC | DL | DB | DC | DO | CH |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CW | 10.23210844 | — | — | — | — | — | — | — |
| TN | 7.713165955 | 6.970391672 | — | — | — | — | — | — |
| TC | 7.699152836 | 6.315078921 | 10.77824324 | — | — | — | — | — |
| DL | 5.707405461 | 5.121521701 | 7.607748794 | 6.276323427 | — | — | — | — |
| DB | 5.941948432 | 4.64750609 | 8.310418706 | 6.819263778 | 16.24742818 | — | — | — |
| DC | 5.091500313 | 4.111166274 | 6.353906806 | 4.245996316 | 13.63185876 | 9.804243375 | — | — |
| DO | 4.497865636 | 3.758703698 | 5.973548384 | 4.777955018 | 13.20926301 | 10.55568476 | 6.083751063 | — |
| CH | 4.851571408 | 4.061433653 | 6.032892426 | 4.560766814 | 11.15206183 | 8.495187126 | 6.730217895 | 5.256836671 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| CW | -5.380537028 |
| TN | -2.908958019 |
| TC | -4.745350812 |
| DL | -1.715556612 |
| DB | -5.095366348 |
| DC | -1.30905625 |
| DO | 0.6464668319 |

##### novel

| Stage / evaluated task | CW | TN | TC | DL | DB | DC | DO | CH |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CW | — | — | — | — | — | — | — | — |
| TN | — | 5.890221259 | — | — | — | — | — | — |
| TC | — | 7.439774135 | 10.40583999 | — | — | — | — | — |
| DL | — | 4.098520735 | 7.570484974 | 5.640509889 | — | — | — | — |
| DB | — | 4.216571395 | 7.268688757 | 4.176087588 | 12.94471563 | — | — | — |
| DC | — | 3.693982585 | 7.375326974 | 3.740933386 | 11.47455055 | 8.474754414 | — | — |
| DO | — | 3.694373345 | 6.300947654 | 5.871588416 | 12.62172594 | 12.01844811 | 7.098948937 | — |
| CH | — | 3.647853521 | 5.595154218 | 3.867608505 | 9.564006352 | 9.869437965 | 6.994513343 | 4.120235577 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| TN | -2.242367738 |
| TC | -4.81068577 |
| DL | -1.772901384 |
| DB | -3.380709276 |
| DC | 1.39468355 |
| DO | -0.1044355944 |

##### seen

| Stage / evaluated task | CW | TN | TC | DL | DB | DC | DO | CH |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CW | — | — | — | — | — | — | — | — |
| TN | — | 6.8 | — | — | — | — | — | — |
| TC | — | 5.8 | 10.74 | — | — | — | — | — |
| DL | — | 4.82 | 8.05 | 5.87 | — | — | — | — |
| DB | — | 4.71 | 7.77 | 5.68 | 16.88 | — | — | — |
| DC | — | 3.56 | 6.49 | 5.12 | 14.75 | 10.02 | — | — |
| DO | — | 3.79 | 6.75 | 5.16 | 14.73 | 11.72 | 7.43 | — |
| CH | — | 4.02 | 6.28 | 4.18 | 9.64 | 8.58 | 6.7 | 4.89 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| TN | -2.78 |
| TC | -4.46 |
| DL | -1.69 |
| DB | -7.24 |
| DC | -1.44 |
| DO | -0.73 |

| Stage | Question-weighted routing accuracy |
| --- | --- |
| CW | 1 |
| TN | 0.4930262046 |
| TC | 0.336272681 |
| DL | 0.2461200815 |
| DB | 0.1949374454 |
| DC | 0.1671501589 |
| DO | 0.1411958033 |
| CH | 0.1211887727 |

| Stage | Evaluated task | Expert | Question count |
| --- | --- | --- | --- |
| CW | CW | 0 | 3333 |
| TN | CW | 1 | 1719 |
| TN | CW | 0 | 1614 |
| TN | TN | 1 | 719 |
| TN | TN | 0 | 680 |
| TC | CW | 2 | 1104 |
| TC | CW | 0 | 1135 |
| TC | CW | 1 | 1094 |
| TC | TN | 2 | 451 |
| TC | TN | 0 | 472 |
| TC | TN | 1 | 476 |
| TC | TC | 2 | 372 |
| TC | TC | 0 | 395 |
| TC | TC | 1 | 398 |
| DL | CW | 1 | 895 |
| DL | CW | 3 | 824 |
| DL | CW | 2 | 838 |
| DL | CW | 0 | 776 |
| DL | TN | 1 | 374 |
| DL | TN | 3 | 345 |
| DL | TN | 2 | 368 |
| DL | TN | 0 | 312 |
| DL | TC | 1 | 322 |
| DL | TC | 3 | 286 |
| DL | TC | 2 | 297 |
| DL | TC | 0 | 260 |
| DL | DL | 1 | 129 |
| DL | DL | 3 | 123 |
| DL | DL | 2 | 123 |
| DL | DL | 0 | 107 |
| DB | CW | 2 | 670 |
| DB | CW | 3 | 728 |
| DB | CW | 1 | 659 |
| DB | CW | 0 | 636 |
| DB | CW | 4 | 640 |
| DB | TN | 2 | 282 |
| DB | TN | 3 | 300 |
| DB | TN | 1 | 270 |
| DB | TN | 0 | 275 |
| DB | TN | 4 | 272 |
| DB | TC | 2 | 233 |
| DB | TC | 3 | 256 |
| DB | TC | 1 | 231 |
| DB | TC | 0 | 230 |
| DB | TC | 4 | 215 |
| DB | DL | 2 | 83 |
| DB | DL | 3 | 104 |
| DB | DL | 1 | 102 |
| DB | DL | 0 | 97 |
| DB | DL | 4 | 96 |
| DB | DB | 2 | 86 |
| DB | DB | 3 | 107 |
| DB | DB | 1 | 106 |
| DB | DB | 0 | 99 |
| DB | DB | 4 | 97 |
| DC | CW | 5 | 579 |
| DC | CW | 3 | 573 |
| DC | CW | 4 | 527 |
| DC | CW | 1 | 567 |
| DC | CW | 0 | 562 |
| DC | CW | 2 | 525 |
| DC | TN | 5 | 246 |
| DC | TN | 3 | 242 |
| DC | TN | 4 | 245 |
| DC | TN | 1 | 231 |
| DC | TN | 0 | 230 |
| DC | TN | 2 | 205 |
| DC | TC | 5 | 207 |
| DC | TC | 3 | 209 |
| DC | TC | 4 | 206 |
| DC | TC | 1 | 192 |
| DC | TC | 0 | 186 |
| DC | TC | 2 | 165 |
| DC | DL | 5 | 99 |
| DC | DL | 3 | 87 |
| DC | DL | 4 | 85 |
| DC | DL | 1 | 66 |
| DC | DL | 0 | 72 |
| DC | DL | 2 | 73 |
| DC | DB | 5 | 100 |
| DC | DB | 3 | 89 |
| DC | DB | 4 | 88 |
| DC | DB | 1 | 67 |
| DC | DB | 0 | 75 |
| DC | DB | 2 | 76 |
| DC | DC | 5 | 77 |
| DC | DC | 3 | 68 |
| DC | DC | 4 | 65 |
| DC | DC | 1 | 44 |
| DC | DC | 0 | 57 |
| DC | DC | 2 | 54 |
| DO | CW | 6 | 486 |
| DO | CW | 2 | 460 |
| DO | CW | 5 | 513 |
| DO | CW | 4 | 446 |
| DO | CW | 1 | 459 |
| DO | CW | 0 | 471 |
| DO | CW | 3 | 498 |
| DO | TN | 6 | 206 |
| DO | TN | 2 | 200 |
| DO | TN | 5 | 223 |
| DO | TN | 4 | 189 |
| DO | TN | 1 | 183 |
| DO | TN | 0 | 194 |
| DO | TN | 3 | 204 |
| DO | TC | 6 | 175 |
| DO | TC | 2 | 172 |
| DO | TC | 5 | 188 |
| DO | TC | 4 | 152 |
| DO | TC | 1 | 147 |
| DO | TC | 0 | 164 |
| DO | TC | 3 | 167 |
| DO | DL | 6 | 74 |
| DO | DL | 2 | 73 |
| DO | DL | 5 | 62 |
| DO | DL | 4 | 65 |
| DO | DL | 1 | 58 |
| DO | DL | 0 | 76 |
| DO | DL | 3 | 74 |
| DO | DB | 6 | 75 |
| DO | DB | 2 | 75 |
| DO | DB | 5 | 63 |
| DO | DB | 4 | 66 |
| DO | DB | 1 | 60 |
| DO | DB | 0 | 79 |
| DO | DB | 3 | 77 |
| DO | DC | 6 | 51 |
| DO | DC | 2 | 53 |
| DO | DC | 5 | 47 |
| DO | DC | 4 | 55 |
| DO | DC | 1 | 39 |
| DO | DC | 0 | 63 |
| DO | DC | 3 | 57 |
| DO | DO | 6 | 104 |
| DO | DO | 2 | 101 |
| DO | DO | 5 | 95 |
| DO | DO | 4 | 88 |
| DO | DO | 1 | 78 |
| DO | DO | 0 | 100 |
| DO | DO | 3 | 106 |
| CH | CW | 1 | 457 |
| CH | CW | 7 | 410 |
| CH | CW | 6 | 434 |
| CH | CW | 5 | 438 |
| CH | CW | 2 | 404 |
| CH | CW | 3 | 414 |
| CH | CW | 4 | 381 |
| CH | CW | 0 | 395 |
| CH | TN | 1 | 188 |
| CH | TN | 7 | 172 |
| CH | TN | 6 | 185 |
| CH | TN | 5 | 186 |
| CH | TN | 2 | 183 |
| CH | TN | 3 | 173 |
| CH | TN | 4 | 142 |
| CH | TN | 0 | 170 |
| CH | TC | 1 | 162 |
| CH | TC | 7 | 139 |
| CH | TC | 6 | 154 |
| CH | TC | 5 | 160 |
| CH | TC | 2 | 143 |
| CH | TC | 3 | 147 |
| CH | TC | 4 | 120 |
| CH | TC | 0 | 140 |
| CH | DL | 1 | 60 |
| CH | DL | 7 | 60 |
| CH | DL | 6 | 62 |
| CH | DL | 5 | 69 |
| CH | DL | 2 | 61 |
| CH | DL | 3 | 63 |
| CH | DL | 4 | 42 |
| CH | DL | 0 | 65 |
| CH | DB | 1 | 62 |
| CH | DB | 7 | 61 |
| CH | DB | 6 | 64 |
| CH | DB | 5 | 69 |
| CH | DB | 2 | 61 |
| CH | DB | 3 | 64 |
| CH | DB | 4 | 46 |
| CH | DB | 0 | 68 |
| CH | DC | 1 | 43 |
| CH | DC | 7 | 50 |
| CH | DC | 6 | 46 |
| CH | DC | 5 | 46 |
| CH | DC | 2 | 46 |
| CH | DC | 3 | 50 |
| CH | DC | 4 | 35 |
| CH | DC | 0 | 49 |
| CH | DO | 1 | 88 |
| CH | DO | 7 | 81 |
| CH | DO | 6 | 81 |
| CH | DO | 5 | 91 |
| CH | DO | 2 | 85 |
| CH | DO | 3 | 87 |
| CH | DO | 4 | 70 |
| CH | DO | 0 | 89 |
| CH | CH | 1 | 163 |
| CH | CH | 7 | 139 |
| CH | CH | 6 | 154 |
| CH | CH | 5 | 161 |
| CH | CH | 2 | 145 |
| CH | CH | 3 | 149 |
| CH | CH | 4 | 121 |
| CH | CH | 0 | 142 |

#### uniform

| Run | Subset | AP | Forget (max) | BWT (diagonal) |
| --- | --- | --- | --- | --- |
| uniform | all | 2.472687492 | 3.810549026 | -3.810549026 |
| uniform | novel | 2.096400791 | 2.45711827 | -2.125687388 |
| uniform | seen | 2.618571429 | 3.145 | -3.145 |

##### all

| Stage / evaluated task | CW | TN | TC | DL | DB | DC | DO | CH |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CW | 10.23210844 | — | — | — | — | — | — | — |
| TN | 8.862353044 | 6.768951457 | — | — | — | — | — | — |
| TC | 8.417588927 | 6.447239372 | 11.31828485 | — | — | — | — | — |
| DL | 4.832886373 | 5.310652862 | 8.542247779 | 2.928418809 | — | — | — | — |
| DB | 3.185811852 | 4.345056645 | 5.792185899 | 2.540589501 | 8.555200635 | — | — | — |
| DC | 1.915614283 | 3.044419345 | 3.455534819 | 1.352709548 | 5.451186364 | 2.455580463 | — | — |
| DO | 1.646470622 | 2.415221656 | 2.91913707 | 1.941665739 | 4.479265289 | 1.995802796 | 1.750455891 | — |
| CH | 1.783564783 | 2.72958765 | 2.574207355 | 1.575960538 | 4.812879543 | 2.074705986 | 1.784251504 | 2.44634258 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| CW | -8.448543652 |
| TN | -4.039363807 |
| TC | -8.744077494 |
| DL | -1.352458271 |
| DB | -3.742321092 |
| DC | -0.3808744771 |
| DO | 0.03379561348 |

##### novel

| Stage / evaluated task | CW | TN | TC | DL | DB | DC | DO | CH |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CW | — | — | — | — | — | — | — | — |
| TN | — | 5.941440051 | — | — | — | — | — | — |
| TC | — | 5.503960532 | 7.828813639 | — | — | — | — | — |
| DL | — | 5.361550142 | 4.270191341 | 3.107585058 | — | — | — | — |
| DB | — | 4.299575801 | 2.779334344 | 5.096170349 | 5.742258035 | — | — | — |
| DC | — | 2.121859286 | 1.625853677 | 1.118527343 | 4.521271942 | 1.712454212 | — | — |
| DO | — | 1.42147093 | 1.26973674 | 3.499219485 | 2.757485428 | 1.712454212 | 1.245392049 | — |
| CH | — | 1.992949106 | 1.209120402 | 2.441554568 | 4.070483637 | 1.725320129 | 1.384390876 | 1.850986822 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| TN | -3.948490945 |
| TC | -6.619693237 |
| DL | -0.6660304902 |
| DB | -1.671774398 |
| DC | 0.0128659161 |
| DO | 0.1389988275 |

##### seen

| Stage / evaluated task | CW | TN | TC | DL | DB | DC | DO | CH |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CW | — | — | — | — | — | — | — | — |
| TN | — | 6.85 | — | — | — | — | — | — |
| TC | — | 6.54 | 11.7 | — | — | — | — | — |
| DL | — | 5.31 | 9.01 | 2.91 | — | — | — | — |
| DB | — | 4.35 | 6.12 | 2.21 | 8.89 | — | — | — |
| DC | — | 3.14 | 3.65 | 1.38 | 5.56 | 2.54 | — | — |
| DO | — | 2.51 | 3.1 | 1.74 | 4.69 | 2.03 | 1.8 | — |
| CH | — | 2.8 | 2.72 | 1.46 | 4.9 | 2.12 | 1.82 | 2.51 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| TN | -4.05 |
| TC | -8.98 |
| DL | -1.45 |
| DB | -3.99 |
| DC | -0.42 |
| DO | 0.02 |

| Stage | Question-weighted routing accuracy |
| --- | --- |
| CW | 0 |
| TN | 0 |
| TC | 0 |
| DL | 0 |
| DB | 0 |
| DC | 0 |
| DO | 0 |
| CH | 0 |

| Stage | Evaluated task | Expert | Question count |
| --- | --- | --- | --- |
| CW | CW | -1 | 3333 |
| TN | CW | -1 | 3333 |
| TN | TN | -1 | 1399 |
| TC | CW | -1 | 3333 |
| TC | TN | -1 | 1399 |
| TC | TC | -1 | 1165 |
| DL | CW | -1 | 3333 |
| DL | TN | -1 | 1399 |
| DL | TC | -1 | 1165 |
| DL | DL | -1 | 482 |
| DB | CW | -1 | 3333 |
| DB | TN | -1 | 1399 |
| DB | TC | -1 | 1165 |
| DB | DL | -1 | 482 |
| DB | DB | -1 | 495 |
| DC | CW | -1 | 3333 |
| DC | TN | -1 | 1399 |
| DC | TC | -1 | 1165 |
| DC | DL | -1 | 482 |
| DC | DB | -1 | 495 |
| DC | DC | -1 | 365 |
| DO | CW | -1 | 3333 |
| DO | TN | -1 | 1399 |
| DO | TC | -1 | 1165 |
| DO | DL | -1 | 482 |
| DO | DB | -1 | 495 |
| DO | DC | -1 | 365 |
| DO | DO | -1 | 672 |
| CH | CW | -1 | 3333 |
| CH | TN | -1 | 1399 |
| CH | TC | -1 | 1165 |
| CH | DL | -1 | 482 |
| CH | DB | -1 | 495 |
| CH | DC | -1 | 365 |
| CH | DO | -1 | 672 |
| CH | CH | -1 | 1174 |

### A-MEM-VQA-STD (memory)

#### native / prefix 100

| Run | Subset | AP | Forget (max) | BWT (diagonal) |
| --- | --- | --- | --- | --- |
| native / prefix 100 | all | 39.423 | 0.7644444444 | -0.7544444444 |

##### all

| Stage / evaluated task | q_recognition | q_location | q_judge | q_commonsense | q_count | q_action | q_color | q_type | q_subcategory | q_causal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| q_recognition | 30.36 | — | — | — | — | — | — | — | — | — |
| q_location | 30.33 | 22.16 | — | — | — | — | — | — | — | — |
| q_judge | 30.33 | 22.16 | 68.26 | — | — | — | — | — | — | — |
| q_commonsense | 30.14 | 22 | 68.04 | 67.27 | — | — | — | — | — | — |
| q_count | 30 | 22.16 | 67.79 | 67.05 | 37.57 | — | — | — | — | — |
| q_action | 27.84 | 22 | 67.42 | 67.15 | 37.53 | 51.78 | — | — | — | — |
| q_color | 27.11 | 22.16 | 67.2 | 67.29 | 37.47 | 51.68 | 48.59 | — | — | — |
| q_type | 26.24 | 22 | 67.25 | 67.14 | 37.47 | 51.83 | 48.59 | 26.24 | — | — |
| q_subcategory | 25.54 | 22.16 | 67.1 | 66.85 | 37.47 | 51.74 | 48.61 | 26.24 | 41.74 | — |
| q_causal | 25.6 | 22 | 67.18 | 66.84 | 37.49 | 52 | 48.61 | 26.24 | 41.22 | 7.05 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| q_recognition | -4.76 |
| q_location | -0.16 |
| q_judge | -1.08 |
| q_commonsense | -0.43 |
| q_count | -0.08 |
| q_action | 0.22 |
| q_color | 0.02 |
| q_type | 0 |
| q_subcategory | -0.52 |

| Stage | Question-weighted routing accuracy |
| --- | --- |
| q_recognition | 1 |
| q_location | 0.9947106908 |
| q_judge | 0.9971711457 |
| q_commonsense | 0.964081745 |
| q_count | 0.963760107 |
| q_action | 0.8905408317 |
| q_color | 0.8849007516 |
| q_type | 0.8769512474 |
| q_subcategory | 0.8308757147 |
| q_causal | 0.8342781638 |

| Stage | Evaluated task | Expert | Question count |
| --- | --- | --- | --- |
| q_recognition | q_recognition | 0 | 5628 |
| q_location | q_recognition | 0 | 5609 |
| q_location | q_recognition | 1 | 19 |
| q_location | q_location | 1 | 597 |
| q_location | q_location | 0 | 14 |
| q_judge | q_recognition | 0 | 5609 |
| q_judge | q_recognition | 1 | 18 |
| q_judge | q_recognition | 2 | 1 |
| q_judge | q_location | 1 | 599 |
| q_judge | q_location | 0 | 12 |
| q_judge | q_judge | 2 | 7187 |
| q_judge | q_judge | 0 | 7 |
| q_commonsense | q_recognition | 0 | 5557 |
| q_commonsense | q_recognition | 1 | 14 |
| q_commonsense | q_recognition | 3 | 57 |
| q_commonsense | q_location | 1 | 599 |
| q_commonsense | q_location | 0 | 12 |
| q_commonsense | q_judge | 2 | 6770 |
| q_commonsense | q_judge | 3 | 416 |
| q_commonsense | q_judge | 0 | 8 |
| q_commonsense | q_commonsense | 3 | 1085 |
| q_commonsense | q_commonsense | 2 | 14 |
| q_commonsense | q_commonsense | 0 | 1 |
| q_count | q_recognition | 0 | 5489 |
| q_count | q_recognition | 1 | 18 |
| q_count | q_recognition | 3 | 69 |
| q_count | q_recognition | 4 | 52 |
| q_count | q_location | 1 | 599 |
| q_count | q_location | 0 | 12 |
| q_count | q_judge | 2 | 6790 |
| q_count | q_judge | 3 | 367 |
| q_count | q_judge | 4 | 36 |
| q_count | q_judge | 0 | 1 |
| q_count | q_commonsense | 3 | 1083 |
| q_count | q_commonsense | 2 | 14 |
| q_count | q_commonsense | 0 | 1 |
| q_count | q_commonsense | 4 | 2 |
| q_count | q_count | 4 | 2607 |
| q_count | q_count | 0 | 51 |
| q_action | q_recognition | 5 | 573 |
| q_action | q_recognition | 0 | 4900 |
| q_action | q_recognition | 1 | 21 |
| q_action | q_recognition | 3 | 78 |
| q_action | q_recognition | 4 | 56 |
| q_action | q_location | 1 | 600 |
| q_action | q_location | 0 | 11 |
| q_action | q_judge | 2 | 6128 |
| q_action | q_judge | 5 | 636 |
| q_action | q_judge | 3 | 372 |
| q_action | q_judge | 4 | 50 |
| q_action | q_judge | 0 | 8 |
| q_action | q_commonsense | 3 | 1085 |
| q_action | q_commonsense | 2 | 10 |
| q_action | q_commonsense | 0 | 1 |
| q_action | q_commonsense | 5 | 2 |
| q_action | q_commonsense | 4 | 2 |
| q_action | q_count | 4 | 2619 |
| q_action | q_count | 0 | 39 |
| q_action | q_action | 5 | 1200 |
| q_action | q_action | 2 | 128 |
| q_action | q_action | 0 | 29 |
| q_action | q_action | 3 | 16 |
| q_color | q_recognition | 5 | 582 |
| q_color | q_recognition | 0 | 4548 |
| q_color | q_recognition | 1 | 34 |
| q_color | q_recognition | 6 | 308 |
| q_color | q_recognition | 3 | 91 |
| q_color | q_recognition | 4 | 65 |
| q_color | q_location | 1 | 602 |
| q_color | q_location | 0 | 9 |
| q_color | q_judge | 2 | 6127 |
| q_color | q_judge | 3 | 376 |
| q_color | q_judge | 5 | 608 |
| q_color | q_judge | 4 | 52 |
| q_color | q_judge | 0 | 11 |
| q_color | q_judge | 6 | 20 |
| q_color | q_commonsense | 3 | 1089 |
| q_color | q_commonsense | 2 | 6 |
| q_color | q_commonsense | 5 | 2 |
| q_color | q_commonsense | 6 | 1 |
| q_color | q_commonsense | 4 | 2 |
| q_color | q_count | 4 | 2617 |
| q_color | q_count | 6 | 13 |
| q_color | q_count | 0 | 27 |
| q_color | q_count | 5 | 1 |
| q_color | q_action | 5 | 1196 |
| q_color | q_action | 2 | 133 |
| q_color | q_action | 0 | 28 |
| q_color | q_action | 3 | 13 |
| q_color | q_action | 6 | 3 |
| q_color | q_color | 6 | 2188 |
| q_color | q_color | 0 | 3 |
| q_color | q_color | 3 | 1 |
| q_type | q_recognition | 5 | 637 |
| q_type | q_recognition | 0 | 4213 |
| q_type | q_recognition | 1 | 53 |
| q_type | q_recognition | 7 | 229 |
| q_type | q_recognition | 6 | 311 |
| q_type | q_recognition | 4 | 61 |
| q_type | q_recognition | 3 | 122 |
| q_type | q_recognition | 2 | 2 |
| q_type | q_location | 1 | 605 |
| q_type | q_location | 0 | 6 |
| q_type | q_judge | 2 | 6170 |
| q_type | q_judge | 5 | 594 |
| q_type | q_judge | 3 | 353 |
| q_type | q_judge | 4 | 49 |
| q_type | q_judge | 7 | 6 |
| q_type | q_judge | 0 | 5 |
| q_type | q_judge | 6 | 17 |
| q_type | q_commonsense | 3 | 1088 |
| q_type | q_commonsense | 2 | 7 |
| q_type | q_commonsense | 5 | 2 |
| q_type | q_commonsense | 6 | 1 |
| q_type | q_commonsense | 4 | 2 |
| q_type | q_count | 4 | 2619 |
| q_type | q_count | 6 | 12 |
| q_type | q_count | 0 | 27 |
| q_type | q_action | 5 | 1186 |
| q_type | q_action | 3 | 13 |
| q_type | q_action | 2 | 142 |
| q_type | q_action | 0 | 29 |
| q_type | q_action | 6 | 3 |
| q_type | q_color | 6 | 2187 |
| q_type | q_color | 0 | 4 |
| q_type | q_color | 3 | 1 |
| q_type | q_type | 7 | 1089 |
| q_subcategory | q_recognition | 5 | 648 |
| q_subcategory | q_recognition | 0 | 3827 |
| q_subcategory | q_recognition | 1 | 53 |
| q_subcategory | q_recognition | 7 | 208 |
| q_subcategory | q_recognition | 6 | 322 |
| q_subcategory | q_recognition | 8 | 448 |
| q_subcategory | q_recognition | 3 | 53 |
| q_subcategory | q_recognition | 4 | 66 |
| q_subcategory | q_recognition | 2 | 3 |
| q_subcategory | q_location | 1 | 604 |
| q_subcategory | q_location | 0 | 5 |
| q_subcategory | q_location | 8 | 2 |
| q_subcategory | q_judge | 2 | 6232 |
| q_subcategory | q_judge | 5 | 591 |
| q_subcategory | q_judge | 3 | 211 |
| q_subcategory | q_judge | 4 | 56 |
| q_subcategory | q_judge | 8 | 71 |
| q_subcategory | q_judge | 7 | 8 |
| q_subcategory | q_judge | 6 | 22 |
| q_subcategory | q_judge | 0 | 3 |
| q_subcategory | q_commonsense | 3 | 1022 |
| q_subcategory | q_commonsense | 8 | 51 |
| q_subcategory | q_commonsense | 2 | 18 |
| q_subcategory | q_commonsense | 4 | 5 |
| q_subcategory | q_commonsense | 5 | 2 |
| q_subcategory | q_commonsense | 6 | 1 |
| q_subcategory | q_commonsense | 0 | 1 |
| q_subcategory | q_count | 4 | 2625 |
| q_subcategory | q_count | 6 | 12 |
| q_subcategory | q_count | 0 | 17 |
| q_subcategory | q_count | 8 | 4 |
| q_subcategory | q_action | 5 | 1180 |
| q_subcategory | q_action | 2 | 153 |
| q_subcategory | q_action | 0 | 24 |
| q_subcategory | q_action | 8 | 7 |
| q_subcategory | q_action | 6 | 3 |
| q_subcategory | q_action | 3 | 6 |
| q_subcategory | q_color | 6 | 2188 |
| q_subcategory | q_color | 0 | 4 |
| q_subcategory | q_type | 7 | 1089 |
| q_subcategory | q_subcategory | 1 | 202 |
| q_subcategory | q_subcategory | 3 | 282 |
| q_subcategory | q_subcategory | 0 | 176 |
| q_subcategory | q_subcategory | 8 | 560 |
| q_subcategory | q_subcategory | 7 | 82 |
| q_subcategory | q_subcategory | 6 | 27 |
| q_subcategory | q_subcategory | 5 | 47 |
| q_subcategory | q_subcategory | 2 | 23 |
| q_subcategory | q_subcategory | 4 | 17 |
| q_causal | q_recognition | 5 | 604 |
| q_causal | q_recognition | 0 | 3857 |
| q_causal | q_recognition | 1 | 49 |
| q_causal | q_recognition | 7 | 228 |
| q_causal | q_recognition | 6 | 331 |
| q_causal | q_recognition | 8 | 417 |
| q_causal | q_recognition | 9 | 19 |
| q_causal | q_recognition | 3 | 54 |
| q_causal | q_recognition | 4 | 67 |
| q_causal | q_recognition | 2 | 2 |
| q_causal | q_location | 1 | 602 |
| q_causal | q_location | 0 | 6 |
| q_causal | q_location | 8 | 3 |
| q_causal | q_judge | 2 | 6317 |
| q_causal | q_judge | 3 | 241 |
| q_causal | q_judge | 5 | 499 |
| q_causal | q_judge | 4 | 54 |
| q_causal | q_judge | 8 | 45 |
| q_causal | q_judge | 7 | 10 |
| q_causal | q_judge | 6 | 23 |
| q_causal | q_judge | 9 | 4 |
| q_causal | q_judge | 0 | 1 |
| q_causal | q_commonsense | 3 | 1030 |
| q_causal | q_commonsense | 8 | 44 |
| q_causal | q_commonsense | 9 | 1 |
| q_causal | q_commonsense | 2 | 18 |
| q_causal | q_commonsense | 4 | 3 |
| q_causal | q_commonsense | 5 | 2 |
| q_causal | q_commonsense | 6 | 1 |
| q_causal | q_commonsense | 0 | 1 |
| q_causal | q_count | 4 | 2626 |
| q_causal | q_count | 6 | 11 |
| q_causal | q_count | 8 | 4 |
| q_causal | q_count | 0 | 17 |
| q_causal | q_action | 5 | 1146 |
| q_causal | q_action | 2 | 184 |
| q_causal | q_action | 0 | 29 |
| q_causal | q_action | 8 | 7 |
| q_causal | q_action | 6 | 3 |
| q_causal | q_action | 3 | 4 |
| q_causal | q_color | 6 | 2189 |
| q_causal | q_color | 0 | 3 |
| q_causal | q_type | 7 | 1089 |
| q_causal | q_subcategory | 1 | 204 |
| q_causal | q_subcategory | 3 | 300 |
| q_causal | q_subcategory | 0 | 174 |
| q_causal | q_subcategory | 8 | 519 |
| q_causal | q_subcategory | 7 | 99 |
| q_causal | q_subcategory | 6 | 27 |
| q_causal | q_subcategory | 5 | 47 |
| q_causal | q_subcategory | 2 | 25 |
| q_causal | q_subcategory | 4 | 18 |
| q_causal | q_subcategory | 9 | 3 |
| q_causal | q_causal | 9 | 198 |
| q_causal | q_causal | 7 | 2 |

#### native / prefix 200

| Run | Subset | AP | Forget (max) | BWT (diagonal) |
| --- | --- | --- | --- | --- |
| native / prefix 200 | all | 39.907 | 0.5233333333 | -0.5033333333 |

##### all

| Stage / evaluated task | q_recognition | q_location | q_judge | q_commonsense | q_count | q_action | q_color | q_type | q_subcategory | q_causal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| q_recognition | 30.36 | — | — | — | — | — | — | — | — | — |
| q_location | 30.34 | 22 | — | — | — | — | — | — | — | — |
| q_judge | 30.36 | 22 | 68.3 | — | — | — | — | — | — | — |
| q_commonsense | 30.27 | 22 | 68.18 | 67.23 | — | — | — | — | — | — |
| q_count | 30.15 | 22 | 67.96 | 67.14 | 37.61 | — | — | — | — | — |
| q_action | 29.18 | 22 | 67.58 | 67.41 | 37.61 | 51.72 | — | — | — | — |
| q_color | 28.69 | 22 | 67.54 | 67.32 | 37.46 | 51.58 | 48.61 | — | — | — |
| q_type | 28.03 | 22 | 67.49 | 67.41 | 37.46 | 51.65 | 48.61 | 26.24 | — | — |
| q_subcategory | 27.28 | 22 | 67.46 | 67.04 | 37.46 | 51.65 | 48.61 | 26.24 | 44.48 | — |
| q_causal | 27.32 | 22 | 67.48 | 67.01 | 37.46 | 51.92 | 48.61 | 26.24 | 43.98 | 7.05 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| q_recognition | -3.04 |
| q_location | 0 |
| q_judge | -0.82 |
| q_commonsense | -0.22 |
| q_count | -0.15 |
| q_action | 0.2 |
| q_color | 0 |
| q_type | 0 |
| q_subcategory | -0.5 |

| Stage | Question-weighted routing accuracy |
| --- | --- |
| q_recognition | 1 |
| q_location | 0.9958326655 |
| q_judge | 0.997915581 |
| q_commonsense | 0.9781187642 |
| q_count | 0.9739398522 |
| q_action | 0.917151476 |
| q_color | 0.9130853729 |
| q_type | 0.9078507668 |
| q_subcategory | 0.8647951507 |
| q_causal | 0.8671412131 |

| Stage | Evaluated task | Expert | Question count |
| --- | --- | --- | --- |
| q_recognition | q_recognition | 0 | 5628 |
| q_location | q_recognition | 0 | 5610 |
| q_location | q_recognition | 1 | 18 |
| q_location | q_location | 1 | 603 |
| q_location | q_location | 0 | 8 |
| q_judge | q_recognition | 0 | 5611 |
| q_judge | q_recognition | 1 | 16 |
| q_judge | q_recognition | 2 | 1 |
| q_judge | q_location | 1 | 601 |
| q_judge | q_location | 0 | 10 |
| q_judge | q_judge | 2 | 7193 |
| q_judge | q_judge | 0 | 1 |
| q_commonsense | q_recognition | 0 | 5580 |
| q_commonsense | q_recognition | 1 | 16 |
| q_commonsense | q_recognition | 3 | 31 |
| q_commonsense | q_recognition | 2 | 1 |
| q_commonsense | q_location | 1 | 601 |
| q_commonsense | q_location | 0 | 10 |
| q_commonsense | q_judge | 2 | 6939 |
| q_commonsense | q_judge | 3 | 253 |
| q_commonsense | q_judge | 0 | 2 |
| q_commonsense | q_commonsense | 3 | 1095 |
| q_commonsense | q_commonsense | 0 | 2 |
| q_commonsense | q_commonsense | 2 | 3 |
| q_count | q_recognition | 0 | 5538 |
| q_count | q_recognition | 1 | 16 |
| q_count | q_recognition | 3 | 36 |
| q_count | q_recognition | 4 | 37 |
| q_count | q_recognition | 2 | 1 |
| q_count | q_location | 1 | 601 |
| q_count | q_location | 0 | 10 |
| q_count | q_judge | 2 | 6911 |
| q_count | q_judge | 3 | 259 |
| q_count | q_judge | 4 | 24 |
| q_count | q_commonsense | 3 | 1096 |
| q_count | q_commonsense | 0 | 2 |
| q_count | q_commonsense | 2 | 1 |
| q_count | q_commonsense | 4 | 1 |
| q_count | q_count | 4 | 2597 |
| q_count | q_count | 0 | 61 |
| q_action | q_recognition | 0 | 5252 |
| q_action | q_recognition | 1 | 21 |
| q_action | q_recognition | 5 | 271 |
| q_action | q_recognition | 3 | 46 |
| q_action | q_recognition | 4 | 38 |
| q_action | q_location | 1 | 603 |
| q_action | q_location | 0 | 8 |
| q_action | q_judge | 2 | 6202 |
| q_action | q_judge | 3 | 286 |
| q_action | q_judge | 5 | 671 |
| q_action | q_judge | 4 | 31 |
| q_action | q_judge | 0 | 4 |
| q_action | q_commonsense | 3 | 1096 |
| q_action | q_commonsense | 0 | 1 |
| q_action | q_commonsense | 2 | 1 |
| q_action | q_commonsense | 5 | 2 |
| q_action | q_count | 4 | 2600 |
| q_action | q_count | 0 | 58 |
| q_action | q_action | 5 | 1273 |
| q_action | q_action | 0 | 37 |
| q_action | q_action | 2 | 55 |
| q_action | q_action | 3 | 8 |
| q_color | q_recognition | 0 | 4978 |
| q_color | q_recognition | 1 | 38 |
| q_color | q_recognition | 6 | 252 |
| q_color | q_recognition | 5 | 257 |
| q_color | q_recognition | 3 | 58 |
| q_color | q_recognition | 4 | 45 |
| q_color | q_location | 1 | 604 |
| q_color | q_location | 0 | 7 |
| q_color | q_judge | 2 | 6201 |
| q_color | q_judge | 3 | 282 |
| q_color | q_judge | 5 | 661 |
| q_color | q_judge | 4 | 35 |
| q_color | q_judge | 0 | 7 |
| q_color | q_judge | 6 | 8 |
| q_color | q_commonsense | 3 | 1095 |
| q_color | q_commonsense | 0 | 2 |
| q_color | q_commonsense | 2 | 1 |
| q_color | q_commonsense | 5 | 2 |
| q_color | q_count | 4 | 2611 |
| q_color | q_count | 6 | 11 |
| q_color | q_count | 0 | 35 |
| q_color | q_count | 5 | 1 |
| q_color | q_action | 5 | 1271 |
| q_color | q_action | 2 | 51 |
| q_color | q_action | 0 | 40 |
| q_color | q_action | 6 | 3 |
| q_color | q_action | 3 | 8 |
| q_color | q_color | 6 | 2192 |
| q_type | q_recognition | 0 | 4754 |
| q_type | q_recognition | 1 | 49 |
| q_type | q_recognition | 7 | 142 |
| q_type | q_recognition | 6 | 269 |
| q_type | q_recognition | 5 | 284 |
| q_type | q_recognition | 3 | 84 |
| q_type | q_recognition | 4 | 44 |
| q_type | q_recognition | 2 | 2 |
| q_type | q_location | 1 | 606 |
| q_type | q_location | 0 | 5 |
| q_type | q_judge | 2 | 6213 |
| q_type | q_judge | 3 | 280 |
| q_type | q_judge | 5 | 644 |
| q_type | q_judge | 0 | 6 |
| q_type | q_judge | 4 | 35 |
| q_type | q_judge | 7 | 5 |
| q_type | q_judge | 6 | 11 |
| q_type | q_commonsense | 3 | 1096 |
| q_type | q_commonsense | 2 | 1 |
| q_type | q_commonsense | 5 | 2 |
| q_type | q_commonsense | 4 | 1 |
| q_type | q_count | 4 | 2611 |
| q_type | q_count | 6 | 11 |
| q_type | q_count | 0 | 35 |
| q_type | q_count | 5 | 1 |
| q_type | q_action | 5 | 1271 |
| q_type | q_action | 0 | 36 |
| q_type | q_action | 2 | 54 |
| q_type | q_action | 3 | 9 |
| q_type | q_action | 6 | 3 |
| q_type | q_color | 6 | 2192 |
| q_type | q_type | 7 | 1089 |
| q_subcategory | q_recognition | 0 | 4321 |
| q_subcategory | q_recognition | 1 | 36 |
| q_subcategory | q_recognition | 7 | 134 |
| q_subcategory | q_recognition | 8 | 477 |
| q_subcategory | q_recognition | 6 | 276 |
| q_subcategory | q_recognition | 5 | 302 |
| q_subcategory | q_recognition | 4 | 46 |
| q_subcategory | q_recognition | 3 | 35 |
| q_subcategory | q_recognition | 2 | 1 |
| q_subcategory | q_location | 1 | 606 |
| q_subcategory | q_location | 0 | 4 |
| q_subcategory | q_location | 8 | 1 |
| q_subcategory | q_judge | 2 | 6254 |
| q_subcategory | q_judge | 3 | 162 |
| q_subcategory | q_judge | 5 | 616 |
| q_subcategory | q_judge | 8 | 99 |
| q_subcategory | q_judge | 4 | 37 |
| q_subcategory | q_judge | 7 | 7 |
| q_subcategory | q_judge | 0 | 5 |
| q_subcategory | q_judge | 6 | 14 |
| q_subcategory | q_commonsense | 3 | 1050 |
| q_subcategory | q_commonsense | 8 | 42 |
| q_subcategory | q_commonsense | 2 | 2 |
| q_subcategory | q_commonsense | 7 | 1 |
| q_subcategory | q_commonsense | 5 | 2 |
| q_subcategory | q_commonsense | 0 | 1 |
| q_subcategory | q_commonsense | 6 | 1 |
| q_subcategory | q_commonsense | 4 | 1 |
| q_subcategory | q_count | 4 | 2619 |
| q_subcategory | q_count | 6 | 11 |
| q_subcategory | q_count | 0 | 21 |
| q_subcategory | q_count | 8 | 6 |
| q_subcategory | q_count | 5 | 1 |
| q_subcategory | q_action | 5 | 1255 |
| q_subcategory | q_action | 2 | 68 |
| q_subcategory | q_action | 8 | 4 |
| q_subcategory | q_action | 0 | 34 |
| q_subcategory | q_action | 3 | 9 |
| q_subcategory | q_action | 6 | 3 |
| q_subcategory | q_color | 6 | 2192 |
| q_subcategory | q_type | 7 | 1089 |
| q_subcategory | q_subcategory | 1 | 167 |
| q_subcategory | q_subcategory | 8 | 730 |
| q_subcategory | q_subcategory | 0 | 143 |
| q_subcategory | q_subcategory | 7 | 54 |
| q_subcategory | q_subcategory | 3 | 260 |
| q_subcategory | q_subcategory | 6 | 16 |
| q_subcategory | q_subcategory | 4 | 15 |
| q_subcategory | q_subcategory | 5 | 18 |
| q_subcategory | q_subcategory | 2 | 13 |
| q_causal | q_recognition | 0 | 4370 |
| q_causal | q_recognition | 1 | 36 |
| q_causal | q_recognition | 7 | 138 |
| q_causal | q_recognition | 8 | 439 |
| q_causal | q_recognition | 6 | 290 |
| q_causal | q_recognition | 9 | 9 |
| q_causal | q_recognition | 5 | 263 |
| q_causal | q_recognition | 4 | 48 |
| q_causal | q_recognition | 3 | 34 |
| q_causal | q_recognition | 2 | 1 |
| q_causal | q_location | 1 | 606 |
| q_causal | q_location | 0 | 4 |
| q_causal | q_location | 8 | 1 |
| q_causal | q_judge | 2 | 6284 |
| q_causal | q_judge | 3 | 189 |
| q_causal | q_judge | 5 | 571 |
| q_causal | q_judge | 8 | 86 |
| q_causal | q_judge | 4 | 38 |
| q_causal | q_judge | 7 | 6 |
| q_causal | q_judge | 0 | 5 |
| q_causal | q_judge | 6 | 15 |
| q_causal | q_commonsense | 3 | 1061 |
| q_causal | q_commonsense | 8 | 33 |
| q_causal | q_commonsense | 2 | 2 |
| q_causal | q_commonsense | 5 | 2 |
| q_causal | q_commonsense | 0 | 1 |
| q_causal | q_commonsense | 6 | 1 |
| q_causal | q_count | 4 | 2618 |
| q_causal | q_count | 6 | 11 |
| q_causal | q_count | 0 | 22 |
| q_causal | q_count | 8 | 6 |
| q_causal | q_count | 5 | 1 |
| q_causal | q_action | 5 | 1235 |
| q_causal | q_action | 0 | 40 |
| q_causal | q_action | 2 | 83 |
| q_causal | q_action | 8 | 3 |
| q_causal | q_action | 3 | 9 |
| q_causal | q_action | 6 | 3 |
| q_causal | q_color | 6 | 2192 |
| q_causal | q_type | 7 | 1089 |
| q_causal | q_subcategory | 1 | 181 |
| q_causal | q_subcategory | 8 | 691 |
| q_causal | q_subcategory | 0 | 148 |
| q_causal | q_subcategory | 3 | 280 |
| q_causal | q_subcategory | 7 | 55 |
| q_causal | q_subcategory | 6 | 19 |
| q_causal | q_subcategory | 4 | 15 |
| q_causal | q_subcategory | 5 | 12 |
| q_causal | q_subcategory | 2 | 14 |
| q_causal | q_subcategory | 9 | 1 |
| q_causal | q_causal | 9 | 198 |
| q_causal | q_causal | 7 | 2 |

#### native / prefix 300

| Run | Subset | AP | Forget (max) | BWT (diagonal) |
| --- | --- | --- | --- | --- |
| native / prefix 300 | all | 40.029 | 0.4633333333 | -0.4244444444 |

##### all

| Stage / evaluated task | q_recognition | q_location | q_judge | q_commonsense | q_count | q_action | q_color | q_type | q_subcategory | q_causal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| q_recognition | 30.36 | — | — | — | — | — | — | — | — | — |
| q_location | 30.38 | 21.83 | — | — | — | — | — | — | — | — |
| q_judge | 30.4 | 21.83 | 68.31 | — | — | — | — | — | — | — |
| q_commonsense | 30.33 | 21.83 | 68.36 | 67.32 | — | — | — | — | — | — |
| q_count | 30.27 | 21.83 | 68.16 | 67.25 | 37.61 | — | — | — | — | — |
| q_action | 29.46 | 22 | 67.85 | 67.41 | 37.61 | 51.85 | — | — | — | — |
| q_color | 29.16 | 22 | 67.69 | 67.41 | 37.53 | 51.66 | 48.61 | — | — | — |
| q_type | 28.87 | 22 | 67.61 | 67.41 | 37.53 | 51.67 | 48.61 | 26.24 | — | — |
| q_subcategory | 28.02 | 22 | 67.62 | 66.9 | 37.53 | 51.81 | 48.61 | 26.24 | 44.93 | — |
| q_causal | 28.12 | 22 | 67.57 | 67.04 | 37.53 | 51.76 | 48.61 | 26.24 | 44.37 | 7.05 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| q_recognition | -2.24 |
| q_location | 0.17 |
| q_judge | -0.74 |
| q_commonsense | -0.28 |
| q_count | -0.08 |
| q_action | -0.09 |
| q_color | 0 |
| q_type | 0 |
| q_subcategory | -0.56 |

| Stage | Question-weighted routing accuracy |
| --- | --- |
| q_recognition | 1 |
| q_location | 0.9955121013 |
| q_judge | 0.9980644681 |
| q_commonsense | 0.985825363 |
| q_count | 0.9806875691 |
| q_action | 0.9258780435 |
| q_color | 0.922094816 |
| q_type | 0.9192492561 |
| q_subcategory | 0.8766605047 |
| q_causal | 0.8783086825 |

| Stage | Evaluated task | Expert | Question count |
| --- | --- | --- | --- |
| q_recognition | q_recognition | 0 | 5628 |
| q_location | q_recognition | 0 | 5604 |
| q_location | q_recognition | 1 | 24 |
| q_location | q_location | 1 | 607 |
| q_location | q_location | 0 | 4 |
| q_judge | q_recognition | 0 | 5606 |
| q_judge | q_recognition | 1 | 21 |
| q_judge | q_recognition | 2 | 1 |
| q_judge | q_location | 1 | 607 |
| q_judge | q_location | 0 | 4 |
| q_judge | q_judge | 2 | 7194 |
| q_commonsense | q_recognition | 0 | 5581 |
| q_commonsense | q_recognition | 1 | 21 |
| q_commonsense | q_recognition | 3 | 25 |
| q_commonsense | q_recognition | 2 | 1 |
| q_commonsense | q_location | 1 | 605 |
| q_commonsense | q_location | 0 | 6 |
| q_commonsense | q_judge | 2 | 7043 |
| q_commonsense | q_judge | 3 | 150 |
| q_commonsense | q_judge | 0 | 1 |
| q_commonsense | q_commonsense | 3 | 1098 |
| q_commonsense | q_commonsense | 0 | 1 |
| q_commonsense | q_commonsense | 2 | 1 |
| q_count | q_recognition | 0 | 5544 |
| q_count | q_recognition | 1 | 23 |
| q_count | q_recognition | 3 | 28 |
| q_count | q_recognition | 4 | 32 |
| q_count | q_recognition | 2 | 1 |
| q_count | q_location | 1 | 605 |
| q_count | q_location | 0 | 6 |
| q_count | q_judge | 2 | 7016 |
| q_count | q_judge | 3 | 162 |
| q_count | q_judge | 4 | 16 |
| q_count | q_commonsense | 3 | 1097 |
| q_count | q_commonsense | 2 | 2 |
| q_count | q_commonsense | 0 | 1 |
| q_count | q_count | 4 | 2597 |
| q_count | q_count | 0 | 61 |
| q_action | q_recognition | 0 | 5261 |
| q_action | q_recognition | 1 | 24 |
| q_action | q_recognition | 5 | 276 |
| q_action | q_recognition | 3 | 34 |
| q_action | q_recognition | 4 | 33 |
| q_action | q_location | 1 | 605 |
| q_action | q_location | 0 | 6 |
| q_action | q_judge | 2 | 6330 |
| q_action | q_judge | 5 | 636 |
| q_action | q_judge | 3 | 202 |
| q_action | q_judge | 4 | 24 |
| q_action | q_judge | 0 | 2 |
| q_action | q_commonsense | 3 | 1097 |
| q_action | q_commonsense | 0 | 1 |
| q_action | q_commonsense | 5 | 2 |
| q_action | q_count | 4 | 2600 |
| q_action | q_count | 0 | 58 |
| q_action | q_action | 5 | 1295 |
| q_action | q_action | 0 | 29 |
| q_action | q_action | 2 | 45 |
| q_action | q_action | 3 | 4 |
| q_color | q_recognition | 0 | 5031 |
| q_color | q_recognition | 1 | 40 |
| q_color | q_recognition | 6 | 213 |
| q_color | q_recognition | 5 | 257 |
| q_color | q_recognition | 3 | 50 |
| q_color | q_recognition | 4 | 37 |
| q_color | q_location | 1 | 606 |
| q_color | q_location | 0 | 5 |
| q_color | q_judge | 2 | 6317 |
| q_color | q_judge | 5 | 641 |
| q_color | q_judge | 3 | 198 |
| q_color | q_judge | 4 | 28 |
| q_color | q_judge | 0 | 4 |
| q_color | q_judge | 6 | 6 |
| q_color | q_commonsense | 3 | 1097 |
| q_color | q_commonsense | 0 | 1 |
| q_color | q_commonsense | 5 | 2 |
| q_color | q_count | 4 | 2603 |
| q_color | q_count | 6 | 6 |
| q_color | q_count | 0 | 49 |
| q_color | q_action | 5 | 1293 |
| q_color | q_action | 0 | 32 |
| q_color | q_action | 2 | 42 |
| q_color | q_action | 6 | 2 |
| q_color | q_action | 3 | 4 |
| q_color | q_color | 6 | 2192 |
| q_type | q_recognition | 0 | 4879 |
| q_type | q_recognition | 1 | 45 |
| q_type | q_recognition | 4 | 38 |
| q_type | q_recognition | 7 | 124 |
| q_type | q_recognition | 6 | 230 |
| q_type | q_recognition | 3 | 68 |
| q_type | q_recognition | 5 | 243 |
| q_type | q_recognition | 2 | 1 |
| q_type | q_location | 1 | 608 |
| q_type | q_location | 0 | 3 |
| q_type | q_judge | 2 | 6322 |
| q_type | q_judge | 5 | 609 |
| q_type | q_judge | 3 | 216 |
| q_type | q_judge | 0 | 4 |
| q_type | q_judge | 4 | 31 |
| q_type | q_judge | 7 | 5 |
| q_type | q_judge | 6 | 7 |
| q_type | q_commonsense | 3 | 1097 |
| q_type | q_commonsense | 5 | 2 |
| q_type | q_commonsense | 4 | 1 |
| q_type | q_count | 4 | 2605 |
| q_type | q_count | 6 | 5 |
| q_type | q_count | 0 | 47 |
| q_type | q_count | 5 | 1 |
| q_type | q_action | 5 | 1289 |
| q_type | q_action | 2 | 43 |
| q_type | q_action | 0 | 35 |
| q_type | q_action | 3 | 4 |
| q_type | q_action | 6 | 2 |
| q_type | q_color | 6 | 2192 |
| q_type | q_type | 7 | 1089 |
| q_subcategory | q_recognition | 0 | 4425 |
| q_subcategory | q_recognition | 1 | 39 |
| q_subcategory | q_recognition | 7 | 111 |
| q_subcategory | q_recognition | 6 | 241 |
| q_subcategory | q_recognition | 5 | 255 |
| q_subcategory | q_recognition | 8 | 487 |
| q_subcategory | q_recognition | 4 | 38 |
| q_subcategory | q_recognition | 3 | 32 |
| q_subcategory | q_location | 1 | 609 |
| q_subcategory | q_location | 0 | 1 |
| q_subcategory | q_location | 8 | 1 |
| q_subcategory | q_judge | 2 | 6354 |
| q_subcategory | q_judge | 3 | 113 |
| q_subcategory | q_judge | 5 | 594 |
| q_subcategory | q_judge | 8 | 90 |
| q_subcategory | q_judge | 4 | 30 |
| q_subcategory | q_judge | 7 | 6 |
| q_subcategory | q_judge | 6 | 6 |
| q_subcategory | q_judge | 0 | 1 |
| q_subcategory | q_commonsense | 3 | 1047 |
| q_subcategory | q_commonsense | 8 | 48 |
| q_subcategory | q_commonsense | 5 | 2 |
| q_subcategory | q_commonsense | 0 | 1 |
| q_subcategory | q_commonsense | 6 | 1 |
| q_subcategory | q_commonsense | 2 | 1 |
| q_subcategory | q_count | 4 | 2617 |
| q_subcategory | q_count | 6 | 3 |
| q_subcategory | q_count | 0 | 32 |
| q_subcategory | q_count | 8 | 5 |
| q_subcategory | q_count | 5 | 1 |
| q_subcategory | q_action | 5 | 1279 |
| q_subcategory | q_action | 2 | 56 |
| q_subcategory | q_action | 0 | 25 |
| q_subcategory | q_action | 8 | 6 |
| q_subcategory | q_action | 3 | 5 |
| q_subcategory | q_action | 6 | 2 |
| q_subcategory | q_color | 6 | 2192 |
| q_subcategory | q_type | 7 | 1089 |
| q_subcategory | q_subcategory | 1 | 170 |
| q_subcategory | q_subcategory | 8 | 780 |
| q_subcategory | q_subcategory | 0 | 146 |
| q_subcategory | q_subcategory | 7 | 47 |
| q_subcategory | q_subcategory | 3 | 222 |
| q_subcategory | q_subcategory | 6 | 14 |
| q_subcategory | q_subcategory | 4 | 12 |
| q_subcategory | q_subcategory | 5 | 12 |
| q_subcategory | q_subcategory | 2 | 13 |
| q_causal | q_recognition | 0 | 4465 |
| q_causal | q_recognition | 1 | 38 |
| q_causal | q_recognition | 7 | 116 |
| q_causal | q_recognition | 6 | 255 |
| q_causal | q_recognition | 9 | 9 |
| q_causal | q_recognition | 5 | 222 |
| q_causal | q_recognition | 8 | 457 |
| q_causal | q_recognition | 4 | 39 |
| q_causal | q_recognition | 3 | 27 |
| q_causal | q_location | 1 | 610 |
| q_causal | q_location | 8 | 1 |
| q_causal | q_judge | 2 | 6355 |
| q_causal | q_judge | 3 | 131 |
| q_causal | q_judge | 5 | 576 |
| q_causal | q_judge | 8 | 80 |
| q_causal | q_judge | 4 | 31 |
| q_causal | q_judge | 7 | 5 |
| q_causal | q_judge | 0 | 5 |
| q_causal | q_judge | 6 | 10 |
| q_causal | q_judge | 9 | 1 |
| q_causal | q_commonsense | 3 | 1066 |
| q_causal | q_commonsense | 8 | 27 |
| q_causal | q_commonsense | 2 | 3 |
| q_causal | q_commonsense | 5 | 2 |
| q_causal | q_commonsense | 0 | 1 |
| q_causal | q_commonsense | 6 | 1 |
| q_causal | q_count | 4 | 2616 |
| q_causal | q_count | 6 | 4 |
| q_causal | q_count | 0 | 33 |
| q_causal | q_count | 8 | 4 |
| q_causal | q_count | 5 | 1 |
| q_causal | q_action | 5 | 1268 |
| q_causal | q_action | 2 | 66 |
| q_causal | q_action | 0 | 31 |
| q_causal | q_action | 3 | 5 |
| q_causal | q_action | 6 | 2 |
| q_causal | q_action | 8 | 1 |
| q_causal | q_color | 6 | 2192 |
| q_causal | q_type | 7 | 1089 |
| q_causal | q_subcategory | 1 | 177 |
| q_causal | q_subcategory | 8 | 747 |
| q_causal | q_subcategory | 0 | 147 |
| q_causal | q_subcategory | 7 | 50 |
| q_causal | q_subcategory | 3 | 243 |
| q_causal | q_subcategory | 6 | 16 |
| q_causal | q_subcategory | 4 | 14 |
| q_causal | q_subcategory | 5 | 8 |
| q_causal | q_subcategory | 2 | 13 |
| q_causal | q_subcategory | 9 | 1 |
| q_causal | q_causal | 9 | 198 |
| q_causal | q_causal | 7 | 2 |

#### native / prefix 400

| Run | Subset | AP | Forget (max) | BWT (diagonal) |
| --- | --- | --- | --- | --- |
| native / prefix 400 | all | 40.064 | 0.3777777778 | -0.3622222222 |

##### all

| Stage / evaluated task | q_recognition | q_location | q_judge | q_commonsense | q_count | q_action | q_color | q_type | q_subcategory | q_causal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| q_recognition | 30.36 | — | — | — | — | — | — | — | — | — |
| q_location | 30.38 | 22 | — | — | — | — | — | — | — | — |
| q_judge | 30.4 | 21.83 | 68.31 | — | — | — | — | — | — | — |
| q_commonsense | 30.32 | 21.83 | 68.38 | 67.32 | — | — | — | — | — | — |
| q_count | 30.27 | 21.83 | 68.33 | 67.32 | 37.61 | — | — | — | — | — |
| q_action | 29.59 | 22 | 67.91 | 67.35 | 37.61 | 51.74 | — | — | — | — |
| q_color | 29.52 | 22 | 67.81 | 67.35 | 37.61 | 51.69 | 48.61 | — | — | — |
| q_type | 29.31 | 22 | 67.69 | 67.35 | 37.61 | 51.5 | 48.61 | 26.24 | — | — |
| q_subcategory | 28.33 | 22 | 67.75 | 67.17 | 37.57 | 51.57 | 48.61 | 26.24 | 44.66 | — |
| q_causal | 28.34 | 22 | 67.77 | 67.02 | 37.57 | 51.7 | 48.61 | 26.24 | 44.34 | 7.05 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| q_recognition | -2.02 |
| q_location | 0 |
| q_judge | -0.54 |
| q_commonsense | -0.3 |
| q_count | -0.04 |
| q_action | -0.04 |
| q_color | 0 |
| q_type | 0 |
| q_subcategory | -0.32 |

| Stage | Question-weighted routing accuracy |
| --- | --- |
| q_recognition | 1 |
| q_location | 0.9955121013 |
| q_judge | 0.9981389116 |
| q_commonsense | 0.9886465286 |
| q_count | 0.9840614275 |
| q_action | 0.9351432881 |
| q_color | 0.9299961457 |
| q_type | 0.9267566949 |
| q_subcategory | 0.8870641847 |
| q_causal | 0.887003964 |

| Stage | Evaluated task | Expert | Question count |
| --- | --- | --- | --- |
| q_recognition | q_recognition | 0 | 5628 |
| q_location | q_recognition | 0 | 5602 |
| q_location | q_recognition | 1 | 26 |
| q_location | q_location | 1 | 609 |
| q_location | q_location | 0 | 2 |
| q_judge | q_recognition | 0 | 5607 |
| q_judge | q_recognition | 1 | 21 |
| q_judge | q_location | 1 | 608 |
| q_judge | q_location | 0 | 3 |
| q_judge | q_judge | 2 | 7193 |
| q_judge | q_judge | 0 | 1 |
| q_commonsense | q_recognition | 0 | 5585 |
| q_commonsense | q_recognition | 1 | 20 |
| q_commonsense | q_recognition | 3 | 23 |
| q_commonsense | q_location | 1 | 607 |
| q_commonsense | q_location | 0 | 4 |
| q_commonsense | q_judge | 2 | 7077 |
| q_commonsense | q_judge | 3 | 117 |
| q_commonsense | q_commonsense | 3 | 1099 |
| q_commonsense | q_commonsense | 0 | 1 |
| q_count | q_recognition | 0 | 5546 |
| q_count | q_recognition | 1 | 22 |
| q_count | q_recognition | 3 | 30 |
| q_count | q_recognition | 4 | 29 |
| q_count | q_recognition | 2 | 1 |
| q_count | q_location | 1 | 607 |
| q_count | q_location | 0 | 4 |
| q_count | q_judge | 2 | 7067 |
| q_count | q_judge | 3 | 121 |
| q_count | q_judge | 4 | 6 |
| q_count | q_commonsense | 3 | 1099 |
| q_count | q_commonsense | 0 | 1 |
| q_count | q_count | 4 | 2598 |
| q_count | q_count | 0 | 60 |
| q_action | q_recognition | 0 | 5317 |
| q_action | q_recognition | 1 | 23 |
| q_action | q_recognition | 5 | 226 |
| q_action | q_recognition | 3 | 31 |
| q_action | q_recognition | 4 | 31 |
| q_action | q_location | 1 | 607 |
| q_action | q_location | 0 | 4 |
| q_action | q_judge | 2 | 6441 |
| q_action | q_judge | 3 | 165 |
| q_action | q_judge | 5 | 574 |
| q_action | q_judge | 4 | 14 |
| q_action | q_commonsense | 3 | 1096 |
| q_action | q_commonsense | 0 | 2 |
| q_action | q_commonsense | 5 | 2 |
| q_action | q_count | 4 | 2604 |
| q_action | q_count | 0 | 54 |
| q_action | q_action | 5 | 1295 |
| q_action | q_action | 0 | 33 |
| q_action | q_action | 2 | 43 |
| q_action | q_action | 3 | 2 |
| q_color | q_recognition | 0 | 5086 |
| q_color | q_recognition | 1 | 37 |
| q_color | q_recognition | 6 | 201 |
| q_color | q_recognition | 5 | 226 |
| q_color | q_recognition | 4 | 37 |
| q_color | q_recognition | 3 | 41 |
| q_color | q_location | 1 | 607 |
| q_color | q_location | 0 | 4 |
| q_color | q_judge | 2 | 6421 |
| q_color | q_judge | 5 | 588 |
| q_color | q_judge | 3 | 161 |
| q_color | q_judge | 4 | 17 |
| q_color | q_judge | 0 | 2 |
| q_color | q_judge | 6 | 5 |
| q_color | q_commonsense | 3 | 1097 |
| q_color | q_commonsense | 0 | 2 |
| q_color | q_commonsense | 5 | 1 |
| q_color | q_count | 4 | 2609 |
| q_color | q_count | 0 | 48 |
| q_color | q_count | 6 | 1 |
| q_color | q_action | 5 | 1291 |
| q_color | q_action | 0 | 36 |
| q_color | q_action | 2 | 46 |
| q_color | q_color | 6 | 2192 |
| q_type | q_recognition | 0 | 4939 |
| q_type | q_recognition | 1 | 41 |
| q_type | q_recognition | 7 | 119 |
| q_type | q_recognition | 6 | 222 |
| q_type | q_recognition | 5 | 213 |
| q_type | q_recognition | 3 | 56 |
| q_type | q_recognition | 4 | 37 |
| q_type | q_recognition | 2 | 1 |
| q_type | q_location | 1 | 610 |
| q_type | q_location | 0 | 1 |
| q_type | q_judge | 2 | 6421 |
| q_type | q_judge | 3 | 178 |
| q_type | q_judge | 5 | 562 |
| q_type | q_judge | 4 | 23 |
| q_type | q_judge | 7 | 4 |
| q_type | q_judge | 6 | 5 |
| q_type | q_judge | 0 | 1 |
| q_type | q_commonsense | 3 | 1097 |
| q_type | q_commonsense | 5 | 1 |
| q_type | q_commonsense | 0 | 2 |
| q_type | q_count | 4 | 2610 |
| q_type | q_count | 0 | 47 |
| q_type | q_count | 6 | 1 |
| q_type | q_action | 5 | 1287 |
| q_type | q_action | 0 | 38 |
| q_type | q_action | 2 | 44 |
| q_type | q_action | 3 | 2 |
| q_type | q_action | 6 | 2 |
| q_type | q_color | 6 | 2192 |
| q_type | q_type | 7 | 1089 |
| q_subcategory | q_recognition | 0 | 4516 |
| q_subcategory | q_recognition | 1 | 38 |
| q_subcategory | q_recognition | 7 | 112 |
| q_subcategory | q_recognition | 6 | 232 |
| q_subcategory | q_recognition | 8 | 431 |
| q_subcategory | q_recognition | 5 | 231 |
| q_subcategory | q_recognition | 4 | 40 |
| q_subcategory | q_recognition | 3 | 28 |
| q_subcategory | q_location | 1 | 610 |
| q_subcategory | q_location | 0 | 1 |
| q_subcategory | q_judge | 2 | 6435 |
| q_subcategory | q_judge | 3 | 101 |
| q_subcategory | q_judge | 5 | 547 |
| q_subcategory | q_judge | 8 | 75 |
| q_subcategory | q_judge | 4 | 23 |
| q_subcategory | q_judge | 7 | 6 |
| q_subcategory | q_judge | 6 | 6 |
| q_subcategory | q_judge | 0 | 1 |
| q_subcategory | q_commonsense | 3 | 1063 |
| q_subcategory | q_commonsense | 8 | 33 |
| q_subcategory | q_commonsense | 5 | 3 |
| q_subcategory | q_commonsense | 6 | 1 |
| q_subcategory | q_count | 4 | 2617 |
| q_subcategory | q_count | 0 | 32 |
| q_subcategory | q_count | 8 | 6 |
| q_subcategory | q_count | 5 | 1 |
| q_subcategory | q_count | 6 | 2 |
| q_subcategory | q_action | 5 | 1285 |
| q_subcategory | q_action | 2 | 54 |
| q_subcategory | q_action | 0 | 29 |
| q_subcategory | q_action | 6 | 2 |
| q_subcategory | q_action | 3 | 1 |
| q_subcategory | q_action | 8 | 2 |
| q_subcategory | q_color | 6 | 2192 |
| q_subcategory | q_type | 7 | 1089 |
| q_subcategory | q_subcategory | 1 | 152 |
| q_subcategory | q_subcategory | 8 | 827 |
| q_subcategory | q_subcategory | 0 | 126 |
| q_subcategory | q_subcategory | 7 | 45 |
| q_subcategory | q_subcategory | 3 | 223 |
| q_subcategory | q_subcategory | 6 | 12 |
| q_subcategory | q_subcategory | 4 | 10 |
| q_subcategory | q_subcategory | 5 | 10 |
| q_subcategory | q_subcategory | 2 | 11 |
| q_causal | q_recognition | 0 | 4548 |
| q_causal | q_recognition | 1 | 40 |
| q_causal | q_recognition | 7 | 113 |
| q_causal | q_recognition | 6 | 246 |
| q_causal | q_recognition | 9 | 11 |
| q_causal | q_recognition | 8 | 414 |
| q_causal | q_recognition | 5 | 190 |
| q_causal | q_recognition | 4 | 40 |
| q_causal | q_recognition | 3 | 26 |
| q_causal | q_location | 1 | 610 |
| q_causal | q_location | 0 | 1 |
| q_causal | q_judge | 2 | 6425 |
| q_causal | q_judge | 3 | 128 |
| q_causal | q_judge | 5 | 528 |
| q_causal | q_judge | 8 | 73 |
| q_causal | q_judge | 4 | 25 |
| q_causal | q_judge | 7 | 6 |
| q_causal | q_judge | 0 | 3 |
| q_causal | q_judge | 6 | 6 |
| q_causal | q_commonsense | 3 | 1070 |
| q_causal | q_commonsense | 8 | 24 |
| q_causal | q_commonsense | 5 | 3 |
| q_causal | q_commonsense | 0 | 2 |
| q_causal | q_commonsense | 6 | 1 |
| q_causal | q_count | 4 | 2616 |
| q_causal | q_count | 0 | 34 |
| q_causal | q_count | 5 | 1 |
| q_causal | q_count | 6 | 2 |
| q_causal | q_count | 8 | 5 |
| q_causal | q_action | 5 | 1280 |
| q_causal | q_action | 2 | 56 |
| q_causal | q_action | 0 | 33 |
| q_causal | q_action | 3 | 2 |
| q_causal | q_action | 8 | 2 |
| q_causal | q_color | 6 | 2192 |
| q_causal | q_type | 7 | 1089 |
| q_causal | q_subcategory | 1 | 172 |
| q_causal | q_subcategory | 8 | 782 |
| q_causal | q_subcategory | 0 | 133 |
| q_causal | q_subcategory | 3 | 242 |
| q_causal | q_subcategory | 7 | 46 |
| q_causal | q_subcategory | 6 | 12 |
| q_causal | q_subcategory | 4 | 10 |
| q_causal | q_subcategory | 5 | 8 |
| q_causal | q_subcategory | 2 | 10 |
| q_causal | q_subcategory | 9 | 1 |
| q_causal | q_causal | 9 | 198 |
| q_causal | q_causal | 7 | 2 |

#### native / prefix 500

| Run | Subset | AP | Forget (max) | BWT (diagonal) |
| --- | --- | --- | --- | --- |
| native / prefix 500 | all | 40.112 | 0.3355555556 | -0.2766666667 |

##### all

| Stage / evaluated task | q_recognition | q_location | q_judge | q_commonsense | q_count | q_action | q_color | q_type | q_subcategory | q_causal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| q_recognition | 30.36 | — | — | — | — | — | — | — | — | — |
| q_location | 30.38 | 22 | — | — | — | — | — | — | — | — |
| q_judge | 30.38 | 22 | 68.31 | — | — | — | — | — | — | — |
| q_commonsense | 30.35 | 22 | 68.35 | 67.25 | — | — | — | — | — | — |
| q_count | 30.29 | 22 | 68.29 | 67.29 | 37.61 | — | — | — | — | — |
| q_action | 29.53 | 22 | 68.03 | 67.26 | 37.61 | 51.25 | — | — | — | — |
| q_color | 29.48 | 22 | 67.89 | 67.26 | 37.61 | 51.37 | 48.61 | — | — | — |
| q_type | 29.17 | 22 | 67.75 | 67.33 | 37.57 | 51.57 | 48.61 | 26.24 | — | — |
| q_subcategory | 28.66 | 22 | 67.86 | 66.9 | 37.49 | 51.64 | 48.61 | 26.24 | 44.93 | — |
| q_causal | 28.62 | 22 | 67.91 | 66.59 | 37.53 | 51.83 | 48.61 | 26.24 | 44.74 | 7.05 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| q_recognition | -1.74 |
| q_location | 0 |
| q_judge | -0.4 |
| q_commonsense | -0.66 |
| q_count | -0.08 |
| q_action | 0.58 |
| q_color | 0 |
| q_type | 0 |
| q_subcategory | -0.19 |

| Stage | Question-weighted routing accuracy |
| --- | --- |
| q_recognition | 1 |
| q_location | 0.9959929476 |
| q_judge | 0.9979900246 |
| q_commonsense | 0.991674121 |
| q_count | 0.9868535862 |
| q_action | 0.9384830855 |
| q_color | 0.9348622085 |
| q_type | 0.9311512932 |
| q_subcategory | 0.8933837754 |
| q_causal | 0.8931844337 |

| Stage | Evaluated task | Expert | Question count |
| --- | --- | --- | --- |
| q_recognition | q_recognition | 0 | 5628 |
| q_location | q_recognition | 0 | 5604 |
| q_location | q_recognition | 1 | 24 |
| q_location | q_location | 1 | 610 |
| q_location | q_location | 0 | 1 |
| q_judge | q_recognition | 0 | 5603 |
| q_judge | q_recognition | 1 | 24 |
| q_judge | q_recognition | 2 | 1 |
| q_judge | q_location | 1 | 609 |
| q_judge | q_location | 0 | 2 |
| q_judge | q_judge | 2 | 7194 |
| q_commonsense | q_recognition | 0 | 5591 |
| q_commonsense | q_recognition | 1 | 21 |
| q_commonsense | q_recognition | 3 | 16 |
| q_commonsense | q_location | 1 | 609 |
| q_commonsense | q_location | 0 | 2 |
| q_commonsense | q_judge | 2 | 7114 |
| q_commonsense | q_judge | 3 | 80 |
| q_commonsense | q_commonsense | 3 | 1098 |
| q_commonsense | q_commonsense | 2 | 1 |
| q_commonsense | q_commonsense | 0 | 1 |
| q_count | q_recognition | 0 | 5560 |
| q_count | q_recognition | 1 | 23 |
| q_count | q_recognition | 4 | 28 |
| q_count | q_recognition | 3 | 17 |
| q_count | q_location | 1 | 609 |
| q_count | q_location | 0 | 2 |
| q_count | q_judge | 2 | 7101 |
| q_count | q_judge | 3 | 89 |
| q_count | q_judge | 4 | 4 |
| q_count | q_commonsense | 3 | 1098 |
| q_count | q_commonsense | 0 | 2 |
| q_count | q_count | 4 | 2597 |
| q_count | q_count | 0 | 61 |
| q_action | q_recognition | 0 | 5297 |
| q_action | q_recognition | 1 | 23 |
| q_action | q_recognition | 5 | 259 |
| q_action | q_recognition | 4 | 29 |
| q_action | q_recognition | 3 | 20 |
| q_action | q_location | 1 | 608 |
| q_action | q_location | 0 | 3 |
| q_action | q_judge | 2 | 6496 |
| q_action | q_judge | 5 | 568 |
| q_action | q_judge | 3 | 119 |
| q_action | q_judge | 4 | 10 |
| q_action | q_judge | 0 | 1 |
| q_action | q_commonsense | 3 | 1098 |
| q_action | q_commonsense | 0 | 2 |
| q_action | q_count | 4 | 2602 |
| q_action | q_count | 0 | 56 |
| q_action | q_action | 5 | 1321 |
| q_action | q_action | 2 | 32 |
| q_action | q_action | 0 | 20 |
| q_color | q_recognition | 0 | 5096 |
| q_color | q_recognition | 1 | 38 |
| q_color | q_recognition | 6 | 182 |
| q_color | q_recognition | 5 | 253 |
| q_color | q_recognition | 4 | 34 |
| q_color | q_recognition | 3 | 25 |
| q_color | q_location | 1 | 609 |
| q_color | q_location | 0 | 2 |
| q_color | q_judge | 2 | 6484 |
| q_color | q_judge | 3 | 124 |
| q_color | q_judge | 5 | 566 |
| q_color | q_judge | 0 | 1 |
| q_color | q_judge | 6 | 6 |
| q_color | q_judge | 4 | 13 |
| q_color | q_commonsense | 3 | 1098 |
| q_color | q_commonsense | 0 | 2 |
| q_color | q_count | 4 | 2609 |
| q_color | q_count | 0 | 48 |
| q_color | q_count | 6 | 1 |
| q_color | q_action | 5 | 1316 |
| q_color | q_action | 2 | 32 |
| q_color | q_action | 3 | 1 |
| q_color | q_action | 0 | 24 |
| q_color | q_color | 6 | 2192 |
| q_type | q_recognition | 0 | 4951 |
| q_type | q_recognition | 1 | 42 |
| q_type | q_recognition | 7 | 116 |
| q_type | q_recognition | 6 | 199 |
| q_type | q_recognition | 5 | 250 |
| q_type | q_recognition | 4 | 35 |
| q_type | q_recognition | 3 | 35 |
| q_type | q_location | 1 | 610 |
| q_type | q_location | 0 | 1 |
| q_type | q_judge | 2 | 6477 |
| q_type | q_judge | 3 | 129 |
| q_type | q_judge | 5 | 561 |
| q_type | q_judge | 0 | 4 |
| q_type | q_judge | 7 | 3 |
| q_type | q_judge | 6 | 6 |
| q_type | q_judge | 4 | 14 |
| q_type | q_commonsense | 3 | 1098 |
| q_type | q_commonsense | 0 | 2 |
| q_type | q_count | 4 | 2612 |
| q_type | q_count | 0 | 44 |
| q_type | q_count | 5 | 1 |
| q_type | q_count | 6 | 1 |
| q_type | q_action | 5 | 1312 |
| q_type | q_action | 0 | 28 |
| q_type | q_action | 2 | 31 |
| q_type | q_action | 3 | 1 |
| q_type | q_action | 6 | 1 |
| q_type | q_color | 6 | 2192 |
| q_type | q_type | 7 | 1089 |
| q_subcategory | q_recognition | 0 | 4592 |
| q_subcategory | q_recognition | 1 | 38 |
| q_subcategory | q_recognition | 7 | 106 |
| q_subcategory | q_recognition | 6 | 212 |
| q_subcategory | q_recognition | 5 | 262 |
| q_subcategory | q_recognition | 8 | 361 |
| q_subcategory | q_recognition | 4 | 38 |
| q_subcategory | q_recognition | 3 | 19 |
| q_subcategory | q_location | 1 | 610 |
| q_subcategory | q_location | 0 | 1 |
| q_subcategory | q_judge | 2 | 6470 |
| q_subcategory | q_judge | 3 | 78 |
| q_subcategory | q_judge | 5 | 551 |
| q_subcategory | q_judge | 8 | 67 |
| q_subcategory | q_judge | 0 | 1 |
| q_subcategory | q_judge | 7 | 6 |
| q_subcategory | q_judge | 6 | 6 |
| q_subcategory | q_judge | 4 | 15 |
| q_subcategory | q_commonsense | 3 | 1055 |
| q_subcategory | q_commonsense | 8 | 37 |
| q_subcategory | q_commonsense | 6 | 2 |
| q_subcategory | q_commonsense | 2 | 2 |
| q_subcategory | q_commonsense | 5 | 3 |
| q_subcategory | q_commonsense | 0 | 1 |
| q_subcategory | q_count | 4 | 2623 |
| q_subcategory | q_count | 0 | 28 |
| q_subcategory | q_count | 5 | 1 |
| q_subcategory | q_count | 8 | 4 |
| q_subcategory | q_count | 6 | 2 |
| q_subcategory | q_action | 5 | 1311 |
| q_subcategory | q_action | 2 | 35 |
| q_subcategory | q_action | 0 | 23 |
| q_subcategory | q_action | 3 | 2 |
| q_subcategory | q_action | 8 | 1 |
| q_subcategory | q_action | 6 | 1 |
| q_subcategory | q_color | 6 | 2192 |
| q_subcategory | q_type | 7 | 1089 |
| q_subcategory | q_subcategory | 1 | 141 |
| q_subcategory | q_subcategory | 8 | 839 |
| q_subcategory | q_subcategory | 0 | 132 |
| q_subcategory | q_subcategory | 3 | 225 |
| q_subcategory | q_subcategory | 7 | 40 |
| q_subcategory | q_subcategory | 6 | 11 |
| q_subcategory | q_subcategory | 4 | 9 |
| q_subcategory | q_subcategory | 5 | 10 |
| q_subcategory | q_subcategory | 2 | 9 |
| q_causal | q_recognition | 0 | 4612 |
| q_causal | q_recognition | 1 | 40 |
| q_causal | q_recognition | 7 | 104 |
| q_causal | q_recognition | 6 | 224 |
| q_causal | q_recognition | 9 | 8 |
| q_causal | q_recognition | 5 | 232 |
| q_causal | q_recognition | 8 | 351 |
| q_causal | q_recognition | 4 | 39 |
| q_causal | q_recognition | 3 | 18 |
| q_causal | q_location | 1 | 610 |
| q_causal | q_location | 0 | 1 |
| q_causal | q_judge | 2 | 6474 |
| q_causal | q_judge | 3 | 101 |
| q_causal | q_judge | 5 | 520 |
| q_causal | q_judge | 8 | 67 |
| q_causal | q_judge | 4 | 18 |
| q_causal | q_judge | 7 | 6 |
| q_causal | q_judge | 0 | 1 |
| q_causal | q_judge | 6 | 7 |
| q_causal | q_commonsense | 3 | 1061 |
| q_causal | q_commonsense | 8 | 31 |
| q_causal | q_commonsense | 6 | 2 |
| q_causal | q_commonsense | 5 | 3 |
| q_causal | q_commonsense | 0 | 2 |
| q_causal | q_commonsense | 2 | 1 |
| q_causal | q_count | 4 | 2619 |
| q_causal | q_count | 0 | 33 |
| q_causal | q_count | 5 | 1 |
| q_causal | q_count | 6 | 2 |
| q_causal | q_count | 8 | 3 |
| q_causal | q_action | 5 | 1297 |
| q_causal | q_action | 2 | 48 |
| q_causal | q_action | 0 | 26 |
| q_causal | q_action | 3 | 1 |
| q_causal | q_action | 8 | 1 |
| q_causal | q_color | 6 | 2192 |
| q_causal | q_type | 7 | 1089 |
| q_causal | q_subcategory | 1 | 160 |
| q_causal | q_subcategory | 8 | 803 |
| q_causal | q_subcategory | 0 | 135 |
| q_causal | q_subcategory | 3 | 236 |
| q_causal | q_subcategory | 7 | 40 |
| q_causal | q_subcategory | 2 | 13 |
| q_causal | q_subcategory | 6 | 11 |
| q_causal | q_subcategory | 4 | 9 |
| q_causal | q_subcategory | 5 | 8 |
| q_causal | q_subcategory | 9 | 1 |
| q_causal | q_causal | 9 | 198 |
| q_causal | q_causal | 7 | 2 |

### A-MEM-VQA-G1 (memory)

#### native / prefix 100

| Run | Subset | AP | Forget (max) | BWT (diagonal) |
| --- | --- | --- | --- | --- |
| native / prefix 100 | all | 36.749 | 0.9344444444 | -0.91 |
| native / prefix 100 | novel | 37.24888889 | 0.49 | -0.46875 |
| native / prefix 100 | seen | 38.60555556 | 0.31125 | -0.27 |

##### all

| Stage / evaluated task | q_recognition | q_location | q_judge | q_commonsense | q_count | q_action | q_color | q_type | q_subcategory | q_causal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| q_recognition | 30.36 | — | — | — | — | — | — | — | — | — |
| q_location | 30.29 | 18.23 | — | — | — | — | — | — | — | — |
| q_judge | 30.29 | 18.23 | 68.05 | — | — | — | — | — | — | — |
| q_commonsense | 30.18 | 18.23 | 67.82 | 66.46 | — | — | — | — | — | — |
| q_count | 29.93 | 18.23 | 67.64 | 66.41 | 36.73 | — | — | — | — | — |
| q_action | 27.08 | 18.23 | 67.3 | 66.43 | 36.69 | 48.44 | — | — | — | — |
| q_color | 26.27 | 18.4 | 67.22 | 66.34 | 36.55 | 48.16 | 43.52 | — | — | — |
| q_type | 25.61 | 18.23 | 67.24 | 66.15 | 36.55 | 47.97 | 43.54 | 19.03 | — | — |
| q_subcategory | 24.6 | 18.23 | 67.01 | 65.99 | 36.62 | 48.21 | 43.57 | 19.03 | 38.96 | — |
| q_causal | 24.88 | 18.23 | 66.9 | 65.9 | 36.62 | 47.96 | 43.57 | 19.03 | 38.5 | 5.9 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| q_recognition | -5.48 |
| q_location | 0 |
| q_judge | -1.15 |
| q_commonsense | -0.56 |
| q_count | -0.11 |
| q_action | -0.48 |
| q_color | 0.05 |
| q_type | 0 |
| q_subcategory | -0.46 |

##### novel

| Stage / evaluated task | q_recognition | q_location | q_judge | q_commonsense | q_count | q_action | q_color | q_type | q_subcategory | q_causal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| q_recognition | — | — | — | — | — | — | — | — | — | — |
| q_location | — | 15.48 | — | — | — | — | — | — | — | — |
| q_judge | — | 15.48 | 66.15 | — | — | — | — | — | — | — |
| q_commonsense | — | 15.48 | 65.74 | 68.07 | — | — | — | — | — | — |
| q_count | — | 15.48 | 65.57 | 68.17 | 35.66 | — | — | — | — | — |
| q_action | — | 15.48 | 65.55 | 68.17 | 35.66 | 46.75 | — | — | — | — |
| q_color | — | 15.48 | 65.41 | 67.66 | 35.55 | 46.34 | 41.61 | — | — | — |
| q_type | — | 15 | 65.48 | 67.4 | 35.55 | 46.18 | 41.68 | 19.14 | — | — |
| q_subcategory | — | 15 | 65.2 | 66.81 | 35.66 | 46.37 | 41.68 | 19.14 | 38.6 | — |
| q_causal | — | 15 | 65.17 | 66.81 | 35.66 | 46.33 | 41.68 | 19.14 | 37.92 | 7.53 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| q_location | -0.48 |
| q_judge | -0.98 |
| q_commonsense | -1.26 |
| q_count | 0 |
| q_action | -0.42 |
| q_color | 0.07 |
| q_type | 0 |
| q_subcategory | -0.68 |

##### seen

| Stage / evaluated task | q_recognition | q_location | q_judge | q_commonsense | q_count | q_action | q_color | q_type | q_subcategory | q_causal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| q_recognition | — | — | — | — | — | — | — | — | — | — |
| q_location | — | 19.67 | — | — | — | — | — | — | — | — |
| q_judge | — | 19.67 | 69.11 | — | — | — | — | — | — | — |
| q_commonsense | — | 19.67 | 68.99 | 65.58 | — | — | — | — | — | — |
| q_count | — | 19.67 | 68.81 | 65.44 | 37.33 | — | — | — | — | — |
| q_action | — | 19.67 | 68.29 | 65.47 | 37.27 | 50.16 | — | — | — | — |
| q_color | — | 19.92 | 68.25 | 65.61 | 37.1 | 50 | 44.71 | — | — | — |
| q_type | — | 19.92 | 68.23 | 65.47 | 37.1 | 49.78 | 44.71 | 18.97 | — | — |
| q_subcategory | — | 19.92 | 68.03 | 65.54 | 37.15 | 50.07 | 44.76 | 18.97 | 39.2 | — |
| q_causal | — | 19.92 | 67.87 | 65.4 | 37.15 | 49.62 | 44.76 | 18.97 | 38.88 | 4.88 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| q_location | 0.25 |
| q_judge | -1.24 |
| q_commonsense | -0.18 |
| q_count | -0.18 |
| q_action | -0.54 |
| q_color | 0.05 |
| q_type | 0 |
| q_subcategory | -0.32 |

| Stage | Question-weighted routing accuracy |
| --- | --- |
| q_recognition | 1 |
| q_location | 0.9918256131 |
| q_judge | 0.9960544927 |
| q_commonsense | 0.9655267323 |
| q_count | 0.9642254668 |
| q_action | 0.8848308554 |
| q_color | 0.8818173058 |
| q_type | 0.8767681392 |
| q_subcategory | 0.8348738231 |
| q_causal | 0.8366224799 |

| Stage | Evaluated task | Expert | Question count |
| --- | --- | --- | --- |
| q_recognition | q_recognition | 0 | 5628 |
| q_location | q_recognition | 0 | 5584 |
| q_location | q_recognition | 1 | 44 |
| q_location | q_location | 1 | 604 |
| q_location | q_location | 0 | 7 |
| q_judge | q_recognition | 0 | 5585 |
| q_judge | q_recognition | 1 | 40 |
| q_judge | q_recognition | 2 | 3 |
| q_judge | q_location | 1 | 607 |
| q_judge | q_location | 0 | 4 |
| q_judge | q_judge | 2 | 7188 |
| q_judge | q_judge | 0 | 6 |
| q_commonsense | q_recognition | 0 | 5543 |
| q_commonsense | q_recognition | 1 | 26 |
| q_commonsense | q_recognition | 3 | 58 |
| q_commonsense | q_recognition | 2 | 1 |
| q_commonsense | q_location | 1 | 609 |
| q_commonsense | q_location | 0 | 2 |
| q_commonsense | q_judge | 2 | 6786 |
| q_commonsense | q_judge | 3 | 399 |
| q_commonsense | q_judge | 0 | 9 |
| q_commonsense | q_commonsense | 3 | 1094 |
| q_commonsense | q_commonsense | 2 | 4 |
| q_commonsense | q_commonsense | 0 | 2 |
| q_count | q_recognition | 0 | 5486 |
| q_count | q_recognition | 1 | 32 |
| q_count | q_recognition | 3 | 64 |
| q_count | q_recognition | 4 | 45 |
| q_count | q_recognition | 2 | 1 |
| q_count | q_location | 1 | 609 |
| q_count | q_location | 0 | 2 |
| q_count | q_judge | 2 | 6793 |
| q_count | q_judge | 3 | 370 |
| q_count | q_judge | 4 | 27 |
| q_count | q_judge | 0 | 4 |
| q_count | q_commonsense | 3 | 1092 |
| q_count | q_commonsense | 2 | 4 |
| q_count | q_commonsense | 0 | 1 |
| q_count | q_commonsense | 4 | 3 |
| q_count | q_count | 4 | 2596 |
| q_count | q_count | 0 | 62 |
| q_action | q_recognition | 0 | 4899 |
| q_action | q_recognition | 5 | 547 |
| q_action | q_recognition | 1 | 39 |
| q_action | q_recognition | 3 | 88 |
| q_action | q_recognition | 4 | 54 |
| q_action | q_recognition | 2 | 1 |
| q_action | q_location | 1 | 608 |
| q_action | q_location | 0 | 2 |
| q_action | q_location | 5 | 1 |
| q_action | q_judge | 2 | 6051 |
| q_action | q_judge | 5 | 713 |
| q_action | q_judge | 3 | 374 |
| q_action | q_judge | 4 | 42 |
| q_action | q_judge | 0 | 12 |
| q_action | q_judge | 1 | 2 |
| q_action | q_commonsense | 3 | 1069 |
| q_action | q_commonsense | 5 | 25 |
| q_action | q_commonsense | 2 | 3 |
| q_action | q_commonsense | 4 | 3 |
| q_action | q_count | 4 | 2596 |
| q_action | q_count | 0 | 60 |
| q_action | q_count | 5 | 2 |
| q_action | q_action | 5 | 1203 |
| q_action | q_action | 2 | 117 |
| q_action | q_action | 0 | 45 |
| q_action | q_action | 3 | 8 |
| q_color | q_recognition | 0 | 4525 |
| q_color | q_recognition | 1 | 52 |
| q_color | q_recognition | 6 | 321 |
| q_color | q_recognition | 5 | 553 |
| q_color | q_recognition | 3 | 111 |
| q_color | q_recognition | 4 | 65 |
| q_color | q_recognition | 2 | 1 |
| q_color | q_location | 1 | 610 |
| q_color | q_location | 0 | 1 |
| q_color | q_judge | 2 | 6105 |
| q_color | q_judge | 5 | 666 |
| q_color | q_judge | 3 | 364 |
| q_color | q_judge | 4 | 41 |
| q_color | q_judge | 0 | 5 |
| q_color | q_judge | 6 | 11 |
| q_color | q_judge | 1 | 2 |
| q_color | q_commonsense | 3 | 1073 |
| q_color | q_commonsense | 5 | 21 |
| q_color | q_commonsense | 2 | 2 |
| q_color | q_commonsense | 6 | 1 |
| q_color | q_commonsense | 4 | 3 |
| q_color | q_count | 4 | 2596 |
| q_color | q_count | 6 | 17 |
| q_color | q_count | 0 | 41 |
| q_color | q_count | 5 | 4 |
| q_color | q_action | 5 | 1204 |
| q_color | q_action | 2 | 119 |
| q_color | q_action | 0 | 40 |
| q_color | q_action | 3 | 8 |
| q_color | q_action | 6 | 2 |
| q_color | q_color | 6 | 2190 |
| q_color | q_color | 5 | 1 |
| q_color | q_color | 3 | 1 |
| q_type | q_recognition | 0 | 4267 |
| q_type | q_recognition | 1 | 74 |
| q_type | q_recognition | 6 | 305 |
| q_type | q_recognition | 7 | 213 |
| q_type | q_recognition | 5 | 568 |
| q_type | q_recognition | 3 | 135 |
| q_type | q_recognition | 4 | 64 |
| q_type | q_recognition | 2 | 2 |
| q_type | q_location | 1 | 611 |
| q_type | q_judge | 2 | 6120 |
| q_type | q_judge | 3 | 359 |
| q_type | q_judge | 5 | 648 |
| q_type | q_judge | 4 | 40 |
| q_type | q_judge | 7 | 7 |
| q_type | q_judge | 0 | 5 |
| q_type | q_judge | 6 | 13 |
| q_type | q_judge | 1 | 2 |
| q_type | q_commonsense | 3 | 1076 |
| q_type | q_commonsense | 5 | 17 |
| q_type | q_commonsense | 2 | 2 |
| q_type | q_commonsense | 0 | 1 |
| q_type | q_commonsense | 6 | 1 |
| q_type | q_commonsense | 4 | 3 |
| q_type | q_count | 4 | 2597 |
| q_type | q_count | 6 | 19 |
| q_type | q_count | 0 | 39 |
| q_type | q_count | 5 | 3 |
| q_type | q_action | 5 | 1202 |
| q_type | q_action | 2 | 116 |
| q_type | q_action | 0 | 44 |
| q_type | q_action | 3 | 8 |
| q_type | q_action | 6 | 3 |
| q_type | q_color | 6 | 2191 |
| q_type | q_color | 3 | 1 |
| q_type | q_type | 7 | 1089 |
| q_subcategory | q_recognition | 0 | 3910 |
| q_subcategory | q_recognition | 1 | 58 |
| q_subcategory | q_recognition | 6 | 318 |
| q_subcategory | q_recognition | 7 | 179 |
| q_subcategory | q_recognition | 8 | 445 |
| q_subcategory | q_recognition | 3 | 69 |
| q_subcategory | q_recognition | 5 | 587 |
| q_subcategory | q_recognition | 4 | 60 |
| q_subcategory | q_recognition | 2 | 2 |
| q_subcategory | q_location | 1 | 611 |
| q_subcategory | q_judge | 2 | 6226 |
| q_subcategory | q_judge | 5 | 601 |
| q_subcategory | q_judge | 3 | 246 |
| q_subcategory | q_judge | 6 | 18 |
| q_subcategory | q_judge | 8 | 48 |
| q_subcategory | q_judge | 4 | 41 |
| q_subcategory | q_judge | 7 | 7 |
| q_subcategory | q_judge | 0 | 5 |
| q_subcategory | q_judge | 1 | 2 |
| q_subcategory | q_commonsense | 3 | 1032 |
| q_subcategory | q_commonsense | 2 | 3 |
| q_subcategory | q_commonsense | 8 | 35 |
| q_subcategory | q_commonsense | 5 | 23 |
| q_subcategory | q_commonsense | 4 | 4 |
| q_subcategory | q_commonsense | 0 | 2 |
| q_subcategory | q_commonsense | 6 | 1 |
| q_subcategory | q_count | 4 | 2600 |
| q_subcategory | q_count | 6 | 19 |
| q_subcategory | q_count | 0 | 35 |
| q_subcategory | q_count | 5 | 3 |
| q_subcategory | q_count | 8 | 1 |
| q_subcategory | q_action | 5 | 1191 |
| q_subcategory | q_action | 2 | 133 |
| q_subcategory | q_action | 8 | 3 |
| q_subcategory | q_action | 0 | 39 |
| q_subcategory | q_action | 3 | 4 |
| q_subcategory | q_action | 6 | 3 |
| q_subcategory | q_color | 6 | 2192 |
| q_subcategory | q_type | 7 | 1089 |
| q_subcategory | q_subcategory | 1 | 204 |
| q_subcategory | q_subcategory | 3 | 314 |
| q_subcategory | q_subcategory | 0 | 168 |
| q_subcategory | q_subcategory | 2 | 17 |
| q_subcategory | q_subcategory | 8 | 569 |
| q_subcategory | q_subcategory | 7 | 55 |
| q_subcategory | q_subcategory | 6 | 34 |
| q_subcategory | q_subcategory | 4 | 16 |
| q_subcategory | q_subcategory | 5 | 39 |
| q_causal | q_recognition | 0 | 3954 |
| q_causal | q_recognition | 1 | 64 |
| q_causal | q_recognition | 6 | 322 |
| q_causal | q_recognition | 7 | 202 |
| q_causal | q_recognition | 8 | 381 |
| q_causal | q_recognition | 5 | 565 |
| q_causal | q_recognition | 9 | 15 |
| q_causal | q_recognition | 3 | 63 |
| q_causal | q_recognition | 4 | 61 |
| q_causal | q_recognition | 2 | 1 |
| q_causal | q_location | 1 | 611 |
| q_causal | q_judge | 2 | 6234 |
| q_causal | q_judge | 3 | 275 |
| q_causal | q_judge | 5 | 575 |
| q_causal | q_judge | 8 | 34 |
| q_causal | q_judge | 4 | 42 |
| q_causal | q_judge | 7 | 8 |
| q_causal | q_judge | 0 | 4 |
| q_causal | q_judge | 6 | 13 |
| q_causal | q_judge | 9 | 6 |
| q_causal | q_judge | 1 | 3 |
| q_causal | q_commonsense | 3 | 1038 |
| q_causal | q_commonsense | 5 | 24 |
| q_causal | q_commonsense | 2 | 6 |
| q_causal | q_commonsense | 8 | 26 |
| q_causal | q_commonsense | 0 | 2 |
| q_causal | q_commonsense | 6 | 1 |
| q_causal | q_commonsense | 4 | 3 |
| q_causal | q_count | 4 | 2600 |
| q_causal | q_count | 6 | 20 |
| q_causal | q_count | 0 | 35 |
| q_causal | q_count | 5 | 2 |
| q_causal | q_count | 8 | 1 |
| q_causal | q_action | 5 | 1176 |
| q_causal | q_action | 2 | 146 |
| q_causal | q_action | 0 | 43 |
| q_causal | q_action | 8 | 1 |
| q_causal | q_action | 3 | 4 |
| q_causal | q_action | 6 | 3 |
| q_causal | q_color | 6 | 2192 |
| q_causal | q_type | 7 | 1089 |
| q_causal | q_subcategory | 1 | 206 |
| q_causal | q_subcategory | 3 | 331 |
| q_causal | q_subcategory | 0 | 171 |
| q_causal | q_subcategory | 2 | 19 |
| q_causal | q_subcategory | 8 | 535 |
| q_causal | q_subcategory | 7 | 62 |
| q_causal | q_subcategory | 6 | 38 |
| q_causal | q_subcategory | 4 | 18 |
| q_causal | q_subcategory | 5 | 34 |
| q_causal | q_subcategory | 9 | 2 |
| q_causal | q_causal | 9 | 199 |
| q_causal | q_causal | 7 | 1 |

#### native / prefix 200

| Run | Subset | AP | Forget (max) | BWT (diagonal) |
| --- | --- | --- | --- | --- |
| native / prefix 200 | all | 36.992 | 0.6577777778 | -0.6577777778 |
| native / prefix 200 | novel | 37.34888889 | 0.30375 | -0.26875 |
| native / prefix 200 | seen | 38.77111111 | 0.2375 | -0.19125 |

##### all

| Stage / evaluated task | q_recognition | q_location | q_judge | q_commonsense | q_count | q_action | q_color | q_type | q_subcategory | q_causal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| q_recognition | 30.36 | — | — | — | — | — | — | — | — | — |
| q_location | 30.32 | 18.4 | — | — | — | — | — | — | — | — |
| q_judge | 30.33 | 18.4 | 68.08 | — | — | — | — | — | — | — |
| q_commonsense | 30.21 | 18.23 | 67.94 | 66.35 | — | — | — | — | — | — |
| q_count | 30.17 | 18.4 | 67.86 | 66.32 | 36.73 | — | — | — | — | — |
| q_action | 28.32 | 18.23 | 67.31 | 66.35 | 36.69 | 47.9 | — | — | — | — |
| q_color | 27.8 | 18.23 | 67.3 | 66.16 | 36.7 | 47.85 | 43.57 | — | — | — |
| q_type | 27.43 | 18.23 | 67.21 | 66.19 | 36.73 | 47.52 | 43.57 | 19.03 | — | — |
| q_subcategory | 25.98 | 18.23 | 67.2 | 66.19 | 36.66 | 47.52 | 43.57 | 19.03 | 39.52 | — |
| q_causal | 26.05 | 18.23 | 67.16 | 66.1 | 36.66 | 47.95 | 43.57 | 19.03 | 39.27 | 5.9 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| q_recognition | -4.31 |
| q_location | -0.17 |
| q_judge | -0.92 |
| q_commonsense | -0.25 |
| q_count | -0.07 |
| q_action | 0.05 |
| q_color | 0 |
| q_type | 0 |
| q_subcategory | -0.25 |

##### novel

| Stage / evaluated task | q_recognition | q_location | q_judge | q_commonsense | q_count | q_action | q_color | q_type | q_subcategory | q_causal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| q_recognition | — | — | — | — | — | — | — | — | — | — |
| q_location | — | 15.48 | — | — | — | — | — | — | — | — |
| q_judge | — | 15.48 | 66.25 | — | — | — | — | — | — | — |
| q_commonsense | — | 15.48 | 65.95 | 68.07 | — | — | — | — | — | — |
| q_count | — | 15.48 | 66.1 | 67.99 | 35.66 | — | — | — | — | — |
| q_action | — | 15 | 65.37 | 68.25 | 35.66 | 45.84 | — | — | — | — |
| q_color | — | 15 | 65.35 | 67.74 | 35.76 | 45.82 | 41.68 | — | — | — |
| q_type | — | 15 | 65.19 | 67.74 | 35.76 | 45.32 | 41.68 | 19.14 | — | — |
| q_subcategory | — | 15 | 65.04 | 66.97 | 35.66 | 45.45 | 41.68 | 19.14 | 38.64 | — |
| q_causal | — | 15 | 65.1 | 67.22 | 35.66 | 46.29 | 41.68 | 19.14 | 38.52 | 7.53 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| q_location | -0.48 |
| q_judge | -1.15 |
| q_commonsense | -0.85 |
| q_count | 0 |
| q_action | 0.45 |
| q_color | 0 |
| q_type | 0 |
| q_subcategory | -0.12 |

##### seen

| Stage / evaluated task | q_recognition | q_location | q_judge | q_commonsense | q_count | q_action | q_color | q_type | q_subcategory | q_causal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| q_recognition | — | — | — | — | — | — | — | — | — | — |
| q_location | — | 19.92 | — | — | — | — | — | — | — | — |
| q_judge | — | 19.92 | 69.11 | — | — | — | — | — | — | — |
| q_commonsense | — | 19.67 | 69.05 | 65.4 | — | — | — | — | — | — |
| q_count | — | 19.92 | 68.86 | 65.4 | 37.33 | — | — | — | — | — |
| q_action | — | 19.92 | 68.41 | 65.3 | 37.27 | 49.99 | — | — | — | — |
| q_color | — | 19.92 | 68.39 | 65.3 | 37.22 | 49.91 | 44.76 | — | — | — |
| q_type | — | 19.92 | 68.35 | 65.35 | 37.27 | 49.77 | 44.76 | 18.97 | — | — |
| q_subcategory | — | 19.92 | 68.41 | 65.77 | 37.21 | 49.62 | 44.76 | 18.97 | 40.11 | — |
| q_causal | — | 19.92 | 68.31 | 65.48 | 37.21 | 49.64 | 44.76 | 18.97 | 39.77 | 4.88 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| q_location | 0 |
| q_judge | -0.8 |
| q_commonsense | 0.08 |
| q_count | -0.12 |
| q_action | -0.35 |
| q_color | 0 |
| q_type | 0 |
| q_subcategory | -0.34 |

| Stage | Question-weighted routing accuracy |
| --- | --- |
| q_recognition | 1 |
| q_location | 0.9948709729 |
| q_judge | 0.9978411375 |
| q_commonsense | 0.9804582674 |
| q_count | 0.9761503112 |
| q_action | 0.9162357251 |
| q_color | 0.9122181538 |
| q_type | 0.9082169833 |
| q_subcategory | 0.8638493616 |
| q_causal | 0.8651805123 |

| Stage | Evaluated task | Expert | Question count |
| --- | --- | --- | --- |
| q_recognition | q_recognition | 0 | 5628 |
| q_location | q_recognition | 0 | 5598 |
| q_location | q_recognition | 1 | 30 |
| q_location | q_location | 1 | 609 |
| q_location | q_location | 0 | 2 |
| q_judge | q_recognition | 0 | 5601 |
| q_judge | q_recognition | 1 | 26 |
| q_judge | q_recognition | 2 | 1 |
| q_judge | q_location | 1 | 609 |
| q_judge | q_location | 0 | 2 |
| q_judge | q_judge | 2 | 7194 |
| q_commonsense | q_recognition | 0 | 5569 |
| q_commonsense | q_recognition | 1 | 22 |
| q_commonsense | q_recognition | 3 | 36 |
| q_commonsense | q_recognition | 2 | 1 |
| q_commonsense | q_location | 1 | 608 |
| q_commonsense | q_location | 0 | 3 |
| q_commonsense | q_judge | 2 | 6978 |
| q_commonsense | q_judge | 3 | 213 |
| q_commonsense | q_judge | 0 | 3 |
| q_commonsense | q_commonsense | 3 | 1094 |
| q_commonsense | q_commonsense | 2 | 3 |
| q_commonsense | q_commonsense | 0 | 3 |
| q_count | q_recognition | 0 | 5529 |
| q_count | q_recognition | 1 | 22 |
| q_count | q_recognition | 3 | 40 |
| q_count | q_recognition | 4 | 36 |
| q_count | q_recognition | 2 | 1 |
| q_count | q_location | 1 | 609 |
| q_count | q_location | 0 | 2 |
| q_count | q_judge | 2 | 6954 |
| q_count | q_judge | 3 | 225 |
| q_count | q_judge | 4 | 13 |
| q_count | q_judge | 0 | 2 |
| q_count | q_commonsense | 3 | 1093 |
| q_count | q_commonsense | 2 | 3 |
| q_count | q_commonsense | 0 | 3 |
| q_count | q_commonsense | 4 | 1 |
| q_count | q_count | 4 | 2596 |
| q_count | q_count | 0 | 62 |
| q_action | q_recognition | 0 | 5188 |
| q_action | q_recognition | 1 | 31 |
| q_action | q_recognition | 5 | 327 |
| q_action | q_recognition | 3 | 45 |
| q_action | q_recognition | 4 | 36 |
| q_action | q_recognition | 2 | 1 |
| q_action | q_location | 1 | 610 |
| q_action | q_location | 0 | 1 |
| q_action | q_judge | 2 | 6264 |
| q_action | q_judge | 3 | 257 |
| q_action | q_judge | 5 | 645 |
| q_action | q_judge | 0 | 8 |
| q_action | q_judge | 4 | 20 |
| q_action | q_commonsense | 3 | 1091 |
| q_action | q_commonsense | 2 | 4 |
| q_action | q_commonsense | 0 | 1 |
| q_action | q_commonsense | 5 | 3 |
| q_action | q_commonsense | 4 | 1 |
| q_action | q_count | 4 | 2596 |
| q_action | q_count | 0 | 61 |
| q_action | q_count | 5 | 1 |
| q_action | q_action | 5 | 1260 |
| q_action | q_action | 2 | 64 |
| q_action | q_action | 0 | 42 |
| q_action | q_action | 3 | 7 |
| q_color | q_recognition | 0 | 4910 |
| q_color | q_recognition | 1 | 44 |
| q_color | q_recognition | 6 | 245 |
| q_color | q_recognition | 5 | 320 |
| q_color | q_recognition | 3 | 69 |
| q_color | q_recognition | 4 | 39 |
| q_color | q_recognition | 2 | 1 |
| q_color | q_location | 1 | 610 |
| q_color | q_location | 0 | 1 |
| q_color | q_judge | 2 | 6274 |
| q_color | q_judge | 3 | 245 |
| q_color | q_judge | 5 | 638 |
| q_color | q_judge | 0 | 4 |
| q_color | q_judge | 6 | 10 |
| q_color | q_judge | 4 | 23 |
| q_color | q_commonsense | 3 | 1088 |
| q_color | q_commonsense | 2 | 5 |
| q_color | q_commonsense | 0 | 2 |
| q_color | q_commonsense | 5 | 3 |
| q_color | q_commonsense | 6 | 1 |
| q_color | q_commonsense | 4 | 1 |
| q_color | q_count | 4 | 2602 |
| q_color | q_count | 6 | 5 |
| q_color | q_count | 0 | 50 |
| q_color | q_count | 5 | 1 |
| q_color | q_action | 5 | 1258 |
| q_color | q_action | 2 | 60 |
| q_color | q_action | 0 | 45 |
| q_color | q_action | 3 | 8 |
| q_color | q_action | 6 | 2 |
| q_color | q_color | 6 | 2192 |
| q_type | q_recognition | 0 | 4725 |
| q_type | q_recognition | 1 | 49 |
| q_type | q_recognition | 6 | 269 |
| q_type | q_recognition | 7 | 127 |
| q_type | q_recognition | 5 | 330 |
| q_type | q_recognition | 3 | 89 |
| q_type | q_recognition | 4 | 38 |
| q_type | q_recognition | 2 | 1 |
| q_type | q_location | 1 | 610 |
| q_type | q_location | 0 | 1 |
| q_type | q_judge | 2 | 6269 |
| q_type | q_judge | 5 | 634 |
| q_type | q_judge | 3 | 245 |
| q_type | q_judge | 4 | 27 |
| q_type | q_judge | 7 | 5 |
| q_type | q_judge | 0 | 4 |
| q_type | q_judge | 6 | 10 |
| q_type | q_commonsense | 3 | 1090 |
| q_type | q_commonsense | 2 | 4 |
| q_type | q_commonsense | 0 | 1 |
| q_type | q_commonsense | 6 | 1 |
| q_type | q_commonsense | 4 | 2 |
| q_type | q_commonsense | 5 | 2 |
| q_type | q_count | 4 | 2604 |
| q_type | q_count | 6 | 5 |
| q_type | q_count | 0 | 48 |
| q_type | q_count | 5 | 1 |
| q_type | q_action | 5 | 1261 |
| q_type | q_action | 2 | 59 |
| q_type | q_action | 0 | 42 |
| q_type | q_action | 3 | 8 |
| q_type | q_action | 6 | 3 |
| q_type | q_color | 6 | 2192 |
| q_type | q_type | 7 | 1089 |
| q_subcategory | q_recognition | 0 | 4257 |
| q_subcategory | q_recognition | 1 | 42 |
| q_subcategory | q_recognition | 6 | 276 |
| q_subcategory | q_recognition | 7 | 121 |
| q_subcategory | q_recognition | 5 | 338 |
| q_subcategory | q_recognition | 8 | 517 |
| q_subcategory | q_recognition | 2 | 3 |
| q_subcategory | q_recognition | 4 | 38 |
| q_subcategory | q_recognition | 3 | 36 |
| q_subcategory | q_location | 1 | 610 |
| q_subcategory | q_location | 0 | 1 |
| q_subcategory | q_judge | 2 | 6342 |
| q_subcategory | q_judge | 3 | 140 |
| q_subcategory | q_judge | 5 | 599 |
| q_subcategory | q_judge | 8 | 66 |
| q_subcategory | q_judge | 7 | 6 |
| q_subcategory | q_judge | 0 | 5 |
| q_subcategory | q_judge | 6 | 13 |
| q_subcategory | q_judge | 4 | 23 |
| q_subcategory | q_commonsense | 3 | 1051 |
| q_subcategory | q_commonsense | 8 | 34 |
| q_subcategory | q_commonsense | 6 | 2 |
| q_subcategory | q_commonsense | 2 | 6 |
| q_subcategory | q_commonsense | 5 | 4 |
| q_subcategory | q_commonsense | 0 | 1 |
| q_subcategory | q_commonsense | 4 | 2 |
| q_subcategory | q_count | 4 | 2609 |
| q_subcategory | q_count | 6 | 7 |
| q_subcategory | q_count | 0 | 40 |
| q_subcategory | q_count | 5 | 2 |
| q_subcategory | q_action | 5 | 1250 |
| q_subcategory | q_action | 2 | 71 |
| q_subcategory | q_action | 0 | 40 |
| q_subcategory | q_action | 8 | 7 |
| q_subcategory | q_action | 6 | 3 |
| q_subcategory | q_action | 3 | 2 |
| q_subcategory | q_color | 6 | 2192 |
| q_subcategory | q_type | 7 | 1089 |
| q_subcategory | q_subcategory | 1 | 198 |
| q_subcategory | q_subcategory | 3 | 283 |
| q_subcategory | q_subcategory | 0 | 127 |
| q_subcategory | q_subcategory | 8 | 694 |
| q_subcategory | q_subcategory | 7 | 46 |
| q_subcategory | q_subcategory | 6 | 20 |
| q_subcategory | q_subcategory | 4 | 15 |
| q_subcategory | q_subcategory | 5 | 18 |
| q_subcategory | q_subcategory | 2 | 15 |
| q_causal | q_recognition | 0 | 4273 |
| q_causal | q_recognition | 1 | 41 |
| q_causal | q_recognition | 6 | 281 |
| q_causal | q_recognition | 7 | 130 |
| q_causal | q_recognition | 5 | 322 |
| q_causal | q_recognition | 9 | 9 |
| q_causal | q_recognition | 8 | 498 |
| q_causal | q_recognition | 4 | 38 |
| q_causal | q_recognition | 2 | 2 |
| q_causal | q_recognition | 3 | 34 |
| q_causal | q_location | 1 | 610 |
| q_causal | q_location | 0 | 1 |
| q_causal | q_judge | 2 | 6356 |
| q_causal | q_judge | 3 | 157 |
| q_causal | q_judge | 5 | 579 |
| q_causal | q_judge | 8 | 53 |
| q_causal | q_judge | 7 | 6 |
| q_causal | q_judge | 0 | 5 |
| q_causal | q_judge | 6 | 11 |
| q_causal | q_judge | 4 | 24 |
| q_causal | q_judge | 9 | 2 |
| q_causal | q_judge | 1 | 1 |
| q_causal | q_commonsense | 3 | 1060 |
| q_causal | q_commonsense | 8 | 26 |
| q_causal | q_commonsense | 6 | 2 |
| q_causal | q_commonsense | 2 | 5 |
| q_causal | q_commonsense | 7 | 1 |
| q_causal | q_commonsense | 0 | 1 |
| q_causal | q_commonsense | 5 | 3 |
| q_causal | q_commonsense | 4 | 2 |
| q_causal | q_count | 4 | 2611 |
| q_causal | q_count | 6 | 6 |
| q_causal | q_count | 0 | 39 |
| q_causal | q_count | 5 | 2 |
| q_causal | q_action | 5 | 1248 |
| q_causal | q_action | 2 | 77 |
| q_causal | q_action | 0 | 38 |
| q_causal | q_action | 8 | 5 |
| q_causal | q_action | 6 | 3 |
| q_causal | q_action | 3 | 2 |
| q_causal | q_color | 6 | 2192 |
| q_causal | q_type | 7 | 1089 |
| q_causal | q_subcategory | 1 | 200 |
| q_causal | q_subcategory | 3 | 307 |
| q_causal | q_subcategory | 0 | 135 |
| q_causal | q_subcategory | 8 | 660 |
| q_causal | q_subcategory | 7 | 46 |
| q_causal | q_subcategory | 6 | 21 |
| q_causal | q_subcategory | 4 | 15 |
| q_causal | q_subcategory | 5 | 14 |
| q_causal | q_subcategory | 2 | 17 |
| q_causal | q_subcategory | 9 | 1 |
| q_causal | q_causal | 9 | 199 |
| q_causal | q_causal | 7 | 1 |

#### native / prefix 300

| Run | Subset | AP | Forget (max) | BWT (diagonal) |
| --- | --- | --- | --- | --- |
| native / prefix 300 | all | 37.169 | 0.5833333333 | -0.58 |
| native / prefix 300 | novel | 37.42 | 0.22875 | -0.21625 |
| native / prefix 300 | seen | 38.95 | 0.24 | -0.21125 |

##### all

| Stage / evaluated task | q_recognition | q_location | q_judge | q_commonsense | q_count | q_action | q_color | q_type | q_subcategory | q_causal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| q_recognition | 30.36 | — | — | — | — | — | — | — | — | — |
| q_location | 30.35 | 18.4 | — | — | — | — | — | — | — | — |
| q_judge | 30.37 | 18.23 | 68.08 | — | — | — | — | — | — | — |
| q_commonsense | 30.26 | 18.38 | 67.99 | 66.44 | — | — | — | — | — | — |
| q_count | 30.18 | 18.23 | 67.91 | 66.41 | 36.73 | — | — | — | — | — |
| q_action | 28.45 | 18.4 | 67.47 | 66.46 | 36.69 | 48.14 | — | — | — | — |
| q_color | 28.15 | 18.23 | 67.49 | 66.28 | 36.73 | 47.8 | 43.57 | — | — | — |
| q_type | 27.87 | 18.23 | 67.42 | 66.31 | 36.73 | 47.87 | 43.57 | 19.03 | — | — |
| q_subcategory | 26.54 | 18.23 | 67.5 | 66.22 | 36.69 | 47.65 | 43.57 | 19.03 | 40.26 | — |
| q_causal | 26.71 | 18.23 | 67.43 | 66.4 | 36.73 | 47.73 | 43.57 | 19.03 | 39.96 | 5.9 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| q_recognition | -3.65 |
| q_location | -0.17 |
| q_judge | -0.65 |
| q_commonsense | -0.04 |
| q_count | 0 |
| q_action | -0.41 |
| q_color | 0 |
| q_type | 0 |
| q_subcategory | -0.3 |

##### novel

| Stage / evaluated task | q_recognition | q_location | q_judge | q_commonsense | q_count | q_action | q_color | q_type | q_subcategory | q_causal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| q_recognition | — | — | — | — | — | — | — | — | — | — |
| q_location | — | 15.48 | — | — | — | — | — | — | — | — |
| q_judge | — | 15.48 | 66.25 | — | — | — | — | — | — | — |
| q_commonsense | — | 15.48 | 66.07 | 68.33 | — | — | — | — | — | — |
| q_count | — | 15.48 | 66.07 | 68.25 | 35.66 | — | — | — | — | — |
| q_action | — | 15.48 | 65.75 | 68.33 | 35.66 | 45.75 | — | — | — | — |
| q_color | — | 15 | 65.69 | 67.81 | 35.76 | 45.42 | 41.68 | — | — | — |
| q_type | — | 15 | 65.58 | 67.81 | 35.76 | 45.69 | 41.68 | 19.14 | — | — |
| q_subcategory | — | 15 | 65.66 | 67.3 | 35.66 | 45.66 | 41.68 | 19.14 | 38.69 | — |
| q_causal | — | 15 | 65.4 | 67.81 | 35.76 | 45.66 | 41.68 | 19.14 | 38.8 | 7.53 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| q_location | -0.48 |
| q_judge | -0.85 |
| q_commonsense | -0.52 |
| q_count | 0.1 |
| q_action | -0.09 |
| q_color | 0 |
| q_type | 0 |
| q_subcategory | 0.11 |

##### seen

| Stage / evaluated task | q_recognition | q_location | q_judge | q_commonsense | q_count | q_action | q_color | q_type | q_subcategory | q_causal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| q_recognition | — | — | — | — | — | — | — | — | — | — |
| q_location | — | 19.92 | — | — | — | — | — | — | — | — |
| q_judge | — | 19.67 | 69.11 | — | — | — | — | — | — | — |
| q_commonsense | — | 19.9 | 69.07 | 65.4 | — | — | — | — | — | — |
| q_count | — | 19.67 | 68.95 | 65.4 | 37.33 | — | — | — | — | — |
| q_action | — | 19.92 | 68.44 | 65.44 | 37.27 | 50.56 | — | — | — | — |
| q_color | — | 19.92 | 68.5 | 65.44 | 37.27 | 50.22 | 44.76 | — | — | — |
| q_type | — | 19.92 | 68.45 | 65.49 | 37.27 | 50.07 | 44.76 | 18.97 | — | — |
| q_subcategory | — | 19.92 | 68.53 | 65.63 | 37.27 | 49.66 | 44.76 | 18.97 | 41.31 | — |
| q_causal | — | 19.92 | 68.57 | 65.63 | 37.27 | 49.82 | 44.76 | 18.97 | 40.73 | 4.88 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| q_location | 0 |
| q_judge | -0.54 |
| q_commonsense | 0.23 |
| q_count | -0.06 |
| q_action | -0.74 |
| q_color | 0 |
| q_type | 0 |
| q_subcategory | -0.58 |

| Stage | Question-weighted routing accuracy |
| --- | --- |
| q_recognition | 1 |
| q_location | 0.9953518192 |
| q_judge | 0.997915581 |
| q_commonsense | 0.9877520127 |
| q_count | 0.9826653481 |
| q_action | 0.9283020901 |
| q_color | 0.9252746194 |
| q_type | 0.9222705425 |
| q_subcategory | 0.8782081596 |
| q_causal | 0.8795021525 |

| Stage | Evaluated task | Expert | Question count |
| --- | --- | --- | --- |
| q_recognition | q_recognition | 0 | 5628 |
| q_location | q_recognition | 0 | 5601 |
| q_location | q_recognition | 1 | 27 |
| q_location | q_location | 1 | 609 |
| q_location | q_location | 0 | 2 |
| q_judge | q_recognition | 0 | 5604 |
| q_judge | q_recognition | 1 | 22 |
| q_judge | q_recognition | 2 | 2 |
| q_judge | q_location | 1 | 608 |
| q_judge | q_location | 0 | 3 |
| q_judge | q_judge | 2 | 7193 |
| q_judge | q_judge | 0 | 1 |
| q_commonsense | q_recognition | 0 | 5571 |
| q_commonsense | q_recognition | 1 | 20 |
| q_commonsense | q_recognition | 3 | 36 |
| q_commonsense | q_recognition | 2 | 1 |
| q_commonsense | q_location | 1 | 607 |
| q_commonsense | q_location | 0 | 4 |
| q_commonsense | q_judge | 2 | 7080 |
| q_commonsense | q_judge | 3 | 113 |
| q_commonsense | q_judge | 0 | 1 |
| q_commonsense | q_commonsense | 3 | 1097 |
| q_commonsense | q_commonsense | 2 | 1 |
| q_commonsense | q_commonsense | 0 | 2 |
| q_count | q_recognition | 0 | 5535 |
| q_count | q_recognition | 1 | 21 |
| q_count | q_recognition | 3 | 38 |
| q_count | q_recognition | 4 | 32 |
| q_count | q_recognition | 2 | 2 |
| q_count | q_location | 1 | 608 |
| q_count | q_location | 0 | 3 |
| q_count | q_judge | 2 | 7058 |
| q_count | q_judge | 3 | 126 |
| q_count | q_judge | 0 | 1 |
| q_count | q_judge | 4 | 9 |
| q_count | q_commonsense | 3 | 1096 |
| q_count | q_commonsense | 2 | 1 |
| q_count | q_commonsense | 0 | 2 |
| q_count | q_commonsense | 4 | 1 |
| q_count | q_count | 4 | 2596 |
| q_count | q_count | 0 | 62 |
| q_action | q_recognition | 0 | 5213 |
| q_action | q_recognition | 1 | 24 |
| q_action | q_recognition | 3 | 39 |
| q_action | q_recognition | 5 | 319 |
| q_action | q_recognition | 4 | 32 |
| q_action | q_recognition | 2 | 1 |
| q_action | q_location | 1 | 609 |
| q_action | q_location | 0 | 2 |
| q_action | q_judge | 2 | 6453 |
| q_action | q_judge | 5 | 554 |
| q_action | q_judge | 3 | 167 |
| q_action | q_judge | 0 | 4 |
| q_action | q_judge | 4 | 14 |
| q_action | q_judge | 1 | 2 |
| q_action | q_commonsense | 3 | 1094 |
| q_action | q_commonsense | 2 | 3 |
| q_action | q_commonsense | 0 | 1 |
| q_action | q_commonsense | 5 | 2 |
| q_action | q_count | 4 | 2596 |
| q_action | q_count | 0 | 61 |
| q_action | q_count | 5 | 1 |
| q_action | q_action | 5 | 1268 |
| q_action | q_action | 0 | 33 |
| q_action | q_action | 2 | 70 |
| q_action | q_action | 3 | 2 |
| q_color | q_recognition | 0 | 4982 |
| q_color | q_recognition | 1 | 36 |
| q_color | q_recognition | 6 | 202 |
| q_color | q_recognition | 5 | 316 |
| q_color | q_recognition | 3 | 56 |
| q_color | q_recognition | 4 | 35 |
| q_color | q_recognition | 2 | 1 |
| q_color | q_location | 1 | 610 |
| q_color | q_location | 0 | 1 |
| q_color | q_judge | 2 | 6470 |
| q_color | q_judge | 5 | 536 |
| q_color | q_judge | 3 | 166 |
| q_color | q_judge | 0 | 4 |
| q_color | q_judge | 4 | 13 |
| q_color | q_judge | 6 | 3 |
| q_color | q_judge | 1 | 2 |
| q_color | q_commonsense | 3 | 1092 |
| q_color | q_commonsense | 2 | 3 |
| q_color | q_commonsense | 0 | 2 |
| q_color | q_commonsense | 6 | 1 |
| q_color | q_commonsense | 5 | 2 |
| q_color | q_count | 4 | 2597 |
| q_color | q_count | 6 | 4 |
| q_color | q_count | 0 | 56 |
| q_color | q_count | 5 | 1 |
| q_color | q_action | 5 | 1262 |
| q_color | q_action | 2 | 71 |
| q_color | q_action | 0 | 35 |
| q_color | q_action | 3 | 3 |
| q_color | q_action | 6 | 2 |
| q_color | q_color | 6 | 2192 |
| q_type | q_recognition | 0 | 4828 |
| q_type | q_recognition | 1 | 43 |
| q_type | q_recognition | 6 | 219 |
| q_type | q_recognition | 7 | 119 |
| q_type | q_recognition | 5 | 311 |
| q_type | q_recognition | 3 | 73 |
| q_type | q_recognition | 4 | 34 |
| q_type | q_recognition | 2 | 1 |
| q_type | q_location | 1 | 610 |
| q_type | q_location | 0 | 1 |
| q_type | q_judge | 2 | 6479 |
| q_type | q_judge | 5 | 526 |
| q_type | q_judge | 3 | 160 |
| q_type | q_judge | 7 | 4 |
| q_type | q_judge | 0 | 3 |
| q_type | q_judge | 4 | 17 |
| q_type | q_judge | 6 | 5 |
| q_type | q_commonsense | 3 | 1093 |
| q_type | q_commonsense | 2 | 3 |
| q_type | q_commonsense | 0 | 1 |
| q_type | q_commonsense | 6 | 1 |
| q_type | q_commonsense | 5 | 2 |
| q_type | q_count | 4 | 2597 |
| q_type | q_count | 6 | 4 |
| q_type | q_count | 0 | 56 |
| q_type | q_count | 5 | 1 |
| q_type | q_action | 5 | 1259 |
| q_type | q_action | 2 | 76 |
| q_type | q_action | 0 | 33 |
| q_type | q_action | 3 | 3 |
| q_type | q_action | 6 | 2 |
| q_type | q_color | 6 | 2192 |
| q_type | q_type | 7 | 1089 |
| q_subcategory | q_recognition | 0 | 4384 |
| q_subcategory | q_recognition | 1 | 34 |
| q_subcategory | q_recognition | 6 | 238 |
| q_subcategory | q_recognition | 7 | 113 |
| q_subcategory | q_recognition | 5 | 340 |
| q_subcategory | q_recognition | 8 | 457 |
| q_subcategory | q_recognition | 4 | 35 |
| q_subcategory | q_recognition | 3 | 26 |
| q_subcategory | q_recognition | 2 | 1 |
| q_subcategory | q_location | 1 | 610 |
| q_subcategory | q_location | 0 | 1 |
| q_subcategory | q_judge | 2 | 6502 |
| q_subcategory | q_judge | 5 | 511 |
| q_subcategory | q_judge | 3 | 53 |
| q_subcategory | q_judge | 8 | 97 |
| q_subcategory | q_judge | 7 | 7 |
| q_subcategory | q_judge | 0 | 2 |
| q_subcategory | q_judge | 4 | 16 |
| q_subcategory | q_judge | 6 | 6 |
| q_subcategory | q_commonsense | 3 | 1055 |
| q_subcategory | q_commonsense | 8 | 35 |
| q_subcategory | q_commonsense | 6 | 2 |
| q_subcategory | q_commonsense | 2 | 5 |
| q_subcategory | q_commonsense | 4 | 1 |
| q_subcategory | q_commonsense | 5 | 2 |
| q_subcategory | q_count | 4 | 2603 |
| q_subcategory | q_count | 6 | 4 |
| q_subcategory | q_count | 0 | 50 |
| q_subcategory | q_count | 5 | 1 |
| q_subcategory | q_action | 5 | 1252 |
| q_subcategory | q_action | 2 | 79 |
| q_subcategory | q_action | 8 | 6 |
| q_subcategory | q_action | 0 | 34 |
| q_subcategory | q_action | 6 | 2 |
| q_subcategory | q_color | 6 | 2192 |
| q_subcategory | q_type | 7 | 1089 |
| q_subcategory | q_subcategory | 1 | 182 |
| q_subcategory | q_subcategory | 3 | 251 |
| q_subcategory | q_subcategory | 0 | 145 |
| q_subcategory | q_subcategory | 8 | 741 |
| q_subcategory | q_subcategory | 7 | 44 |
| q_subcategory | q_subcategory | 6 | 16 |
| q_subcategory | q_subcategory | 4 | 9 |
| q_subcategory | q_subcategory | 5 | 13 |
| q_subcategory | q_subcategory | 2 | 15 |
| q_causal | q_recognition | 0 | 4426 |
| q_causal | q_recognition | 1 | 36 |
| q_causal | q_recognition | 6 | 245 |
| q_causal | q_recognition | 7 | 118 |
| q_causal | q_recognition | 5 | 311 |
| q_causal | q_recognition | 9 | 9 |
| q_causal | q_recognition | 8 | 423 |
| q_causal | q_recognition | 4 | 35 |
| q_causal | q_recognition | 2 | 2 |
| q_causal | q_recognition | 3 | 23 |
| q_causal | q_location | 1 | 610 |
| q_causal | q_location | 0 | 1 |
| q_causal | q_judge | 2 | 6492 |
| q_causal | q_judge | 5 | 508 |
| q_causal | q_judge | 3 | 76 |
| q_causal | q_judge | 8 | 85 |
| q_causal | q_judge | 7 | 7 |
| q_causal | q_judge | 0 | 3 |
| q_causal | q_judge | 4 | 15 |
| q_causal | q_judge | 6 | 5 |
| q_causal | q_judge | 9 | 3 |
| q_causal | q_commonsense | 3 | 1068 |
| q_causal | q_commonsense | 8 | 23 |
| q_causal | q_commonsense | 6 | 2 |
| q_causal | q_commonsense | 2 | 4 |
| q_causal | q_commonsense | 5 | 2 |
| q_causal | q_commonsense | 4 | 1 |
| q_causal | q_count | 4 | 2603 |
| q_causal | q_count | 6 | 3 |
| q_causal | q_count | 0 | 51 |
| q_causal | q_count | 5 | 1 |
| q_causal | q_action | 5 | 1246 |
| q_causal | q_action | 2 | 89 |
| q_causal | q_action | 8 | 4 |
| q_causal | q_action | 0 | 32 |
| q_causal | q_action | 6 | 2 |
| q_causal | q_color | 6 | 2192 |
| q_causal | q_type | 7 | 1089 |
| q_causal | q_subcategory | 1 | 188 |
| q_causal | q_subcategory | 3 | 268 |
| q_causal | q_subcategory | 0 | 152 |
| q_causal | q_subcategory | 8 | 709 |
| q_causal | q_subcategory | 7 | 46 |
| q_causal | q_subcategory | 6 | 15 |
| q_causal | q_subcategory | 4 | 12 |
| q_causal | q_subcategory | 2 | 14 |
| q_causal | q_subcategory | 5 | 11 |
| q_causal | q_subcategory | 9 | 1 |
| q_causal | q_causal | 9 | 199 |
| q_causal | q_causal | 7 | 1 |

#### native / prefix 400

| Run | Subset | AP | Forget (max) | BWT (diagonal) |
| --- | --- | --- | --- | --- |
| native / prefix 400 | all | 37.272 | 0.4011111111 | -0.3922222222 |
| native / prefix 400 | novel | 37.53333333 | 0.12875 | -0.08375 |
| native / prefix 400 | seen | 38.93333333 | 0.09875 | -0.0925 |

##### all

| Stage / evaluated task | q_recognition | q_location | q_judge | q_commonsense | q_count | q_action | q_color | q_type | q_subcategory | q_causal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| q_recognition | 30.36 | — | — | — | — | — | — | — | — | — |
| q_location | 30.33 | 18.4 | — | — | — | — | — | — | — | — |
| q_judge | 30.37 | 18.23 | 68.08 | — | — | — | — | — | — | — |
| q_commonsense | 30.26 | 18.38 | 68 | 66.37 | — | — | — | — | — | — |
| q_count | 30.2 | 18.23 | 67.99 | 66.44 | 36.73 | — | — | — | — | — |
| q_action | 28.86 | 18.4 | 67.61 | 66.37 | 36.69 | 47.92 | — | — | — | — |
| q_color | 28.57 | 18.23 | 67.55 | 66.31 | 36.73 | 47.55 | 43.57 | — | — | — |
| q_type | 28.29 | 18.23 | 67.47 | 66.31 | 36.73 | 47.65 | 43.57 | 19.03 | — | — |
| q_subcategory | 27.2 | 18.23 | 67.55 | 66.27 | 36.73 | 47.54 | 43.57 | 19.03 | 39.89 | — |
| q_causal | 27.4 | 18.23 | 67.51 | 66.55 | 36.73 | 47.6 | 43.57 | 19.03 | 40.2 | 5.9 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| q_recognition | -2.96 |
| q_location | -0.17 |
| q_judge | -0.57 |
| q_commonsense | 0.18 |
| q_count | 0 |
| q_action | -0.32 |
| q_color | 0 |
| q_type | 0 |
| q_subcategory | 0.31 |

##### novel

| Stage / evaluated task | q_recognition | q_location | q_judge | q_commonsense | q_count | q_action | q_color | q_type | q_subcategory | q_causal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| q_recognition | — | — | — | — | — | — | — | — | — | — |
| q_location | — | 15.48 | — | — | — | — | — | — | — | — |
| q_judge | — | 15.48 | 66.25 | — | — | — | — | — | — | — |
| q_commonsense | — | 15.48 | 66.08 | 68.07 | — | — | — | — | — | — |
| q_count | — | 15.48 | 66.05 | 68.33 | 35.66 | — | — | — | — | — |
| q_action | — | 15.48 | 65.88 | 68.33 | 35.66 | 45.56 | — | — | — | — |
| q_color | — | 15 | 65.68 | 67.81 | 35.76 | 45.14 | 41.68 | — | — | — |
| q_type | — | 15 | 65.65 | 67.81 | 35.76 | 45.42 | 41.68 | 19.14 | — | — |
| q_subcategory | — | 15 | 65.64 | 67.74 | 35.76 | 45.56 | 41.68 | 19.14 | 39.1 | — |
| q_causal | — | 15 | 65.54 | 67.99 | 35.76 | 45.71 | 41.68 | 19.14 | 39.45 | 7.53 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| q_location | -0.48 |
| q_judge | -0.71 |
| q_commonsense | -0.08 |
| q_count | 0.1 |
| q_action | 0.15 |
| q_color | 0 |
| q_type | 0 |
| q_subcategory | 0.35 |

##### seen

| Stage / evaluated task | q_recognition | q_location | q_judge | q_commonsense | q_count | q_action | q_color | q_type | q_subcategory | q_causal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| q_recognition | — | — | — | — | — | — | — | — | — | — |
| q_location | — | 19.92 | — | — | — | — | — | — | — | — |
| q_judge | — | 19.67 | 69.11 | — | — | — | — | — | — | — |
| q_commonsense | — | 19.9 | 69.08 | 65.44 | — | — | — | — | — | — |
| q_count | — | 19.67 | 69.07 | 65.4 | 37.33 | — | — | — | — | — |
| q_action | — | 19.92 | 68.59 | 65.3 | 37.27 | 50.31 | — | — | — | — |
| q_color | — | 19.92 | 68.61 | 65.49 | 37.27 | 49.99 | 44.76 | — | — | — |
| q_type | — | 19.92 | 68.49 | 65.49 | 37.27 | 49.93 | 44.76 | 18.97 | — | — |
| q_subcategory | — | 19.92 | 68.64 | 65.47 | 37.27 | 49.54 | 44.76 | 18.97 | 40.42 | — |
| q_causal | — | 19.92 | 68.62 | 65.75 | 37.27 | 49.53 | 44.76 | 18.97 | 40.7 | 4.88 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| q_location | 0 |
| q_judge | -0.49 |
| q_commonsense | 0.31 |
| q_count | -0.06 |
| q_action | -0.78 |
| q_color | 0 |
| q_type | 0 |
| q_subcategory | 0.28 |

| Stage | Question-weighted routing accuracy |
| --- | --- |
| q_recognition | 1 |
| q_location | 0.9953518192 |
| q_judge | 0.9978411375 |
| q_commonsense | 0.9896786624 |
| q_count | 0.9854575068 |
| q_action | 0.9360051713 |
| q_color | 0.9326459819 |
| q_type | 0.9284504463 |
| q_subcategory | 0.8878380121 |
| q_causal | 0.8895187758 |

| Stage | Evaluated task | Expert | Question count |
| --- | --- | --- | --- |
| q_recognition | q_recognition | 0 | 5628 |
| q_location | q_recognition | 0 | 5601 |
| q_location | q_recognition | 1 | 27 |
| q_location | q_location | 1 | 609 |
| q_location | q_location | 0 | 2 |
| q_judge | q_recognition | 0 | 5604 |
| q_judge | q_recognition | 1 | 22 |
| q_judge | q_recognition | 2 | 2 |
| q_judge | q_location | 1 | 607 |
| q_judge | q_location | 0 | 4 |
| q_judge | q_judge | 2 | 7193 |
| q_judge | q_judge | 0 | 1 |
| q_commonsense | q_recognition | 0 | 5575 |
| q_commonsense | q_recognition | 1 | 20 |
| q_commonsense | q_recognition | 3 | 32 |
| q_commonsense | q_recognition | 2 | 1 |
| q_commonsense | q_location | 1 | 607 |
| q_commonsense | q_location | 0 | 4 |
| q_commonsense | q_judge | 2 | 7104 |
| q_commonsense | q_judge | 3 | 89 |
| q_commonsense | q_judge | 0 | 1 |
| q_commonsense | q_commonsense | 3 | 1097 |
| q_commonsense | q_commonsense | 2 | 1 |
| q_commonsense | q_commonsense | 0 | 2 |
| q_count | q_recognition | 0 | 5542 |
| q_count | q_recognition | 1 | 20 |
| q_count | q_recognition | 3 | 34 |
| q_count | q_recognition | 4 | 30 |
| q_count | q_recognition | 2 | 2 |
| q_count | q_location | 1 | 607 |
| q_count | q_location | 0 | 4 |
| q_count | q_judge | 2 | 7099 |
| q_count | q_judge | 3 | 91 |
| q_count | q_judge | 0 | 1 |
| q_count | q_judge | 4 | 3 |
| q_count | q_commonsense | 3 | 1097 |
| q_count | q_commonsense | 2 | 1 |
| q_count | q_commonsense | 0 | 2 |
| q_count | q_count | 4 | 2596 |
| q_count | q_count | 0 | 62 |
| q_action | q_recognition | 0 | 5288 |
| q_action | q_recognition | 1 | 26 |
| q_action | q_recognition | 5 | 253 |
| q_action | q_recognition | 3 | 31 |
| q_action | q_recognition | 4 | 29 |
| q_action | q_recognition | 2 | 1 |
| q_action | q_location | 1 | 608 |
| q_action | q_location | 0 | 3 |
| q_action | q_judge | 2 | 6511 |
| q_action | q_judge | 5 | 538 |
| q_action | q_judge | 3 | 131 |
| q_action | q_judge | 0 | 5 |
| q_action | q_judge | 4 | 8 |
| q_action | q_judge | 1 | 1 |
| q_action | q_commonsense | 3 | 1095 |
| q_action | q_commonsense | 2 | 1 |
| q_action | q_commonsense | 0 | 2 |
| q_action | q_commonsense | 5 | 2 |
| q_action | q_count | 4 | 2596 |
| q_action | q_count | 0 | 61 |
| q_action | q_count | 5 | 1 |
| q_action | q_action | 5 | 1278 |
| q_action | q_action | 2 | 54 |
| q_action | q_action | 0 | 37 |
| q_action | q_action | 3 | 4 |
| q_color | q_recognition | 0 | 5065 |
| q_color | q_recognition | 1 | 33 |
| q_color | q_recognition | 6 | 197 |
| q_color | q_recognition | 5 | 254 |
| q_color | q_recognition | 4 | 33 |
| q_color | q_recognition | 3 | 46 |
| q_color | q_location | 1 | 610 |
| q_color | q_location | 0 | 1 |
| q_color | q_judge | 2 | 6514 |
| q_color | q_judge | 5 | 535 |
| q_color | q_judge | 3 | 130 |
| q_color | q_judge | 0 | 3 |
| q_color | q_judge | 4 | 8 |
| q_color | q_judge | 6 | 3 |
| q_color | q_judge | 1 | 1 |
| q_color | q_commonsense | 3 | 1095 |
| q_color | q_commonsense | 2 | 1 |
| q_color | q_commonsense | 0 | 1 |
| q_color | q_commonsense | 6 | 1 |
| q_color | q_commonsense | 5 | 2 |
| q_color | q_count | 4 | 2598 |
| q_color | q_count | 6 | 3 |
| q_color | q_count | 0 | 56 |
| q_color | q_count | 5 | 1 |
| q_color | q_action | 5 | 1284 |
| q_color | q_action | 0 | 37 |
| q_color | q_action | 2 | 46 |
| q_color | q_action | 3 | 4 |
| q_color | q_action | 6 | 2 |
| q_color | q_color | 6 | 2192 |
| q_type | q_recognition | 0 | 4914 |
| q_type | q_recognition | 1 | 42 |
| q_type | q_recognition | 6 | 207 |
| q_type | q_recognition | 7 | 115 |
| q_type | q_recognition | 5 | 250 |
| q_type | q_recognition | 3 | 65 |
| q_type | q_recognition | 4 | 34 |
| q_type | q_recognition | 2 | 1 |
| q_type | q_location | 1 | 610 |
| q_type | q_location | 0 | 1 |
| q_type | q_judge | 2 | 6511 |
| q_type | q_judge | 5 | 533 |
| q_type | q_judge | 3 | 127 |
| q_type | q_judge | 7 | 4 |
| q_type | q_judge | 0 | 2 |
| q_type | q_judge | 4 | 12 |
| q_type | q_judge | 6 | 5 |
| q_type | q_commonsense | 3 | 1095 |
| q_type | q_commonsense | 2 | 1 |
| q_type | q_commonsense | 0 | 1 |
| q_type | q_commonsense | 6 | 1 |
| q_type | q_commonsense | 5 | 2 |
| q_type | q_count | 4 | 2598 |
| q_type | q_count | 6 | 3 |
| q_type | q_count | 0 | 56 |
| q_type | q_count | 5 | 1 |
| q_type | q_action | 5 | 1273 |
| q_type | q_action | 2 | 55 |
| q_type | q_action | 0 | 41 |
| q_type | q_action | 6 | 2 |
| q_type | q_action | 3 | 2 |
| q_type | q_color | 6 | 2192 |
| q_type | q_type | 7 | 1089 |
| q_subcategory | q_recognition | 0 | 4524 |
| q_subcategory | q_recognition | 1 | 30 |
| q_subcategory | q_recognition | 6 | 226 |
| q_subcategory | q_recognition | 7 | 111 |
| q_subcategory | q_recognition | 5 | 267 |
| q_subcategory | q_recognition | 8 | 403 |
| q_subcategory | q_recognition | 4 | 37 |
| q_subcategory | q_recognition | 3 | 30 |
| q_subcategory | q_location | 1 | 610 |
| q_subcategory | q_location | 0 | 1 |
| q_subcategory | q_judge | 2 | 6518 |
| q_subcategory | q_judge | 5 | 512 |
| q_subcategory | q_judge | 3 | 45 |
| q_subcategory | q_judge | 8 | 94 |
| q_subcategory | q_judge | 7 | 5 |
| q_subcategory | q_judge | 0 | 4 |
| q_subcategory | q_judge | 4 | 10 |
| q_subcategory | q_judge | 6 | 6 |
| q_subcategory | q_commonsense | 3 | 1056 |
| q_subcategory | q_commonsense | 8 | 34 |
| q_subcategory | q_commonsense | 6 | 2 |
| q_subcategory | q_commonsense | 2 | 3 |
| q_subcategory | q_commonsense | 5 | 3 |
| q_subcategory | q_commonsense | 0 | 2 |
| q_subcategory | q_count | 4 | 2602 |
| q_subcategory | q_count | 6 | 3 |
| q_subcategory | q_count | 0 | 52 |
| q_subcategory | q_count | 5 | 1 |
| q_subcategory | q_action | 5 | 1268 |
| q_subcategory | q_action | 2 | 61 |
| q_subcategory | q_action | 0 | 36 |
| q_subcategory | q_action | 8 | 5 |
| q_subcategory | q_action | 6 | 2 |
| q_subcategory | q_action | 3 | 1 |
| q_subcategory | q_color | 6 | 2192 |
| q_subcategory | q_type | 7 | 1089 |
| q_subcategory | q_subcategory | 1 | 173 |
| q_subcategory | q_subcategory | 8 | 793 |
| q_subcategory | q_subcategory | 0 | 137 |
| q_subcategory | q_subcategory | 3 | 229 |
| q_subcategory | q_subcategory | 7 | 42 |
| q_subcategory | q_subcategory | 6 | 12 |
| q_subcategory | q_subcategory | 4 | 8 |
| q_subcategory | q_subcategory | 5 | 12 |
| q_subcategory | q_subcategory | 2 | 10 |
| q_causal | q_recognition | 0 | 4561 |
| q_causal | q_recognition | 1 | 32 |
| q_causal | q_recognition | 6 | 234 |
| q_causal | q_recognition | 7 | 114 |
| q_causal | q_recognition | 9 | 9 |
| q_causal | q_recognition | 8 | 373 |
| q_causal | q_recognition | 5 | 244 |
| q_causal | q_recognition | 4 | 36 |
| q_causal | q_recognition | 3 | 24 |
| q_causal | q_recognition | 2 | 1 |
| q_causal | q_location | 1 | 610 |
| q_causal | q_location | 0 | 1 |
| q_causal | q_judge | 2 | 6538 |
| q_causal | q_judge | 5 | 494 |
| q_causal | q_judge | 3 | 51 |
| q_causal | q_judge | 8 | 82 |
| q_causal | q_judge | 7 | 7 |
| q_causal | q_judge | 0 | 4 |
| q_causal | q_judge | 4 | 10 |
| q_causal | q_judge | 6 | 6 |
| q_causal | q_judge | 9 | 2 |
| q_causal | q_commonsense | 3 | 1065 |
| q_causal | q_commonsense | 8 | 27 |
| q_causal | q_commonsense | 6 | 2 |
| q_causal | q_commonsense | 2 | 3 |
| q_causal | q_commonsense | 5 | 2 |
| q_causal | q_commonsense | 0 | 1 |
| q_causal | q_count | 4 | 2600 |
| q_causal | q_count | 6 | 3 |
| q_causal | q_count | 0 | 54 |
| q_causal | q_count | 5 | 1 |
| q_causal | q_action | 5 | 1256 |
| q_causal | q_action | 2 | 68 |
| q_causal | q_action | 0 | 42 |
| q_causal | q_action | 8 | 4 |
| q_causal | q_action | 6 | 2 |
| q_causal | q_action | 3 | 1 |
| q_causal | q_color | 6 | 2192 |
| q_causal | q_type | 7 | 1089 |
| q_causal | q_subcategory | 1 | 182 |
| q_causal | q_subcategory | 8 | 759 |
| q_causal | q_subcategory | 0 | 142 |
| q_causal | q_subcategory | 3 | 245 |
| q_causal | q_subcategory | 7 | 43 |
| q_causal | q_subcategory | 6 | 14 |
| q_causal | q_subcategory | 4 | 9 |
| q_causal | q_subcategory | 2 | 10 |
| q_causal | q_subcategory | 5 | 11 |
| q_causal | q_subcategory | 9 | 1 |
| q_causal | q_causal | 9 | 199 |
| q_causal | q_causal | 7 | 1 |

#### native / prefix 500

| Run | Subset | AP | Forget (max) | BWT (diagonal) |
| --- | --- | --- | --- | --- |
| native / prefix 500 | all | 37.217 | 0.4411111111 | -0.4222222222 |
| native / prefix 500 | novel | 37.44777778 | 0.15125 | -0.12375 |
| native / prefix 500 | seen | 38.88666667 | 0.21375 | -0.1375 |

##### all

| Stage / evaluated task | q_recognition | q_location | q_judge | q_commonsense | q_count | q_action | q_color | q_type | q_subcategory | q_causal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| q_recognition | 30.36 | — | — | — | — | — | — | — | — | — |
| q_location | 30.32 | 18.4 | — | — | — | — | — | — | — | — |
| q_judge | 30.38 | 18.4 | 68.08 | — | — | — | — | — | — | — |
| q_commonsense | 30.28 | 18.38 | 67.96 | 66.46 | — | — | — | — | — | — |
| q_count | 30.29 | 18.4 | 67.94 | 66.46 | 36.73 | — | — | — | — | — |
| q_action | 29.01 | 18.4 | 67.61 | 66.49 | 36.69 | 47.38 | — | — | — | — |
| q_color | 28.7 | 18.4 | 67.54 | 66.4 | 36.73 | 47.22 | 43.57 | — | — | — |
| q_type | 28.36 | 18.23 | 67.48 | 66.31 | 36.73 | 47.19 | 43.57 | 19.03 | — | — |
| q_subcategory | 27.53 | 18.23 | 67.54 | 66.61 | 36.69 | 47.27 | 43.57 | 19.03 | 40.06 | — |
| q_causal | 27.47 | 18.23 | 67.51 | 66.4 | 36.73 | 47.17 | 43.57 | 19.03 | 40.16 | 5.9 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| q_recognition | -2.89 |
| q_location | -0.17 |
| q_judge | -0.57 |
| q_commonsense | -0.06 |
| q_count | 0 |
| q_action | -0.21 |
| q_color | 0 |
| q_type | 0 |
| q_subcategory | 0.1 |

##### novel

| Stage / evaluated task | q_recognition | q_location | q_judge | q_commonsense | q_count | q_action | q_color | q_type | q_subcategory | q_causal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| q_recognition | — | — | — | — | — | — | — | — | — | — |
| q_location | — | 15.48 | — | — | — | — | — | — | — | — |
| q_judge | — | 15.48 | 66.25 | — | — | — | — | — | — | — |
| q_commonsense | — | 15.48 | 66.01 | 68.33 | — | — | — | — | — | — |
| q_count | — | 15.48 | 66.07 | 68.33 | 35.66 | — | — | — | — | — |
| q_action | — | 15.48 | 65.79 | 68.33 | 35.66 | 44.78 | — | — | — | — |
| q_color | — | 15.48 | 65.62 | 68.07 | 35.76 | 44.65 | 41.68 | — | — | — |
| q_type | — | 15 | 65.69 | 67.81 | 35.76 | 44.65 | 41.68 | 19.14 | — | — |
| q_subcategory | — | 15 | 65.6 | 67.63 | 35.66 | 44.9 | 41.68 | 19.14 | 39.17 | — |
| q_causal | — | 15 | 65.43 | 68.07 | 35.76 | 44.99 | 41.68 | 19.14 | 39.43 | 7.53 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| q_location | -0.48 |
| q_judge | -0.82 |
| q_commonsense | -0.26 |
| q_count | 0.1 |
| q_action | 0.21 |
| q_color | 0 |
| q_type | 0 |
| q_subcategory | 0.26 |

##### seen

| Stage / evaluated task | q_recognition | q_location | q_judge | q_commonsense | q_count | q_action | q_color | q_type | q_subcategory | q_causal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| q_recognition | — | — | — | — | — | — | — | — | — | — |
| q_location | — | 19.92 | — | — | — | — | — | — | — | — |
| q_judge | — | 19.92 | 69.11 | — | — | — | — | — | — | — |
| q_commonsense | — | 19.9 | 69.06 | 65.44 | — | — | — | — | — | — |
| q_count | — | 19.92 | 69 | 65.44 | 37.33 | — | — | — | — | — |
| q_action | — | 19.92 | 68.64 | 65.49 | 37.27 | 50.01 | — | — | — | — |
| q_color | — | 19.92 | 68.62 | 65.49 | 37.27 | 49.82 | 44.76 | — | — | — |
| q_type | — | 19.92 | 68.49 | 65.49 | 37.27 | 49.76 | 44.76 | 18.97 | — | — |
| q_subcategory | — | 19.92 | 68.63 | 66.05 | 37.27 | 49.68 | 44.76 | 18.97 | 40.66 | — |
| q_causal | — | 19.92 | 68.67 | 65.49 | 37.27 | 49.38 | 44.76 | 18.97 | 40.64 | 4.88 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| q_location | 0 |
| q_judge | -0.44 |
| q_commonsense | 0.05 |
| q_count | -0.06 |
| q_action | -0.63 |
| q_color | 0 |
| q_type | 0 |
| q_subcategory | -0.02 |

| Stage | Question-weighted routing accuracy |
| --- | --- |
| q_recognition | 1 |
| q_location | 0.9953518192 |
| q_judge | 0.9982133552 |
| q_commonsense | 0.9902291337 |
| q_count | 0.9860392066 |
| q_action | 0.9388062917 |
| q_color | 0.9358257853 |
| q_type | 0.931700618 |
| q_subcategory | 0.8943725549 |
| q_causal | 0.8945483995 |

| Stage | Evaluated task | Expert | Question count |
| --- | --- | --- | --- |
| q_recognition | q_recognition | 0 | 5628 |
| q_location | q_recognition | 0 | 5601 |
| q_location | q_recognition | 1 | 27 |
| q_location | q_location | 1 | 609 |
| q_location | q_location | 0 | 2 |
| q_judge | q_recognition | 0 | 5606 |
| q_judge | q_recognition | 1 | 21 |
| q_judge | q_recognition | 2 | 1 |
| q_judge | q_location | 1 | 609 |
| q_judge | q_location | 0 | 2 |
| q_judge | q_judge | 2 | 7194 |
| q_commonsense | q_recognition | 0 | 5585 |
| q_commonsense | q_recognition | 1 | 21 |
| q_commonsense | q_recognition | 3 | 22 |
| q_commonsense | q_location | 1 | 607 |
| q_commonsense | q_location | 0 | 4 |
| q_commonsense | q_judge | 2 | 7101 |
| q_commonsense | q_judge | 3 | 92 |
| q_commonsense | q_judge | 0 | 1 |
| q_commonsense | q_commonsense | 3 | 1098 |
| q_commonsense | q_commonsense | 2 | 1 |
| q_commonsense | q_commonsense | 0 | 1 |
| q_count | q_recognition | 0 | 5555 |
| q_count | q_recognition | 1 | 21 |
| q_count | q_recognition | 4 | 29 |
| q_count | q_recognition | 3 | 21 |
| q_count | q_recognition | 2 | 2 |
| q_count | q_location | 1 | 609 |
| q_count | q_location | 0 | 2 |
| q_count | q_judge | 2 | 7093 |
| q_count | q_judge | 3 | 98 |
| q_count | q_judge | 4 | 3 |
| q_count | q_commonsense | 3 | 1098 |
| q_count | q_commonsense | 2 | 1 |
| q_count | q_commonsense | 0 | 1 |
| q_count | q_count | 4 | 2596 |
| q_count | q_count | 0 | 62 |
| q_action | q_recognition | 0 | 5306 |
| q_action | q_recognition | 1 | 25 |
| q_action | q_recognition | 5 | 241 |
| q_action | q_recognition | 4 | 30 |
| q_action | q_recognition | 3 | 26 |
| q_action | q_location | 1 | 609 |
| q_action | q_location | 0 | 2 |
| q_action | q_judge | 2 | 6532 |
| q_action | q_judge | 5 | 544 |
| q_action | q_judge | 3 | 107 |
| q_action | q_judge | 0 | 5 |
| q_action | q_judge | 1 | 1 |
| q_action | q_judge | 4 | 5 |
| q_action | q_commonsense | 3 | 1097 |
| q_action | q_commonsense | 2 | 2 |
| q_action | q_commonsense | 5 | 1 |
| q_action | q_count | 4 | 2596 |
| q_action | q_count | 0 | 61 |
| q_action | q_count | 5 | 1 |
| q_action | q_action | 5 | 1288 |
| q_action | q_action | 0 | 35 |
| q_action | q_action | 2 | 48 |
| q_action | q_action | 3 | 2 |
| q_color | q_recognition | 0 | 5106 |
| q_color | q_recognition | 1 | 33 |
| q_color | q_recognition | 6 | 176 |
| q_color | q_recognition | 5 | 247 |
| q_color | q_recognition | 4 | 32 |
| q_color | q_recognition | 3 | 34 |
| q_color | q_location | 1 | 609 |
| q_color | q_location | 0 | 2 |
| q_color | q_judge | 2 | 6534 |
| q_color | q_judge | 5 | 537 |
| q_color | q_judge | 3 | 111 |
| q_color | q_judge | 0 | 4 |
| q_color | q_judge | 6 | 3 |
| q_color | q_judge | 4 | 5 |
| q_color | q_commonsense | 3 | 1096 |
| q_color | q_commonsense | 2 | 2 |
| q_color | q_commonsense | 0 | 1 |
| q_color | q_commonsense | 5 | 1 |
| q_color | q_count | 4 | 2598 |
| q_color | q_count | 6 | 3 |
| q_color | q_count | 0 | 56 |
| q_color | q_count | 5 | 1 |
| q_color | q_action | 5 | 1289 |
| q_color | q_action | 0 | 35 |
| q_color | q_action | 2 | 46 |
| q_color | q_action | 6 | 2 |
| q_color | q_action | 3 | 1 |
| q_color | q_color | 6 | 2192 |
| q_type | q_recognition | 0 | 4953 |
| q_type | q_recognition | 1 | 36 |
| q_type | q_recognition | 6 | 201 |
| q_type | q_recognition | 7 | 110 |
| q_type | q_recognition | 5 | 250 |
| q_type | q_recognition | 4 | 33 |
| q_type | q_recognition | 3 | 45 |
| q_type | q_location | 1 | 610 |
| q_type | q_location | 0 | 1 |
| q_type | q_judge | 2 | 6533 |
| q_type | q_judge | 5 | 539 |
| q_type | q_judge | 3 | 102 |
| q_type | q_judge | 7 | 3 |
| q_type | q_judge | 0 | 3 |
| q_type | q_judge | 4 | 10 |
| q_type | q_judge | 6 | 4 |
| q_type | q_commonsense | 3 | 1096 |
| q_type | q_commonsense | 2 | 2 |
| q_type | q_commonsense | 0 | 1 |
| q_type | q_commonsense | 6 | 1 |
| q_type | q_count | 4 | 2598 |
| q_type | q_count | 6 | 3 |
| q_type | q_count | 0 | 56 |
| q_type | q_count | 5 | 1 |
| q_type | q_action | 5 | 1282 |
| q_type | q_action | 2 | 47 |
| q_type | q_action | 0 | 40 |
| q_type | q_action | 6 | 2 |
| q_type | q_action | 3 | 2 |
| q_type | q_color | 6 | 2192 |
| q_type | q_type | 7 | 1089 |
| q_subcategory | q_recognition | 0 | 4637 |
| q_subcategory | q_recognition | 1 | 31 |
| q_subcategory | q_recognition | 6 | 211 |
| q_subcategory | q_recognition | 7 | 108 |
| q_subcategory | q_recognition | 5 | 260 |
| q_subcategory | q_recognition | 8 | 323 |
| q_subcategory | q_recognition | 4 | 34 |
| q_subcategory | q_recognition | 3 | 24 |
| q_subcategory | q_location | 1 | 610 |
| q_subcategory | q_location | 0 | 1 |
| q_subcategory | q_judge | 2 | 6520 |
| q_subcategory | q_judge | 5 | 517 |
| q_subcategory | q_judge | 3 | 39 |
| q_subcategory | q_judge | 8 | 95 |
| q_subcategory | q_judge | 7 | 5 |
| q_subcategory | q_judge | 0 | 2 |
| q_subcategory | q_judge | 4 | 9 |
| q_subcategory | q_judge | 6 | 6 |
| q_subcategory | q_judge | 1 | 1 |
| q_subcategory | q_commonsense | 3 | 1054 |
| q_subcategory | q_commonsense | 8 | 38 |
| q_subcategory | q_commonsense | 6 | 2 |
| q_subcategory | q_commonsense | 2 | 4 |
| q_subcategory | q_commonsense | 5 | 2 |
| q_subcategory | q_count | 4 | 2600 |
| q_subcategory | q_count | 6 | 3 |
| q_subcategory | q_count | 0 | 51 |
| q_subcategory | q_count | 5 | 1 |
| q_subcategory | q_count | 8 | 3 |
| q_subcategory | q_action | 5 | 1280 |
| q_subcategory | q_action | 2 | 52 |
| q_subcategory | q_action | 0 | 36 |
| q_subcategory | q_action | 8 | 3 |
| q_subcategory | q_action | 6 | 2 |
| q_subcategory | q_color | 6 | 2192 |
| q_subcategory | q_type | 7 | 1089 |
| q_subcategory | q_subcategory | 1 | 162 |
| q_subcategory | q_subcategory | 8 | 822 |
| q_subcategory | q_subcategory | 0 | 150 |
| q_subcategory | q_subcategory | 3 | 203 |
| q_subcategory | q_subcategory | 7 | 41 |
| q_subcategory | q_subcategory | 6 | 10 |
| q_subcategory | q_subcategory | 4 | 8 |
| q_subcategory | q_subcategory | 2 | 8 |
| q_subcategory | q_subcategory | 5 | 12 |
| q_causal | q_recognition | 0 | 4647 |
| q_causal | q_recognition | 1 | 31 |
| q_causal | q_recognition | 6 | 218 |
| q_causal | q_recognition | 7 | 112 |
| q_causal | q_recognition | 5 | 239 |
| q_causal | q_recognition | 9 | 9 |
| q_causal | q_recognition | 8 | 316 |
| q_causal | q_recognition | 4 | 36 |
| q_causal | q_recognition | 3 | 20 |
| q_causal | q_location | 1 | 610 |
| q_causal | q_location | 0 | 1 |
| q_causal | q_judge | 2 | 6531 |
| q_causal | q_judge | 5 | 506 |
| q_causal | q_judge | 3 | 43 |
| q_causal | q_judge | 8 | 89 |
| q_causal | q_judge | 7 | 5 |
| q_causal | q_judge | 0 | 3 |
| q_causal | q_judge | 4 | 8 |
| q_causal | q_judge | 6 | 6 |
| q_causal | q_judge | 9 | 1 |
| q_causal | q_judge | 1 | 2 |
| q_causal | q_commonsense | 3 | 1068 |
| q_causal | q_commonsense | 8 | 26 |
| q_causal | q_commonsense | 6 | 2 |
| q_causal | q_commonsense | 2 | 3 |
| q_causal | q_commonsense | 5 | 1 |
| q_causal | q_count | 4 | 2600 |
| q_causal | q_count | 6 | 4 |
| q_causal | q_count | 0 | 53 |
| q_causal | q_count | 5 | 1 |
| q_causal | q_action | 5 | 1268 |
| q_causal | q_action | 2 | 57 |
| q_causal | q_action | 0 | 42 |
| q_causal | q_action | 8 | 4 |
| q_causal | q_action | 6 | 2 |
| q_causal | q_color | 6 | 2192 |
| q_causal | q_type | 7 | 1089 |
| q_causal | q_subcategory | 1 | 177 |
| q_causal | q_subcategory | 8 | 783 |
| q_causal | q_subcategory | 0 | 158 |
| q_causal | q_subcategory | 3 | 220 |
| q_causal | q_subcategory | 7 | 41 |
| q_causal | q_subcategory | 6 | 11 |
| q_causal | q_subcategory | 4 | 9 |
| q_causal | q_subcategory | 2 | 7 |
| q_causal | q_subcategory | 5 | 9 |
| q_causal | q_subcategory | 9 | 1 |
| q_causal | q_causal | 9 | 199 |
| q_causal | q_causal | 7 | 1 |

### A-MEM-NQA-STD (memory)

#### native / prefix 12

| Run | Subset | AP | Forget (max) | BWT (diagonal) |
| --- | --- | --- | --- | --- |
| native / prefix 12 | all | 19.3683283 | 0.5482435897 | -0.3275021637 |

##### all

| Stage / evaluated task | CW | TN | TC | DL | DB | DC | DO | CH |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CW | 10.78188658 | — | — | — | — | — | — | — |
| TN | 10.58721176 | 6.72128679 | — | — | — | — | — | — |
| TC | 10.65304881 | 6.72720118 | 11.48429178 | — | — | — | — | — |
| DL | 10.57753842 | 6.686591969 | 10.57269623 | 8.03178749 | — | — | — | — |
| DB | 10.58696811 | 6.614932058 | 9.701398278 | 8.097425305 | 42.27330216 | — | — | — |
| DC | 10.60522805 | 6.625107998 | 9.786066539 | 8.277069582 | 42.72499805 | 59.13980315 | — | — |
| DO | 10.56869395 | 6.645518487 | 9.048562764 | 8.277069582 | 43.33670205 | 59.37039676 | 9.960767284 | — |
| CH | 10.67408014 | 6.490731375 | 8.252871767 | 8.248686241 | 43.09172088 | 59.29496409 | 10.04755559 | 8.846016295 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| CW | -0.1078064451 |
| TN | -0.2305554146 |
| TC | -3.231420015 |
| DL | 0.2168987511 |
| DB | 0.8184187235 |
| DC | 0.1551609447 |
| DO | 0.08678830878 |

| Stage | Question-weighted routing accuracy |
| --- | --- |
| CW | 1 |
| TN | 0.9786559594 |
| TC | 0.8692555537 |
| DL | 0.8650258661 |
| DB | 0.8661623509 |
| DC | 0.8769167012 |
| DO | 0.8403488813 |
| CH | 0.8245459549 |

| Stage | Evaluated task | Expert | Question count |
| --- | --- | --- | --- |
| CW | CW | 0 | 3333 |
| TN | CW | 0 | 3250 |
| TN | CW | 1 | 83 |
| TN | TN | 1 | 1381 |
| TN | TN | 0 | 18 |
| TC | CW | 0 | 3249 |
| TC | CW | 1 | 24 |
| TC | CW | 2 | 60 |
| TC | TN | 1 | 1115 |
| TC | TN | 2 | 248 |
| TC | TN | 0 | 36 |
| TC | TC | 2 | 762 |
| TC | TC | 1 | 272 |
| TC | TC | 0 | 131 |
| DL | CW | 0 | 3245 |
| DL | CW | 1 | 20 |
| DL | CW | 2 | 50 |
| DL | CW | 3 | 18 |
| DL | TN | 1 | 1134 |
| DL | TN | 2 | 233 |
| DL | TN | 0 | 30 |
| DL | TN | 3 | 2 |
| DL | TC | 2 | 660 |
| DL | TC | 1 | 284 |
| DL | TC | 3 | 133 |
| DL | TC | 0 | 88 |
| DL | DL | 3 | 479 |
| DL | DL | 2 | 1 |
| DL | DL | 0 | 2 |
| DB | CW | 0 | 3249 |
| DB | CW | 1 | 22 |
| DB | CW | 2 | 38 |
| DB | CW | 3 | 20 |
| DB | CW | 4 | 4 |
| DB | TN | 1 | 1152 |
| DB | TN | 2 | 212 |
| DB | TN | 4 | 12 |
| DB | TN | 0 | 22 |
| DB | TN | 3 | 1 |
| DB | TC | 2 | 629 |
| DB | TC | 3 | 126 |
| DB | TC | 1 | 293 |
| DB | TC | 4 | 54 |
| DB | TC | 0 | 63 |
| DB | DL | 3 | 477 |
| DB | DL | 2 | 1 |
| DB | DL | 4 | 3 |
| DB | DL | 0 | 1 |
| DB | DB | 4 | 447 |
| DB | DB | 3 | 21 |
| DB | DB | 2 | 12 |
| DB | DB | 1 | 3 |
| DB | DB | 0 | 12 |
| DC | CW | 0 | 3267 |
| DC | CW | 1 | 21 |
| DC | CW | 2 | 33 |
| DC | CW | 3 | 8 |
| DC | CW | 5 | 2 |
| DC | CW | 4 | 2 |
| DC | TN | 1 | 1168 |
| DC | TN | 2 | 199 |
| DC | TN | 0 | 19 |
| DC | TN | 4 | 9 |
| DC | TN | 3 | 2 |
| DC | TN | 5 | 2 |
| DC | TC | 2 | 629 |
| DC | TC | 5 | 27 |
| DC | TC | 1 | 316 |
| DC | TC | 3 | 90 |
| DC | TC | 4 | 38 |
| DC | TC | 0 | 65 |
| DC | DL | 3 | 476 |
| DC | DL | 5 | 1 |
| DC | DL | 2 | 1 |
| DC | DL | 4 | 3 |
| DC | DL | 0 | 1 |
| DC | DB | 4 | 452 |
| DC | DB | 1 | 3 |
| DC | DB | 0 | 12 |
| DC | DB | 3 | 17 |
| DC | DB | 2 | 10 |
| DC | DB | 5 | 1 |
| DC | DC | 5 | 356 |
| DC | DC | 2 | 4 |
| DC | DC | 1 | 5 |
| DO | CW | 0 | 3272 |
| DO | CW | 6 | 11 |
| DO | CW | 2 | 30 |
| DO | CW | 1 | 17 |
| DO | CW | 3 | 3 |
| DO | TN | 1 | 1141 |
| DO | TN | 2 | 216 |
| DO | TN | 6 | 10 |
| DO | TN | 0 | 23 |
| DO | TN | 4 | 7 |
| DO | TN | 5 | 1 |
| DO | TN | 3 | 1 |
| DO | TC | 2 | 576 |
| DO | TC | 6 | 201 |
| DO | TC | 1 | 256 |
| DO | TC | 3 | 40 |
| DO | TC | 0 | 58 |
| DO | TC | 4 | 27 |
| DO | TC | 5 | 7 |
| DO | DL | 3 | 474 |
| DO | DL | 5 | 1 |
| DO | DL | 2 | 1 |
| DO | DL | 4 | 3 |
| DO | DL | 6 | 2 |
| DO | DL | 0 | 1 |
| DO | DB | 4 | 456 |
| DO | DB | 0 | 12 |
| DO | DB | 3 | 12 |
| DO | DB | 2 | 9 |
| DO | DB | 6 | 3 |
| DO | DB | 5 | 2 |
| DO | DB | 1 | 1 |
| DO | DC | 5 | 357 |
| DO | DC | 2 | 4 |
| DO | DC | 1 | 4 |
| DO | DO | 3 | 77 |
| DO | DO | 2 | 96 |
| DO | DO | 6 | 372 |
| DO | DO | 1 | 37 |
| DO | DO | 4 | 35 |
| DO | DO | 0 | 31 |
| DO | DO | 5 | 24 |
| CH | CW | 0 | 3283 |
| CH | CW | 6 | 8 |
| CH | CW | 1 | 17 |
| CH | CW | 2 | 16 |
| CH | CW | 7 | 6 |
| CH | CW | 3 | 3 |
| CH | TN | 1 | 1173 |
| CH | TN | 2 | 170 |
| CH | TN | 7 | 22 |
| CH | TN | 0 | 19 |
| CH | TN | 6 | 7 |
| CH | TN | 4 | 7 |
| CH | TN | 3 | 1 |
| CH | TC | 2 | 531 |
| CH | TC | 6 | 158 |
| CH | TC | 1 | 200 |
| CH | TC | 7 | 172 |
| CH | TC | 3 | 42 |
| CH | TC | 0 | 46 |
| CH | TC | 5 | 6 |
| CH | TC | 4 | 10 |
| CH | DL | 3 | 476 |
| CH | DL | 5 | 1 |
| CH | DL | 2 | 1 |
| CH | DL | 7 | 2 |
| CH | DL | 4 | 1 |
| CH | DL | 0 | 1 |
| CH | DB | 4 | 461 |
| CH | DB | 0 | 10 |
| CH | DB | 3 | 11 |
| CH | DB | 7 | 1 |
| CH | DB | 2 | 6 |
| CH | DB | 6 | 3 |
| CH | DB | 5 | 2 |
| CH | DB | 1 | 1 |
| CH | DC | 5 | 360 |
| CH | DC | 2 | 2 |
| CH | DC | 7 | 2 |
| CH | DC | 1 | 1 |
| CH | DO | 3 | 72 |
| CH | DO | 2 | 76 |
| CH | DO | 6 | 354 |
| CH | DO | 1 | 18 |
| CH | DO | 7 | 86 |
| CH | DO | 0 | 24 |
| CH | DO | 5 | 23 |
| CH | DO | 4 | 19 |
| CH | CH | 7 | 853 |
| CH | CH | 2 | 46 |
| CH | CH | 4 | 20 |
| CH | CH | 3 | 27 |
| CH | CH | 1 | 27 |
| CH | CH | 6 | 76 |
| CH | CH | 0 | 116 |
| CH | CH | 5 | 9 |

#### native / prefix 25

| Run | Subset | AP | Forget (max) | BWT (diagonal) |
| --- | --- | --- | --- | --- |
| native / prefix 25 | all | 19.78519077 | 0.6090449244 | -0.5576037463 |

##### all

| Stage / evaluated task | CW | TN | TC | DL | DB | DC | DO | CH |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CW | 10.78188658 | — | — | — | — | — | — | — |
| TN | 10.64477448 | 6.732701982 | — | — | — | — | — | — |
| TC | 10.70669424 | 6.926806986 | 12.18615069 | — | — | — | — | — |
| DL | 10.69407298 | 6.799194233 | 10.75315848 | 8.04270597 | — | — | — | — |
| DB | 10.69276727 | 6.851025826 | 10.25191134 | 8.037667398 | 45.58323974 | — | — | — |
| DC | 10.69218741 | 6.822409543 | 10.33041272 | 8.188059502 | 45.44503624 | 59.40750827 | — | — |
| DO | 10.6436061 | 6.764147974 | 9.674735351 | 8.208689213 | 45.35024588 | 59.40750827 | 10.18343981 | — |
| CH | 10.66179152 | 6.580702378 | 8.179263371 | 8.224104858 | 45.52533006 | 59.33163499 | 10.51157963 | 9.267119378 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| CW | -0.1200950631 |
| TN | -0.1519996044 |
| TC | -4.006887318 |
| DL | 0.1813988873 |
| DB | -0.05790967814 |
| DC | -0.07587327168 |
| DO | 0.3281398233 |

| Stage | Question-weighted routing accuracy |
| --- | --- |
| CW | 1 |
| TN | 0.9875316991 |
| TC | 0.9201288791 |
| DL | 0.9031196112 |
| DB | 0.9105324411 |
| DC | 0.9142146705 |
| DO | 0.886107951 |
| CH | 0.8675839296 |

| Stage | Evaluated task | Expert | Question count |
| --- | --- | --- | --- |
| CW | CW | 0 | 3333 |
| TN | CW | 0 | 3290 |
| TN | CW | 1 | 43 |
| TN | TN | 1 | 1383 |
| TN | TN | 0 | 16 |
| TC | CW | 0 | 3286 |
| TC | CW | 2 | 32 |
| TC | CW | 1 | 15 |
| TC | TN | 1 | 1283 |
| TC | TN | 2 | 94 |
| TC | TN | 0 | 22 |
| TC | TC | 2 | 857 |
| TC | TC | 1 | 273 |
| TC | TC | 0 | 35 |
| DL | CW | 0 | 3285 |
| DL | CW | 2 | 25 |
| DL | CW | 3 | 9 |
| DL | CW | 1 | 14 |
| DL | TN | 1 | 1276 |
| DL | TN | 2 | 101 |
| DL | TN | 0 | 18 |
| DL | TN | 3 | 4 |
| DL | TC | 2 | 721 |
| DL | TC | 1 | 278 |
| DL | TC | 3 | 139 |
| DL | TC | 0 | 27 |
| DL | DL | 3 | 479 |
| DL | DL | 1 | 1 |
| DL | DL | 2 | 2 |
| DB | CW | 0 | 3290 |
| DB | CW | 2 | 24 |
| DB | CW | 1 | 15 |
| DB | CW | 3 | 3 |
| DB | CW | 4 | 1 |
| DB | TN | 1 | 1288 |
| DB | TN | 2 | 88 |
| DB | TN | 0 | 14 |
| DB | TN | 3 | 4 |
| DB | TN | 4 | 5 |
| DB | TC | 2 | 718 |
| DB | TC | 1 | 278 |
| DB | TC | 3 | 107 |
| DB | TC | 4 | 44 |
| DB | TC | 0 | 18 |
| DB | DL | 3 | 480 |
| DB | DL | 1 | 1 |
| DB | DL | 2 | 1 |
| DB | DB | 4 | 483 |
| DB | DB | 0 | 5 |
| DB | DB | 2 | 5 |
| DB | DB | 3 | 1 |
| DB | DB | 1 | 1 |
| DC | CW | 0 | 3293 |
| DC | CW | 2 | 23 |
| DC | CW | 1 | 13 |
| DC | CW | 3 | 3 |
| DC | CW | 4 | 1 |
| DC | TN | 1 | 1312 |
| DC | TN | 2 | 64 |
| DC | TN | 0 | 14 |
| DC | TN | 3 | 4 |
| DC | TN | 4 | 5 |
| DC | TC | 2 | 687 |
| DC | TC | 1 | 323 |
| DC | TC | 3 | 85 |
| DC | TC | 0 | 16 |
| DC | TC | 4 | 41 |
| DC | TC | 5 | 13 |
| DC | DL | 3 | 479 |
| DC | DL | 5 | 1 |
| DC | DL | 2 | 2 |
| DC | DB | 4 | 485 |
| DC | DB | 0 | 6 |
| DC | DB | 3 | 1 |
| DC | DB | 2 | 2 |
| DC | DB | 1 | 1 |
| DC | DC | 5 | 362 |
| DC | DC | 2 | 1 |
| DC | DC | 1 | 2 |
| DO | CW | 0 | 3296 |
| DO | CW | 6 | 10 |
| DO | CW | 1 | 13 |
| DO | CW | 2 | 14 |
| DO | TN | 1 | 1326 |
| DO | TN | 2 | 47 |
| DO | TN | 6 | 7 |
| DO | TN | 0 | 13 |
| DO | TN | 4 | 5 |
| DO | TN | 3 | 1 |
| DO | TC | 2 | 594 |
| DO | TC | 6 | 193 |
| DO | TC | 1 | 302 |
| DO | TC | 0 | 14 |
| DO | TC | 3 | 31 |
| DO | TC | 4 | 27 |
| DO | TC | 5 | 4 |
| DO | DL | 3 | 481 |
| DO | DL | 5 | 1 |
| DO | DB | 4 | 485 |
| DO | DB | 0 | 6 |
| DO | DB | 6 | 2 |
| DO | DB | 2 | 1 |
| DO | DB | 1 | 1 |
| DO | DC | 5 | 362 |
| DO | DC | 2 | 1 |
| DO | DC | 1 | 2 |
| DO | DO | 4 | 25 |
| DO | DO | 3 | 28 |
| DO | DO | 2 | 100 |
| DO | DO | 6 | 466 |
| DO | DO | 0 | 14 |
| DO | DO | 5 | 25 |
| DO | DO | 1 | 14 |
| CH | CW | 0 | 3297 |
| CH | CW | 6 | 6 |
| CH | CW | 1 | 11 |
| CH | CW | 2 | 14 |
| CH | CW | 7 | 5 |
| CH | TN | 1 | 1306 |
| CH | TN | 2 | 41 |
| CH | TN | 7 | 30 |
| CH | TN | 0 | 11 |
| CH | TN | 3 | 3 |
| CH | TN | 6 | 4 |
| CH | TN | 4 | 4 |
| CH | TC | 2 | 512 |
| CH | TC | 6 | 153 |
| CH | TC | 1 | 257 |
| CH | TC | 7 | 197 |
| CH | TC | 0 | 9 |
| CH | TC | 3 | 25 |
| CH | TC | 4 | 10 |
| CH | TC | 5 | 2 |
| CH | DL | 3 | 480 |
| CH | DL | 5 | 1 |
| CH | DL | 7 | 1 |
| CH | DB | 4 | 486 |
| CH | DB | 0 | 5 |
| CH | DB | 6 | 2 |
| CH | DB | 2 | 1 |
| CH | DB | 1 | 1 |
| CH | DC | 5 | 361 |
| CH | DC | 2 | 1 |
| CH | DC | 7 | 2 |
| CH | DC | 1 | 1 |
| CH | DO | 4 | 22 |
| CH | DO | 2 | 60 |
| CH | DO | 7 | 107 |
| CH | DO | 6 | 421 |
| CH | DO | 3 | 22 |
| CH | DO | 0 | 8 |
| CH | DO | 5 | 21 |
| CH | DO | 1 | 11 |
| CH | CH | 7 | 1019 |
| CH | CH | 2 | 40 |
| CH | CH | 3 | 10 |
| CH | CH | 6 | 55 |
| CH | CH | 0 | 34 |
| CH | CH | 1 | 13 |
| CH | CH | 4 | 2 |
| CH | CH | 5 | 1 |

#### native / prefix 37

| Run | Subset | AP | Forget (max) | BWT (diagonal) |
| --- | --- | --- | --- | --- |
| native / prefix 37 | all | 19.88417785 | 0.5962020188 | -0.5236288667 |

##### all

| Stage / evaluated task | CW | TN | TC | DL | DB | DC | DO | CH |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CW | 10.78188658 | — | — | — | — | — | — | — |
| TN | 10.65365271 | 6.754016581 | — | — | — | — | — | — |
| TC | 10.72659327 | 6.824336238 | 12.98624909 | — | — | — | — | — |
| DL | 10.68200432 | 6.742488064 | 12.34192316 | 8.035492291 | — | — | — | — |
| DB | 10.68006792 | 6.774406652 | 12.24259798 | 7.997134347 | 45.8628472 | — | — | — |
| DC | 10.68173997 | 6.787312037 | 11.97447433 | 8.176778625 | 45.90275988 | 59.34304412 | — | — |
| DO | 10.65975225 | 6.689354794 | 10.65576055 | 8.170331269 | 46.13924892 | 59.36304847 | 9.829031534 | — |
| CH | 10.67146723 | 6.627003589 | 8.609589292 | 8.208689213 | 46.13924892 | 59.4077321 | 10.26343499 | 9.14625749 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| CW | -0.1104193499 |
| TN | -0.1270129915 |
| TC | -4.376659803 |
| DL | 0.173196922 |
| DB | 0.2764017253 |
| DC | 0.06468797565 |
| DO | 0.4344034542 |

| Stage | Question-weighted routing accuracy |
| --- | --- |
| CW | 1 |
| TN | 0.9866863905 |
| TC | 0.9465830083 |
| DL | 0.934942781 |
| DB | 0.9368635438 |
| DC | 0.9390799834 |
| DO | 0.9022879535 |
| CH | 0.8877270226 |

| Stage | Evaluated task | Expert | Question count |
| --- | --- | --- | --- |
| CW | CW | 0 | 3333 |
| TN | CW | 0 | 3284 |
| TN | CW | 1 | 49 |
| TN | TN | 1 | 1385 |
| TN | TN | 0 | 14 |
| TC | CW | 0 | 3294 |
| TC | CW | 2 | 22 |
| TC | CW | 1 | 17 |
| TC | TN | 1 | 1308 |
| TC | TN | 2 | 77 |
| TC | TN | 0 | 14 |
| TC | TC | 2 | 980 |
| TC | TC | 1 | 164 |
| TC | TC | 0 | 21 |
| DL | CW | 0 | 3295 |
| DL | CW | 2 | 18 |
| DL | CW | 3 | 3 |
| DL | CW | 1 | 17 |
| DL | TN | 1 | 1309 |
| DL | TN | 2 | 74 |
| DL | TN | 0 | 13 |
| DL | TN | 3 | 3 |
| DL | TC | 2 | 879 |
| DL | TC | 1 | 185 |
| DL | TC | 3 | 82 |
| DL | TC | 0 | 19 |
| DL | DL | 3 | 481 |
| DL | DL | 2 | 1 |
| DB | CW | 0 | 3296 |
| DB | CW | 2 | 19 |
| DB | CW | 3 | 2 |
| DB | CW | 1 | 16 |
| DB | TN | 1 | 1319 |
| DB | TN | 2 | 60 |
| DB | TN | 0 | 11 |
| DB | TN | 3 | 3 |
| DB | TN | 4 | 6 |
| DB | TC | 2 | 856 |
| DB | TC | 1 | 209 |
| DB | TC | 3 | 73 |
| DB | TC | 0 | 13 |
| DB | TC | 4 | 14 |
| DB | DL | 3 | 480 |
| DB | DL | 2 | 2 |
| DB | DB | 4 | 489 |
| DB | DB | 0 | 3 |
| DB | DB | 2 | 3 |
| DC | CW | 0 | 3296 |
| DC | CW | 2 | 17 |
| DC | CW | 1 | 17 |
| DC | CW | 3 | 2 |
| DC | CW | 5 | 1 |
| DC | TN | 1 | 1329 |
| DC | TN | 2 | 51 |
| DC | TN | 0 | 11 |
| DC | TN | 3 | 3 |
| DC | TN | 4 | 5 |
| DC | TC | 2 | 840 |
| DC | TC | 1 | 232 |
| DC | TC | 3 | 63 |
| DC | TC | 0 | 10 |
| DC | TC | 4 | 13 |
| DC | TC | 5 | 7 |
| DC | DL | 3 | 479 |
| DC | DL | 5 | 1 |
| DC | DL | 2 | 2 |
| DC | DB | 4 | 491 |
| DC | DB | 0 | 2 |
| DC | DB | 2 | 2 |
| DC | DC | 5 | 363 |
| DC | DC | 2 | 1 |
| DC | DC | 1 | 1 |
| DO | CW | 0 | 3297 |
| DO | CW | 6 | 10 |
| DO | CW | 1 | 16 |
| DO | CW | 2 | 10 |
| DO | TN | 1 | 1339 |
| DO | TN | 2 | 38 |
| DO | TN | 6 | 5 |
| DO | TN | 0 | 11 |
| DO | TN | 4 | 5 |
| DO | TN | 3 | 1 |
| DO | TC | 2 | 690 |
| DO | TC | 6 | 182 |
| DO | TC | 1 | 244 |
| DO | TC | 3 | 25 |
| DO | TC | 0 | 11 |
| DO | TC | 5 | 3 |
| DO | TC | 4 | 10 |
| DO | DL | 3 | 480 |
| DO | DL | 5 | 1 |
| DO | DL | 2 | 1 |
| DO | DB | 4 | 493 |
| DO | DB | 2 | 1 |
| DO | DB | 0 | 1 |
| DO | DC | 5 | 364 |
| DO | DC | 2 | 1 |
| DO | DO | 6 | 475 |
| DO | DO | 2 | 88 |
| DO | DO | 3 | 31 |
| DO | DO | 4 | 28 |
| DO | DO | 1 | 16 |
| DO | DO | 0 | 13 |
| DO | DO | 5 | 21 |
| CH | CW | 0 | 3299 |
| CH | CW | 6 | 7 |
| CH | CW | 1 | 14 |
| CH | CW | 7 | 4 |
| CH | CW | 2 | 8 |
| CH | CW | 3 | 1 |
| CH | TN | 1 | 1326 |
| CH | TN | 2 | 31 |
| CH | TN | 7 | 19 |
| CH | TN | 0 | 11 |
| CH | TN | 3 | 3 |
| CH | TN | 6 | 4 |
| CH | TN | 4 | 5 |
| CH | TC | 2 | 609 |
| CH | TC | 6 | 140 |
| CH | TC | 1 | 235 |
| CH | TC | 7 | 150 |
| CH | TC | 3 | 21 |
| CH | TC | 4 | 6 |
| CH | TC | 0 | 3 |
| CH | TC | 5 | 1 |
| CH | DL | 3 | 481 |
| CH | DL | 5 | 1 |
| CH | DB | 4 | 493 |
| CH | DB | 2 | 1 |
| CH | DB | 0 | 1 |
| CH | DC | 5 | 362 |
| CH | DC | 2 | 1 |
| CH | DC | 7 | 2 |
| CH | DO | 6 | 419 |
| CH | DO | 2 | 45 |
| CH | DO | 7 | 127 |
| CH | DO | 3 | 24 |
| CH | DO | 4 | 21 |
| CH | DO | 5 | 21 |
| CH | DO | 1 | 11 |
| CH | DO | 0 | 4 |
| CH | CH | 7 | 1076 |
| CH | CH | 2 | 35 |
| CH | CH | 3 | 6 |
| CH | CH | 6 | 27 |
| CH | CH | 0 | 22 |
| CH | CH | 1 | 7 |
| CH | CH | 5 | 1 |

#### native / prefix 50

| Run | Subset | AP | Forget (max) | BWT (diagonal) |
| --- | --- | --- | --- | --- |
| native / prefix 50 | all | 19.90475572 | 0.5985392439 | -0.5244297513 |

##### all

| Stage / evaluated task | CW | TN | TC | DL | DB | DC | DO | CH |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CW | 10.78188658 | — | — | — | — | — | — | — |
| TN | 10.65843382 | 6.725484796 | — | — | — | — | — | — |
| TC | 10.70279442 | 6.869110861 | 12.91619057 | — | — | — | — | — |
| DL | 10.68508558 | 6.700455928 | 12.64791638 | 8.035492291 | — | — | — | — |
| DB | 10.69068046 | 6.72727504 | 12.57879396 | 8.035492291 | 45.93730546 | — | — | — |
| DC | 10.69045666 | 6.749216526 | 12.42349712 | 8.176778625 | 46.13924892 | 59.31573242 | — | — |
| DO | 10.67002056 | 6.668597734 | 10.68318599 | 8.208689213 | 46.13924892 | 59.31573242 | 10.0777515 | — |
| CH | 10.67095367 | 6.600776883 | 9.386683315 | 8.208689213 | 46.13924892 | 59.31573242 | 9.79675094 | 9.119210424 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| CW | -0.1109329104 |
| TN | -0.1247079136 |
| TC | -3.529507259 |
| DL | 0.173196922 |
| DB | 0.2019434612 |
| DC | 0 |
| DO | -0.2810005596 |

| Stage | Question-weighted routing accuracy |
| --- | --- |
| CW | 1 |
| TN | 0.9866863905 |
| TC | 0.9548923181 |
| DL | 0.9479542248 |
| DB | 0.9487925516 |
| DC | 0.9516507805 |
| DO | 0.9166982682 |
| CH | 0.8993946065 |

| Stage | Evaluated task | Expert | Question count |
| --- | --- | --- | --- |
| CW | CW | 0 | 3333 |
| TN | CW | 0 | 3283 |
| TN | CW | 1 | 50 |
| TN | TN | 1 | 1386 |
| TN | TN | 0 | 13 |
| TC | CW | 0 | 3292 |
| TC | CW | 2 | 20 |
| TC | CW | 1 | 21 |
| TC | TN | 1 | 1342 |
| TC | TN | 2 | 44 |
| TC | TN | 0 | 13 |
| TC | TC | 2 | 997 |
| TC | TC | 1 | 157 |
| TC | TC | 0 | 11 |
| DL | CW | 0 | 3294 |
| DL | CW | 2 | 19 |
| DL | CW | 1 | 19 |
| DL | CW | 3 | 1 |
| DL | TN | 1 | 1342 |
| DL | TN | 2 | 43 |
| DL | TN | 0 | 12 |
| DL | TN | 3 | 2 |
| DL | TC | 2 | 930 |
| DL | TC | 1 | 182 |
| DL | TC | 3 | 43 |
| DL | TC | 0 | 10 |
| DL | DL | 3 | 481 |
| DL | DL | 2 | 1 |
| DB | CW | 0 | 3295 |
| DB | CW | 2 | 18 |
| DB | CW | 1 | 19 |
| DB | CW | 3 | 1 |
| DB | TN | 1 | 1351 |
| DB | TN | 2 | 32 |
| DB | TN | 0 | 11 |
| DB | TN | 4 | 4 |
| DB | TN | 3 | 1 |
| DB | TC | 2 | 903 |
| DB | TC | 1 | 202 |
| DB | TC | 3 | 36 |
| DB | TC | 4 | 17 |
| DB | TC | 0 | 7 |
| DB | DL | 3 | 481 |
| DB | DL | 2 | 1 |
| DB | DB | 4 | 492 |
| DB | DB | 2 | 2 |
| DB | DB | 0 | 1 |
| DC | CW | 0 | 3297 |
| DC | CW | 2 | 16 |
| DC | CW | 1 | 18 |
| DC | CW | 3 | 1 |
| DC | CW | 5 | 1 |
| DC | TN | 1 | 1356 |
| DC | TN | 2 | 27 |
| DC | TN | 0 | 11 |
| DC | TN | 4 | 4 |
| DC | TN | 3 | 1 |
| DC | TC | 2 | 899 |
| DC | TC | 1 | 211 |
| DC | TC | 3 | 32 |
| DC | TC | 4 | 12 |
| DC | TC | 0 | 9 |
| DC | TC | 5 | 2 |
| DC | DL | 3 | 479 |
| DC | DL | 5 | 1 |
| DC | DL | 2 | 2 |
| DC | DB | 4 | 493 |
| DC | DB | 2 | 1 |
| DC | DB | 0 | 1 |
| DC | DC | 5 | 365 |
| DO | CW | 0 | 3296 |
| DO | CW | 6 | 9 |
| DO | CW | 1 | 17 |
| DO | CW | 2 | 11 |
| DO | TN | 1 | 1360 |
| DO | TN | 2 | 20 |
| DO | TN | 0 | 11 |
| DO | TN | 6 | 4 |
| DO | TN | 4 | 4 |
| DO | TC | 2 | 767 |
| DO | TC | 6 | 148 |
| DO | TC | 1 | 215 |
| DO | TC | 3 | 20 |
| DO | TC | 5 | 2 |
| DO | TC | 4 | 8 |
| DO | TC | 0 | 5 |
| DO | DL | 3 | 481 |
| DO | DL | 5 | 1 |
| DO | DB | 4 | 493 |
| DO | DB | 2 | 1 |
| DO | DB | 0 | 1 |
| DO | DC | 5 | 365 |
| DO | DO | 6 | 490 |
| DO | DO | 2 | 107 |
| DO | DO | 3 | 20 |
| DO | DO | 4 | 21 |
| DO | DO | 1 | 13 |
| DO | DO | 0 | 8 |
| DO | DO | 5 | 13 |
| CH | CW | 0 | 3297 |
| CH | CW | 6 | 6 |
| CH | CW | 1 | 17 |
| CH | CW | 2 | 9 |
| CH | CW | 7 | 4 |
| CH | TN | 1 | 1353 |
| CH | TN | 2 | 12 |
| CH | TN | 7 | 14 |
| CH | TN | 0 | 11 |
| CH | TN | 6 | 4 |
| CH | TN | 4 | 4 |
| CH | TN | 3 | 1 |
| CH | TC | 2 | 659 |
| CH | TC | 6 | 105 |
| CH | TC | 1 | 227 |
| CH | TC | 7 | 148 |
| CH | TC | 3 | 16 |
| CH | TC | 4 | 7 |
| CH | TC | 0 | 3 |
| CH | DL | 3 | 481 |
| CH | DL | 5 | 1 |
| CH | DB | 4 | 493 |
| CH | DB | 2 | 1 |
| CH | DB | 0 | 1 |
| CH | DC | 5 | 365 |
| CH | DO | 6 | 428 |
| CH | DO | 2 | 63 |
| CH | DO | 7 | 123 |
| CH | DO | 5 | 13 |
| CH | DO | 3 | 13 |
| CH | DO | 4 | 18 |
| CH | DO | 1 | 10 |
| CH | DO | 0 | 4 |
| CH | CH | 7 | 1095 |
| CH | CH | 2 | 23 |
| CH | CH | 6 | 20 |
| CH | CH | 1 | 16 |
| CH | CH | 0 | 16 |
| CH | CH | 3 | 3 |
| CH | CH | 5 | 1 |

#### native / prefix 62

| Run | Subset | AP | Forget (max) | BWT (diagonal) |
| --- | --- | --- | --- | --- |
| native / prefix 62 | all | 19.96209691 | 0.5415335784 | -0.5091106739 |

##### all

| Stage / evaluated task | CW | TN | TC | DL | DB | DC | DO | CH |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CW | 10.78188658 | — | — | — | — | — | — | — |
| TN | 10.66647097 | 6.727465184 | — | — | — | — | — | — |
| TC | 10.70234871 | 6.676287937 | 12.9004106 | — | — | — | — | — |
| DL | 10.69108313 | 6.655214744 | 12.43421624 | 8.029044936 | — | — | — | — |
| DB | 10.69108313 | 6.701743766 | 12.47883487 | 8.073258139 | 46.13924892 | — | — | — |
| DC | 10.69108313 | 6.697527085 | 12.42698261 | 8.208689213 | 45.96830875 | 59.31573242 | — | — |
| DO | 10.67042323 | 6.636694658 | 10.6519984 | 8.208689213 | 46.13924892 | 59.36304847 | 10.18674422 | — |
| CH | 10.67502664 | 6.627856244 | 9.311642989 | 8.208689213 | 46.13924892 | 59.34997899 | 10.20431514 | 9.180017134 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| CW | -0.1068599391 |
| TN | -0.09960894048 |
| TC | -3.58876761 |
| DL | 0.1796442773 |
| DB | 0 |
| DC | 0.03424657534 |
| DO | 0.01757091974 |

| Stage | Question-weighted routing accuracy |
| --- | --- |
| CW | 1 |
| TN | 0.9909129332 |
| TC | 0.9604883839 |
| DL | 0.959084496 |
| DB | 0.9604306081 |
| DC | 0.9632545932 |
| DO | 0.92782202 |
| CH | 0.9100715465 |

| Stage | Evaluated task | Expert | Question count |
| --- | --- | --- | --- |
| CW | CW | 0 | 3333 |
| TN | CW | 0 | 3302 |
| TN | CW | 1 | 31 |
| TN | TN | 1 | 1387 |
| TN | TN | 0 | 12 |
| TC | CW | 0 | 3300 |
| TC | CW | 2 | 20 |
| TC | CW | 1 | 13 |
| TC | TN | 1 | 1346 |
| TC | TN | 2 | 41 |
| TC | TN | 0 | 12 |
| TC | TC | 2 | 1018 |
| TC | TC | 1 | 138 |
| TC | TC | 0 | 9 |
| DL | CW | 0 | 3303 |
| DL | CW | 2 | 18 |
| DL | CW | 3 | 1 |
| DL | CW | 1 | 11 |
| DL | TN | 1 | 1349 |
| DL | TN | 2 | 37 |
| DL | TN | 0 | 12 |
| DL | TN | 3 | 1 |
| DL | TC | 2 | 984 |
| DL | TC | 1 | 140 |
| DL | TC | 3 | 34 |
| DL | TC | 0 | 7 |
| DL | DL | 3 | 482 |
| DB | CW | 0 | 3303 |
| DB | CW | 2 | 18 |
| DB | CW | 3 | 1 |
| DB | CW | 1 | 11 |
| DB | TN | 1 | 1355 |
| DB | TN | 2 | 26 |
| DB | TN | 0 | 11 |
| DB | TN | 4 | 5 |
| DB | TN | 3 | 2 |
| DB | TC | 2 | 970 |
| DB | TC | 1 | 146 |
| DB | TC | 3 | 29 |
| DB | TC | 4 | 13 |
| DB | TC | 0 | 7 |
| DB | DL | 3 | 481 |
| DB | DL | 4 | 1 |
| DB | DB | 4 | 493 |
| DB | DB | 2 | 1 |
| DB | DB | 0 | 1 |
| DC | CW | 0 | 3303 |
| DC | CW | 2 | 18 |
| DC | CW | 3 | 1 |
| DC | CW | 1 | 11 |
| DC | TN | 1 | 1363 |
| DC | TN | 2 | 21 |
| DC | TN | 0 | 11 |
| DC | TN | 4 | 4 |
| DC | TC | 2 | 969 |
| DC | TC | 1 | 153 |
| DC | TC | 3 | 26 |
| DC | TC | 4 | 10 |
| DC | TC | 0 | 7 |
| DC | DL | 3 | 481 |
| DC | DL | 5 | 1 |
| DC | DB | 4 | 492 |
| DC | DB | 2 | 2 |
| DC | DB | 0 | 1 |
| DC | DC | 5 | 365 |
| DO | CW | 0 | 3303 |
| DO | CW | 6 | 9 |
| DO | CW | 2 | 12 |
| DO | CW | 1 | 9 |
| DO | TN | 1 | 1362 |
| DO | TN | 2 | 18 |
| DO | TN | 0 | 11 |
| DO | TN | 6 | 4 |
| DO | TN | 3 | 1 |
| DO | TN | 4 | 3 |
| DO | TC | 2 | 828 |
| DO | TC | 6 | 143 |
| DO | TC | 1 | 159 |
| DO | TC | 3 | 20 |
| DO | TC | 4 | 9 |
| DO | TC | 0 | 6 |
| DO | DL | 3 | 481 |
| DO | DL | 5 | 1 |
| DO | DB | 4 | 493 |
| DO | DB | 2 | 1 |
| DO | DB | 0 | 1 |
| DO | DC | 5 | 364 |
| DO | DC | 2 | 1 |
| DO | DO | 6 | 509 |
| DO | DO | 2 | 107 |
| DO | DO | 4 | 18 |
| DO | DO | 3 | 14 |
| DO | DO | 5 | 10 |
| DO | DO | 0 | 4 |
| DO | DO | 1 | 10 |
| CH | CW | 0 | 3303 |
| CH | CW | 6 | 6 |
| CH | CW | 1 | 10 |
| CH | CW | 2 | 9 |
| CH | CW | 7 | 4 |
| CH | CW | 3 | 1 |
| CH | TN | 1 | 1361 |
| CH | TN | 2 | 14 |
| CH | TN | 7 | 6 |
| CH | TN | 0 | 11 |
| CH | TN | 6 | 3 |
| CH | TN | 3 | 1 |
| CH | TN | 4 | 3 |
| CH | TC | 2 | 726 |
| CH | TC | 6 | 103 |
| CH | TC | 1 | 168 |
| CH | TC | 7 | 143 |
| CH | TC | 3 | 16 |
| CH | TC | 4 | 7 |
| CH | TC | 0 | 2 |
| CH | DL | 3 | 481 |
| CH | DL | 5 | 1 |
| CH | DB | 4 | 493 |
| CH | DB | 2 | 1 |
| CH | DB | 0 | 1 |
| CH | DC | 5 | 364 |
| CH | DC | 7 | 1 |
| CH | DO | 6 | 436 |
| CH | DO | 2 | 68 |
| CH | DO | 7 | 124 |
| CH | DO | 5 | 9 |
| CH | DO | 3 | 9 |
| CH | DO | 4 | 16 |
| CH | DO | 0 | 3 |
| CH | DO | 1 | 7 |
| CH | CH | 7 | 1104 |
| CH | CH | 2 | 24 |
| CH | CH | 6 | 15 |
| CH | CH | 1 | 14 |
| CH | CH | 0 | 13 |
| CH | CH | 3 | 3 |
| CH | CH | 5 | 1 |

### A-MEM-NQA-G0 (memory)

#### native / prefix 12

| Run | Subset | AP | Forget (max) | BWT (diagonal) |
| --- | --- | --- | --- | --- |
| native / prefix 12 | all | 10.84621766 | 0.4201733796 | -0.2649518603 |
| native / prefix 12 | novel | 9.293368959 | 0.462936797 | -0.3803328628 |
| native / prefix 12 | seen | 11.17428571 | 0.4316666667 | -0.2383333333 |

##### all

| Stage / evaluated task | CW | TN | TC | DL | DB | DC | DO | CH |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CW | 10.23210844 | — | — | — | — | — | — | — |
| TN | 9.857625259 | 6.896547461 | — | — | — | — | — | — |
| TC | 9.931109048 | 7.031240031 | 12.95909993 | — | — | — | — | — |
| DL | 9.858108446 | 7.126672194 | 11.77191799 | 0.7870444302 | — | — | — | — |
| DB | 9.900629848 | 7.103212586 | 11.99058491 | 0.7848444465 | 42.57617475 | — | — | — |
| DC | 9.95013164 | 7.034065066 | 11.83429034 | 0.7867354389 | 43.43260065 | 1.15571922 | — | — |
| DO | 9.929147677 | 7.020669445 | 11.48487716 | 0.7818538182 | 42.70485413 | 1.138143153 | 6.408484414 | — |
| CH | 9.894260426 | 7.013406459 | 10.97036164 | 0.7889354226 | 42.65683883 | 1.144207651 | 6.692505193 | 7.609225628 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| CW | -0.3378480095 |
| TN | 0.116858998 |
| TC | -1.988738292 |
| DL | 0.001890992393 |
| DB | 0.08066407949 |
| DC | -0.0115115692 |
| DO | 0.2840207788 |

##### novel

| Stage / evaluated task | CW | TN | TC | DL | DB | DC | DO | CH |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CW | — | — | — | — | — | — | — | — |
| TN | — | 5.958465003 | — | — | — | — | — | — |
| TC | — | 6.201413192 | 12.76501914 | — | — | — | — | — |
| DL | — | 6.201413192 | 12.31227296 | 0.7459221983 | — | — | — | — |
| DB | — | 6.201413192 | 12.32176801 | 0.7459221983 | 34.69007526 | — | — | — |
| DC | — | 6.20411882 | 12.18933547 | 0.7459221983 | 34.94004505 | 1.037780106 | — | — |
| DO | — | 6.20411882 | 10.47571323 | 0.7459221983 | 34.75427714 | 0.9884704416 | 4.479240314 | — |
| CH | — | 6.20411882 | 10.87890893 | 0.7459221983 | 34.35705768 | 1.04522792 | 4.163269295 | 7.659077874 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| TN | 0.2456538171 |
| TC | -1.886110207 |
| DL | 0 |
| DB | -0.333017582 |
| DC | 0.007447813938 |
| DO | -0.315971019 |

##### seen

| Stage / evaluated task | CW | TN | TC | DL | DB | DC | DO | CH |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CW | — | — | — | — | — | — | — | — |
| TN | — | 6.99 | — | — | — | — | — | — |
| TC | — | 7.11 | 12.98 | — | — | — | — | — |
| DL | — | 7.22 | 11.71 | 0.79 | — | — | — | — |
| DB | — | 7.19 | 11.95 | 0.79 | 43.52 | — | — | — |
| DC | — | 7.12 | 11.8 | 0.79 | 44.45 | 1.17 | — | — |
| DO | — | 7.1 | 11.59 | 0.79 | 43.66 | 1.16 | 6.6 | — |
| CH | — | 7.09 | 10.98 | 0.79 | 43.65 | 1.16 | 6.95 | 7.6 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| TN | 0.1 |
| TC | -2 |
| DL | 0 |
| DB | 0.13 |
| DC | -0.01 |
| DO | 0.35 |

| Stage | Question-weighted routing accuracy |
| --- | --- |
| CW | 1 |
| TN | 0.9380811496 |
| TC | 0.8494149568 |
| DL | 0.8288132936 |
| DB | 0.8376491126 |
| DC | 0.8542616383 |
| DO | 0.819112628 |
| CH | 0.7804072647 |

| Stage | Evaluated task | Expert | Question count |
| --- | --- | --- | --- |
| CW | CW | 0 | 3333 |
| TN | CW | 0 | 3061 |
| TN | CW | 1 | 272 |
| TN | TN | 1 | 1378 |
| TN | TN | 0 | 21 |
| TC | CW | 0 | 3106 |
| TC | CW | 2 | 105 |
| TC | CW | 1 | 122 |
| TC | TN | 1 | 1281 |
| TC | TN | 2 | 84 |
| TC | TN | 0 | 34 |
| TC | TC | 0 | 150 |
| TC | TC | 2 | 622 |
| TC | TC | 1 | 393 |
| DL | CW | 0 | 3079 |
| DL | CW | 2 | 81 |
| DL | CW | 1 | 116 |
| DL | CW | 3 | 57 |
| DL | TN | 1 | 1301 |
| DL | TN | 2 | 63 |
| DL | TN | 0 | 33 |
| DL | TN | 3 | 2 |
| DL | TC | 0 | 130 |
| DL | TC | 3 | 150 |
| DL | TC | 1 | 457 |
| DL | TC | 2 | 428 |
| DL | DL | 3 | 479 |
| DL | DL | 2 | 1 |
| DL | DL | 1 | 2 |
| DB | CW | 0 | 3096 |
| DB | CW | 2 | 70 |
| DB | CW | 1 | 113 |
| DB | CW | 4 | 8 |
| DB | CW | 3 | 46 |
| DB | TN | 1 | 1308 |
| DB | TN | 2 | 59 |
| DB | TN | 0 | 30 |
| DB | TN | 3 | 2 |
| DB | TC | 0 | 121 |
| DB | TC | 3 | 122 |
| DB | TC | 1 | 463 |
| DB | TC | 2 | 441 |
| DB | TC | 4 | 18 |
| DB | DL | 3 | 478 |
| DB | DL | 2 | 1 |
| DB | DL | 1 | 2 |
| DB | DL | 4 | 1 |
| DB | DB | 4 | 435 |
| DB | DB | 0 | 21 |
| DB | DB | 1 | 9 |
| DB | DB | 2 | 14 |
| DB | DB | 3 | 16 |
| DC | CW | 0 | 3166 |
| DC | CW | 2 | 38 |
| DC | CW | 1 | 93 |
| DC | CW | 4 | 6 |
| DC | CW | 3 | 26 |
| DC | CW | 5 | 4 |
| DC | TN | 1 | 1327 |
| DC | TN | 2 | 47 |
| DC | TN | 0 | 23 |
| DC | TN | 4 | 1 |
| DC | TN | 3 | 1 |
| DC | TC | 0 | 114 |
| DC | TC | 3 | 101 |
| DC | TC | 1 | 485 |
| DC | TC | 2 | 416 |
| DC | TC | 5 | 29 |
| DC | TC | 4 | 20 |
| DC | DL | 3 | 477 |
| DC | DL | 5 | 1 |
| DC | DL | 2 | 1 |
| DC | DL | 1 | 2 |
| DC | DL | 4 | 1 |
| DC | DB | 4 | 444 |
| DC | DB | 0 | 24 |
| DC | DB | 1 | 5 |
| DC | DB | 3 | 11 |
| DC | DB | 2 | 8 |
| DC | DB | 5 | 3 |
| DC | DC | 5 | 354 |
| DC | DC | 2 | 1 |
| DC | DC | 1 | 7 |
| DC | DC | 0 | 3 |
| DO | CW | 0 | 3178 |
| DO | CW | 1 | 82 |
| DO | CW | 6 | 21 |
| DO | CW | 2 | 27 |
| DO | CW | 4 | 4 |
| DO | CW | 3 | 17 |
| DO | CW | 5 | 4 |
| DO | TN | 1 | 1337 |
| DO | TN | 6 | 4 |
| DO | TN | 2 | 33 |
| DO | TN | 0 | 23 |
| DO | TN | 4 | 1 |
| DO | TN | 3 | 1 |
| DO | TC | 0 | 112 |
| DO | TC | 3 | 78 |
| DO | TC | 1 | 467 |
| DO | TC | 2 | 347 |
| DO | TC | 6 | 120 |
| DO | TC | 5 | 27 |
| DO | TC | 4 | 14 |
| DO | DL | 3 | 476 |
| DO | DL | 5 | 1 |
| DO | DL | 2 | 1 |
| DO | DL | 1 | 2 |
| DO | DL | 6 | 2 |
| DO | DB | 4 | 435 |
| DO | DB | 3 | 12 |
| DO | DB | 0 | 20 |
| DO | DB | 1 | 8 |
| DO | DB | 2 | 8 |
| DO | DB | 5 | 3 |
| DO | DB | 6 | 9 |
| DO | DC | 5 | 357 |
| DO | DC | 2 | 1 |
| DO | DC | 1 | 4 |
| DO | DC | 0 | 3 |
| DO | DO | 4 | 49 |
| DO | DO | 5 | 36 |
| DO | DO | 0 | 42 |
| DO | DO | 6 | 350 |
| DO | DO | 2 | 63 |
| DO | DO | 3 | 89 |
| DO | DO | 1 | 43 |
| CH | CW | 0 | 3179 |
| CH | CW | 7 | 34 |
| CH | CW | 1 | 77 |
| CH | CW | 6 | 14 |
| CH | CW | 2 | 10 |
| CH | CW | 4 | 4 |
| CH | CW | 3 | 13 |
| CH | CW | 5 | 2 |
| CH | TN | 1 | 1340 |
| CH | TN | 2 | 22 |
| CH | TN | 7 | 14 |
| CH | TN | 0 | 20 |
| CH | TN | 4 | 1 |
| CH | TN | 6 | 1 |
| CH | TN | 3 | 1 |
| CH | TC | 0 | 98 |
| CH | TC | 3 | 80 |
| CH | TC | 1 | 479 |
| CH | TC | 2 | 308 |
| CH | TC | 6 | 98 |
| CH | TC | 5 | 27 |
| CH | TC | 4 | 11 |
| CH | TC | 7 | 64 |
| CH | DL | 3 | 478 |
| CH | DL | 5 | 1 |
| CH | DL | 2 | 1 |
| CH | DL | 1 | 2 |
| CH | DB | 4 | 434 |
| CH | DB | 3 | 11 |
| CH | DB | 0 | 24 |
| CH | DB | 1 | 9 |
| CH | DB | 2 | 5 |
| CH | DB | 5 | 3 |
| CH | DB | 6 | 9 |
| CH | DC | 5 | 356 |
| CH | DC | 2 | 1 |
| CH | DC | 1 | 4 |
| CH | DC | 0 | 3 |
| CH | DC | 7 | 1 |
| CH | DO | 4 | 27 |
| CH | DO | 5 | 39 |
| CH | DO | 0 | 31 |
| CH | DO | 6 | 318 |
| CH | DO | 2 | 34 |
| CH | DO | 3 | 87 |
| CH | DO | 1 | 44 |
| CH | DO | 7 | 92 |
| CH | CH | 1 | 81 |
| CH | CH | 0 | 187 |
| CH | CH | 7 | 677 |
| CH | CH | 6 | 42 |
| CH | CH | 2 | 143 |
| CH | CH | 4 | 14 |
| CH | CH | 3 | 25 |
| CH | CH | 5 | 5 |

#### native / prefix 25

| Run | Subset | AP | Forget (max) | BWT (diagonal) |
| --- | --- | --- | --- | --- |
| native / prefix 25 | all | 11.42846565 | 0.296461757 | -0.1225945457 |
| native / prefix 25 | novel | 9.829335439 | 0.4162044795 | -0.08579143091 |
| native / prefix 25 | seen | 11.81571429 | 0.3233333333 | -0.1366666667 |

##### all

| Stage / evaluated task | CW | TN | TC | DL | DB | DC | DO | CH |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CW | 10.23210844 | — | — | — | — | — | — | — |
| TN | 10.11278101 | 6.878987797 | — | — | — | — | — | — |
| TC | 10.12462187 | 7.133062764 | 12.67932253 | — | — | — | — | — |
| DL | 10.1032283 | 7.148963815 | 11.93136934 | 0.7945866522 | — | — | — | — |
| DB | 10.10999094 | 7.079110927 | 12.08696358 | 0.7945866522 | 45.71452851 | — | — | — |
| DC | 10.1223097 | 7.135832242 | 12.09659555 | 0.7889354226 | 45.94600063 | 1.032138252 | — | — |
| DO | 10.14982195 | 7.046275594 | 11.68496225 | 0.7889354226 | 46.66162297 | 1.032138252 | 6.983365708 | — |
| CH | 10.14515647 | 6.959863294 | 10.85144699 | 0.7889354226 | 46.54780789 | 1.016436416 | 7.147229583 | 7.970849114 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| CW | -0.08695196754 |
| TN | 0.08087549727 |
| TC | -1.827875543 |
| DL | -0.005651229607 |
| DB | 0.8332793819 |
| DC | -0.01570183527 |
| DO | 0.1638638757 |

##### novel

| Stage / evaluated task | CW | TN | TC | DL | DB | DC | DO | CH |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CW | — | — | — | — | — | — | — | — |
| TN | — | 5.958465003 | — | — | — | — | — | — |
| TC | — | 5.971396788 | 12.30529189 | — | — | — | — | — |
| DL | — | 5.970845642 | 11.47489237 | 0.7459221983 | — | — | — | — |
| DB | — | 5.970845642 | 11.3411993 | 0.7459221983 | 36.03395721 | — | — | — |
| DC | — | 5.970845642 | 11.4017573 | 0.7459221983 | 38.00350371 | 0.9884704416 | — | — |
| DO | — | 5.970845642 | 10.42409842 | 0.7459221983 | 38.00350371 | 0.9884704416 | 5.205816738 | — |
| CH | — | 5.958465003 | 9.988824532 | 0.7459221983 | 38.00350371 | 0.9884704416 | 5.037989 | 8.082173186 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| TN | 0 |
| TC | -2.316467354 |
| DL | 0 |
| DB | 1.969546506 |
| DC | 0 |
| DO | -0.1678277375 |

##### seen

| Stage / evaluated task | CW | TN | TC | DL | DB | DC | DO | CH |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CW | — | — | — | — | — | — | — | — |
| TN | — | 6.97 | — | — | — | — | — | — |
| TC | — | 7.25 | 12.72 | — | — | — | — | — |
| DL | — | 7.27 | 11.98 | 0.8 | — | — | — | — |
| DB | — | 7.19 | 12.17 | 0.8 | 46.88 | — | — | — |
| DC | — | 7.25 | 12.17 | 0.79 | 46.9 | 1.04 | — | — |
| DO | — | 7.15 | 11.82 | 0.79 | 47.7 | 1.04 | 7.16 | — |
| CH | — | 7.06 | 10.95 | 0.79 | 47.57 | 1.02 | 7.36 | 7.96 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| TN | 0.09 |
| TC | -1.77 |
| DL | -0.01 |
| DB | 0.69 |
| DC | -0.02 |
| DO | 0.2 |

| Stage | Question-weighted routing accuracy |
| --- | --- |
| CW | 1 |
| TN | 0.9805579036 |
| TC | 0.8953705274 |
| DL | 0.8904216962 |
| DB | 0.8988943846 |
| DC | 0.906616936 |
| DO | 0.8763746682 |
| CH | 0.8560264172 |

| Stage | Evaluated task | Expert | Question count |
| --- | --- | --- | --- |
| CW | CW | 0 | 3333 |
| TN | CW | 0 | 3256 |
| TN | CW | 1 | 77 |
| TN | TN | 1 | 1384 |
| TN | TN | 0 | 15 |
| TC | CW | 0 | 3271 |
| TC | CW | 2 | 45 |
| TC | CW | 1 | 17 |
| TC | TN | 1 | 1256 |
| TC | TN | 2 | 128 |
| TC | TN | 0 | 15 |
| TC | TC | 0 | 84 |
| TC | TC | 2 | 753 |
| TC | TC | 1 | 328 |
| DL | CW | 0 | 3275 |
| DL | CW | 2 | 30 |
| DL | CW | 1 | 18 |
| DL | CW | 3 | 10 |
| DL | TN | 1 | 1287 |
| DL | TN | 2 | 95 |
| DL | TN | 0 | 17 |
| DL | TC | 1 | 351 |
| DL | TC | 3 | 101 |
| DL | TC | 2 | 640 |
| DL | TC | 0 | 73 |
| DL | DL | 3 | 478 |
| DL | DL | 2 | 2 |
| DL | DL | 1 | 2 |
| DB | CW | 0 | 3285 |
| DB | CW | 2 | 25 |
| DB | CW | 1 | 19 |
| DB | CW | 3 | 4 |
| DB | TN | 1 | 1308 |
| DB | TN | 2 | 77 |
| DB | TN | 0 | 13 |
| DB | TN | 4 | 1 |
| DB | TC | 1 | 367 |
| DB | TC | 3 | 85 |
| DB | TC | 2 | 633 |
| DB | TC | 0 | 63 |
| DB | TC | 4 | 17 |
| DB | DL | 3 | 478 |
| DB | DL | 2 | 2 |
| DB | DL | 1 | 2 |
| DB | DB | 4 | 475 |
| DB | DB | 0 | 11 |
| DB | DB | 1 | 2 |
| DB | DB | 2 | 6 |
| DB | DB | 3 | 1 |
| DC | CW | 0 | 3293 |
| DC | CW | 2 | 18 |
| DC | CW | 1 | 18 |
| DC | CW | 3 | 4 |
| DC | TN | 1 | 1319 |
| DC | TN | 2 | 65 |
| DC | TN | 0 | 13 |
| DC | TN | 3 | 1 |
| DC | TN | 4 | 1 |
| DC | TC | 1 | 376 |
| DC | TC | 3 | 82 |
| DC | TC | 0 | 50 |
| DC | TC | 2 | 636 |
| DC | TC | 5 | 5 |
| DC | TC | 4 | 16 |
| DC | DL | 3 | 478 |
| DC | DL | 5 | 1 |
| DC | DL | 2 | 1 |
| DC | DL | 1 | 2 |
| DC | DB | 4 | 477 |
| DC | DB | 0 | 9 |
| DC | DB | 1 | 2 |
| DC | DB | 2 | 5 |
| DC | DB | 5 | 2 |
| DC | DC | 5 | 360 |
| DC | DC | 2 | 1 |
| DC | DC | 1 | 4 |
| DO | CW | 0 | 3298 |
| DO | CW | 2 | 9 |
| DO | CW | 1 | 18 |
| DO | CW | 6 | 7 |
| DO | CW | 3 | 1 |
| DO | TN | 1 | 1334 |
| DO | TN | 2 | 43 |
| DO | TN | 6 | 5 |
| DO | TN | 0 | 15 |
| DO | TN | 3 | 1 |
| DO | TN | 4 | 1 |
| DO | TC | 1 | 385 |
| DO | TC | 6 | 133 |
| DO | TC | 0 | 60 |
| DO | TC | 2 | 523 |
| DO | TC | 3 | 47 |
| DO | TC | 5 | 6 |
| DO | TC | 4 | 11 |
| DO | DL | 3 | 478 |
| DO | DL | 5 | 1 |
| DO | DL | 2 | 1 |
| DO | DL | 1 | 2 |
| DO | DB | 4 | 482 |
| DO | DB | 1 | 2 |
| DO | DB | 0 | 7 |
| DO | DB | 2 | 3 |
| DO | DB | 5 | 1 |
| DO | DC | 5 | 360 |
| DO | DC | 2 | 1 |
| DO | DC | 1 | 4 |
| DO | DO | 4 | 31 |
| DO | DO | 6 | 458 |
| DO | DO | 0 | 34 |
| DO | DO | 2 | 64 |
| DO | DO | 1 | 33 |
| DO | DO | 3 | 36 |
| DO | DO | 5 | 16 |
| CH | CW | 0 | 3298 |
| CH | CW | 2 | 7 |
| CH | CW | 1 | 18 |
| CH | CW | 7 | 5 |
| CH | CW | 6 | 4 |
| CH | CW | 3 | 1 |
| CH | TN | 1 | 1333 |
| CH | TN | 2 | 27 |
| CH | TN | 6 | 5 |
| CH | TN | 7 | 20 |
| CH | TN | 0 | 14 |
| CH | TC | 1 | 401 |
| CH | TC | 6 | 120 |
| CH | TC | 0 | 41 |
| CH | TC | 3 | 46 |
| CH | TC | 2 | 451 |
| CH | TC | 7 | 91 |
| CH | TC | 5 | 4 |
| CH | TC | 4 | 11 |
| CH | DL | 3 | 478 |
| CH | DL | 5 | 1 |
| CH | DL | 2 | 1 |
| CH | DL | 1 | 2 |
| CH | DB | 4 | 481 |
| CH | DB | 0 | 9 |
| CH | DB | 2 | 2 |
| CH | DB | 5 | 2 |
| CH | DB | 1 | 1 |
| CH | DC | 5 | 361 |
| CH | DC | 2 | 1 |
| CH | DC | 1 | 2 |
| CH | DC | 7 | 1 |
| CH | DO | 4 | 26 |
| CH | DO | 6 | 403 |
| CH | DO | 7 | 108 |
| CH | DO | 2 | 40 |
| CH | DO | 1 | 31 |
| CH | DO | 3 | 31 |
| CH | DO | 0 | 17 |
| CH | DO | 5 | 16 |
| CH | CH | 7 | 972 |
| CH | CH | 0 | 72 |
| CH | CH | 6 | 25 |
| CH | CH | 2 | 70 |
| CH | CH | 4 | 8 |
| CH | CH | 3 | 6 |
| CH | CH | 1 | 20 |
| CH | CH | 5 | 1 |

#### native / prefix 37

| Run | Subset | AP | Forget (max) | BWT (diagonal) |
| --- | --- | --- | --- | --- |
| native / prefix 37 | all | 11.44496941 | 0.3195404433 | -0.2696057911 |
| native / prefix 37 | novel | 9.833912007 | 0.5573589423 | -0.2419323867 |
| native / prefix 37 | seen | 11.83714286 | 0.36 | -0.3116666667 |

##### all

| Stage / evaluated task | CW | TN | TC | DL | DB | DC | DO | CH |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CW | 10.23210844 | — | — | — | — | — | — | — |
| TN | 10.1581771 | 6.861535693 | — | — | — | — | — | — |
| TC | 10.12593253 | 7.115794761 | 12.95407344 | — | — | — | — | — |
| DL | 10.13126635 | 7.122590784 | 12.32177753 | 0.7870444302 | — | — | — | — |
| DB | 10.13387358 | 7.085150699 | 12.38816816 | 0.7870444302 | 46.91592424 | — | — | — |
| DC | 10.16440863 | 7.057305867 | 12.31913019 | 0.7889354226 | 46.87353218 | 1.00247618 | — | — |
| DO | 10.14483403 | 7.057776372 | 11.58317858 | 0.7525948659 | 47.00252072 | 0.9415933797 | 6.876420063 | — |
| CH | 10.14869901 | 6.990041404 | 10.77051241 | 0.7525948659 | 47.00252072 | 1.015366211 | 7.062607329 | 7.817413377 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| CW | -0.0834094281 |
| TN | 0.1285057106 |
| TC | -2.183561035 |
| DL | -0.03444956433 |
| DB | 0.0865964827 |
| DC | 0.01289003044 |
| DO | 0.1861872666 |

##### novel

| Stage / evaluated task | CW | TN | TC | DL | DB | DC | DO | CH |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CW | — | — | — | — | — | — | — | — |
| TN | — | 5.958465003 | — | — | — | — | — | — |
| TC | — | 5.951851246 | 13.39727682 | — | — | — | — | — |
| DL | — | 5.964231885 | 12.42260724 | 0.7459221983 | — | — | — | — |
| DB | — | 5.964231885 | 12.35316289 | 0.7459221983 | 35.73338059 | — | — | — |
| DC | — | 5.951851246 | 12.34736151 | 0.7459221983 | 35.73338059 | 0.9884704416 | — | — |
| DO | — | 5.951851246 | 10.32320152 | 0.7459221983 | 37.62017304 | 0.9884704416 | 5.162682134 | — |
| CH | — | 5.958465003 | 10.23380835 | 0.7459221983 | 37.62017304 | 0.9884704416 | 4.987763827 | 8.302781186 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| TN | 0 |
| TC | -3.163468465 |
| DL | 0 |
| DB | 1.886792451 |
| DC | 0 |
| DO | -0.1749183069 |

##### seen

| Stage / evaluated task | CW | TN | TC | DL | DB | DC | DO | CH |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CW | — | — | — | — | — | — | — | — |
| TN | — | 6.95 | — | — | — | — | — | — |
| TC | — | 7.23 | 12.91 | — | — | — | — | — |
| DL | — | 7.24 | 12.31 | 0.79 | — | — | — | — |
| DB | — | 7.2 | 12.39 | 0.79 | 48.26 | — | — | — |
| DC | — | 7.17 | 12.32 | 0.79 | 48.21 | 1 | — | — |
| DO | — | 7.17 | 11.72 | 0.75 | 48.13 | 0.94 | 7.05 | — |
| CH | — | 7.09 | 10.83 | 0.75 | 48.13 | 1.02 | 7.27 | 7.77 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| TN | 0.14 |
| TC | -2.08 |
| DL | -0.04 |
| DB | -0.13 |
| DC | 0.02 |
| DO | 0.22 |

| Stage | Question-weighted routing accuracy |
| --- | --- |
| CW | 1 |
| TN | 0.9911242604 |
| TC | 0.9196201458 |
| DL | 0.9051575482 |
| DB | 0.9109688682 |
| DC | 0.9175300456 |
| DO | 0.8895209202 |
| CH | 0.8764997248 |

| Stage | Evaluated task | Expert | Question count |
| --- | --- | --- | --- |
| CW | CW | 0 | 3333 |
| TN | CW | 0 | 3302 |
| TN | CW | 1 | 31 |
| TN | TN | 1 | 1388 |
| TN | TN | 0 | 11 |
| TC | CW | 0 | 3298 |
| TC | CW | 2 | 24 |
| TC | CW | 1 | 11 |
| TC | TN | 1 | 1326 |
| TC | TN | 2 | 61 |
| TC | TN | 0 | 12 |
| TC | TC | 1 | 329 |
| TC | TC | 2 | 799 |
| TC | TC | 0 | 37 |
| DL | CW | 0 | 3300 |
| DL | CW | 2 | 16 |
| DL | CW | 1 | 14 |
| DL | CW | 3 | 3 |
| DL | TN | 1 | 1328 |
| DL | TN | 2 | 58 |
| DL | TN | 0 | 12 |
| DL | TN | 3 | 1 |
| DL | TC | 1 | 381 |
| DL | TC | 2 | 667 |
| DL | TC | 3 | 86 |
| DL | TC | 0 | 31 |
| DL | DL | 3 | 479 |
| DL | DL | 2 | 1 |
| DL | DL | 1 | 2 |
| DB | CW | 0 | 3300 |
| DB | CW | 2 | 16 |
| DB | CW | 1 | 15 |
| DB | CW | 3 | 2 |
| DB | TN | 1 | 1340 |
| DB | TN | 2 | 45 |
| DB | TN | 0 | 12 |
| DB | TN | 3 | 1 |
| DB | TN | 4 | 1 |
| DB | TC | 1 | 408 |
| DB | TC | 2 | 656 |
| DB | TC | 3 | 64 |
| DB | TC | 4 | 13 |
| DB | TC | 0 | 24 |
| DB | DL | 3 | 479 |
| DB | DL | 2 | 1 |
| DB | DL | 1 | 2 |
| DB | DB | 4 | 487 |
| DB | DB | 0 | 6 |
| DB | DB | 2 | 2 |
| DC | CW | 0 | 3303 |
| DC | CW | 2 | 15 |
| DC | CW | 1 | 13 |
| DC | CW | 3 | 2 |
| DC | TN | 1 | 1348 |
| DC | TN | 2 | 37 |
| DC | TN | 0 | 12 |
| DC | TN | 3 | 1 |
| DC | TN | 4 | 1 |
| DC | TC | 1 | 398 |
| DC | TC | 2 | 665 |
| DC | TC | 3 | 63 |
| DC | TC | 0 | 23 |
| DC | TC | 4 | 13 |
| DC | TC | 5 | 3 |
| DC | DL | 3 | 478 |
| DC | DL | 5 | 1 |
| DC | DL | 2 | 1 |
| DC | DL | 1 | 2 |
| DC | DB | 4 | 486 |
| DC | DB | 0 | 6 |
| DC | DB | 2 | 2 |
| DC | DB | 5 | 1 |
| DC | DC | 5 | 362 |
| DC | DC | 2 | 1 |
| DC | DC | 4 | 1 |
| DC | DC | 1 | 1 |
| DO | CW | 0 | 3304 |
| DO | CW | 2 | 8 |
| DO | CW | 1 | 10 |
| DO | CW | 6 | 10 |
| DO | CW | 3 | 1 |
| DO | TN | 1 | 1349 |
| DO | TN | 2 | 32 |
| DO | TN | 0 | 12 |
| DO | TN | 6 | 4 |
| DO | TN | 3 | 1 |
| DO | TN | 4 | 1 |
| DO | TC | 1 | 385 |
| DO | TC | 2 | 555 |
| DO | TC | 6 | 165 |
| DO | TC | 3 | 31 |
| DO | TC | 0 | 20 |
| DO | TC | 5 | 2 |
| DO | TC | 4 | 7 |
| DO | DL | 3 | 479 |
| DO | DL | 5 | 1 |
| DO | DL | 2 | 1 |
| DO | DL | 1 | 1 |
| DO | DB | 4 | 489 |
| DO | DB | 0 | 4 |
| DO | DB | 2 | 1 |
| DO | DB | 5 | 1 |
| DO | DC | 5 | 362 |
| DO | DC | 2 | 1 |
| DO | DC | 6 | 1 |
| DO | DC | 1 | 1 |
| DO | DO | 6 | 499 |
| DO | DO | 0 | 18 |
| DO | DO | 2 | 66 |
| DO | DO | 1 | 35 |
| DO | DO | 3 | 10 |
| DO | DO | 4 | 31 |
| DO | DO | 5 | 13 |
| CH | CW | 0 | 3304 |
| CH | CW | 2 | 8 |
| CH | CW | 1 | 11 |
| CH | CW | 7 | 3 |
| CH | CW | 6 | 6 |
| CH | CW | 3 | 1 |
| CH | TN | 1 | 1349 |
| CH | TN | 2 | 25 |
| CH | TN | 7 | 6 |
| CH | TN | 0 | 12 |
| CH | TN | 6 | 4 |
| CH | TN | 3 | 1 |
| CH | TN | 4 | 2 |
| CH | TC | 1 | 372 |
| CH | TC | 6 | 123 |
| CH | TC | 2 | 505 |
| CH | TC | 7 | 109 |
| CH | TC | 3 | 33 |
| CH | TC | 0 | 13 |
| CH | TC | 5 | 3 |
| CH | TC | 4 | 7 |
| CH | DL | 3 | 479 |
| CH | DL | 5 | 1 |
| CH | DL | 2 | 1 |
| CH | DL | 1 | 1 |
| CH | DB | 4 | 489 |
| CH | DB | 0 | 4 |
| CH | DB | 2 | 1 |
| CH | DB | 5 | 1 |
| CH | DC | 5 | 363 |
| CH | DC | 2 | 1 |
| CH | DC | 7 | 1 |
| CH | DO | 6 | 432 |
| CH | DO | 7 | 116 |
| CH | DO | 2 | 40 |
| CH | DO | 1 | 27 |
| CH | DO | 3 | 8 |
| CH | DO | 0 | 12 |
| CH | DO | 5 | 14 |
| CH | DO | 4 | 23 |
| CH | CH | 1 | 20 |
| CH | CH | 7 | 1042 |
| CH | CH | 0 | 43 |
| CH | CH | 6 | 10 |
| CH | CH | 2 | 50 |
| CH | CH | 4 | 4 |
| CH | CH | 3 | 4 |
| CH | CH | 5 | 1 |

#### native / prefix 50

| Run | Subset | AP | Forget (max) | BWT (diagonal) |
| --- | --- | --- | --- | --- |
| native / prefix 50 | all | 11.39854196 | 0.3109493057 | -0.182863561 |
| native / prefix 50 | novel | 9.995032773 | 0.6186971188 | -0.05651998053 |
| native / prefix 50 | seen | 11.75571429 | 0.3233333333 | -0.225 |

##### all

| Stage / evaluated task | CW | TN | TC | DL | DB | DC | DO | CH |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CW | 10.23210844 | — | — | — | — | — | — | — |
| TN | 10.15260847 | 6.861850567 | — | — | — | — | — | — |
| TC | 10.13171371 | 7.077033015 | 12.78197113 | — | — | — | — | — |
| DL | 10.16669527 | 7.098052805 | 12.46032779 | 0.8844588452 | — | — | — | — |
| DB | 10.16731903 | 7.028153421 | 12.46891995 | 0.8844588452 | 46.56254135 | — | — | — |
| DC | 10.16773449 | 6.985057015 | 12.5036076 | 0.8486282231 | 46.68817997 | 0.9448039962 | — | — |
| DO | 10.15689028 | 6.952327438 | 11.69590377 | 0.8486282231 | 47.22293933 | 0.8924936495 | 6.702139231 | — |
| CH | 10.1562309 | 6.934440088 | 10.87543327 | 0.7253873242 | 47.22293933 | 0.9655530103 | 6.809844712 | 7.49850708 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| CW | -0.07587753686 |
| TN | 0.07258952086 |
| TC | -1.90653786 |
| DL | -0.159071521 |
| DB | 0.6603979752 |
| DC | 0.02074901411 |
| DO | 0.1077054811 |

##### novel

| Stage / evaluated task | CW | TN | TC | DL | DB | DC | DO | CH |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CW | — | — | — | — | — | — | — | — |
| TN | — | 5.958465003 | — | — | — | — | — | — |
| TC | — | 6.137138687 | 13.17198955 | — | — | — | — | — |
| DL | — | 6.223869676 | 12.41005967 | 0.7459221983 | — | — | — | — |
| DB | — | 6.186739814 | 12.94350859 | 0.7459221983 | 36.11671126 | — | — | — |
| DC | — | 6.186739814 | 12.44238556 | 0.7459221983 | 36.11671126 | 0.9884704416 | — | — |
| DO | — | 6.197505063 | 10.00369361 | 0.7459221983 | 39.22436942 | 0.9884704416 | 5.74153976 | — |
| CH | — | 5.958465003 | 9.58969323 | 0.7459221983 | 39.22436942 | 0.9884704416 | 5.877058042 | 7.581251082 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| TN | 0 |
| TC | -3.582296322 |
| DL | 0 |
| DB | 3.107658156 |
| DC | 0 |
| DO | 0.1355182824 |

##### seen

| Stage / evaluated task | CW | TN | TC | DL | DB | DC | DO | CH |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CW | — | — | — | — | — | — | — | — |
| TN | — | 6.95 | — | — | — | — | — | — |
| TC | — | 7.17 | 12.74 | — | — | — | — | — |
| DL | — | 7.18 | 12.47 | 0.9 | — | — | — | — |
| DB | — | 7.11 | 12.42 | 0.9 | 47.82 | — | — | — |
| DC | — | 7.06 | 12.51 | 0.86 | 47.96 | 0.94 | — | — |
| DO | — | 7.03 | 11.88 | 0.86 | 48.18 | 0.88 | 6.8 | — |
| CH | — | 7.03 | 11.01 | 0.72 | 48.18 | 0.96 | 6.9 | 7.49 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| TN | 0.08 |
| TC | -1.73 |
| DL | -0.18 |
| DB | 0.36 |
| DC | 0.02 |
| DO | 0.1 |

| Stage | Question-weighted routing accuracy |
| --- | --- |
| CW | 1 |
| TN | 0.9915469146 |
| TC | 0.934542988 |
| DL | 0.9313372002 |
| DB | 0.9339540297 |
| DC | 0.9378367178 |
| DO | 0.9077234231 |
| CH | 0.8940011007 |

| Stage | Evaluated task | Expert | Question count |
| --- | --- | --- | --- |
| CW | CW | 0 | 3333 |
| TN | CW | 0 | 3303 |
| TN | CW | 1 | 30 |
| TN | TN | 1 | 1389 |
| TN | TN | 0 | 10 |
| TC | CW | 0 | 3297 |
| TC | CW | 2 | 23 |
| TC | CW | 1 | 13 |
| TC | TN | 1 | 1320 |
| TC | TN | 2 | 68 |
| TC | TN | 0 | 11 |
| TC | TC | 1 | 260 |
| TC | TC | 2 | 894 |
| TC | TC | 0 | 11 |
| DL | CW | 0 | 3304 |
| DL | CW | 2 | 16 |
| DL | CW | 1 | 11 |
| DL | CW | 3 | 2 |
| DL | TN | 1 | 1333 |
| DL | TN | 2 | 55 |
| DL | TN | 0 | 10 |
| DL | TN | 3 | 1 |
| DL | TC | 1 | 278 |
| DL | TC | 2 | 826 |
| DL | TC | 3 | 50 |
| DL | TC | 0 | 11 |
| DL | DL | 3 | 478 |
| DL | DL | 2 | 3 |
| DL | DL | 1 | 1 |
| DB | CW | 0 | 3303 |
| DB | CW | 2 | 17 |
| DB | CW | 1 | 11 |
| DB | CW | 3 | 2 |
| DB | TN | 1 | 1346 |
| DB | TN | 2 | 40 |
| DB | TN | 0 | 11 |
| DB | TN | 3 | 1 |
| DB | TN | 4 | 1 |
| DB | TC | 1 | 298 |
| DB | TC | 2 | 805 |
| DB | TC | 3 | 41 |
| DB | TC | 0 | 10 |
| DB | TC | 4 | 11 |
| DB | DL | 3 | 478 |
| DB | DL | 2 | 3 |
| DB | DL | 1 | 1 |
| DB | DB | 4 | 488 |
| DB | DB | 0 | 3 |
| DB | DB | 2 | 4 |
| DC | CW | 0 | 3303 |
| DC | CW | 2 | 16 |
| DC | CW | 1 | 13 |
| DC | CW | 3 | 1 |
| DC | TN | 1 | 1348 |
| DC | TN | 2 | 37 |
| DC | TN | 0 | 11 |
| DC | TN | 3 | 1 |
| DC | TN | 4 | 2 |
| DC | TC | 1 | 297 |
| DC | TC | 2 | 806 |
| DC | TC | 3 | 44 |
| DC | TC | 0 | 7 |
| DC | TC | 5 | 2 |
| DC | TC | 4 | 9 |
| DC | DL | 3 | 478 |
| DC | DL | 5 | 1 |
| DC | DL | 2 | 2 |
| DC | DL | 1 | 1 |
| DC | DB | 4 | 490 |
| DC | DB | 2 | 3 |
| DC | DB | 0 | 2 |
| DC | DC | 5 | 364 |
| DC | DC | 2 | 1 |
| DO | CW | 0 | 3303 |
| DO | CW | 2 | 8 |
| DO | CW | 1 | 11 |
| DO | CW | 6 | 10 |
| DO | CW | 3 | 1 |
| DO | TN | 1 | 1354 |
| DO | TN | 2 | 27 |
| DO | TN | 6 | 5 |
| DO | TN | 0 | 12 |
| DO | TN | 3 | 1 |
| DO | TC | 1 | 302 |
| DO | TC | 6 | 156 |
| DO | TC | 2 | 666 |
| DO | TC | 0 | 11 |
| DO | TC | 3 | 22 |
| DO | TC | 5 | 1 |
| DO | TC | 4 | 7 |
| DO | DL | 3 | 478 |
| DO | DL | 5 | 1 |
| DO | DL | 2 | 2 |
| DO | DL | 1 | 1 |
| DO | DB | 4 | 493 |
| DO | DB | 2 | 1 |
| DO | DB | 0 | 1 |
| DO | DC | 5 | 364 |
| DO | DC | 6 | 1 |
| DO | DO | 6 | 523 |
| DO | DO | 1 | 28 |
| DO | DO | 2 | 71 |
| DO | DO | 4 | 21 |
| DO | DO | 5 | 9 |
| DO | DO | 3 | 6 |
| DO | DO | 0 | 14 |
| CH | CW | 0 | 3304 |
| CH | CW | 2 | 8 |
| CH | CW | 1 | 10 |
| CH | CW | 7 | 3 |
| CH | CW | 6 | 7 |
| CH | CW | 3 | 1 |
| CH | TN | 1 | 1353 |
| CH | TN | 2 | 17 |
| CH | TN | 6 | 4 |
| CH | TN | 7 | 11 |
| CH | TN | 0 | 12 |
| CH | TN | 3 | 1 |
| CH | TN | 4 | 1 |
| CH | TC | 1 | 302 |
| CH | TC | 6 | 119 |
| CH | TC | 2 | 591 |
| CH | TC | 7 | 121 |
| CH | TC | 3 | 21 |
| CH | TC | 4 | 7 |
| CH | TC | 0 | 4 |
| CH | DL | 3 | 480 |
| CH | DL | 5 | 1 |
| CH | DL | 2 | 1 |
| CH | DB | 4 | 493 |
| CH | DB | 2 | 1 |
| CH | DB | 0 | 1 |
| CH | DC | 5 | 364 |
| CH | DC | 7 | 1 |
| CH | DO | 6 | 449 |
| CH | DO | 7 | 121 |
| CH | DO | 2 | 42 |
| CH | DO | 1 | 20 |
| CH | DO | 5 | 8 |
| CH | DO | 4 | 22 |
| CH | DO | 0 | 6 |
| CH | DO | 3 | 4 |
| CH | CH | 1 | 13 |
| CH | CH | 7 | 1088 |
| CH | CH | 2 | 43 |
| CH | CH | 6 | 10 |
| CH | CH | 0 | 17 |
| CH | CH | 3 | 2 |
| CH | CH | 5 | 1 |

#### native / prefix 62

| Run | Subset | AP | Forget (max) | BWT (diagonal) |
| --- | --- | --- | --- | --- |
| native / prefix 62 | all | 11.52828441 | 0.2096385575 | -0.1005750335 |
| native / prefix 62 | novel | 10.23555653 | 0.2990641067 | -0.05464418635 |
| native / prefix 62 | seen | 11.89285714 | 0.23 | -0.1166666667 |

##### all

| Stage / evaluated task | CW | TN | TC | DL | DB | DC | DO | CH |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CW | 10.23210844 | — | — | — | — | — | — | — |
| TN | 10.1613896 | 6.861850567 | — | — | — | — | — | — |
| TC | 10.17185906 | 7.284173498 | 12.74911035 | — | — | — | — | — |
| DL | 10.16952046 | 7.239998783 | 12.44922552 | 0.8844588452 | — | — | — | — |
| DB | 10.17096958 | 7.231569456 | 12.54882648 | 0.8928414262 | 46.79556485 | — | — | — |
| DC | 10.17435232 | 7.278724417 | 12.47931982 | 0.7617278809 | 46.79556485 | 0.9448039962 | — | — |
| DO | 10.16663115 | 7.200010112 | 11.95743177 | 0.7253873242 | 47.128304 | 0.8949907957 | 6.736656108 | — |
| CH | 10.16480925 | 7.098669566 | 11.72138172 | 0.7253873242 | 47.05199916 | 0.8949907957 | 6.843290098 | 7.725747402 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| CW | -0.06729918985 |
| TN | 0.236818999 |
| TC | -1.027728624 |
| DL | -0.159071521 |
| DB | 0.2564343122 |
| DC | -0.0498132005 |
| DO | 0.1066339898 |

##### novel

| Stage / evaluated task | CW | TN | TC | DL | DB | DC | DO | CH |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CW | — | — | — | — | — | — | — | — |
| TN | — | 5.958465003 | — | — | — | — | — | — |
| TC | — | 6.186739814 | 12.69121322 | — | — | — | — | — |
| DL | — | 6.03380793 | 11.90846514 | 0.7459221983 | — | — | — | — |
| DB | — | 5.958465003 | 11.75848742 | 0.7459221983 | 38.00350371 | — | — | — |
| DC | — | 6.20411882 | 12.06653398 | 0.7459221983 | 38.00350371 | 0.9884704416 | — | — |
| DO | — | 5.958465003 | 11.92250827 | 0.7459221983 | 39.22436942 | 0.9884704416 | 5.733868051 | — |
| CH | — | 5.958465003 | 11.58196621 | 0.7459221983 | 39.22436942 | 0.9884704416 | 5.294384234 | 7.85531818 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| TN | 0 |
| TC | -1.109247006 |
| DL | 0 |
| DB | 1.220865705 |
| DC | 0 |
| DO | -0.4394838169 |

##### seen

| Stage / evaluated task | CW | TN | TC | DL | DB | DC | DO | CH |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CW | — | — | — | — | — | — | — | — |
| TN | — | 6.95 | — | — | — | — | — | — |
| TC | — | 7.39 | 12.76 | — | — | — | — | — |
| DL | — | 7.36 | 12.51 | 0.9 | — | — | — | — |
| DB | — | 7.36 | 12.63 | 0.91 | 47.85 | — | — | — |
| DC | — | 7.39 | 12.52 | 0.76 | 47.85 | 0.94 | — | — |
| DO | — | 7.32 | 11.96 | 0.72 | 48.08 | 0.88 | 6.84 | — |
| CH | — | 7.21 | 11.74 | 0.72 | 47.99 | 0.88 | 7 | 7.71 |

| Old task | BWT (final − diagonal) |
| --- | --- |
| TN | 0.26 |
| TC | -1.02 |
| DL | -0.18 |
| DB | 0.14 |
| DC | -0.06 |
| DO | 0.16 |

| Stage | Question-weighted routing accuracy |
| --- | --- |
| CW | 1 |
| TN | 0.9917582418 |
| TC | 0.9465830083 |
| DL | 0.9401160056 |
| DB | 0.9423916206 |
| DC | 0.9459870148 |
| DO | 0.9204904563 |
| CH | 0.9075399009 |

| Stage | Evaluated task | Expert | Question count |
| --- | --- | --- | --- |
| CW | CW | 0 | 3333 |
| TN | CW | 0 | 3304 |
| TN | CW | 1 | 29 |
| TN | TN | 1 | 1389 |
| TN | TN | 0 | 10 |
| TC | CW | 0 | 3302 |
| TC | CW | 2 | 22 |
| TC | CW | 1 | 9 |
| TC | TN | 1 | 1314 |
| TC | TN | 2 | 75 |
| TC | TN | 0 | 10 |
| TC | TC | 1 | 191 |
| TC | TC | 2 | 966 |
| TC | TC | 0 | 8 |
| DL | CW | 0 | 3303 |
| DL | CW | 2 | 20 |
| DL | CW | 1 | 8 |
| DL | CW | 3 | 2 |
| DL | TN | 1 | 1314 |
| DL | TN | 2 | 73 |
| DL | TN | 0 | 11 |
| DL | TN | 3 | 1 |
| DL | TC | 1 | 211 |
| DL | TC | 2 | 902 |
| DL | TC | 3 | 45 |
| DL | TC | 0 | 7 |
| DL | DL | 3 | 478 |
| DL | DL | 2 | 3 |
| DL | DL | 1 | 1 |
| DB | CW | 0 | 3303 |
| DB | CW | 2 | 19 |
| DB | CW | 1 | 9 |
| DB | CW | 3 | 2 |
| DB | TN | 1 | 1330 |
| DB | TN | 2 | 55 |
| DB | TN | 0 | 11 |
| DB | TN | 3 | 1 |
| DB | TN | 4 | 2 |
| DB | TC | 1 | 225 |
| DB | TC | 2 | 878 |
| DB | TC | 3 | 42 |
| DB | TC | 4 | 11 |
| DB | TC | 0 | 9 |
| DB | DL | 3 | 478 |
| DB | DL | 4 | 1 |
| DB | DL | 2 | 2 |
| DB | DL | 1 | 1 |
| DB | DB | 4 | 489 |
| DB | DB | 0 | 3 |
| DB | DB | 2 | 3 |
| DC | CW | 0 | 3304 |
| DC | CW | 2 | 18 |
| DC | CW | 1 | 10 |
| DC | CW | 3 | 1 |
| DC | TN | 1 | 1333 |
| DC | TN | 2 | 51 |
| DC | TN | 0 | 11 |
| DC | TN | 3 | 1 |
| DC | TN | 4 | 3 |
| DC | TC | 1 | 230 |
| DC | TC | 2 | 879 |
| DC | TC | 3 | 38 |
| DC | TC | 5 | 1 |
| DC | TC | 4 | 9 |
| DC | TC | 0 | 8 |
| DC | DL | 3 | 479 |
| DC | DL | 5 | 1 |
| DC | DL | 2 | 1 |
| DC | DL | 1 | 1 |
| DC | DB | 4 | 489 |
| DC | DB | 0 | 3 |
| DC | DB | 2 | 3 |
| DC | DC | 5 | 364 |
| DC | DC | 2 | 1 |
| DO | CW | 0 | 3304 |
| DO | CW | 2 | 11 |
| DO | CW | 1 | 8 |
| DO | CW | 6 | 9 |
| DO | CW | 3 | 1 |
| DO | TN | 1 | 1344 |
| DO | TN | 2 | 36 |
| DO | TN | 6 | 5 |
| DO | TN | 0 | 11 |
| DO | TN | 3 | 1 |
| DO | TN | 4 | 2 |
| DO | TC | 1 | 237 |
| DO | TC | 6 | 139 |
| DO | TC | 2 | 754 |
| DO | TC | 3 | 22 |
| DO | TC | 4 | 6 |
| DO | TC | 0 | 7 |
| DO | DL | 3 | 480 |
| DO | DL | 5 | 1 |
| DO | DL | 2 | 1 |
| DO | DB | 4 | 491 |
| DO | DB | 0 | 2 |
| DO | DB | 2 | 2 |
| DO | DC | 5 | 365 |
| DO | DO | 6 | 544 |
| DO | DO | 2 | 55 |
| DO | DO | 1 | 24 |
| DO | DO | 4 | 24 |
| DO | DO | 0 | 11 |
| DO | DO | 5 | 8 |
| DO | DO | 3 | 6 |
| CH | CW | 0 | 3304 |
| CH | CW | 2 | 11 |
| CH | CW | 1 | 9 |
| CH | CW | 7 | 3 |
| CH | CW | 6 | 5 |
| CH | CW | 3 | 1 |
| CH | TN | 1 | 1346 |
| CH | TN | 2 | 26 |
| CH | TN | 6 | 4 |
| CH | TN | 7 | 8 |
| CH | TN | 0 | 12 |
| CH | TN | 3 | 1 |
| CH | TN | 4 | 2 |
| CH | TC | 1 | 252 |
| CH | TC | 6 | 113 |
| CH | TC | 2 | 703 |
| CH | TC | 7 | 69 |
| CH | TC | 3 | 21 |
| CH | TC | 4 | 5 |
| CH | TC | 0 | 2 |
| CH | DL | 3 | 480 |
| CH | DL | 5 | 1 |
| CH | DL | 2 | 1 |
| CH | DB | 4 | 492 |
| CH | DB | 2 | 2 |
| CH | DB | 0 | 1 |
| CH | DC | 5 | 365 |
| CH | DO | 6 | 461 |
| CH | DO | 7 | 115 |
| CH | DO | 2 | 30 |
| CH | DO | 1 | 22 |
| CH | DO | 0 | 8 |
| CH | DO | 5 | 8 |
| CH | DO | 4 | 23 |
| CH | DO | 3 | 5 |
| CH | CH | 7 | 1094 |
| CH | CH | 2 | 37 |
| CH | CH | 6 | 14 |
| CH | CH | 0 | 17 |
| CH | CH | 1 | 10 |
| CH | CH | 3 | 1 |
| CH | CH | 5 | 1 |

## Resources

Parameter counts are model parameters; router memory is bytes; wall/step times are seconds; inference is milliseconds/question; allocator peaks are bytes. Evaluation resources describe the whole evaluation job, not individual variants.

| Run | stored_parameters | trainable_parameters | router_memory_bytes | wall_seconds | peak_allocated | peak_reserved | mean_train_step_seconds | evaluation_ms_per_question |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A-VQA-STD | 24660480 | 2466048 | 56320080 | 5257.687269 | 3940614656 | 6677331968 | 0.1377103729 | 4.465042101 |
| A-VQA-COMP-G1 | 24660480 | 2466048 | 56320080 | 5931.150565 | 3938072576 | 6373244928 | 0.1380290446 | 18.27261392 |
| A-VQA-COMP-G2 | 24660480 | 2466048 | 56320080 | 4784.499364 | 3943722496 | 6373244928 | 0.1341998594 | 8.987481802 |
| A-VQA-COMP-G3 | 24660480 | 2466048 | 56320080 | 4470.736919 | 3937445376 | 6572474368 | 0.134630211 | 8.445307157 |
| A-VQA-COMP-G4 | 24660480 | 2466048 | 56320080 | 4728.672112 | 3938408448 | 6608125952 | 0.13737719 | 8.656146561 |
| A-VQA-COMP-G5 | 24660480 | 2466048 | 56320080 | 4887.816608 | 3940505600 | 6373244928 | 0.1381439356 | 9.327775951 |
| A-NQA-STD | 19728384 | 2466048 | 5587008 | 1120.139323 | 3081460224 | 6067060736 | 0.1274738618 | 7.24095292 |
| A-NQA-COMP-G0 | 19728384 | 2466048 | 5587008 | 1584.694069 | 3083926016 | 6150946816 | 0.1290337921 | 15.59670648 |
| A-NQA-COMP-G1 | 19728384 | 2466048 | 5587008 | 1814.89146 | 3085072896 | 6211764224 | 0.1276664735 | 18.26116871 |
| A-NQA-COMP-G2 | 19728384 | 2466048 | 5587008 | 1494.020636 | 3083942400 | 6197084160 | 0.1255120954 | 14.72174212 |
| A-NQA-COMP-G3 | 19728384 | 2466048 | 5587008 | 1649.537375 | 3082787328 | 6658457600 | 0.1280391084 | 17.22061918 |
| A-NQA-COMP-G4 | 19728384 | 2466048 | 5587008 | 1494.240372 | 3083942400 | 6486491136 | 0.1268430921 | 15.67061923 |
| A-NQA-STD-NOEXP | 2466048 | 2466048 | 5587008 | 938.3935971 | 3016906240 | 5517606912 | 0.1281734523 | 4.093863007 |
| A-NQA-COMP-G0-NOEXP | 2466048 | 2466048 | 5587008 | 1119.736121 | 3016906240 | 5496635392 | 0.123221499 | 9.840479201 |
| A-VQA-STD-NOEXP | 2466048 | 2466048 | 56320080 | 3979.201016 | 3859416064 | 6373244928 | 0.1326168245 | 2.45325002 |
| A-VQA-COMP-G1-NOEXP | 2466048 | 2466048 | 56320080 | 3945.869178 | 3861023744 | 6373244928 | 0.1354893366 | 6.814151026 |
| A-VQA-STD-LR3E4 | 24660480 | 2466048 | 56320080 | 5013.933048 | 3939721728 | 6459228160 | 0.1369326452 | 6.817086751 |
| A-VQA-STD-LR1E3 | 24660480 | 2466048 | 56320080 | 4695.331097 | 3939721728 | 6327107584 | 0.1393584708 | 4.975612524 |
| A-XFER-VQA | 24660480 | 2466048 | 56320080 | 1407.651204 | 2618347008 | 3753902080 | not recorded | 5.76268005 |
| A-ABL-VQA-STD | 24660480 | 2466048 | 56320080 | 5608.97061 | 2637386240 | 4196401152 | not recorded | 5.600670418 |
| A-ABL-VQA-G1 | 24660480 | 2466048 | 56320080 | 13597.41907 | 2637892608 | 4011851776 | not recorded | 13.67313669 |
| A-MEM-VQA-STD | 24660480 | 2466048 | 56320080 | 4537.623732 | 2619357696 | 3988783104 | not recorded | 5.423718499 |
| A-MEM-VQA-G1 | 24660480 | 2466048 | 56320080 | 10447.97796 | 2577191936 | 4185915392 | not recorded | 12.58785697 |
| A-XFER-NQA | 19728384 | 2466048 | 5587008 | 686.9484558 | 2365630464 | 4414504960 | not recorded | 9.059585657 |
| A-ABL-NQA-STD | 19728384 | 2466048 | 5587008 | 3157.520897 | 2368545280 | 4332716032 | not recorded | 10.12375984 |
| A-ABL-NQA-G0 | 19728384 | 2466048 | 5587008 | 6795.762045 | 2364913152 | 4139778048 | not recorded | 21.87031103 |
| A-MEM-NQA-STD | 19728384 | 2466048 | 5587008 | 2193.656227 | 2365732352 | 4433379328 | not recorded | 8.393502538 |
| A-MEM-NQA-G0 | 19728384 | 2466048 | 5587008 | 5268.596108 | 2352094208 | 3942645760 | not recorded | 20.33766866 |

## Training evidence inventory

### A-VQA-STD

| Evidence | Value |
| --- | --- |
| Recorded run | /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-STD |
| Summary file | summary-2757546.json |
| Summary SHA-256 | da4d07e2bca6f792b4f592c09f3b2f3d1ddfb1dcfe50b18f1ba282f67df824cd |
| Training provenance SHA-256 | afd50a38d924e6c2d5cad7e8f417140146906262c2c856b33324a3d4fd94d6dd |
| Separate-process reload exact | true |
| Frozen experts unchanged | true |
| Profile | {"code_subdir": "VL-T5/src", "comp_cate": "G-1", "dataset": "vqav2", "epochs": 3, "eval_split": "both", "expected_group_segments": 50, "fold": null, "has_composition": false, "lr": 0.0001, "m_size": 5000, "memory": false, "mode": "expand", "module": "vqacl_ours", "protocol": "vqav2-standard", "router_memory": 500, "scope": "full", "seed": 66666, "tasks": ["q_recognition", "q_location", "q_judge", "q_commonsense", "q_count", "q_action", "q_color", "q_type", "q_subcategory", "q_causal"], "train_topk": -1, "valid_topk": -1} |

| Checkpoint path | SHA-256 |
| --- | --- |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-STD/snap/ours_stage_00_q_recognition.pth | 0d5986728b13c469071f217f81ada0eedb65b7e011cfdf008baf3bf6e3ea115d |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-STD/snap/ours_stage_01_q_location.pth | 03da659282e8f6d3572dbf3b7ce4cb471334d486ec781e788f005367febb5442 |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-STD/snap/ours_stage_02_q_judge.pth | 2100b5b4b1da3cb8647aae16c7d7c970d35645239ff2b7e2bf675e05a2371b21 |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-STD/snap/ours_stage_03_q_commonsense.pth | b1b1fd6fcf7c96bb0daa8bd87d65bcf7434787116e7f83ce3d0df331a826c4e9 |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-STD/snap/ours_stage_04_q_count.pth | 75fc326cf7788f1b2705c9e1bc248aa72797e50fe89e33a633e2b7027f944d15 |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-STD/snap/ours_stage_05_q_action.pth | fe5de742bf30ef038778250b9f4aec1706a42c504d18e30301d0667d986d374e |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-STD/snap/ours_stage_06_q_color.pth | a8de45047d44f1e0a2d9554cc6faea5dba2c329137c3ada91258fe6ae02b9e11 |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-STD/snap/ours_stage_07_q_type.pth | fb49cebe5f74547826f07ab07f28a2e48e59148d0744295959df7c14073e92df |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-STD/snap/ours_stage_08_q_subcategory.pth | 84c6e9c3446d2ab2069b07f22e0f639f9b66c0d07b8d22d6f45b0fb6f411ae4a |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-STD/snap/ours_stage_09_q_causal.pth | 3e2cfcd96f6d5540ada00b59b3e06fbaa609c984e47a89f54d788ccb8f614339 |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-STD/snap/ours_final.pth | ee6e89a35b5ad3a66665fea7aab85fee62353c1de5e149611af078811efc5c79 |

### A-VQA-COMP-G1

| Evidence | Value |
| --- | --- |
| Recorded run | /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-COMP-G1 |
| Summary file | summary-2757587.json |
| Summary SHA-256 | 7c805c4be562f5742fe71bb6decd4a29293cc5859d3df407508ea2374faca014 |
| Training provenance SHA-256 | fc1f93b5a303f7ec1635b252a74e8ad74056a0fe3ace83c0c614e28e1bece199 |
| Separate-process reload exact | true |
| Frozen experts unchanged | true |
| Profile | {"code_subdir": "VL-T5/src", "comp_cate": "G1", "dataset": "vqav2", "epochs": 3, "eval_split": "test", "expected_group_segments": 41, "fold": "G1", "has_composition": true, "lr": 0.0001, "m_size": 5000, "memory": false, "mode": "expand", "module": "vqacl_comp_ours", "protocol": "vqav2-composition", "router_memory": 500, "scope": "full", "seed": 66666, "tasks": ["q_recognition", "q_location", "q_judge", "q_commonsense", "q_count", "q_action", "q_color", "q_type", "q_subcategory", "q_causal"], "train_topk": -1, "valid_topk": -1} |

| Checkpoint path | SHA-256 |
| --- | --- |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-COMP-G1/snap/ours_stage_00_q_recognition.pth | 0d5986728b13c469071f217f81ada0eedb65b7e011cfdf008baf3bf6e3ea115d |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-COMP-G1/snap/ours_stage_01_q_location.pth | 225f0073515c3dae1cbc5b5ec1ee2d2a8b0cfbe8df6c8c8adc068b4cba613b5c |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-COMP-G1/snap/ours_stage_02_q_judge.pth | aaa5ee6b923e1b024f484292a21d50fa914227ca5787f5556ac93bcff766edde |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-COMP-G1/snap/ours_stage_03_q_commonsense.pth | f9ea2d6fd666d5832f46a050cd097a77b00c0b15973b648a147a179f03e614c8 |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-COMP-G1/snap/ours_stage_04_q_count.pth | 32f45edce0947aba9f239afb2c6317748a9982d477cde68071984d5f78000624 |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-COMP-G1/snap/ours_stage_05_q_action.pth | 1051d29c8cf565fb3eb33b0a5a7fa8b72e39d9c18ce1b1c97444a2357bb6bfa1 |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-COMP-G1/snap/ours_stage_06_q_color.pth | 45ba2ee9d1b1b421a12c85365455bf57a1dfa5b9f1484eeb72c0efc724d2d2be |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-COMP-G1/snap/ours_stage_07_q_type.pth | 5b5fa9a586f2ac12596ce5feabe83d6b625aadcbd129756d669d3e037d3c59dd |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-COMP-G1/snap/ours_stage_08_q_subcategory.pth | ad0f6d443c99796488bff290106f38451a83795247c9b42fb8963d19a1fedebc |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-COMP-G1/snap/ours_stage_09_q_causal.pth | 17375fb4a99192673e6ce20d22c1b681f659b6c399cb43d7f961f646a8aa31d5 |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-COMP-G1/snap/ours_final.pth | 13a1636c4ed479dc4cdb669a38f3dc45baa7c78e11d30d2a650559290a68bcfd |

### A-VQA-COMP-G2

| Evidence | Value |
| --- | --- |
| Recorded run | /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-COMP-G2 |
| Summary file | summary-2757590.json |
| Summary SHA-256 | 1d560ce875fa06bca7fe217b09790e07e566147508f72a694f55e6941eba6be2 |
| Training provenance SHA-256 | 2c01eb56bb0b89159c12a56f1571c99a69f23f81823bddfedf38466d0a09a598 |
| Separate-process reload exact | true |
| Frozen experts unchanged | true |
| Profile | {"code_subdir": "VL-T5/src", "comp_cate": "G2", "dataset": "vqav2", "epochs": 3, "eval_split": "test", "expected_group_segments": 41, "fold": "G2", "has_composition": true, "lr": 0.0001, "m_size": 5000, "memory": false, "mode": "expand", "module": "vqacl_comp_ours", "protocol": "vqav2-composition", "router_memory": 500, "scope": "full", "seed": 66666, "tasks": ["q_recognition", "q_location", "q_judge", "q_commonsense", "q_count", "q_action", "q_color", "q_type", "q_subcategory", "q_causal"], "train_topk": -1, "valid_topk": -1} |

| Checkpoint path | SHA-256 |
| --- | --- |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-COMP-G2/snap/ours_stage_00_q_recognition.pth | 0d5986728b13c469071f217f81ada0eedb65b7e011cfdf008baf3bf6e3ea115d |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-COMP-G2/snap/ours_stage_01_q_location.pth | 298878f88e042ad0d1f92b772ba4956ad2461f49cafb6ec0db12f596ba13f8a4 |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-COMP-G2/snap/ours_stage_02_q_judge.pth | 2d803b7ada5c3183d47305543bdb46205c55b948517eff95bd7925dc5fe68d48 |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-COMP-G2/snap/ours_stage_03_q_commonsense.pth | 70aa775eed9c8d33270870e051f5dadfeb94e4fc938a20c9e4c7d1a6353a4322 |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-COMP-G2/snap/ours_stage_04_q_count.pth | d5e6e64211421185b58e6eae51ad5b94e27871ff37c7796463af78af555559fa |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-COMP-G2/snap/ours_stage_05_q_action.pth | 198ff6275fe2f00eda62637b005e3d77d60fb1383e452e5fc2a8912ff2ed101b |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-COMP-G2/snap/ours_stage_06_q_color.pth | fd3f1081933c4dcf71781e931b1a17e8fbc0e3167b31cb34537a3dc8f893a70c |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-COMP-G2/snap/ours_stage_07_q_type.pth | d083279e6c3bfb85a0ad65b7ab50f8e56289508b2e05fe18bc02546e371a73a3 |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-COMP-G2/snap/ours_stage_08_q_subcategory.pth | 038b456773c69bb71370d314852ba05e4e637ee20917144138aa354d775722cd |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-COMP-G2/snap/ours_stage_09_q_causal.pth | 21da1d0f838a7ffc4e9130d55db7c58852065a474911160676835ff6cc415440 |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-COMP-G2/snap/ours_final.pth | 5d3c82501e53f735dc9cdbf39dcd5221ec33dfe5888a829c4ce0813f9a90956c |

### A-VQA-COMP-G3

| Evidence | Value |
| --- | --- |
| Recorded run | /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-COMP-G3 |
| Summary file | summary-2757593.json |
| Summary SHA-256 | 227348be9b0b19e057786604b9065fb19c733fd3b54103954e3e841ec7ac2338 |
| Training provenance SHA-256 | ac1303d2649bd5be5b07e54366b694c80a3ed39318f327d3a7d9f6b995e9191f |
| Separate-process reload exact | true |
| Frozen experts unchanged | true |
| Profile | {"code_subdir": "VL-T5/src", "comp_cate": "G3", "dataset": "vqav2", "epochs": 3, "eval_split": "test", "expected_group_segments": 41, "fold": "G3", "has_composition": true, "lr": 0.0001, "m_size": 5000, "memory": false, "mode": "expand", "module": "vqacl_comp_ours", "protocol": "vqav2-composition", "router_memory": 500, "scope": "full", "seed": 66666, "tasks": ["q_recognition", "q_location", "q_judge", "q_commonsense", "q_count", "q_action", "q_color", "q_type", "q_subcategory", "q_causal"], "train_topk": -1, "valid_topk": -1} |

| Checkpoint path | SHA-256 |
| --- | --- |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-COMP-G3/snap/ours_stage_00_q_recognition.pth | 0d5986728b13c469071f217f81ada0eedb65b7e011cfdf008baf3bf6e3ea115d |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-COMP-G3/snap/ours_stage_01_q_location.pth | 02332bfa20af280f98e5e3f86285a1714566987e71a5853e9ebd213ba17cc588 |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-COMP-G3/snap/ours_stage_02_q_judge.pth | 51070928a0c89afaa93be25bd11b75e844eb145383e66e2e16a0a5a5c7cd9ce0 |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-COMP-G3/snap/ours_stage_03_q_commonsense.pth | 65f7ac10ee47c736ecb4fb00e2e75d24f6bd7f61026d80236bd9e0a4d57a0a71 |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-COMP-G3/snap/ours_stage_04_q_count.pth | 48bed101a4d50d69bf13b6e9ff4caceeedbfa9e42d22142bb48ee1ee2216ffae |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-COMP-G3/snap/ours_stage_05_q_action.pth | e22dea2301734dfe7562a272f0adaa4ba9d2ff27fb4c5efa469652f28c5e2a0c |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-COMP-G3/snap/ours_stage_06_q_color.pth | c6a9727b73b74a2e452c1d7fe5fbdd30667832973bc6cbe2bdb8e0972f612196 |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-COMP-G3/snap/ours_stage_07_q_type.pth | c85c1617ea173353ab81e5c0feb4707db40d3689375ae16f54fda13a74275322 |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-COMP-G3/snap/ours_stage_08_q_subcategory.pth | d3b537b118d3fc7b3aef824736e1163379115fcb4744ab5d8d542b0693f3ac4c |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-COMP-G3/snap/ours_stage_09_q_causal.pth | 204d6604849c258a17f270fd421f19bd434c75e482cd3af3bf133c36d2411fd7 |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-COMP-G3/snap/ours_final.pth | b66256cffbcd633b9883bb9ef116797ff1b667803afb8d351d95c3d603119563 |

### A-VQA-COMP-G4

| Evidence | Value |
| --- | --- |
| Recorded run | /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-COMP-G4 |
| Summary file | summary-2757596.json |
| Summary SHA-256 | 82ba35da1ad635e19c18cd9a70a5505d3d1b06852ae8c98e2f1c97585d9a3c76 |
| Training provenance SHA-256 | 85d3d5681458cd9dc06049cad09f22471bec19f9d2b6f020fc44058e31792495 |
| Separate-process reload exact | true |
| Frozen experts unchanged | true |
| Profile | {"code_subdir": "VL-T5/src", "comp_cate": "G4", "dataset": "vqav2", "epochs": 3, "eval_split": "test", "expected_group_segments": 41, "fold": "G4", "has_composition": true, "lr": 0.0001, "m_size": 5000, "memory": false, "mode": "expand", "module": "vqacl_comp_ours", "protocol": "vqav2-composition", "router_memory": 500, "scope": "full", "seed": 66666, "tasks": ["q_recognition", "q_location", "q_judge", "q_commonsense", "q_count", "q_action", "q_color", "q_type", "q_subcategory", "q_causal"], "train_topk": -1, "valid_topk": -1} |

| Checkpoint path | SHA-256 |
| --- | --- |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-COMP-G4/snap/ours_stage_00_q_recognition.pth | 0d5986728b13c469071f217f81ada0eedb65b7e011cfdf008baf3bf6e3ea115d |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-COMP-G4/snap/ours_stage_01_q_location.pth | 18743eaf211dcc9fcb50b6766d012d04d8028d6d9c5071fc7b710cb24815e5cb |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-COMP-G4/snap/ours_stage_02_q_judge.pth | 2eb1c78d72b12debb06471ff3327b7db3f37d341932e65034a52826437a800db |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-COMP-G4/snap/ours_stage_03_q_commonsense.pth | ed059e9c14369493a358cb5502443b64313efd0f6683aef7bcb914a8539e32a2 |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-COMP-G4/snap/ours_stage_04_q_count.pth | de78e143e1b4aa117a73afd04d6d28aae99b1927a48d0efa9fff7d478b19e540 |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-COMP-G4/snap/ours_stage_05_q_action.pth | 3fbc3478125cdbd053be5f322f5328e522e25527ce0d055563fca743aa6de51c |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-COMP-G4/snap/ours_stage_06_q_color.pth | d5b46e6e15170991f9e2ad8ccdbe60c84f495a812c62fd9d25cf81c7fd38f5c7 |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-COMP-G4/snap/ours_stage_07_q_type.pth | 1739e56c9da4da968f9ac86308d7e3764a33b8bcc68e8fbe7c625e5db2b0e739 |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-COMP-G4/snap/ours_stage_08_q_subcategory.pth | d893d1e3a02967ff5f0c36b9e503d8a0156e5868780e2ce60252d7280646265f |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-COMP-G4/snap/ours_stage_09_q_causal.pth | 60b2d7faefc4f3ad479d64b06a044bcba0cc7f2facf72b3e9563ed92e7fefe3d |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-COMP-G4/snap/ours_final.pth | 027b7f279978be6a1aee939674872cef145fdd405860a19825c926a86c2c5ce9 |

### A-VQA-COMP-G5

| Evidence | Value |
| --- | --- |
| Recorded run | /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-COMP-G5 |
| Summary file | summary-2757599.json |
| Summary SHA-256 | 9ce5de41896b7cedee489c201587f826a7bdec4a6660dbb09707b294b666a9c6 |
| Training provenance SHA-256 | afc348165437bd46a81601099ebad66d4bfc024f0298d5a09bc72133ba40dacd |
| Separate-process reload exact | true |
| Frozen experts unchanged | true |
| Profile | {"code_subdir": "VL-T5/src", "comp_cate": "G5", "dataset": "vqav2", "epochs": 3, "eval_split": "test", "expected_group_segments": 41, "fold": "G5", "has_composition": true, "lr": 0.0001, "m_size": 5000, "memory": false, "mode": "expand", "module": "vqacl_comp_ours", "protocol": "vqav2-composition", "router_memory": 500, "scope": "full", "seed": 66666, "tasks": ["q_recognition", "q_location", "q_judge", "q_commonsense", "q_count", "q_action", "q_color", "q_type", "q_subcategory", "q_causal"], "train_topk": -1, "valid_topk": -1} |

| Checkpoint path | SHA-256 |
| --- | --- |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-COMP-G5/snap/ours_stage_00_q_recognition.pth | 0d5986728b13c469071f217f81ada0eedb65b7e011cfdf008baf3bf6e3ea115d |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-COMP-G5/snap/ours_stage_01_q_location.pth | f03ddba86479dffe2222d91513b6c11b11e52a0cad9cdb64e8368108f4eb7433 |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-COMP-G5/snap/ours_stage_02_q_judge.pth | 7176c14c9b47caa4e6f5c63abf7957f02c938f376ed2c74d76959ec2a8641b18 |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-COMP-G5/snap/ours_stage_03_q_commonsense.pth | 948d23138a16ac9b3fe0712cacb44746add770869de371eb5fc0e383df4233e2 |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-COMP-G5/snap/ours_stage_04_q_count.pth | 4492c1eb97fa567a09ec287b2bea842ad27136aac12313931bd4f753825079dc |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-COMP-G5/snap/ours_stage_05_q_action.pth | 37cd63337d40ad33bb3a42da626975665be789873d274be48ec6655d9e93213c |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-COMP-G5/snap/ours_stage_06_q_color.pth | 915ff7a83e0604f70eed0370926a776bc0a0a63e99e311ffab066091c7ecdb7f |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-COMP-G5/snap/ours_stage_07_q_type.pth | 3ccb01b07f3fc4b5ad47d972eaabcde6667cfe21bb2ba0d055f94459625780f6 |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-COMP-G5/snap/ours_stage_08_q_subcategory.pth | 80eb725ec0afb99cec80dfe2ab17da15fa69daedfffc6c49a4535f46aa3b2a22 |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-COMP-G5/snap/ours_stage_09_q_causal.pth | 2fc3221d22cc0fe3d1d8042110e2fa644dd95611241c8a4b1e9332dbd9991bd3 |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-COMP-G5/snap/ours_final.pth | 75792add415acf8389364b6f46ba7751c5d91407e00e7e4de4d5a8eb90f95b2c |

### A-NQA-STD

| Evidence | Value |
| --- | --- |
| Recorded run | /scratch2/faransansj/ours-campaign-20261112/a/runs/A-NQA-STD |
| Summary file | summary-2758412.json |
| Summary SHA-256 | a06be49b1f523dd2475a1732db951e0d6b3d6fb1ada2ac21f8b54bbe9cd663e8 |
| Training provenance SHA-256 | b747a8d79383cf9fc9363e950db52f68e1cbce7e37054a6a399a0308752da6b9 |
| Separate-process reload exact | true |
| Frozen experts unchanged | true |
| Profile | {"code_subdir": "VL-T5/nextqa", "comp_cate": "G5", "dataset": "nextqa", "epochs": 3, "eval_split": "test", "expected_group_segments": 40, "fold": null, "has_composition": false, "lr": 0.0001, "m_size": 500, "memory": false, "mode": "expand", "module": "nextqa_ours", "protocol": "nextqa-standard", "router_memory": 62, "scope": "full", "seed": 10, "tasks": ["CW", "TN", "TC", "DL", "DB", "DC", "DO", "CH"], "train_topk": -1, "valid_topk": -1} |

| Checkpoint path | SHA-256 |
| --- | --- |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-NQA-STD/snap/ours_stage_00_CW.pth | fb2b9077fa7cc076d8c96d020d54bcdec9e44f17c573a2c0ad62c70b21c44b6f |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-NQA-STD/snap/ours_stage_01_TN.pth | 5bb7a9509affb550573c4b95b411e69ba73085a2dd8de19df56cf194ba64c7d0 |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-NQA-STD/snap/ours_stage_02_TC.pth | b2413f9c71832ba3d7f1e00a806880661365ffaa6a2115888ae935627b46d726 |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-NQA-STD/snap/ours_stage_03_DL.pth | 84754d7abb4178f44ac2a9c6f4baf6f748245fa0d41c136b20be4fd9eef81c5f |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-NQA-STD/snap/ours_stage_04_DB.pth | 139e93845d0c72df5d33b3a0619657680d32e7d1a158e44e05e8b2cfde067eb1 |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-NQA-STD/snap/ours_stage_05_DC.pth | aa21fc759550edb9841eb09663a7cfe23d4d0dff98e3fb0bb6a2b67efd4a078a |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-NQA-STD/snap/ours_stage_06_DO.pth | b1a28c0e31bae0621a058e6722eb8fd181652da04005b37ee020105320344dd8 |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-NQA-STD/snap/ours_stage_07_CH.pth | 72089c4367cba224a0cc262ca6c2c98c5ec686f0c4e7fc9d899fa9a18d965b6e |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-NQA-STD/snap/ours_final.pth | 593b2493ceca95cd00e816cfef660798265576ac8eb6be70d71235c0909a5f45 |

### A-NQA-COMP-G0

| Evidence | Value |
| --- | --- |
| Recorded run | /scratch2/faransansj/ours-campaign-20261112/a/runs/A-NQA-COMP-G0 |
| Summary file | summary-2758415.json |
| Summary SHA-256 | 6c07099d144ec73219e4dbd633dfac41780cea884698f37856816a71926e931b |
| Training provenance SHA-256 | adc222e66e519df70da6d32e1482fe8f2588468cd58b292adc59d03d65d22a91 |
| Separate-process reload exact | true |
| Frozen experts unchanged | true |
| Profile | {"code_subdir": "VL-T5/nextqa", "comp_cate": "G0", "dataset": "nextqa", "epochs": 3, "eval_split": "test", "expected_group_segments": 33, "fold": "G0", "has_composition": true, "lr": 0.0001, "m_size": 500, "memory": false, "mode": "expand", "module": "nextqa_ours", "protocol": "nextqa-composition", "router_memory": 62, "scope": "full", "seed": 6666, "tasks": ["CW", "TN", "TC", "DL", "DB", "DC", "DO", "CH"], "train_topk": -1, "valid_topk": -1} |

| Checkpoint path | SHA-256 |
| --- | --- |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-NQA-COMP-G0/snap/ours_stage_00_CW.pth | 62de504a6591e4ceed8056e5f75f62ba351513643173f04387fd43be6baa84ec |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-NQA-COMP-G0/snap/ours_stage_01_TN.pth | 2daf9a2da56526238ae5fec0aa56a756e2f1a956c873f25e686856a9dc3b3650 |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-NQA-COMP-G0/snap/ours_stage_02_TC.pth | 0dd9e8423ca0768cdce86eedcd6d817a2cd7c35fece5a8afc580235990930d59 |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-NQA-COMP-G0/snap/ours_stage_03_DL.pth | 00735618d67cb3690757de1be358493df81875df79148c844c4c6808d62f12fb |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-NQA-COMP-G0/snap/ours_stage_04_DB.pth | 4d6d1797bf429635e708f1d02781a25e4e3a6bee27d89538f230da8e0175a668 |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-NQA-COMP-G0/snap/ours_stage_05_DC.pth | aa2289c2cca255a939d212321b1235a46f3139f1631a5ce232b459e4a046c76d |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-NQA-COMP-G0/snap/ours_stage_06_DO.pth | 0e3dd3fa8d844e2b50dfae1e3b5d8b52b97c0a9870ddefce47d74fe9adf56651 |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-NQA-COMP-G0/snap/ours_stage_07_CH.pth | 48528d23b6c903bfbf741f27acf9c22886053510aa9a3d240b6afa5140a3050e |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-NQA-COMP-G0/snap/ours_final.pth | c55b04f0286cc51593fcb48343b933f1bd53594435e5e677deeaa5dc4501caf9 |

### A-NQA-COMP-G1

| Evidence | Value |
| --- | --- |
| Recorded run | /scratch2/faransansj/ours-campaign-20261112/a/runs/A-NQA-COMP-G1 |
| Summary file | summary-2758418.json |
| Summary SHA-256 | 90f414c6e09e887853a2684f171008113ff3168a3463cc92fb245273ccc46e3a |
| Training provenance SHA-256 | 79d72a1c595af4669bc7ef712bcfffeb220cc535fa499d4fb820abfb7beec5ec |
| Separate-process reload exact | true |
| Frozen experts unchanged | true |
| Profile | {"code_subdir": "VL-T5/nextqa", "comp_cate": "G1", "dataset": "nextqa", "epochs": 3, "eval_split": "test", "expected_group_segments": 33, "fold": "G1", "has_composition": true, "lr": 0.0001, "m_size": 500, "memory": false, "mode": "expand", "module": "nextqa_ours", "protocol": "nextqa-composition", "router_memory": 62, "scope": "full", "seed": 6666, "tasks": ["CW", "TN", "TC", "DL", "DB", "DC", "DO", "CH"], "train_topk": -1, "valid_topk": -1} |

| Checkpoint path | SHA-256 |
| --- | --- |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-NQA-COMP-G1/snap/ours_stage_00_CW.pth | 62de504a6591e4ceed8056e5f75f62ba351513643173f04387fd43be6baa84ec |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-NQA-COMP-G1/snap/ours_stage_01_TN.pth | 6d041212d0ca63c7574934ff1ac53e676cf939d00deae97c4cb8763f18da7a78 |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-NQA-COMP-G1/snap/ours_stage_02_TC.pth | 72ab355a3354d7973e8a01040390ba7dd9598fc7a7593786bf309b3d1c0b48ec |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-NQA-COMP-G1/snap/ours_stage_03_DL.pth | 250f9de349e6e9f1d0c50673dc08453184e7199e413190df197a0285a6ed1f13 |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-NQA-COMP-G1/snap/ours_stage_04_DB.pth | 3f7809efef94304fbe92b51266e9ef98cfcbf9eb767589b3cd561fc7b7bc16b6 |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-NQA-COMP-G1/snap/ours_stage_05_DC.pth | b049b6b337f98e23dd7ca8941bb88d7d4adc295259739bb333bf250e0b705303 |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-NQA-COMP-G1/snap/ours_stage_06_DO.pth | 285ab03e782ad8c10dfe0b2413a736487e6190600917fc729942888620f22b42 |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-NQA-COMP-G1/snap/ours_stage_07_CH.pth | 3f42592be6e0f7003f200eb4bf932e615bdc16764841a904f29f88e6dbca703f |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-NQA-COMP-G1/snap/ours_final.pth | 6ffdaa68a7d7f8a3c9058b248784c0c087733d76427a0f3bf214abfc30bd04c5 |

### A-NQA-COMP-G2

| Evidence | Value |
| --- | --- |
| Recorded run | /scratch2/faransansj/ours-campaign-20261112/a/runs/A-NQA-COMP-G2 |
| Summary file | summary-2758421.json |
| Summary SHA-256 | 4fb4063a55a685c41e0fdb8040d45657569c46d1be5b5662257710c1c9960f54 |
| Training provenance SHA-256 | da5e01ece2b630fb68e5dcc449ffe3af40e55f8605cd6bd5da2cf9044f4562ee |
| Separate-process reload exact | true |
| Frozen experts unchanged | true |
| Profile | {"code_subdir": "VL-T5/nextqa", "comp_cate": "G2", "dataset": "nextqa", "epochs": 3, "eval_split": "test", "expected_group_segments": 33, "fold": "G2", "has_composition": true, "lr": 0.0001, "m_size": 500, "memory": false, "mode": "expand", "module": "nextqa_ours", "protocol": "nextqa-composition", "router_memory": 62, "scope": "full", "seed": 6666, "tasks": ["CW", "TN", "TC", "DL", "DB", "DC", "DO", "CH"], "train_topk": -1, "valid_topk": -1} |

| Checkpoint path | SHA-256 |
| --- | --- |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-NQA-COMP-G2/snap/ours_stage_00_CW.pth | 62de504a6591e4ceed8056e5f75f62ba351513643173f04387fd43be6baa84ec |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-NQA-COMP-G2/snap/ours_stage_01_TN.pth | cd82402eebd913595767654b5e96b6efcdf0760dd977fd32971bc7e5055a2b05 |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-NQA-COMP-G2/snap/ours_stage_02_TC.pth | 5ded6471c89c87eedde047d02b85c241e3467a002f14d72a9da92fcbbf40139a |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-NQA-COMP-G2/snap/ours_stage_03_DL.pth | fb141bf780360dc126eeec822321d6574626d6f07a695e03376f261eb384e037 |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-NQA-COMP-G2/snap/ours_stage_04_DB.pth | a5f4ff5927d8db8594ccfb67eb69bf2902f198bdb7877d6413ba863bbcd8a1bc |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-NQA-COMP-G2/snap/ours_stage_05_DC.pth | 2676c69af239f94119bd6fdc680024999923b7430628fa8460bf9c97b6d04124 |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-NQA-COMP-G2/snap/ours_stage_06_DO.pth | 4379b857e68989027f34c04965c0776a207b0729a9a054f19e23a0554eebe942 |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-NQA-COMP-G2/snap/ours_stage_07_CH.pth | cf209c434afeefa3a78fbb435949e2efc5bae9e2e11062665ff6183f07f87c74 |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-NQA-COMP-G2/snap/ours_final.pth | 7d482d7575bc1906d32dc5b6375b294eb8099bb43d0cf1d2eda0c8fb1eccc314 |

### A-NQA-COMP-G3

| Evidence | Value |
| --- | --- |
| Recorded run | /scratch2/faransansj/ours-campaign-20261112/a/runs/A-NQA-COMP-G3 |
| Summary file | summary-2758424.json |
| Summary SHA-256 | b473b428245e1ff2f9da189f96506de12f4e7a0cf123316be597873499ce1a85 |
| Training provenance SHA-256 | be201129e33a533b0b6408f69bbacc9798bd59c20ddfa4e262a142d0c54413bb |
| Separate-process reload exact | true |
| Frozen experts unchanged | true |
| Profile | {"code_subdir": "VL-T5/nextqa", "comp_cate": "G3", "dataset": "nextqa", "epochs": 3, "eval_split": "test", "expected_group_segments": 33, "fold": "G3", "has_composition": true, "lr": 0.0001, "m_size": 500, "memory": false, "mode": "expand", "module": "nextqa_ours", "protocol": "nextqa-composition", "router_memory": 62, "scope": "full", "seed": 6666, "tasks": ["CW", "TN", "TC", "DL", "DB", "DC", "DO", "CH"], "train_topk": -1, "valid_topk": -1} |

| Checkpoint path | SHA-256 |
| --- | --- |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-NQA-COMP-G3/snap/ours_stage_00_CW.pth | 62de504a6591e4ceed8056e5f75f62ba351513643173f04387fd43be6baa84ec |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-NQA-COMP-G3/snap/ours_stage_01_TN.pth | efcab05a2782c697a70828bae7dd00717494a741557761fc039e64157de17fc1 |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-NQA-COMP-G3/snap/ours_stage_02_TC.pth | 96bfac036ce9d10540b2375a988fcb9f24cd4e0c8db540475e5ddee1c5398ce7 |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-NQA-COMP-G3/snap/ours_stage_03_DL.pth | d94e0a10f1207d1dba5e89aa5250f46963d02c9f29a8c4e547d64a737372555f |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-NQA-COMP-G3/snap/ours_stage_04_DB.pth | 36a8d894f4f94b632ee3da27798b66994643ee84b5f20195e597031a194724ba |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-NQA-COMP-G3/snap/ours_stage_05_DC.pth | 2eea5395382242ccd7acaa6d8f2df08f6bdbd75d05eca4ec5e034de0b4e81513 |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-NQA-COMP-G3/snap/ours_stage_06_DO.pth | b3fc817204015b6a6767a618724f1c091533320357b1b6fa2b337672accf7c39 |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-NQA-COMP-G3/snap/ours_stage_07_CH.pth | 30e9ba58a3613d4ad6088f4209328a8261e4cd7ff579d1875de34944579456fb |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-NQA-COMP-G3/snap/ours_final.pth | 04e4c4e1382d60100edd61742f306f05002fd09e574ad915c1ce1fb1596f0947 |

### A-NQA-COMP-G4

| Evidence | Value |
| --- | --- |
| Recorded run | /scratch2/faransansj/ours-campaign-20261112/a/runs/A-NQA-COMP-G4 |
| Summary file | summary-2758427.json |
| Summary SHA-256 | 038469bdc0f3a3daa4a0729f81f6889c74d9827cc8c12318d8e874907b8a99ba |
| Training provenance SHA-256 | 8d7ea1f880faf9cd4dda790a3b26c6fa95cbc2d577504df2f931712e80900658 |
| Separate-process reload exact | true |
| Frozen experts unchanged | true |
| Profile | {"code_subdir": "VL-T5/nextqa", "comp_cate": "G4", "dataset": "nextqa", "epochs": 3, "eval_split": "test", "expected_group_segments": 33, "fold": "G4", "has_composition": true, "lr": 0.0001, "m_size": 500, "memory": false, "mode": "expand", "module": "nextqa_ours", "protocol": "nextqa-composition", "router_memory": 62, "scope": "full", "seed": 6666, "tasks": ["CW", "TN", "TC", "DL", "DB", "DC", "DO", "CH"], "train_topk": -1, "valid_topk": -1} |

| Checkpoint path | SHA-256 |
| --- | --- |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-NQA-COMP-G4/snap/ours_stage_00_CW.pth | 62de504a6591e4ceed8056e5f75f62ba351513643173f04387fd43be6baa84ec |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-NQA-COMP-G4/snap/ours_stage_01_TN.pth | e864feaf9491c580c110c0ffa86a0f072b38a7da0adff8f91063fd28e0a58954 |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-NQA-COMP-G4/snap/ours_stage_02_TC.pth | 2cdc5763beef56aac81433714bddbf43c2df21eb6ea24254cb313e7f59360c57 |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-NQA-COMP-G4/snap/ours_stage_03_DL.pth | e765ff682be2d3bf06b34408babe1044dfd74cc1b277a9a85cb24cc309a9eea1 |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-NQA-COMP-G4/snap/ours_stage_04_DB.pth | e7f16ee665a2ed7218699e455d75a7ef7500340e403c19e6bc4063240956c9c9 |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-NQA-COMP-G4/snap/ours_stage_05_DC.pth | e36c7cb550d75cbf85e4c23177ee5e5bd0164e5ab3811f54e08b1c6c04b75d63 |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-NQA-COMP-G4/snap/ours_stage_06_DO.pth | d610e914585acdf5ebb3cf9db7f9b3490965af64f48f72100b1134ae08834a73 |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-NQA-COMP-G4/snap/ours_stage_07_CH.pth | 7785b787d828d7812ec01e750822e8576725e5abdf9057a2cfa4a6e2f42125ae |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-NQA-COMP-G4/snap/ours_final.pth | ac4d64693adcbc4f746683c482d4e2509d1f2c4070680107954434ede752992d |

### A-VQA-STD-NOEXP

| Evidence | Value |
| --- | --- |
| Recorded run | /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-STD-NOEXP |
| Summary file | summary-2758634.json |
| Summary SHA-256 | f5f1a4bb3bdb1be4b9f76ace4115db3e8d0f9cedbdba655fb863529c4f1cbe17 |
| Training provenance SHA-256 | dd4e017963340e0fafb3f57bcf4ad02c720458fb8d7a777a542e2cbcfa4fdef4 |
| Separate-process reload exact | true |
| Frozen experts unchanged | true |
| Profile | {"code_subdir": "VL-T5/src", "comp_cate": "G-1", "dataset": "vqav2", "epochs": 3, "eval_split": "test", "expected_group_segments": 50, "fold": null, "has_composition": false, "lr": 0.0001, "m_size": 5000, "memory": false, "mode": "no_expansion", "module": "vqacl_ours", "protocol": "vqav2-standard", "router_memory": 500, "scope": "full", "seed": 66666, "tasks": ["q_recognition", "q_location", "q_judge", "q_commonsense", "q_count", "q_action", "q_color", "q_type", "q_subcategory", "q_causal"], "train_topk": -1, "valid_topk": -1} |

| Checkpoint path | SHA-256 |
| --- | --- |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-STD-NOEXP/snap/ours_stage_00_q_recognition.pth | aa78be82fee56f9c3d59e1629178c5bd7c200908c1c714f69b3349c8a74228e5 |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-STD-NOEXP/snap/ours_stage_01_q_location.pth | 3e194f773847c1f0739ac1aa79fb24ab9895f9b05d4e6f34e897552c2a319636 |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-STD-NOEXP/snap/ours_stage_02_q_judge.pth | caa63a194b30955d2b3940a21ae6e50c1f22c28b62219d78eb9d7084884ccde4 |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-STD-NOEXP/snap/ours_stage_03_q_commonsense.pth | 25bef7d04c177595da94806bdd1230c7c9b49c96fc2b52155ba2f1fdd88608ba |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-STD-NOEXP/snap/ours_stage_04_q_count.pth | 2f0a79f3a7bf34032e1c734925dee7ad3c230c9d1550f8649d87bd3a04244ee6 |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-STD-NOEXP/snap/ours_stage_05_q_action.pth | 74e275bad69907d390f3428a431efbb6e1c76e2c48df04740898a3d4052e4780 |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-STD-NOEXP/snap/ours_stage_06_q_color.pth | c5096c54abd7bd0c2b60191e319414508013afbd6668f5fdaac01bb909cc7811 |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-STD-NOEXP/snap/ours_stage_07_q_type.pth | 0e4890b2bdb49adc7303f6bbeb4ea2b2ca12c5871e6517aee4b0275164646eab |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-STD-NOEXP/snap/ours_stage_08_q_subcategory.pth | 6f5a694ba22d7a999a15d6153885d5421574f5da54a93c64f0ced65fdf3f1ecb |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-STD-NOEXP/snap/ours_stage_09_q_causal.pth | c278bae866cfb3220289a78115e56beabe91b8640a8a86efe4734b9ee4e9db67 |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-STD-NOEXP/snap/ours_final.pth | d4d53c3384b144aedae945891a7bf35e6aff01146f5a64c5c8fcacdebcfa7d8c |

### A-VQA-COMP-G1-NOEXP

| Evidence | Value |
| --- | --- |
| Recorded run | /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-COMP-G1-NOEXP |
| Summary file | summary-2758637.json |
| Summary SHA-256 | e5be175a34bbeb3326ce0f88e1a912c7f0444ad47f43e03d5c40221ab15c8898 |
| Training provenance SHA-256 | 5e0bd07faa116577b239226c7842db243009d1e6805217e3e919703ab4098467 |
| Separate-process reload exact | true |
| Frozen experts unchanged | true |
| Profile | {"code_subdir": "VL-T5/src", "comp_cate": "G1", "dataset": "vqav2", "epochs": 3, "eval_split": "test", "expected_group_segments": 41, "fold": "G1", "has_composition": true, "lr": 0.0001, "m_size": 5000, "memory": false, "mode": "no_expansion", "module": "vqacl_comp_ours", "protocol": "vqav2-composition", "router_memory": 500, "scope": "full", "seed": 66666, "tasks": ["q_recognition", "q_location", "q_judge", "q_commonsense", "q_count", "q_action", "q_color", "q_type", "q_subcategory", "q_causal"], "train_topk": -1, "valid_topk": -1} |

| Checkpoint path | SHA-256 |
| --- | --- |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-COMP-G1-NOEXP/snap/ours_stage_00_q_recognition.pth | aa78be82fee56f9c3d59e1629178c5bd7c200908c1c714f69b3349c8a74228e5 |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-COMP-G1-NOEXP/snap/ours_stage_01_q_location.pth | e356e99efa1248641bb1d12ebfa3ad843d3874033229db6a07c40ca0eac37eca |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-COMP-G1-NOEXP/snap/ours_stage_02_q_judge.pth | bc0fbb88b48f5ff265bce2b793baf4fe48a11fd6ca5c538c276b142ca1c0895b |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-COMP-G1-NOEXP/snap/ours_stage_03_q_commonsense.pth | ddaaf3262ac48e2e63e12af60c89f39f8a6383aefecf53fda94af528bb96d03c |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-COMP-G1-NOEXP/snap/ours_stage_04_q_count.pth | 4c2bc81c1185ea39faa9b1716eabfbf36edc187c49584d56225077e6056bea16 |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-COMP-G1-NOEXP/snap/ours_stage_05_q_action.pth | 8afc8c5360b3be5540c59a8e4f94311e0303ba7b75f2db9a59b96b2728a25654 |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-COMP-G1-NOEXP/snap/ours_stage_06_q_color.pth | 109ee46f31ed6402440ffbcee0fad0eb91d6c9e185fae3faf02cf4a18f4294b6 |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-COMP-G1-NOEXP/snap/ours_stage_07_q_type.pth | 6d201b046c88c76ccfc67bb3b134eaf06949fc2bde2c5d78493e482ebff7d4ed |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-COMP-G1-NOEXP/snap/ours_stage_08_q_subcategory.pth | d0a653389ae43a1ec2ee002a0abfe2d2c1d167ff37835fb46323d20b92a6c28d |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-COMP-G1-NOEXP/snap/ours_stage_09_q_causal.pth | 29a038fc59083ac2bd446a7ea3b27a63d4c69e9a5d257fa7d7a52e8497756949 |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-COMP-G1-NOEXP/snap/ours_final.pth | 006c4429f7f1dc937b3c12672d419c07c47227afdea8b7f52aceb995e5a8b969 |

### A-NQA-STD-NOEXP

| Evidence | Value |
| --- | --- |
| Recorded run | /scratch2/faransansj/ours-campaign-20261112/a/runs/A-NQA-STD-NOEXP |
| Summary file | summary-2758430.json |
| Summary SHA-256 | 8a1f706235658d6299d2dcde716e6d2e0671096e5758b99f63e65abf5cc993ab |
| Training provenance SHA-256 | da0ba20e638eaa44b5b3add6c51200a7c19caa0151c10ee2e14f6e916e7b4d45 |
| Separate-process reload exact | true |
| Frozen experts unchanged | true |
| Profile | {"code_subdir": "VL-T5/nextqa", "comp_cate": "G5", "dataset": "nextqa", "epochs": 3, "eval_split": "test", "expected_group_segments": 40, "fold": null, "has_composition": false, "lr": 0.0001, "m_size": 500, "memory": false, "mode": "no_expansion", "module": "nextqa_ours", "protocol": "nextqa-standard", "router_memory": 62, "scope": "full", "seed": 10, "tasks": ["CW", "TN", "TC", "DL", "DB", "DC", "DO", "CH"], "train_topk": -1, "valid_topk": -1} |

| Checkpoint path | SHA-256 |
| --- | --- |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-NQA-STD-NOEXP/snap/ours_stage_00_CW.pth | cd6916e6737ed32f1c63a9a9c7b029bb7128d9c82effdab97df5e596a040fdf4 |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-NQA-STD-NOEXP/snap/ours_stage_01_TN.pth | d273a2c3bb4b5e37f46fe66951e0b29b4f72e7922ffe5536658e82c251ab5817 |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-NQA-STD-NOEXP/snap/ours_stage_02_TC.pth | df16b0d22901f9b1cc9e785e02dd49401766a7ad1a8237df5c321ddcf3bda922 |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-NQA-STD-NOEXP/snap/ours_stage_03_DL.pth | 7151e688a664be794b5357a3f792014743de906712205f6fb75594b3fbf30178 |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-NQA-STD-NOEXP/snap/ours_stage_04_DB.pth | 9e2bc08ec7cd50e60d4072b75b3084f41994dc216b667e6d554d8ef9887a9561 |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-NQA-STD-NOEXP/snap/ours_stage_05_DC.pth | 51fa2132faf28a19206afef8843eba97c79e9c4ef73b0604df315085f29e320e |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-NQA-STD-NOEXP/snap/ours_stage_06_DO.pth | 05eb743573652bde2e35bb92071c397ffb2b39fd1624acfc6d7310db21c28c2b |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-NQA-STD-NOEXP/snap/ours_stage_07_CH.pth | 5f87039c7e57716c11d7a84552290c7c750d8732391e829148172f7a85c541b8 |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-NQA-STD-NOEXP/snap/ours_final.pth | 583a60e7beb126ceba33d07376ee109a126c2a16fcdee2810bef5ab09883feb7 |

### A-NQA-COMP-G0-NOEXP

| Evidence | Value |
| --- | --- |
| Recorded run | /scratch2/faransansj/ours-campaign-20261112/a/runs/A-NQA-COMP-G0-NOEXP |
| Summary file | summary-2758433.json |
| Summary SHA-256 | 882878ba6e0876940670c3fb81df4aadff5dd0b1da634a450e8a33d89165b9a1 |
| Training provenance SHA-256 | fb2c09f08de38e4bc9133683ad4b1f3b783f40c33c73175c063021ea267638f3 |
| Separate-process reload exact | true |
| Frozen experts unchanged | true |
| Profile | {"code_subdir": "VL-T5/nextqa", "comp_cate": "G0", "dataset": "nextqa", "epochs": 3, "eval_split": "test", "expected_group_segments": 33, "fold": "G0", "has_composition": true, "lr": 0.0001, "m_size": 500, "memory": false, "mode": "no_expansion", "module": "nextqa_ours", "protocol": "nextqa-composition", "router_memory": 62, "scope": "full", "seed": 6666, "tasks": ["CW", "TN", "TC", "DL", "DB", "DC", "DO", "CH"], "train_topk": -1, "valid_topk": -1} |

| Checkpoint path | SHA-256 |
| --- | --- |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-NQA-COMP-G0-NOEXP/snap/ours_stage_00_CW.pth | 260aa3ea352fa7372b323c69447b76d31e2c377659dbc0d0fa45f397ef0f5ccf |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-NQA-COMP-G0-NOEXP/snap/ours_stage_01_TN.pth | 3d79faa03140745b849a5401d01e40110ca58e51a0421c6d281a9f7876dbfb7c |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-NQA-COMP-G0-NOEXP/snap/ours_stage_02_TC.pth | 4fed75c6bc4733ee0e265afd23e5973dcaf369c33ebdb445b1c84e5123b0e0ce |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-NQA-COMP-G0-NOEXP/snap/ours_stage_03_DL.pth | 121fa5eb7d93c0896f13975b55c03c256acc18fa1f74433e94f0ae64cd6381df |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-NQA-COMP-G0-NOEXP/snap/ours_stage_04_DB.pth | 05664f65c01c48a988b119eab4b80310f59abfd4b7e4cc7be397942de9564eca |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-NQA-COMP-G0-NOEXP/snap/ours_stage_05_DC.pth | f701008c90ccacede21b42fd85a27a56f59ced114756c0ed900d73772db6407c |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-NQA-COMP-G0-NOEXP/snap/ours_stage_06_DO.pth | 5da6211dd80f7835700418b57702a01807e2856cf89330efdfea3011c1be6030 |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-NQA-COMP-G0-NOEXP/snap/ours_stage_07_CH.pth | 51343e8804f77e7faca8f0a3dc409d4ab487d98e6a8067226e616397de74896e |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-NQA-COMP-G0-NOEXP/snap/ours_final.pth | 4d981dcff172a2c8c79f0f55d0e15865024071628fac1e7cee4bdbddcee5a27f |

### A-VQA-STD-LR3E4

| Evidence | Value |
| --- | --- |
| Recorded run | /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-STD-LR3E4 |
| Summary file | summary-2758640.json |
| Summary SHA-256 | ae346fac1c7005c4f0dbda0fe8883b8445b0f97c1c25d2da2b242dbd92c35b71 |
| Training provenance SHA-256 | f668332fb68a8baab902f5e901554f552e0e138f6ffc7560161d803335b8d2ad |
| Separate-process reload exact | true |
| Frozen experts unchanged | true |
| Profile | {"code_subdir": "VL-T5/src", "comp_cate": "G-1", "dataset": "vqav2", "epochs": 3, "eval_split": "val", "expected_group_segments": 50, "fold": null, "has_composition": false, "lr": 0.0003, "m_size": 5000, "memory": false, "mode": "expand", "module": "vqacl_ours", "protocol": "vqav2-standard", "router_memory": 500, "scope": "full", "seed": 66666, "tasks": ["q_recognition", "q_location", "q_judge", "q_commonsense", "q_count", "q_action", "q_color", "q_type", "q_subcategory", "q_causal"], "train_topk": -1, "valid_topk": -1} |

| Checkpoint path | SHA-256 |
| --- | --- |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-STD-LR3E4/snap/ours_stage_00_q_recognition.pth | 1c3a461717624d9e12e8f36558b873bee5faaddf89d12c4bae826935c1439ab6 |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-STD-LR3E4/snap/ours_stage_01_q_location.pth | b6fdf6e9a5ee81bb87eb4fde0b9e884c82a422a178c86fc9bd385fc13fd8f9c5 |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-STD-LR3E4/snap/ours_stage_02_q_judge.pth | 9cbba2c25769597a3fe25ad2d54940c2237f807f1795c308311e02e4563476e2 |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-STD-LR3E4/snap/ours_stage_03_q_commonsense.pth | ab305d14b0f8b4e3aec78a0bc248120e73442428992faf94dc1002cda51626f4 |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-STD-LR3E4/snap/ours_stage_04_q_count.pth | 4523e391dd068248e0c8c9d1eb829aac79035a9f1834d8a656b96b2c560b6019 |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-STD-LR3E4/snap/ours_stage_05_q_action.pth | fd051a0ac4bd72b4ddf24fa519de140ed96070ff46ba6c8a88f13e347f1c9042 |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-STD-LR3E4/snap/ours_stage_06_q_color.pth | 38985789b52a451f671b7edf1a2c4a0cca2e1368ac0c5e69c9a130625e8a1018 |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-STD-LR3E4/snap/ours_stage_07_q_type.pth | d0cd77192d99fac314156e1dbef386411a1ff48c778acfafa18777e67da55ce0 |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-STD-LR3E4/snap/ours_stage_08_q_subcategory.pth | 5e58a98d752021ae2160bac99f68e57d50b6655d38a422858eb7dae976120247 |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-STD-LR3E4/snap/ours_stage_09_q_causal.pth | 41e14dbc43f01c875b5db05582422b1b86ae1ae61528158e1d48baf6659ac4e8 |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-STD-LR3E4/snap/ours_final.pth | 19d3e5530ed9d044585f44415df1126a626cd3b5fd37fdd6e4a6da9863e4e62b |

### A-VQA-STD-LR1E3

| Evidence | Value |
| --- | --- |
| Recorded run | /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-STD-LR1E3 |
| Summary file | summary-2758643.json |
| Summary SHA-256 | a0b370365dc26e67901adc0f649d3eb6f8d1ab6c6d3cab223f8bc2f7944f432c |
| Training provenance SHA-256 | fb284d03871afee6ee3329d1e806e81138b8fe0029984963d03e9c3edeeb176b |
| Separate-process reload exact | true |
| Frozen experts unchanged | true |
| Profile | {"code_subdir": "VL-T5/src", "comp_cate": "G-1", "dataset": "vqav2", "epochs": 3, "eval_split": "val", "expected_group_segments": 50, "fold": null, "has_composition": false, "lr": 0.001, "m_size": 5000, "memory": false, "mode": "expand", "module": "vqacl_ours", "protocol": "vqav2-standard", "router_memory": 500, "scope": "full", "seed": 66666, "tasks": ["q_recognition", "q_location", "q_judge", "q_commonsense", "q_count", "q_action", "q_color", "q_type", "q_subcategory", "q_causal"], "train_topk": -1, "valid_topk": -1} |

| Checkpoint path | SHA-256 |
| --- | --- |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-STD-LR1E3/snap/ours_stage_00_q_recognition.pth | 207e02d6d3a78282046b1f6eac3dc583b9e02da943741bc0b5710f1bb237d173 |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-STD-LR1E3/snap/ours_stage_01_q_location.pth | b86cac55d3644dfdb1f3f9a56d3a4109ebba8d8350d5b0f602a1a7fe36e9837f |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-STD-LR1E3/snap/ours_stage_02_q_judge.pth | ff686e5c3c69be87ac8f8d954b0e226444f9bfe1b656d3bdf617f927e6288022 |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-STD-LR1E3/snap/ours_stage_03_q_commonsense.pth | 39d73126137eb63450ea2f56191030ca4f1aba9c01f2b30bdb506b2f1c950d88 |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-STD-LR1E3/snap/ours_stage_04_q_count.pth | 17a5db28fcfdb8902a5e1888dc1a5095e9cd72145b17fe7a125ac80cabf76cfa |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-STD-LR1E3/snap/ours_stage_05_q_action.pth | ca686b5aae68428e16317aa49ddac4368ee98156871f4a16a61eaa11a7b7624d |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-STD-LR1E3/snap/ours_stage_06_q_color.pth | 724f15a2f5f51b0c68787ebdbb1ae21988f03eb9210cffd48ee60e1c53c8985a |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-STD-LR1E3/snap/ours_stage_07_q_type.pth | 68008a439e3a586efcc07eb9a33cad0fc3197ac4e0185663961e12146aa565fd |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-STD-LR1E3/snap/ours_stage_08_q_subcategory.pth | fe33ba1b1d39bb731d676e54fe113ac78e6198bb1b16a71573ae01e9fb516524 |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-STD-LR1E3/snap/ours_stage_09_q_causal.pth | 9f457486ed9af11b86cd4f39c83f3300492e99b4081b508a805658062cba7898 |
| /scratch2/faransansj/ours-campaign-20261112/a/runs/A-VQA-STD-LR1E3/snap/ours_final.pth | 582650c01f1aeeb8d9322bda81bb31343715e02a5b8deb207d22e0e06187ff70 |

## Evaluation provenance links

| Run | Training run | Training provenance SHA-256 | Evaluation SHA-256 | Summary file | Summary SHA-256 |
| --- | --- | --- | --- | --- | --- |
| A-XFER-VQA | A-VQA-STD | afd50a38d924e6c2d5cad7e8f417140146906262c2c856b33324a3d4fd94d6dd | 8648f41779ecbb3431a7607b02e3797b628e342e3857036ad51b2f2b8e4c0137 | evaluation-summary-2757719.json | 3c210a1478b74f22dfb47fb431d8b9ba50ac9ae2999f5dee85a81bcbc60fe46e |
| A-ABL-VQA-STD | A-VQA-STD | afd50a38d924e6c2d5cad7e8f417140146906262c2c856b33324a3d4fd94d6dd | b901758817902dc3a6056ab72914a497a2eb33e9ce4967d3e4b6e3e0b5277bb4 | evaluation-summary-2757723.json | a79c6b9c40798abef6d236ac87673a5e6be7be13bc471f271d9a82650c5f7eab |
| A-ABL-VQA-G1 | A-VQA-COMP-G1 | fc1f93b5a303f7ec1635b252a74e8ad74056a0fe3ace83c0c614e28e1bece199 | 9ec382ab913e9dbb72488c20e3d16c0f1a61b1b201c2c5cc8ebb43f992736a5c | evaluation-summary-2757725.json | b99587c5774ee193dc99d2c69b9328d717a78bd07d2459bf3659820103ccc1d6 |
| A-MEM-VQA-STD | A-VQA-STD | afd50a38d924e6c2d5cad7e8f417140146906262c2c856b33324a3d4fd94d6dd | 678e80fe787c662c6d42f5a88ac595d0e8062c8ba541f42cd5271932703b8708 | evaluation-summary-2757731.json | 9a84447099547a4f7e7286b6731a13a6405989abe0f33fdc8cdd88dfcee8133c |
| A-MEM-VQA-G1 | A-VQA-COMP-G1 | fc1f93b5a303f7ec1635b252a74e8ad74056a0fe3ace83c0c614e28e1bece199 | 837aae6d242ca3b52b74fade810bdf0fe1bcf39b930a3de7fbb3c858b18caf05 | evaluation-summary-2757733.json | ca3df8556c774bcd79682b156cc9fc16a1c1e8f08872f770bed174153649e904 |
| A-XFER-NQA | A-NQA-STD | b747a8d79383cf9fc9363e950db52f68e1cbce7e37054a6a399a0308752da6b9 | bbfd662f8f932247d3b3f3b1526a7bd5ba78aba8136e7603e3dca2afbb0aa51f | evaluation-summary-2758435.json | d7d54f1f083c16a33baebabdc496c67d41239871cdf71078cc738b7797c274a3 |
| A-ABL-NQA-STD | A-NQA-STD | b747a8d79383cf9fc9363e950db52f68e1cbce7e37054a6a399a0308752da6b9 | 781bbd172a37ca90964da88d9be388bb0da2561ee8196b7d3c4eeb2e2f0ebfd1 | evaluation-summary-2758437.json | 85d4b51162a5bdd53c1fc4dce53986e66ddc5dde29dd087b1a850b4001d792fb |
| A-ABL-NQA-G0 | A-NQA-COMP-G0 | adc222e66e519df70da6d32e1482fe8f2588468cd58b292adc59d03d65d22a91 | 4abcdee54ccb74894fb5c1d8bece2b12131ee7cd7e5ea9822e8d31059d241a51 | evaluation-summary-2758439.json | a0392af811e39c601a0d37f0270d416abb9513522138e593c937afb59a52fecf |
| A-MEM-NQA-STD | A-NQA-STD | b747a8d79383cf9fc9363e950db52f68e1cbce7e37054a6a399a0308752da6b9 | 9c837da7ab06dabf806cbccb8baac3f63862ed0b6ed72515d76fb36918c1f8ae | evaluation-summary-2758441.json | 02ce52b04e176b12197fe07f5a6c16f396f7d3704debb3ead248a2c601a05977 |
| A-MEM-NQA-G0 | A-NQA-COMP-G0 | adc222e66e519df70da6d32e1482fe8f2588468cd58b292adc59d03d65d22a91 | 5bfeb820502bdaa1427c2e29636790869f13a1478d2466577ca8df85859fa7b0 | evaluation-summary-2758443.json | e78623ff8dad0b38bfb138642cab8ca67594fb2f7700533fd2573a028d241723 |

## Retained qualitative examples — VQACL supplement Fig.2

First five native ordered standard Recognition IDs and novel G1 Location IDs; no answer-based selection.

Actual campaign ours versus approved no-expansion ablation; not the paper SS/SI-removal baseline or the same pictured examples. Labels are native soft answer labels, not a new correctness metric.

Primary source: [VQACL supplement C.3/Fig.2, physical pp.3–5](https://openaccess.thecvf.com/content/CVPR2023/supplemental/Zhang_VQACL_A_Novel_CVPR_2023_supplemental.pdf). No new inference or answer-based selection.

### standard / q_recognition

| Question ID | Image | Question | Native soft answer labels | Ours | No expansion |
| --- | --- | --- | --- | --- | --- |
| 262148001 | [COCO_val2014_000000262148](http://images.cocodataset.org/val2014/COCO_val2014_000000262148.jpg) | What are the people in the background doing? | {"watching": 1} | skateboarding | skating |
| 262148002 | [COCO_val2014_000000262148](http://images.cocodataset.org/val2014/COCO_val2014_000000262148.jpg) | What is he on top of? | {"picnic table": 1, "skateboard": 0.3, "table": 0.9} | skateboard | skateboard |
| 262162009 | [COCO_val2014_000000262162](http://images.cocodataset.org/val2014/COCO_val2014_000000262162.jpg) | What is the chair made of? | {"leather": 1, "plastic": 0.3} | wood | wood |
| 262162011 | [COCO_val2014_000000262162](http://images.cocodataset.org/val2014/COCO_val2014_000000262162.jpg) | Which room is this? | {"bedroom": 1} | living room | living room |
| 262162026 | [COCO_val2014_000000262162](http://images.cocodataset.org/val2014/COCO_val2014_000000262162.jpg) | What animal print does that chair resemble? | {"cat": 0.3, "dog": 0.6, "leather": 0.3} | fox | tufted |

### novel G1 / q_location

| Question ID | Image | Question | Native soft answer labels | Ours | No expansion |
| --- | --- | --- | --- | --- | --- |
| 263258000 | [COCO_val2014_000000263258](http://images.cocodataset.org/val2014/COCO_val2014_000000263258.jpg) | Where are the people standing? | {"behind fence": 0.6, "dugout": 1} | outside | yes |
| 394608001 | [COCO_val2014_000000394608](http://images.cocodataset.org/val2014/COCO_val2014_000000394608.jpg) | Where is the surfboard? | {"beach": 1, "on beach": 1} | beach | beach |
| 263612005 | [COCO_val2014_000000263612](http://images.cocodataset.org/val2014/COCO_val2014_000000263612.jpg) | Where is the dog laying? | {"carpet": 1, "floor": 1} | on ground | outside |
| 4125001 | [COCO_val2014_000000004125](http://images.cocodataset.org/val2014/COCO_val2014_000000004125.jpg) | What room is this? | {"living": 0.3, "living room": 1} | living | living room |
| 266892003 | [COCO_val2014_000000266892](http://images.cocodataset.org/val2014/COCO_val2014_000000266892.jpg) | Where are the audiences? | {"background": 0.3, "behind fence": 0.3} | on grass | tennis court |

Recovered evidence: `report-A.json`, SHA-256 `0a597b3bf457db22d77afcdfb91fe84efb96e60d9ee664fb0bd905fd44f7352e`.
