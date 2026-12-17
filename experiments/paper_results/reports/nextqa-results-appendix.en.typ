#import "../scripts/cvpr.typ": paper-table, column-band

= Appendix A. Evaluation and Reproducibility <appendix-start>

*What is held out?* In VQACL, a question type is an outer task and a visual concept group is a subtask within it [2, §3]. Standard training presents all combinations. Composition training presents all groups for the first type and withholds the same group from every later type. A Novel test question combines a familiar skill with a familiar group in a way that was not trained. Seen test questions are new questions from the other four groups, not examples from the training set. Within each fold, one final model answers both sets.

*Weighting types, folds and questions.* Standard AP weights all ten VQAv2 [7] or eight NExT-QA [1] types equally. Composition tests omit the first type, which has no held-out examples, leaving nine and seven types, respectively. #link("../sources/pdf_audit/vqas-p1.png")[VQACL Supplement A] specifies six VQAv2 Novel types: location, count, action, color, type and subcategory. Restricting the same calibrated base Q/V answers to these six changes Novel/Seen AP from 45.822/47.290 to 43.813/45.590. The six-type analysis on video has a different purpose: after removing the first type (CW), we additionally exclude the binary type (DB) *from evaluation only*. On video Seen, the four groups within each type are weighted by question count and the result is rounded to two decimal places. We then average types equally and assign equal weight to the five held-out folds. The folds are not repeated seeds. Routing accuracy instead counts correctly assigned questions out of all final-stage test questions.

*Scoring and change over time.* VQAv2 uses soft scores reflecting annotator agreement. On video, the #link("https://github.com/zhangxi1997/VQACL/blob/0906029c56323420a5476714231e200823c4dd50/VL-T5/nextqa/nextqa_data.py")[public evaluator] computes WUPS (0–100). NExT-QA originally scored count and binary answers by exact match [1]. The public evaluator checks CC and CB rather than the loader's DC and DB, so its WUPS branch also scores these types. The #link("../scripts/rescore_nextqa_dc_db.py")[exact-match analysis] separately rescores fixed generated answers. For each earlier type, forgetting compares its best score *before the last stage* with its final score [2, §3.3]. BWT subtracts the score *just after acquisition* from the final score (#link("../sources/pdf_audit/vqas-p3.png")[VQACL Supplement C.2]). Both omit the last type; an intermediate peak can make their magnitudes differ.

*Training and selection.* Only the T5-base text component of the VL-T5-family model [5] uses pretrained weights. Experts freeze that component and train the visual module and LoRA [6] at rank 8 with scale factor 16. A warm expert starts from its predecessor; a cold expert inherits the visual module but resets Q/V LoRA. ER and public SCoT update all weights from the same text initialization. VQAv2 uses region features and has 537,503/23,719/23,461 eligible training/validation/test questions (seed 66666). NExT-QA uses motion features from 16 segments per video and has 37,231/5,289/9,085 questions (standard seed 10; composition seed 6666). Experts train for three passes per available group with AdamW, training batch size 80, evaluation batch size 100 and BF16. The optimizer and schedule restart at group boundaries.

Neither top-1 nor calibration receives a task ID; both use the same experts. During composition calibration, held-out groups after the first type are also absent from validation. We fix the rule using final-stage validation AP before scoring test predictions and apply it retrospectively to earlier stages. Calibrated acquisition and forgetting therefore do not estimate a policy using only information available at each stage. For comparison, QUAD separates question replay, attention distillation and the choice of distillation targets [3, §5, Tables 3–4]. SCoT examines merge components and the scope of merged weights [4, §6, Tables 3 and 5]; its #link("https://static-content.springer.com/esm/chp%3A10.1007%2F978-3-032-37013-6_3/MediaObjects/714158_1_En_3_MOESM1_ESM.pdf")[supplement] examines examples (§3.2) and task order (§4.2). The type, order and component analyses below report our measurements rather than the authors' results.

= Appendix B. Question Types, Held-Out Groups and Task Order <appendix-splits>

*Final scores by type.* Tables B1 and B2 give the #link("../tables/supp_table1_taskwise.csv")[last standard-test row] for four locally evaluated systems at 10⁻⁴. Warm Q/V top-1 returns the router's first choice; calibrated Q/V uses the validation-selected rule on the same bank. Types are listed in forward training order. On VQAv2, calibrated Q/V leads both replay and merging on count and color but trails both on recognition and location. On NExT-QA, calibration gains 1.45 points for current events (TC) but leaves location (DL) unchanged. These are not the 10⁻³ video experiments in Table 6.

#paper-table(
  [Table B1. Final VQAv2 soft scores by question type on the standard test. Warm Q/V top-1 uses the first-ranked expert; Q/V calibrated (cal.) uses a validation-selected rule on the same experts. AP₁₀ averages the ten types equally.],
  (left, right, right, right, right),
  ([Type], [ER], [Public SCoT], [Q/V top-1], [Q/V cal.]),
  widths: (1.40fr, 0.72fr, 0.98fr, 0.97fr, 0.93fr),
  [Recognition], [34.74], [37.11], [30.55], [30.86],
  [Location], [34.17], [34.50], [31.15], [31.31],
  [Judgment], [73.63], [72.93], [70.01], [70.34],
  [Common sense], [71.11], [69.59], [69.62], [69.88],
  [Count], [37.22], [38.01], [41.32], [41.37],
  [Action], [64.18], [64.07], [60.72], [61.52],
  [Color], [50.16], [51.25], [55.47], [55.47],
  [Type], [41.23], [40.84], [36.70], [36.70],
  [Subcategory], [54.94], [54.59], [50.06], [51.60],
  [Causal], [17.05], [13.25], [12.40], [12.40],
  [AP₁₀], [47.843], [47.614], [45.800], [46.145],
) <appendix-type-vqa>

#paper-table(
  [Table B2. Final NExT-QA WUPS by question type on the standard test. Warm Q/V top-1 and Q/V calibrated (cal.) share the same experts. AP₈ averages all eight types equally, including yes/no and count.],
  (left, right, right, right, right),
  ([Type], [ER], [Public SCoT], [Q/V top-1], [Q/V cal.]),
  widths: (1.60fr, 0.72fr, 0.96fr, 0.94fr, 0.88fr),
  [CW Why], [10.25], [12.00], [10.78], [10.92],
  [TN Next event], [8.73], [9.81], [9.05], [9.36],
  [TC Current event], [20.97], [22.92], [18.92], [20.37],
  [DL Location], [34.86], [35.49], [26.12], [26.12],
  [DB Yes/no], [68.94], [67.52], [67.49], [67.41],
  [DC Count], [91.08], [91.69], [91.41], [91.59],
  [DO Other description], [45.74], [48.31], [38.53], [38.67],
  [CH How], [18.41], [15.18], [13.50], [13.50],
  [AP₈], [37.371], [37.866], [34.476], [34.742],
) <appendix-type-video>

#paper-table(
  [Table B3. Novel / Seen AP by held-out group for calibrated warm Q/V. AP averages nine question types on VQAv2 and seven on NExT-QA. The mean weights the five folds equally; group IDs are dataset-specific, not paired across datasets.],
  (left, right, center, right),
  ([Group], [VQAv2], [Group], [NExT-QA]),
  widths: (0.52fr, 1.28fr, 0.60fr, 1.28fr),
  [G1], [44.926 / 47.374], [G0], [41.385 / 39.343],
  [G2], [46.184 / 47.676], [G1], [35.396 / 37.201],
  [G3], [46.929 / 46.878], [G2], [33.602 / 38.110],
  [G4], [45.657 / 47.333], [G3], [37.192 / 36.066],
  [G5], [45.417 / 47.191], [G4], [37.977 / 37.501],
  [Mean], [45.822 / 47.290], [Mean], [37.111 / 37.644],
) <appendix-warm-folds>


*Comparisons within folds.* In the #link("../results/table2_folds.csv")[fold records] for Table B3, video Novel exceeds Seen by 2.042 points in G0 but trails by 4.508 in G2. We compare systems on the same test questions within a fold rather than judging their relative merits from differences between populations. Tables B4 and B5 report the #link("../../../artifacts/sclab3/xattn-o-comp-20261130/composition-baseline-comparison.json")[five fold-level comparisons] underlying Table 7, including all five video folds for public SCoT. Q/V+O trained at 10⁻³ and both baselines at 10⁻⁴, so differences cannot be attributed to the output projection alone.

#colbreak()

#paper-table(
  [Table B4. NExT-QA Novel AP by held-out group. Each pair includes / excludes yes/no (DB): AP₇ / AP₆. Each Δ is calibrated Q/V+O minus the baseline in the same fold, before rounding. Learning rates differed: 10⁻³ for Q/V+O and 10⁻⁴ for both baselines.],
  (left, right, right, right), ([Fold], [Novel AP], [Δ vs. ER], [Δ vs. public SCoT]),
  widths: (auto, 1fr, 1fr, 1fr),
  [G0], [41.47 / 37.78], [−0.01 / +1.52], [+1.38 / +1.61],
  [G1], [39.96 / 34.54], [+1.37 / +1.11], [+0.44 / +0.30],
  [G2], [37.30 / 32.80], [−0.67 / −0.38], [−1.86 / −2.10],
  [G3], [40.57 / 35.91], [−1.07 / −1.39], [−0.74 / −0.81],
  [G4], [43.20 / 38.04], [+0.04 / −0.53], [+1.14 / +0.43],
) <appendix-novel-folds>

#paper-table(
  [Table B5. NExT-QA Seen AP by held-out group. The final models in Table B4 answer test questions about seen combinations. Each pair includes / excludes yes/no (DB). Each Δ is calibrated Q/V+O minus the baseline on the same fold, before rounding.],
  (left, right, right, right), ([Fold], [Seen AP], [Δ vs. ER], [Δ vs. public SCoT]),
  widths: (auto, 1fr, 1fr, 1fr),
  [G0], [43.19 / 38.10], [+1.53 / +1.67], [+1.52 / +1.10],
  [G1], [43.16 / 38.06], [+1.85 / +1.73], [+0.78 / +0.53],
  [G2], [42.50 / 37.54], [+1.26 / +1.26], [+0.64 / +0.45],
  [G3], [40.35 / 35.98], [+0.09 / −0.22], [−0.22 / −0.22],
  [G4], [41.33 / 36.12], [+1.14 / +0.71], [+0.53 / −0.21],
) <appendix-seen-folds>

*Reversing task order.* In the #link("../tables/supp_table5_task_order.csv")[forward and reverse standard tests] (Table B6), reversing the sequence lowers warm VQAv2 top-1 AP by 1.745 and cold video top-1 AP by 9.983. Three complete pairs do not establish robustness to task order across conditions. No verified reverse result is available for warm video experts or for any calibrated reverse run. Dashes do not stand for zero or for a result from another study.

#column-band

#paper-table(
  [Table B6. Standard AP / forgetting by Q/V initialization and task order. Top-1 and calibrated (cal.) use the same experts within each initialization and order. A dash denotes an uncertified result, not zero.],
  (left, left, right, right), ([Dataset], [Q/V policy], [Forward AP / forgetting], [Reverse AP / forgetting]),
  wide: true, placement: top, widths: (0.7fr, 1fr, 1.25fr, 1.25fr),
  [VQAv2], [Cold top-1], [40.112 / 0.336], [40.004 / 0.217],
  [VQAv2], [Cold cal.], [40.633 / 0.299], [—],
  [VQAv2], [Warm top-1], [45.800 / 0.148], [44.055 / −0.073],
  [VQAv2], [Warm cal.], [46.145 / 0.028], [—],
  [NExT-QA], [Cold top-1], [19.962 / 0.542], [9.979 / 0.175],
  [NExT-QA], [Cold cal.], [21.015 / 0.638], [—],
  [NExT-QA], [Warm top-1], [34.476 / 0.282], [—],
  [NExT-QA], [Warm cal.], [34.742 / 0.058], [—],
) <appendix-order>

#paper-table(
  [Table B7. Final NExT-QA WUPS by question type for calibrated Q/V+O on the composition test. Each type is averaged equally across five held-out groups. The gap is Seen − Novel before rounding; the two sets contain different questions.],
  (left, right, right, right), ([Type], [Novel], [Seen], [Gap]),
  widths: (1.9fr, 0.90fr, 0.90fr, 0.95fr),
  [TN Next event], [10.137], [10.396], [+0.259],
  [TC Current event], [22.433], [23.266], [+0.833],
  [DL Location], [33.579], [35.438], [+1.859],
  [DB Yes/no], [68.609], [71.800], [+3.191],
  [DC Count], [90.336], [91.004], [+0.668],
  [DO Other description], [43.888], [46.746], [+2.858],
  [CH How], [14.520], [16.102], [+1.582],
) <appendix-composition-types>

In the #link("../../../artifacts/sclab3/xattn-o-comp/results-report.json")[fold-averaged type scores] (Table B7), Seen exceeds Novel for all seven types, by 0.259 points for next events and 3.191 for yes/no. These differences describe one system on *different* sets of questions. They neither compare systems nor isolate the effect of changing a combination while holding the question fixed.

= Appendix C. Sensitivity to Merging, Memory and Answer Selection <appendix-sensitivity>

*Merge components.* SCoT stores task vectors (C1), weights their merge by layerwise similarity (C2) and projects conflicting directions (C3); the full model also applies depth-dependent stabilization (C4) [4]. Table C1 compares the authors' public merge function with a separate implementation of the equations. Both use our initialization and training data, unlike the author-reported results in #link(<appendix-published>)[Appendix E].

#paper-table(
  [Table C1. Final VQAv2 AP by SCoT merge configuration. Pairs show the public implementation / equation-based reimplementation. C1 stores task vectors; C2 adds similarity weighting, C3 conflict projection, and Full adds depth-based stabilization. Standard AP covers ten types; Novel and Seen cover nine types over five equally weighted folds.],
  (left, right, right, right), ([Modules], [Standard], [Novel], [Seen]),
  widths: (0.85fr, 1.05fr, 1.05fr, 1.05fr),
  [C1], [48.102 / 48.102], [46.520 / 46.520], [48.258 / 48.258],
  [C1+C2], [48.264 / 48.400], [46.088 / 45.974], [47.921 / 47.936],
  [C1+C2+C3], [48.264 / 48.400], [46.088 / 45.974], [47.921 / 47.936],
  [Full], [47.614 / 47.802], [46.406 / 46.865], [47.830 / 47.717],
) <appendix-scot-components>

In the #link("../../../artifacts/yonsei-dc1/scot-remaining/watchdog/analysis.json")[component runs], adding C2 to the public implementation gains 0.162 AP on the standard test but costs 0.432 on Novel. Adding C3 leaves the reported scores unchanged for either implementation. Unchanged scores do not imply that no individual weights were projected. The Full row comes from separate #link("../../../artifacts/yonsei-dc1/scot-full-standard/full-summary-2671705.json")[standard] and #link("../../../artifacts/yonsei-dc1/scot-remaining/composition-full-summary-2684983.json")[composition reference runs]. On video, #link("../../../artifacts/yonsei-dc1/scot-remaining/nextqa-standard-matrix-full-summary-2692484.json")[standard AP] is 37.866 for the public function and 37.545 for the equations. Only the public implementation has five measured composition folds (Novel 40.428, Seen 41.457).

*Replay examples versus router features.* Public SCoT trains a separate model at each VQAv2 replay budget. The #link("../../../artifacts/yonsei-dc1/scot-remaining/watchdog/collected/2697517_23.json")[no-replay control] takes 20,235 updates and gives BWT of −0.379. With 1,000 and 5,000 replay examples, BWT is +1.348 and +2.860, respectively, after 35,532 updates each. The no-replay contrast thus includes a change in update count. In Figure 4, the Q/V curves instead refit the router on prefixes of a fixed cache, without retraining the experts. With #link("../results/figure2_memory_sensitivity.csv")[100, 300 and 500 features per task], warm VQAv2 top-1 AP is 45.486, 45.828 and 45.800, respectively, not a monotonic gain. Video top-1 AP rises from 33.256 with 12 features to 34.476 with 62.

*What the validation rule changes.* Table C2 varies score combination on the same final warm Q/V experts. Validation compares top-1 with 84 rules (sum or mean token score, seven weights, six gate settings); we compare #link("../results/figure3_sensitivity.csv")[three policies] on test. The calibration study was motivated by the observed test loss under raw sum and is not an independent prospective validation. Raw sum adds sequence log probability to the ridge score at unit weight, without a gate. Validation selects the sum with weight 1 and a 0.2 margin on images, and the sum with weight 0.05 and no gate on video.

#paper-table(
  [Table C2. Validation selection and test-time use of the runner-up expert for warm Q/V. Raw sum adds the answer's token log-probability sum to the router score without a gate. Cal. is the validation-selected rule. ΔAP is relative to top-1 on the same split. The last two columns give percentages of *all test questions* for which the system needs a second answer or selects that answer, respectively.],
  (left, left, right, right, right, right),
  ([Dataset], [Rule], [Validation ΔAP], [Test ΔAP], [Need second answer (%)], [Select second answer (%)]),
  wide: true, placement: bottom, widths: (0.8fr, 0.8fr, 1.15fr, 0.75fr, 1.65fr, 1.75fr),
  [VQAv2], [Top-1], [0.000], [0.000], [0.00], [0.00],
  [VQAv2], [Raw sum], [−0.588], [−0.428], [73.03], [16.80],
  [VQAv2], [Cal.], [+0.168], [+0.345], [19.97], [6.94],
  [NExT-QA], [Top-1], [0.000], [0.000], [0.00], [0.00],
  [NExT-QA], [Raw sum], [−1.156], [−0.487], [94.74], [44.22],
  [NExT-QA], [Cal.], [+0.234], [+0.266], [23.81], [5.13],
) <appendix-calibration>

The two ungated video rules differ in the weight given to log probability. Because the runner-up is only called if its combined score could win, this weight affects the second-call rate even without a gate. A call rate is not elapsed time; Table 8 reports measured throughput. These base Q/V results do not measure Q/V+O calibration gains or latency.

#paper-table(
  [Table C3. Replay budget and backward transfer (BWT) for SCoT on the standard VQAv2 test. Budget counts stored replay examples; zero is a separately trained no-replay control. Steps count optimizer updates applied in each implementation. AP and BWT pairs show the public implementation / equation-based reimplementation.],
  (right, right, right, right), ([Replay examples], [Optimizer steps], [Final AP], [Backward transfer]),
  wide: true, widths: (0.9fr, 0.9fr, 1.15fr, 1.15fr),
  [#link("../../../artifacts/yonsei-dc1/scot-remaining/watchdog/collected/2697517_23.json")[0]], [20,235], [44.842 / 44.742], [−0.379 / −0.526],
  [#link("../../../artifacts/yonsei-dc1/scot-remaining/watchdog/collected/2697517_16.json")[1,000]], [35,532], [45.998 / 46.373], [+1.348 / +1.881],
  [#link("../../../artifacts/yonsei-dc1/scot-remaining/watchdog/collected/2697517_17.json")[2,000]], [35,532], [47.143 / 46.926], [+2.363 / +2.148],
  [#link("../../../artifacts/yonsei-dc1/scot-remaining/watchdog/collected/2697517_18.json")[3,000]], [35,532], [47.332 / 46.902], [+2.949 / +2.751],
  [#link("../../../artifacts/yonsei-dc1/scot-remaining/watchdog/collected/2697517_19.json")[4,000]], [35,532], [47.150 / 47.072], [+2.308 / +3.150],
  [#link("../../../artifacts/yonsei-dc1/scot-full-standard/full-summary-2671705.json")[5,000]], [35,532], [47.614 / 47.802], [+2.860 / +2.946],
) <appendix-replay-budgets>

Replay adds 15,297 updates relative to no replay (Table C3); increasing a positive budget from 1,000 to 5,000 adds none. At 35,532 updates, increasing the budget from 3,000 to 4,000 lowers public-implementation AP by 0.182 and raises equation-based AP by 0.170. More updates therefore cannot explain this contrast, and storing additional examples does not move both implementations in the same direction.

= Appendix D. Examples of Generated Answers <appendix-examples>

The #link("../tables/supp_table8_qualitative.csv")[prediction records] contain the first five VQAv2 standard recognition and G1 Novel location questions in loader order. For video, they contain the first question of each type and the first five runner-up switches in order. The following examples illustrate scoring and selection; they do not estimate frequencies within a stratum.

*Answers and partial credit.* For the VQAv2 standard question “Which room is this?” (262162011), “bedroom” earns 1.0. The cold experts and single LoRA answer “living room”; warm top-1 and calibration both answer “bedroom.” For “What is he on top of?” (262148002), all four settings answer “skateboard.” The registered answers include “picnic table” (1.0), “table” (0.9) and “skateboard” (0.3). Their shared answer receives partial credit: binary string agreement cannot reconstruct the type mean.

*Held-out combinations and selection errors.* For the G1 Novel question “Where is the surfboard?” (394608001), both “beach” and “on beach” earn 1.0; all four systems answer “beach.” The video CW question #raw("2403087559_1") asks why a man puts his hands on a woman lying on the floor. The reference is “to massage.” Warm top-1 answers “to get the lady to hold her”; calibration returns the runner-up's “no.” A switch guarantees neither an answer of the right type nor one with the correct meaning. We do not assign a numerical WUPS difference to this example.

= Appendix E. Published Results and Measurement Sources <appendix-published>

#paper-table(
  [Table E1. Author-reported NExT-QA scores, not local measurements. Standard AP and forgetting are from Table 1 in each original paper; Novel and Seen AP are the means printed in its Table 2. ER is a baseline reported by Zhang et al.; the other rows are the authors' own methods.],
  (left, right, right, right, right),
  ([Source and method], [Std. AP], [Std. forgetting], [Novel AP], [Seen AP]),
  widths: (1.53fr, 0.71fr, 1.04fr, 0.85fr, 0.85fr),
  [Zhang et al. [2], ER], [30.55], [4.91], [32.20], [34.02],
  [Zhang et al. [2], VQACL], [32.27], [3.00], [34.22], [34.82],
  [Marouf et al. [3], QUAD], [31.70], [2.91], [33.21], [34.62],
  [Patel et al. [4], SCoT], [32.28], [−1.90], [33.94], [34.24],
) <appendix-literature>

Table E1 transcribes the #link("../../../papers/Zhang_VQACL_A_Novel_Visual_Question_Answering_Continual_Learning_Setting_CVPR_2023_paper.pdf")[original VQACL tables], #link("../../../papers/2502.04469v2-QUAD.pdf")[QUAD v2], and SCoT #link("../sources/pdf_audit/scot-p10.png")[Table 1] and #link("../sources/pdf_audit/scot-p11.png")[Table 2]. QUAD and SCoT quote a VQACL video row of 30.86 standard, 33.85 Novel and 34.35 Seen, different from the original. Averaging the five displayed Novel scores in VQACL and QUAD also gives 34.320 and 33.608 rather than the printed 34.22 and 33.21. Table E1 retains the printed means. The #link("../sources/source_discrepancies.md")[version and arithmetic comparison] is not an independent replication. Naming the same metric and question types does not establish identical test items or evaluator behavior. CL-MoE's LLaVA-based VQA [8], SMoLoRA's instruction following [9] and SEMA's ViT classification [10] differ in training scope and evaluation units; their scores do not belong in this comparison.

*Sources for the measured results.* Tables 1–2 use #link("../results/run_metrics.csv")[stage-matrix summaries]; Table 3 compares #link("../tables/table3_ablation.csv")[initializations and inference policies]. Table 4 uses #link("../results/task_routing_retention.csv")[per-type assignments and switches] and #link("../tables/supp_table3_routing.csv")[expert-assignment controls]. For the standard video comparisons in Tables 5–6, records cover the #link("../../../artifacts/yonsei-dc1/xattn-o-lr1e3-20261127/experiment-plan.md")[structural design], #link("../../../artifacts/yonsei-dc1/xattn-o-lr1e3-20261127/evaluation/result-2985411/validation-selection.json")[validation rule], #link("../../../artifacts/yonsei-dc1/xattn-o-lr1e3-20261127/evaluation/result-2985411/comparison.json")[stage- and type-level scores] and #link("../../../artifacts/yonsei-dc1/xattn-o-lr1e3-20261127/native-certificate.json")[reloaded final predictions]. Table 7 uses the within-fold comparisons in #link(<appendix-splits>)[Appendix B]. Table 8 reports #link("../tables/table4_efficiency.csv")[batched throughput] and the call counts analyzed in #link(<appendix-sensitivity>)[Appendix C].

*Scope of the learning-rate comparisons.* In the #link("../../../artifacts/yonsei-dc1/first-task-cw-lr-20261126/report.md")[CW-only Q/V validation run], WUPS was 10.566, 11.626 and 12.574 at 10⁻⁴, 3×10⁻⁴ and 10⁻³. A separate full VQAv2 sequence had validation AP of #link("../../../artifacts/yonsei-dc1/ours-campaign/summary-2757546.json")[41.186], #link("../../../artifacts/yonsei-dc1/ours-campaign/summary-2758640.json")[45.286] and #link("../../../artifacts/yonsei-dc1/ours-campaign/summary-2758643.json")[47.945] at those rates. Only the lowest-rate initialization was confirmed cold; the others were configured as cold but were not fully verified. Test scores are unavailable at the two higher rates. In the follow-up standard video experiment, Q/V+O validation selected sum aggregation, weight 0.1 and margin 0.2, calling the runner-up for 17.91% of *validation* questions. This is not the base rule in Table C2. The video composition tests have no Q/V-only control at the same learning rate and hardware; VQAv2 has no paired warm Q/V versus Q/V+O test. The controlled structural difference in Table 5 therefore does not extend to those settings.
