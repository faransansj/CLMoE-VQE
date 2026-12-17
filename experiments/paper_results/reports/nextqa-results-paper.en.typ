#import "../scripts/cvpr.typ": paper, paper-table, column-band

#show: paper.with(
  [Acquisition and Retention in Task-Specific Experts for Continual Visual Question Answering],
  [Abstract],
  [
    A model that forgets little need not answer well: it may have learned little in the first place. We track question types from acquisition to the end of training on VQAv2 and NExT-QA, comparing task-specific low-rank experts with experience replay and weight merging. On VQAv2, the experts average 46.036 points at acquisition and 46.145 at the final stage when the rule selected on final validation data is applied retrospectively. Replay falls from 50.221 to 47.843 but still finishes ahead. On standard NExT-QA, adding output adapters to decoder cross-attention improves acquisition under a fixed routing rule, despite a small increase in forgetting. Across five held-out concept groups, the extended expert system outperforms both reference systems on average for seen combinations, but falls between them on novel combinations. The latter comparison is between trained systems at different learning rates, not an isolated effect of the output adapter.
  ],
  lang: "en",
  appendix: include "nextqa-results-appendix.en.typ",
)

= Introduction

Suppose a model learns to count objects and then learns to name their colors. If its counting score never changes, it records no forgetting, even if it counted poorly from the outset. A model that learns to count well and later misses a few questions can still finish ahead. Neither observation tells us whether the model can count a kind of object it previously encountered only in color questions. VQACL tests this distinction by withholding combinations of question types and visual concepts [2]. Figure 1 shows one such split: the model has seen objects in group G2 and has answered counting questions (DC), but has never had to count objects in G2.

#figure(
  image("figures/fig1-problem.svg", width: 100%),
  numbering: none, supplement: none, gap: 4pt,
  caption: [Figure 1. Training coverage on NExT-QA. Standard training uses all five concept groups for every question type. In the illustrated compositional split, only the first type (CW) sees G2 during training.],
)

Task-specific experts let us examine these distinctions directly. Each new question type receives its own expert, and later training leaves earlier experts' weights unchanged. Their answers can nevertheless change at the system level: as the bank grows, a different expert can win the same question. Conversely, a system that updates shared weights can improve on an earlier type. We therefore follow each type from the stage when it is first learned to the last stage, rather than treating forgetting as a proxy for final answer quality.

We make three comparisons. First, we trace when gaps between experts, replay and weight merging arise. On VQAv2, replay acquires types at a higher score than the experts; on NExT-QA, merging starts below the experts but overtakes them through backward transfer. Second, we distinguish training a better expert from selecting a better answer among existing experts. Third, we extend the trained projections in video QA and ask whether the resulting standard-test gain carries over to withheld combinations. The strongest evidence for the structural change comes from the matched standard experiment; the composition experiment tests the resulting systems on the same questions.

= Related Work

*Continual and compositional VQA.* VQAv2 concerns images [7], and NExT-QA concerns events in videos [1]. Zhang et al. [2] organize both datasets into a sequence of question types, with visual concept groups nested within each type. They learn sample-specific representations and shared prototypes separately for questions and visual inputs. We adopt their evaluation setting, not their representation learner. SMoLoRA distinguishes another pair of failures: a model can identify the visual content correctly but ignore the instructed response format. It routes separate LoRA components for visual understanding and instruction following in continual visual instruction tuning [9]. Here the held-out unit is a combination within one dataset, not an instruction format or dataset.

*Reusing previous tasks.* Experience replay (ER) retains labeled examples for later training [2]. To counter answers drawn from the most recent task's vocabulary, QUAD pairs old questions with current visual inputs and distills response distributions and attention from the earlier model [3]. SCoT instead computes task-specific weight changes relative to initialization and merges them into one model, weighting by layerwise agreement and adjusting conflicting directions [4]. Such updates can improve answers to earlier questions. Following the stage-level analyses in QUAD and the backward-transfer analysis in SCoT, we report acquisition and subsequent change alongside the final average.

*Expert selection.* CL-MoE combines task- and instance-level routing in LLaVA feed-forward layers, uses these assignments in momentum updates, and infers task identity at test time [8]. SEMA expands a pretrained vision transformer's adapters when a layer detects a shift in its inputs; a router mixes adapter outputs for class-incremental image classification [10]. We instead keep one expert per type so that we can vary the training of a new expert independently of answer selection. The backbones and evaluation tasks in CL-MoE, SMoLoRA and SEMA differ from ours; we compare their design choices, not their scores.

= Continual VQA Setting

== Tasks and held-out combinations

Each task introduces one question type. Task boundaries are known in training; within a task the model encounters five visual concept groups in sequence [2]. At test time it generates a short answer without a type or group ID. The standard protocol trains on all groups for every type (Figure 1, left). In a compositional fold, only the first type sees all groups; every later type omits the same group (right). Test questions from the omitted group form the *Novel* set; those from the other four form the *Seen* set. Both contain new questions. We omit the first type from both because it has no novel combinations. Each of the five folds holds out a different group and evaluates one final model on both sets. We compare systems within a set, since Novel and Seen contain different questions.

The VQAv2 sequence is recognition, location, judgment, common sense, count, action, color, type, subcategory and causal questions. On NExT-QA we follow the #link("../sources/pdf_audit/vqas-p2.png")[published type definitions]: why (CW), next event (TN), current event (TC), location (DL), yes/no (DB), count (DC), other description (DO) and how (CH).

== Acquisition, retention and scoring

A column of the stage-by-type score matrix follows one question type over training. *Acquisition* averages the diagonal: each type's score just after the model learns it. *Final average performance* (AP) averages the last row, weighting types equally. *Backward transfer* (BWT) averages the final score minus the acquisition score for each earlier type. *Forgetting* averages the best score from acquisition through the penultimate stage minus the final score [2, 4]. Both changes exclude the final type. An intermediate peak makes forgetting distinct from negative BWT; forgetting is negative if final scores exceed earlier peaks on average.

For VQAv2, each generated answer receives a soft score based on annotator agreement. For NExT-QA, we use the public VQACL evaluator's Wu–Palmer similarity score (WUPS, 0–100). The original NExT-QA protocol uses exact match for count and binary questions [1], but the public code checks for #raw("CC") and #raw("CB"), whereas the loader returns DC and DB. Both therefore receive WUPS in our primary results. We rescore fixed predictions separately with exact match.

Standard NExT-QA AP₈ covers all eight types; AP₇ excludes DB (8,590 remaining questions). Composition tests omit CW, giving AP₇ with DB and AP₆ without it. Within a video Seen fold, scores for the four groups are weighted by question count within type and rounded to two decimals. We then average types equally within Novel and Seen separately, and give each fold equal weight. These denominators differ from the question-level denominator for routing accuracy (Appendix A).

= Method

== Training task-specific experts

A VL-T5-family encoder–decoder [5] generates an answer from a question and visual features. Only the text backbone uses pretrained T5-base weights; the visual modules are initialized separately. Each expert freezes the shared text backbone and stores its own visual module and low-rank adaptation weights (LoRA [6]). LoRA adds the product of two low-rank matrices to a frozen linear projection.

A *warm* expert starts from the preceding expert's adaptation weights; only the new copy is updated (Figure 2). The *cold* control inherits the visual module but reinitializes the query and value (Q/V) adapters. A non-expanding control updates a single LoRA throughout the sequence.

#figure(
  image("figures/fig2-method.svg", width: 100%),
  numbering: none, supplement: none, gap: 4pt,
  caption: [Figure 2. Training and selecting task-specific experts. A warm start copies the previous expert; only the new expert is updated. At inference, the top-ranked expert answers first. The calibrated rule requests a second answer only if it can win. In a Q/V+O bank, both experts have output adapters.],
)

The base expert adapts 72 Q/V projections across encoder and decoder self-attention and decoder cross-attention (12 layers in each stack). Reading different inputs is one way to adapt an answer; changing how the decoder transforms what it reads is another. The extended video expert (Q/V+O) therefore adds LoRA to the output projection of each of the 12 decoder cross-attention layers. Key projections and self-attention outputs remain unchanged. At rank 8 and scale factor α = 16, the change raises the LoRA count per expert by 16.7%, from 884,736 to 1,032,192 parameters. Including visual modules, Q/V and Q/V+O train 2,466,048 and 2,613,504 parameters per stage, respectively. Eight stored experts require 19,728,384 and 20,908,032 parameters, excluding the shared backbone.

== Selecting an answer without a task ID

We fit a task-balanced ridge-regression router to detached visual and question features. The top-ranked expert generates an answer first. The *top-1* policy returns it. The *calibrated* policy adds a weighted sum or mean of answer-token log probabilities to the ridge score. An optional gate considers the runner-up only if the ridge-score margin is below a threshold. Even without a gate, the second expert generates an answer only if it could overtake the first on the combined score. Both policies use greedy decoding with a limit of 20 tokens. Selecting the runner-up's answer is distinct from calling it (Table 8).

We compare policies on the same trained experts. At the last stage, we select among top-1 and 84 combination rules (two aggregations, seven weights and six gate settings) by type-averaged validation score, breaking ties in favor of fewer second calls. Composition validation excludes the held-out group after the first type. We fix one rule per split before evaluating the test predictions and apply it retrospectively to earlier stages. Thus calibrated acquisition and forgetting describe a fixed final-validation rule, not an online policy chosen anew at each stage. Appendix C compares the selected and fixed rules.

= Experiments

== Experimental setup

VQAv2 uses Faster R-CNN region features and the Karpathy split. The public loader yields 537,503 training, 23,719 validation and 23,461 test questions. Standard and composition runs (G1–G5) use seed 66666. Composition normally averages nine types; for comparison with #link("../sources/pdf_audit/vqas-p1.png")[VQACL Supplement A], we also average location, count, action, color, type and subcategory. NExT-QA has 37,231 training, 5,289 validation and 9,085 test questions for free-form generation. Each video supplies 2,048-dimensional motion features from 16 segments. Eighty visual concepts form five groups of 16 (G0–G4). The standard seed is 10; all composition folds use seed 6666. These folds vary the concepts withheld, not the random seed.

All systems start from the same generator architecture and pretrained text weights. Vanilla updates all weights sequentially without replay. ER ports the replay routine from the public QUAD code to our model and loader; it updates all weights without distillation. *Public SCoT* applies the authors' released merge function to our full-weight training runs. Its scores are local measurements, not the published results; Appendix C compares a separate implementation of the paper's equations. ER and public SCoT retain references to at most 5,000 VQAv2 or 500 NExT-QA replay examples. Experts do not replay labeled answers but retain up to 500 or 62 router features per task, respectively.

Experts make three passes over each available group using AdamW, batch sizes of 80 for training and 100 for evaluation, a warmup fraction of 0.1, gradient-norm clipping at 5 and BF16. The optimizer and schedule restart at group boundaries. The base learning rate is 10⁻⁴; the follow-up video experiments use 10⁻³ for experts. In the follow-up *standard* comparison, Q/V and Q/V+O receive the same minibatches, sampled target answers and learning rates at each of 1,449 updates (120 passes across 40 groups). We hold top-1 routing fixed to isolate the output adapter. ER and public SCoT also use 10⁻³ but take 2,385 updates with replay. In *composition*, experts use 10⁻³ and the baselines use 10⁻⁴; ER trains on an RTX 3090, public SCoT and Q/V+O on an L40S. Those scores compare trained systems rather than isolating the adapter.

== Main results: acquisition and retention

At the base learning rate, calibrated Q/V forgets less than ER on VQAv2 (0.028 vs. 2.671) but finishes 1.698 points behind it. Yet the same experts outperform Vanilla on both standard tests (Table 1). Table 2 traces the differences back to acquisition.

#paper-table(
  [
    Table 1. Standard and compositional benchmarks. Base learning rate: 10⁻⁴. VQAv2 uses VQA soft scores (10 standard / 9 compositional types); NExT-QA uses WUPS (8 / 7). Novel and Seen AP average five folds. Forgetting is measured on the standard test. Both Q/V policies use the same warm experts; cal. = calibrated.
  ],
  (left, left, right, right, right, right),
  ([Dataset], [System], [Standard AP ↑], [Forgetting ↓], [Novel AP ↑], [Seen AP ↑]),
  wide: true, widths: (1fr, 1.2fr, 1fr, 1fr, 1fr, 1fr),
  [VQAv2], [Vanilla], [44.595], [6.662], [44.842], [45.983],
  [VQAv2], [ER], [47.843], [2.671], [47.027], [48.580],
  [VQAv2], [public SCoT], [47.614], [0.193], [46.406], [47.830],
  [VQAv2], [Q/V top-1], [45.800], [0.148], [45.631], [47.143],
  [VQAv2], [Q/V cal.], [46.145], [0.028], [45.822], [47.290],
  [NExT-QA], [Vanilla], [33.743], [6.695], [37.078], [38.396],
  [NExT-QA], [ER], [37.371], [3.332], [40.569], [40.935],
  [NExT-QA], [public SCoT], [37.866], [−0.903], [40.428], [41.457],
  [NExT-QA], [Q/V top-1], [34.476], [0.282], [36.609], [37.380],
  [NExT-QA], [Q/V cal.], [34.742], [0.058], [37.111], [37.644],
)

Reading the diagonal of Figure 3 gives a different type's acquisition score at each stage. Reading one column instead follows the same type: recognition on VQAv2 falls from 35.58 to 34.74 under ER, whereas calibrated Q/V moves from 30.36 to 30.86. The experts preserve their initial score without reaching ER's starting point. Differences between adjacent row means are not forgetting: ER's second-stage mean of 34.97 includes both recognition (33.93) and newly learned location (36.01).

#paper-table(
  [Table 2. Acquisition and retention on standard tests. Acquisition averages the diagonal; final AP averages the last row. Forgetting and backward transfer exclude the last type. Calibrated Q/V (cal.) applies the final validation rule retrospectively.],
  (left, left, right, right, right, right),
  ([Dataset], [System], [Acquisition ↑], [Final AP ↑], [Forgetting ↓], [Backward transfer ↑]),
  wide: true, widths: (0.92fr, 1.18fr, 1fr, 0.9fr, 1fr, 1.2fr),
  [VQAv2], [Vanilla], [50.402], [44.595], [6.662], [−6.452],
  [VQAv2], [ER], [50.221], [47.843], [2.671], [−2.642],
  [VQAv2], [public SCoT], [45.040], [47.614], [0.193], [+2.860],
  [VQAv2], [Q/V cal.], [46.036], [46.145], [0.028], [+0.121],
  [NExT-QA], [Vanilla], [38.699], [33.743], [6.695], [−5.664],
  [NExT-QA], [ER], [40.183], [37.371], [3.332], [−3.214],
  [NExT-QA], [public SCoT], [31.990], [37.866], [−0.903], [+6.716],
  [NExT-QA], [Q/V cal.], [34.645], [34.742], [0.058], [+0.111],
)

#figure(
  image("figures/fig3-heatmap.svg", width: 100%),
  numbering: none, supplement: none, gap: 4pt,
  caption: [Figure 3. VQAv2 standard test scores by training stage. Outlines mark acquisition; blank gray cells are unavailable, not zero. Avg is the unweighted mean over question types learned so far. Panel (b) applies the final-stage validation rule retrospectively. The #link("../figures/figure1_performance_heatmap.svg")[archived heatmap] also shows Vanilla and public SCoT.],
)

Both ER and Vanilla acquire VQAv2 types at over 50 points on average, but ER loses less. On NExT-QA, ER also starts ahead of calibrated Q/V. Public SCoT instead starts below Q/V at 31.990 and improves earlier types by 6.716 points on average. The replay advantage is already present at acquisition; the merging advantage develops later.

== Ablations: initialization and answer selection

Warm and cold top-1 use the same routing rule. Copying Q/V raises standard AP by 5.688 points on images and 14.514 on video (Table 3). On video, cold experts (19.962) even trail a single continuously updated LoRA (24.716); warm experts (34.476) exceed it. Expansion alone does not explain the gain.

#paper-table(
  [Table 3. Q/V initialization and answer selection. Each pair is VQAv2 / NExT-QA. AP and forgetting use the standard test; Novel AP averages five folds over 6 / 7 types. Single LoRA has only one fold per dataset. Cal. = calibrated; raw sum adds unscaled sequence log probability to the ridge score without a margin gate.],
  (left, right, right, right),
  ([Setting], [Standard AP ↑], [Forgetting ↓], [Novel AP ↑]),
  wide: true, widths: (1fr, 1fr, 1fr, 1fr),
  [Single LoRA], [36.624 / 24.716], [10.372 / 11.789], [—],
  [Cold top-1], [40.112 / 19.962], [0.336 / 0.542], [35.570 / 7.712],
  [Cold cal.], [40.633 / 21.015], [0.299 / 0.638], [36.820 / 9.643],
  [Warm top-1], [45.800 / 34.476], [0.148 / 0.282], [43.599 / 36.609],
  [Warm cal.], [46.145 / 34.742], [0.028 / 0.058], [43.813 / 37.111],
  [Warm raw sum], [45.372 / 33.988], [0.158 / −0.012], [43.119 / 35.709],
)

The last three rows of Table 3 instead hold the warm experts fixed. Validation calibration improves on top-1 for both datasets, but adding the unweighted log-probability sum with no gate (*raw sum*) reduces AP. Generating another answer is not itself beneficial. Table C2 distinguishes generating that answer from returning it.

Table 4 disables calibration and varies only the information used to assign an expert. Questions alone identify types about as accurately as joint features; vision alone yields below 14% route accuracy on either dataset. All experts still see *both* vision and question when answering: this is not a blind-QA test. Even supplying the true type, which is unavailable in deployment, adds only 0.474 AP on video and leaves a gap to ER. The expert for a question's type need not be the one that happens to give the best answer.

#place.flush()
#paper-table(
  [Table 4. Router input versus answer quality. Same warm Q/V experts, standard test. AP averages types; route accuracy (Acc., %) counts final-stage questions assigned to the expert for their true type.],
  (left, right, right, right, right),
  ([Router input or rule], [VQAv2 AP], [Acc. (%)], [NExT-QA AP], [Acc. (%)]),
  widths: (1.44fr, 1fr, 0.85fr, 1.15fr, 0.85fr),
  [Question + vision], [45.800], [89.32], [34.476], [91.01],
  [Question only], [45.871], [89.67], [34.544], [92.00],
  [Vision only], [32.849], [13.54], [19.959], [13.77],
  [Random], [29.867], [10.00], [19.088], [11.98],
  [True task ID], [46.058], [100.00], [34.950], [100.00],
)
#colbreak()


== Adaptation scope on standard NExT-QA

The two top-1 rows in Table 5 isolate the output adapter. At 10⁻³, with training order and routing fixed, acquisition rises from 38.525 to 38.918. Forgetting also rises (0.124 to 0.250), but final AP₈ gains 0.283 points, or 0.263 with DB excluded. The structural gain comes from better acquisition, not less forgetting.

#column-band

#paper-table(
  [
    Table 5. Adaptation scope and policy on standard NExT-QA. All systems use a learning rate of 10⁻³. AP₈ averages WUPS over all types; AP₇ excludes DB. Compare the top-1 rows to isolate the output adapter. Cal. = calibrated.
  ],
  (left, right, right, right, right, right),
  ([System / policy], [AP₈ ↑], [AP₇ ↑], [Acquisition ↑], [Forgetting ↓], [Backward transfer ↑]),
  wide: true, placement: top, widths: (1.3fr, 0.75fr, 0.75fr, 1fr, 1fr, 1.2fr),
  [ER], [36.493], [31.823], [39.960], [3.962], [−3.962],
  [public SCoT], [37.841], [33.508], [37.008], [−0.139], [+0.953],
  [Q/V top-1], [38.443], [33.228], [38.525], [0.124], [−0.094],
  [Q/V cal.], [38.615], [33.426], [38.521], [0.004], [+0.107],
  [Q/V+O top-1], [38.726], [33.491], [38.918], [0.250], [−0.220],
  [Q/V+O cal.], [#strong[38.830]], [#strong[33.607]], [38.866], [0.092], [−0.040],
)

Selecting a separate policy for each bank gives gains of 0.216 AP₈ and 0.181 AP₇ for Q/V+O over Q/V; this contrast includes both the adapter and the policy. On Q/V+O alone, calibrating the policy adds 0.104 AP₈ and 0.116 AP₇. The latter gain reverses its ordering with public SCoT: excluding DB, top-1 trails by 0.017 points and calibration leads by 0.099.

#paper-table(
  [
    Table 6. Sources of the standard NExT-QA gap. Final WUPS by question type. Δ is calibrated Q/V+O minus public SCoT; Δ / 8 gives the type’s contribution to the AP₈ gap in Table 5.
  ],
  (left, right, right, right, right),
  ([Question type], [Test items], [public SCoT], [Q/V+O calibrated], [Δ]),
  widths: (1.6fr, 0.84fr, 0.88fr, 1.05fr, 0.85fr),
  [CW Why], [3,333], [11.977], [13.041], [+1.064],
  [TN Next event], [1,399], [8.883], [10.720], [+1.837],
  [TC Current event], [1,165], [21.137], [23.966], [+2.828],
  [DL Location], [482], [33.663], [31.804], [−1.859],
  [DB Yes/no], [495], [68.173], [75.394], [+7.221],
  [DC Count], [365], [91.794], [91.726], [−0.068],
  [DO Other description], [672], [50.158], [47.239], [−2.919],
  [CH How], [1,174], [16.943], [16.753], [−0.190],
)

DB accounts for just 495 of 9,085 test questions but one eighth of AP₈. Its 7.221-point advantage contributes 0.903 points of the 0.989 gap between calibrated Q/V+O and public SCoT (Table 6). The other types contribute a net 0.087: the 2.828-point gain on current events largely offsets a 2.919-point deficit on other descriptions. This decomposition explains the *system* gap, not the gain from adding O alone. During the last task (CH), public SCoT gains 5.753 on other descriptions and 3.629 on location; the experts change by +0.009 and −0.046. For CH itself the final gap is entirely an acquisition difference.

*Scoring and learning rate.* The DB advantage persists under exact match. After normalizing case and whitespace, we compared fixed answers to the primary and additional public references. Calibrated Q/V+O and public SCoT exactly match 356 and 321 of 495 DB answers, respectively; on DC, they match 160 and 162 of 365. Excluding DB and replacing only DC WUPS with exact match reduces the seven-type gap from +0.099 to +0.031 points. Nor does matching the learning rate mean that it suits both systems equally well. Raising it from 10⁻⁴ to 10⁻³ lowers ER's standard AP₈ from 37.371 to 36.493 but raises calibrated Q/V from 34.742 to 38.615. Excluding DB, calibrated Q/V+O (33.607) leads public SCoT at 10⁻³ but trails its score at 10⁻⁴ (33.630) by 0.023.

== Generalization to held-out combinations

The population of types matters even for fixed answers: calibrated base Q/V scores 45.822 on nine VQAv2 Novel types (Table 1) but 43.813 on the six types used for literature comparisons (Table 3); the ordering of G4 and G5 also reverses. On video, Table 7 compares systems on the same questions separately for Novel and Seen. With DB included, calibrated Q/V+O leads ER by 1.173 and public SCoT by 0.650 on Seen. The mean remains higher than both baselines without DB or with top-1 routing. Unlike the structural contrast, this comparison does not match learning rates.

#paper-table(
  [
    Table 7. NExT-QA on held-out and seen combinations. AP₇ excludes the first type (CW); AP₆ also excludes DB. Each fold uses one final model for both sets; all five folds have equal weight. Base learning rates differ by system.
  ],
  (left, right, right, right, right, right),
  ([System / policy], [Base learning rate], [Novel AP₇], [Novel AP₆], [Seen AP₇], [Seen AP₆]),
  wide: true, widths: (1.5fr, 1.25fr, 1fr, 1fr, 1fr, 1fr),
  [ER], [10⁻⁴], [#strong[40.569]], [35.751], [40.935], [36.128],
  [public SCoT], [10⁻⁴], [40.428], [#strong[35.928]], [41.457], [36.828],
  [Q/V+O top-1], [10⁻³], [40.424], [35.727], [41.974], [37.039],
  [Q/V+O calibrated], [10⁻³], [40.500], [35.816], [#strong[42.107]], [#strong[37.159]],
)

On Novel, calibrated Q/V+O (40.500) lies between ER (40.569) and public SCoT (40.428). Removing DB leaves it between the two, but now it leads ER by 0.064 and trails public SCoT by 0.112. We find no consistent advantage on held-out combinations; this is not a test of equivalence. The identity of the withheld group matters, too: with DB included, the experts lead public SCoT on Novel by 1.38 in G0 but trail by 1.86 in G2 (Table B4). They lead on Seen in both folds (Table B5). For calibrated Q/V+O, every type averages higher on Seen than on Novel (Table B7), but these are different questions. Appendix B examines task order; Appendix D gives example answers.

Higher Seen AP does not imply greater benefit from subsequent training. Over five folds and seven types, calibrated Q/V+O records BWT of +0.072 on Novel and +0.024 on Seen, compared with +7.825 and +8.544 for public SCoT.

== Inference cost and memory budgets

Calibrating the same base Q/V experts adds 0.345 standard AP on VQAv2 and 0.266 on NExT-QA. Only about 20–24% of questions require another answer, yet batched throughput more than halves on both datasets (Table 8). On video, 23.81% call the runner-up but only 5.13% return its answer (Table C2). Neither percentage measures assignment to the true type (Table 4).

#paper-table(
  [Table 8. Standard AP and batched decoding cost. Same warm Q/V experts, one RTX 3090. Time per question is inverse throughput. Second calls count test questions that required a second answer. Cal. = calibrated.],
  (left, left, right, right, right, right),
  ([Dataset], [Policy], [Standard AP ↑], [Time (ms/question) ↓], [Throughput (questions/s) ↑], [Second calls]),
  wide: true, placement: top, widths: (0.88fr, 0.7fr, 1.05fr, 1.45fr, 1.78fr, 1fr),
  [VQAv2], [Top-1], [45.800], [3.30], [303.0], [0],
  [VQAv2], [Cal.], [46.145], [7.44], [134.4], [4,684],
  [NExT-QA], [Top-1], [34.476], [3.24], [308.4], [0],
  [NExT-QA], [Cal.], [34.742], [8.80], [113.6], [2,163],
)

We timed each policy three times on 1,000 VQAv2 or 800 NExT-QA questions. Second calls, by contrast, count all 23,461 or 9,085 test questions. Milliseconds per question describe inverse batched throughput, not individual request latency. We did not time Q/V+O.

#figure(
  image("figures/fig4-sensitivity.svg", width: 100%),
  numbering: none, supplement: none, gap: 4pt,
  caption: [Figure 4. Standard AP and forgetting by budget. (a, b) The top-1 router uses longer per-task cache prefixes on a fixed expert bank for each initialization. (c) SCoT trains separately at each total replay budget; zero is a separate replay-off control. Features are not replay items. Lines guide the eye between measured positive budgets. Vertical scales vary by panel. One seed per dataset; no uncertainty bands.],
)

Figure 4(a,b) refits the router on progressively longer prefixes of the per-task feature cache, with the expert bank fixed for each initialization. Thus the video warm top-1 gain from 33.256 with 12 features to 34.476 with 62 does not require retraining the experts. Panel (c) instead retrains SCoT at each replay budget. Zero replay uses 20,235 updates; all positive budgets use 35,532 (Table C3). Even with the same update count, public SCoT falls from 47.332 to 47.150 as the budget rises from 3,000 to 4,000. Neither a monotonic return nor a common cost per stored feature and replay example follows from these curves.

= Conclusion

Task-specific experts preserve scores close to those they achieved at acquisition. That stability has different consequences depending on the alternative: replay can learn a new type better at the outset, while merging can improve earlier answers after a weaker start. In the matched video experiment, adapting decoder cross-attention outputs improves acquisition rather than reducing forgetting. Better standard scores do not establish better compositional generalization: only on Seen do the extended experts finish ahead of both comparison systems on average.

*Limitations.* The output adapter and calibration experiments were motivated by earlier test results. Selecting the rule on validation data does not independently confirm those exploratory hypotheses. The video composition study lacks a Q/V-only control at matched learning rate and hardware, and there is no paired warm Q/V versus Q/V+O test on VQAv2. The main contrasts use the reference order for each dataset and one seed per condition. The five group folds cannot estimate seed variance. Appendix E distinguishes author-reported results from our measurements. The comparisons identify differences in acquisition, later change and generalization, not a ranking under equal compute or tuning budgets.

#heading(numbering: none)[References]

#enum(
  [Junbin Xiao, Xindi Shang, Angela Yao, Tat-Seng Chua. #link("https://openaccess.thecvf.com/content/CVPR2021/html/Xiao_NExT-QA_Next_Phase_of_Question-Answering_to_Explaining_Temporal_Actions_CVPR_2021_paper.html")[NExT-QA: Next Phase of Question-Answering to Explaining Temporal Actions]. CVPR, 2021, 9777–9786.],
  [Xi Zhang, Feifei Zhang, Changsheng Xu. #link("https://openaccess.thecvf.com/content/CVPR2023/html/Zhang_VQACL_A_Novel_Visual_Question_Answering_Continual_Learning_Setting_CVPR_2023_paper.html")[VQACL: A Novel Visual Question Answering Continual Learning Setting]. CVPR, 2023.],
  [Imad Eddine Marouf, Enzo Tartaglione, Stéphane Lathuilière, Joost van de Weijer. #link("https://openaccess.thecvf.com/content/ICCV2025/html/Marouf_Ask_and_Remember_A_Questions-Only_Replay_Strategy_for_Continual_Visual_ICCV_2025_paper.html")[Ask and Remember: A Questions-Only Replay Strategy for Continual Visual Question Answering]. ICCV, 2025.],
  [Anand Patel, Moloud Abdar, Biplab Banerjee. #link("https://doi.org/10.1007/978-3-032-37013-6_3")[SCoT: Similarity-Guided, Conflict-Aware Task Consolidation for Continual VQA]. ECCV, 2026. #link("https://media.eventhosts.cc/Conferences/ECCV2026/pdfs/6213.pdf")[Conference paper].],
  [Jaemin Cho, Jie Lei, Hao Tan, Mohit Bansal. #link("https://proceedings.mlr.press/v139/cho21a.html")[Unifying Vision-and-Language Tasks via Text Generation]. ICML, 2021.],
  [Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, Weizhu Chen. #link("https://iclr.cc/virtual/2022/poster/6319")[LoRA: Low-Rank Adaptation of Large Language Models]. ICLR, 2022.],
  [Yash Goyal, Tejas Khot, Douglas Summers-Stay, Dhruv Batra, Devi Parikh. #link("https://arxiv.org/pdf/1612.00837.pdf")[Making the V in VQA Matter: Elevating the Role of Image Understanding in Visual Question Answering]. CVPR, 2017.],
  [Tianyu Huai, Jie Zhou, Xingjiao Wu, Qin Chen, Qingchun Bai, Ze Zhou, Liang He. #link("https://openaccess.thecvf.com/content/CVPR2025/papers/Huai_CL-MoE_Enhancing_Multimodal_Large_Language_Model_with_Dual_Momentum_Mixture-of-Experts_CVPR_2025_paper.pdf")[CL-MoE: Enhancing Multimodal Large Language Model with Dual Momentum Mixture-of-Experts for Continual Visual Question Answering]. CVPR, 2025.],
  [Ziqi Wang, Chang Che, Qi Wang, Yangyang Li, Zenglin Shi, Meng Wang. #link("https://openaccess.thecvf.com/content/ICCV2025/papers/Wang_SMoLoRA_Exploring_and_Defying_Dual_Catastrophic_Forgetting_in_Continual_Visual_ICCV_2025_paper.pdf")[SMoLoRA: Exploring and Defying Dual Catastrophic Forgetting in Continual Visual Instruction Tuning]. ICCV, 2025.],
  [Huiyi Wang, Haodong Lu, Lina Yao, Dong Gong. #link("https://openaccess.thecvf.com/content/CVPR2025/html/Wang_Self-Expansion_of_Pre-trained_Models_with_Mixture_of_Adapters_for_Continual_CVPR_2025_paper.html")[Self-Expansion of Pre-trained Models with Mixture of Adapters for Continual Learning]. CVPR, 2025.],
)
