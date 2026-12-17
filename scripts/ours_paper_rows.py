"""Literal primary-paper table transcriptions, never measured campaign evidence.

All page numbers are physical PDF pages. Strings preserve printed precision,
dashes, inconsistencies and method labels; no paper metrics are recomputed.
"""

PAPERS = {
    "VQACL": "Zhang_VQACL_A_Novel_Visual_Question_Answering_Continual_Learning_Setting_CVPR_2023_paper.pdf",
    "QUAD": "2502.04469v2-QUAD.pdf",
    "CL-MoE": "2503.00413v1-CLMoE.pdf",
    "CL-MoE supplement": "Huai_CL-MoE_Enhancing_Multimodal_CVPR_2025_supplemental.pdf",
    "SMoLoRA": "2411.13949v2.pdf",
    "SEMA": "2403.18886v3.pdf",
}


def rows(text):
    return [line.split("|") for line in text.strip().splitlines()]


# Each entry is paper, table, physical page, condition, headers, literal rows.
PANELS = {"A": [], "B": [], "C": [], "D": []}


def add(protocol, paper, reference, page, condition, headers, data):
    PANELS[protocol].append((paper, reference, page, condition, headers.split("|"), rows(data)))


add("A", "VQACL", "Table 1", 6, "VL transformer; VQA v2 memory 5000 / NExT-QA memory 500; standard and novel composition are separate tests.",
    "Method|VQA standard AP|VQA standard Forget|VQA novel AP|VQA novel Forget|NQA standard AP|NQA standard Forget|NQA novel AP|NQA novel Forget", """
Joint|51.64|-|51.10|-|35.92|-|36.24|-
Vanilla|14.49|30.80|11.79|27.16|11.97|26.14|12.59|28.04
EWC|15.77|30.62|12.83|28.16|13.01|24.06|11.91|27.44
MAS|20.56|11.16|23.90|6.24|18.04|10.07|21.12|10.09
ER|36.99|5.99|33.78|5.76|30.55|4.91|32.20|5.57
DER|35.35|8.62|31.52|8.59|26.17|5.12|21.56|12.68
VS|34.03|8.79|32.96|5.78|28.13|4.45|29.47|6.14
Ours (VQACL paper)|38.77|3.96|35.40|4.90|32.27|3.00|34.22|3.80
""")
add("A", "QUAD", "Table 1", 6, "Question-only memory for QUAD; question+image memory for replay comparators. Printed VQACL/Vanilla values differ from the VQACL paper and are retained.",
    "Method|VQA standard AP|VQA standard Forget|VQA novel AP|VQA novel Forget|NQA standard AP|NQA standard Forget|NQA novel AP|NQA novel Forget", """
Joint|51.64|-|51.10|-|35.92|-|36.24|-
Vanilla|14.92|30.80|11.79|27.16|12.68|25.94|12.59|28.04
EWC|15.77|30.62|12.83|28.16|13.01|24.06|11.91|27.44
MAS|20.56|11.16|23.90|6.24|18.04|10.07|21.12|10.09
ER|36.99|5.99|33.78|5.76|30.55|4.91|32.20|5.57
DER|35.35|8.62|31.52|8.59|26.17|5.12|21.56|12.68
VS|34.03|8.79|32.96|5.78|28.13|4.45|29.47|6.14
VQACL|37.46|6.96|35.40|4.90|30.86|4.12|33.85|3.80
QUAD (Ours)|39.25|4.91|40.00|3.81|31.70|2.91|33.21|4.16
""")
FOLD_HEADER = "Dataset / method|G1 Novel|G1 Seen|G2 Novel|G2 Seen|G3 Novel|G3 Seen|G4 Novel|G4 Seen|G5 Novel|G5 Seen|Avg Novel|Avg Seen"
VQA_FOLDS = """
VQAv2 / DER|30.80|29.89|32.19|33.24|34.88|34.08|29.60|30.90|30.14|32.56|31.52|32.13
VQAv2 / VS|33.35|33.87|33.18|32.21|34.50|33.84|31.29|33.98|32.46|33.87|32.96|33.55
VQAv2 / ER|34.52|37.03|33.40|35.55|34.79|34.20|33.86|35.02|32.34|35.91|33.78|35.54
VQAv2 / VQACL|36.12|37.99|35.39|36.92|36.26|35.16|34.85|35.64|34.36|36.28|35.40|36.40
"""
NQA_FOLDS = """
NExT-QA / DER|27.56|26.09|26.14|24.54|23.53|26.43|9.30|9.79|21.26|23.74|21.56|21.38
NExT-QA / VS|31.42|30.88|29.17|31.26|25.23|26.10|30.01|29.10|31.54|31.79|29.47|29.83
NExT-QA / ER|31.86|34.51|32.36|35.08|29.50|34.30|33.57|33.30|33.71|32.91|32.20|34.02
"""
add("A", "VQACL", "Table 2", 7, "Five held-out visual groups; Novel/Seen AP (%). 'Ours' in the paper means VQACL, not campaign ours.", FOLD_HEADER,
    VQA_FOLDS + NQA_FOLDS + """NExT-QA / VQACL|35.50|35.54|33.97|35.91|31.34|35.62|34.08|33.57|36.71|33.46|34.22|34.82
VQAv2 / + (VQACL minus ER)|1.60|0.96|1.99|1.37|1.47|0.96|0.99|0.62|2.02|0.37|1.62|0.86
NExT-QA / + (VQACL minus ER)|3.64|1.03|1.61|0.83|1.84|1.32|0.51|0.27|3.00|0.55|2.02|0.80""")
add("A", "QUAD", "Table 2", 7, "Five held-out visual groups. Printed NExT-QA VQACL values differ from VQACL Table 2. Printed means are not recomputed.", FOLD_HEADER,
    VQA_FOLDS + NQA_FOLDS + """NExT-QA / VQACL|32.86|31.47|31.98|35.58|31.79|35.70|35.04|34.12|37.62|34.92|33.85|34.35
NExT-QA / QUAD|33.42|33.92|32.02|35.42|31.78|36.36|32.98|33.34|37.84|34.06|33.21|34.62
VQAv2 / QUAD|39.19|41.06|38.40|39.50|43.15|39.19|40.01|40.72|39.20|40.62|40.00|40.21""")
add("A", "VQACL", "Table 3", 7, "NExT-QA components; composition Group-1. Campaign no-expansion/router interventions are not these components.", "Method|Standard AP|Standard Forget|Composition AP|Composition Forget", """
Ours w/o SS|15.07|11.79|15.49|13.23
Ours w/o SI|30.55|4.91|31.86|7.67
Ours QV-SI|31.88|3.06|32.35|9.47
Ours (VQACL)|32.27|3.00|35.50|4.45
""")
add("A", "QUAD", "Tables 3–4", 7, "Component / attention-distillation interventions; not campaign router interventions.", "Method|VQAv2 AP|VQAv2 Forget|NExT-QA AP|NExT-QA Forget", """
QR only|30.72|13.74|29.04|4.58
ACD only|13.34|32.08|13.24|24.56
QR + ACD (QUAD)|39.25|4.91|31.70|2.91
QR + Attn-dist (L1)|34.56|7.91|30.14|5.78
QR + Asym-Attn|38.15|5.57|31.18|4.13
""")

B_HEADER = "Method|Rec.|Loc.|Jud.|Com.|Cou.|Act.|Col.|Typ.|Sub.|Cau.|AP|AF (diagonal)"
add("B", "CL-MoE", "Table 1 (LLaVA-7B panel)", 6, "Native single-answer accuracy. Vanilla AP is 32.51 in the table; the conflicting 36.98 in prose is not substituted.", B_HEADER, """
Vanilla|19.25|14.81|54.59|56.97|24.23|46.20|27.58|26.09|36.47|18.89|32.51|20.69
EWC|28.12|23.02|61.50|61.08|26.13|54.29|23.65|32.25|44.97|17.83|37.28|15.27
MAS|31.54|22.09|60.85|46.32|32.48|56.47|30.05|35.69|42.73|18.83|37.71|14.91
ER|29.31|25.74|63.46|65.78|31.92|58.39|45.17|34.55|46.24|18.96|41.95|10.20
DER|26.95|21.43|64.88|66.17|31.01|55.92|44.60|32.85|47.09|20.74|41.16|11.28
VS|28.48|24.09|61.37|67.20|29.56|54.64|33.98|32.91|45.82|19.89|39.79|12.70
VQACL|34.14|32.19|66.15|63.00|33.01|60.91|34.64|38.48|47.94|24.42|43.49|9.10
CL-MoE|46.50|37.18|75.22|71.39|40.90|69.54|43.66|52.68|55.55|20.74|51.34|-0.02
Multitask (Upper Bound)|55.15|41.88|80.74|75.47|49.81|75.97|73.03|61.02|60.54|29.49|-|-
""")
add("B", "CL-MoE", "Table 4", 8, "Forward and reverse task orders, not a max-based forgetting metric.", "Method|Forward AP|Forward AF|Reverse AP|Reverse AF", """
CL-MoE|51.34|-0.02|57.08|-1.44
VQACL|43.49|9.10|50.73|4.91
""")
add("B", "CL-MoE", "Table 2", 7, "Paper component interventions; ours six final-only routing variants are evaluated separately, not called MMoE/RMoE ablations.", B_HEADER, """
a (neither)|19.25|14.81|54.59|56.97|24.23|46.20|27.58|26.09|36.47|18.89|32.51|20.69
b (MMoE)|42.84|34.59|72.11|69.30|36.76|65.62|39.95|50.02|53.98|19.11|48.43|3.02
c (RMoE)|27.36|25.62|64.01|65.96|31.52|56.23|37.17|38.26|46.49|19.70|41.23|11.09
d (both)|46.50|37.18|75.22|71.39|40.90|69.54|43.66|52.68|55.55|20.74|51.34|-0.02
""")
add("B", "CL-MoE supplement", "Table 4", 2, "Reverse-order final task scores. Supplement AF −1.14 conflicts with main Table 4 −1.44; both are preserved, neither inferred from the other.", B_HEADER, """
VQACL|49.90|34.32|70.50|61.33|42.71|71.55|61.66|50.56|46.31|18.43|50.73|4.91
CL-MoE|53.90|38.89|78.46|75.22|46.51|74.79|64.67|57.80|57.48|23.04|57.08|-1.14
""")

C_HEADER = "Method|ScienceQA|TextVQA|Flickr30k|ImageNet*|GQA|VQAv2|AP|MAP|BWT|MIF"
add("C", "SMoLoRA", "Table 1 (single-type)", 6, "First-stage LLaVA-v1.5-7B; 100 selected ImageNet classes; caption scores are not normalized. DirLoRA is an upper bound.", C_HEADER, """
Multitask|83.49|61.93|169.21|96.53|60.07|65.80|89.51|-|-|98.38
Zero-shot|52.72|2.95|52.64|22.10|2.73|0.65|22.30|-|-|17.84
DirLoRA|83.75|60.66|164.20|96.71|58.55|64.93|88.13|-|0.00|98.41
SeqLoRA|55.31|50.22|33.89|22.73|50.52|64.61|46.21|57.41|-48.10|78.35
MoeLoRA|55.01|48.87|32.04|22.00|50.03|63.64|45.27|56.16|-48.05|79.97
DoRA|51.26|46.36|36.41|28.24|45.29|56.87|44.07|65.03|-31.12|78.59
C-LoRA|57.25|38.70|56.50|25.27|42.89|54.06|45.78|57.04|-19.58|65.84
Replay|75.61|47.58|31.97|35.84|48.51|58.67|49.70|69.78|-22.71|82.06
EWC|57.04|50.02|32.96|22.85|50.16|64.54|46.26|56.19|-49.71|78.90
EWC+TIR|72.22|44.78|34.54|25.98|46.86|58.73|47.19|67.21|-25.64|81.62
Eproj|65.29|52.87|148.19|39.45|28.06|57.86|65.29|73.53|-14.02|89.81
SMoLoRA (Ours)|77.36|58.29|151.99|95.35|51.96|65.71|83.44|84.85|-3.23|97.79
""")
add("C", "SMoLoRA", "Table 1 (multi-type)", 6, "Multi-type instruction stream; same native score scales as single-type.", C_HEADER, """
Multitask|82.83|61.27|175.97|96.44|59.67|65.80|90.33|-|-|97.93
Zero-shot|51.85|5.11|44.05|20.34|2.37|1.16|20.81|-|-|19.45
DirLoRA|83.85|60.51|164.66|96.71|57.93|64.90|88.09|-|0.00|98.31
SeqLoRA|59.21|50.80|20.99|20.30|49.98|64.41|44.28|53.75|-48.73|79.47
MoeLoRA|58.09|53.30|22.82|22.61|51.80|65.15|45.63|54.88|-49.94|78.19
DoRA|52.03|47.37|27.97|26.18|46.05|57.33|42.82|56.24|-34.11|78.30
C-LoRA|55.58|38.64|59.05|22.81|40.93|51.65|44.78|52.37|-18.83|70.01
Replay|66.06|47.78|24.21|25.66|46.53|58.59|44.81|66.68|-26.88|80.38
EWC|53.60|49.07|20.38|20.48|50.11|64.63|43.10|53.94|-52.47|78.18
EWC+TIR|66.94|45.76|29.49|21.68|46.90|58.80|44.93|64.51|-26.38|80.56
Eproj|63.45|53.18|151.41|20.63|45.30|57.32|65.22|72.10|-14.43|89.93
SMoLoRA (Ours)|80.50|58.30|146.63|94.28|52.42|65.96|83.02|85.05|-6.50|98.12
""")
add("C", "SMoLoRA", "Table 2", 7, "Downstream zero-shot after final VQAv2 stage.", "Instruction / method|VizWiz|TextCaps|OCRVQA|AP|MIF", """
Single / SeqLoRA|27.69|9.73|30.97|22.80|61.58
Single / MoeLoRA|29.64|8.74|30.27|22.88|60.11
Single / Replay|29.54|7.52|37.78|24.95|61.10
Single / DoRA|29.03|9.45|37.14|25.21|61.98
Single / SMoLoRA|32.72|30.97|39.37|34.35|90.94
Multi / SeqLoRA|22.27|7.10|31.06|20.14|61.09
Multi / MoeLoRA|26.30|7.13|32.55|21.99|61.28
Multi / Replay|24.70|8.32|38.18|23.73|61.33
Multi / DoRA|26.16|8.83|38.08|24.36|61.59
Multi / SMoLoRA|27.46|25.28|39.86|30.87|85.76
""")
add("C", "SMoLoRA", "Table 3", 7, "Independent Places365 5/10-shot branches after upstream learning; AP/MIF averaged over the two branches.", "Instruction / method|5-shot|10-shot|AP|MIF", """
Single / SeqLoRA|13.15|12.34|12.75|99.90
Single / MoeLoRA|18.58|21.38|19.98|99.82
Single / Replay|17.80|21.02|19.41|99.87
Single / DoRA|28.30|30.53|29.42|100.00
Single / SMoLoRA|36.95|43.68|40.32|100.00
Multi / SeqLoRA|17.82|17.98|17.9|99.90
Multi / MoeLoRA|10.56|11.12|10.84|2.98
Multi / Replay|17.38|22.34|19.86|99.92
Multi / DoRA|29.55|32.24|30.90|100.00
Multi / SMoLoRA|37.00|43.40|40.20|100.00
""")
add("C", "SMoLoRA", "Table 4", 8, "Single-type component ablation, not ours routing intervention.", "VU|IF|AF|AP|MAP|BWT|MIF", """
×|×|×|46.21|57.41|-48.10|78.35
✓|×|×|53.49|67.84|-33.06|80.12
×|✓|×|71.97|79.56|-17.42|98.38
✓|✓|×|75.16|78.72|-10.99|97.43
✓|✓|✓|83.44|84.85|-3.23|97.79
""")
for label, data in {
    "Table 5 / SeqLoRA single": "83.75;66.21 49.95;68.78 19.35 166.33;43.90 0.05 0.26 95.45;53.29 34.74 25.76 11.84 57.69;55.31 50.22 33.89 22.73 50.52 64.37",
    "Table 5 / SeqLoRA multi": "83.85;69.18 50.24;51.38 0.00 156.85;37.77 0.01 0.13 95.98;53.01 33.78 3.77 10.18 58.01;59.21 50.80 20.99 20.30 49.98 64.41",
    "Table 6 / SMoLoRA single": "83.85;80.71 61.05;81.99 61.20 150.72;73.80 51.90 140.71 96.28;74.98 44.87 137.08 95.45 59.19;77.36 58.29 151.99 95.35 51.96 65.71",
    "Table 6 / SMoLoRA multi": "84.53;80.71 61.24;81.58 60.24 162.78;74.44 44.28 136.92 96.14;78.09 45.31 133.03 95.09 59.96;80.50 58.30 146.63 94.28 52.42 65.96",
}.items():
    add("C", "SMoLoRA", label, 12, "Triangular stage matrix; Table 5 single final VQAv2 64.37 differs from Table 1 64.61 and is preserved.",
        "Stage|ScienceQA|TextVQA|Flickr30k|ImageNet|GQA|VQAv2",
        "\n".join("|".join([str(i + 1), *line.split(), *(["—"] * (5 - i))]) for i, line in enumerate(data.split(";"))))

D_HEADER = "Method|C100 Ā|C100 AN|R5 Ā|R5 AN|R10 Ā|R10 AN|R20 Ā|R20 AN|A20 Ā|A20 AN|V5 Ā|V5 AN"
add("D", "SEMA", "Table 1", 6, "ViT-B/16-IN1K; native micro accuracy. Ā is incremental average, AN final. These are not task-macro scores.", D_HEADER, """
FT Adapter|47.88|30.9|53.91|41.23|45.31|30.93|38.51|24.22|29.78|17.64|59.98|43.50
L2P|84.77|77.87|77.40|73.59|66.97|62.72|70.67|62.90|47.16|38.48|81.19|80.83
DualPrompt|86.60|80.43|76.39|72.29|72.83|66.75|62.33|61.97|59.54|50.23|82.89|79.79
CODA-P|91.55|86.11|81.63|76.98|81.11|75.25|75.00|70.02|47.29|35.02|79.88|81.58
SimpleCIL|82.31|76.21|65.83|61.31|67.09|61.35|67.59|61.35|60.05|49.24|85.29|83.61
ADAM|90.55|85.62|79.91|74.25|79.11|73.15|75.84|69.10|60.15|49.24|85.29|83.61
InfLoRA|90.51|85.05|78.58|72.58|81.39|75.32|78.87|72.60|59.71|46.21|88.90|87.63
SEMA|91.37|86.98|84.75|79.78|83.56|78.00|81.75|74.53|64.53|53.32|91.26|89.64
""")
add("D", "SEMA", "Table 13", 19, "Five independent runs. Paper does not specify a standard-deviation ddof; measured population std is explicitly labeled separately.", D_HEADER, """
SEMA|91.37 ± 0.38|86.98 ± 0.57|84.75 ± 0.84|79.78 ± 0.46|83.56 ± 0.41|78.00 ± 0.49|81.75 ± 1.00|74.53 ± 0.92|64.53 ± 0.99|53.32 ± 0.69|91.26 ± 0.47|89.64 ± 0.63
""")
add("D", "SEMA", "Table 2", 7, "Paper training/composing ablations. Campaign ours oracle/random/uniform are final-only evaluation interventions; native ours is hard top-1.", "Method|A20 Ā|A20 AN|V5 Ā|V5 AN", """
SEMA|64.53|53.32|91.26|89.64
No Exp.|61.20|49.90|86.21|83.66
Avg. W.|56.88|44.31|90.84|89.14
Rand. W.|62.95|49.77|88.87|85.17
Top-1 Sel.|62.00|50.56|90.83|88.61
Rand. Sel.|61.70|50.36|90.82|88.51
Top-1 Sel. Inf.|61.96|50.36|90.95|88.84
""")
add("D", "SEMA", "Table 4", 14, "ViT-B/16-IN21K; separate initialization, seed1993-only measured extension.", D_HEADER, """
L2P|89.51|85.02|72.90|65.83|74.55|69.75|74.49|65.82|46.67|39.30|79.17|63.56
DualPrompt|90.39|85.64|73.91|68.81|73.10|67.18|73.67|68.88|58.45|48.78|88.11|77.58
CODA-P|91.01|86.20|79.78|74.68|79.15|73.05|70.36|65.32|50.73|37.06|85.13|85.85
SimpleCIL|87.13|81.26|59.70|54.33|61.12|54.33|61.92|54.33|60.50|49.44|85.99|84.38
ADAM|92.18|87.47|77.28|70.58|76.71|69.18|75.08|67.30|60.53|49.57|85.95|84.35
InfLoRA|91.71|86.73|81.75|76.77|81.38|74.72|76.97|69.65|56.84|41.61|89.61|86.52
SEMA|92.23|87.84|83.27|77.13|81.39|74.82|77.84|69.60|62.50|51.35|91.99|90.86
""")
add("D", "SEMA", "Table 5", 15, "Added deployed parameters in millions; excludes training-only RDs. Expansion-by-task is the paper's adapter variant, not ours q/v LoRA+heads.", "Dataset|Expansion by task params (M)|AN|SEMA params (M)|AN", """
CIFAR-100|1.066|86.86|0.645|86.98
ImageNet-R (20 tasks)|1.904|74.08|0.617|74.53
ImageNet-A|1.904|52.80|0.560|53.32
VTAB|0.647|89.09|0.554|89.64
""")
add("D", "SEMA", "Table 6", 16, "Added deployed parameters (M), not checkpoint bytes or router feature memory.", "Method|C100 params|C100 AN|R20 params|R20 AN|A20 params|A20 AN|V5 params|V5 AN", """
L2P|0.123|77.87|0.200|62.90|0.200|38.48|0.085|80.83
DualPrompt|1.022|80.43|1.098|61.97|1.098|50.23|0.983|79.79
CODA-P|3.917|86.11|3.994|70.02|3.994|35.02|3.878|81.58
SEMA|0.645|86.98|0.617|74.53|0.560|53.32|0.554|89.64
""")
add("D", "SEMA", "Table 7", 16, "RD-based hard routing vs learned soft weighting; not ours ridge router.", D_HEADER, """
SEMA|91.37|86.98|84.75|79.78|83.56|78.00|81.75|74.53|64.53|53.32|91.26|89.64
RD-based routing|90.91|83.61|84.46|79.50|82.76|76.63|81.02|74.13|61.80|50.36|90.83|88.53
""")
add("D", "SEMA", "Table 8", 16, "Per-batch training seconds; overall means sequential adapter+RD training; RTX3090.", "Method|C100|R20|A20|V5", """
L2P|0.27|0.27|0.29|0.28
DualPrompt|0.25|0.25|0.27|0.29
CODA-P|0.31|0.32|0.35|0.36
SEMA (Overall)|0.25|0.11|0.15|0.31
- Adapter|0.13|0.10|0.12|0.20
- RD|0.12|0.01|0.03|0.11
""")
add("D", "SEMA", "Table 9", 17, "Per-image inference milliseconds; RTX3090. Hardware/warmup differences remain in measured provenance.", "Method|C100|R20|A20|V5", """
L2P|9.44|9.53|9.86|9.46
DualPrompt|9.44|9.51|9.84|9.44
CODA-P|9.45|9.47|9.85|9.43
ADAM|9.95|10.03|10.36|9.45
SEMA|4.48|7.39|9.01|7.38
""")
add("D", "SEMA", "Table 10", 17, "50 tasks, four classes/task; measured extensions use seed1993 only.", "Method|R50 Ā|R50 AN|A50 Ā|A50 AN", """
L2P|69.11|63.53|40.77|33.31
DualPrompt|64.21|56.25|49.74|39.83
CODA-P|61.34|56.37|34.36|23.17
ADAM|69.59|62.58|59.44|48.58
InfLoRA|67.01|61.37|47.33|31.27
SEMA|74.64|67.03|60.82|49.18
""")

OMISSIONS = {
    "A": [
        ["VQACL Fig.6 (p.8)", "Vanilla-only order study; no campaign ours row was approved."],
        ["VQACL Fig.5; QUAD Fig.9", "Method-specific α/β/λ sweeps, not parameters of campaign ours."],
        ["QUAD Figs.2,6–8", "Method-specific object matching/attention analysis; Fig.2 training subset unspecified."],
        ["QUAD Tables 5–6 (pp.16–17)", "BLIP-2/LLaVA backbone and training settings unspecified; Protocol B is not a substitute."],
    ],
    "B": [
        ["CL-MoE Table 3 / Fig.3 (p.8)", "n/K and γ/β sweeps are CL-MoE-specific; not campaign ours parameters."],
        ["CL-MoE supplementary Fig.2 (p.3)", "Original qualitative illustration is not reused as a measured example; deterministic campaign example is reported."],
    ],
    "C": [
        ["SMoLoRA Fig.5 (p.8), Fig.8 (p.12)", "Method-specific block-count/fusion sweeps; not campaign ours components."],
        ["SMoLoRA Table 7 (p.13)", "MiniGPT-4 checkpoint/training settings unspecified; no substitution with LLaVA."],
        ["SMoLoRA Fig.6 (p.8)", "Paper sampled visualization has no tabulated numeric histogram; measured full-test routing counts are reported instead, not digitized paper estimates."],
    ],
    "D": [
        ["SEMA Figs.4–7,13; Tables 3,11–12,14–15 (pp.7–8,18–19)", "Method-specific RD/threshold/adapter/CLIP or unspecified sampling/RanPAC settings; outside approved campaign."],
        ["SEMA Table 2 No Exp. training variant (p.7)", "No D no-expansion training ablation approved; final-only oracle/random/uniform are separate interventions."],
        ["SEMA Figs.8/10 (pp.8,15)", "Paper plot points are not invented; measured seed1993 per-stage parameter-growth tables provide the campaign correspondence."],
    ],
}


def render(protocol, table, comparison):
    parts = ["## Primary-paper panels with directly appended measured comparisons\n"]
    for paper, reference, page, condition, headers, values in PANELS[protocol]:
        filename = PAPERS[paper]
        source = ("https://openaccess.thecvf.com/content/CVPR2025/supplemental/" + filename
                  if paper == "CL-MoE supplement" else "../papers/" + filename)
        parts.extend([f"### {paper} — {reference}\n",
                      f"Source: [`{filename}`, {reference}, physical p. {page}]({source}#page={page}).\n",
                      condition + "\n", table(headers, values)])
        parts.append(comparison(paper, reference, headers))
    parts.extend(["## Approved non-execution boundaries\n",
                  table(["Paper experiment", "Reason / correspondence"], OMISSIONS[protocol])])
    return "\n".join(parts)
