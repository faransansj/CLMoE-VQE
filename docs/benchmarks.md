# 비교 대상 · 실험 프로토콜 · 데이터셋

논문 기준표 작성일: 2026-10-25. 이 문서는 우리 expansion 방법의 우위를 **각 논문이 실제로 사용한 프로토콜**에서 검증하기 위한 기준표다. §4 수치는 논문 보고값이며, 실제 실행 결과는 §2에 출처·조건·검증 상태를 구분해 기록한다.

**최신 완료 현황 — 2026-11-12:** SCoT 승인된 pretrained 보존+BF16 조건의 VQAv2 standard·5-fold composition, VQAv2 ablation152 runs, NExT-QA standard 양 조건을 완료했다. Watchdog34/34 검증 묶음과 별도 standard baseline을 합쳐 중복 없는 성공 실행166개이며, 과거 실패·대체 전 실행은 포함하지 않는다. 아래 「SCoT 완료 campaign 종합」에 전체 수치·해석·한계를 정리했다. 이후 날짜가 붙은 준비/실패 기록은 당시 이력이며 현재 상태가 아니다. 전체 연구 및 expansion 우위 검증은 아직 완료되지 않았다.

### Ours A/B/C/D 결과 집계 계약

`scripts/ours_tables.py`는 실제 회수한 collector JSON만으로 논문 표와 측정 표를 분리해 생성한다. 기본 `--protocol all`은 A의 18 학습+10 평가, B의 정방향 3방법·역방향 2방법 및 6 routing variant, C의 single/multi 3방법·zero/few-shot·MIF·routing·정성 예시, D의 90+12+4 실행과 A20/V5 평가 ablation을 모두 요구한다. 일부 계열이나 필수 cell/reload/hash/ablation이 없으면 non-zero로 종료하고 기존 출력 파일을 바꾸지 않는다. Smoke/diagnostic은 결과에 사용하지 않는다.

```bash
python scripts/ours_tables.py --input artifacts/yonsei-dc1/ours-campaign --output docs/ours-results.md
```

최종 출력 경로는 [ours-results.md](ours-results.md)이며 **전체 실제 근거가 통과하기 전에는 생성하지 않는다**. 이 링크는 실행 완료 선언이 아니다. 독립 완료 계열의 중간 보고서는 `--protocol A`, `B`, `C`, `D`와 별도 출력 이름을 사용한다(예: `--protocol A --output docs/ours-results-a.md`). 중간 보고서는 전체 campaign 완료를 주장하지 않는다.

원 논문 표는 `scripts/ours_paper_rows.py`에 PDF 파일명·table·물리 page와 함께 전사하고, 기존 측정 SCoT를 논문값으로 바꾸지 않는다. VQACL/QUAD의 상이한 원문 수치, CL-MoE main/supp reverse AF 차이, SMoLoRA Table 1/5의 SeqLoRA VQAv2 차이는 그대로 보존한다. A max-based Forget, B diagonal-based AF, C BWT/MIF, D native micro 및 별도 task-macro를 혼합하지 않는다. D는 5 seed mean±population std(ddof=0), IN21K/50-task 확장은 seed1993 단일 실행이다. 저장 parameter 미관측값은 null 그대로 표기하며 0으로 대체하지 않는다. 자원·stage 성장·timing·예측 정성 예시도 실제 collector 근거만 사용한다.

각 원 논문 panel 바로 아래에 검증된 측정 repro/ours 행을 대응 열·단위로 덧붙인다(`scripts/ours_table_comparisons.py`); 상세 matrix/resource 표도 별도로 유지한다. VQAv2 composition은 supplementary 6-type AP와 native 9-type AP/Forget를 구분하고, collector에 없는 6-type Forget는 구조적 미수집으로 표시한다. 방법 고유 component ablation과 ours routing intervention은 같은 조건으로 위장하지 않고 원 panel 바로 아래 별도 block으로 제시한다. SEMA Table8의 실제 phase별 pooled-batch timing도 논문의 task-average overall 시간으로 바꾸지 않는다.

D native SEMA/FT의 최종 reload용 저장은 전체 network(base·head·adapter·RD 포함)이고 ours는 LoRA/head bank만 저장한다. 두 stored-parameter 수를 같은 배포 증가량으로 비교하지 않는다. 원 native learner가 저장하지 않는 중간 stage의 수는 null을 유지하되, **최종 전체 보고서는 모든 방법의 실제 저장·새 프로세스 exact reload 근거를 요구한다**. B/C도 중간 stage 별도 평가와 최종 row의 독립 반복 생성 일치를 구분한다.

실행 상태(2026-10-29): 공식 배포 데이터·map 출처를 확인했고 recognition validation −9건의 논문 표 차이를 명시한 공개 코드 조건으로 진행한다. ER full pilot은 원본 회수·checksum·로컬 metric 재계산까지 완료했으며 AP37.7480/Forget5.7111이다. QUAD paper_acd 이식은10-task smoke·새 프로세스 reload 이후 full run `quad-paper-full-20261029-095229-006161`을 exit0으로 완주했다. S12p 원본 회수 후 외부 SHA·19개 내부 hash·55개 원본 matrix 점수·manifest·환경 기록을 직접 확인했고 AP39.049/Forget6.430을 재계산했다. Full checkpoint의 새 프로세스 reload는 수행하지 않았으며 SCoT는 학습 전이다.

## 1. 비교 대상 논문

| 논문 | 학회 | Backbone | 방법 계열 | 저장 memory | 코드 |
|---|---|---|---|---|---|
| VQACL (Zhang et al.) | CVPR 2023 | VL-T5 계열 encoder-decoder | 이미지+질문 rehearsal + prototype 표현학습 | 이미지·질문 5000 (NExT-QA 500) | [zhangxi1997/VQACL](https://github.com/zhangxi1997/VQACL) |
| QUAD (Marouf et al.) | ICCV 2025 | VL-T5 (VQACL 프로토콜) | 질문만 replay + attention consistency distillation | 질문만 5000 (NExT-QA 500) | [IemProg/QUAD](https://github.com/IemProg/QUAD) |
| SCoT (Patel et al.) | ECCV 2026 | VL-T5 (VQACL 프로토콜), 부록 LLaVA-7B | task vector 기반 layer별 유사도·충돌 인지 병합 (단일 모델) | replay 5000 사용 (replay 없는 변형도 보고) | [anand-patel05/SCoT](https://github.com/anand-patel05/SCoT) |
| CL-MoE (Huai et al.) | CVPR 2025 | LLaVA-7B (Vicuna-7B + CLIP ViT-L/14 336px) | LoRA MoE, dual router(RMoE) + momentum 병합(MMoE) | rehearsal 5000 | [ECNU-ICALK/CL-MoE](https://github.com/ECNU-ICALK/CL-MoE) |

논문 원문:
[VQACL](https://openaccess.thecvf.com/content/CVPR2023/papers/Zhang_VQACL_A_Novel_Visual_Question_Answering_Continual_Learning_Setting_CVPR_2023_paper.pdf),
[QUAD](https://arxiv.org/abs/2502.04469),
[SCoT](https://media.eventhosts.cc/Conferences/ECCV2026/pdfs/6213.pdf) ([project](https://anand-patel05.github.io/SCoT)),
[CL-MoE](https://openaccess.thecvf.com/content/CVPR2025/papers/Huai_CL-MoE_Enhancing_Multimodal_Large_Language_Model_with_Dual_Momentum_Mixture-of-Experts_CVPR_2025_paper.pdf).
로컬 사본은 `papers/` (git 제외).

공통 비교군: Vanilla(순차 fine-tuning, 하한), Joint/Multitask(전체 동시 학습, 상한), EWC, MAS(정규화), ER, DER, VS(rehearsal), VQACL. SCoT는 모델 병합 계열 TA, TIES, MagMax, OPCM도 비교한다.

## 2. 프로토콜 A — VQACL (QUAD·SCoT가 그대로 사용)

### 데이터
- **VQAv2**: 언어 task 10개 = recognition, location, judge, commonsense, count, action, color, type, subcategory, causal.
- **NExT-QA**: 언어 task 8개 (비디오 QA).
- **이중 수준 task sequence**: 각 언어 task를 다시 시각 subtask 5개로 나눈다. COCO 80개 object class를 5개 그룹으로 균등 분할하고 그룹 순서는 무작위.
- **Novel composition test**: 첫 언어 task를 제외한 각 언어 task에서 시각 subtask 하나를 학습에서 제거하고 test에 사용. 제거 그룹을 바꿔 5-fold 반복(Group-1~5). Novel/Seen을 따로 보고.
- 데이터 배포: VQACL partition(VQAv2·NExT-QA)과 COCO feature는 QUAD README의 Google Drive 링크로 받는다.

#### S06–S06c 데이터 진단 — 최초 raw gate 실패와 공식 출처 확인

아래 원문 수는 `papers/2502.04469v2-QUAD.pdf` p.18 Table 7이며, 관측 수는 사용자 `S06-data-check-20261027-122002.log`의 **원본 partition 질문 수**다. 모두 train / val / test 순서다. 공개 loader의 시각 그룹 포함 후 수와 혼동하지 않는다.

| Task | QUAD Table 7 | 관측 raw partition | Category map 없는 질문 | 공개 loader 포함 수(S06b) |
|---|---:|---:|---:|---:|
| recognition | 131,478 / 5,579 / 5,628 | 146,425 / 6,213 / 6,265 | 2,057 / 106 / 80 | 131,478 / **5,570** / 5,628 |
| location | 12,580 / 611 / 611 | 14,921 / 710 / 702 | 81 / 3 / 6 | 12,580 / 611 / 611 |
| judge | 160,179 / 7,126 / 7,194 | 178,990 / 7,955 / 7,970 | 1,437 / 59 / 67 | 160,179 / 7,126 / 7,194 |
| commonsense | 25,211 / 1,114 / 1,100 | 28,312 / 1,269 / 1,227 | 205 / 15 / 8 | 25,211 / 1,114 / 1,100 |
| count | 62,156 / 2,651 / 2,658 | 68,564 / 2,930 / 2,905 | 433 / 33 / 11 | 62,156 / 2,651 / 2,658 |
| action | 33,633 / 1,498 / 1,373 | 35,185 / 1,572 / 1,448 | 10 / 0 / 0 | 33,633 / 1,498 / 1,373 |
| color | 50,872 / 2,322 / 2,192 | 57,303 / 2,590 / 2,451 | 419 / 26 / 16 | 50,872 / 2,322 / 2,192 |
| type | 23,932 / 1,119 / 1,089 | 26,563 / 1,260 / 1,211 | 175 / 8 / 7 | 23,932 / 1,119 / 1,089 |
| subcategory | 31,594 / 1,477 / 1,416 | 35,880 / 1,681 / 1,604 | 256 / 15 / 7 | 31,594 / 1,477 / 1,416 |
| causal | 5,868 / 231 / 200 | 6,376 / 250 / 217 | 37 / 0 / 1 | 5,868 / 231 / 200 |
| 합계 | 537,503 / 23,728 / 23,461 | 598,519 / 26,430 / 26,000 | 5,110 / 265 / 203 | 537,503 / **23,719** / 23,461 |

나머지 검사 항목(이미지 feature key·필수 필드·shape, Qmap, metadata, annotation)은 모두 오류 0이었다. S06 당시 `missing_cmap=5,578`로 exit=4였으며 그 단계에서는 학습을 시작하지 않았다. 이 raw 검사 실패 기록은 유지하고 이후 공개 loader 조건의 실행 승인과 구분한다.

공식 [VQACL map](https://github.com/zhangxi1997/VQACL/blob/0906029c56323420a5476714231e200823c4dd50/datasets/ImgId_cate_map.json)도 122,218개이며 일부 제시된 이미지가 없다. 또한 map의 sparse COCO ID(1…90)와 QUAD 시각 그룹(0…79)은 다르다. [원 loader](https://github.com/zhangxi1997/VQACL/blob/0906029c56323420a5476714231e200823c4dd50/VL-T5/src/vqa_data_memory.py#L89-L103)는 map 누락·그룹 비포함 질문을 제외한다. S06b에서 서버 map의 원본 일치와 공개 loader 포함 후 task별 수를 확인하기 전, 이 차이를 허용하거나 원문 수와 일치한다고 주장하지 않는다.

S06b 사용자 로그 `S06b-population-20261027-123551.log`(exit=4)에서 서버 map의 canonical hash가 공식 원본과 일치함을 확인했다. 공개 loader 포함 수는 29/30 partition에서 원문과 일치하며, 유일한 차이는 recognition validation **5,570 vs 5,579(−9)**다. 그룹 밖 category 때문에 제외되는 질문은 train 55,906 / val 2,446 / test 2,336개다. [VQACL 원 supplemental](https://openaccess.thecvf.com/content/CVPR2023/supplemental/Zhang_VQACL_A_Novel_CVPR_2023_supplemental.pdf) p.2 Table 1도 5,579라고 적는다. 따라서 QUAD만의 전사 오류라고 단정하지 않는다. S06c에서 기존 배포 ZIP과 추출 파일의 바이트 일치·출처 기록을 조회하며, 차이를 숨기거나 질문 9개를 추가하지 않는다. 실행 gate는 아직 미통과다.

S06c(`S06c-archive-20261027-150450.log`, exit=0)에서 30개 추출 partition이 보존 ZIP member와 모두 byte hash 일치했다. ZIP SHA-256은 `f069cfd5583264dc1f822c8c8e0dbebe47e9b43d78a76c30465f5463f3df1d74`이며, 에이전트가 공식 Drive ID에서 독립 다운로드한 ZIP도 동일했다. 따라서 데이터·map의 현재 공식 배포본 일치는 확인됐고, recognition validation −9는 공개 데이터/loader 대 논문 표의 알려진 차이다. 논문 수 일치나 S06 raw 검사 통과로 바꾸지 않는다.

QUAD S07은 별도 objective gate에서 차단됐다(`CLMoE-VQE-e2o`). `l1_reg_attention`은 이름과 달리 L2 norm이며 `ce_l1_reg_attention`의 CE는 attention이 아닌 token logits에 적용된다. 둘 다 논문 §3.4 Eq.(5)와 다르며 attention recorder 함수도 누락됐다. 이후 사용자가 ER 우선 진행과 QUAD 논문 기반 이식을 승인했다. 아래 `paper_acd`와 원 공개 구현은 구분하며 QUAD 서버 학습·AP/Forget 재현값은 아직 없다.

### 모델·학습
- 시각 입력: Faster R-CNN(Visual Genome 학습) 36 region feature (`train2014_obj36.h5`, `val2014_obj36.h5`). NExT-QA는 I3D ResNeXt-101 clip feature, 16 region.
- Backbone: T5 기반 encoder 12층 + decoder 12층, head 12, d=768. 2층 MLP(GELU)로 시각 feature를 투영.
  VQACL 논문은 baseline을 "pre-training 없는" VL transformer 위에 구현했다고 적고, QUAD 저장소는 `download_backbones.py`로 T5-base를 받는다. 실제 초기화는 Q0에서 코드로 확인한다.
- 학습: task당 3 epoch, batch 80, Adam, LR 1e-4.
- QUAD: λ=0.5, 질문 선택은 현재 subtask의 object와 맞는 질문 우선.
- SCoT: α∈[0.08, 0.45], encoder 후반은 α_min, decoder 초반은 1.5×α_min 상한.

#### ER 공개 코드 실행 계약 — 사용자 승인 순서 변경

ER을 QUAD 보완보다 먼저 검증한다. QUAD `ce_buffer.py`의 현재 batch와 replay batch를 **각각 update**하는 경로이며, `vqa_model.py:862–875`의 답변 score-weighted token CE를 사용한다. Teacher/distillation은 없다. Prototype 없이 실행하는 실제 flag는 `--proto_type both`다(`kl_lwf.py:905–924`); 기본 q_proto의 미생성 prototype 참조 실패를 로컬에서 재현했고 both 지정 후 tiny VLT5의 finite loss/gradient 및 parameter update를 확인했다.

학습 flag는 VQACL 공식 launcher의 AdamW/batch80/lr1e-4/3 epochs/from_scratch, replay5000, standard G-1, beam5를 따른다. 공개 optimizer는 constant-with-warmup이며 visual group마다 재생성된다. Seed 기본값66666 한 개의 최초 실행은 pilot이다. Smoke만 1 epoch, 그룹별 train/replay cap160, task별 test cap100으로 제한하며 본 실험 수치로 쓰지 않는다. `build_vision_projector`는 config에 `mm_projector_type`이 없으면 linear로 생성하므로 논문 서술의 2-layer MLP와 같다고 가정하지 않는다. 실행 시 실제 config를 확인한다.

`--num_beams 5`는 launcher에 유지하지만 `ce_buffer.py:predict`가 `test_step(batch)`로 호출하면서 전달하지 않는다. 실제 생성은 model config 기본값을 사용한다. 공개 코드 재현 결과를 “beam5 실행”이라고 표기하지 않으며 manifest에도 이 차이를 보존한다.

ER 실행 게이트 기록(본 실험 성능표와 별도):

| 실행 | 조건 | AP / Forget | 판정 |
|---|---|---|---|
| `er-smoke-20261027-175428-847318` | 1 epoch, visual-group train/replay cap160, test100/task | 11.68 / 14.744444444444447 | exit0, 10 checkpoint, 55개 유한 matrix 점수 |
| `er-reload-20261027-204025-704923` | 마지막 smoke checkpoint, 동일 test100/task | 마지막 행의 10개 점수 정확 일치 | strict load·예측 coverage 통과, S09x exit0 |
| `er-full-20261027-211948-591833` | 3 epochs, train/val/test cap 없음, 기존 공개 코드 계약 | 37.7480 / 5.7111 | exit0, 10 checkpoint·55개 유한 점수, 2h35m56s; 원본 회수·checksum·로컬 metric 재계산 일치 |

QUAD 보완은 `paper_acd`라는 별도 논문 기반 이식 경로다. 실제 joint-encoder self-attention CE + soft output CE, 동일 replay 입력, object-category matching 수정, 과거 이미지 feature I/O 제거를 포함한다. Encoder만 사용·valid-query 평균·replay dropout 비활성화는 명시적 이식 관례다. 저장 답변 prefix와 metadata는 남으므로 순수 질문만 저장하는 구현과 동일하다고 주장하지 않는다. S12b CPU 검증,10-task GPU smoke·S12j 새 프로세스 reload와 full pilot 완주·S12p 원본 회수 검증을 확인했다. Native `ours.py`의 `Loss_mem`은 고정0 표시이므로 QR/ACD 측정치로 쓰지 않는다. Batch40/AdamW/lambda0.1을 유지하며 smoke만 epochs1/train cap160/valid cap100, full은 epochs3/no caps다. 원 launcher의 beam5 미전달과 실제 config 기본값(num_beams1, projector linear)을 기록한다.

QUAD 실행 게이트 기록(본 실험 성능표와 별도):

| 실행 | 조건 | AP / Forget | 판정 |
|---|---|---|---|
| `quad-paper-smoke-20261028-122718-178078` | paper_acd port, 1 epoch, visual-group train/replay cap160, test100/task | 19.13 / 6.0888888888888895 | 학습 exit0, 10 checkpoint·55개 유한 점수, 11분22초; 출력 matrix 로컬 재계산 일치, 원본 회수 대기 |
| `quad-paper-reload-20261029-092659-044950` | 위 smoke 마지막 checkpoint, 동일 test100/task | 마지막 행의 10개 점수 정확 일치 | strict load·10×100문항 예측 coverage·S12j exit0; S12l에서 평가 경로와 verification.json 확인 |
| `quad-paper-full-20261029-095229-006161` | paper_acd port, 3 epochs, train/val/test cap 없음, batch40/AdamW/lambda0.1 | 39.049 / 6.430 | 학습 exit0,10 checkpoint·55개 유한 점수,3시간13분9초; 원본 회수·외부/내부 hash·원본 matrix 재계산 일치 |

근거: 사용자 `S12g-quad-status-20261028-193818-wFEZAK.log`. Task별 점수의 큰 변동과 q_type stage의 전 task 0점을 그대로 보존한다. 축소 smoke만으로 full 성능이나 변동 원인을 단정하지 않는다. 조회 당시 GPU0 사용률98%의 소유 프로세스는 이 출력만으로 알 수 없으며, 후속 평가는 유휴 GPU를 다시 선택한다.

#### ER full standard pilot — 2026-10-28 확인

근거: 사용자 `S10b-er-status-20261028-105417-SXKACB.log`와 S11d 회수 bundle. 시작21:19:51→종료23:55:47(+09:00), 9,356초. 관측된 nonfinite loss0/cap 메시지0. 출력 matrix 전사 검산, S11 서버 원본 JSON 검산, S11d 로컬 회수 원본 검산이 모두 일치했다. 원본 archive는 `artifacts/sclab3/er-full-20261027-211948-591833-collect-hzAhfP/er-collect-u9qr020j.tar.gz`(14,774 bytes, SHA256 `bd819f71a3764387e602baf09d6def60b9b7a78ae6940503f40d6b729181b97b`)에 보존하며 14개 내부 파일 hash도 확인했다. 회수된 manifest와 pip-freeze에서 epoch3/no caps/from_scratch, torch2.0.1+cu118/Transformers4.2.1/protobuf3.20.3을 확인했다.

| 비교 | AP | Forget (이전 최대값 기준) |
|---|---:|---:|
| VQACL 논문 ER | 36.99 | 5.99 |
| 공개 코드 ER pilot | 37.7480 | 5.7111 |
| 차이 (pilot − 논문, pp) | +0.7580 | −0.2789 |

| Task | 학습 직후 | 마지막 stage | 마지막 stage 전 최대 | Forget |
|---|---:|---:|---:|---:|
| recognition | 31.10 | 18.47 | 31.10 | 12.63 |
| location | 29.74 | 26.30 | 29.74 | 3.44 |
| judge | 66.03 | 61.37 | 66.03 | 4.66 |
| commonsense | 66.45 | 63.33 | 67.07 | 3.74 |
| count | 34.57 | 29.94 | 34.57 | 4.63 |
| action | 57.71 | 50.77 | 57.71 | 6.94 |
| color | 50.16 | 43.80 | 50.16 | 6.36 |
| type | 34.71 | 26.91 | 34.71 | 7.80 |
| subcategory | 47.94 | 46.74 | 47.94 | 1.20 |
| causal | 9.85 | 9.85 | — | 除外 |

Forget는 첫9 task의 이전 최대값−최종값 평균이다. Commonsense의 이전 최대는 diagonal66.45가 아니라67.07이다. Recognition 망각12.63pp가 가장 크고 type7.80pp, action6.94pp가 뒤따르지만 이 한 stream만으로 원인을 단정하지 않는다. 수치 차이는 통계적 우위의 증거가 아니며, AdamW/linear projector/beam 미전달/validation−9/단일 seed 등 공개 코드 조건 차이를 유지한다. Full checkpoint의 별도 프로세스 재평가는 아직 하지 않았고 이전 smoke reload만 통과했다. Peak VRAM은 측정하지 않았으므로 순간 관측치를 peak로 보고하지 않는다.

#### QUAD paper_acd port full pilot — 2026-10-29 확인

근거: 사용자 `S12m-quad-full-status-20261029-152934-3SCfPo.log`, 서버 S12o collector 및 로컬 `S12p-quad-fetch-20261029-174938.log` exit0. 시작09:52:32→종료13:05:41(+09:00),11,589초, 학습 exit0,10 checkpoint·55개 유한 점수. 회수 원본은 `artifacts/sclab3/quad-full-20261029-095229-006161-collect-l3KBuq/quad-collect-jb4apk5s.tar.gz`(24,317 bytes, SHA256 `027785823f12d9a5fba0f62acba627e2161777d0678daf8760cd3bc4e0b09842`). 에이전트가 외부 SHA·19개 내부 hash를 검증하고 원본 matrix로 AP39.049/Forget6.430000000000002를 직접 재계산했다. Manifest·source patch SHA·pip-freeze·실행시간·allocator peak도 대조했다. Checkpoint와 전체 run.log는 회수하지 않았으며 기존 전사 기록은 별도 보존한다.

| 비교 | AP | Forget (이전 최대값 기준) |
|---|---:|---:|
| QUAD 논문 Table 1 | 39.25 | 4.91 |
| QUAD paper_acd port pilot | 39.049 | 6.430 |
| 차이 (port − 논문, pp) | −0.201 | +1.520 |
| 기존 ER 공개 코드 pilot | 37.748 | 5.7111 |
| 차이 (port − ER, pp) | +1.301 | +0.7189 |

| Task | 학습 직후 | 마지막 stage | 마지막 stage 전 최대 | Forget | 최종점수 − ER (pp) |
|---|---:|---:|---:|---:|---:|
| recognition | 30.06 | 16.31 | 30.06 | 13.75 | −2.16 |
| location | 30.15 | 26.14 | 30.15 | 4.01 | −0.16 |
| judge | 64.87 | 62.55 | 64.87 | 2.32 | +1.18 |
| commonsense | 68.14 | 63.34 | 68.59 | 5.25 | +0.01 |
| count | 37.49 | 33.62 | 37.49 | 3.87 | +3.68 |
| action | 60.39 | 51.08 | 60.39 | 9.31 | +0.31 |
| color | 56.38 | 52.45 | 56.38 | 3.93 | +8.65 |
| type | 38.42 | 24.27 | 38.42 | 14.15 | −2.64 |
| subcategory | 49.51 | 48.23 | 49.51 | 1.28 | +1.49 |
| causal | 12.50 | 12.50 | — | 제외 | +2.65 |

ER보다 평균 정확도는 높지만 평균 망각도 더 크다. Forget의 주요 항목은 type14.15pp, recognition13.75pp, action9.31pp다. Commonsense의 이전 최대는 학습 직후68.14가 아니라 count stage의68.59다. 조건이 다른 단일 pilot 비교이며(batch40 vs ER80, 다른 objective/업데이트 경로), 원인·통계적 우위나 원저자 구현과의 동등성을 단정하지 않는다. Test 점수에 맞춘 재튜닝은 하지 않는다.

학습 worker의 **PyTorch allocator** peak는 allocated10,085,865,472 bytes(**9.3932GiB**), reserved10,517,217,280 bytes(**9.7949GiB**)다. 비-PyTorch CUDA 할당을 제외하므로 전체 NVML VRAM peak와 동일하지 않다. 실행 시간은 ER보다2,233초(37분13초) 길지만 공개 launcher batch/objective 차이와 측정 조건을 유지해 보고한다. 별도 프로세스 reload가 검증한 것은 이전 smoke checkpoint이며 full checkpoint의 별도 재평가는 아직 하지 않았다.



#### SCoT 준비 게이트 — 2026-10-29

S13a에서 pinned revision `99ced5253f5453906e364fd4b27669b18dea8ea4`의 tracked clean 상태, 데이터 링크, torchrun entrypoint를 확인했다. 기존 T5 파일은 있으나 새 checkout의 `models/t5-base`는 아직 없고 weight 로드·GPU smoke는 수행하지 않았다.

`task_vector_euc` import를 공개 tree의 `task_vector`로 바꾸기 전, [논문](https://media.eventhosts.cc/Conferences/ECCV2026/pdfs/6213.pdf) §§4.2–4.4 식(4)–(8), §5, Table4와 [고정 원본 helper](https://github.com/anand-patel05/SCoT/blob/99ced5253f5453906e364fd4b27669b18dea8ea4/VL-T5/src/task_vector.py#L242-L309)를 대조했다.

| 항목 | 원문 layer-wide 수식 | 공개 helper |
|---|---|---|
| 충돌 projection | 해당 layer task vector에 식(7) 적용 | `is_linear_param`에 해당하는 weight만 projection; cosine은 전체 layer |
| 비선형·기반 파라미터 | 식(6)의 동일 layer alpha | 고정0.5 평균, projection·depth cap 제외 |
| 초기 decoder cap | 초기 decoder layer, 1.5×alpha_min=0.12 | EncDecAttention weight만; SelfAttention·FFN에는 미적용 |

서버와 SHA가 일치하는 원본 helper를 CPU에서 실행했다. 후반 encoder LayerNorm offset2→6의 병합은 코드4.0/원문 수식2.32, 초기 decoder SelfAttention offset1→3은 코드1.90/원문 수식1.24였다. 같은 decoder의 cross-attention은 둘 다1.24였고, 충돌 layer에서도 선형 부분 projection과 전체 layer projection의 결과 차이를 확인했다. 합성 수치 검증이지 학습 성능 근거가 아니다. 이는 원문 식을 layer 전체에 적용한 해석과의 차이이며 저자 의도나 논문 실행 구현을 확정하지 않는다. 이후 사용자가 두 조건의 별도 실행을 승인하여 선택 게이트를 해소했다(`CLMoE-VQE-mk2.2.1`). GPU 실행은 각 조건의 smoke/reload 게이트 이후다.

**사용자 승인된 두 조건 비교 계약**

| 조건 | Public helper (`mk2.2.2`) | Paper-equation port (`mk2.2.3`) |
|---|---|---|
| 공통 실행 patch | `0001-execution.patch` | 동일 |
| 병합 변경 | `task_vector.py` 원본 SHA `c3d670a6b136bd536568f6475029a269a9dc9d95f847fba52abc3795853ee1c5` 유지 | 추가 `0002-paper-consolidation.patch` |
| 수식 적용 대상 | 저자 helper의 필터·예외 처리 유지 | 각 block의 모든 floating parameter에 cosine·projection·같은 alpha 적용 |
| Depth cap | 후반 encoder 선형 weight0.08, 초기 decoder cross-attention0.12 | encoder8–11 전체0.08, decoder0–3 전체0.12 |
| Block 외 파라미터 | 저자 shared group·예외 처리 | shared grouping 유지, depth cap 없이 동일 수식 적용(명시적 이식 관례) |
| Zero-norm cosine | 1 | 식(4)의 분모 epsilon에 따라0 |
| 결과 명칭 | 공개 helper 기반 재현 | 논문 수식 기반 이식; 원저자 실행과 동등하다고 주장하지 않음 |

공통 조건은 VQAv2 standard/G-1, 동일 데이터·task order·replay5000, 공개 launcher의 AdamW1e−4/batch80/valid batch100/3epochs/fp16/gradient accumulation1/from_scratch다. `param.py`가 기본 seed66666으로 torch/random/numpy를 설정하므로 임의 seed를 추가하지 않는다. 초기 checkpoint의 실제 tensor 일치를 이후 두 smoke에서 확인하며, GPU 비결정성까지 제거됐다고 주장하지 않는다. 초기화·beam flag 미전달 등 기존 논문–launcher 차이는 두 조건 모두 유지한다. 조건별10-task smoke(epochs1/train160/valid100)와 새 프로세스 reload 통과 후 no-cap full을 별도 유휴 GPU에 실행한다. 데이터·학습 예산을 GPU 수에 맞춰 줄이지 않는다.

공통 patch는 누락 import를 공개 helper로 연결하고, 실제 forward가 사용하지 않는 Q/V prototype 파일 save/load를 제거하며, standalone eval을 해당 output의 final_model_tv.pth strict load로 고친다. Native scorer/metric을 바꾸지 않고 matrix를 stage마다 저장한다. 원본 checkout은 그대로 두고 새 code tree 두 개에 적용한다.

**환경·검증 상태:** 기존 QUAD 환경(torch2.0.1/Transformers4.2.1)의 실제 tiny VLT5 실행에서 `layer_head_mask` 인자 불일치가 발생했다. 모델 코드를 shim으로 바꾸지 않았다. 별도 로컬 Python3.10.21/torch2.2.2+cpu/Transformers4.30.2에서 두 조건 모두 실제 저장-checkpoint task vector·6개 수치 시나리오·재구성·strict reload·키 불일치 차단·matrix 저장과 tiny native VLT5 forward/backward/update/generation·재로드 예측 일치를 통과했다. 로컬 tokenizer/config는 합성 fixture이며 실제 서버 데이터·scorer·AMP·DDP·전체 Trainer 생성·GPU smoke를 검증한 것은 아니다. **2026-10-30 서버 S13c도 exit0·CPU_GATE_PASS public paper로 통과했다.** 준비 경로는 `~/midori/runs/s13c-scot-prepare-20261030-091734-xngw5c4d`이며, 기존 SCoT 환경 버전 확인·두 독립 code tree·캐시 T5의 단일 export/공유·분리 runtime cache·두 CPU gate가 완료됐다. 근거는 사용자 `S13c-scot-prepare-20261030-091734-7gDkiQ.log`. GPU smoke·초기 tensor 동등성·새 프로세스 final checkpoint 평가는 아직 수행하지 않았다.

**두 조건 smoke 실행·판정 도구:** `launch_scot_smoke.py --prepare <S13c 경로>`는 두 별도 GPU와 port를 재확인하고 fresh pinned source에 공통 patch/public 또는 공통+paper patch를 적용한다. 실제 native runtime import·인자·config·tokenizer CPU preflight가 두 조건 모두 통과해야 학습을 시작한다. 실행 중 환경 설치나 알고리즘·scorer 변경은 없다. `status_scot_smoke.py --pair <pair 경로>`는 성공 종료·native save marker·전체 matrix와 checkpoint 존재를 구분하며, initial checkpoint를 실제 CPU deserialize하여 모든 key/dtype/shape/tensor 일치를 비교한다. 초기 tensor 비교 결과는 파일 identity가 바뀌면 재사용하지 않는다. Native smoke 완료 표시도 별도 새 프로세스 final reload gate를 대체하지 않는다.

**전송 상태 — 2026-11-02:** 사용자 S13d exit0으로 `~/midori/src/tools/scot-smoke-upload-lzk64u`에 실행기·상태 조회기·checksum 전송 완료. 전송 시점에는 GPU 학습이나 초기 tensor 동등성의 실제 결과가 없었으며 기존 pilot/full 수치표는 변경하지 않았다.

**S13f 초기화 비교 — 2026-11-02:** 실제 pair `/data/midori/runs/scot-dual-smoke-20261102-090930-lzxb92bc`에서 public/paper 각각268개 key의 dtype·shape·tensor 값이 전부 일치했다(`exact_equal=true`, mismatch0). 이는 초기 checkpoint 동등성의 증거이며 GPU 학습 결정성이나 방법 성능의 증거가 아니다. 사용자 로그 후반에는 compute apps없음과 status 명령 exit0만 포함되어 있으므로, 각 학습의 완료/exit code·55개 score·최종 checkpoint·비용은 아직 미판정이다. 기존 S13f 로그 요약 확인 후 별도 final reload gate로 진행한다.

**S13g smoke 실행 결과 — 2026-11-02:** 위 pair에서 public(L40)827초, paper(L40S)857초에 각각 exit0으로10-task 실행을 마쳤다. 두 조건 모두55개 유효 점수와21개 checkpoint 파일을 남겼으며 replay marker45회가 확인됐다. Worker PyTorch allocator peak는 둘 다 allocated6.7893GiB/reserved9.21875GiB이며 전체 NVML VRAM이 아니다. 두 조건의 모든 점수가0(AP0/Forget0)인 것은 진단 대상으로 기록하고 full 재현값 표에는 넣지 않는다. Forget0도 보존 성능의 증거가 아니다. **실행·저장 완료는 확인했지만 실제 학습/예측 유효성과 fresh-process reload는 미확인**이며 full은 보류한다. 다음 CPU 진단은 기존 log와 anchor→첫 task LAST/final의 저장 tensor 변화·비유한 값만 읽고, 학습 예산·AMP·scorer를 바꾸지 않는다.

**S13i 저장 가중치 판정 — 2026-11-02:** 두 조건 모두 첫 `q_recognition_LAST.pth`와 `final_model_tv.pth`가 초기 checkpoint의268개 floating tensor와 정확히 동일하고, 비유한 tensor는0개였다. 따라서 이번 smoke는 유효 학습 게이트를 통과하지 못했다. 유한 loss 출력이나 exit0, 전부0인 평가 결과의 재로드 일치로 이를 대체하지 않는다. Scheduler-before-optimizer 경고와 그룹별2-batch 실행은 AMP skip 가능성을 뒷받침하지만, 실제 loss-scale/optimizer 호출 이력은 미관측이다. 공개 FP16 실행 경로의 계측과 승인된 공통 실행 수정 여부 결정 전 full은 계속 보류한다.

**S13j AMP 실행 수정 검증 — 2026-11-02:** 사용자 승인 범위에서 public/paper 공통으로 scaler 재생성을 제거하고 skip 시 scheduler 진행을 막는 `0003-amp-update.patch`를 준비했다. 원본/수정 native 제어 흐름의 실제 CPU FP16 수치 검증은6시도에서 원본0회, 수정본 각각4회 optimizer 업데이트 및 실제 가중치 변화를 보였다. 상시 회귀 테스트2개도 통과했다. CPU fixture 결과이며 VLT5 CUDA 학습 성능으로 보고하지 않는다. 원본4시도 계측 증거가 없으면 수정 smoke를 차단한다. 수정 실행은 기존 공개 실행과 구분해 기록하며 FP16·기본 scale·학습 예산·seed·병합 수식을 유지한다. 서버의 실제 AMP 원인·수정 smoke·저장 가중치 변화·예측 유효성·fresh-process reload 확인 전에는 유효 학습이나 전체 재현 성공을 선언하지 않는다.

**S13m 원본 CUDA 계측 — 2026-11-02:** public/paper 모두4회 AMP 시도가 비유한 gradient(found_inf1, clip norm nan)로 생략되어 실제 optimizer 호출0이었다. 그룹 경계에서 감소한 scale16384가 새 scaler의65536으로 되돌아갔고, 업데이트가 없어도 그룹 내 LR은0.0001→0.00005로 진행했다. 원본 실행의 실패 기전을 이4시도에서 확인했지만, 첫 task 완주나 수정본 학습 성공을 뜻하지 않는다. 공통0003 수정10-task smoke가 다음 검증이며 재현 성능 표에는 아직 값을 추가하지 않는다.

**S13o 수정 CUDA 실행 중간 관측 — 2026-11-02:** 두 조건 모두 약143초에2-stage/유효 matrix3개, AMP30시도 중 실제 optimizer17회와 scaler1개를 관측했다. 적용된17회의 gradient norm은 모두 유한하고 found_inf0이다. 시도28 skip 뒤 시도29에서 LR이 유지되어 scheduler 수정도 실제 경로에서 확인됐다. 이는 업데이트 회복의 중간 증거이며 최종 성능·저장 가중치 변화·10-task 완주·reload 검증을 대체하지 않는다. 현재 점수 크기는 이 로그에 없으므로 양의 점수나 재현 성능을 주장하지 않는다.

**수정 smoke 완료·점수 문제 미해결 — 2026-11-02:** public917초/176 optimizer update/14skip, paper913초/175 update/15skip으로 모두190시도·10-stage·exit0을 확인했다. 적용된 gradient는 전부 유한하고 scaler는 각각1개였다. 그러나55개 matrix 항목이 유효한 상태에서도 AP/Forget 및 모든 최종 task 점수는0이다. 이는 공통 AMP 실행 수정 조건의 smoke 결과이지 원 논문 재현값이 아니다. 저장 가중치 변화·예측 유효성·reload 진단을 계속하며 full은 보류한다.

**DC1 저장 가중치 진단 — 2026-11-03:** 전송 무결성 검증 뒤 CPU job2670347에서 수정 smoke의 실제 checkpoint를 로드했다. Public/paper 초기268개 key가 정확히 일치했고, 각 최종 checkpoint는 초기 대비268개 key 모두 변경·비유한 key0이었다(state-dict의 tied alias 포함). 첫 task LAST는 둘 다 변경0이며 최초 실제 optimizer 호출이 시도11인 audit와 일치한다. 최종 최대 절대 변화는 public0.0023229122/paper0.0018626451이다. 업데이트 회복은 저장 파일에서도 확인됐으나 AP0 문제는 남아 있으며, 다음은 동일한 원본 평가 입력에서 생성 token/답변·scorer·fresh-process reload를 확인한다.

**DC1 native 생성·reload 진단 — 2026-11-03:** CPU 입력 검증 job2670649 후 GPU job2670654(RTX3090, Python3.10.21/torch2.2.2+cu121/Transformers4.30.2)에서 public/paper를 각각 새 torchrun 프로세스로 실행했다. 각각 final268개 key를 strict load(missing/unexpected0, 유한)했고 동일1000문항의 최종10-task 점수가 원래0점과 일치했다. 빈 답변/특수 토큰만 답변은0이지만, 양쪽 모두1000개가 EOS 없이20-token 길이에 도달했다. 반복 패턴은 public921개/paper930개, native annotator credit 양수는 양쪽0개다. 실제 generate는 원래 코드대로 beam/max-length override 없이 호출됐으며 추가 생성·학습·scorer 변경은 없다. 진단 exit3(품질 flag)를 torchrun이 실패 상태로 전달했으나 모델 실행 예외는 없었다. Reload 동등성 통과와 예측 유효성 실패를 구분한다. 원본 출력: `artifacts/yonsei-dc1/scot-native-reload/{public,paper}-2670654.json`.

**초기화 불일치의 실제 가중치 증거 — 2026-11-03:** 원래 `from_scratch=True` 경로는 `trainer_base.py:225–245`에서 pretrained load 이후 Linear/Embedding을 std1 정규분포로 다시 초기화한다. 공개 `VQACL_train.sh:34`에도 이 flag가 있어 로컬 launcher가 새로 만든 변경은 아니다. CPU job2670704에서 초기 checkpoint와 T5 backbone의 이름 대응260개 key 중 동일 형상256개를 비교했다:62개 동일,194개 변경(나머지4개는 vocabulary resize로 형상 차이; tied alias 포함). 예를 들어 encoder block0 query weight std는 backbone0.03550876, 초기1.00029230이다. [SCoT 원문](https://media.eventhosts.cc/Conferences/ECCV2026/pdfs/6213.pdf) §4/§4.1 pp.5–6은 pretrained anchor를 명시하지만 공개 실행은 이를 재초기화한다. 이는 확인된 프로토콜 불일치이며, 0점의 유일 원인이나 flag 제거의 효과를 입증한 것은 아니다. 초기화 변경 비교는 별도 승인 대상이며 기존 smoke·full 보류를 유지한다. 증거: `initial-backbone-2670704.json`(동일 artifact 디렉터리).

**승인된 pretrained 보존 통제 smoke 완료 — 2026-11-03:** 원래 smoke 인자와 비교해 `from_scratch=True→False` 및 output 경로만 달라졌음을 실행 중 검증했다. Epoch1/train topk160/valid topk100/seed66666/FP16/replay5000/각 병합 수식/native scorer·decoding은 유지했다. 새 조건은 공개 launcher 재현이 아니라 초기화 변경 진단이다. Public job2670873(node02,19분58초), paper job2670874(node15,18분47초)는 RTX3090에서 학습+새 프로세스 reload를 완료했고 SLURM exit0:0이다. 각 초기화에서 pretrained tensor260개(vocabulary resize 전 prefix·tied alias 포함) 보존과 양쪽 전체 초기 state hash 동등성을 확인했다.

| 초기화 변경 smoke | AMP 시도 / 실제 update / skip | AP | Forget | BWT | 최종1000문항 중 native credit>0 |
|---|---:|---:|---:|---:|---:|
| public helper | 190 / 186 / 4 | 27.51 | 1.5889 | 14.9889 | 319 |
| paper 수식 | 190 / 185 / 5 | 24.20 | 0.6889 | 14.8333 | 288 |

양쪽 scaler1개, 모든 적용 gradient 유한, 첫 실제 optimizer 호출에서 가중치 변경을 확인했다. 각10-stage/55개 matrix·21개 native checkpoint가 생성됐고, AP/Forget 재계산은 native 출력과 일치했다. Fresh reload는 각각 최종10-task 점수와 일치하며 strict load에 missing/unexpected/nonfinite key가 없다. 각1000개 답변 모두 EOS를 포함하고 빈 답변·special-only·반복 패턴0이다. 이는 모든 답변 정답이나 완전한 의미 품질을 보장하지 않는다.

| 최종 task(native soft score %) | public control | paper control |
|---|---:|---:|
| recognition | 4.4 | 3.8 |
| location | 10.8 | 6.3 |
| judge | 54.1 | 41.8 |
| commonsense | 70.0 | 54.5 |
| count | 32.4 | 32.4 |
| action | 34.0 | 29.3 |
| color | 31.9 | 31.2 |
| type | 5.5 | 9.5 |
| subcategory | 29.0 | 28.3 |
| causal | 3.0 | 4.9 |

**해석·제한:** AMP 수정 뒤에도 남았던 전부0점·EOS 없는 반복 생성은 이 승인된 초기화 변경 조건에서 해소됐다. 원래 학습은 SCLAB L40 계열, 새 control은 DC1 RTX3090이므로 동일 하드웨어의 단독 인과 분리 실험은 아니다. 원래 partition의 과거 content hash도 없어 현재 원본 자산의 인증·metadata 일치까지만 확인했다. 이 smoke 점수로 public/paper 병합 수식을 선택하거나 논문 full 수치와 비교하지 않는다. 아래 full 진행과 이 smoke 결과를 구분한다. 증거: `artifacts/yonsei-dc1/scot-initialization-control/analysis.json`, 조건별 `provenance.json`, 전체 matrix/AMP audit 및 `*-reload/diagnosis.json`.

**승인된 full 진행·수치 실패 진단 — 2026-11-03:** uncapped train/replay/validation/test 및3epochs로 실행한 public2671319/paper2671320은 모두 두 번째 task `q_location/G2/epoch1`에서 비유한 loss로 중단됐다(각5,132 AMP 시도/5,127 update/5 skip). Full AP/Forget 결과는 없으며 중간 stage 점수를 전체 결과로 사용하지 않는다. 동일 조건 실패 snapshot capture2671450과 단일-batch replay2671458에서 모델 state는 모두 유한하지만 FP16 `encoder.block.10.layer.1.dropout`의 Inf가 다음 LayerNorm의 NaN과 loss=NaN으로 전파됨을 확인했다. 같은 model/batch/RNG의 FP32/BF16 forward loss는1.009681344/1.009586573, 비유한 module output0개다. 진단에는 optimizer update가 없고 full 안정성·성능 증명이 아니다. 사용자가 BF16 full을 명시 승인하여 public2671703/paper2671704를 동일 pretrained 초기화에서 새로 제출했다. 원 데이터·3epochs·seed66666·batch80·학습률·memory5000·native inference·기존 GradScaler는 유지하고 training autocast dtype만 BF16으로 변경한다. Native `--fp16`는 기존 AMP 활성화 gate로 유지되지만 실제 dtype은 매 train_step 관측 및 별도 provenance로 검증한다. BF16 full 완료와 fresh reload는 아직 확인 전이다. 증거 `artifacts/yonsei-dc1/scot-full-standard/`.

**BF16 full standard 완료 — 2026-11-04:** public2671703와 paper2671704는 학습+전체 fresh reload를 각각5시간29분55초/5시간25분41초에 마쳤다(SLURM COMPLETED, exit0:0). CPU2671705의 최종 검증도 통과했다. 아래는 smoke가 아닌 native 전체 standard task stream 결과다.

| 초기화 보존 + BF16 full | AP | Forget | BWT | 실제 update / skip | 최종 평가 문항 |
|---|---:|---:|---:|---:|---:|
| public helper | 47.614 | 0.1933 | 2.8600 | 35,532 / 0 | 23,461 |
| paper 수식 | 47.802 | 0.2233 | 2.9456 | 35,532 / 0 | 23,461 |

각 조건10-stage/55개 점수·21checkpoint, pretrained260개 보존·동일 초기 state, 모든 train_step BF16 및 유한 loss/적용 gradient를 확인했다. Native AP/Forget와 재계산이 일치하고 별도 프로세스 strict reload가 최종10-task 점수 및 전체 ordered question coverage와 일치한다. 양쪽 모두23,461개 생성에 EOS가 있고 빈 답변/special-only/반복 패턴0; positive native credit은 public14,426개/paper14,435개다. 품질 flag 부재가 모든 답변 정답을 뜻하지 않는다.

| 최종 task(native soft score %) | public BF16 full | paper BF16 full |
|---|---:|---:|
| recognition | 37.11 | 37.41 |
| location | 34.50 | 33.98 |
| judge | 72.93 | 72.37 |
| commonsense | 69.59 | 70.55 |
| count | 38.01 | 38.43 |
| action | 64.07 | 63.64 |
| color | 51.25 | 51.28 |
| type | 40.84 | 41.66 |
| subcategory | 54.59 | 54.10 |
| causal | 13.25 | 14.60 |

**Full 결과의 범위:** 원 launcher와 초기화·정밀도가 다르고 단일 seed이므로 논문 수치 대비 동일 조건 재현이나 통계적 우월성을 주장하지 않는다. 이 test 결과로 수식을 선택하지 않는다. 증거: `artifacts/yonsei-dc1/scot-full-standard/analysis.json`, `full-summary-2671705.json`, 조건별 native matrix/AMP audit 및 fresh reload `diagnosis.json`. 이후 완료된 composition·분석은 아래에 별도로 기록한다.

**VQAv2 5-fold composition 및 C1 완료 — 2026-11-06:** CPU2684983(full), CPU2685199(C1)가 양 조건 G1–G5 전체 학습·fresh reload를 인증했다. 아래 값은 fold별 native 지표의 비가중 평균이며, fold 내부 Seen 점수는 기존 문항 수 가중 집계를 유지한다. Recognition을 제외한9개 task의 Novel/Seen 평가다.

| 승인된 pretrained+BF16 조건 | Novel AP | Novel AF | Novel BWT | Seen AP | Seen AF | Seen BWT |
|---|---:|---:|---:|---:|---:|---:|
| full public | 46.4060 | 1.7263 | 2.0737 | 47.8304 | 0.7203 | 2.4777 |
| full paper | 46.8647 | 1.1418 | 3.1467 | 47.7169 | 0.6212 | 2.7327 |
| C1 public | 46.5198 | 1.8315 | 0.1267 | 48.2582 | 1.2252 | 0.1010 |
| C1 paper | 46.5198 | 1.8315 | 0.1267 | 48.2582 | 1.2252 | 0.1010 |

각 행의5개 fold 합계147,066 BF16 update/skip0을 확인했다. C1 standard도 CPU2685197 검증을 통과했으며 public/paper 각각 AP48.1020/AF0.3544/BWT0.9944,35,532update/skip0이다. C1은 명시된 uniform interpolation 이식 조건이며, 이 결과를 보고 설정을 변경하지 않는다. 실제 근거는 `artifacts/yonsei-dc1/scot-remaining/`의 `composition-full-summary-2684983.json`, `ablation-c1-vqav2-composition-full-summary-2685199.json`, `ablation-c1-vqav2-standard-full-summary-2685197.json`이다.

**C1+C2 standard 완료 — 2026-11-06:** CPU2685198의 `ablation-c1-c2-vqav2-standard-full-summary-2685198.json`이 양 조건 full 학습·fresh reload를 인증했다. Public AP48.2640/AF−0.0078/BWT1.6889, paper AP48.4000/AF−0.0544/BWT2.1678이며 각35,532 BF16 update/skip0이다. 음수 AF는 native 정의의 결과로 보존하고0으로 자르지 않는다. C1+C2 composition과 나머지 구성요소의 완료를 뜻하지 않는다.

Standard의 stage별100점 전이 행렬과 학습 곡선도 CPU2685040 검증 및 PDF/PNG 생성을 마쳤다. NExT-QA 첫 양 조건은 native 학습2,385update/skip0·17checkpoint까지 진행했지만, `json.dumps` 기반 저장을 `json.dump` 관찰기가 놓쳐 종료 검증에 실패했다. 기존 실패 기록을 보존하고 저장 경로를 VQAv2와 같은 관찰 가능한 방식으로 수정했다(실제36점 행렬 값 불변, 관찰 stage0→8 확인). Fresh reload가 끝나기 전에는 NExT-QA 완료 결과로 사용하지 않는다. 나머지 ablation·미공개 설정 차단도 전체 완료와 구분한다.

#### SCoT 완료 campaign 종합 — 2026-11-12

**범위·증거:** `artifacts/yonsei-dc1/scot-remaining/watchdog/collected/<검증ID>.json` 34개 원본을 canonical `watchdog-verdicts.json`에 대조해 기존 collector로 재검증했다. 모두 passed이며 `watchdog/analysis.json`의 지표·원본 SHA-256과 일치한다. 이34개는 VQAv2 ablation32묶음(152 runs), full composition1묶음(10 runs), NExT-QA standard1묶음(2 runs)이다. 별도 `scot-full-standard/full-summary-2671705.json`의 VQAv2 standard2 runs까지 합쳐166 runs다. 숫자166은 성공한 현재 조건 수이지 모든 과거 제출·실패 횟수가 아니다. 복구6개도 학습 exit0·fresh reload·네 전체 검증 묶음 통과를 확인했다.

**조건·지표:** public은 공개 helper 기반, paper는 논문 수식의 layer-wide 이식이며 둘 다 원저자 launcher와 동등하다고 주장하지 않는다. 승인된 pretrained 보존+BF16 조건이다. VQAv2는 seed66666, NExT-QA standard는 seed10이며 protocol별 예산·memory·scorer를 따랐다. AP↑, AF↓, BWT↑; 아래 값은 `AP / AF / BWT` 순서로 소수3자리 표시다. 음수 AF를0으로 자르지 않는다. Composition은5개 fold별 native Novel 지표의 비가중 평균이며,5개 독립 seed 반복을 뜻하지 않는다. Seen/All 수치는 원본 분석에 별도로 보존한다.

##### 기본 설정 결과

| 프로토콜 | public AP / AF / BWT | paper AP / AF / BWT | 검증ID |
|---|---:|---:|---|
| VQAv2 standard | 47.614 / 0.193 / 2.860 | 47.802 / 0.223 / 2.946 | 2671705 |
| VQAv2 composition Novel, 5-fold | 46.406 / 1.726 / 2.074 | 46.865 / 1.142 / 3.147 | 2684983 |
| NExT-QA standard, native WUPS | 37.866 / -0.903 / 6.716 | 37.545 / -0.863 / 6.406 | 2692484 |

NExT-QA의 과거 저장 관찰 실패는 수정 후 별도 실행2692482/2692483과 검증2692484로 해결됐으며 위 표는 성공한 대체 실행 결과다. VQAv2 standard의10×10 saved-stage 전이 행렬과 AP/AF/BWT 곡선도 별도 CPU2685040 검증 및 PDF/PNG 생성을 완료했다. 이를 모든 ablation의 전이 그림·비용 분석 완료로 확대하지 않는다.

##### VQAv2 standard 전체 ablation

`c1`은 uniform interpolation(α=0.5), `c1-c2`는 similarity 기반 interpolation, `c1-c2-c3`는 여기에 native conflict projection을 켠 조건이다. 이 세 조건은 depth cap을 끈다. Full은 projection과 기본 depth cap을 모두 사용한다. Depth 이름은 encoder–decoder 순서이며 early=0–3, mid=4–7, late=8–11; 기본 late–early는 위 full 행이다. Alpha 이름은 (α_min, α_max)=(0.05,0.30)/(0.15,0.60)/(0.30,0.80), 기본은(0.08,0.45)다. C1/MagMax처럼 public·paper 수식 차이를 제거하는 control의 두 행은 독립 seed 반복으로 세지 않는다.

| 조건 | public AP / AF / BWT | paper AP / AF / BWT | 검증ID |
|---|---:|---:|---|
| c1 | 48.102 / 0.354 / 0.994 | 48.102 / 0.354 / 0.994 | 2685197 |
| c1-c2 | 48.264 / -0.008 / 1.689 | 48.400 / -0.054 / 2.168 | 2685198 |
| c1-c2-c3 | 48.264 / -0.008 / 1.689 | 48.400 / -0.054 / 2.168 | 2685201 |
| depth-early-early | 48.430 / -0.066 / 2.771 | 47.616 / 0.123 / 2.599 | 2697517_0 |
| depth-early-mid | 48.119 / 0.119 / 3.000 | 47.728 / 0.198 / 2.950 | 2697517_2 |
| depth-early-late | 48.083 / 0.069 / 2.861 | 47.762 / -0.050 / 3.183 | 2697517_4 |
| depth-mid-early | 48.296 / -0.238 / 2.764 | 47.738 / 0.336 / 2.714 | 2697517_6 |
| depth-mid-mid | 48.399 / -0.121 / 3.036 | 48.225 / 0.350 / 3.059 | 2697517_8 |
| depth-mid-late | 47.891 / 0.250 / 2.529 | 47.616 / 0.297 / 3.611 | 2746487_3 |
| depth-late-mid | 48.408 / -0.050 / 3.598 | 47.523 / 0.130 / 3.488 | 2697517_12 |
| depth-late-late | 47.749 / 0.311 / 3.278 | 47.802 / 0.012 / 4.211 | 2697517_14 |
| memory-1000 | 45.998 / 0.854 / 1.348 | 46.373 / 0.601 / 1.881 | 2697517_16 |
| memory-2000 | 47.143 / 0.102 / 2.363 | 46.926 / 0.324 / 2.148 | 2697517_17 |
| memory-3000 | 47.332 / 0.117 / 2.949 | 46.902 / 0.389 / 2.751 | 2697517_18 |
| memory-4000 | 47.150 / 0.306 / 2.308 | 47.072 / 0.040 / 3.150 | 2697517_19 |
| alpha-005-030 | 47.055 / 0.388 / 4.776 | 47.145 / -0.129 / 5.694 | 2697517_20 |
| alpha-015-060 | 48.517 / -0.079 / 1.771 | 48.016 / 0.338 / 1.403 | 2697517_21 |
| alpha-030-080 | 48.472 / 0.903 / -0.201 | 48.424 / 0.816 / -0.363 | 2697517_22 |
| replay-off | 44.842 / 1.391 / -0.379 | 44.742 / 1.523 / -0.526 | 2697517_23 |
| magmax | 48.188 / 0.343 / 0.846 | 48.188 / 0.343 / 0.846 | 2697517_24 |
| magmax-replay-off | 45.641 / 2.206 / -1.579 | 45.641 / 2.206 / -1.579 | 2697517_25 |

##### VQAv2 composition 전체 ablation — Novel, 5-fold

| 조건 | public AP / AF / BWT | paper AP / AF / BWT | 검증ID |
|---|---:|---:|---|
| c1 | 46.520 / 1.831 / 0.127 | 46.520 / 1.831 / 0.127 | 2685199 |
| c1-c2 | 46.088 / 2.326 / 0.269 | 45.974 / 2.396 / 0.363 | 2685200 |
| c1-c2-c3 | 46.088 / 2.326 / 0.269 | 45.974 / 2.396 / 0.363 | 2746487_0 |
| depth-early-early | 46.245 / 1.809 / 1.315 | 46.262 / 1.623 / 1.935 | 2697517_1 |
| depth-early-mid | 46.504 / 1.431 / 1.950 | 46.440 / 1.595 / 2.185 | 2746487_1 |
| depth-early-late | 46.268 / 1.775 / 1.570 | 46.245 / 1.445 / 2.312 | 2697517_5 |
| depth-mid-early | 45.978 / 1.987 / 1.088 | 46.582 / 1.426 / 2.143 | 2697517_7 |
| depth-mid-mid | 46.558 / 1.471 / 1.844 | 46.144 / 1.902 / 1.737 | 2746487_2 |
| depth-mid-late | 46.553 / 1.838 / 1.792 | 46.399 / 1.230 / 2.821 | 2697517_11 |
| depth-late-mid | 46.743 / 1.533 / 2.395 | 46.787 / 1.086 / 3.063 | 2697517_13 |
| depth-late-late | 46.549 / 1.254 / 2.798 | 46.134 / 1.310 / 3.897 | 2697517_15 |

##### 완료 결과에서 확인되는 경향

- **public/paper의 일관된 우열은 없다.** Full paper−public AP 차이는 VQAv2 standard +0.188pp, composition Novel +0.459pp, NExT-QA standard −0.321pp다. VQAv2 composition에서 paper는 Novel AF도0.585pp 낮지만, 다른 프로토콜까지 우월하다는 근거는 아니다.
- **Replay를 제거한 조건은 AP·망각·BWT가 함께 나빠졌다.** Full 대비 AP는 public −2.772pp, paper −3.060pp이며 BWT가 양수에서 음수로 바뀐다. 단, replay 제거 시 native optimizer update도35,532→20,235로 줄어든다. 따라서 replay 정보의 효과와 추가 학습량의 효과를 분리한 동일-compute 인과 실험은 아니다.
- **Full 구성은 standard AP의 최댓값이 아니다.** C1+C2(+C3)는 standard AP48.264/48.400으로 full47.614/47.802보다 높지만, composition Novel AP46.088/45.974는 full46.406/46.865보다 낮다. 단일 최종 AP만으로 구성요소 기여를 판단할 수 없다.
- **C3 projection의 추가 기여는 현재 집계에서 관측되지 않았다.** C1+C2와 C1+C2+C3의 양 variant·standard/composition 집계 지표가 정확히 같다. Projection이 호출되지 않았거나 항상 무효였다는 인과 결론은 activation/벡터 차이 증거 없이 내리지 않는다.
- **Depth cap 위치의 최선은 protocol/variant에 의존한다.** Default 포함9개 위치 중 public standard AP 최고는 early–early48.430, paper standard는 mid–mid48.225다. Composition Novel은 public late–mid46.743, paper 기본 late–early46.865가 가장 높다. 이는 관측된 grid 내 최댓값이지 test로 새 기본값을 선택할 근거가 아니다.
- **Memory가 늘면 항상 단조 개선되는 것은 아니다.** Standard AP는1000→5000에서 public45.998→47.614, paper46.373→47.802로 높아졌지만 중간2000/3000/4000 사이에는 비단조 변화가 있다.
- **Alpha는 AP와 transfer 사이의 절충을 보인다.** (0.15,0.60)의 public AP48.517은 이번 standard grid의 최댓값이지만 full보다 BWT는 낮다. (0.30,0.80)은 AP48.472/48.424이나 BWT−0.201/−0.363이다. Test 관측 최댓값을 validation-selected 성능으로 보고하지 않는다.
- **MagMax에 대한 일방적 우위도 없다.** Replay 사용 MagMax AP48.188은 full SCoT47.614/47.802보다 높지만 AF0.343은 full0.193/0.223보다 높고 BWT0.846은 full2.860/2.946보다 낮다. Replay 없는 MagMax도 AP45.641은 SCoT44.842/44.742보다 높지만 AF·BWT는 더 나쁘다.

##### 주장 범위와 남은 항목

현재 확보한 것은 **안정적으로 학습·재로드 검증된 SCoT 비교 기준과 VQAv2 구성요소/민감도 결과**다. 이 campaign은 expansion 방법과 matched comparison을 수행하지 않았으므로 **expert expansion의 필요성·우위를 입증하지 않는다.** 과거 ER/QUAD 수치도 초기화·정밀도·실행 계약과 reload 검증 수준을 정렬하지 않은 채 같은 조건의 승패로 해석하지 않는다.

단일 seed이고 원 launcher와 초기화·정밀도가 다르므로 원논문 재현 성공·통계적 유의성·일반적 최적 설정을 주장하지 않는다. Five-fold는 조합 분할 반복이지 seed 불확실성 추정이 아니다. AMP skip0은 수치 실행 증거이지 모델 우월성 증거가 아니다.

아직 완료되지 않은 범위는 NExT-QA5-fold composition 및 후속 ablation, 전체 방법 간 resource/cost 비교 종합, 저자 설정이 확보되지 않은 TA/TIES/OPCM·ViT CIL/DIL·LLaVA 범위다. 다중 seed 검증과 expansion 비교 역시 이 결과에 포함되지 않는다. 설정이 없는 항목을 임의로 대체하거나 새 실험을 실행하지 않았다.

#### Replay 단독 baseline을 제외한 논문 주요 방법 비교 — 2026-11-12

사용자 요청에 따라 이 분석의 중심은 ER/DER/common 또는 tuned replay가 아니라 논문의 주요 제안 방법과 구조적으로 가까운 비교군이다. 이는 기존 필수 재현 범위의 삭제나 완료 결과의 제거가 아니다. VQACL·QUAD·SCoT처럼 내부적으로 rehearsal을 사용하는 방법은 이름 있는 주요 비교군으로 유지하고, 그 사용 여부는 조건 차이로 명시한다. 아래 논문 보고값을 우리 실행 결과로 표시하지 않는다.

##### 원문에서 확인한 비교군과 우리 방법의 차이

| 비교축 | 주요 방법·원문 위치 | 논문의 보존/적응 방식 | 현재 우리 BLIP expansion과의 차이 |
|---|---|---|---|
| VQA 표현·증류 | VQACL §§4–5/Table1, PDF pp.4–6; QUAD §§3–4/Table1, pp.3–6 | VQACL: sample-specific 표현+sample-invariant 시각/질문 prototype; QUAD: 이전 모델 teacher의 soft answer·attention distillation | 같은 모델의 표현·출력을 유지하는 방식 대 task별 expert를 분리·동결하는 방식. Novel/Seen composition과 신규 task 학습까지 비교해야 함 |
| 고정 expert pool | CL-MoE §§4–6/Tables1–4, pp.3–8 | 고정 n=8 LoRA experts, task/instance dual router, momentum으로 기존 expert를 갱신 | 고정된 전문가를 공유·갱신하는 방식 대 task마다 expert를 추가하고 이전 expert를 고정하는 방식. 우리 joint ridge routing은 논문의 dual router와 다름 |
| 멀티모달 분리 routing | SMoLoRA §§3–5/Table1, pp.3–6 | visual-understanding4개+instruction-following4개 LoRA pool, branch별 top1, adaptive fusion | 우리 방법은 task별 expert와 단일 joint image/question router. Instruction-format 보존(MIF)을 내용 성능과 별도로 평가하는 점이 중요 |
| 조건부 확장 | SEMA §3, pp.3–6; Appendix C.2/Table5, p.15 | representation descriptor로 분포 변화를 감지한 layer에만 adapter 추가, 기존 adapter 고정, soft mixture | 우리 주 방법은 task마다 무조건 추가. SEMA의 Expansion-by-Task ablation이 가장 가까운 확장 정책 대조지만 우리 구현 자체는 아님 |
| 모델 병합 | SCoT §4/Table1/Fig5b, pp.5–10·14; TA/TIES/MagMax/OPCM 비교 | SCoT는 task-vector similarity·conflict projection·depth cap으로 단일 모델에 축적; MagMax는 좌표별 큰 절댓값 update 선택 | 우리는 task별 상태를 별도 보존하고 inference router가 선택. 단일 모델의 BWT·성능과 expert bank의 저장량·routing 손실을 함께 비교 |
| 보조 기준선 | VQACL/QUAD/CL-MoE Table1의 EWC/MAS/VS, Vanilla/Joint | 중요도 기반 규제 또는 표현 일관성; Vanilla 순차학습, Joint 전체 데이터 동시학습 | EWC/MAS/VS는 주요 방법의 배경 비교군. Vanilla는 무완화 기준, Joint는 offline reference이지 배포 가능한 continual 경쟁 방법으로 취급하지 않음 |

SMoLoRA Table1에는 SeqLoRA, MoeLoRA(CoIN), DoRA, C-LoRA, EWC+TIR, Eproj가 실제 비교군으로 포함된다. 특히 **Eproj는 구조 확장형 CVIT**, **MoeLoRA는 token-wise MoE**, **DirLoRA는 task별 별도 LoRA upper-bound**다(§5.1, p.5). DirLoRA 수치를 task-ID 없는 routing이 달성한 결과로 해석하지 않는다. 관련연구에만 나오는 MoCLE/MoE-LLaVA를 주표에서 직접 비교한 방법으로 쓰지 않는다. SEMA Table1(p.6)의 주요 비교군은 FT Adapter, L2P, DualPrompt, CODA-P, SimpleCIL, ADAM, InfLoRA이며 시각 CIL 결과다.

##### 논문 내부 수치 비교 — 실험군 사이의 직접 순위표가 아님

아래 첫 표는 **SCoT Table1, PDF p.10의 동일 표에서 가져온 VQAv2 값**이다. VQACL 원논문 자신의 standard 보고값38.77/3.96 대신 이 표가 사용한 VQACL37.46/6.96을 명시적으로 사용한다. QUAD v2 Table1(p.6)은 Joint51.64/51.10, SCoT Table1은41.32/40.88로 달라 Joint도 논문 간 혼합하지 않는다.

| 방법 | Standard AP / AF | Novel composition AP / AF |
|---|---:|---:|
| EWC | 15.77 / 30.62 | 12.83 / 28.16 |
| MAS | 20.56 / 11.16 | 23.90 / 6.24 |
| VS | 34.03 / 8.79 | 32.96 / 5.78 |
| VQACL | 37.46 / 6.96 | 35.40 / 4.90 |
| QUAD | 39.25 / 4.91 | 40.00 / 3.81 |
| SCoT | 42.78 / 0.07 | 42.11 / 2.14 |

이 표 내부 차이로 한정하면 QUAD−VQACL은 standard AP+1.79/Novel AP+4.60, SCoT−QUAD는 +3.53/+2.11이다. QUAD의 NExT-QA composition은33.21/4.16으로 VQACL33.85/3.80보다 낮은 AP·높은 AF다(QUAD Tables1–2, pp.6–7). 따라서 모든 데이터에서 일관된 우위를 주장하지 않는다.

CL-MoE Table1(PDF p.6)의 **LLaVA-7B VQAv2**에서는 EWC37.28/15.27, MAS37.71/14.91, VS39.79/12.70, VQACL43.49/9.10, CL-MoE51.34/−0.02(AP/AF)다. CL-MoE−VQACL은AP+7.85/AF−9.12pp다. Table4(p.8)의 역순은 CL-MoE57.08/−1.44, VQACL50.73/4.91이다. 논문 AF는 학습 직후 대비 감소이며 SCoT의 최대 과거 점수 기반 AF와 정의가 다르다. SCoT Table7(p.15)의 별도 LLaVA 값48.32/0.13을 이 표와 합쳐 승패를 단정하지 않는다.

SMoLoRA Table1(PDF p.6)의 **single-type CVIT** 주요 비교는 다음과 같다. ScienceQA→TextVQA→Flickr30k→ImageNet→GQA→VQAv2이며 AP에 caption 점수도 포함되므로 VQA 정답률%로 읽지 않는다.

| 방법 | AP | MAP | BWT | MIF |
|---|---:|---:|---:|---:|
| SeqLoRA | 46.21 | 57.41 | -48.10 | 78.35 |
| MoeLoRA | 45.27 | 56.16 | -48.05 | 79.97 |
| C-LoRA | 45.78 | 57.04 | -19.58 | 65.84 |
| Eproj | 65.29 | 73.53 | -14.02 | 89.81 |
| SMoLoRA | 83.44 | 84.85 | -3.23 | 97.79 |
| DirLoRA(task별 upper-bound) | 88.13 | — | 0.00 | 98.41 |

MIF는 지시된 출력 형식의 준수율이며 정답률이나 router accuracy가 아니다(§4.2/Eq12, p.5). 우리 방법과의 주요 구별은 “전문가가 여러 개”라는 점이 아니라 task별 분리 대 시각/지시 준수 분리와 routing 방식이다. SeqLoRA 대비 개선만으로 Eproj·SMoLoRA 대비 경쟁력을 증명하지 않는다.

**SEMA Table5(Appendix C.2, PDF p.15)는 이미 task마다 확장하는 정책과 조건부 확장을 직접 비교한다.**

| 데이터 | Expansion-by-Task 추가 파라미터(M) / 최종 정확도 | 조건부 SEMA 추가 파라미터(M) / 최종 정확도 |
|---|---:|---:|
| CIFAR-100 | 1.066 / 86.86 | 0.645 / 86.98 |
| ImageNet-R, 20 tasks | 1.904 / 74.08 | 0.617 / 74.53 |
| ImageNet-A | 1.904 / 52.80 | 0.560 / 53.32 |
| VTAB | 0.647 / 89.09 | 0.554 / 89.64 |

조건부 SEMA가 이 표에서는 더 적은 배포 adapter 파라미터로 더 높은 정확도를 보인다. 추가 파라미터 수는 training-time representation descriptor를 제외하므로 총 학습 메모리가 아니다. 이는 시각 분류 실험이지 우리 BLIP-VQA에 대한 승패 증거는 아니지만, **“task별 expert 추가 자체”만으로 새 기여나 효율 우위를 주장할 수 없다는 직접적인 선행 비교**다.

##### 우리 방법을 구별하는 검증 축

현재 구조의 차이는 **고정 pool·공유 병합 대신 task별 새 LoRA expert를 추가하고 기존 expert를 동결하며, task-ID 없는 joint ridge router로 선택한다는 것**이다. 동결은 old expert weight 변경을 막지만 router 변경에 따른 end-to-end 망각은 막지 않는다. 반대로 동결된 old expert 자체가 이후 task 학습으로 개선되지는 않으므로 양의 BWT를 주장하려면 routing/재사용 등 실제 개선 경로를 분리해야 한다.

주요 방법들과 비교할 축은 (1) 최종 AP와 단계별 MAP, (2) 각 논문의 정의에 맞춘 AF/BWT, (3) VQA Novel/Seen composition, (4) CVIT MIF, (5) 실제 no-ID 성능과 oracle-routing gap, (6) 누적/활성 파라미터·router feature bytes·실측 시간이다. 서로 다른 benchmark를 하나로 합치는 것이 아니라 해당 논문의 protocol에서 보고할 축을 구분한다. SEMA의 최종/누적 분류 정확도를 VQA AP로 대체하지 않는다.

지금 실측된 직접 비교는 기존 BLIP의 shared/capacity 대비 결과이며, VL-T5 expansion 이식 이슈 `CLMoE-VQE-mk2.3`와 LLaVA 준비 `CLMoE-VQE-mk2.6`은 아직 open이다. 따라서 VQACL/QUAD/SCoT/CL-MoE/SMoLoRA/SEMA와 우리 방법의 matched AP 차이는 아직 없다. 위 표는 비교 대상·차별점·원문 근거를 확정한 분석이며 새 실험 실행이나 미승인 protocol 변경이 아니다.



### 지표
- VQAv2 a_{i,j}: 정답 비율(%) (VQACL 정의). NExT-QA: WUPS.
- AP = (1/T) Σ_t a_{t,T}.
- Forget = (1/(T−1)) Σ_{t<T} max_{z∈[t,T−1]} (a_{t,z} − a_{t,T}) — **최댓값 기준**.
- SCoT는 BWT = (1/(N−1)) Σ (a_{i,N} − a_{i,i})도 보고.
- ER/QUAD 공개 코드에서 matrix에 저장되는 값은 `ce_buffer.py:test` → `VQAEvaluator.evaluate_raw(...)[\"overall\"]`의 annotator consensus score다. 예측 punctuation·숫자·관사 정규화와 annotator별 leave-one-out `min(matches/3, 1)` 평균을 사용한다. 단일 정답 EM으로 바꾸지 않는다.

## 3. 프로토콜 B — CL-MoE

### 데이터
- VQAv2를 VQACL과 같은 질문 유형 10개 task로 나눔. **시각 subtask와 novel composition test는 없음.**
- 정방향: recognition → location → judge → commonsense → count → action → color → type → subcategory → causal. 역방향은 그 반대(Table 4).
- 부록 Table 1의 train/test 수:

| Task | Train | Test |
|---|---:|---:|
| recognition | 131,478 | 5,628 |
| location | 12,580 | 611 |
| judge | 160,179 | 7,194 |
| commonsense | 25,211 | 1,100 |
| count | 62,156 | 2,658 |
| action | 33,633 | 1,373 |
| color | 50,872 | 2,196 |
| type | 23,932 | 1,089 |
| subcategory | 31,594 | 1,416 |
| causal | 5,868 | 200 |

### 모델·학습
- LLaVA-7B, instruction: `<image> {question} Answer the question using a single word or phrase.`
- 본문 설정: expert n=8, top-K=2, LoRA r=64, α=128, γ=0.7, β=0.5, task당 1 epoch, batch 16, AdamW LR 2e-4, cosine, memory 5000.
- 추론 시 task ID 없음: 학습 task별 text feature 중심과의 거리로 task를 추정해 task-level router에 사용.
- 공개 스크립트(`1_recognition.sh`)는 n=4, r=32, α=64, 2 GPU × per-device batch 16이다. 본문 설정과 구분해 기록한다.

### 지표
- AP = (1/M) Σ_i m_{M,i}.
- AF = (1/(M−1)) Σ_{i<M} (m_{i,i} − m_{M,i}) — **학습 직후 대비**, 최댓값 기준이 아님.
- 공식 evaluator(`eval_vqav2.py`)는 단일 정답 exact match(`pred.upper() == answer.upper()`). 공식 VQAv2 10-annotator consensus 점수와 다르다.

## 4. 보고된 수치

### 4.1 VQAv2 — VL-T5 계열 (프로토콜 A)

같은 방법이 논문마다 다르게 보고된다. 출처별로 분리한다.

| 방법 | VQACL 논문 Std AP/Forget | QUAD·SCoT 표 Std AP/AF | QUAD·SCoT 표 Comp AP/AF | CL-MoE 표 (VL-T5) AP/AF |
|---|---|---|---|---|
| Joint / Multitask | 51.64 / – | 41.32 / – | 40.88 / – | 51.59* / – |
| Vanilla | 14.49 / 30.80 | 14.92 / 30.80 | 11.79 / 27.16 | 14.49 / 30.15 |
| EWC | 15.77 / 30.62 | 15.77 / 30.62 | 12.83 / 28.16 | 15.77 / 28.38 |
| MAS | 20.56 / 11.16 | 20.56 / 11.16 | 23.90 / 6.24 | 20.56 / 21.97 |
| ER | 36.99 / 5.99 | 36.99 / 5.99 | 33.78 / 5.76 | 36.99 / 4.80 |
| DER | 35.35 / 8.62 | 35.35 / 8.62 | 31.52 / 8.59 | 35.35 / 6.58 |
| VS | 34.03 / 8.79 | 34.03 / 8.79 | 32.96 / 5.78 | 34.03 / 11.68 |
| VQACL | 38.77 / 3.96 | 37.46 / 6.96 | 35.40 / 4.90 | 38.77 / 2.90 |
| QUAD | – | 39.25 / 4.91 | 40.00 / 3.81 | – |
| **SCoT** | – | **42.78 / 0.07** | **42.11 / 2.14** | – |

\* CL-MoE 표의 VL-T5 Multitask 행은 task별 값만 있어 10개 평균을 직접 계산했다.

### 4.2 NExT-QA — VL-T5 계열 (프로토콜 A, WUPS)

| 방법 | VQACL 논문 Std AP/Forget | VQACL 논문 Comp AP/Forget | QUAD·SCoT 표 Std AP/AF | QUAD·SCoT 표 Comp AP/AF |
|---|---|---|---|---|
| Joint | 35.92 / – | 36.24 / – | 35.92 / – | 36.24 / – |
| Vanilla | 11.97 / 26.14 | 12.59 / 28.04 | 12.68 / 25.94 | 12.59 / 28.04 |
| ER | 30.55 / 4.91 | 32.20 / 5.57 | 30.55 / 4.91 | 32.20 / 5.57 |
| VQACL | 32.27 / 3.00 | 34.22 / 3.80 | 30.86 / 4.12 | 33.85 / 3.80 |
| QUAD | – | – | 31.70 / 2.91 | 33.21 / 4.16 |
| **SCoT** | – | – | **32.28 / −1.90** | **33.94 / 2.04** |

### 4.3 VQAv2 — LLaVA-7B (프로토콜 B)

| 방법 | CL-MoE 표 정방향 AP/AF | CL-MoE 표 역방향 AP/AF | SCoT Table 7A AP/AF |
|---|---|---|---|
| Multitask | 60.31* / – | – | – |
| Vanilla | 32.51 / 20.69 | – | 32.51 / 20.64 |
| EWC | 37.28 / 15.27 | – | – |
| MAS | 37.71 / 14.91 | – | – |
| ER | 41.95 / 10.20 | – | – |
| DER | 41.16 / 11.28 | – | – |
| VS | 39.79 / 12.70 | – | – |
| VQACL | 43.49 / 9.10 | 50.73 / 4.91 | – |
| QUAD (replay 5k) | – | – | 44.16 / 1.73 |
| TIES (replay 없음 / 5k) | – | – | 40.21 / 4.82 · 46.30 / 0.95 |
| SCoT (replay 없음 / 5k) | – | – | 43.17 / 2.31 · 48.32 / 0.13 |
| **CL-MoE** | **51.34 / −0.02** | **57.08 / −1.44** (부록 −1.14) | – |

\* task별 값의 평균을 직접 계산.

CL-MoE 구성요소 제거(Table 2): MMoE·RMoE 없음 32.51/20.69, MMoE만 48.43/3.02, RMoE만 41.23/11.09, 둘 다 51.34/−0.02. Expert 수 n=1/2/4/8: AP 32.51/44.12/50.19/51.34. Top-K=1/2/3/4 (n=8): 50.64/51.34/51.22/50.93.

## 5. 수치 불일치와 처리 원칙

1. **VQACL(VL-T5) 수치가 세 가지다.** VQACL 논문 38.77/3.96, QUAD·SCoT 37.46/6.96, CL-MoE 38.77/2.90. Joint도 51.64(VQACL) vs 41.32(QUAD·SCoT)다. QUAD·SCoT는 재실행 값으로 보인다. → 같은 코드로 직접 재현하고, 논문값과 재현값을 나란히 보고한다.
2. **CL-MoE 표의 VL-T5 행은 AP는 VQACL 논문과 같고 AF만 다르다.** AF를 학습 직후 기준으로 재정의한 결과로 보인다. 프로토콜 간 AF를 같은 표에서 비교하지 않는다.
3. **CL-MoE 표의 VQACL 43.49는 LLaVA-7B에 구현한 값이다.** VL-T5의 VQACL 수치와 섞지 않는다.
4. **SCoT의 LLaVA 결과(48.32)는 CL-MoE(51.34)보다 낮고, SCoT는 CL-MoE와 비교하지 않았다.** Vanilla는 32.51로 같아 설정이 유사할 가능성이 있으나 확인되지 않았다. → 2단계에서 두 방법을 같은 환경에서 재현한다.
5. **VQAv2 점수 정의**: 두 프로토콜 모두 단일 정답 일치율 계열이며 공식 consensus 점수가 아니다. 논문 비교 열은 각 프로토콜 정의를 따르고, consensus 점수는 보조 열로만 둔다.
6. **CL-MoE 공개 스크립트 ≠ 본문 설정**: 실행 설정을 결과와 함께 기록한다.

## 6. 우리 방법을 표에 넣을 때의 규칙

- 같은 데이터 partition, feature, backbone, epoch, batch, optimizer, memory 크기를 사용한다.
- 추론 시 task ID를 쓰지 않는다. Oracle(task ID 제공) 결과는 진단 열로만 둔다.
- 표에 **memory 유형과 크기**(이미지·질문·feature·router 통계), **학습 파라미터 수**, **저장 expert 총량**을 열로 넣는다. SCoT는 task별 파라미터 저장의 memory overhead를 명시적으로 비판한다.
- 프로토콜 A는 standard와 novel composition을 모두, 프로토콜 B는 정방향과 역방향을 모두 보고한다.
- 설정 선택은 train에서 떼어낸 validation으로만 하고, test는 설정 고정 후 평가한다.

## 7. 기존 BLIP 예비 결과의 위치

`docs/archive/blip-preliminary/`의 BLIP 기반 결과(CL4VQA 부분집합 2,048 train/task, VQA+caption 4-task stream)는 위 표들과 직접 비교할 수 없다. 방법 설계 근거(예: 정답 expert 강제 선택 시 +3.4pp, 학습량 2배 시 +5.0pp, replay 대비 −3.5pp)로만 인용한다.
