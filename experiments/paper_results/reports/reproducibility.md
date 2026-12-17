# 재생성·검증

저장소 루트에서 실행한다. 완성된 raw file(아래 경로)과 논문 셀 원장이 있는 checkout이 필요하다. 모델 학습 및 문헌 숫자 전사는 표를 렌더링할 때 다시 수행하지 않는다. Git checkout만으로 비공개 데이터/라이선스 자료/모델 weight를 복제할 수 있다는 뜻은 아니다.

```bash
bash experiments/paper_results/scripts/rebuild.sh
```

이 명령은 SCoT 원행렬 인증 → 메인 4표 → 정성 예시와 부록 8표 → 프로토콜·실행 인벤토리 → 메인 3그림과 부록 2그림 → 독립 수치검증 순으로 실행한다. GPU·SSH·훈련 제출은 없다. Python 3.10+; Matplotlib 3.10.8 / NumPy 2.2.6, Agg. `PLOT_PYTHON=/path/to/python` 또는 기존 cache의 `uv run --offline`을 사용한다. 표는 CSV/TeX, 그림은 같은 stem의 PDF/SVG/PNG 및 `.txt` caption, 원시 데이터는 `results/<figure stem>.csv`. [산출물 SHA](../results/release_sha256.json).

`python3 experiments/paper_results/scripts/typeset.py --tectonic /path/to/tectonic`은 본문과 부록을 단일 PDF로 조판한다. `reports/snapshots/paper-exhibits-*.pdf`는 UTC 생성 시각으로 분리하고, 문서 안에는 기준선 인증 관측 시각을 표기한다. 예전 `paper-results-*.pdf`는 과거 스냅샷이다.

한국어 NExT-QA 논문은 별도로 `uv run --offline experiments/paper_results/scripts/typeset_nextqa.py`로 조판한다. [본문](nextqa-results-paper.ko.typ)의 `#show: paper.with(...)`에 `appendix: include "nextqa-results-appendix.ko.typ",`를 넘긴다. 본문은 참고문헌으로 끝내고, [부록](nextqa-results-appendix.ko.typ)의 첫 절을 `= Appendix A. 절 제목 <appendix-start>`로 쓴다. 다음 절은 `= Appendix B. 절 제목`처럼 표기한다. 부록에서 표를 쓰려면 `#import "../scripts/cvpr.typ": paper-table`을 추가한다. 직접 `pagebreak()`를 넣지 않는다.

템플릿은 참고문헌 뒤에 새 페이지를 열고 부록에도 같은 3.25인치 두 단을 적용한다. `typeset_nextqa.py`는 첫 부록 제목의 실제 페이지를 Typst에서 질의하여 **참고문헌까지 8쪽 이하**인지 확인한다. 부록에는 쪽수 제한이 없다. 모든 페이지의 본문 단 경계와 표의 머리행·데이터행이 한 단 안에서 온전히 읽히는지 검사한 뒤 [PDF](nextqa-results-paper.ko.pdf)를 기록한다.

### English edition: layout and rebuild

Run `uv run --offline experiments/paper_results/scripts/typeset_nextqa.py --lang en` from the repository root. The [main source](nextqa-results-paper.en.typ) calls `paper.with([Title], [Abstract], [Abstract text], lang: "en", appendix: include "nextqa-results-appendix.en.typ")`. It writes [only the English PDF](nextqa-results-paper.en.pdf) after checking the main page limit, column bounds and native table contents. The English layout requires the *TeX Gyre Termes* font family.

**Layout reference.** Page numbers below are physical PDF pages, not proceedings folios. We measured text spans, baselines and column edges in the local originals. All five have US Letter pages (612 × 792 PDF points) and **two-column body text**; a full-width title, figure or table is not a single-column manuscript.

| Local original | Page evidence and choice |
|---|---|
| [Zhang et al., VQACL](../../../papers/Zhang_VQACL_A_Novel_Visual_Question_Answering_Continual_Learning_Setting_CVPR_2023_paper.pdf) — **primary** | Pp. 1–3: text bands x = 50.11–286.36 and 308.86–545.11 pt (236.25 pt each; 22.50 pt gutter). Body glyphs run roughly y = 74–713 pt. Nimbus Roman body 9.96 pt on 11.96 pt baselines; centered 14.35 pt bold title; centered 11.96 pt bold *Abstract* heading with italic body, in column one. Flush-left, upright bold sections/subsections are 11.96/10.96 pt (`1.`, `2.1.`). Pp. 1, 4 and 6–7: regular 8.97 pt captions **below figures, above tables**. P. 9: unnumbered bold `References`, bracketed numerals and 8.97 pt hanging entries. The [separate supplement, p. 1](../sources/pdf_audit/vqas-p1.png) restarts pagination and uses lettered sections. |
| [Marouf et al., QUAD v2](../../../papers/2502.04469v2-QUAD.pdf) | Pp. 1–2: two columns with x origins 58.5/317.2 pt rather than Zhang’s offset. Figure 1 below (p. 1), Table 1 above (p. 6); references p. 9. “Supplementary Material” starts p. 13 but continues numeric section numbering. |
| [Huai et al., CL-MoE v1](../../../papers/2503.00413v1-CLMoE.pdf) | Pp. 1–2: same two-column arXiv text bands as QUAD, with a monospace acronym in the title. Figure 1 below (p. 1); Tables 1–2 **below** (pp. 6–7); references p. 9. Not the table-caption model here. |
| [Wang et al., SMoLoRA v2](../../../papers/2411.13949v2.pdf) | Pp. 1–2: two columns, bold title, italic abstract, upright numbered headings. Figure 1 below (p. 1), Table 1 above (p. 6); references p. 9, “Supplementary Material” and sections A–E p. 11. |
| [Wang et al., SEMA v3](../../../papers/2403.18886v3.pdf) | Pp. 1–3: two columns; Fig. 1 spans both with caption below (p. 2). Table 1 is captioned below on p. 6; references p. 9, lettered supplement p. 13. |

**English table layout.** As on Zhang’s [p. 6](../sources/pdf_audit/vqa-p6.png) and [p. 7](../sources/pdf_audit/vqa-p7.png), large comparisons span the gutter, with their captions above; the surrounding prose, figures and smaller tables remain in two-column flow. Opt in with `paper-table(..., wide: true)`. A parent-scoped float keeps the caption and all selectable cells together. Where a top or bottom float would pass another table, `column-band` starts a new pair of columns **on the same page**; the preceding `colbreak()` balances the material above it. The default table remains column-width with a repeatable header.

**English proof.** The verifier matches the two drawn outer rules to a marked wide table on one physical page, reports their measured span and compares all text in that footprint with the source caption, header and rows. Outside those footprints, only the title can cross the gutter. It reads each band left column first, then right, and checks rows in manuscript order. In the released PDF the nine wide tables each measure **492.25 pt** across their outer rules (x = 50.74–542.98 pt): Tables 1 and 2 on p. 4; 3 and 5 on p. 5; 7 and 8 on p. 6; B6 on p. 9; C2 and C3 on p. 10. Page 5 shows both table widths and text in both columns above and below Table 5.

**Adaptations, not a venue claim.** Termes is a local Times-compatible derivative of Nimbus Roman. The English template uses the measured title/body/heading sizes, English hyphenation, first-line indents and Zhang’s column geometry, with a small inset for font bearings. No author block, publisher notice, arXiv stamp or proceedings folio was borrowed. Our ten cited works retain their existing identifiers. The appendix is bound after the references on a fresh page, with explicit `Appendix A.`–`Appendix E.` headings, continuous local page numbers and section-qualified table IDs. The eight-page main-text limit **including references** is a project constraint, not a CVPR policy claim.

**서버 결과만 갱신**할 때(DC2 접근 허가 및 해당 서버 운영 문서 재확인 후):

```bash
python3 -B experiments/paper_results/scripts/campaign_status.py --receive
bash experiments/paper_results/scripts/rebuild.sh
```

`--receive`는 기존 Slurm campaign의 작은 JSON·log만 복사하며 checkpoint/prediction 원본을 이동·삭제하지 않는다. 학습은 재제출하지 않는다. `baselines/collect.py`는 compute-side certificate와 모든 stage/reload digest가 맞아야 export한다. 큐에서 사라졌지만 terminal evidence가 없으면 unknown이다. `configs/campaign_status.json` timestamp는 표가 구체적으로 어느 시점의 스냅샷인지 식별한다. raw certification을 compute-side CPU에서 선행: 현재 제출 원장 [standard/all watchers](../logs/baseline_watchers_paper-baselines-20261123.Jp3xMl.jsonl), [중간 인증 영수증](../logs/partial_certificate_submission.log). 기존 캠페인에 대해 `submit.py`나 efficiency submit을 다시 실행할 이유가 없다.

워크스테이션의 `paper-results-refresh-20261123.service`는 [NExT-QA fold 감사](../logs/nextqa_certificate_submission.log), standard 감사 및 최종 감사의 `terminal-<job>.json`을 기다려 **수신 → 재생성 → 독립 검증**을 실행한다. [서비스 스크립트](../scripts/refresh_campaign.sh), 각 실행의 `logs/release-after-<job>.log`. 이 서비스는 5일 상한이며 워크스테이션·서버 접속이 살아 있어야 한다. 중단 시 위 수동 명령으로 복원한다. 별도 `paper-allocation-observer-20261123.service`는 만료되기 전 terminal `scontrol` 메타데이터만 수집한다. LaTeX의 첫 세 표는 `booktabs,longtable`과 single-column section을 요구한다.

**추가 exhibit 캠페인만 회수**할 때:

```bash
python3 -B experiments/paper_results/scripts/receive_exhibits.py
# 부분 스냅샷이면 인수 없이 실행. 신규 결과 전체가 도착하면:
bash experiments/paper_results/scripts/rebuild.sh --require-new-results
python3 -B experiments/paper_results/scripts/typeset.py --tectonic /path/to/tectonic
```

이 회수는 새 두 scratch 루트의 summary·provenance·pin·pair·calib·log만 복사한다. 큰 `evaluation.json`·checkpoint·trace는 원격에 두며 기제출 Vanilla/ER의 refresh는 호출하지 않는다. 실패 또는 대기는 점수가 아니다. 일반 `rebuild.sh`의 `RELEASE_PASS`는 들어온 증거에 대한 산출물 검증이고, `--require-new-results`는 추가 캠페인 전체 회수·인증을 별도로 요구한다.

| Input | 원본 경로와 보장 범위 |
|---|---|
| Native Ours | `artifacts/yonsei-dc1/{ours-campaign,improvements-20261120/a}`. `configs/warm_banks.json`은 12개 warm train argv·env·stage checkpoint SHA·생성 설정. `artifacts/yonsei-dc1/factorial-20261123/a/pairs`의 cold/warm test bank와 `topk-calib-20261123/banks`의 val/test trace를 pair SHA로 연결. 같은 test bank에 적용한 rule은 독립학습 아님 |
| SCoT | `artifacts/yonsei-dc1/scot-full-standard`, `scot-remaining`의 collector와 `results/scot_archive`를 대조. `patches/scot-99ced52`는 [공개 revision](https://github.com/anand-patel05/SCoT/tree/99ced5253f5453906e364fd4b27669b18dea8ea4)의 실행·AMP·paper-merge 이식 차이를 보존. `scot_evidence.py`가 각 subset source의 sha·trained base 일치·strict reload·aggregate를 확인 |
| Vanilla / ER | `logs/baseline_archive/paper-baselines-20261123.Jp3xMl/package/code.sha256`, `runs/<name>/{setup,stage-*,complete}.json`, `certificate-<name>.json`, `baselines/{train,submit,collect}.py`, `configs/baseline_worker.sbatch`. `/scratch2/faransansj/paper-baselines-20261123.Jp3xMl/runs`의 stage weights·압축 test predictions는 원격에 유지 |
| 보정 진단 | `python3 -B experiments/paper_results/trace_analysis.py` → warm bank 12개, 108개 task rows. `results/task_routing_retention.csv`와 `expert_selection.csv`는 질문×bank의 판정을 집계. 표본이 겹치는 composition folds를 독립 문항이라고 세지 않는다. [이 실행 로그](../logs/trace_analysis.log) |
| 비용 | `configs/efficiency_protocol.json`, `results/efficiency_training`, `results/efficiency_jobs`가 체크포인트·job·장비·측정 경계를 보존. PyTorch 2.2.2+cu121, Transformers 4.30.2, Python 3.10.21. Allocated/reserved CUDA bytes·파일 bytes·wall seconds·allocated GPU-hours는 다른 단위 |
| 문헌 | `sources/published_results.csv`에서 PDF/page/table/row/column으로 역추적. `sources/pdf_audit`의 렌더링과 [불일치 기록](../sources/source_discrepancies.md) 사용. `scripts/extract_published.py`는 사람이 확인한 PDF 전사/출처 ledger 생성기이며 OCR을 정답으로 사용하지 않는다 |

원 실행에 대해서는 package SHA·native checkout/patch 및 각 upstream digest가 provenance다. 패키징을 시작한 작업트리의 HEAD `a30660ecb6c61a941c81c68adfe00a5de697ff4b`를 모든 학습 구현의 commit으로 간주하지 않는다. 연구 자료 생성과 commit/push/sync는 별개이며 이 작업은 원격 git에 publish하지 않는다.
