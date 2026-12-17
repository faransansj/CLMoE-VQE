# /// script
# requires-python = ">=3.12"
# dependencies = ["pymupdf==1.25.5", "typst==0.15.2"]
# ///
"""Build the Korean paper (default), or the VQACL-style English edition:

uv run --offline experiments/paper_results/scripts/typeset_nextqa.py --lang en
"""
import argparse
import json
from itertools import batched
from pathlib import Path

import pymupdf
import typst

REPORTS = Path(__file__).resolve().parents[1] / "reports"


def cell_text(node: dict) -> str:
    """Read visible cell content from a native Typst table query."""
    if node["func"] == "space":
        return " "
    if node["func"] == "smartquote":
        return '"' if node["double"] else "'"
    if "text" in node:
        return node["text"]
    if "body" in node:
        return cell_text(node["body"])
    return "".join(map(cell_text, node["children"]))


def compact(text: str) -> str:
    if "\u2060" in text:
        raise ValueError("Unexpected WORD JOINER in PDF text")
    return "".join(text.split())


def spread_regions(page: pymupdf.Page, marks: list, left: float, right: float) -> list:
    """Locate only marked tables, using their actual PDF bookend rules for width."""
    if not marks:
        return []
    drawings = page.get_drawings()
    regions = []
    if len(marks) % 2:
        raise ValueError(f"Page {page.number + 1}: split spanning table")
    for start, end in batched(marks, 2):
        if (start["edge"], end["edge"]) != ("start", "end") or start["y"] >= end["y"]:
            raise ValueError("Invalid spanning table markers")
        rules = [d["rect"] for d in drawings
                 if d["width"] == 0.75 and d["rect"].height < 0.01
                 and start["y"] < d["rect"].y0 <= end["y"] + 0.1
                 and abs(d["rect"].x0 - left) < 3 and abs(d["rect"].x1 - right) < 3]
        rules.sort(key=lambda r: r.y0)
        if (len(rules) != 2 or abs(rules[1].y0 - end["y"]) > 0.1
                or abs(rules[0].x0 - rules[1].x0) + abs(rules[0].x1 - rules[1].x1) > 0.1):
            raise ValueError(f"Page {page.number + 1}: missing full-width table rules")
        # Font ascenders extend above the Typst top edge. Only the exact caption
        # and source cells are accepted in this band, never arbitrary body text.
        rect = pymupdf.Rect(rules[0].x0, start["y"] - 3, rules[0].x1, rules[1].y0 + 0.75 / 2)
        regions.append((rect, cell_text(start["caption"]).strip(), []))
    return sorted(regions, key=lambda region: region[0].y0)


def verify_layout(pdf: bytes, tables: list[dict], appendix_page: int, lang: str, marks: list) -> None:
    """Require column-bounded prose and complete rows in their declared footprint."""
    if lang == "en":
        # Measured from Zhang et al., physical pp. 2–3, in PDF points.
        left_min, left_max, right_min, right_max = 50.11, 286.36, 308.86, 545.11
        top, bottom, full_right = 72, 716, right_max
    else:
        left_min, left_max, right_min, right_max = 54, 288, 306, 540
        top, bottom, full_right = 54, 720 - 0.01, 558
    columns = []
    spreads = []
    block_count = 0
    with pymupdf.open(stream=pdf, filetype="pdf") as doc:
        remaining_title = compact(doc.metadata["title"])
        for page_number, page in enumerate(doc, 1):
            if page.rect != pymupdf.Rect(0, 0, 612, 792):
                raise ValueError(f"Page {page_number}: not US Letter")
            # An infinite clip includes out-of-page text rather than hiding overflow.
            regions = spread_regions(page, [m for m in marks if m["page"] == page_number],
                                     left_min, right_max)
            if regions:
                # A PDF extractor can group a caption, cells and adjacent prose
                # in one block. Classify individual lines without clipping ink.
                layout = page.get_text("dict", clip=pymupdf.INFINITE_RECT(),
                                       flags=pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES)
                blocks = [(*line["bbox"], "".join(s["text"] for s in line["spans"]))
                          for b in layout["blocks"] for line in b.get("lines", [])]
            else:
                blocks = page.get_text("blocks", clip=pymupdf.INFINITE_RECT())
            bands = [([], []) for _ in range(len(regions) + 1)]
            for i, (x0, y0, x1, y1, text, *_) in enumerate(blocks):
                value = compact(text)
                if i == len(blocks) - 1 and value == str(page_number):
                    if left_min <= x0 <= x1 <= full_right and 720 <= y0 <= y1 <= 792:
                        continue  # Page number, not body text.
                within_height = top <= y0 <= y1 <= bottom
                ink = pymupdf.Rect(x0, y0, x1, y1)
                region = next((parts for rect, _, parts in regions if rect.contains(ink)), None)
                if region is not None and within_height:
                    region.append(value)
                    continue
                if page_number == 1 and remaining_title:
                    if not (remaining_title.startswith(value) and within_height
                            and left_min <= x0 <= x1 <= full_right):
                        raise ValueError(f"Unexpected title block: {text!r}")
                    remaining_title = remaining_title[len(value):]
                    continue
                left, right = bands[sum(rect.y1 < y0 for rect, _, _ in regions)]
                if within_height and left_min <= x0 <= x1 <= left_max:
                    left.append(value)
                elif within_height and right_min <= x0 <= x1 <= right_max:
                    right.append(value)
                else:
                    raise ValueError(f"Page {page_number}: text outside column: "
                                     f"{(x0, y0, x1, y1)}, {text[:60]!r}")
                block_count += 1
            for (left, right), (rect, caption, parts) in zip(bands, regions):
                columns.extend(("".join(left), "".join(right), "".join(parts)))
                spreads.append((compact(caption), "".join(parts)))
                print(f"{caption.split('.', 1)[0]}: p. {page_number}, "
                      f"PDF rule span {rect.width:.2f} pt (x {rect.x0:.2f}–{rect.x1:.2f})")
            columns.extend("".join(side) for side in bands[-1])
        page_count = len(doc)
        if not 2 <= appendix_page <= page_count:
            raise ValueError(f"Invalid appendix start: page {appendix_page} of {page_count}")
        main_pages = appendix_page - 1  # Physical pages, including references.
        if main_pages > 8:
            raise ValueError(f"Main text and references exceed eight pages: {main_pages}")
    if remaining_title:
        raise ValueError("Incomplete printed title")
    # A boundary must not join a partial row to a cell in the next column.
    text = "\f".join(columns)
    pos = 0
    row_counts = []
    wide = iter(spreads)
    for number, table in enumerate(tables, 1):
        header, *body = table["children"]
        if header["func"] != "header" or not header["repeat"]:
            raise ValueError(f"Table {number}: missing repeatable header")
        cells = (cell_text(c["body"]) for c in [*header["children"], *body]
                 if c["func"] == "cell")
        rows = []
        for row in batched(cells, len(table["columns"])):
            if len(row) != len(table["columns"]):
                raise ValueError(f"Table {number}: incomplete source row {row}")
            rows.append(compact("".join(row)))
        if table.get("label") == "<spread-table>":
            caption, region_text = next(wide)
            expected = caption + "".join(rows)
            quotes = str.maketrans("‘’“”", "''\"\"")
            if expected.translate(quotes) != region_text.translate(quotes):
                raise ValueError(f"Table {number}: caption, header or data differ inside spanning rules")
            start = text.find("\f" + region_text + "\f", pos)
            if start < 0:
                raise ValueError(f"Table {number}: spanning table out of reading order")
            pos = start + 1 + len(region_text)
        else:
            for value in rows:
                start = text.find(value, pos)
                if start < 0:
                    raise ValueError(f"Table {number}: missing, split or out-of-order row: {value}")
                pos = start + len(value)
        row_counts.append(len(rows) - 1)  # Report data rows separately from headers.
    if next(wide, None) is not None:
        raise ValueError("Spanning region has no corresponding native table")
    print(f"{main_pages} main pages + {page_count - main_pages} appendix pages "
          f"(appendix starts on p. {appendix_page}); {block_count} body text groups inside columns; "
          f"{sum(row_counts)} complete data rows {row_counts}, "
          f"plus {len(row_counts)} repeatable headers.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lang", choices=("ko", "en"), default="ko")
    lang = parser.parse_args().lang
    source = REPORTS / f"nextqa-results-paper.{lang}.typ"
    compiler = typst.Compiler(source, root=REPORTS.parent)
    try:
        pdf, warnings = compiler.compile_with_warnings(timestamp=0)
        for warning in warnings:
            print(warning.diagnostic)
        tables = json.loads(compiler.query("table"))
        appendix_page = json.loads(compiler.query("<appendix-page>", field="value", one=True))
        marks = json.loads(compiler.query("<spread-mark>", field="value")) if lang == "en" else []
    except typst.TypstError as error:
        raise SystemExit(error.diagnostic) from error
    verify_layout(pdf, tables, appendix_page, lang, marks)
    source.with_suffix(".pdf").write_bytes(pdf)


if __name__ == "__main__":
    main()
