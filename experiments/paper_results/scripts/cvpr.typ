// Korean release layout and the English layout measured from Zhang et al. (CVPR 2023).
#let korean-words(body) = {
  show regex("\\S+"): box
  body
}

// End a two-column band before a spanning exhibit without ending the page.
#let column-band = metadata("column-band")

#let paper(title, abstract-heading, abstract, lang: "ko", appendix: none, body) = {
  let en = lang == "en"
  set document(title: title)
  // Leave room for font ascenders/descenders beyond Typst's layout baseline.
  set page(paper: "us-letter", margin: if en {
    // Put the optical inset in the margins/gutter, not around the column flow:
    // a nested pad becomes the parent of floating exhibits.
    (left: 51.11pt, right: 69.39pt, top: 75pt, bottom: 80pt)
  } else { (x: 0.75in, top: 0.75in + 4pt, bottom: 1in + 4pt) },
    numbering: "1", number-align: center)
  set text(font: if en { "TeX Gyre Termes" } else { ("Liberation Serif", "Noto Serif CJK KR") },
    size: if en { 9.96pt } else { 10pt }, lang: lang,
    ligatures: false, hyphenate: en, overhang: false)
  set par(justify: true, leading: if en { 5.35pt } else { 0.43em },
    spacing: if en { 5.35pt } else { 0.6em }, first-line-indent: if en { 11.96pt } else { 0pt })
  show: if en { it => it } else { korean-words }
  set heading(numbering: (..levels) => numbering(
    if levels.pos().len() == 1 { "1." } else if en { "1.1." } else { "1.1" }, ..levels,
  ))
  show heading: set block(above: 0.7em, below: 0.4em, sticky: true)
  show heading.where(level: 1): set text(size: if en { 11.96pt } else { 11pt }, weight: "bold")
  show heading.where(level: 2): set text(size: if en { 10.96pt } else { 10pt },
    weight: "bold", style: if en { "normal" } else { "italic" })
  show link: set text(fill: if en { black } else { rgb("1d465c") })
  set list(indent: 0pt, body-indent: 0.85em, spacing: 0.35em)
  show enum: set text(size: if en { 8.97pt } else { 8.5pt })
  show enum: set par(justify: en, leading: if en { 5pt } else { 0.28em })
  set enum(numbering: "[1]", indent: 0pt, body-indent: if en { 0.65em } else { 0.35em },
    spacing: if en { 0.16em } else { 0.3em })
  show figure: set figure(placement: auto) if en
  show figure.caption: set text(size: 8.97pt) if en
  show figure.caption: set par(justify: true, leading: 4.8pt, first-line-indent: 0pt) if en
  show figure.caption: set align(left) if en

  if en { v(32pt) }
  align(center, block(width: if en { 92% } else { 4.15in }, {
    // Zhang's title occupies ~91% of the text area; don't justify a wrapped title.
    set par(justify: false, first-line-indent: 0pt, leading: 8.2pt) if en
    text(size: if en { 14.35pt } else { 14pt }, weight: "bold", hyphenate: false, title)
  }))
  v(if en { 22pt } else { 0.5em })
  let column-area(content) = if en {
    for band in content.at("children", default: (content,)).split(column-band) {
      columns(2, gutter: 26pt, band.join())
    }
  } else {
    pad(right: 0.25in, columns(2, gutter: 0.25in, content))
  }
  let column-inset(content) = if en { content } else { pad(left: 1pt, right: 5pt, content) }
  column-area({
    align(center, text(size: if en { 11.96pt } else { 11pt }, weight: "bold", abstract-heading))
    v(if en { 4pt } else { 0.2em })
    column-inset({
      {
        set text(style: "italic")
        abstract
      }
      parbreak()
      body
    })
  })
  if appendix != none {
    pagebreak()
    set heading(numbering: none)
    column-area(column-inset({
      context {
        let first = query(selector(heading).after(here())).first()
        assert(first.level == 1 and first.at("label", default: none) == <appendix-start>,
          message: "The first appendix heading must be level 1 and labeled <appendix-start>.")
        let page = first.location().page()
        assert.eq(page, here().page(), message: "The appendix heading must start on the new page.")
        [#metadata(page) <appendix-page>]
      }
      appendix
    }))
  }
}

#let spread-mark(edge, caption: none) = context {
  let p = here().position()
  [#metadata((edge: edge, page: p.page, y: p.y.pt(), caption: caption)) <spread-mark>]
}

#let paper-table(caption, alignments, header, widths: auto, wide: false, placement: auto, ..cells) = context {
  let en = text.lang == "en"
  assert(not wide or en, message: "Spanning tables belong to the English layout.")
  let grid = table(
    columns: if widths != auto { widths }
      else if alignments.at(1) == left { (1fr,) * header.len() }
      else { (1.65fr,) + (1fr,) * (header.len() - 1) },
    align: (x, y) => alignments.at(x) + horizon,
    inset: (x: 1.4pt, y: 2pt), stroke: none,
    table.header(repeat: true,
      table.hline(stroke: 0.75pt), ..header.map(strong), table.hline(stroke: 0.4pt)),
    ..cells.pos(),
    table.hline(stroke: 0.75pt),
  )
  let content = block(width: 100%, breakable: not wide, {
    set text(size: if en { 8.97pt } else { 8pt }, hyphenate: false)
    set table.cell(breakable: false)
    set par(justify: false, leading: if en { 5pt } else { 0.32em }, first-line-indent: 0pt)
    set align(left) if wide
    if wide { spread-mark("start", caption: caption) }
    block(sticky: true, below: 0.4em, inset: (right: if wide { 3pt } else { 0pt }), caption)
    if wide { [#grid <spread-table>] } else { grid }
    if wide { spread-mark("end") }
  })
  if wide { place(placement, scope: "parent", float: true, clearance: 8pt, content) } else { content }
}
