# Manuscript annotation layer (R1 revision)

These scripts produce the annotated Overleaf manuscript: highlights that wrap the original text verbatim,
numbered note boxes (modify / insert / consistency / flag / global), and the comment-to-location matrix.

* `spec.py` — every annotation: highlighted passages, reviewer comment ids, required change, supporting evidence.
* `comments.py` — the reviewer comments, their consolidation clusters and evidence status.
* `apply.py` — `python3 apply.py <original.tex> <annotated.tex> <revision_matrix.tex>`; stops if any passage does
  not match exactly once, overlaps another, or crosses a paragraph or table cell.
* `matrix_md.py` — `python3 matrix_md.py <annotated.aux> <revision_matrix.json> <out.md>`; writes
  `../MANUSCRIPT_ANNOTATION_MATRIX.md` with section numbers and pages resolved from the compiled file.

In the manuscript, `\rvannotfalse` (preamble) compiles the unmarked original; with it the PDF text is identical to the
pre-annotation version (checked with `pdftotext`, 0 differing lines).
