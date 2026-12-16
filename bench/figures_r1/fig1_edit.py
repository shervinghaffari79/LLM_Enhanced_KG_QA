"""
Correct the worked pipeline figure (Fig. 1) in place, without redrawing it.

    python3 -I bench/figures_r1/fig1_edit.py <figures/hdqa_pipeline_overview.jpg> <figures/hdqa_pipeline_overview_r1.jpg>

Edits, each matching the method as implemented (bench/pipeline.py, Section 4):
  * panel 2 title "Typed Retrieval" -> "Relation-Guided Retrieval"; the entity-type legend is replaced by the anchor note,
    since retrieval ranks relations, not entity types;
  * panel 4: the cross-encoder outputs are logits, not probabilities, so the score column shows the rank; the
    "minimum 5 triples always kept" rule is inactive by default and is replaced by "no score threshold by default";
  * both vendor logos are replaced by a generic language-model icon.
"""
from __future__ import annotations

import sys

from PIL import Image, ImageDraw, ImageFont

FONT = "/usr/share/fonts/opentype/inter/"
WHITE, INK = (255, 255, 255), (20, 20, 20)


def text_center(d, box, s, font, fill=INK):
    x0, y0, x1, y1 = box
    l, t, r, b = d.textbbox((0, 0), s, font=font)
    d.text(((x0 + x1 - (r - l)) / 2 - l, (y0 + y1 - (b - t)) / 2 - t), s, font=font, fill=fill)


def llm_icon(d, cx, cy, size):
    h = size / 2
    d.rounded_rectangle((cx - h, cy - h, cx + h, cy + h), radius=size * 0.18, outline=INK, width=5)
    for k in (-0.5, 0, 0.5):           # connector pins on all four sides
        o = k * h * 1.1
        for (ax, ay, bx, by) in ((cx + o, cy - h, cx + o, cy - h - 14), (cx + o, cy + h, cx + o, cy + h + 14),
                                 (cx - h, cy + o, cx - h - 14, cy + o), (cx + h, cy + o, cx + h + 14, cy + o)):
            d.line((ax, ay, bx, by), fill=INK, width=5)
    text_center(d, (cx - h, cy - h, cx + h, cy + h), "LLM", ImageFont.truetype(FONT + "Inter-Bold.otf", int(size * 0.33)))


def main(src: str, dst: str) -> None:
    im = Image.open(src).convert("RGB")
    d = ImageDraw.Draw(im)
    # panel 2 title
    d.rectangle((748, 16, 1010, 62), fill=WHITE)
    d.text((752, 17), "2. Relation-Guided Retrieval", font=ImageFont.truetype(FONT + "Inter-SemiBold.otf", 34), fill=INK)
    # entity-type legend -> anchor note
    d.rectangle((745, 394, 1425, 446), fill=WHITE)
    d.text((755, 404), "anchor: the topic entity named in the question (bold node)",
           font=ImageFont.truetype(FONT + "Inter-Italic.otf", 21), fill=INK)
    # cross-encoder score column: logits are not probabilities -> show the rank
    rows = [(690, 728), (733, 773), (776, 816), (819, 860)]
    f = ImageFont.truetype(FONT + "Inter-Regular.otf", 23)
    for i, (y0, y1) in enumerate(rows, 1):
        d.rectangle((953, y0 + 3, 1012, y1 - 3), fill=WHITE)
        text_center(d, (950, y0, 1014, y1), f"#{i}", f)
    # inactive minimum-triples rule -> default threshold statement
    d.rectangle((410, 998, 760, 1036), fill=WHITE)
    text_center(d, (342, 998, 834, 1036), "no score threshold by default", ImageFont.truetype(FONT + "Inter-Italic.otf", 23))
    # vendor logos -> generic language-model icon
    d.rectangle((318, 179, 410, 282), fill=WHITE)
    llm_icon(d, 363, 230, 66)
    d.rectangle((1466, 776, 1578, 886), fill=WHITE)
    llm_icon(d, 1520, 830, 72)
    im.save(dst, quality=95)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
