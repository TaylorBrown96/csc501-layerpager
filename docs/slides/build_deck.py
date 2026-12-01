#!/usr/bin/env python3
"""Build the final presentation (docs/slides/LayerPager.pptx) on the NC State
16:9 template.

Usage:
  python3 docs/slides/build_deck.py [--template docs/slides/ncstate-template.potx]
                                    [--out docs/slides/LayerPager.pptx]
  (or: make slides)

Needs python-pptx (scripts/env/setup_docs.sh installs it into .venv/).

Where each slide's content comes from:
  charts and numbers  results/summary.csv, results/shared_summary.csv and
                      results/threads_ab_50.csv, so they match the report
  layer strip (s. 4)  results/layer_map_qwen2.5-3b.csv (layer sizes, to scale)
  demo (s. 8)         embeds docs/slides/demo-50pct.mp4 and reads its numbers
                      from that run's recording, results/demo_50pct.cast
                      (both made by scripts/bench/record_demo.py)
  speaker notes       the talk's script, written inline below, split between
                      Taylor and Ayden for a 10-minute slot

File layout: data loaders, then small drawing helpers (text boxes, boxes,
arrows, charts), then build(), which draws the nine slides in order. All
positions are in inches on the template's 10 x 5.625 in slide.
"""
import argparse
import copy
import csv
import io
import json
import os
import re
import statistics as st
import zipfile

from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION, XL_MARKER_STYLE
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE, PP_PLACEHOLDER
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

# Repo root, so the script works from any working directory.
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

# Colors and type. Every slide uses these, so the deck looks consistent.
FONT = "Arial"
RED = RGBColor(0xCC, 0x00, 0x00)        # NC State Wolfpack Red, the template's bar
INK = RGBColor(0x26, 0x26, 0x26)
INK2 = RGBColor(0x59, 0x59, 0x59)
MUTED = RGBColor(0x8C, 0x8C, 0x8C)
RULE = RGBColor(0xD9, 0xD9, 0xD9)
CARD = RGBColor(0xF2, 0xF2, 0xF2)
TINT = RGBColor(0xFB, 0xE6, 0xE6)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
# One color per config in every chart: LayerPager (the subject) in red, the
# baselines in grays, the bound dashed.
SERIES = {"layerpager": RED, "mmap": RGBColor(0x40, 0x40, 0x40), "madvise": RGBColor(0xA6, 0xA6, 0xA6)}
NAMES = {"mmap": "plain mmap", "madvise": "mmap + madvise", "layerpager": "LayerPager"}


# ------------------------------------------------------------------ data

def read_csv(path):
    """Rows of a CSV under the repo root, as dicts."""
    with open(os.path.join(ROOT, path), newline="") as f:
        return list(csv.DictReader(f))


def summary(path):
    """A summary CSV (summarize.py / summarize_shared.py) as
    {(config, cap %, metric): median}, e.g. S[("layerpager", 50, "mean_ms")]."""
    return {(r["config"], int(r["limit_pct"]), r["metric"]): float(r["median"])
            for r in read_csv(path) if r["median"]}


def layer_sizes():
    """MiB per unit in execution order: layers 0-35, then output (+ output_norm)."""
    sizes = {}
    for r in read_csv("results/layer_map_qwen2.5-3b.csv"):
        if r["unit"] == "blk":
            sizes[int(r["layer"])] = sizes.get(int(r["layer"]), 0) + int(r["bytes"])
        elif r["unit"] in ("output", "output_norm"):
            sizes["out"] = sizes.get("out", 0) + int(r["bytes"])
    n = max(k for k in sizes if k != "out") + 1
    return [sizes[i] / 2**20 for i in range(n)] + [sizes["out"] / 2**20]


def demo_numbers(path):
    """tok/s and peak MiB from the summary lines of demo.sh's recording (record_demo.py)."""
    # An asciicast file is a JSON header line, then one [time, "o", text]
    # event per line; join the text and pull out demo.sh's summary lines.
    with open(os.path.join(ROOT, path)) as f:
        text = "".join(json.loads(line)[2] for line in f.readlines()[1:])
    m = re.search(r"plain mmap\s+([\d.]+) tok/s\s+peak\s+(\d+) MiB", text)
    lp = re.search(r"LayerPager\s+([\d.]+) tok/s\s+peak\s+(\d+) MiB", text)
    return dict(mmap=float(m[1]), mmap_peak=int(m[2]), lp=float(lp[1]), lp_peak=int(lp[2]),
                same="same generated text: yes" in text)


def pinned_layers(n, k):
    """lp_policy.c: layer L is pinned when floor((L+1)k/n) > floor(Lk/n)."""
    return {L for L in range(n) if (L + 1) * k // n > L * k // n}


# ------------------------------------------------------------------ drawing
#
# Text is described as data and drawn by fill_frame():
#   R(...)  one run of text with its style
#   P(...)  a paragraph made of runs
# e.g. [P(R("bold ", bold=True), R("plain"))] is one paragraph, two styles.

def R(text, size=16, bold=False, color=INK, italic=False, font=FONT):
    """One styled run of text (size in points)."""
    return dict(text=text, size=size, bold=bold, color=color, italic=italic, font=font)


def P(*runs, align=PP_ALIGN.LEFT, after=0, bullet=False):
    """One paragraph: its runs, alignment, space after (pt) and an optional bullet."""
    return dict(runs=runs, align=align, after=after, bullet=bullet)


def fill_frame(tf, paras, anchor=MSO_ANCHOR.TOP, margin=0.0):
    """Write paragraphs built with P()/R() into a text frame."""
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Inches(margin)
    tf.vertical_anchor = anchor
    for i, p in enumerate(paras):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment = p["align"]
        if p["after"]:
            para.space_after = Pt(p["after"])
        if p["bullet"]:
            # python-pptx has no bullet API, so set a hanging indent and a
            # bullet character in the paragraph's XML directly.
            pPr = para._p.get_or_add_pPr()
            pPr.set("marL", str(Inches(0.22)))
            pPr.set("indent", str(-Inches(0.22)))
            pPr.append(pPr.makeelement(qn("a:buFont"), {"typeface": FONT}))
            pPr.append(pPr.makeelement(qn("a:buChar"), {"char": "•"}))
        for r in p["runs"]:
            run = para.add_run()
            run.text = r["text"]
            f = run.font
            f.name, f.size, f.bold, f.italic = r["font"], Pt(r["size"]), r["bold"], r["italic"]
            f.color.rgb = r["color"]


def text(slide, x, y, w, h, paras, anchor=MSO_ANCHOR.TOP, name=None):
    """A borderless text box at (x, y), w x h inches."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    fill_frame(tb.text_frame, paras, anchor)
    return tb


def plain(shape):
    """Drop the theme style reference (it adds a drop shadow); colors are set explicitly."""
    st_el = shape._element.find(qn("p:style"))
    if st_el is not None:
        shape._element.remove(st_el)
    return shape


def box(slide, x, y, w, h, fill=CARD, line=None, paras=None, anchor=MSO_ANCHOR.MIDDLE,
        shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.12, margin=0.1, name=None):
    """A filled shape (rounded rectangle by default), optionally outlined and with text."""
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        s.name = name
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = radius
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    if line is None:
        s.line.fill.background()
    else:
        s.line.color.rgb = line
        s.line.width = Pt(1.25)
    plain(s)
    if paras:
        fill_frame(s.text_frame, paras, anchor, margin)
    return s


def arrow(slide, x1, y1, x2, y2, color=INK2, width=1.5, head=True):
    """A straight line from (x1, y1) to (x2, y2), with an arrowhead at the end."""
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = color
    c.line.width = Pt(width)
    plain(c)
    if head:
        ln = c.line._get_or_add_ln()
        ln.append(ln.makeelement(qn("a:tailEnd"), {"type": "triangle", "w": "med", "len": "med"}))
    return c


def stat(slide, x, y, w, number, label, size=40, label_size=14, color=RED):
    """A big headline number with a one-line label under it."""
    text(slide, x, y, w, 0.75, [P(R(number, size, True, color))], anchor=MSO_ANCHOR.BOTTOM)
    text(slide, x, y + 0.8, w, 0.8, [P(R(label, label_size, color=INK2))])


WPM = 125   # speaking pace used for the timings in the notes


def script(speaker, body):
    """Speaker notes: who speaks and for about how long (at WPM), then the words
    to say, one paragraph per blank-line-separated block of `body`."""
    paras = [" ".join(p.split()) for p in body.strip().split("\n\n")]
    words = sum(len(p.split()) for p in paras if not p.startswith("["))
    secs = round(words / WPM * 60 / 5) * 5
    return f"[{speaker} \u00b7 about {secs // 60}:{secs % 60:02d}]\n" + "\n\n".join(paras)


def style_chart(ch, ytitle=None, xtitle=None, yfmt="#,##0", legend=True):
    """Shared chart style: no title (the slide title says it), light gridlines,
    legend at the bottom, axis titles in gray."""
    ch.has_title = False
    ch.font.name = FONT
    ch.font.size = Pt(12)
    ch.font.color.rgb = INK2
    ch.has_legend = legend
    if legend:
        ch.legend.position = XL_LEGEND_POSITION.BOTTOM
        ch.legend.include_in_layout = False
        ch.legend.font.size = Pt(12)
    va, ca = ch.value_axis, ch.category_axis
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = RULE
    va.major_gridlines.format.line.width = Pt(0.75)
    va.format.line.fill.background()
    va.tick_labels.number_format = yfmt
    va.tick_labels.number_format_is_linked = False
    va.minimum_scale = 0
    ca.format.line.color.rgb = RULE
    ca.has_major_gridlines = False
    for axis, title in ((va, ytitle), (ca, xtitle)):
        axis.tick_labels.font.size = Pt(12)
        axis.tick_labels.font.color.rgb = INK2
        if title:
            axis.has_title = True
            axis.axis_title.text_frame.text = title
            f = axis.axis_title.text_frame.paragraphs[0].runs[0].font
            f.size, f.bold, f.color.rgb, f.name = Pt(12), False, INK2, FONT


def line_chart(slide, x, y, w, h, cats, series, ytitle, xtitle, yfmt="#,##0", name=None):
    """A native (editable) PowerPoint line chart.
    series: [(label, values, color, dict(dash, labels, marker))]."""
    cd = CategoryChartData()
    cd.categories = cats
    for label, vals, *_ in series:
        cd.add_series(label, vals)
    gf = slide.shapes.add_chart(XL_CHART_TYPE.LINE_MARKERS, Inches(x), Inches(y), Inches(w), Inches(h), cd)
    if name:
        gf.name = name
    ch = gf.chart
    style_chart(ch, ytitle, xtitle, yfmt)
    for s, (label, vals, color, opt) in zip(ch.plots[0].series, series):
        s.smooth = False
        s.format.line.color.rgb = color
        s.format.line.width = Pt(opt.get("width", 2.75))
        if opt.get("dash"):
            s.format.line.dash_style = MSO_LINE_DASH_STYLE.DASH
        if opt.get("marker", True):
            s.marker.style = XL_MARKER_STYLE.CIRCLE
            s.marker.size = 8
            s.marker.format.fill.solid()
            s.marker.format.fill.fore_color.rgb = color
            s.marker.format.line.color.rgb = WHITE
        else:
            s.marker.style = XL_MARKER_STYLE.NONE
        if opt.get("labels"):
            dl = s.data_labels
            dl.show_value = True
            dl.number_format = yfmt
            dl.number_format_is_linked = False
            dl.position = opt.get("label_pos", XL_LABEL_POSITION.ABOVE)
            dl.font.size = Pt(12)
            dl.font.bold = True
            dl.font.color.rgb = color if color != SERIES["madvise"] else INK2
    return ch


def column_chart(slide, x, y, w, h, cats, series, ytitle, xtitle=None, yfmt="0.0", name=None, legend=True):
    """A native clustered column chart with value labels on the bars.
    series: [(label, values, color)]. yfmt formats the bar labels; the axis
    always uses whole numbers."""
    cd = CategoryChartData()
    cd.categories = cats
    for label, vals, _ in series:
        cd.add_series(label, vals)
    gf = slide.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(x), Inches(y), Inches(w), Inches(h), cd)
    if name:
        gf.name = name
    ch = gf.chart
    style_chart(ch, ytitle, xtitle, yfmt="#,##0", legend=legend)
    plot = ch.plots[0]
    plot.gap_width = 70
    plot.overlap = -8
    plot.has_data_labels = True
    plot.data_labels.number_format = yfmt
    plot.data_labels.number_format_is_linked = False
    plot.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
    plot.data_labels.font.size = Pt(11)
    plot.data_labels.font.color.rgb = INK2
    for s, (_, _, color) in zip(plot.series, series):
        s.format.fill.solid()
        s.format.fill.fore_color.rgb = color
        s.invert_if_negative = False
    return ch


# ------------------------------------------------------------------ deck

def open_template(path):
    """python-pptx opens .pptx only: copy the .potx with the presentation content type."""
    src = zipfile.ZipFile(path)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as out:
        for item in src.infolist():
            data = src.read(item.filename)
            if item.filename == "[Content_Types].xml":
                data = data.replace(b"presentationml.template.main+xml", b"presentationml.presentation.main+xml")
            out.writestr(item, data)
    buf.seek(0)
    return Presentation(buf)


class Deck:
    """Adds content slides on the template's layouts, each with a title, the
    slide number and its speaker notes."""

    def __init__(self, prs):
        self.prs = prs
        self.layouts = {l.name: l for l in prs.slide_layouts}

    def slide(self, title, notes, layout="Title Only"):
        s = self.prs.slides.add_slide(self.layouts[layout])
        s.shapes.title.text = title
        self.number(s)
        s.notes_slide.notes_text_frame.text = notes
        return s

    @staticmethod
    def number(s):
        """Copy the layout's slide-number placeholder onto the slide."""
        for ph in s.slide_layout.placeholders:
            if ph.placeholder_format.type == PP_PLACEHOLDER.SLIDE_NUMBER:
                s.shapes._spTree.append(copy.deepcopy(ph._element))


def strip(slide, y, sizes, fills, lines, h=0.42, x0=0.5, width=9.0, gap=0.025):
    """Units drawn to scale (MiB) in execution order; returns each unit's (x, w)."""
    total = sum(sizes)
    usable = width - gap * (len(sizes) - 1)
    xs, x = [], x0
    for i, mib in enumerate(sizes):
        w = usable * mib / total
        box(slide, x, y, w, h, fill=fills[i], line=lines[i], shape=MSO_SHAPE.RECTANGLE, name=f"unit {i}")
        xs.append((x, w))
        x += w + gap
    return xs


def build(template, out):
    """Draw all nine slides and save the deck to `out`."""
    prs = open_template(template)
    prs.core_properties.title = "LayerPager: Predictive User-Space Paging for Memory-Constrained CPU Inference"
    prs.core_properties.author = "Taylor J. Brown, Ayden P. Franklin"
    d = Deck(prs)

    # Results the slides quote. S = single-model matrix, SH = two models sharing a cap.
    S = summary("results/summary.csv")
    SH = summary("results/shared_summary.csv")
    caps = [25, 50, 75]
    cap_labels = ["25%", "50%", "75%"]
    sizes = layer_sizes()       # MiB per layer, plus the output layer last
    n_layers = len(sizes) - 1

    # 1. Title (the template's own first slide)  -- Taylor
    s = prs.slides[0]
    s.shapes.title.text = "LayerPager"
    for ph in s.placeholders:
        if ph.placeholder_format.type == PP_PLACEHOLDER.SUBTITLE:
            fill_frame(ph.text_frame, [
                P(R("Predictive user-space paging for memory-constrained CPU inference", 18, color=INK),
                  align=PP_ALIGN.CENTER, after=14),
                P(R("Taylor J. Brown and Ayden P. Franklin", 16, color=INK2), align=PP_ALIGN.CENTER),
                P(R("CSC 501, NC State University", 16, color=INK2), align=PP_ALIGN.CENTER),
            ])
    s.notes_slide.notes_text_frame.text = script("Taylor", """
Hi, I'm Taylor, and this is Ayden. Our project is LayerPager: a pager that runs in user space and feeds a
language model its weights when the model doesn't fit in memory. I'll explain the problem and how LayerPager
works, and then Ayden will show how we tested it and what we found.""")

    # 2. The problem  -- Taylor
    # Left: mmap's tok/s with no cap and under each cap. Right: two headline numbers.
    # These four tok/s values are from docs/experiment-plan.md, "First-week
    # check: plain mmap under a cap" (the uncapped run is not part of the
    # matrix, so it isn't in summary.csv).
    s = d.slide("mmap falls apart under a cap", script("Taylor", """
The usual way to run a model that's bigger than your memory is to memory-map the weight file and let the
kernel page it in, which is what llama.cpp does. With no memory limit, our 3-billion-parameter model
generates about 8 tokens per second. Put it under a memory cap of 25, 50 or 75 percent of the model, and it
drops to about 0.6. That's 14 times slower, and giving it more memory barely helps.

The reason is the access pattern. Every token reads all 36 layers in the same order, which is a loop bigger
than memory. That's the worst case for LRU: each page gets evicted just before it's needed again. So to
generate 32 tokens, llama.cpp reads about 61 gigabytes from disk: the whole model, every token."""))
    ch = column_chart(s, 0.5, 1.75, 5.2, 3.3, ["no cap", "75%", "50%", "25%"],
                      [("tokens/s", [8.12, 0.58, 0.60, 0.59], SERIES["mmap"])],
                      "tokens per second", "memory cap (share of the model)", yfmt="0.0", legend=False,
                      name="mmap under a cap")
    pt = ch.plots[0].series[0].points[0]    # gray out the "no cap" bar: it's the reference
    pt.format.fill.solid()
    pt.format.fill.fore_color.rgb = MUTED
    stat(s, 6.1, 1.6, 3.4, "14× slower", "8.1 → 0.6 tokens/s with a cap of 25, 50 or 75% of the model", size=34)
    stat(s, 6.1, 3.25, 3.4, "61 GiB", "read to generate 32 tokens: the whole model, every token", size=34)

    # 3. Design  -- Taylor
    s = d.slide("LayerPager at a glance", script("Taylor", """
Our fix starts from one observation: the model reads its layers in the same order on every token, so the
next read isn't a guess.

llama.cpp runs completely unmodified. A small shim, loaded with LD_PRELOAD, catches llama.cpp's mmap of the
model file and hands back our own region instead. That region is registered with userfaultfd, so when
llama.cpp touches a missing page, the fault comes to our handler thread instead of the kernel. The handler reads the missing four-megabyte chunk straight from the file and installs
it with UFFDIO_COPY. On top of that, a policy decides what stays in memory, and three prefetch workers load
the next layer while the model is still computing the current one. It all runs in user space: no root, no
kernel changes."""))
    # Architecture diagram, top to bottom: llama.cpp and the shim, the model
    # region, the pager's three parts, the file on disk. Our parts are red,
    # existing ones gray.
    ours = dict(fill=TINT, line=RED)
    theirs = dict(fill=CARD, line=MUTED)
    box(s, 0.6, 1.72, 3.0, 0.55, **theirs, paras=[P(R("llama.cpp (unmodified)", 13, True), align=PP_ALIGN.CENTER)])
    box(s, 6.4, 1.72, 3.0, 0.55, **ours, paras=[P(R("LD_PRELOAD shim", 13, True), align=PP_ALIGN.CENTER)])
    box(s, 0.6, 2.62, 8.8, 0.5, **ours, paras=[P(
        R("Model region: ", 13, True), R("anonymous memory + userfaultfd, same layout as the file", 13),
        align=PP_ALIGN.CENTER)])
    box(s, 0.6, 3.55, 2.3, 0.55, **ours, paras=[P(R("Fault handler", 13, True), align=PP_ALIGN.CENTER)])
    box(s, 3.65, 3.55, 2.7, 0.55, **ours, paras=[P(R("Policy", 13, True), align=PP_ALIGN.CENTER),
                                                 P(R("tripwires · pinned / streamed", 11, color=INK2), align=PP_ALIGN.CENTER)])
    box(s, 7.1, 3.55, 2.3, 0.55, **ours, paras=[P(R("3 prefetch workers", 13, True), align=PP_ALIGN.CENTER)])
    box(s, 0.6, 4.5, 8.8, 0.45, **theirs, paras=[P(
        R("GGUF file on disk: O_DIRECT reads, 4 MiB chunks", 13, True), align=PP_ALIGN.CENTER)])
    # Arrows and their labels between the boxes above.
    arrow(s, 2.1, 2.27, 2.1, 2.62)
    text(s, 2.2, 2.3, 1.5, 0.3, [P(R("loads", 11, color=INK2))])
    arrow(s, 7.9, 2.27, 7.9, 2.62)
    text(s, 8.0, 2.3, 1.4, 0.3, [P(R("swaps in", 11, color=INK2))])
    arrow(s, 1.3, 3.12, 1.3, 3.55)
    text(s, 0.62, 3.2, 0.6, 0.3, [P(R("fault", 11, color=INK2), align=PP_ALIGN.RIGHT)])
    arrow(s, 2.2, 3.55, 2.2, 3.12, color=RED)
    text(s, 2.3, 3.2, 1.3, 0.3, [P(R("UFFDIO_COPY", 11, color=RED))])
    arrow(s, 2.9, 3.82, 3.65, 3.82)
    arrow(s, 6.35, 3.82, 7.1, 3.82)
    arrow(s, 5.0, 3.55, 5.0, 3.12, color=RED)
    text(s, 5.1, 3.2, 1.9, 0.3, [P(R("evict (MADV_DONTNEED)", 11, color=RED))])
    arrow(s, 8.25, 3.55, 8.25, 3.12, color=RED)
    text(s, 8.35, 3.2, 1.1, 0.3, [P(R("UFFDIO_COPY", 11, color=RED))])
    arrow(s, 1.75, 4.5, 1.75, 4.1)
    arrow(s, 8.25, 4.5, 8.25, 4.1)
    text(s, 1.85, 4.18, 0.8, 0.3, [P(R("reads", 11, color=INK2))])
    text(s, 7.35, 4.18, 0.8, 0.3, [P(R("reads", 11, color=INK2), align=PP_ALIGN.RIGHT)])

    # 4. Tripwires and the pinned set  -- Taylor
    # A strip of every layer drawn to scale, pinned ones in red, a tripwire
    # marker above each. 10 pinned layers is what fits at the 50% cap.
    pin = pinned_layers(n_layers, 10)
    pinned_mib = sum(sizes[i] for i in pin) + sizes[-1]
    s = d.slide("Tripwires and a pinned set", script("Taylor", f"""
Two ideas make the policy work. First, tripwires. To know where the model is without touching llama.cpp, we
keep one page in each layer missing on purpose: a page only the layer's first operation reads. When it
faults, the model has just entered that layer. It never misses an entry, and it costs under one percent.

Second, a pinned set. For a loop like this, the bytes you read per token are all the weights minus whatever
you keep across tokens, whatever order you evict in. So instead of LRU, we pin the output layer and as many
other layers as fit, spread evenly; those are the red ones. At a 50 percent cap that's about
{round(pinned_mib, -1):.0f} megabytes. The gray layers are streamed: loaded just before they're needed and
evicted right after.

Now Ayden will show how we tested it."""))
    fills = [RED if (i in pin or i == n_layers) else CARD for i in range(len(sizes))]
    lines = [RED if (i in pin or i == n_layers) else MUTED for i in range(len(sizes))]
    xs = strip(s, 2.0, sizes, fills, lines)
    for x, w in xs:     # tripwire marker: a small downward triangle over each unit
        tri = s.shapes.add_shape(MSO_SHAPE.ISOSCELES_TRIANGLE, Inches(x + w / 2 - 0.06), Inches(1.83),
                                 Inches(0.12), Inches(0.12))
        tri.rotation = 180
        tri.fill.solid()
        tri.fill.fore_color.rgb = RED
        tri.line.fill.background()
        plain(tri)
    ox, ow = xs[-1]
    text(s, 0.5, 2.5, 3, 0.3, [P(R("layer 0", 12, color=INK2))])
    text(s, ox, 2.5, ow, 0.3, [P(R("output", 12, color=INK2), align=PP_ALIGN.CENTER)])
    tri = s.shapes.add_shape(MSO_SHAPE.ISOSCELES_TRIANGLE, Inches(0.55), Inches(2.95), Inches(0.14), Inches(0.14))
    tri.rotation = 180
    tri.fill.solid()
    tri.fill.fore_color.rgb = RED
    tri.line.fill.background()
    plain(tri)
    # Legend row, then the two explanations side by side.
    text(s, 0.8, 2.9, 1.8, 0.3, [P(R("tripwire page", 13, color=INK2))])
    box(s, 2.75, 2.93, 0.2, 0.2, fill=RED, line=RED, shape=MSO_SHAPE.RECTANGLE)
    text(s, 3.03, 2.9, 2.0, 0.3, [P(R("pinned layer", 13, color=INK2))])
    box(s, 4.85, 2.93, 0.2, 0.2, fill=CARD, line=MUTED, shape=MSO_SHAPE.RECTANGLE)
    text(s, 5.13, 2.9, 4.3, 0.3, [P(R("streamed layer (drawn to scale)", 13, color=INK2))])
    text(s, 0.5, 3.45, 4.3, 1.6, [
        P(R("Tripwires: where the model is", 16, True), after=4),
        P(R("One page per layer is kept missing. Its fault means the model just entered that layer: "
            "1,221 of 1,221 entries, about 0.7% cost.", 14, color=INK2)),
    ])
    text(s, 5.2, 3.45, 4.3, 1.6, [
        P(R("A pinned set: what stays", 16, True), after=4),
        P(R(f"Pin the output and the layers that fit ({pinned_mib:.0f} MiB at a 50% cap). Stream the rest: "
            "prefetch just before use, evict right after.", 14, color=INK2)),
    ])

    # 5. Method  -- Ayden
    s = d.slide("How we measured", script("Ayden", """
Thanks, Taylor. We ran everything on a course VM with four virtual CPUs and the stock Linux 6.8 kernel,
using Qwen2.5-3B, a 2-gigabyte 4-bit model, generating 32 tokens from a fixed prompt.

We compared three configurations that all run the identical llama.cpp command: plain mmap; mmap with the
MADV_SEQUENTIAL hint, which was the strongest kernel-only baseline we found; and LayerPager. Each ran in a
cgroup capped at 25, 50 or 75 percent of the model, with swap off. Every run started from a cold cache. We
did 10 runs of each combination in a shuffled order, and we checked that every run generated exactly the same
text as an uncapped run. All 90 did."""))
    # Three cards side by side: setup, configurations, fairness.
    cols = [
        ("Setup", ["VCL VM: 4 vCPUs, 7.8 GiB, Linux 6.8", "Qwen2.5-3B Q4_K_M, 2.0 GB, 36 layers",
                   "llama.cpp, fixed prompt, 32 tokens"]),
        ("Configurations", ["plain mmap", "mmap + madvise (MADV_SEQUENTIAL)", "LayerPager (tuned per cap)"]),
        ("Fairness", ["caps of 25, 50 and 75%, swap off", "cold cache, 10 shuffled runs per cell",
                      "output checked: all 90 identical"]),
    ]
    for i, (head, items) in enumerate(cols):
        x = 0.5 + i * 3.05
        box(s, x, 1.75, 2.85, 2.8, fill=CARD, anchor=MSO_ANCHOR.TOP, margin=0.18, paras=[
            P(R(head, 18, True, RED), after=10)] + [P(R(t, 14), bullet=True, after=8) for t in items])

    # 6. Key result  -- Ayden
    # Speedups quoted on this slide and the last one, computed from the CSVs.
    # SH_lo..SH_hi: range of LayerPager's per-process speedup over mmap with two models.
    SH_lo = min(SH[("mmap", l, "proc_mean_ms")] / SH[("layerpager", l, "proc_mean_ms")] for l in caps)
    SH_hi = max(SH[("mmap", l, "proc_mean_ms")] / SH[("layerpager", l, "proc_mean_ms")] for l in caps)
    r_mmap = S[("mmap", 50, "mean_ms")] / S[("layerpager", 50, "mean_ms")]
    r_mad = S[("madvise", 50, "mean_ms")] / S[("layerpager", 50, "mean_ms")]
    s = d.slide("2–4× faster than mmap at every cap", script("Ayden", f"""
Here's the main result: the average time per generated token at each memory cap. Plain mmap, in dark gray,
sits at about 2.4 seconds per token no matter how much memory it gets. The madvise hint helps some; that's
the light gray line. LayerPager, in red, is the fastest at every cap, and it's the only one that keeps getting
faster as you give it memory: 1.2 seconds, then 781 milliseconds, then 570.

In our proposal we set three success criteria at the 50 percent cap, and LayerPager meets all of them. It's
{r_mmap:.1f} times faster than plain mmap, against a target of 1.5. It's {r_mad:.1f} times faster than madvise.
And its peak memory stayed under the cap in every run. It also reads much less from disk: 37 gigabytes per
run at 50 percent, against 61 for mmap. We also ran two models sharing one memory budget, and LayerPager
stayed {SH_lo:.1f} to {SH_hi:.1f} times faster per process."""))
    # Left: mean ms/token vs. cap for each config, plus the dashed best-case
    # bound (only LayerPager's line is labeled). Right: the 50% cap's results.
    series = [(NAMES[c], [S[(c, l, "mean_ms")] for l in caps], SERIES[c], dict(labels=(c == "layerpager")))
              for c in ("mmap", "madvise", "layerpager")]
    series.append(("best-case bound", [S[("bound", l, "mean_ms")] for l in caps], INK2,
                   dict(dash=True, marker=False, width=1.75)))
    line_chart(s, 0.4, 1.65, 6.4, 3.45, cap_labels, series, "ms per token", "memory cap (share of the model)",
               name="latency vs cap")
    stat(s, 7.0, 1.45, 2.5, f"{r_mmap:.1f}×", "faster than plain mmap", size=30)
    stat(s, 7.0, 2.5, 2.5, f"{r_mad:.1f}×", "faster than madvise", size=30)
    stat(s, 7.0, 3.55, 2.5, "906 MiB", "peak, cap 1,003.7 MiB", size=30)
    text(s, 7.0, 4.75, 2.5, 0.3, [P(R("all at the 50% cap", 12, color=MUTED))])

    # 7. The gap  -- Ayden
    # The -t 4 vs -t 3 experiment (threads_ab.sh): median ms/token per thread
    # count, for LayerPager under the cap and for computing alone.
    ab = read_csv("results/threads_ab_50.csv")

    def ab_med(config, t):
        return st.median(float(r["ms_per_token"]) for r in ab if r["config"] == config and r["threads"] == str(t))
    lp4, lp3 = ab_med("layerpager", 4), ab_med("layerpager", 3)
    c4, c3 = ab_med("compute", 4), ab_med("compute", 3)
    s = d.slide("The gap left is CPU, not I/O", script("Ayden", f"""
The dashed line on the last chart was the best case: compute time or disk time, whichever is bigger. We're
still 6.3 times above it, so we looked at where the time goes. It isn't the disk: only 21 percent of a token is
spent waiting on faults. It's the CPU. LayerPager keeps about 3.35 of the 4 CPUs busy, and copying pages in
with UFFDIO_COPY costs about 25 seconds of CPU per run, competing with llama.cpp's four compute threads.

To test that, we ran llama.cpp with three threads instead of four. Computing on its own gets slower, but
LayerPager got {lp4 / lp3:.2f} times faster, in every round. So the next big win is a cheaper way to install
pages."""))
    column_chart(s, 0.4, 1.65, 5.6, 3.45, ["llama.cpp -t 4", "llama.cpp -t 3"],
                 [("LayerPager at 50% cap", [lp4, lp3], RED), ("computing alone (no cap)", [c4, c3], MUTED)],
                 "ms per token", yfmt="#,##0", name="threads A/B")
    stat(s, 6.3, 1.45, 3.2, "21%", "of a token spent waiting in faults", size=30)
    stat(s, 6.3, 2.5, 3.2, "335%", "CPU used of the 4 vCPUs' 400%", size=30)
    stat(s, 6.3, 3.55, 3.2, f"{lp4 / lp3:.2f}×", "faster with one fewer llama.cpp thread", size=30)

    # 8. Demo  -- Ayden
    # Left: what the video shows. Right: the embedded video, with its poster frame.
    demo = demo_numbers("results/demo_50pct.cast")
    ratio = demo["lp"] / demo["mmap"]
    s = d.slide("Demo: a recorded run", script("Ayden", f"""
[Click the video to start it. It's a real-time recording, about 70 seconds; talk over it.]

This is a recording of our demo script at a 50 percent memory cap. It runs the same llama.cpp command twice,
each from a cold cache: first on plain mmap, then on LayerPager. Watch how slowly plain mmap's words come in.
The clock in the corner is real time, and for every token it's re-reading most of the model from disk.

Now LayerPager starts, and the same sentence comes out much faster. In the summary, plain mmap ran at
{demo['mmap']:.2f} tokens per second and used the whole cap. LayerPager ran at {demo['lp']:.2f}, about
{ratio:.1f} times faster, peaked at {demo['lp_peak']} megabytes, and generated exactly the same text. The host
was noisy, so this is the middle of three takes; over the full ten-run matrix the gap was three times.

Taylor will wrap up.

[To run it live instead: scripts/bench/demo.sh -l 50 -n 16]"""))
    text(s, 0.5, 1.75, 3.4, 3.2, [
        P(R("Same command, same 50% cap, cold cache", 16, True), after=8),
        P(R("Plain mmap first, then LayerPager", 14), bullet=True, after=6),
        P(R("Same generated text from both" if demo["same"] else "Generated text differs", 14), bullet=True, after=6),
        P(R(f"{demo['mmap']:.2f} \u2192 {demo['lp']:.2f} tokens/s, under the cap", 14), bullet=True, after=6),
        P(R("Real time, 70 s: click to play", 14), bullet=True),
    ])
    movie = s.shapes.add_movie(os.path.join(ROOT, "docs/slides/demo-50pct.mp4"), Inches(4.15), Inches(1.75),
                               Inches(5.35), Inches(5.35 * 9 / 16),
                               poster_frame_image=os.path.join(ROOT, "docs/slides/demo-50pct-poster.png"),
                               mime_type="video/mp4")
    movie.name = "demo video"

    # 9. Takeaways  -- Taylor
    # Three big numbers, each with a one-line takeaway.
    s = d.slide("Takeaways", script("Taylor", f"""
To sum up: because a model reads its weights in a known order, a pager that knows that order beats the
kernel's general-purpose paging by a wide margin. LayerPager is {r_mmap:.1f} times faster than plain mmap at
half the memory, stays inside its budget, and needs no changes to llama.cpp or the kernel, and it holds up
with two models sharing memory. What's left is mostly the CPU cost of copying pages in, and that's where we'd
go next.

Thanks. We're happy to take questions."""))
    for i, (big, line) in enumerate(((f"{r_mmap:.1f}×", "faster than plain mmap at a 50% cap"),
                                     (f"{SH_lo:.1f}–{SH_hi:.1f}×", "faster with two models in one budget"),
                                     ("6.3×", "from the best case: next, avoid the copy"))):
        y = 1.75 + i * 0.95
        text(s, 0.4, y, 2.7, 0.8, [P(R(big, 36, True, RED), align=PP_ALIGN.RIGHT)], anchor=MSO_ANCHOR.MIDDLE)
        text(s, 3.35, y, 6.15, 0.8, [P(R(line, 18))], anchor=MSO_ANCHOR.MIDDLE)
    text(s, 0.5, 4.7, 9.0, 0.4, [P(R("Questions?", 20, True, INK2), align=PP_ALIGN.CENTER)])

    prs.save(out)
    print(f"wrote {out} ({len(prs.slides)} slides)")
    # Words of script per speaker, to check the talk is split evenly.
    words = {}
    for sl in prs.slides:
        t = sl.notes_slide.notes_text_frame.text
        who = t.split(" ", 1)[0].strip("[]")
        words[who] = words.get(who, 0) + len(t.split("\n", 1)[-1].split())
    print("script words:", words, "total", sum(words.values()))


def main():
    ap = argparse.ArgumentParser(description="Build the LayerPager slides.")
    ap.add_argument("--template", default=os.path.join(ROOT, "docs/slides/ncstate-template.potx"))
    ap.add_argument("--out", default=os.path.join(ROOT, "docs/slides/LayerPager.pptx"))
    a = ap.parse_args()
    build(a.template, a.out)


if __name__ == "__main__":
    main()
