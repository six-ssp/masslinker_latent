"""Render the five static summary plates from public, aggregate-only inputs.

Run python -m scripts.brief_figures. Training curves use scripts.brief_loss.
Use Matplotlib's embedded DejaVu outlines to remove workstation font dependencies.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from matplotlib.colors import to_rgb
import numpy as np
from PIL import Image

OUT = Path(__file__).resolve().parents[1]/"docs"/"briefing-20261227"
NAVY, MUTED, GRID = "#12263A", "#4B6378", "#D8E3E9"
TEAL, BLUE, ORANGE, PURPLE = "#007E83", "#3366B0", "#D88427", "#8056A6"
RUST, PALE = "#A65812", "#F0F5F8"
PALETTE = ["#74899B", PURPLE, TEAL, BLUE]
NAMES = ["Window ML", "Pathway", "Full scan", "Fusion"]
plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "path",
                     "svg.hashsalt": "masslinker-briefing-20261227"})


def tint(ink, concentration):
    return 1. - (1. - np.asarray(to_rgb(ink)))*concentration


class Plate:
    def __init__(self, i, topic, title, lead):
        self.f = plt.figure(figsize=(16, 9), dpi=100, facecolor="white")
        self.ax = self.f.add_axes((0, 0, 1, 1), xlim=(0, 1600), ylim=(900, 0))
        self.ax.set_axis_off()
        self.labels = []
        self.text(54, 41, f"FIG. 0{i}   /   {topic}", 17, TEAL, True)
        self.text(1546, 41, "MASSLINKER     /     2026.12", 15, MUTED, True, "right")
        self.text(52, 96, title, 39, NAVY, True)
        self.text(54, 144, lead, 20, MUTED)
        self.line(54, 176, 1546, 176, GRID)

    def text(self, x, y, s, size=20, ink=NAVY, bold=False, align="left"):
        self.labels.append(self.ax.text(x, y, s, color=ink, size=size*.72, va="center", ha=align,
                                       weight="bold" if bold else "normal", zorder=6,
                                       linespacing=1.28, parse_math=False))

    def line(self, x, y, u, v, ink=GRID, lw=1.15, ls="-", z=2):
        self.ax.plot([x, u], [y, v], color=ink, lw=lw, ls=ls, zorder=z, solid_capstyle="round")

    def box(self, x, y, w, h, bg, edge="none", r=0, ls="-", z=1):
        opts = dict(facecolor=bg, edgecolor=edge, linewidth=1.2, linestyle=ls, zorder=z)
        shape = (FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", **opts)
                 if r else Rectangle((x, y), w, h, **opts))
        self.ax.add_patch(shape)

    def dot(self, x, y, ink, size=10, marker="o"):
        self.ax.plot(x, y, marker, markersize=size, color=ink, mec="white", mew=1, zorder=4)

    def arrow(self, x, y, u, v, ink=MUTED):
        self.ax.add_patch(FancyArrowPatch((x, y), (u, v), arrowstyle="-|>", color=ink,
                                          mutation_scale=16, lw=1.8, zorder=4, shrinkA=0, shrinkB=1))

    def footer(self, text):
        self.line(54, 835, 1546, 835, GRID)
        self.text(54, 865, text, 16, MUTED)

    def save(self, name):
        self.f.canvas.draw()
        extents = []
        for t in self.labels:
            e = t.get_window_extent().expanded(.986, .94)
            if e.x0 < 0 or e.x1 > 1600 or e.y0 < 0 or e.y1 > 900:
                raise ValueError(("out of bounds", t.get_text()))
            for other, box in extents:
                if e.overlaps(box):
                    raise ValueError(("overlap", name, t.get_text(), other.get_text()))
            extents.append((t, e))
        OUT.mkdir(parents=True, exist_ok=True)
        self.f.savefig(OUT/(name+".svg"), metadata={"Date": None})
        dest = OUT/(name+".png")
        self.f.savefig(dest, dpi=300, pil_kwargs={"optimize": True})
        plt.close(self.f)
        with Image.open(dest) as f:
            if f.size != (4800, 2700) or min(f.info["dpi"]) < 299.9:
                raise ValueError("raster resolution")
        print(name, len(extents), "text bounds checked", flush=True)


def architecture():
    a = Plate(1, "SYSTEM", "How one MS1 scan series becomes an evidence report",
              "Two quantitative tracks share one acquisition. The language model reads a locked evidence card.")
    a.text(54, 211, "01   ACQUIRE", 16, MUTED, True)
    a.text(257, 211, "02   ENCODE", 16, MUTED, True)
    a.text(680, 211, "03   COMBINE", 16, MUTED, True)
    a.text(984, 211, "04   ATTRIBUTE", 16, MUTED, True)
    a.text(1302, 211, "05   VERIFY", 16, MUTED, True)
    a.box(54, 319, 156, 212, NAVY, r=10)
    a.text(132, 365, "MS1", 31, "white", True, "center")
    a.text(132, 414, "One sample", 19, "white", True, "center")
    a.text(132, 474, "m/z, signal\nand time", 18, "#D0E4F3", False, "center")
    for y, title, sub, desc, code, col in [
        (243, "1.0    Pathway track", "C++ RBF   /   1,828 windows", "256 KEGG pathways", "gate   →   z_g", PURPLE),
        (441, "2.0    Full-scan track", "8,192 bins   /   0.5 Da", "Log intensity + local contrast", "No RT   →   z_b", TEAL)]:
        a.box(257, y, 364, 169, tint(col, .075), r=8)
        a.box(257, y+6, 5, 157, col)
        a.text(281, y+31, title, 23, col, True)
        a.text(281, y+70, sub, 19)
        a.text(281, y+101, desc, 19)
        a.text(281, y+137, code, 19, col, True)
        a.arrow(210, 424, 253, y+85)
        a.arrow(621, y+85, 677, 423)
    a.box(680, 278, 260, 299, tint(BLUE, .075), r=8)
    a.text(810, 318, "Rule A0", 27, BLUE, True, "center")
    a.text(810, 366, "(z_g + z_b) / 2", 24, NAVY, True, "center")
    a.text(810, 401, "Fixed cutoff at zero", 18, MUTED, False, "center")
    a.line(701, 429, 919, 429)
    a.text(810, 463, "Agreement", 21, BLUE, True, "center")
    a.text(810, 495, "Margin + QC flags", 19, NAVY, False, "center")
    a.text(810, 537, "Report  /  defer", 20, NAVY, True, "center")
    a.arrow(940, 424, 980, 424)
    a.box(984, 245, 276, 225, PALE, r=8)
    a.text(1005, 282, "Evidence card v2", 23, NAVY, True)
    a.text(1005, 327, "Scores and flags", 19)
    a.text(1005, 362, "Mask 256 pathways", 19)
    a.text(1005, 397, "Top 5 pathways", 19)
    a.text(1005, 432, "Top 10 spectral bins", 19)
    a.box(984, 496, 276, 114, tint(ORANGE, .1), r=8)
    a.text(1005, 521, "Two-tier RAG", 21, RUST, True)
    a.text(1005, 555, "2,317 abstracts", 18)
    a.text(1005, 584, "Blood  /  mechanism", 18)
    a.arrow(1122, 471, 1122, 495)
    a.arrow(1260, 357, 1299, 357)
    a.line(1261, 549, 1281, 549, MUTED, 1.8)
    a.line(1281, 549, 1281, 414, MUTED, 1.8)
    a.arrow(1281, 414, 1299, 414)
    a.box(1302, 245, 244, 225, NAVY, r=9)
    for y, t, sz, bold in [(287, "Qwen3-8B", 25, True), (322, "LoRA", 21, True),
                            (366, "Four-step response", 18, False), (424, "verify_or_reject", 20, True)]:
        a.text(1424, y, t, sz, "white", bold, "center")
    a.arrow(1424, 470, 1424, 497)
    a.box(1302, 499, 244, 111, tint(TEAL, .09), r=9)
    a.text(1424, 536, "Research report", 21, TEAL, True, "center")
    a.text(1424, 575, "or rejection", 19, NAVY, False, "center")
    a.box(54, 666, 1492, 127, "white", BLUE, 10, (0, (5, 5)))
    a.text(80, 699, "NEXT    /    CORPUS IN PROGRESS", 16, BLUE, True)
    a.text(80, 750, "FM v2   ·   self-supervised", 23, NAVY, True)
    a.arrow(427, 747, 488, 747, BLUE)
    a.text(522, 750, "[Pathway + FullSpec, D]   →   K / V", 22, NAVY, True)
    a.arrow(987, 747, 1054, 747, BLUE)
    a.text(1089, 750, "Language Q   ·   8B / 27B", 23, NAVY, True)
    a.footer("Released pipeline above. The dashed branch is a research plan. Spectral matches are candidates without MS2 confirmation.")
    a.save("fig1_architecture")


def physics():
    a = Plate(2, "PHYSICAL COVERAGE", "Narrow windows miss most intensity. Timing shifts across sites.",
              "The first diagnostic measures the recorded signal. The second compares fixed readouts on the same held-out scans.")
    a.text(54, 217, "A    /    Recorded MS1 intensity retained", 24, NAVY, True)
    a.text(54, 254, "1,828 windows vs 0.5 Da bins   ·   logarithmic scale", 18, MUTED)
    a.line(803, 206, 803, 801)
    a.text(844, 217, "B    /    Wenzhou lung study", 24, NAVY, True)
    a.text(844, 254, "Held-out AUC   ·   single spectrum, n = 63", 18, MUTED)
    # 09355ed (per-run means) and e02a6b9 (Spanish directory medians).
    narrow = [("Czech pancreas", .030), ("Hangzhou", .121), ("Tianjin", .582),
              ("Spain · POLAR", .77), ("Renal serum", .862), ("Spain · APOLAR", 1.67),
              ("Beijing lung", 8.981)]
    def left(v):
        return 264 + (np.log10(v)+2)*116
    for tick in (.01, .1, 1, 10, 100):
        x = left(tick)
        a.line(x, 301, x, 694, GRID if tick != 100 else TEAL, 1)
        a.text(x, 723, f"{tick:g}%", 16, MUTED, False, "center")
    for i, (name, v) in enumerate(narrow):
        y = 322 + i*58
        a.text(54, y, name, 19, NAVY, False)
        a.line(left(v), y, left(100), y, "#C6D7DC", 2)
        a.dot(left(v), y, PURPLE, 10)
        a.dot(left(100), y, TEAL, 10, "s")
        a.box(left(v)+13, y-13, 89, 26, "white", z=3)
        a.text(left(v)+19, y, f"{v:.2f}%" if name.startswith("Spain") else f"{v:.3f}%", 17, PURPLE, True)
    a.dot(77, 782, PURPLE)
    a.text(93, 782, "Narrow-window union", 18, PURPLE, True)
    a.dot(408, 782, TEAL, 10, "s")
    a.text(425, 782, "Whole grid   ·   100%", 18, TEAL, True)
    def right(v):
        return 1060 + 454*v
    for tick in (0, .25, .5, .75, 1):
        x = right(tick)
        a.line(x, 290, x, 494, MUTED if tick == .5 else GRID, 1, "--" if tick == .5 else "-")
        a.text(x, 516, f"{tick:.2f}", 16, MUTED, False, "center")
    for i, (label, auc, color) in enumerate([("Four columns", .2466, "#71879A"),
                                             ("Time only", .1482, RUST),
                                             ("Intensity only", .7931, TEAL),
                                             ("Local difference", .8548, BLUE)]):
        y = 313+51*i
        a.text(844, y, label, 19)
        a.box(1060, y-12, right(auc)-1060, 24, color, z=3)
        a.text(right(auc)+10, y, f"{auc:.4f}", 17, color, True)
    a.line(844, 553, 1546, 553)
    a.text(844, 588, "C    /    Between-site agreement", 23, NAVY, True)
    a.text(844, 621, "Spearman correlation over 1,056 shared bins", 18, MUTED)
    for x, s, color in [(1300, "Time centroid", RUST), (1466, "Log intensity", TEAL)]:
        a.text(x, 664, s, 17, color, True, "center")
    for i, (label, rt, intensity) in enumerate([("Wenzhou  ×  Tianjin", .068, .715),
                                                 ("Wenzhou  ×  Beijing", -.267, .590),
                                                 ("Tianjin  ×  Beijing", .056, .472)]):
        y = 702+i*40
        a.text(844, y, label, 19)
        for x, v, col in ((1300, rt, RUST), (1466, intensity, TEAL)):
            a.box(x-75, y-17, 150, 34, tint(col, .07+.27*abs(v)))
            a.text(x, y, f"{v:+.3f}", 18, NAVY, True, "center")
    a.footer("Spain uses directory medians. Other TIC values are pilot means. Wenzhou used HILIC. Tianjin and Beijing used reversed-phase LC.")
    a.save("fig2_physics_diagnostics")


def get_data():
    return json.loads((OUT/"aggregate.json").read_text())


def benchmark(data):
    a = Plate(3, "TRANSFER", "Performance changes when the test setting changes",
              "Bars show point estimates. Whiskers show 95% intervals. Models are refit within each study only in the first column.")
    for j, label in enumerate(["Window ML", "Pathway P / gate", "Full scan", "Fusion / A0"]):
        x = [298, 544, 862, 1104][j]
        a.box(x, 202, 21, 20, PALETTE[j])
        a.text(x+31, 212, label, 19, NAVY, True)
    titles = ["Within study", "Held-out study", "Hangzhou", "Spain · POLAR"]
    detail = ["5-fold CV   /   n = 693", "7 studies   /   n = 693", "Plasma   /   n = 101", "Original blind   /   n = 80"]
    for j, group in enumerate(["within", "seven", "hz", "polar"]):
        center = 301+350*j
        a.text(center, 266, titles[j], 22, NAVY, True, "center")
        a.text(center, 295, detail[j], 17, MUTED, False, "center")
        if j:
            a.line(center-175, 253, center-175, 785, GRID, .8)
        for k, metric in enumerate(["auc", "acc"]):
            base = 533+k*263
            height = 184
            if j == 0:
                a.text(55, base-height-27, metric.upper(), 19, NAVY, True)
                for tick in [0, .5, 1]:
                    y = base - height*tick
                    a.text(103, y, f"{tick:.1f}" if not k else f"{tick:.0%}", 16, MUTED, False, "right")
                    a.line(116, y, 1537, y, GRID, 1., "--" if tick == .5 else "-")
            for m, arm in enumerate(("original", "gate", "full", "a0")):
                x = center+(m-1.5)*72
                v = data["fig3"][group][arm]
                point, lo, hi = (v[metric+tail] for tail in ("", "_low", "_high"))
                if not (0 <= lo <= hi <= 1 and 0 <= point <= 1):
                    raise ValueError((group, arm, metric))
                a.box(x-25, base-point*height, 50, point*height, PALETTE[m], z=3)
                top, bot = base-hi*height, base-lo*height
                a.line(x, top, x, bot, NAVY, 1.3, z=4)
                for y in (top, bot):
                    a.line(x-6, y, x+6, y, NAVY, 1.3, z=4)
                a.text(x, top-14, f"{point:.3f}" if not k else f"{point:.2%}", 16, NAVY, True, "center")
    a.footer("Within study uses P, full scan and their fusion without target references. Elsewhere, full scan and Rule A0 use 10 references per draw.")
    a.save("fig3_within_vs_cross_vs_blind")


def matrix(a, x, y, label, counts):
    cells = np.array([[counts["tn"], counts["fp"]], [counts["fn"], counts["tp"]]], int)
    if np.any(cells < 0) or np.any(cells.sum(1) == 0):
        raise ValueError("undefined row")
    a.text(x+152, y, f"{label}   ·   n = {cells.sum()}", 17, NAVY, True, "center")
    ratios = cells/cells.sum(1, keepdims=True)
    for i in range(2):
        a.text(x+94+119*i, y+34, ("Pred −", "Pred +")[i], 16, MUTED, False, "center")
        a.text(x+19, y+87+72*i, ("−", "+")[i], 20, MUTED, True, "center")
        for j in range(2):
            v = ratios[i, j]
            cx, cy = x+94+119*j, y+87+72*i
            light = v >= .64
            ink = "white" if light else NAVY
            color = tint(("#006970" if i == j else "#9D4B09"), .06+.94*v if light else .08+.53*v)
            a.box(cx-58, cy-34.5, 116, 69, color)
            a.text(cx, cy-10, str(cells[i, j]), 23, ink, True, "center")
            a.text(cx, cy+15, f"{v:.1%}", 16, ink, False, "center")


def confusion(data):
    a = Plate(4, "PREDICTIONS", "What changes when the two tracks must agree?",
              "Rows are actual class (− / +), columns are predicted class. Counts and row percentages use the displayed subset.")
    a.line(800, 204, 800, 815)
    a.line(54, 501, 1546, 501)
    for j, (key, title, items) in enumerate([
        ("within", "A   /   Within study   ·   5-fold", [("full", "Full scan"), ("a0", "Fusion")]),
        ("seven", "B   /   Held-out study   ·   roster 0", [("all", "A0 · all"), ("agree50", "A0 · agree, |A0| ≥ 0.50")]),
        ("hz", "C   /   Hangzhou   ·   roster 0", [("agree", "A0 · agree"), ("full", "Full scan · 10")]),
        ("polar", "D   /   Spain   ·   original POLAR blind test", [("all", "A0 · 10"), ("full", "Full scan · 10")]),
    ]):
        x, y = 54+776*(j%2), 214+313*(j//2)
        a.text(x, y, title, 21, NAVY, True)
        for k, (arm, name) in enumerate(items):
            matrix(a, x+25+355*k, y+43, name, data["fig4"][key][arm])
    a.footer("Reference panels are averaged before counting predictions in B–D. Roster 0 is a single training roster. Agreement selects fewer samples.")
    a.save("fig4_confusion_matrices")


def selective(data):
    a = Plate(6, "EVIDENCE QUALITY", "Agreement narrows coverage. Text fidelity is a separate test.",
              "Left: clinical research endpoints on retained cases. Right: response checks against the supplied card, independent of diagnosis.")
    a.text(54, 216, "A   /   Selective prediction", 24, NAVY, True)
    a.text(54, 254, "Five rosters for development studies. One locked model in Spain.", 17, MUTED)
    a.line(857, 209, 857, 805)
    xcols = [331, 474, 617, 760]
    for x, title in zip(xcols, ("Coverage", "ACC", "BA", "AUC")):
        a.text(x, 295, title, 18, MUTED, True, "center")
    for i, (study, place) in enumerate([("seven", "Seven studies"), ("hz", "Hangzhou"), ("polar", "Spain · POLAR")]):
        y = 325+167*i
        a.text(54, y, place, 18, NAVY, True)
        for j, (level, label) in enumerate([("all", "All"), ("agree", "Agree"), ("agree50", "Agree + high")]):
            row = data["fig6"][study][level]
            yy = y+38+43*j
            a.text(71, yy, label, 18)
            for k, field in enumerate(("coverage", "acc", "ba", "auc")):
                x, v = xcols[k], row[field]
                a.box(x-68, yy-19, 136, 38, PALE)
                a.box(x-68, yy-19, v*136, 38, tint(BLUE if k == 0 else TEAL, .21))
                a.text(x, yy, f"{v:.2%}" if k != 3 else f"{v:.3f}", 18, NAVY, True, "center")
    a.text(893, 216, "B   /   Qwen3-8B protocol audit", 24, NAVY, True)
    a.text(893, 254, "Real-card replies passing every check", 18, MUTED)
    for i, (key, label) in enumerate([("zero_shot", "Zero-shot"), ("lora1", "LoRA · 1 epoch"),
                                      ("lora2", "LoRA · 2 epochs"), ("unified_hz", "Release · Hangzhou"),
                                      ("polar", "Release · Spain")]):
        r = data["qwen"][key]["real_card"]
        y = 305+i*48
        color = PURPLE if i < 3 else TEAL
        a.text(893, y, label, 18)
        a.box(1104, y-10, 246, 20, PALE)
        v = r["all_ok"]/r["n"]
        a.box(1104, y-10, 246*v, 20, color)
        a.text(1447, y, f"{v:.2%}", 18, color, True, "right")
        a.text(1546, y, f'{r["all_ok"]}/{r["n"]}', 16, MUTED, False, "right")
    a.line(893, 541, 1546, 541)
    a.text(893, 576, "Spain   /   Five conditions × 80 cards", 21, NAVY, True)
    polar = data["qwen"]["polar"]
    for i, (field, label) in enumerate([("parsed", "Parsed, correct grade and numbers"),
                                       ("any_invented", "Invented pathway or PMID"),
                                       ("all_ok", "All protocol checks passed"),
                                       ("retained", "Accepted by the verifier")]):
        val = sum(r[field] for r in polar.values())
        n = sum(r["n"] for r in polar.values())
        if i == 0 and not all(r["parsed"] == r["tier_ok"] == r["numeric_ok"] == r["n"] for r in polar.values()):
            raise ValueError("protocol count mismatch")
        a.text(896, 618+36*i, label, 18)
        a.text(1543, 618+36*i, f"{val} / {n}", 19, NAVY, True, "right")
    a.box(893, 755, 653, 49, tint(ORANGE, .12), r=5)
    a.text(912, 779, "AUC   /   real card → full swap", 18, RUST, True)
    a.text(1528, 779, f'{polar["real_card"]["auc"]:.3f}  →  {polar["full_swap"]["auc"]:.3f}', 20, RUST, True, "right")
    a.footer("High = both tracks agree and |A0| ≥ 0.50. The first three language runs use 794 cards each. A correct report can repeat a wrong prediction.")
    a.save("fig6_selective_and_qwen_audit")


if __name__ == "__main__":
    audit = get_data()
    architecture()
    physics()
    benchmark(audit)
    confusion(audit)
    selective(audit)
