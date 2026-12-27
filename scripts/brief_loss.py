"""Reproduce Figure 5 from the public aggregate CSV or verify the original logs.

    python -m scripts.brief_loss
    python -m scripts.brief_loss --archive reports/phase0_baseline_20261226

Uses no CUDA, model files, labels, card text or record-level predictions.
"""
import argparse
from collections import defaultdict
import csv
import hashlib
import io
import json
import math
from pathlib import Path

ORDER = ("lung", "pancreas", "kidney", "release")
LABELS = ("Lung held out", "Pancreas + Hangzhou held out", "Kidney held out", "Unified release")
SIZES = (471, 453, 558, 725)
DEST = Path(__file__).resolve().parents[1]/"docs"/"briefing-20261227"
TITLE = "fig5_training_loss_curves"
TABLE = "fig5_training_loss.csv"
PINS = {
    "m4_freeze_v1/activity.jsonl": "f05804a0c21c4581da27ade18489771b00c9317aec55ad4694ac5fb3db71fa23",
    "m2/token10/history.json": "cf47e380496a1d40385a1336b2a97487218cf9819ac2b501791139f3cd720be7",
    "close10/replay_ep001_through003/metrics.csv": "9936406d2c0056e9234c25c799089dd833cfd1ddd11e0c5410c5b855ae1aeca3",
    "close10/selected_ep010/metrics.csv": "fc927af79e10d1f2cd8fb63c042734b83d439ac1cd75969c962b046fc0725d77",
    "close10/selected_ep010/vs_first.csv": "7c4ab32eb427afe87cbe49917b510c1fc4b9c572fb61d9735b76c7429459e196",
}
INK = "#12263A"
GREY = "#4B6378"
TEAL = "#007E83"
BLUE = "#3366B0"
VIOLET = "#8056A6"
PALETTE = (BLUE, VIOLET, "#AE6117", TEAL)
GRID = "#D8E3E9"


def require(ok, explanation):
    if not ok:
        raise ValueError(explanation)


def pinned(root, name):
    data = (root / name).read_bytes()
    require(hashlib.sha256(data).hexdigest() == PINS[name], f"Unexpected aggregate source {name}")
    return data.decode("utf-8-sig")


def schedule(step, total):
    """Check the logged learning rate against llm/lora_fit.py without importing torch."""
    warm = math.ceil(.08 * total)
    if step <= warm:
        return .0003 * step / warm
    return .0003 * (.55 + .45 * math.cos(math.pi * (step-warm) / (total-warm)))


def qwen(records, sizes=SIZES):
    """Emit ordered optimizer-step NLLs and completion-token weighted epoch means."""
    starts, ends = {}, {}
    logs = defaultdict(list)
    for r in records:
        event = r["event"]
        if event not in ("lora_start", "lora_step", "lora_merged"):
            continue
        i = r["fold"]
        require(1 <= i <= len(sizes), "Unknown training run")
        if event == "lora_start":
            require(i not in starts and r["resume_step"] == 0 and r["examples"] == sizes[i-1]
                    and r["microbatch"] == 4 and r["accumulation"] == 2
                    and r["peak_lr"] == .0003, "Unexpected LoRA setup")
            starts[i] = r
        else:
            require(i in starts and i not in ends, "Invalid event order")
            if event == "lora_step":
                logs[i].append(r)
            else:
                ends[i] = r
    output = {}
    for i, size in enumerate(sizes, 1):
        n = math.ceil(size/8)
        steps = logs[i]
        require(i in starts and i in ends and len(steps) == 2*n == starts[i]["steps"]
                == ends[i]["steps"], "Incomplete training run")
        for j, r in enumerate(steps, 1):
            require((r["epoch"], r["step"], r["steps"]) == (1+(j-1)//n, j, 2*n),
                    "Missing, duplicated or misplaced optimizer step")
            require(type(r["completion_tokens"]) is int and r["completion_tokens"] > 0
                    and math.isfinite(r["loss"]) and r["loss"] > 0, "Invalid token loss")
            require(math.isclose(schedule(j, 2*n), r["lr"], rel_tol=1e-12), "Learning rate drift")

        def weighted(rows):
            count = sum(s["completion_tokens"] for s in rows)
            return math.fsum(s["loss"] * s["completion_tokens"] for s in rows) / count, count

        avg, total = weighted(steps)
        first, n1 = weighted(steps[:n])
        second, n2 = weighted(steps[n:])
        require(n1 == n2 and total == ends[i]["completion_tokens"] and
                math.isclose(avg, ends[i]["mean_nll"], rel_tol=1e-12), "LoRA denominator drift")
        output[ORDER[i-1] + "_step_nll"] = [r["loss"] for r in steps]
        output[ORDER[i-1] + "_epoch_nll"] = [first, second]
    return output


def narrow(history):
    """Use only completed epochs. Never interpolate a missing epoch."""
    require([r["epoch"] for r in history] == list(range(1, 11)), "Ten complete epochs required")
    for row in history:
        for name, size in (("train", 47436), ("val", 14336)):
            part = row[name]
            terms = [part[k] for k in ("deviation", "invariance", "physiology")]
            require(part["n"] == size and all(math.isfinite(t) and t >= 0 for t in terms),
                    "Invalid FM history")
            recomposed = terms[0] + .15*terms[1] + .06*terms[2]
            require(math.isclose(recomposed, part["total"], rel_tol=1e-6), "Unmatched loss definition")
    return {name: [row[split][term] for row in history] for name, split, term in (
        ("fm_train", "train", "total"), ("fm_validation", "val", "total"),
        ("fm_reconstruction", "val", "deviation"))}


def endpoint(text, epoch, left, right=""):
    """One seven-study weighted point estimate and the sealed paired 95% interval."""
    found = []
    for row in csv.DictReader(io.StringIO(text)):
        if (row["face"], row["group"], row["n"], row["reference"], row["left"],
            row["right"], row["evaluation_epoch"]) == ("lodo", "seven", "693", "single",
                                                       left, right, str(epoch)):
            found.append([float(row[s]) for s in ("auc", "auc_low", "auc_high")])
    require(len(found) == 1, "Expected one pooled endpoint")
    return found[0]


def collect(root):
    steps, history, one, ten, paired = (pinned(root, k) for k in PINS)
    data = qwen(map(json.loads, steps.splitlines()))
    data.update(narrow(json.loads(history)))
    data["epoch_1_auc"] = endpoint(one, 1, "m2")
    data["epoch_10_auc"] = endpoint(ten, 10, "m2")
    data["window_ml_auc"] = endpoint(ten, 10, "original")
    require(data["window_ml_auc"] == endpoint(one, 1, "original"), "Comparator changed")
    data["change_auc"] = endpoint(paired, 10, "m2", "first/m2")
    return data


def schema():
    lengths = {k + "_step_nll": 2*math.ceil(n/8) for k, n in zip(ORDER, SIZES)}
    lengths.update({k + "_epoch_nll": 2 for k in ORDER})
    lengths.update({k: 10 for k in ("fm_train", "fm_validation", "fm_reconstruction")})
    lengths.update({k: 3 for k in ("epoch_1_auc", "epoch_10_auc", "window_ml_auc", "change_auc")})
    return lengths


def labels(name, n):
    if name.endswith("_auc"):
        return ["estimate", "lower_95", "upper_95"]
    return [str(i) for i in range(1, n+1)]


def validate(data):
    require({name: len(series) for name, series in data.items()} == schema(), "Unexpected series")
    for name, series in data.items():
        require(all(map(math.isfinite, series)), "Nonfinite series")
        if name.endswith("_auc"):
            point, low, high = series
            require((-1 if name == "change_auc" else 0) <= low <= point <= high <= 1,
                    "Bad AUC interval")
        else:
            require(min(series) > 0, "Invalid loss")
    require(math.isclose(data["epoch_10_auc"][0] - data["epoch_1_auc"][0],
                         data["change_auc"][0], abs_tol=1e-12), "Incorrect paired contrast")


def save_table(dest, data):
    validate(data)
    with dest.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("aggregate", "step_epoch_or_statistic", "value"))
        for name, n in schema().items():
            for index, value in zip(labels(name, n), data[name]):
                writer.writerow((name, index, value))


def load_table(path):
    data = defaultdict(list)
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        require(next(reader, None) == ["aggregate", "step_epoch_or_statistic", "value"], "Header")
        expected = {k: labels(k, n) for k, n in schema().items()}
        for name, index, value in reader:
            require(name in expected and len(data[name]) < len(expected[name]) and
                    index == expected[name][len(data[name])], "Unexpected step or metric")
            data[name].append(float(value))
    validate(data)
    return dict(data)


def draw(folder, data):
    import matplotlib as mpl
    mpl.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    validate(data)
    mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "text.color": INK,
                         "xtick.color": GREY, "ytick.color": GREY, "axes.edgecolor": GRID,
                         "path.simplify": False, "svg.hashsalt": "brief-training-05",
                         "svg.fonttype": "path", "axes.unicode_minus": True})
    fig = plt.figure(figsize=(16, 9), facecolor="white")
    labels_drawn = []

    def text(x, y, value, size, color=INK, bold=False, right=False):
        labels_drawn.append(fig.text(x, y, value, fontsize=size, va="center", color=color,
                                     ha="right" if right else "left", weight="bold" if bold else "normal"))

    def rule(x1, y1, x2, y2, color=GRID, lw=1):
        fig.add_artist(Line2D((x1, x2), (y1, y2), transform=fig.transFigure,
                              color=color, linewidth=lw, solid_capstyle="round"))

    def axes(x, y, w, h):
        ax = fig.add_axes([x, y, w, h])
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(axis="both", which="both", length=0, labelsize=10, pad=5)
        return ax

    text(54/1600, 859/900, "FIG. 05   /   TRAINING", 17*.72, TEAL, True)
    text(1546/1600, 859/900, "MASSLINKER     /     2026.12", 15*.72, GREY, True, True)
    text(52/1600, 804/900, "Language fitting and cross-study transfer", 39*.72, INK, True)
    text(54/1600, 756/900, "The reporting model learned the answer format. Lower pretraining loss on narrow windows brought little change in AUC.", 20*.72, GREY)
    rule(54/1600, 724/900, 1546/1600, 724/900)
    rule(.506, .776, .506, .101)
    for x, letter, title, detail in (
        (.034, "A", "Qwen3-8B LoRA", "Completion-token NLL on a log scale   /   All 554 updates"),
        (.533, "B", "Narrow-window FM", "Pretraining loss   /   Ten completed epochs"),
    ):
        text(x, .758, letter, 17, TEAL, True)
        text(x+.027, .758, title, 17, INK, True)
        text(x, .721, detail, 12, GREY)

    for i, key in enumerate(ORDER):
        nll = data[key + "_step_nll"]
        m1, m2 = data[key + "_epoch_nll"]
        n = len(nll)
        warm = math.ceil(.08*n)
        y = .679 - .147*i
        text(.04, y, LABELS[i], 12, PALETTE[i], True)
        text(.478, y, f"Epoch means   {m1:.6f}  →  {m2:.6f}", 10.8, INK, False, True)
        ax = axes(.081, y-.110, .397, .089)
        ax.set_yscale("log")
        ax.set_ylim(4.3e-6, .17)
        ax.set_yticks([1e-5, .001, .1], ["10⁻⁵", "10⁻³", "10⁻¹"])
        ax.set_xlim(0, 189)
        ax.set_xticks([0, 30, 60, 90, 120, 150, 180])
        ax.tick_params(labelbottom=i == 3)
        ax.axvspan(.5, warm+.5, color="#FFEAD0", lw=0, zorder=0)
        ax.axvspan(warm+.5, n+.5, color="#F2F7FA", lw=0, zorder=0)
        ax.axvline(n/2+.5, ls=(0, (3, 2)), lw=1.1, color=GREY)
        ax.grid(axis="y", lw=.65, color=GRID)
        ax.plot(range(1, n+1), nll, color=PALETTE[i], lw=1.45)
        ax.scatter([n], [nll[-1]], s=24, color=PALETTE[i], zorder=3)
        if i == 3:
            ax.set_xlabel("Optimizer step", fontsize=11, color=GREY, labelpad=4)

    for x, color, name in ((.536, BLUE, "Train total"), (.660, TEAL, "Validation total"),
                           (.813, "#AE6117", "Val. reconstruction")):
        rule(x, .688, x+.016, .688, color, 2.6)
        text(x+.022, .688, name, 10.8, INK)
    ax = axes(.567, .438, .39, .212)
    ax.set_xlim(.8, 10.2)
    ax.set_ylim(.755, 1.32)
    ax.set_xticks(range(1, 11))
    ax.set_yticks([.8, .9, 1., 1.1, 1.2, 1.3])
    ax.grid(axis="y", color=GRID, lw=.7)
    for name, color, marker in (("fm_train", BLUE, "o"), ("fm_validation", TEAL, "s"),
                                ("fm_reconstruction", "#AE6117", "D")):
        ax.plot(range(1, 11), data[name], marker=marker, color=color, linewidth=2.1,
                markersize=5, markeredgecolor="white", markeredgewidth=.7)
    ax.set_xlabel("Pretraining epoch", fontsize=11, color=GREY, labelpad=4)
    val = data["fm_validation"]
    ax.text(.989, .874, f"Validation loss   −{(1-val[-1]/val[0])*100:.2f}%", transform=ax.transAxes,
            ha="right", va="center", fontsize=12, weight="bold", color=TEAL)

    rule(.533, .355, .96, .355)
    text(.533, .314, "Frozen FM  /  Seven-study LODO", 14, INK, True)
    text(.959, .314, "AUC   ·   95% CI", 11, GREY, False, True)
    ax = axes(.626, .132, .267, .147)
    ax.set_xlim(.47, .59)
    ax.set_ylim(-.5, 2.5)
    ticks = [.48, .50, .52, .54, .56, .58]
    ax.set_xticks(ticks, [f"{t:.2f}" for t in ticks])
    ax.set_yticks([])
    ax.grid(axis="x", color=GRID, lw=.7)
    ax.axvline(.5, ls=(0, (3, 2)), lw=1.1, color=GREY)
    for j, (name, title, color) in enumerate((
            ("epoch_1_auc", "Epoch 1", BLUE), ("epoch_10_auc", "Epoch 10", TEAL),
            ("window_ml_auc", "Window ML", GREY))):
        auc, lo, hi = data[name]
        ypos = .132+.147*(2.5-j)/3
        text(.533, ypos, title, 11.5, color, True)
        text(.957, ypos, f"{auc:.4f}", 11.5, color, True, True)
        ax.errorbar(auc, 2-j, xerr=[[auc-lo], [hi-auc]], fmt="o", color=color, capsize=4.5,
                    elinewidth=2, capthick=1.6, markersize=8, markeredgecolor=color)

    rule(54/1600, 65/900, 1546/1600, 65/900)
    text(54/1600, 35/900, "Warm-up in sand, cosine decay in blue. Dashes mark epoch 2.", 16*.72, GREY)
    delta, low, high = data["change_auc"]
    text(.533, 35/900, f"Epoch 10 − 1     ΔAUC  {delta:+.4f}    [ {low:+.4f}, {high:+.4f} ]".replace("-", "−"),
         11.3, INK, True)

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    extents = [t.get_window_extent(renderer) for t in labels_drawn]
    require(all(fig.bbox.contains(e.x0, e.y0) and fig.bbox.contains(e.x1, e.y1)
                for e in extents), "Clipped annotation")
    require(not any(a.overlaps(b) for i, a in enumerate(extents) for b in extents[:i]),
            "Overlapping annotations")
    fig.savefig(folder/(TITLE+".svg"), metadata={"Date": None})
    fig.savefig(folder/(TITLE+".png"), dpi=300, pil_kwargs={"optimize": True})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Root of the locked private aggregate logs")
    parser.add_argument("--out", type=Path, default=DEST)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    table = args.out/TABLE
    if args.archive:
        data = collect(args.archive)
        if table.exists():
            require(load_table(table) == data, "Public aggregates do not match source logs")
        else:
            save_table(table, data)
    elif not table.exists():
        table = DEST/TABLE
    draw(args.out, load_table(table))


if __name__ == "__main__":
    main()
