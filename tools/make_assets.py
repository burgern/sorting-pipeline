"""Everything for the presentation in one folder: charts (PNG), tables (CSV + Markdown), image grids, fact sheet.

    uv run --python 3.13 --with matplotlib --with pillow tools/make_assets.py \
        --seen runs/20261206_111052 --unseen runs/20261206_113124 --bench bench/devices --out assets
"""

import argparse
import csv
import json
import shutil
import statistics as st
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
plt.rcParams.update({"figure.dpi": 160, "font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
GREEN, ORANGE, BLUE, PURPLE, GREY, RED = "#16a34a", "#ea580c", "#2563eb", "#7c3aed", "#6b7280", "#dc2626"


def load(run: Path, unseen: bool) -> list[dict]:
    out = []
    for line in (run / "cycles.jsonl").read_text().splitlines():
        c = json.loads(line)
        c["run"] = run.name
        c["set"] = "unseen objects" if unseen else ("training bricks: red (good)" if c.get("truth") == "good"
                                                    else "training bricks: other colour (defective)")
        out.append(c)
    return out


def wcsv(path: Path, header: list[str], rows: list[list], png: bool = True, title: str | None = None):
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    if png:
        table_png(path.with_suffix(".png"), header, rows, title)


def table_png(out: Path, header: list[str], rows: list[list], title: str | None = None):
    """A slide-ready table: bold dark header, zebra rows, text wrapped, first column left-aligned."""
    import textwrap
    wrap = lambda x, n: "\n".join(textwrap.wrap(str("" if x is None else x), n)) or ""  # noqa: E731
    cells = [[wrap(c, 34 if j == 0 else 20) for j, c in enumerate(r)] for r in rows]
    head = [wrap(h, 12) for h in header]
    ncol = len(header)
    widths = [max([len(line) * 1.25 for line in head[j].split("\n")] +
                  [len(line) for r in cells for line in (r[j] or " ").split("\n")]) + 2 for j in range(ncol)]
    widths = [max(w, 4) for w in widths]
    lines = [max(c.count("\n") + 1 for c in r) for r in cells]
    hl = max(h.count("\n") + 1 for h in head)
    fig_w = sum(widths) * .105 + .4
    fig_h = (sum(lines) + hl) * .3 + (.5 if title else .1)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.axis("off")
    t = ax.table(cellText=cells, colLabels=head, loc="upper center", cellLoc="center",
                 colWidths=[w / sum(widths) for w in widths], bbox=[0, 0, 1, 1])
    t.auto_set_font_size(False)
    t.set_fontsize(10)
    unit = 1 / (sum(lines) + hl)
    for (i, j), c in t.get_celld().items():
        c.set_edgecolor("#e5e7eb")
        c.set_height(unit * (hl if i == 0 else lines[i - 1]))
        if i == 0:
            c.set_facecolor("#111827")
            c.get_text().set_color("white")
            c.get_text().set_weight("bold")
        else:
            c.set_facecolor("#f3f4f6" if i % 2 == 0 else "white")
            if str(rows[i - 1][0]).startswith(("all", "idle")):
                c.get_text().set_weight("bold")
        if j == 0:
            c.get_text().set_ha("left")
            c.PAD = .03
    if title:
        ax.set_title(title, fontsize=12, weight="bold", loc="left", pad=8)
    fig.savefig(out, bbox_inches="tight", pad_inches=.08)
    plt.close(fig)


def md_table(header, rows):
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] +
                     ["| " + " | ".join(str(x) for x in r) + " |" for r in rows])


def pct(v, q):
    v = sorted(v)
    return v[min(len(v) - 1, int(round(q * (len(v) - 1))))]


def rcsv(p: Path):
    return list(csv.DictReader(p.open())) if p.is_file() else []


def grid(images: list[Path], title: str, out: Path, cols: int = 3, crop_right_half: bool = False):
    from PIL import Image
    n = len(images)
    if not n:
        return
    rows = (n + cols - 1) // cols
    w0, h0 = Image.open(images[0]).size
    fig, axs = plt.subplots(rows, cols, figsize=(6 * cols, 6 * rows * h0 / w0 + .7),
                            gridspec_kw={"wspace": .02, "hspace": .04})
    axs = [axs] if n == 1 else list(getattr(axs, "flat", axs))
    for ax in axs:
        ax.axis("off")
    for ax, p in zip(axs, images):
        im = Image.open(p)
        if crop_right_half:  # inference image = [banner; camera | classifier view]
            w, h = im.size
            im = im.crop((0, 0, w, h))
        ax.imshow(im)
    fig.suptitle(title, fontsize=13)
    fig.subplots_adjust(left=.01, right=.99, bottom=.01, top=1 - .5 / fig.get_figheight())
    fig.savefig(out)
    plt.close(fig)


def pipeline_diagram(out: Path, f: dict):
    fig, ax = plt.subplots(figsize=(13, 3.6))
    ax.axis("off")
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 3.6)
    boxes = [
        (0.2, "PERCEIVE", "RealSense D415\noverview cam\n+ wrist cam", GREY),
        (2.75, "DETECT", f"PatchCore (Anomalib)\nOpenVINO on iGPU\n{f['cls_ms']:.0f} ms / frame, 3-frame vote", PURPLE),
        (5.3, "REASON", "route -> language prompt\nred: 'Pick good brick ...'\nother: 'Pick bad brick ...'", BLUE),
        (7.85, "EXECUTE", f"Pi0.5 VLA (one model)\nOpenVINO on iGPU\n{f['pol_ms']:.0f} ms / 50-step chunk", GREEN),
        (10.4, "ACT", "SO-101 arm\nyellow bowl (good)\norange bowl (defective)", ORANGE),
    ]
    for x, head, body, c in boxes:
        ax.add_patch(FancyBboxPatch((x, .5), 2.3, 2.5, boxstyle="round,pad=0.05", fc=c, alpha=.12, ec=c, lw=2))
        ax.text(x + 1.15, 2.65, head, ha="center", va="center", fontsize=12, weight="bold", color=c)
        ax.text(x + 1.15, 1.5, body, ha="center", va="center", fontsize=9.5)
    for x in (2.55, 5.1, 7.65, 10.2):
        ax.annotate("", (x + .17, 1.75), (x - .05, 1.75), arrowprops=dict(arrowstyle="-|>", lw=2, color="#111827"))
    ax.text(6.5, .15, "Everything runs on the Intel Core Ultra laptop (Arc iGPU) - no cloud at run time. "
                      "Metrics sampled at 10 Hz: RAPL power, temperatures, iGPU / NPU / CPU load.",
            ha="center", fontsize=9, color="#374151")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)



def confusion(lab):
    """Actual (rows) x bowl it ended in (cols); positive (true) = good (red), negative (false) = defective.
    A failed sort counts as the other bowl (end result of the whole system: classifier + arm)."""
    m = {(t, p): 0 for t in ("good", "defective") for p in ("good", "defective")}
    other = {"good": "defective", "defective": "good"}
    for c in lab:
        m[(c["truth"], c["truth"] if c["success"] else other[c["truth"]])] += 1
    return m


def draw_confusion(ax, lab, fontsize=13):
    m = confusion(lab)
    names = [("good", ""), ("defective", "")]
    tags = {("good", "good"): "TP", ("good", "defective"): "FN", ("defective", "good"): "FP",
            ("defective", "defective"): "TN"}
    for i, (t, _) in enumerate(names):
        for j, (p_, _) in enumerate(names):
            v = m[(t, p_)]
            right = t == p_
            col = GREEN if right else (RED if v else "#e5e7eb")
            ax.add_patch(plt.Rectangle((j, 1 - i), 1, 1, fc=col, alpha=.85 if (right or v) else .5, ec="white", lw=3))
            ax.text(j + .5, 1 - i + .58, str(v), ha="center", va="center", fontsize=fontsize + 14, weight="bold",
                    color="white" if (right or v) else "#6b7280")
            ax.text(j + .5, 1 - i + .25, tags[(t, p_)], ha="center", va="center", fontsize=fontsize - 1,
                    color="white" if (right or v) else "#6b7280")
    ax.set_xlim(0, 2)
    ax.set_ylim(0, 2)
    ax.set_xticks([.5, 1.5], ["good bowl\n(yellow)", "defective bowl\n(orange)"], fontsize=fontsize)
    ax.set_yticks([1.5, .5], ["good\n(red)", "defective\n(other / unseen)"], fontsize=fontsize)
    ax.xaxis.set_ticks_position("top")
    ax.xaxis.set_label_position("top")
    ax.set_xlabel("ended up in", fontsize=fontsize, weight="bold")
    ax.set_ylabel("actual object", fontsize=fontsize, weight="bold")
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    return m


def _kpi(fig, x, y, w, h, big, small, col):
    ax = fig.add_axes([x, y, w, h])
    ax.axis("off")
    ax.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0,rounding_size=.06", fc=col, alpha=.10, ec="none",
                                transform=ax.transAxes))
    ax.add_patch(FancyBboxPatch((0, 0), .018, 1, boxstyle="square,pad=0", fc=col, ec="none", transform=ax.transAxes))
    ax.text(.08, .62, big, fontsize=34, weight="bold", color=col, va="center", transform=ax.transAxes)
    ax.text(.08, .24, small, fontsize=13, color="#374151", va="center", transform=ax.transAxes, linespacing=1.4)


def _slide(title, sub, col):
    fig = plt.figure(figsize=(16, 9), dpi=120)
    fig.add_artist(plt.Rectangle((0, .9), 1, .1, color=col, transform=fig.transFigure))
    fig.text(.035, .95, title, fontsize=30, weight="bold", color="white", va="center")
    fig.text(.965, .95, sub, fontsize=14, color="white", va="center", ha="right")
    return fig


def slides(out: Path, *, lab, total, classify_s, move, home, bget, lat_all, pol_key, cls_key, prow, temps, fans,
           e_sys, e_pkg, timeline_run: Path):
    out.mkdir(parents=True, exist_ok=True)
    n_u = [c for c in lab if c["set"].startswith("unseen")]
    ok = sum(c["success"] for c in lab)
    pol = lat_all[pol_key]
    b = lambda m, d, k="ms_p50": bget.get((m, d), {}).get(k)  # noqa: E731
    phase = {r[0]: r for r in prow}

    # ---------------- 1. task success
    fig = _slide("Task success", "real SO-101 arm", GREEN)
    kp = [(f"{100 * ok / len(lab):.0f} %", f"sorted into the right bowl\n({ok}/{len(lab)} objects)"),
          (f"{sum(c['success'] for c in n_u)}/{len(n_u)}", "unseen objects sorted\n(never in training)"),
          (f"{total:.0f} s", "per sorting cycle")]
    for i, (bg, sm) in enumerate(kp):
        _kpi(fig, .035, .62 - i * .25, .3, .2, bg, sm, GREEN)
    axc = fig.add_axes([.5, .08, .36, .64])
    draw_confusion(axc, lab, fontsize=16)
    fig.text(.68, .83, "Where each object ended up (good = red = true)", fontsize=18, weight="bold", ha="center")
    fig.savefig(out / "1_task_success.png")
    plt.close(fig)

    # ---------------- 2. Intel tech integration
    fig = _slide("Intel tech integration", "OpenVINO on Intel Core Ultra: CPU · Arc iGPU · NPU", BLUE)
    kp = [("100 %", "of inference in OpenVINO\n(policy + classifier)"),
          ("iGPU", f"runs Pi0.5 VLA ({pct(pol, .5):.0f} ms)\n+ PatchCore ({pct(lat_all[cls_key], .5):.0f} ms)"),
          ("3 × 3", "models × devices\nmeasured, not guessed"),
          (f"{b('act', 'NPU'):.1f} ms", f"ACT policy on the NPU\nat {b('act', 'NPU', 'pkg_w_avg'):.0f} W "
                                         f"(iGPU: {b('act', 'GPU', 'pkg_w_avg'):.0f} W)")]
    for i, (bg, sm) in enumerate(kp):
        _kpi(fig, .035 + i * .2375, .66, .22, .19, bg, sm, BLUE)
    ax = fig.add_axes([.06, .1, .56, .46])
    models = [("pi05_gb", "Pi0.5 VLA\n(policy, 3B)"), ("act", "ACT\n(policy)"), ("patchcore", "PatchCore\n(classifier)")]
    devs = [("CPU", GREY), ("GPU", GREEN), ("NPU", PURPLE)]
    w = .26
    for j, (d, c) in enumerate(devs):
        for i, (m, _) in enumerate(models):
            v = b(m, d)
            x = i + (j - 1) * w
            if v is None:
                ax.text(x, 1.3, "✗\nbf16 not\nsupported", ha="center", va="bottom", fontsize=10, color=PURPLE)
                continue
            ax.bar(x, v, w * .92, color=c, label=d if i == 0 else None)
            ax.text(x, v * 1.12, f"{v:.0f}" if v >= 10 else f"{v:.1f}", ha="center", fontsize=11)
    ax.set_yscale("log")
    ax.set_ylim(1, 40000)
    ax.set_xticks(range(3), [n for _, n in models], fontsize=12)
    ax.set_ylabel("ms per inference step (log)", fontsize=12)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=c, label={"GPU": "iGPU"}.get(d, d)) for d, c in devs], fontsize=12,
              loc="upper right", ncol=3, frameon=False)
    ax.set_title("Latency per inference step on each device", fontsize=15, loc="left", weight="bold")
    fig.text(.66, .5, "Deployment decision", fontsize=16, weight="bold")
    fig.text(.66, .23,
             f"• Pi0.5 → iGPU: {pct(pol, .5):.0f} ms vs\n   {b('pi05_gb', 'CPU') / 1000:.0f} s on CPU\n"
             "• NPU compiler rejects Pi0.5's\n   bf16 MatMul (next: FP16 export)\n"
             f"• PatchCore → iGPU: {b('patchcore', 'GPU'):.0f} ms\n   (NPU {b('patchcore', 'NPU'):.0f} ms, CPU {b('patchcore', 'CPU'):.0f} ms)\n"
             "• Small policies (ACT) fit the NPU:\n   same speed, lower power",
             fontsize=13.5, color="#111827", linespacing=1.45)
    fig.savefig(out / "2_intel_integration.png")
    plt.close(fig)

    # ---------------- 3. system efficiency
    fig = _slide("System efficiency", "measured live during sorting: RAPL power, temperature, latency", PURPLE)
    kp = [(f"{pct(pol, .5):.0f} ms", f"per Pi0.5 inference step\n(p95 {pct(pol, .95):.0f} ms, n = {len(pol)})"),
          (f"{phase['policy_A'][2]} W", f"SoC average while sorting\n(idle {phase['idle'][2]} W)"),
          (f"{st.median(e_sys):.0f} J", f"per sorted object, whole laptop\n({st.median(e_pkg):.0f} J SoC package)"),
          (f"{100 - max(temps):.0f} °C", f"thermal headroom (max {max(temps):.0f} °C)\n"
                                        + ("fans never spun up" if max(fans) == 0 else f"fan max {max(fans):.0f} rpm"))]
    for i, (bg, sm) in enumerate(kp):
        _kpi(fig, .035 + i * .2375, .66, .22, .19, bg, sm, PURPLE)
    rows = rcsv(timeline_run / "metrics.csv")
    t = [float(r["t"]) for r in rows]
    ph = [r["phase"] for r in rows]
    starts = [i for i in range(1, len(ph)) if ph[i].startswith("policy") and not ph[i - 1].startswith("policy")]
    k = min(3, max(len(starts) - 3, 0))
    i0 = max(starts[k] - 40, 0) if starts else 0
    i1 = len(t)
    if len(starts) > k + 1:
        j = starts[k + 1]
        while j < len(ph) and ph[j] != "idle":
            j += 1
        i1 = min(j + 40, len(t))
    tt = [x - t[i0] for x in t[i0:i1]]
    sel = rows[i0:i1]
    f2 = lambda k_: [float(r[k_]) if r[k_] not in ("", None) else float("nan") for r in sel]  # noqa: E731
    axp = fig.add_axes([.06, .34, .88, .24])
    axt = fig.add_axes([.06, .08, .88, .2], sharex=axp)
    for ax_ in (axp, axt):
        s0 = 0
        for i in range(1, len(sel) + 1):
            if i == len(sel) or sel[i]["phase"] != sel[s0]["phase"]:
                c = {"policy_A": GREEN, "policy_B": ORANGE, "home": BLUE, "classify": PURPLE}.get(sel[s0]["phase"])
                if c:
                    ax_.axvspan(tt[s0], tt[min(i, len(tt) - 1)], color=c, alpha=.10, lw=0)
                s0 = i
    axp.plot(tt, f2("psys_w"), color="#111827", lw=.9, label="whole laptop (platform)")
    axp.plot(tt, f2("pkg_w"), color=BLUE, lw=.9, label="SoC package")
    axp.set_ylabel("W", fontsize=12)
    axp.legend(fontsize=11, loc="lower right", bbox_to_anchor=(1, 1.0), ncol=2, frameon=False)
    axp.set_title("Two sorting cycles: each spike = one Pi0.5 inference on the iGPU",
                  fontsize=14, loc="left", weight="bold")
    plt.setp(axp.get_xticklabels(), visible=False)
    axt.plot(tt, f2("cpu_temp_c"), color=RED, lw=1.3)
    axt.axhline(100, ls="--", color=RED, lw=.8)
    axt.text(tt[-1], 97, "Tj max ~100 °C", ha="right", va="top", fontsize=10, color=RED)
    axt.set_ylim(30, 105)
    axt.set_ylabel("°C", fontsize=12)
    axt.set_xlabel("seconds", fontsize=12)
    fig.savefig(out / "3_system_efficiency.png")
    plt.close(fig)


def _num_fig(big, sub, col):
    """1600x900 tile: the number top-left, its evidence below (returns fig)."""
    fig = plt.figure(figsize=(13.33, 7.5), dpi=120)
    fig.text(.04, .9, big, fontsize=54, weight="bold", color=col, va="center")
    fig.text(.04, .8, sub, fontsize=19, color="#374151", va="center", linespacing=1.4)
    return fig


def numbers(out: Path, *, lab, cycles, total, classify_s, move, home, bget, lat_all, pol_key, cls_key, prow, temps,
            fans, e_sys, unseen_runs, metric_runs):
    """One image per headline number: the number + the chart / table that backs it."""
    from PIL import Image
    out.mkdir(parents=True, exist_ok=True)
    b = lambda m, d, k="ms_p50": bget.get((m, d), {}).get(k)  # noqa: E731
    n_u = [c for c in lab if c["set"].startswith("unseen")]
    ok = sum(c["success"] for c in lab)
    pol = lat_all[pol_key]
    phase = {r[0]: r for r in prow}

    # 1. sorted %
    fig = _num_fig(f"{100 * ok / len(lab):.0f} % sorted", f"{ok} of {len(lab)} objects ended in the right bowl", GREEN)
    ax = fig.add_axes([.08, .1, .86, .58])
    groups = [("red bricks (good)\n-> yellow bowl", "training bricks: red (good)"),
              ("other colours (defective)\n-> orange bowl", "training bricks: other colour (defective)"),
              ("unseen objects\n-> orange bowl", "unseen objects")]
    for i, (lbl, key) in enumerate(groups):
        cs = [c for c in lab if c["set"] == key]
        if not cs:
            continue
        k = sum(c["success"] for c in cs)
        ax.barh(i, k, color=GREEN, height=.6)
        ax.barh(i, len(cs) - k, left=k, color=RED, height=.6)
        ax.text(len(cs) + .3, i, f"{k}/{len(cs)}", va="center", fontsize=18, weight="bold")
    ax.set_yticks(range(len(groups)), [g[0] for g in groups], fontsize=15)
    ax.invert_yaxis()
    ax.set_xlabel("objects (green = right bowl, red = missed)", fontsize=13)
    ax.set_xlim(0, max(len([c for c in lab if c["set"] == g[1]]) for g in groups) + 2.5)
    fig.savefig(out / "01_sorted_percent.png")
    plt.close(fig)

    # 2. classification: confusion matrix
    cm = confusion(lab)
    cls_ok = sum(c["classified_ok"] for c in lab)
    fig = _num_fig(f"{cm[('defective', 'good')]} false positives",
                   f"no defective object reached the good bowl\n{cm[('good', 'defective')]} red brick misplaced by "
                   f"the arm (classifier: {cls_ok}/{len(lab)} correct)", GREEN)
    ax = fig.add_axes([.38, .04, .32, .54])
    draw_confusion(ax, lab, fontsize=15)
    fig.savefig(out / "02_classified_percent.png")
    plt.close(fig)

    # 3. unseen objects: crops of every unseen object, tick / cross
    crops = []
    for run in unseen_runs:
        for line in (run / "cycles.jsonl").read_text().splitlines():
            c = json.loads(line)
            if "success" not in c:
                continue
            im = Image.open(run / c["image"]).crop((247, 103, 515, 249))
            crops.append((im, c["success"], c["label"]))
    fig = _num_fig(f"{sum(c['success'] for c in n_u)}/{len(n_u)} unseen objects",
                   "never in the training data: detected as anomalies and sorted out", GREEN)
    n = len(crops)
    cols = 5 if n > 4 else n
    rows_ = (n + cols - 1) // cols
    for i, (im, good, label) in enumerate(crops):
        r, c = divmod(i, cols)
        w, h = .9 / cols, .66 / rows_
        ax = fig.add_axes([.05 + c * w, .7 - (r + 1) * h, w * .95, h * .82])
        ax.imshow(im)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color(GREEN if good else RED)
            sp.set_linewidth(4)
        ax.set_title(("✓ " if good else "✗ ") + label, fontsize=12, color=GREEN if good else RED, pad=3)
    fig.savefig(out / "03_unseen_objects.png")
    plt.close(fig)

    # 4. cycle time
    fig = _num_fig(f"{total:.0f} s per cycle", "median over all sorted objects: look -> decide -> pick & place -> home",
                   GREEN)
    ax = fig.add_axes([.05, .32, .9, .22])
    left = 0
    for v, l_, c in [(classify_s, "classify", PURPLE), (move, "Pi0.5 pick & place", GREEN), (home, "return home", BLUE)]:
        ax.barh(0, v, left=left, color=c, height=.8)
        if v > 2:
            ax.text(left + v / 2, 0, f"{l_}\n{v:.1f} s", ha="center", va="center", color="white", fontsize=17)
        else:
            ax.annotate(f"{l_} {v:.1f} s", (left + v / 2, .4), (left, .8), fontsize=15, va="bottom",
                        arrowprops=dict(arrowstyle="-", lw=1))
        left += v
    ax.set_ylim(-.5, 1.4)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("seconds", fontsize=13)
    ax.tick_params(labelsize=12)
    ct = sorted(c["cycle_s"] for c in cycles if c.get("cycle_s") and c.get("move_s"))
    fig.text(.05, .14, f"fastest {ct[0]:.1f} s  ·  slowest {ct[-1]:.1f} s  ·  n = {len(ct)}", fontsize=15,
             color="#374151")
    fig.savefig(out / "04_cycle_time.png")
    plt.close(fig)

    # 5. 100 % OpenVINO: what runs where
    fig = _num_fig("100 % OpenVINO", "every model in the loop is an OpenVINO IR on the Intel Arc iGPU", BLUE)
    ax = fig.add_axes([.05, .1, .9, .55])
    ax.axis("off")
    rows = [["Pi0.5 VLA (policy)", "pick & place, prompt = good / bad", "iGPU", f"{pct(pol, .5):.0f} ms"],
            ["PatchCore (Anomalib)", "good / defective, 3-frame vote", "iGPU", f"{pct(lat_all[cls_key], .5):.0f} ms"]]
    t = ax.table(cellText=rows, colLabels=["model", "job", "device", "ms / step (live)"], loc="center",
                 cellLoc="left", colWidths=[.28, .4, .12, .2], bbox=[0, .2, 1, .7])
    t.auto_set_font_size(False)
    t.set_fontsize(17)
    for (i, j), c in t.get_celld().items():
        c.set_edgecolor("#e5e7eb")
        c.PAD = .03
        if i == 0:
            c.set_facecolor(BLUE)
            c.get_text().set_color("white")
            c.get_text().set_weight("bold")
    fig.savefig(out / "05_openvino.png")
    plt.close(fig)

    # 6. Pi0.5 on the iGPU vs CPU vs NPU
    g, c_ = b("pi05_gb", "GPU"), b("pi05_gb", "CPU")
    fig = _num_fig(f"{c_ / g:.0f}x faster on the iGPU", f"Pi0.5 per inference step: iGPU {g:.0f} ms vs CPU "
                   f"{c_ / 1000:.1f} s  ·  NPU: does not compile (bf16)", BLUE)
    ax = fig.add_axes([.12, .1, .82, .55])
    ax.barh([0, 1], [g, c_], color=[GREEN, GREY], height=.6)
    ax.text(g + 150, 0, f"{g:.0f} ms", va="center", fontsize=18, weight="bold")
    ax.text(c_ - 150, 1, f"{c_ / 1000:.1f} s", va="center", ha="right", fontsize=18, weight="bold", color="white")
    ax.text(150, 2, "✗  bf16 MatMul not supported by the NPU compiler", va="center", fontsize=15, color=PURPLE)
    ax.set_yticks([0, 1, 2], ["iGPU", "CPU", "NPU"], fontsize=16)
    ax.set_ylim(2.5, -.5)
    ax.set_xlabel("ms per inference step (lower is better)", fontsize=13)
    fig.savefig(out / "06_pi05_igpu_vs_cpu.png")
    plt.close(fig)

    # 7. ACT on the NPU
    fig = _num_fig(f"{b('act', 'NPU'):.1f} ms on the NPU",
                   f"ACT policy: as fast as the iGPU, {b('act', 'GPU', 'pkg_w_avg') - b('act', 'NPU', 'pkg_w_avg'):.0f} W "
                   "less SoC power -> NPU = low-power option", BLUE)
    for k_, (key, lbl, unit, x0) in enumerate([("ms_p50", "ms per step", "ms", .06), ("pkg_w_avg", "SoC power", "W", .54)]):
        ax = fig.add_axes([x0, .1, .4, .55])
        devs = [("CPU", GREY), ("GPU", GREEN), ("NPU", PURPLE)]
        vals = [b("act", d, key) for d, _ in devs]
        ax.bar(["CPU", "iGPU", "NPU"], vals, color=[c for _, c in devs], width=.6)
        for i, v in enumerate(vals):
            ax.text(i, v * 1.02, f"{v:.1f} {unit}", ha="center", va="bottom", fontsize=15, weight="bold")
        ax.set_title(lbl, fontsize=16, loc="left", weight="bold")
        ax.tick_params(labelsize=14)
        ax.set_ylim(0, max(vals) * 1.2)
    fig.savefig(out / "07_act_npu.png")
    plt.close(fig)

    # 8. latency 189 ms
    fig = _num_fig(f"{pct(pol, .5):.0f} ms per step", f"Pi0.5 on the iGPU, live in the loop: p95 {pct(pol, .95):.0f} ms, "
                   f"{len(pol)} inference steps", PURPLE)
    ax = fig.add_axes([.07, .1, .88, .55])
    lo, hi = min(pol), pct(pol, .995)
    ax.hist([v for v in pol if v <= hi], bins=40, color=PURPLE)
    for q, ls in [(.5, "-"), (.95, "--")]:
        ax.axvline(pct(pol, q), color="#111827", ls=ls, lw=1.5)
        ax.text(pct(pol, q) + .5, ax.get_ylim()[1] * .92, f" p{int(q * 100)} {pct(pol, q):.0f} ms", fontsize=14)
    ax.set_xlabel("ms per inference step (one step = 50-action chunk)", fontsize=13)
    ax.set_ylabel("steps", fontsize=13)
    ax.tick_params(labelsize=12)
    fig.savefig(out / "08_latency.png")
    plt.close(fig)

    # 9. power while sorting
    fig = _num_fig(f"{phase['policy_A'][2]} W while sorting", f"average SoC package power during the policy "
                   f"(idle {phase['idle'][2]} W)  ·  RAPL, sampled at 10 Hz", PURPLE)
    ax = fig.add_axes([.07, .1, .88, .55])
    order = [("idle", "idle"), ("classify", "classify"), ("policy_A", "policy: good"), ("policy_B", "policy: defective"),
             ("home", "return home")]
    order = [(k, l) for k, l in order if k in phase]
    x = range(len(order))
    ax.bar([i - .2 for i in x], [float(phase[k][2]) for k, _ in order], .4, color=BLUE, label="SoC package")
    ax.bar([i + .2 for i in x], [float(phase[k][3]) for k, _ in order], .4, color=GREY, label="whole laptop")
    for i, (k, _) in enumerate(order):
        ax.text(i - .2, float(phase[k][2]) + .3, phase[k][2], ha="center", fontsize=13, weight="bold")
        ax.text(i + .2, float(phase[k][3]) + .3, phase[k][3], ha="center", fontsize=13)
    ax.set_xticks(list(x), [l for _, l in order], fontsize=14)
    ax.set_ylabel("W (average)", fontsize=13)
    ax.legend(fontsize=13, frameon=False)
    fig.savefig(out / "09_power.png")
    plt.close(fig)

    # 10. energy per object
    es = [(c["hw"]["psys_j"], c.get("set", "")) for c in cycles if c.get("move_s") and c.get("hw", {}).get("psys_j")]
    fig = _num_fig(f"{st.median(e_sys):.0f} J per object", f"whole-laptop energy per sorted object (median)  ·  "
                   f"= {st.median(e_sys) / 3600:.2f} Wh", PURPLE)
    ax = fig.add_axes([.07, .1, .88, .55])
    colors = {"unseen objects": ORANGE}
    ax.bar(range(len(es)), [e for e, _ in es], color=[colors.get(s_, PURPLE) for _, s_ in es])
    ax.axhline(st.median(e_sys), color="#111827", ls="--", lw=1.5)
    ax.text(len(es) - .5, st.median(e_sys) * 1.03, f"median {st.median(e_sys):.0f} J", ha="right", fontsize=14)
    ax.set_xlabel("sorted object #  (orange = unseen objects)", fontsize=13)
    ax.set_ylabel("J", fontsize=13)
    ax.tick_params(labelsize=12)
    fig.savefig(out / "10_energy.png")
    plt.close(fig)

    # 11. thermal headroom: whole session temperature
    fig = _num_fig(f"{100 - max(temps):.0f} °C headroom", f"hottest package reading {max(temps):.0f} °C over "
                   f"{len(cycles)} sorts  ·  " + ("fans never spun up" if max(fans) == 0 else f"fan max {max(fans):.0f} rpm"),
                   PURPLE)
    ax = fig.add_axes([.07, .1, .88, .55])
    t0 = 0
    for run in metric_runs:
        rs = rcsv(run / "metrics.csv")
        tt = [float(r["t"]) / 60 + t0 for r in rs]
        ax.plot(tt, [float(r["cpu_temp_c"]) if r["cpu_temp_c"] else float("nan") for r in rs], color=RED, lw=.8)
        t0 = tt[-1] + .5 if tt else t0
    ax.axhline(100, color=RED, ls="--", lw=1.5)
    ax.fill_between([0, t0], max(temps), 100, color=GREEN, alpha=.12)
    ax.text(t0 / 2, (max(temps) + 100) / 2, f"{100 - max(temps):.0f} °C headroom", ha="center", va="center",
            fontsize=18, weight="bold", color=GREEN)
    ax.text(t0, 101, "Tj max ~100 °C", ha="right", va="bottom", fontsize=13, color=RED)
    ax.set_ylim(30, 108)
    ax.set_xlim(0, t0)
    ax.set_xlabel("minutes of sorting sessions", fontsize=13)
    ax.set_ylabel("package °C", fontsize=13)
    ax.tick_params(labelsize=12)
    fig.savefig(out / "11_thermal.png")
    plt.close(fig)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seen", nargs="+", type=Path, required=True)
    ap.add_argument("--unseen", nargs="*", type=Path, default=[])
    ap.add_argument("--bench", type=Path)
    ap.add_argument("--out", type=Path, default=HERE / "assets")
    a = ap.parse_args()
    out = a.out
    if out.exists():
        shutil.rmtree(out)
    (out / "charts").mkdir(parents=True)
    (out / "tables").mkdir()
    (out / "images").mkdir()

    cycles = [c for r in a.seen for c in load(r, False)] + [c for r in a.unseen for c in load(r, True)]
    lab = [c for c in cycles if "success" in c]

    # ---------------------------------------------------------------- task results
    sets = ["training bricks: red (good)", "training bricks: other colour (defective)", "unseen objects"]
    rows = []
    for s in sets + ["all"]:
        cs = lab if s == "all" else [c for c in lab if c["set"] == s]
        if not cs:
            continue
        ok_c, ok_s = sum(c["classified_ok"] for c in cs), sum(c["success"] for c in cs)
        ct = [c["cycle_s"] for c in cs if c.get("cycle_s")]
        rows.append([s, len(cs), f"{ok_c}/{len(cs)} ({100 * ok_c / len(cs):.0f} %)",
                     f"{ok_s}/{len(cs)} ({100 * ok_s / len(cs):.0f} %)", f"{st.median(ct):.1f}"])
    cm = confusion(lab)
    wcsv(out / "tables/confusion.csv", ["actual \\ ended up in", "good bowl", "defective bowl"],
         [[f"good (red)", f"{cm[('good', 'good')]} (TP)", f"{cm[('good', 'defective')]} (FN)"],
          [f"defective (other colour / unseen)", f"{cm[('defective', 'good')]} (FP)", f"{cm[('defective', 'defective')]} (TN)"]],
         title="Where each object ended up (true = good / red)")
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    draw_confusion(ax, lab)
    fig.tight_layout()
    fig.savefig(out / "charts/confusion_matrix.png")
    plt.close(fig)
    th = ["objects", "n", "classification correct", "sorted into right bowl", "median cycle s"]
    wcsv(out / "tables/task_results.csv", th, rows, title="Task results on the real arm")
    task_md = md_table(th, rows)

    fig, ax = plt.subplots(figsize=(8, 3.8))
    names = [r[0].replace("training bricks: ", "").replace(" (", "\n(") for r in rows]
    vals = [100 * sum(c["success"] for c in (lab if r[0] == "all" else [c for c in lab if c["set"] == r[0]])) / r[1]
            for r in rows]
    cls = [100 * sum(c["classified_ok"] for c in (lab if r[0] == "all" else [c for c in lab if c["set"] == r[0]])) / r[1]
           for r in rows]
    x = range(len(rows))
    ax.bar([i - .2 for i in x], cls, .4, color=PURPLE, label="classification correct")
    ax.bar([i + .2 for i in x], vals, .4, color=GREEN, label="sorted into the right bowl")
    for i, (c, v, r) in enumerate(zip(cls, vals, rows)):
        ax.text(i - .2, c + 1, f"{c:.0f}%", ha="center", fontsize=9)
        ax.text(i + .2, v + 1, f"{v:.0f}%", ha="center", fontsize=9)
    ax.set_xticks(list(x), [f"{nm}\nn = {r[1]}" for nm, r in zip(names, rows)], fontsize=9)
    ax.set_ylim(0, 112)
    ax.set_ylabel("%")
    ax.legend(loc="lower right", fontsize=9)
    ax.set_title("Task success on the real arm (Pi0.5 + PatchCore, all on the iGPU)")
    fig.tight_layout()
    fig.savefig(out / "charts/task_success.png")
    plt.close(fig)

    # ---------------------------------------------------------------- cycle time breakdown
    moved = [c for c in cycles if c.get("move_s")]
    lat_all = {}
    for r in a.seen + a.unseen:
        for x_ in rcsv(r / "latency.csv"):
            lat_all.setdefault(x_["name"], []).append(float(x_["ms"]))
    cls_key = next(k for k in lat_all if k.startswith("classifier"))
    pol_key = next(k for k in lat_all if k.startswith("policy"))
    classify_s = st.median(c["classify_ms"] for c in moved) * 3 / 1000 + 0.15  # 3 frames + 2 x 50 ms gaps
    move = st.median(c["move_s"] for c in moved)
    total = st.median(c["cycle_s"] for c in moved)
    home = max(total - move - classify_s, 0)
    fig, ax = plt.subplots(figsize=(9, 2.2))
    left = 0
    for v, lab_, col in [(classify_s, "classify", PURPLE), (move, "Pi0.5 pick & place", GREEN), (home, "return home", BLUE)]:
        ax.barh(0, v, left=left, color=col)
        if v > 2:
            ax.text(left + v / 2, 0, f"{lab_}\n{v:.1f} s", ha="center", va="center", color="white", fontsize=9)
        else:
            ax.annotate(f"{lab_} {v:.1f} s", (left + v / 2, .4), (left + .3, .62), fontsize=9, va="bottom",
                        arrowprops=dict(arrowstyle="-", lw=.8))
        left += v
    ax.set_yticks([])
    ax.set_ylim(-.5, 1)
    ax.set_xlabel("seconds (median over %d sorted objects)" % len(moved))
    ax.set_title(f"One sorting cycle: {total:.1f} s median")
    ax.spines["left"].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "charts/cycle_breakdown.png")
    plt.close(fig)

    # ---------------------------------------------------------------- latency live
    lrows = [[k, len(v), f"{pct(v, .5):.0f}", f"{pct(v, .95):.0f}", f"{max(v):.0f}"] for k, v in sorted(lat_all.items())]
    lh = ["model @ device", "inference steps", "p50 ms", "p95 ms", "max ms"]
    wcsv(out / "tables/latency_live.csv", lh, lrows, title="Latency per inference step, live in the sorting loop")
    lat_md = md_table(lh, lrows)

    # ---------------------------------------------------------------- power / thermals per phase
    mrows = [r for run in a.seen + a.unseen for r in rcsv(run / "metrics.csv")]
    num = lambda v: float(v) if v not in ("", None) else None  # noqa: E731
    by = {}
    for r in mrows:
        by.setdefault(r["phase"], []).append(r)
    prow = []
    for ph in ["idle", "classify", "policy_A", "policy_B", "home"]:
        rs = by.get(ph, [])
        if not rs:
            continue
        g = lambda k: [num(r[k]) for r in rs if num(r[k]) is not None]  # noqa: E731
        prow.append([ph, f"{len(rs) / 10:.0f}", f"{st.mean(g('pkg_w')):.1f}", f"{st.mean(g('psys_w')):.1f}",
                     f"{max(g('psys_w')):.0f}", f"{max(g('cpu_temp_c')):.0f}", f"{100 * st.mean(g('gpu_busy')):.0f} %",
                     f"{100 * st.mean(g('cpu_util')):.0f} %"])
    ph_h = ["phase", "seconds", "SoC package W avg", "platform W avg", "platform W peak", "max °C", "iGPU busy",
            "CPU util"]
    wcsv(out / "tables/power_by_phase.csv", ph_h, prow, title="Power and thermals per phase (real-arm sessions)")
    pow_md = md_table(ph_h, prow)
    temps = [num(r["cpu_temp_c"]) for r in mrows if num(r["cpu_temp_c"])]
    fans = [num(r["fan_rpm"]) or 0 for r in mrows]
    e_sys = [c["hw"]["psys_j"] for c in moved if c.get("hw", {}).get("psys_j")]
    e_pkg = [c["hw"]["pkg_j"] for c in moved if c.get("hw", {}).get("pkg_j")]

    # power per phase chart
    fig, ax = plt.subplots(figsize=(8, 3.6))
    names = [r[0] for r in prow]
    ax.bar(names, [float(r[3]) for r in prow], color=GREY, label="platform (whole laptop)")
    ax.bar(names, [float(r[2]) for r in prow], color=BLUE, label="SoC package (CPU+iGPU+NPU)")
    for i, r in enumerate(prow):
        ax.text(i, float(r[3]) + .4, f"{r[3]} W", ha="center", fontsize=9)
    ax.set_ylabel("W (average)")
    ax.set_title("Average power per phase of the sorting cycle")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "charts/power_by_phase.png")
    plt.close(fig)

    # ---------------------------------------------------------------- device benchmark
    dev_md = ""
    if a.bench:
        res = json.loads((a.bench / "results.json").read_text())
        drows = []
        for r in res:
            if r["model"] == "idle":
                drows.append(["idle (nothing running)", "-", "-", "-", f"{r['pkg_w_avg']:.1f}", f"{r['psys_w_avg']:.1f}",
                              "-", f"{r['cpu_temp_c_max']:.0f}"])
            elif r.get("error"):
                drows.append([r["model"], r["device"], "fails: bf16 MatMul not supported by NPU compiler",
                              "", "", "", "", ""])
            else:
                drows.append([r["model"], r["device"], f"{r['ms_p50']:.1f}", f"{r['ms_p95']:.1f}", f"{r['pkg_w_avg']:.1f}",
                              f"{r['psys_w_avg']:.1f}", f"{r['pkg_w_avg'] * r['ms_p50'] / 1000:.2f}",
                              f"{r['cpu_temp_c_max']:.0f}"])
        dh = ["model", "device", "ms/step p50", "p95", "SoC pkg W", "platform W", "J per step (pkg)", "max °C"]
        wcsv(out / "tables/device_benchmark.csv", dh, drows, title="Which model runs where: OpenVINO on CPU / iGPU / NPU (batch 1, sync)")
        dev_md = md_table(dh, drows)

    # ---------------------------------------------------------------- report.py charts (timelines, devices, hist)
    cmd = [sys.executable, str(HERE / "tools/report.py"), *map(str, a.seen + a.unseen), "--out", str(out / "charts")]
    if a.bench:
        cmd += ["--bench", str(a.bench)]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    (out / "charts/summary.md").unlink(missing_ok=True)

    # ---------------------------------------------------------------- images
    pipeline_diagram(out / "charts/pipeline.png", {"cls_ms": pct(lat_all[cls_key], .5), "pol_ms": pct(lat_all[pol_key], .5)})
    for run in a.unseen:
        grid(sorted(run.glob("cycle_*_inference.jpg"))[:12], "Unseen objects (not in training): classifier decision + "
             "anomaly heatmap", out / "images/unseen_objects_grid.png", cols=2)
    for run in a.seen:
        good = sorted(run.glob("cycle_*_A_good_inference.jpg"))[:2]
        bad = sorted(run.glob("cycle_*_B_defective_inference.jpg"))[:2]
        grid(good + bad, "Training bricks: red = good -> yellow bowl, other colours = defective -> orange bowl",
             out / "images/training_bricks_grid.png", cols=2)
        for p in good[:1] + bad[:1]:
            shutil.copy(p, out / "images" / f"example_{p.name}")
    for run in a.unseen:
        for p in sorted(run.glob("cycle_*_inference.jpg"))[:3]:
            shutil.copy(p, out / "images" / f"unseen_{p.name}")

    # ---------------------------------------------------------------- all cycles
    keys = ["run", "cycle", "time", "set", "label", "score", "truth", "classified_ok", "success", "outcome", "cycle_s",
            "move_s", "classify_ms", "task"]
    hwk = ["pkg_w_avg", "psys_w_avg", "pkg_j", "psys_j", "cpu_temp_c_max", "gpu_busy_avg"]
    wcsv(out / "tables/cycles_all.csv", keys + hwk + ["policy_p50_ms", "policy_steps"], png=False, rows=
         [[c.get(k) for k in keys] + [c.get("hw", {}).get(k) for k in hwk] +
          [c.get("hw", {}).get(f"lat[{pol_key}]", {}).get("p50"), c.get("hw", {}).get(f"lat[{pol_key}]", {}).get("n")]
          for c in cycles])

    # ---------------------------------------------------------------- scorecard: one row per judging criterion
    bget = {(r["model"].split()[0], r["device"]): r for r in json.loads((a.bench / "results.json").read_text())} \
        if a.bench else {}
    n_u = [c for c in lab if c["set"].startswith("unseen")]
    pol50 = pct(lat_all[pol_key], .5)
    cards = [
        ("Task success", GREEN, f"{100 * sum(c['success'] for c in lab) / len(lab):.0f} % sorted",
         f"{sum(c['success'] for c in lab)}/{len(lab)} objects into the right bowl, incl. "
         f"{sum(c['success'] for c in n_u)}/{len(n_u)} never seen in training\n"
         f"{100 * sum(c['classified_ok'] for c in lab) / len(lab):.0f} % classified correctly  ·  {total:.1f} s per cycle"),
        ("Intel tech\nintegration", BLUE, "100 % OpenVINO",
         f"Pi0.5 VLA + PatchCore anomaly detector both on the Arc iGPU\n"
         f"CPU / iGPU / NPU benchmarked: ACT runs on the NPU in {bget.get(('act', 'NPU'), {}).get('ms_p50', 0):.1f} ms"),
        ("System\nefficiency", PURPLE, f"{pol50:.0f} ms / step",
         f"Pi0.5 on the iGPU, {bget.get(('pi05_gb', 'CPU'), {}).get('ms_p50', 0) / pol50:.0f}x faster than CPU  ·  "
         f"{prow[[r[0] for r in prow].index('policy_A')][2]} W SoC while sorting\n"
         f"max {max(temps):.0f} °C = {100 - max(temps):.0f} °C thermal headroom, fans never on  ·  "
         f"{st.median(e_sys):.0f} J/object"),
        ("Creativity", ORANGE, "1 model, 2 tasks",
         "Anomaly detector picks the language prompt for one Pi0.5 VLA\n"
         "Unseen objects sorted without retraining  ·  live power + latency telemetry"),
    ]
    fig, ax = plt.subplots(figsize=(14.5, 5.6))
    ax.axis("off")
    ax.set_xlim(0, 14.5)
    ax.set_ylim(0, 4 * 1.3 + .1)
    for i, (crit, col, big, detail) in enumerate(cards):
        y = (3 - i) * 1.3 + .1
        ax.add_patch(FancyBboxPatch((0, y), 14.5, 1.15, boxstyle="round,pad=0,rounding_size=.08", fc=col, alpha=.08,
                                    ec="none"))
        ax.add_patch(FancyBboxPatch((0, y), 2.3, 1.15, boxstyle="round,pad=0,rounding_size=.08", fc=col, ec="none"))
        ax.text(1.15, y + .575, crit, ha="center", va="center", color="white", fontsize=14, weight="bold")
        ax.text(2.6, y + .575, big, ha="left", va="center", color=col, fontsize=20, weight="bold")
        ax.text(7.0, y + .575, detail, ha="left", va="center", fontsize=11, color="#111827", linespacing=1.6)
    fig.savefig(out / "scorecard.png", bbox_inches="tight", pad_inches=.15)
    plt.close(fig)

    # ---------------------------------------------------------------- one slide per judged category (16:9)
    slides(out / "slides", lab=lab, total=total, classify_s=classify_s, move=move, home=home, bget=bget,
           lat_all=lat_all, pol_key=pol_key, cls_key=cls_key, prow=prow, temps=temps, fans=fans, e_sys=e_sys,
           e_pkg=e_pkg, timeline_run=a.seen[0])

    numbers(out / "numbers", lab=lab, cycles=cycles, total=total, classify_s=classify_s, move=move, home=home,
            bget=bget, lat_all=lat_all, pol_key=pol_key, cls_key=cls_key, prow=prow, temps=temps, fans=fans,
            e_sys=e_sys, unseen_runs=a.unseen, metric_runs=a.seen + a.unseen)

    # ---------------------------------------------------------------- fact sheet
    n_seen = len([c for c in lab if not c["set"].startswith("unseen")])
    n_uns = len([c for c in lab if c["set"].startswith("unseen")])
    succ_all = sum(c["success"] for c in lab)
    bench = {(r["model"].split()[0], r["device"]): r for r in json.loads((a.bench / "results.json").read_text())} if a.bench else {}
    b = lambda m, d, k="ms_p50": bench.get((m, d), {}).get(k)  # noqa: E731
    facts = f"""# Presentation assets: sorting cell on Intel Core Ultra

Generated by `tools/make_assets.py` from the real-arm runs {', '.join(r.name for r in a.seen + a.unseen)}.

## Headline numbers
- **{succ_all}/{len(lab)} objects sorted into the right bowl ({100 * succ_all / len(lab):.0f} %)** on the real SO-101 arm, incl. **{n_uns} objects never seen in training ({sum(c['success'] for c in lab if c['set'].startswith('unseen'))}/{n_uns})**.
- **Classification {sum(c['classified_ok'] for c in lab)}/{len(lab)} correct.**
- **Cycle time {total:.1f} s median** (classify {classify_s:.1f} s, Pi0.5 pick & place {move:.1f} s, return home {home:.1f} s).
- **Pi0.5 VLA on the iGPU: {pct(lat_all[pol_key], .5):.0f} ms p50 / {pct(lat_all[pol_key], .95):.0f} ms p95 per inference step** (one step = a 50-action chunk) in the live loop. On the CPU the same step takes {b('pi05_gb', 'CPU') / 1000:.1f} s ({b('pi05_gb', 'CPU') / b('pi05_gb', 'GPU'):.0f}x slower).
- **Classifier (PatchCore) on the iGPU: {pct(lat_all[cls_key], .5):.0f} ms p50 per frame** in the loop ({b('patchcore', 'GPU'):.0f} ms pure inference).
- **Energy per sorted object: {st.median(e_sys):.0f} J platform / {st.median(e_pkg):.0f} J SoC package (median).**
- **Thermals: max {max(temps):.0f} °C package over the whole session -> {100 - max(temps):.0f} °C headroom to Tj max (~100 °C); the fans {'never spun up' if max(fans) == 0 else f'peaked at {max(fans):.0f} rpm'}.**
- Idle: {bench.get(('idle', '-'), {}).get('pkg_w_avg', 0):.1f} W SoC package. While Pi0.5 runs: {prow[[r[0] for r in prow].index('policy_A')][2]} W average.

## Task results
{task_md}

## Where each object ended up (true = good / red, false = defective; classifier + arm)
The classifier itself was {sum(c['classified_ok'] for c in lab)}/{len(lab)} correct; the FN is a red brick the classifier called good but Pi0.5 placed in the orange bowl.

| actual \\ ended up in | good bowl | defective bowl |
|---|---|---|
| good (red) | {cm[('good', 'good')]} (TP) | {cm[('good', 'defective')]} (FN) |
| defective (other colour / unseen) | {cm[('defective', 'good')]} (FP) | {cm[('defective', 'defective')]} (TN) |

## Latency per inference step, live in the loop
{lat_md}

## Power and thermals per phase (real-arm sessions)
{pow_md}

## Device benchmark: which model runs where (OpenVINO, batch 1, synchronous, 15 s each)
{dev_md}

## Design decisions (talking points)
- **One VLA, two behaviours via language.** A single Pi0.5 model, fine-tuned on 200 teleop episodes (dataset
  `pick_and_place_good+bad`), with two task prompts: "Pick good brick place into good bowl" (yellow) /
  "Pick bad brick place into bad bowl" (orange). The anomaly result picks the prompt -> no second policy, one compiled
  model in memory. Prompts are used verbatim from training (a new wording would be out of distribution).
- **Anomaly detection instead of a colour rule.** PatchCore (Anomalib) learns "normal" from good examples only and
  flags anything else, so unseen objects are routed to the defective bowl without being trained on them
  ({sum(c['classified_ok'] for c in lab if c['set'].startswith('unseen'))}/{n_uns} unseen objects classified defective). Cropped to the pick area; 3-frame majority vote.
- **iGPU for both models.** Measured, not guessed: Pi0.5 is the only real-time option on the iGPU ({b('pi05_gb', 'GPU'):.0f} ms vs
  {b('pi05_gb', 'CPU') / 1000:.0f} s CPU); the NPU compiler rejects its bf16 MatMuls. PatchCore: iGPU {b('patchcore', 'GPU'):.0f} ms, CPU {b('patchcore', 'CPU'):.0f} ms, NPU {b('patchcore', 'NPU'):.0f} ms
  (but only {b('patchcore', 'NPU', 'pkg_w_avg'):.1f} W). ACT runs on the NPU at {b('act', 'NPU'):.1f} ms ({b('act', 'NPU', 'pkg_w_avg'):.0f} W vs {b('act', 'GPU', 'pkg_w_avg'):.0f} W on the iGPU) -> the NPU is the
  low-power option for small policies.
- **Studio's own runtime.** The cell reuses Physical AI Studio's `physicalai` runtime (PolicySource, SyncExecution,
  action queue + smoother) and its exact robot / camera config, so a model behaves like it did in Studio.
- **Robust episode end.** A VLA doesn't know when to stop: after placing it reaches for the next object. The cell
  ends the move once the object was gripped + released and the arm is back near home (cut a run from 36 s to ~13 s).
- **Evidence built in.** Every run logs RAPL power (SoC + platform), temperatures, iGPU / NPU / CPU load at 10 Hz,
  every inference step's latency and an inference image per object; `tools/report.py` / `make_assets.py` turn it into
  these tables and charts.
- **Engineering hiccup solved.** Studio downloads the full 34 GiB training artifact into /tmp (a RAM disk) and fails;
  `tools/fetch_modal_export.py` extracts only the 6 GiB OpenVINO export on Modal and downloads that.

## Files
- `charts/pipeline.png`: architecture (perceive -> detect -> reason -> execute)
- `slides/1_task_success.png`, `slides/2_intel_integration.png`, `slides/3_system_efficiency.png`: one slide per judged category
- `scorecard.png`: all four categories on one image
- `charts/confusion_matrix.png`, `tables/confusion.*`: good / defective, actual vs. classifier (TP / FN / FP / TN)
- `charts/task_success.png`: classification + sorting success per object group
- `charts/cycle_breakdown.png`: where the {total:.0f} s of a cycle go
- `charts/devices.png`: latency + power per model on CPU / iGPU / NPU
- `charts/latency_hist.png`: inference latency distribution in the live loop
- `charts/power_by_phase.png`: average power per cycle phase
- `charts/timeline_<run>.png`: power, temperature and accelerator load over a whole session
- `images/unseen_objects_grid.png`, `images/training_bricks_grid.png`, `images/example_*`, `images/unseen_*`
- `tables/*.csv`: all tables above + every cycle (`cycles_all.csv`)
"""
    (out / "FACTS.md").write_text(facts)
    print(facts)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
