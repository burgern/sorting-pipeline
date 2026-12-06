"""Charts + summary for a sorter run (cycles.jsonl, metrics.csv, latency.csv) and the device benchmark.

    uv run --with matplotlib tools/report.py runs/<time> [runs/<time2> ...] [--bench bench/devices] [--out report]
Writes PNGs + summary.md into --out (default: report/). Several run folders are pooled.
"""

import argparse
import csv
import json
import statistics as st
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PHASE_COLORS = {"classify": "#7c3aed", "policy_A": "#16a34a", "policy_B": "#ea580c", "home": "#0284c7",
                "idle": "#ffffff"}
plt.rcParams.update({"figure.dpi": 150, "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def rcsv(p: Path) -> list[dict]:
    if not p.is_file():
        return []
    with p.open() as f:
        return list(csv.DictReader(f))


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def pct(v, q):
    v = sorted(v)
    return v[min(len(v) - 1, int(round(q * (len(v) - 1))))] if v else None


def shade(ax, t, ph):
    start = 0
    for i in range(1, len(ph) + 1):
        if i == len(ph) or ph[i] != ph[start]:
            c = PHASE_COLORS.get(ph[start], "#ffffff")
            if c != "#ffffff":
                ax.axvspan(t[start], t[min(i, len(t) - 1)], color=c, alpha=0.12, lw=0)
            start = i


def timeline(run: Path, out: Path):
    rows = rcsv(run / "metrics.csv")
    if not rows:
        return None
    t = [num(r["t"]) for r in rows]
    ph = [r["phase"] for r in rows]
    fig, axs = plt.subplots(3, 1, figsize=(11, 7), sharex=True)
    for ax in axs:
        shade(ax, t, ph)
    axs[0].plot(t, [num(r["psys_w"]) for r in rows], lw=.8, label="platform (psys)", color="#111827")
    axs[0].plot(t, [num(r["pkg_w"]) for r in rows], lw=.8, label="SoC package", color="#2563eb")
    axs[0].set_ylabel("power W")
    axs[0].legend(loc="upper right", fontsize=8)
    axs[1].plot(t, [num(r["cpu_temp_c"]) for r in rows], lw=1, color="#dc2626", label="package temp")
    axs[1].axhline(100, ls="--", color="#dc2626", lw=.7)
    axs[1].text(t[0], 98, "Tj max ~100 °C", fontsize=7, color="#dc2626", va="top")
    axs[1].set_ylabel("°C")
    axs[1].set_ylim(20, 105)
    axs[2].plot(t, [100 * (num(r["gpu_busy"]) or 0) for r in rows], lw=.8, label="iGPU busy", color="#16a34a")
    axs[2].plot(t, [100 * (num(r["npu_busy"]) or 0) for r in rows], lw=.8, label="NPU busy", color="#7c3aed")
    axs[2].plot(t, [100 * (num(r["cpu_util"]) or 0) for r in rows], lw=.8, label="CPU util", color="#6b7280")
    axs[2].set_ylabel("load %")
    axs[2].set_xlabel("seconds")
    axs[2].legend(loc="upper right", fontsize=8)
    from matplotlib.patches import Patch
    axs[0].legend(handles=axs[0].get_legend_handles_labels()[0] + [Patch(color=c, alpha=.3, label=k) for k, c in
                                                                  PHASE_COLORS.items() if c != "#ffffff"],
                  loc="upper right", fontsize=7, ncol=3)
    fig.suptitle(f"Sorting run {run.name}: power, temperature, accelerator load")
    fig.tight_layout()
    p = out / f"timeline_{run.name}.png"
    fig.savefig(p)
    plt.close(fig)
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="*", type=Path)
    ap.add_argument("--bench", type=Path)
    ap.add_argument("--out", type=Path, default=Path("report"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    md = ["# Sorting cell: results", ""]

    cycles, lat, mrows = [], {}, []
    for run in a.runs:
        for line in (run / "cycles.jsonl").read_text().splitlines() if (run / "cycles.jsonl").is_file() else []:
            c = json.loads(line)
            c["run"] = run.name
            cycles.append(c)
        for r in rcsv(run / "latency.csv"):
            lat.setdefault(r["name"], []).append(float(r["ms"]))
        mrows += rcsv(run / "metrics.csv")
        timeline(run, a.out)

    if cycles:
        moved = [c for c in cycles if c.get("outcome") not in (None, "dry_run")]
        truth = [c for c in cycles if "truth" in c]
        succ = [c for c in cycles if "success" in c]
        mv = [c["move_s"] for c in moved if c.get("move_s")]
        md += ["## Task", "", "| metric | value |", "|---|---|", f"| cycles | {len(cycles)} ({len(moved)} with motion) |"]
        if truth:
            ok = sum(c["classified_ok"] for c in truth)
            md.append(f"| classification accuracy | {ok}/{len(truth)} = {100 * ok / len(truth):.0f} % |")
        if succ:
            ok = sum(c["success"] for c in succ)
            md.append(f"| sorting success (into the right bowl) | {ok}/{len(succ)} = {100 * ok / len(succ):.0f} % |")
            for k in ("good", "defective"):
                s = [c for c in succ if c.get("truth") == k]
                if s:
                    md.append(f"| &nbsp; {k} bricks | {sum(c['success'] for c in s)}/{len(s)} |")
        ct = [c["cycle_s"] for c in moved if c.get("cycle_s")]
        uns = [c for c in succ if c.get("unseen")]
        if uns:
            seen = [c for c in succ if not c.get("unseen")]
            md.append(f"| &nbsp; training objects (bricks) | {sum(c['success'] for c in seen)}/{len(seen)} |")
            md.append(f"| **unseen objects** | **{sum(c['success'] for c in uns)}/{len(uns)} = "
                      f"{100 * sum(c['success'] for c in uns) / len(uns):.0f} %** |")
            ut = [c for c in uns if "classified_ok" in c]
            md.append(f"| &nbsp; unseen: classification accuracy | {sum(c['classified_ok'] for c in ut)}/{len(ut)} |")
            objs = {}
            for c in uns:
                objs.setdefault((c["object"], c["truth"]), []).append(c)
            for (o, t), cs in sorted(objs.items()):
                md.append(f"| &nbsp; {o} ({'red -> good' if t == 'good' else 'other -> defective'}) | "
                          f"classified {sum(c['classified_ok'] for c in cs)}/{len(cs)}, "
                          f"sorted {sum(c['success'] for c in cs)}/{len(cs)} |")
        if ct:
            md.append(f"| cycle time (classify -> place -> home) | median {st.median(ct):.1f} s, min {min(ct):.1f}, max {max(ct):.1f} |")
        if mv:
            md.append(f"| policy move time | median {st.median(mv):.1f} s |")
        cl = [c["classify_ms"] for c in cycles if c.get("classify_ms")]
        if cl:
            md.append(f"| classifier per frame | median {st.median(cl):.0f} ms |")
        e = [c["hw"]["psys_j"] for c in moved if c.get("hw", {}).get("psys_j")]
        ep = [c["hw"]["pkg_j"] for c in moved if c.get("hw", {}).get("pkg_j")]
        if e:
            md.append(f"| energy per sorted brick | platform {st.median(e):.0f} J, SoC package {st.median(ep):.0f} J (median) |")
        md.append("")

    if lat:
        md += ["## Latency per inference step (live, in the loop)", "", "| model | steps | p50 ms | p95 ms | max ms |",
               "|---|---|---|---|---|"]
        for k, v in sorted(lat.items()):
            md.append(f"| {k} | {len(v)} | {pct(v, .5):.0f} | {pct(v, .95):.0f} | {max(v):.0f} |")
        md.append("")
        fig, ax = plt.subplots(figsize=(8, 3.5))
        for k, v in sorted(lat.items()):
            ax.hist(v, bins=40, alpha=.7, label=f"{k}  p50 {pct(v, .5):.0f} ms")
        ax.set_xlabel("ms per inference step")
        ax.set_ylabel("count")
        ax.legend(fontsize=8)
        ax.set_title("Inference latency in the running loop")
        fig.tight_layout()
        fig.savefig(a.out / "latency_hist.png")
        plt.close(fig)

    if mrows:
        md += ["## Power and thermals by phase (all runs)", "",
               "| phase | seconds | SoC pkg W avg | platform W avg | platform W max | pkg °C max | iGPU busy | NPU busy |",
               "|---|---|---|---|---|---|---|---|"]
        by = {}
        for r in mrows:
            by.setdefault(r["phase"], []).append(r)
        for ph, rs in sorted(by.items()):
            g = lambda k: [num(r[k]) for r in rs if num(r[k]) is not None]  # noqa: E731
            pk, ps, tc, gb, nb = g("pkg_w"), g("psys_w"), g("cpu_temp_c"), g("gpu_busy"), g("npu_busy")
            f = lambda v, fmt="{:.1f}": fmt.format(st.mean(v)) if v else "–"  # noqa: E731
            md.append(f"| {ph} | {len(rs) / 10:.0f} | {f(pk)} | {f(ps)} | {max(ps) if ps else '–'} | "
                      f"{max(tc) if tc else '–'} | {f(gb, '{:.0%}')} | {f(nb, '{:.0%}')} |")
        tc = [num(r["cpu_temp_c"]) for r in mrows if num(r["cpu_temp_c"])]
        if tc:
            md += ["", f"Thermal headroom: hottest package reading {max(tc):.0f} °C vs ~100 °C Tj max "
                       f"-> {100 - max(tc):.0f} °C headroom."]
        md.append("")

    if a.bench and (a.bench / "results.json").is_file():
        res = json.loads((a.bench / "results.json").read_text())
        md += ["## Which device: offline benchmark (OpenVINO, synchronous, batch 1)", "",
               (a.bench / "results.md").read_text() if (a.bench / "results.md").is_file() else "", ""]
        ok = [r for r in res if r.get("ms_p50") is not None]
        models = sorted({r["model"] for r in ok})
        fig, axs = plt.subplots(1, len(models), figsize=(4 * len(models), 3.5))
        axs = axs if len(models) > 1 else [axs]
        colors = {"CPU": "#6b7280", "GPU": "#16a34a", "NPU": "#7c3aed"}
        for ax, m in zip(axs, models):
            rs = [r for r in ok if r["model"] == m]
            bars = ax.bar([r["device"] for r in rs], [r["ms_p50"] for r in rs],
                          color=[colors[r["device"]] for r in rs])
            for b, r in zip(bars, rs):
                ax.text(b.get_x() + b.get_width() / 2, b.get_height(),
                        f"{r['ms_p50']:.0f} ms\n{r.get('psys_w_avg', 0):.0f} W", ha="center", va="bottom", fontsize=8)
            failed = [r["device"] for r in res if r["model"] == m and r.get("error")]
            ax.set_title(m + (f"\n({', '.join(failed)}: does not compile)" if failed else ""), fontsize=9)
            ax.set_ylabel("ms / step (p50)")
            ax.margins(y=.25)
        fig.suptitle("Latency per inference step and platform power, by device")
        fig.tight_layout()
        fig.savefig(a.out / "devices.png")
        plt.close(fig)

    (a.out / "summary.md").write_text("\n".join(md))
    print("\n".join(md))
    print(f"\n-> {a.out}/")


if __name__ == "__main__":
    main()
