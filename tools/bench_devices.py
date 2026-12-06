"""Latency + power + temperature per model x device (CPU / GPU / NPU), plain OpenVINO, synchronous (= one control step).

    python_intel tools/bench_devices.py [--secs 15] [--out bench/<time>]
Writes results.json, results.md and one metrics csv per run. Nothing moves; stop Studio/sorter first (shared GPU).
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import openvino as ov

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from metrics import Metrics  # noqa: E402

H = Path.home()
MODELS = {
    "pi05_gb (Pi0.5 VLA)": H / "hackathon/models/pi05_pnpg+b_bs32_e3/exports/openvino/pi05.xml",
    "act (ACT)": H / ".local/share/physicalai/models/351bc436-f6f0-40a4-a59c-b817e1943da4/exports/openvino/act.xml",
    "patchcore (classifier)": H / "hackathon/anomaly/exports/patchcore_overview/weights/openvino/model.xml",
}


def inputs(model):
    feed = {}
    for i in model.inputs:
        shp = [d if d > 0 else 1 for d in i.get_partial_shape().get_min_shape()]
        et = i.get_element_type().to_dtype()
        feed[i.any_name] = (np.ones(shp, et) if np.issubdtype(et, np.integer) or et == np.int8
                            else np.random.rand(*shp).astype(et))
    return feed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--secs", type=float, default=15)
    ap.add_argument("--idle", type=float, default=20)
    ap.add_argument("--out", default=f"bench/{time.strftime('%Y%m%d_%H%M%S')}")
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    core = ov.Core()
    res = []

    print(f"idle baseline {a.idle:.0f} s ...", flush=True)
    m = Metrics(out / "idle.csv").start()
    time.sleep(a.idle)
    m.stop()
    idle = m.summary_since((0, 0))
    res.append({"model": "idle", "device": "-", **idle})
    print("  ", json.dumps(idle), flush=True)

    for name, path in MODELS.items():
        if a.only and a.only not in name:
            continue
        for dev in ["GPU", "NPU", "CPU"]:
            tag = f"{name.split()[0]}_{dev}"
            r = {"model": name, "device": dev}
            print(f"{name} on {dev}: compiling ...", flush=True)
            try:
                model = core.read_model(path)
                if dev == "NPU" and not model.is_dynamic() is False:
                    pass
                if model.is_dynamic():
                    model.reshape({i.any_name: [d if d > 0 else 1 for d in i.get_partial_shape().get_min_shape()]
                                   for i in model.inputs})
                t = time.perf_counter()
                cm = core.compile_model(model, dev, {"PERFORMANCE_HINT": "LATENCY"})
                r["compile_s"] = round(time.perf_counter() - t, 1)
                req = cm.create_infer_request()
                feed = inputs(model)
                for _ in range(3):
                    req.infer(feed)
                m = Metrics(out / f"{tag}.csv").start()
                m.phase = tag
                t_end = time.monotonic() + a.secs
                while time.monotonic() < t_end:
                    with m.span(tag):
                        req.infer(feed)
                m.stop()
                s = m.summary_since((0, 0))
                lat = s.pop(f"lat[{tag}]")
                r.update(n=lat["n"], ms_p50=lat["p50"], ms_p95=lat["p95"], ms_max=lat["max"], **s)
                r["mj_per_inf_pkg"] = round(s.get("pkg_w_avg", 0) * lat["p50"], 1)  # W * ms = mJ
                del cm, req
            except Exception as e:  # noqa: BLE001
                r["error"] = str(e).splitlines()[0][:200] if str(e) else type(e).__name__
            print("  ", json.dumps(r), flush=True)
            res.append(r)
            time.sleep(3)  # let power settle between runs
            (out / "results.json").write_text(json.dumps(res, indent=1))

    lines = ["| model | device | compile s | ms/step p50 | p95 | pkg W | platform W | mJ/step (pkg) | CPU °C max | GPU busy | NPU busy |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in res:
        if "error" in r:
            lines.append(f"| {r['model']} | {r['device']} | – | **fails: {r['error'][:80]}** | | | | | | | |")
            continue
        g = lambda k, f="{}": f.format(r[k]) if r.get(k) is not None else "–"  # noqa: E731
        lines.append(f"| {r['model']} | {r['device']} | {g('compile_s')} | {g('ms_p50')} | {g('ms_p95')} | "
                     f"{g('pkg_w_avg')} | {g('psys_w_avg')} | {g('mj_per_inf_pkg')} | {g('cpu_temp_c_max')} | "
                     f"{g('gpu_busy_avg')} | {g('npu_busy_avg')} |")
    (out / "results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
