"""Hardware metrics for the sorting cell: power (RAPL), temperatures, fan, iGPU and NPU load, sampled in a thread.

    m = Metrics(out_dir / "metrics.csv", hz=10); m.start()
    m.phase = "policy"                 # tags every sample with what the cell is doing
    with m.span("policy:pi05_gb@GPU"): # times one inference step -> latency.csv
        ...
    s = m.mark(); ...; m.summary_since(s)   # energy / power / temps for a stretch (one cycle)
    m.stop()

Standalone: python metrics.py [seconds] [out.csv]  -> idle baseline / watch while something else runs.
Power needs the RAPL counters readable (sudo chmod a+r /sys/class/powercap/intel-rapl:*/energy_uj ...).
"""

from __future__ import annotations

import contextlib
import csv
import glob
import threading
import time
from pathlib import Path

RAPL = {"pkg": "/sys/class/powercap/intel-rapl:0", "psys": "/sys/class/powercap/intel-rapl:1"}
NPU = "/sys/class/accel/accel0/device"
GT = sorted(glob.glob("/sys/class/drm/card*/device/tile0/gt*"))


def _read(p: str) -> float | None:
    try:
        return float(Path(p).read_text().split()[0])
    except Exception:
        return None


def _temp(name: str) -> float | None:
    for z in glob.glob("/sys/class/thermal/thermal_zone*"):
        if Path(z, "type").read_text().strip() == name:
            v = _read(f"{z}/temp")
            return None if v is None else v / 1000
    return None


def _fans() -> list[str]:
    for h in glob.glob("/sys/class/hwmon/hwmon*"):
        if Path(h, "name").read_text().strip() == "hp":
            return sorted(glob.glob(f"{h}/fan*_input"))
    return []


class Metrics:
    FIELDS = ["t", "phase", "pkg_w", "psys_w", "cpu_temp_c", "skin_temp_c", "fan_rpm", "cpu_util",
              "gpu_busy", "gpu_mhz", "npu_busy", "npu_mhz"]

    def __init__(self, path: Path | str | None, hz: float = 10.0):
        self.path, self.dt = (Path(path) if path else None), 1.0 / hz
        self.phase = "idle"
        self.rows: list[dict] = []
        self.lat: list[tuple[float, str, float]] = []  # (t, name, ms)
        self._stop = threading.Event()
        self._thr: threading.Thread | None = None
        self._max = {k: _read(f"{v}/max_energy_range_uj") for k, v in RAPL.items()}
        self._fans = _fans()
        self.t0 = time.monotonic()
        self.power_ok = all(_read(f"{v}/energy_uj") is not None for v in RAPL.values())

    # -- raw counters
    def _snap(self) -> dict:
        s = {"t": time.monotonic()}
        for k, v in RAPL.items():
            s[k] = _read(f"{v}/energy_uj")
        s["gt_idle"] = [_read(f"{g}/gtidle/idle_residency_ms") for g in GT]
        s["gpu_mhz"] = max([_read(f"{g}/freq0/act_freq") or 0 for g in GT] or [0])
        s["npu_us"] = _read(f"{NPU}/npu_busy_time_us")
        s["npu_mhz"] = _read(f"{NPU}/npu_current_frequency_mhz")
        with open("/proc/stat") as f:
            c = [float(x) for x in f.readline().split()[1:]]
        s["cpu"] = (sum(c), c[3] + c[4])
        return s

    def _row(self, a: dict, b: dict) -> dict:
        dt = b["t"] - a["t"]
        r = {"t": round(b["t"] - self.t0, 3), "phase": self.phase}
        for k in RAPL:
            if a[k] is None or b[k] is None:
                r[f"{k}_w"] = None
            else:
                d = b[k] - a[k]
                if d < 0:
                    d += self._max[k] or 0
                r[f"{k}_w"] = round(d / 1e6 / dt, 2)
        r["cpu_temp_c"] = _temp("x86_pkg_temp")
        r["skin_temp_c"] = _temp("TCPU")
        r["fan_rpm"] = max([_read(f) or 0 for f in self._fans] or [0])
        tot, idle = b["cpu"][0] - a["cpu"][0], b["cpu"][1] - a["cpu"][1]
        r["cpu_util"] = round(1 - idle / tot, 3) if tot else None
        busy = [1 - (y - x) / 1000 / dt for x, y in zip(a["gt_idle"], b["gt_idle"]) if x is not None and y is not None]
        r["gpu_busy"] = round(min(1, max(0, max(busy))), 3) if busy else None
        r["gpu_mhz"] = b["gpu_mhz"]
        r["npu_busy"] = (round(min(1.0, (b["npu_us"] - a["npu_us"]) / 1e6 / dt), 3)
                         if a["npu_us"] is not None and b["npu_us"] is not None else None)
        r["npu_mhz"] = b["npu_mhz"]
        return r

    def _loop(self):
        f = w = None
        if self.path:
            f = self.path.open("w", newline="")
            w = csv.DictWriter(f, self.FIELDS)
            w.writeheader()
        prev = self._snap()
        while not self._stop.wait(self.dt):
            cur = self._snap()
            r = self._row(prev, cur)
            prev = cur
            self.rows.append(r)
            if w:
                w.writerow(r)
                f.flush()
        if f:
            f.close()

    # -- API
    def start(self) -> "Metrics":
        self._thr = threading.Thread(target=self._loop, name="metrics", daemon=True)
        self._thr.start()
        return self

    def stop(self):
        self._stop.set()
        if self._thr:
            self._thr.join(2)
        if self.path and self.lat:
            with (self.path.parent / "latency.csv").open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["t", "name", "ms"])
                w.writerows(self.lat)

    @contextlib.contextmanager
    def span(self, name: str):
        t = time.perf_counter()
        try:
            yield
        finally:
            self.lat.append((round(time.monotonic() - self.t0, 3), name, round((time.perf_counter() - t) * 1000, 2)))

    def mark(self) -> tuple[int, int]:
        return len(self.rows), len(self.lat)

    def summary_since(self, mark: tuple[int, int]) -> dict:
        rows, lat = self.rows[mark[0]:], self.lat[mark[1]:]
        out: dict = {}
        if rows:
            dur = len(rows) * self.dt
            for k in ("pkg_w", "psys_w"):
                v = [r[k] for r in rows if r[k] is not None]
                if v:
                    out[f"{k}_avg"] = round(sum(v) / len(v), 2)
                    out[f"{k}_max"] = round(max(v), 2)
                    out[f"{k.split('_')[0]}_j"] = round(sum(v) * self.dt, 1)
            for k in ("cpu_temp_c", "skin_temp_c", "fan_rpm"):
                v = [r[k] for r in rows if r[k] is not None]
                if v:
                    out[f"{k}_max"] = max(v)
            for k in ("gpu_busy", "npu_busy", "cpu_util"):
                v = [r[k] for r in rows if r[k] is not None]
                if v:
                    out[f"{k}_avg"] = round(sum(v) / len(v), 3)
            out["metrics_s"] = round(dur, 1)
        by: dict[str, list[float]] = {}
        for _, n, ms in lat:
            by.setdefault(n, []).append(ms)
        for n, v in by.items():
            v = sorted(v)
            out[f"lat[{n}]"] = {"n": len(v), "p50": v[len(v) // 2], "p95": v[min(len(v) - 1, int(len(v) * .95))],
                                "max": v[-1]}
        return out


if __name__ == "__main__":
    import json
    import sys

    secs = float(sys.argv[1]) if len(sys.argv) > 1 else 30
    out = sys.argv[2] if len(sys.argv) > 2 else None
    m = Metrics(out).start()
    if not m.power_ok:
        print("WARNING: RAPL energy counters not readable -> no power numbers")
    time.sleep(secs)
    m.stop()
    print(json.dumps(m.summary_since((0, 0)), indent=1))
