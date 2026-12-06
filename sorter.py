"""Brick sorting pipeline: classify -> route A/B -> run the route's policy -> home -> repeat.

Everything runs on OpenVINO: the classifier (Anomalib export, or any plug-in class) and the
policies (Physical AI Studio exports, run through the same physicalai runtime Studio uses, with
Studio's own robot + camera settings from studio_runtime/runtime.yaml).

    PY=~/hackathon/physical-ai-studio/application/backend/.venv/bin/python
    $PY sorter.py selftest                 # fake robot + fake cameras, real OpenVINO models: whole loop, no hardware
    $PY sorter.py classify                 # real cameras, no motion: print the classifier verdict on live frames
    $PY sorter.py run --cycles 1           # real robot: one full cycle
    $PY sorter.py run                      # real robot: loop until Ctrl+C or q
    $PY sorter.py run --show               # same, plus a window with each cycle's inference image
    $PY sorter.py view                     # only that window (follows the newest run; for a second terminal)
    $PY sorter.py -v run                   # also show the physicalai / camera / robot logs
    $PY sorter.py trajectory [--speed 1.5] # the recorded throw: length, release, joint speeds (no motion)
    $PY sorter.py throw [--speed 1.5]      # real robot: grip a brick you hand it, throw it, home (for tuning)
    $PY sorter.py run --speed 2.5          # the real cell with a faster throw (default: throw.speed in config.yaml)

Config: config.yaml (routes, classifier, home pose). Logs: runs/<time>/cycles.jsonl + the classified images.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import json
import logging
import os
import subprocess
import sys
import threading
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from throw import GRIPPER, GripDetector, ThrowSource, Trajectory, build_trajectory, describe, studio_datasets  # noqa: E402

log = logging.getLogger("sorter")
HERE = Path(__file__).resolve().parent


def expand(p: str | Path) -> Path:
    path = Path(p).expanduser()
    return path if path.is_absolute() else HERE / path


# --------------------------------------------------------------------------- classifiers


@dataclass
class Decision:
    route: str  # "A" or "B" (a key of config routes)
    label: str  # what the classifier said, e.g. "good" / "defective"
    score: float
    ms: float = 0.0
    view: np.ndarray | None = None  # optional: RGB picture of what the classifier saw (heatmap, boxes, ...)


def paint(text: str, d: Decision) -> str:
    """Terminal colour for a verdict: good green, defective red (other labels: route A green, route B red), bold."""
    if not sys.stdout.isatty() or os.environ.get("NO_COLOR"):
        return text
    green = {"good": True, "defective": False}.get(d.label, d.route == "A")
    return f"\033[1;{32 if green else 31}m{text}\033[0m"


class Classifier(Protocol):
    """Anything with classify(rgb uint8 HxWx3) -> Decision can be plugged in (config: classifier.type: module)."""

    def classify(self, image: np.ndarray) -> Decision: ...


def heat_overlay(image: np.ndarray, amap: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """The RGB frame with an anomaly map (0..1) blended in; normal areas stay untouched. The mask is outlined in white."""
    h, w = image.shape[:2]
    a = cv2.resize(np.clip(amap, 0, 1).astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    colour = cv2.cvtColor(cv2.applyColorMap((a * 255).astype(np.uint8), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    alpha = (0.75 * a)[..., None]
    out = (image * (1 - alpha) + colour * alpha).astype(np.uint8)
    if mask is not None and mask.any():
        m = cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
        contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, contours, -1, (255, 255, 255), 2)
    return out


def render_inference(image: np.ndarray, d: Decision, title: str = "") -> np.ndarray:
    """One RGB picture per decision: verdict bar on top, the camera frame, and the classifier's own view if it has one."""
    panels = [("camera", image)] + ([("classifier view", d.view)] if d.view is not None else [])
    h, drawn = image.shape[0], []
    for caption, panel in panels:
        panel = panel if panel.shape[0] == h else cv2.resize(panel, (round(panel.shape[1] * h / panel.shape[0]), h))
        panel = np.ascontiguousarray(panel[..., :3], np.uint8).copy()
        cv2.putText(panel, caption, (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(panel, caption, (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        drawn.append(panel)
    body = np.hstack(drawn)
    bar = np.full((44, body.shape[1], 3), 30, np.uint8)
    colour = (0, 210, 0) if d.route == "A" else (240, 60, 60)  # RGB
    text = f"{title}{d.label}  score {d.score:.2f}  ->  route {d.route}"
    cv2.putText(bar, text, (10, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.8, colour, 2, cv2.LINE_AA)
    return np.vstack([bar, body])


def roi_in_frame(roi: dict, width: int, height: int) -> tuple[int, int, int, int]:
    """A roi.json box (drawn on an image of image_width x image_height) in the pixels of a width x height frame.

    Same camera at another resolution: the picture is scaled to cover the frame and centred. RealSense colour at
    640x480 is the 1280x720 picture scaled by 2/3 with the left and right 160 px cut off, which is this rule.
    """
    rw, rh = roi["image_width"], roi["image_height"]
    k = max(width / rw, height / rh)
    (x1, y1), (x2, y2) = roi["top_left"], roi["bottom_right"]
    box = [(x1 - rw / 2) * k + width / 2, (y1 - rh / 2) * k + height / 2,
           (x2 - rw / 2) * k + width / 2, (y2 - rh / 2) * k + height / 2]
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(x2, width), min(y2, height)
    if x2 - x1 < 8 or y2 - y1 < 8:
        raise ValueError(f"ROI {roi} is outside a {width}x{height} frame")
    return x1, y1, x2, y2


class AnomalibClassifier:
    """Anomalib OpenVINO export (model.xml with pred_score / pred_label outputs), plain OpenVINO, no Anomalib install.

    The exported graph normalises the image and applies the threshold picked at training time. A model with a fixed
    input size gets the image resized to it; one with a free input size resizes inside the graph.

    roi: the part of the camera frame the model was trained on. "auto" (default) = roi.json next to the model, if
    there is one; a path to such a file; [x1, y1, x2, y2] in pixels of the classifier camera; or false = whole frame.
    """

    def __init__(self, model: str, device: str = "CPU", routes: dict | None = None, threshold: float | None = None,
                 roi: Any = "auto"):
        import openvino as ov

        path = expand(model)
        self.compiled = ov.Core().compile_model(str(path), device)
        self.outputs = {name for o in self.compiled.outputs for name in o.names}
        self.routes = routes or {"good": "A", "defective": "B"}
        self.threshold = threshold  # optional override of the exported threshold (on pred_score)
        shape = self.compiled.input(0).partial_shape  # N, 3, H, W
        self.size = (shape[3].get_length(), shape[2].get_length()) if shape[2].is_static and shape[3].is_static else None
        if roi == "auto":
            roi = path.with_name("roi.json") if path.with_name("roi.json").is_file() else None
        if isinstance(roi, (str, Path)):
            roi = json.loads(expand(roi).read_text())
        self.roi = roi or None  # dict (roi.json), [x1, y1, x2, y2], or None
        self._boxes: dict = {}
        roi_text = [self.roi["top_left"], self.roi["bottom_right"]] if isinstance(self.roi, dict) else self.roi
        short = path.parents[2].name if path.parent.name == "openvino" and len(path.parents) > 2 else path.name
        log.debug("classifier model: %s", path)
        log.info("classifier %s on %s (input %s, roi %s)", short, device,
                 "%dx%d" % self.size if self.size else "any size",
                 f"{roi_text} of {self.roi['image_width']}x{self.roi['image_height']}" if isinstance(self.roi, dict)
                 else roi_text or "whole frame")

    def box(self, image: np.ndarray) -> tuple[int, int, int, int] | None:
        """The ROI in this frame's pixels (x1, y1, x2, y2), or None for the whole frame."""
        if self.roi is None:
            return None
        h, w = image.shape[:2]
        if (w, h) not in self._boxes:
            self._boxes[w, h] = roi_in_frame(self.roi, w, h) if isinstance(self.roi, dict) else tuple(map(int, self.roi))
        return self._boxes[w, h]

    def classify(self, image: np.ndarray) -> Decision:
        box = self.box(image)
        crop = image if box is None else image[box[1]:box[3], box[0]:box[2]]
        feed = crop
        if self.size is not None and (crop.shape[1], crop.shape[0]) != self.size:
            shrink = crop.shape[1] > self.size[0]
            feed = cv2.resize(crop, self.size, interpolation=cv2.INTER_AREA if shrink else cv2.INTER_CUBIC)
        x = feed.astype(np.float32).transpose(2, 0, 1)[None] / 255.0
        t = time.perf_counter()
        out = self.compiled(x)
        ms = (time.perf_counter() - t) * 1000
        score = float(np.asarray(out["pred_score"]).squeeze())
        bad = score >= self.threshold if self.threshold is not None else bool(np.asarray(out["pred_label"]).squeeze())
        label = "defective" if bad else "good"
        view = None
        if "anomaly_map" in self.outputs:
            mask = np.asarray(out["pred_mask"]).squeeze() if "pred_mask" in self.outputs else None
            heat = heat_overlay(crop, np.asarray(out["anomaly_map"]).squeeze(), mask)
            if box is None:
                view = heat
            else:  # the whole frame, dimmed outside the ROI, so it is clear where the model looked
                view = (image * 0.55).astype(np.uint8)
                view[box[1]:box[3], box[0]:box[2]] = heat
                cv2.rectangle(view, (box[0] - 1, box[1] - 1), (box[2], box[3]), (255, 220, 0), 1)
        return Decision(self.routes[label], label, score, ms, view)


class ManualClassifier:
    """Asks on the terminal. For testing the robot side before a real classifier exists."""

    def __init__(self, routes: dict | None = None, **_: Any):
        self.routes = routes or {"a": "A", "b": "B"}

    def classify(self, image: np.ndarray) -> Decision:
        while True:
            key = input(f"route? {sorted(self.routes)} > ").strip().lower()
            if key in self.routes:
                return Decision(self.routes[key], key, 1.0)


class FixedClassifier:
    """Always the same route, or alternating with sequence: [A, B]. For selftests."""

    def __init__(self, sequence: list[str] | None = None, **_: Any):
        self.sequence, self.i = sequence or ["A"], 0

    def classify(self, image: np.ndarray) -> Decision:
        route = self.sequence[self.i % len(self.sequence)]
        self.i += 1
        return Decision(route, f"fixed-{route}", 1.0)


def load_classifier(cfg: dict) -> Classifier:
    cfg = dict(cfg)
    kind = cfg.pop("type")
    for key in ("camera", "votes"):
        cfg.pop(key, None)
    if kind == "anomalib":
        return AnomalibClassifier(**cfg)
    if kind == "manual":
        return ManualClassifier(**cfg)
    if kind == "fixed":
        return FixedClassifier(**cfg)
    if kind == "module":  # the colleague's classifier: module: path/to/file.py:ClassName, other keys -> __init__
        path, cls = cfg.pop("module").rsplit(":", 1)
        spec = importlib.util.spec_from_file_location("user_classifier", expand(path))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return getattr(mod, cls)(**cfg)
    raise ValueError(f"unknown classifier type {kind!r}")


# --------------------------------------------------------------------------- action sources (moves)


METRICS = None  # metrics.Metrics of the running cell: power / temps sampled in a thread + inference timings


def span(name: str):
    return METRICS.span(name) if METRICS is not None else contextlib.nullcontext()


def set_phase(phase: str):
    if METRICS is not None:
        METRICS.phase = phase


class KeepOpen:
    """Wraps an InferenceModel so the runtime's per-run close() does not unload it between cycles. Also times every
    policy inference step (-> latency.csv, per-cycle p50/p95 in cycles.jsonl)."""

    def __init__(self, model, label: str = "policy"):
        self._model = model
        self.label = label

    def predict_action_chunk(self, *a, **k):
        with span(self.label):
            return self._model.predict_action_chunk(*a, **k)

    def close(self) -> None:  # the runtime calls this after every run(); the real close is close_for_real()
        pass

    def close_for_real(self) -> None:
        self._model.close()

    def __getattr__(self, name):
        return getattr(self._model, name)


class HomeSource:
    """Moves linearly from wherever the arm is to a pose (home, unless told otherwise) over duration_s, then holds."""

    def __init__(self, home: np.ndarray, duration_s: float, fps: float):
        self.home, self.steps = np.asarray(home, np.float32), max(int(duration_s * fps), 1)

    def connect(self, *, bus, session_id) -> None:
        self.start, self.i = None, 0

    def update(self, robot_state, camera_frames, step) -> np.ndarray:
        if self.start is None:
            self.start = np.asarray(robot_state.joint_positions, np.float32).copy()
        self.i = min(self.i + 1, self.steps)
        t = self.i / self.steps
        return self.start * (1 - t) + self.home * t

    def disconnect(self) -> None:
        pass


class EpisodeWatch:
    """Wraps a policy source. Watches for the grip (GripDetector) and, if given `after_grip` (a ThrowSource), hands
    the arm to it the moment the brick is held. Done when the arm has left home and come back (the demos end at
    home), or when the take-over has finished. Usable as the runtime's stop_event (is_set()).

    Every tick is recorded in `trace` (seconds, measured joints, commanded joints) for the cycle's log.
    """

    def __init__(self, source, home: np.ndarray, leave: float, back: float, hold_s: float, fps: float,
                 grip: GripDetector | None = None, after_grip: ThrowSource | None = None, timeout_s: float | None = None,
                 after_place_back: float | None = 30.0, place_open: float = 15.0):
        self.source, self.home, self.fps = source, np.asarray(home, np.float32), fps
        self.timeout_s = timeout_s  # wall clock, for the policy; a throw that has started always finishes
        # Placed = gripped, then the gripper commanded open. After that, the first time the arm is within
        # after_place_back of home the policy is done (policies like pi05_pnp3 go straight for another pick).
        self.after_place_back, self.place_open = after_place_back, place_open
        self.leave, self.back, self.hold_ticks = leave, back, max(int(hold_s * fps), 1)
        self.grip, self.after_grip = grip, after_grip
        self._done = threading.Event()

    def connect(self, *, bus, session_id) -> None:
        self.left, self.near, self.max_dist, self.ticks = False, 0, 0.0, 0
        self.takeover, self.grip_s, self.end_reason, self.placed_s = None, None, None, None
        self.t0 = None
        self.announced = False
        self.trace: list[tuple[float, np.ndarray, np.ndarray]] = []
        if self.grip is not None:
            self.grip.reset()
        self._done.clear()
        self.source.connect(bus=bus, session_id=session_id)

    def update(self, robot_state, camera_frames, step) -> np.ndarray:
        q = np.asarray(robot_state.joint_positions, np.float32)
        self.ticks += 1
        now = time.monotonic()
        self.t0 = now if self.t0 is None else self.t0
        ann = getattr(self.after_grip, "announcer", None)  # announce.at: policy -> offset_s after the policy starts
        if ann is not None and ann.at == "policy" and not self.announced and now - self.t0 >= ann.offset_s:
            self.announced = True
            ann.fire()
        if self.takeover is not None:
            a = self.takeover.update()
            if self.takeover.done:
                self.end_reason = "thrown"
                self._done.set()
        else:
            dist = float(np.max(np.abs(q[:5] - self.home[:5])))  # body joints; the gripper may end open or closed
            self.max_dist = max(self.max_dist, dist)
            if dist > self.leave:
                self.left = True
            self.near = self.near + 1 if (self.left and dist < self.back) else 0
            if self.near >= self.hold_ticks and not self._done.is_set():
                self.end_reason = "returned_home"
                self._done.set()
            if (self.placed_s is not None and self.after_place_back is not None and dist < self.after_place_back
                    and not self._done.is_set()):
                self.end_reason = "placed_and_back"
                self._done.set()
            if self.timeout_s is not None and now - self.t0 > self.timeout_s and not self._done.is_set():
                self.end_reason = "timeout"
                self._done.set()
            a = np.asarray(self.source.update(robot_state, camera_frames, step), np.float32)
            if (self.grip is not None and self.grip.gripped and self.placed_s is None
                    and float(a[GRIPPER]) > self.place_open):
                self.placed_s = self.ticks / self.fps
            if self.grip is not None and self.grip.update(float(a[GRIPPER]), float(q[GRIPPER])):
                self.grip_s = self.ticks / self.fps
                log.info("  brick gripped after %.1f s (jaws %.1f apart)%s", self.grip_s, self.grip.jaw,
                         " -> throw" if self.after_grip is not None else "")
                if self.after_grip is not None:
                    self.after_grip.start(q, float(a[GRIPPER]))
                    self.takeover = self.after_grip
                    a = self.takeover.update()
        self.trace.append((self.ticks / self.fps, q.copy(), np.asarray(a, np.float32).copy()))
        return a

    def info(self) -> dict:
        out: dict[str, Any] = {"max_dist_from_home": round(self.max_dist, 1), "grip_s": None}
        if self.placed_s is not None:
            out["placed_s"] = round(self.placed_s, 2)
        if self.grip is not None and self.grip.gripped:
            out.update(grip_s=round(self.grip_s, 2), grip_jaw=round(self.grip.jaw, 1))
        if self.takeover is not None:
            t = self.takeover
            out.update(throw_approach_s=round(t.approach_s, 2), throw_release_s=round(self.grip_s + t.release_at / self.fps, 2))
        return out

    def save_trace(self, path: Path) -> None:
        if self.trace:
            np.savez_compressed(path, t=np.array([x[0] for x in self.trace]), measured=np.stack([x[1] for x in self.trace]),
                                commanded=np.stack([x[2] for x in self.trace]))

    def disconnect(self) -> None:
        self.source.disconnect()

    def is_set(self) -> bool:
        return self._done.is_set()


class Switch:
    """One action source slot for the runtime; the pipeline selects what drives the arm next."""

    def __init__(self):
        self.current = None

    def select(self, source) -> None:
        self.current = source

    def connect(self, *, bus, session_id) -> None:
        self.current.connect(bus=bus, session_id=session_id)

    def update(self, robot_state, camera_frames, step) -> np.ndarray:
        return self.current.update(robot_state, camera_frames, step)

    def disconnect(self) -> None:
        if self.current is not None:
            self.current.disconnect()


@dataclass
class Route:
    name: str
    policy_name: str
    policy: Path
    task: str | None
    timeout_s: float
    device: str
    note: str = ""
    after_grip: str | None = None  # "throw": the recorded throw takes over once the brick is held; "on_demand": only
                                   # for cycles where it was armed at the prompt (t + Enter)
    throw_source: Any = None
    source: Any = None
    model: Any = None


def resolve_route(name: str, rcfg: dict, cfg: dict) -> tuple[str, dict]:
    """Route settings = the named policy's settings, overridden by the route's own settings, overridden by the
    policy's settings for this route (policies.<p>.routes.<name>: e.g. a per-route task prompt for a policy trained
    on several tasks)."""
    pname = rcfg.get("policy") or cfg["policy"]
    if pname not in cfg["policies"]:
        raise SystemExit(f"unknown policy {pname!r}; known: {', '.join(cfg['policies'])}")
    pcfg = cfg["policies"][pname]
    base = {k: v for k, v in pcfg.items() if k != "routes"}
    per_route = (pcfg.get("routes") or {}).get(name) or {}
    merged = {**base, **{k: v for k, v in rcfg.items() if k != "policy"}, **per_route}
    return pname, merged


def build_route(name: str, pname: str, cfg: dict, home, watch_cfg: dict, fps: float, models: dict,
                grip_cfg: dict | None = None, throw: tuple[Trajectory, dict] | None = None) -> Route:
    from physicalai.inference import InferenceModel
    from physicalai.runtime import ChunkedActionQueue, LerpSmoother, PolicySource, SyncExecution

    r = Route(name, pname, expand(cfg["export"]), cfg.get("task"), float(cfg.get("timeout_s", 25)),
              cfg.get("device", "GPU"), cfg.get("note", ""), cfg.get("after_grip"))
    if not (r.policy / "manifest.json").is_file():
        raise SystemExit(f"policy {pname}: no OpenVINO export at {r.policy} (manifest.json missing)")
    key = (str(r.policy), r.device)
    if key not in models:  # routes sharing one export share one compiled model
        print(f"loading policy {pname} on {r.device} (compiling, takes a while) ...", flush=True)
        t0 = time.monotonic()
        models[key] = KeepOpen(InferenceModel(r.policy, backend="openvino", device=r.device),
                               f"policy:{pname}@{r.device}")
        log.debug("policy %s ready in %.1f s: %s", pname, time.monotonic() - t0, r.policy)
    r.model = models[key]
    # Same execution / queue / smoother as Studio's runtime.yaml.
    policy = PolicySource(model=r.model, execution=SyncExecution(request_threshold=0.5),
                          action_queue=ChunkedActionQueue(smoother=LerpSmoother()), task=r.task)
    takeover = None
    if r.after_grip in ("throw", "on_demand") and throw is not None:
        traj, tcfg = throw
        r.throw_source = ThrowSource(traj, tcfg.get("approach_speed", 60), tcfg.get("settle_s", 0.3),
                                 announce=tcfg.get("announce"))
        takeover = r.throw_source if r.after_grip == "throw" else None
    elif r.after_grip in ("throw", "on_demand"):
        r.after_grip = None
    elif r.after_grip:
        raise SystemExit(f"route {name}: unknown after_grip {r.after_grip!r} (known: throw, on_demand)")
    grip = GripDetector(fps=fps, **(grip_cfg or {}))
    r.source = EpisodeWatch(policy, home, fps=fps, grip=grip, after_grip=takeover, timeout_s=r.timeout_s, **watch_cfg)
    return r


def load_throw(cfg: dict, fps: float, speed: float | None = None, strict: bool = False) -> tuple[Trajectory, dict] | None:
    """The configured throw, or None if none is configured. A configured throw that is not usable (too fast, dataset
    missing, ...) stops the program when `strict`, else it is a warning and None."""
    tcfg = dict(cfg.get("throw") or {})
    if not tcfg.get("dataset"):
        return None
    try:
        traj = build_trajectory(tcfg, fps, cfg.get("grip"), speed)
    except (LookupError, ValueError) as e:
        if strict:
            raise SystemExit(f"throw not usable: {e}\nNothing moved. Pick a lower --speed (or fix `throw:` in config.yaml).")
        print(f"WARNING throw not usable: {e}")
        return None
    print("throw: " + describe(traj, float(tcfg.get("max_joint_speed", 250))).replace("\n", "\n       "))
    return traj, tcfg


# --------------------------------------------------------------------------- hardware


def load_studio_hardware(runtime_yaml: Path):
    """Robot + cameras exactly as Studio configured them (Studio: Models -> download export with environment)."""
    from jsonargparse import ArgumentParser
    from physicalai.capture.camera import Camera
    from physicalai.robot.interface import Robot

    doc = yaml.safe_load(runtime_yaml.read_text())["init_args"]
    p = ArgumentParser()
    p.add_argument("--robot", type=Robot)
    p.add_argument("--cameras", type=dict[str, Camera])
    obj = p.instantiate(p.parse_object({"robot": doc["robot"], "cameras": doc["cameras"]}))
    return obj.robot, dict(obj.cameras), float(doc.get("fps", 30.0))


@dataclass
class FakeObs:
    joint_positions: np.ndarray
    timestamp: float
    sensor_data: dict | None = None
    images: dict | None = None

    @property
    def state(self) -> np.ndarray:
        return self.joint_positions


class FakeRobot:
    """Follows every command exactly. Records the commands for checks.

    brick_jaw: simulate a brick of that width between the jaws: when the open gripper closes, the jaws stop there
    until it opens again (re-grasps allowed). `releases` lists the command indexes at which it was let go.
    """

    joint_names = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
    device_ids = ("fake",)

    def __init__(self, start, brick_jaw: float | None = None):
        self.q = np.asarray(start, np.float32).copy()
        self.sent: list[np.ndarray] = []
        self._on = False
        self.brick_jaw, self.holding, self.releases = brick_jaw, False, []

    def connect(self):
        self._on = True

    def disconnect(self):
        self._on = False

    def is_connected(self):
        return self._on

    def get_observation(self):
        return FakeObs(self.q.copy(), time.monotonic())

    def send_action(self, action, *, goal_time=0.1):
        q = np.asarray(action, np.float32).copy()
        if self.brick_jaw is not None:
            cmd = q[GRIPPER]
            if not self.holding and self.q[GRIPPER] >= self.brick_jaw > cmd:
                self.holding = True  # closed onto the brick
            elif self.holding and cmd > self.brick_jaw + 2:
                self.holding = False
                self.releases.append(len(self.sent))
            if self.holding:
                q[GRIPPER] = self.brick_jaw
        self.q = q
        self.sent.append(np.asarray(action, np.float32).copy())


class FakeCamera:
    """Serves images from a list of files (cycling), or black frames."""

    def __init__(self, files: list[Path] | None = None, size=(480, 640)):
        self.files, self.size, self.i = files or [], size, 0
        self.current: Path | None = None
        self.served: list[Path] = []

    def connect(self, timeout: float = 5.0):
        pass

    def disconnect(self):
        pass

    def is_connected(self):
        return True

    def next_image(self):
        self.current = self.files[self.i % len(self.files)]
        self.served.append(self.current)
        self.i += 1

    def read_latest(self):
        from physicalai.capture.frame import Frame

        if self.files:
            if self.current is None:
                self.next_image()
            data = cv2.cvtColor(cv2.imread(str(self.current)), cv2.COLOR_BGR2RGB)
        else:
            data = np.zeros((*self.size, 3), np.uint8)
        return Frame(data=data, timestamp=time.monotonic(), sequence=self.i)

    read = read_latest


class OpenCVCamera:
    """A classifier camera that is not one of the policy's cameras (e.g. a third USB camera)."""

    def __init__(self, device: int | str, width=640, height=480):
        self.device, self.width, self.height, self.cap = device, width, height, None

    def connect(self, timeout: float = 5.0):
        self.cap = cv2.VideoCapture(self.device, cv2.CAP_V4L2)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        if not self.cap.isOpened():
            raise RuntimeError(f"cannot open camera {self.device} (in use by Studio?)")

    def disconnect(self):
        if self.cap is not None:
            self.cap.release()

    def read_latest(self):
        from physicalai.capture.frame import Frame

        for _ in range(3):  # drop buffered frames: we want the scene now
            self.cap.grab()
        ok, frame = self.cap.read()
        if not ok:
            raise RuntimeError(f"camera {self.device} returned no frame")
        return Frame(data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), timestamp=time.monotonic(), sequence=0)


# --------------------------------------------------------------------------- the cell


@dataclass
class Cell:
    cfg: dict
    robot: Any
    policy_cameras: dict
    classifier_camera: Any
    classifier: Classifier
    fps: float
    out: Path
    dry_run: bool = False  # classify and log, never move
    routes: dict = field(default_factory=dict)
    counts: Counter = field(default_factory=Counter)

    def __post_init__(self):
        from physicalai.runtime import RobotRuntime

        self.home = np.asarray(self.cfg["home"]["pose"], np.float32)
        models: dict = {}
        resolved = {name: resolve_route(name, rcfg or {}, self.cfg) for name, rcfg in self.cfg["routes"].items()}
        wants_throw = any(m.get("after_grip") in ("throw", "on_demand") for _, m in resolved.values())
        # Strict: a configured throw that can't run must not silently turn route B into "place in the bowl".
        throw = load_throw(self.cfg, self.fps, strict=True) if wants_throw else None
        if wants_throw and throw is None:
            print("WARNING no throw recorded / configured (config `throw:`): routes with after_grip: throw run the "
                  "policy to the end (into the bowl)")
        for name, (pname, merged) in resolved.items():
            self.routes[name] = build_route(name, pname, merged, self.home, self.cfg["episode_end"], self.fps, models,
                                            self.cfg.get("grip"), throw)
        self.models = models
        self.switch = Switch()
        self.runtime = RobotRuntime(robot=self.robot, action_source=self.switch, fps=self.fps, cameras=self.policy_cameras)
        self.out.mkdir(parents=True, exist_ok=True)
        self.log_file = (self.out / "cycles.jsonl").open("a")
        self.ask = False
        self.unseen = False  # --unseen: objects not in the training data; the name is asked per cycle
        self.throw_armed = False  # t + Enter at the prompt: the next defective brick is thrown (after_grip: on_demand)
        global METRICS
        from metrics import Metrics
        METRICS = Metrics(self.out / "metrics.csv", hz=float(self.cfg.get("metrics_hz", 10))).start()
        if not METRICS.power_ok:
            print("WARNING power counters not readable (no power numbers): "
                  "sudo chmod a+r /sys/class/powercap/intel-rapl:*/energy_uj")

    # -- lifecycle
    def connect(self):
        self.runtime.connect()  # robot + policy cameras
        if self.classifier_camera is not None and self.classifier_camera not in self.policy_cameras.values():
            self.classifier_camera.connect()

    def close(self):
        try:
            if self.classifier_camera is not None and self.classifier_camera not in self.policy_cameras.values():
                self.classifier_camera.disconnect()
            self.runtime.disconnect()  # the follower keeps torque on and holds its pose
        finally:
            for m in self.models.values():
                m.close_for_real()
            self.log_file.close()
            global METRICS
            if METRICS is not None:
                METRICS.stop()
                METRICS = None

    # -- steps
    def go_home(self) -> str:
        set_phase("home")
        self.switch.select(HomeSource(self.home, self.cfg["home"]["duration_s"], self.fps))
        self.runtime.run(duration_s=self.cfg["home"]["duration_s"] + 0.5)
        return self.runtime.last_run_reason

    def classify(self) -> tuple[Decision, np.ndarray, str]:
        """Majority vote over `votes` frames. Returns the decision, the frame it shows, and the tally ("3/3")."""
        set_phase("classify")
        votes = int(self.cfg["classifier"].get("votes", 3))
        shots = []
        for _ in range(votes):
            image = self.classifier_camera.read_latest().data
            with span(f"classifier@{self.cfg['classifier'].get('device', 'GPU')}"):
                shots.append((self.classifier.classify(image), image))
            time.sleep(0.05)
        route = Counter(d.route for d, _ in shots).most_common(1)[0][0]
        best = [(d, im) for d, im in shots if d.route == route]
        last, image = best[-1]  # the picture is the latest frame that voted with the majority
        d = Decision(route, last.label, float(np.mean([x.score for x, _ in best])),
                     float(np.mean([x.ms for x, _ in shots])), last.view)
        return d, image, f"{len(best)}/{len(shots)}"

    def run_route(self, route: Route, trace: Path | None = None) -> tuple[str, float, dict]:
        set_phase(f"policy_{route.name}")
        self.switch.select(route.source)  # connect() at the start of run() resets the policy's queue + state
        t = time.perf_counter()
        route.source.timeout_s = route.timeout_s  # the watch times out the policy (wall clock), not the throw
        self.runtime.run(duration_s=None, stop_event=route.source)
        secs = time.perf_counter() - t
        reason = self.runtime.last_run_reason
        outcome = route.source.end_reason if reason == "stop_requested" and route.source.end_reason else reason
        if trace is not None:
            route.source.save_trace(trace)
        return outcome, secs, route.source.info()

    def cycle(self, i: int) -> dict:
        rec: dict[str, Any] = {"cycle": i, "time": time.strftime("%H:%M:%S")}
        mark, t_cycle = (METRICS.mark() if METRICS is not None else None), time.perf_counter()
        d, image, tally = self.classify()
        img_path = self.out / f"cycle_{i:03d}_{d.route}_{d.label}.jpg"
        cv2.imwrite(str(img_path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        inf_path = self.out / f"cycle_{i:03d}_{d.route}_{d.label}_inference.jpg"
        tmp_path = self.out / f"cycle_{i:03d}.tmp.jpg"  # written whole, then renamed: the viewer never reads half a file
        cv2.imwrite(str(tmp_path), cv2.cvtColor(render_inference(image, d, f"cycle {i}:  "), cv2.COLOR_RGB2BGR))
        tmp_path.replace(inf_path)
        rec.update(route=d.route, label=d.label, score=round(d.score, 3), votes=tally, classify_ms=round(d.ms, 1),
                   image=img_path.name, inference_image=inf_path.name)
        route = self.routes[d.route]
        rec.update(policy=route.policy_name, task=route.task)
        print(f"[cycle {i}] {paint(f'{d.label.upper()} -> route {d.route}', d)} "
              f"(score {d.score:.2f}, votes {tally}, {d.ms:.0f} ms): {route.note or route.task}")
        log.debug("inference image: %s", inf_path)
        if self.dry_run:
            rec["outcome"] = "dry_run"
        else:
            if route.after_grip == "on_demand":  # throw only when armed at the prompt; disarms once used
                use = self.throw_armed and route.throw_source is not None
                route.source.after_grip = route.throw_source if use else None
                if use:
                    self.throw_armed = False
                    rec["throw"] = True
                    print(f"[cycle {i}] throw armed: pick, then throw")
            outcome, secs, extra = self.run_route(route, self.out / f"cycle_{i:03d}_move.npz")
            rec.update(outcome=outcome, move_s=round(secs, 1), **extra)
            grip = f", gripped at {extra['grip_s']:.1f} s" if extra.get("grip_s") is not None else ", no grip detected"
            print(f"[cycle {i}] move {outcome.replace('_', ' ')} after {secs:.1f} s{grip}")
            if outcome == "interrupted":
                self._write(rec)
                raise KeyboardInterrupt
            home_reason = self.go_home()
            rec["home"] = home_reason
            if home_reason == "interrupted":
                self._write(rec)
                raise KeyboardInterrupt
        set_phase("idle")
        rec["cycle_s"] = round(time.perf_counter() - t_cycle, 1)
        if mark is not None:
            rec["hw"] = METRICS.summary_since(mark)
            hw = rec["hw"]
            pol = next((v for k, v in hw.items() if k.startswith("lat[policy")), None)
            print(f"[cycle {i}] {rec['cycle_s']:.1f} s"
                  + (f", policy {pol['n']} steps p50 {pol['p50']:.0f} ms p95 {pol['p95']:.0f} ms" if pol else "")
                  + (f", pkg {hw['pkg_w_avg']:.1f} W avg / {hw['pkg_j']:.0f} J" if "pkg_w_avg" in hw else "")
                  + (f", platform {hw['psys_w_avg']:.1f} W" if "psys_w_avg" in hw else "")
                  + (f", CPU max {hw['cpu_temp_c_max']:.0f} C" if "cpu_temp_c_max" in hw else ""))
        if self.ask:
            self.ask_truth(rec)
        self.counts[d.route] += 1
        self._write(rec)
        return rec

    def ask_truth(self, rec: dict):
        """Ground truth for the report: was the brick red (= good)? did the move succeed?"""
        while True:
            a = input("  truth? brick r=red / o=other colour, then s=sorted ok / f=failed  (e.g. 'r s', Enter=skip) > "
                      ).strip().lower().split()
            if not a:
                return
            if len(a) == 2 and a[0] in ("r", "o") and a[1] in ("s", "f"):
                rec["truth"] = "good" if a[0] == "r" else "defective"
                rec["classified_ok"] = rec["truth"] == rec["label"]
                rec["success"] = a[1] == "s"
                if self.unseen:
                    last = getattr(self, "_last_object", "")
                    obj = input(f"  unseen object? (name, Enter = {last or 'none'}) > ").strip() or last
                    if obj:
                        self._last_object = obj
                        rec["object"], rec["unseen"] = obj, True
                return
            print("  e.g. 'r s' or 'o f'")

    def _write(self, rec: dict):
        self.log_file.write(json.dumps(rec) + "\n")
        self.log_file.flush()

    def loop(self, cycles: int | None, wait: str, between=None):
        i = 0
        while cycles is None or i < cycles:
            set_phase("idle")
            if wait == "enter":
                can_throw = any(r.after_grip == "on_demand" and r.throw_source is not None
                                for r in self.routes.values())
                while True:
                    if not can_throw:
                        prompt = "Place a brick, then Enter (q + Enter to stop) > "
                    elif self.throw_armed:
                        prompt = "[THROW ARMED] Place a brick, then Enter (t = disarm, q = stop) > "
                    else:
                        prompt = "Place a brick, then Enter (t = throw the next defective, q = stop) > "
                    key = input("\n" + prompt).strip().lower()
                    if key == "t" and can_throw:
                        self.throw_armed = not self.throw_armed
                        print("  throw armed: the next brick classified defective is thrown" if self.throw_armed
                              else "  throw disarmed")
                        continue
                    break
                if key == "q":
                    break
            if between is not None:
                between()
            self.cycle(i)
            i += 1
        counts = ", ".join(f"{k}: {v}" for k, v in sorted(self.counts.items())) or "nothing sorted"
        print(f"done ({counts}). Log and images: {self.out.relative_to(HERE) if self.out.is_relative_to(HERE) else self.out}")


# --------------------------------------------------------------------------- commands


def make_cell(cfg: dict, args, fake: bool) -> Cell:
    out = expand(cfg.get("runs_dir", "runs")) / (time.strftime("%Y%m%d_%H%M%S") + ("_selftest" if fake else ""))
    ccfg = cfg["classifier"]
    if fake:
        files = sorted(f for f in expand(cfg["selftest"]["images"]).glob("*/*") if f.suffix.lower() in (".png", ".jpg"))
        if not files:
            raise SystemExit(f"selftest: no images in {expand(cfg['selftest']['images'])}/<folder>/")
        rng = np.random.default_rng(0)
        files = list(rng.permutation(files))
        robot = FakeRobot(cfg["home"]["pose"])
        cams = {name: FakeCamera() for name in cfg["selftest"]["policy_cameras"]}
        ccam = FakeCamera(files)
        fps = 30.0
    else:
        robot, cams, fps = load_studio_hardware(expand(cfg["studio_runtime"]))
        cam = ccfg.get("camera", "overview")
        if isinstance(cam, str) and cam in cams:
            ccam = cams[cam]
        else:
            ccam = OpenCVCamera(int(cam) if str(cam).isdigit() else cam)
    classifier = load_classifier(ccfg)
    return Cell(cfg, robot, cams, ccam, classifier, fps, out, dry_run=getattr(args, "dry_run", False))


def latest_inference_image(folder: Path, recursive: bool) -> Path | None:
    files = list(folder.glob("*/cycle_*_inference.jpg" if recursive else "cycle_*_inference.jpg"))
    return max(files, key=lambda f: f.stat().st_mtime, default=None)


def cmd_view(cfg: dict, args) -> int:
    """A window that always shows the newest inference image. Its own process, so it never slows the arm's loop."""
    folder, recursive = (Path(args.dir), False) if args.dir else (expand(cfg.get("runs_dir", "runs")), True)
    win, shown = "sorter: classifier inference (q to close)", None
    os.environ["XDG_SESSION_TYPE"] = "x11"  # OpenCV's Qt runs on X11 (XWayland) anyway; this stops its warning
    cv2.namedWindow(win, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    wait = np.full((240, 640, 3), 30, np.uint8)
    cv2.putText(wait, "waiting for the first cycle ...", (20, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (200, 200, 200), 2)
    cv2.imshow(win, wait)
    try:
        while True:
            newest = latest_inference_image(folder, recursive)
            key = (newest, newest.stat().st_mtime) if newest else None
            if key is not None and key != shown:
                frame = cv2.imread(str(newest))
                if frame is not None:
                    if shown is None:
                        cv2.resizeWindow(win, frame.shape[1], frame.shape[0])
                    cv2.imshow(win, frame)
                    shown = key
            if cv2.waitKey(150) & 0xFF == ord("q") or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                break
            if args.parent and not Path(f"/proc/{args.parent}").exists():  # the run that opened us is gone
                break
    except KeyboardInterrupt:
        pass
    cv2.destroyAllWindows()
    return 0


def start_viewer(out: Path, config: str) -> subprocess.Popen:
    """Opens the inference window for one run (see cmd_view). Ctrl+C in the terminal does not reach it."""
    out.mkdir(parents=True, exist_ok=True)
    return subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--config", config, "view",
                             "--dir", str(out), "--parent", str(os.getpid())],
                            stdin=subprocess.DEVNULL, start_new_session=True)


def stop_viewer(viewer: subprocess.Popen | None, linger_s: float = 0.0) -> None:
    if viewer is None or viewer.poll() is not None:
        return
    time.sleep(linger_s)  # leave the last picture up for a moment
    viewer.terminate()


def cmd_selftest(cfg: dict, args) -> int:
    """Whole loop with fake hardware and the real OpenVINO models; checks the routing and the logs."""
    for name in cfg["routes"]:
        cfg["routes"][name] = {**(cfg["routes"][name] or {}), "timeout_s": args.timeout}
    cfg["home"]["duration_s"] = 0.5
    cell = make_cell(cfg, args, fake=True)
    ok = True
    viewer = start_viewer(cell.out, args.config) if args.show else None
    try:
        cell.connect()
        cell.go_home()
        cell.loop(args.cycles, wait="none", between=cell.classifier_camera.next_image)
    finally:
        cell.close()
        stop_viewer(viewer, linger_s=2.0)
    recs = [json.loads(line) for line in (cell.out / "cycles.jsonl").read_text().splitlines()]
    mapping = cfg["classifier"].get("routes", {"good": "A", "defective": "B"})
    print("\n--- selftest checks")
    for r in recs:
        truth = cell.classifier_camera.served[r["cycle"]].parent.name
        known = truth in mapping  # a good/ or defective/ folder; anything else has no expected verdict
        mark = ("OK  " if r["label"] == truth else "MISS") if known else "    "
        truth = truth if known else "?"
        ok &= r["route"] == mapping.get(r["label"], r["route"])
        shown = paint(f"{r['label']:9s}", Decision(r["route"], r["label"], r["score"]))
        print(f"cycle {r['cycle']}: true {truth:9s} classified {shown} {mark} "
              f"route {r['route']} move {r.get('outcome')} {r.get('move_s')} s home {r.get('home')}")
        ok &= r.get("home") == "duration_elapsed"
        ok &= (cell.out / r["image"]).is_file() and (cell.out / r["inference_image"]).is_file()
    final = np.max(np.abs(cell.robot.q[:5] - cell.home[:5]))
    print(f"arm ends {final:.2f} from home (body joints); commands sent: {len(cell.robot.sent)}")
    ok &= final < 1.0 and len(recs) == args.cycles
    ok &= selftest_grip_and_throw(cfg)
    print("SELFTEST", "PASSED" if ok else "FAILED", "| log:", cell.out)
    return 0 if ok else 1


class ReplaySource:
    """Plays the recorded actions of a demo episode, as if a policy produced them."""

    def __init__(self, actions: np.ndarray):
        self.actions = actions

    def connect(self, *, bus, session_id) -> None:
        self.i = 0

    def update(self, robot_state, camera_frames, step) -> np.ndarray:
        a = self.actions[min(self.i, len(self.actions) - 1)]
        self.i += 1
        return a.copy()

    def disconnect(self) -> None:
        pass


def drive(robot: FakeRobot, source, ticks: int) -> None:
    """Steps a source against the fake robot as fast as possible (the runtime's loop without its 30 Hz clock)."""
    source.connect(bus=None, session_id="selftest")
    for step in range(ticks):
        robot.send_action(source.update(robot.get_observation(), {}, step))
        if getattr(source, "is_set", lambda: False)():
            break


def selftest_grip_and_throw(cfg: dict) -> bool:
    """Grip detection and the throw hand-over on a fake arm that "holds" a brick, driven by a recorded demo."""
    from throw import find_dataset, load_episode

    print("\n--- grip + throw checks (fake arm, a recorded demo as the policy)")
    st = cfg["selftest"].get("grip_demo", {"dataset": "pick_and_place_2", "episode": 2})
    try:
        actions, _, dfps = load_episode(find_dataset(st["dataset"]), int(st["episode"]))
    except LookupError as e:
        print(f"skipped: {e}")
        return True
    fps, grip_cfg, home = 30.0, cfg.get("grip") or {}, np.asarray(cfg["home"]["pose"], np.float32)
    throw = load_throw(cfg, fps)
    standin = throw is None
    if standin:  # nothing recorded yet: the carry-and-drop part of another demo stands in for the throw
        tcfg = {**(cfg.get("throw") or {}), **cfg["selftest"].get("throw_standin",
                {"dataset": "pick_and_place_2", "episode": 1, "start_s": "grip"})}
        try:
            throw = (build_trajectory(tcfg, fps, grip_cfg), tcfg)
        except (LookupError, ValueError) as e:
            print(f"skipped: {e}")
            return True
        print("throw stand-in: " + describe(throw[0], float(tcfg.get("max_joint_speed", 250))))
    traj, tcfg = throw
    limit = float(tcfg.get("max_joint_speed", 250))
    ok = True
    watch_cfg = cfg["episode_end"]

    def check(name, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"  {'OK  ' if cond else 'FAIL'} {name}{': ' + detail if detail else ''}")

    # 1. no brick: closing on nothing must not count as a grip
    robot = FakeRobot(home)
    w = EpisodeWatch(ReplaySource(actions), home, fps=fps, grip=GripDetector(fps=fps, **grip_cfg), **watch_cfg)
    drive(robot, w, len(actions))
    check("no brick -> no grip", not w.grip.gripped)

    # 2. route A: brick held, the policy keeps going (into the bowl)
    robot = FakeRobot(home, brick_jaw=17.0)
    w = EpisodeWatch(ReplaySource(actions), home, fps=fps, grip=GripDetector(fps=fps, **grip_cfg), **watch_cfg)
    drive(robot, w, len(actions) + 60)
    closes = np.flatnonzero((actions[1:, GRIPPER] < 8) & (actions[:-1, GRIPPER] >= 8)) + 1
    after = [c for c in closes if w.grip_s is not None and c / dfps <= w.grip_s]
    lag = w.grip_s - after[-1] / dfps if after else None
    check("brick -> grip detected", w.grip.gripped, f"at {w.grip_s:.2f} s, {lag:.2f} s after the close command, jaws "
          f"{w.grip.jaw:.1f}" if lag is not None else "never")
    check("route A keeps the policy", w.takeover is None and w.end_reason in ("returned_home", "placed_and_back"),
          f"ended: {w.end_reason} after {w.ticks / fps:.1f} s")

    # 2b. a real pi05_pnp3 move that placed the brick, came back near home and reached out again until the timeout
    fixture = HERE / "tests" / "pi05_pnp3_no_stop.npz"
    if fixture.is_file():
        z = np.load(fixture)
        robot = FakeRobot(home, brick_jaw=17.0)
        w = EpisodeWatch(ReplaySource(z["commanded"]), home, fps=fps, grip=GripDetector(fps=fps, **grip_cfg),
                         **watch_cfg)
        drive(robot, w, len(z["commanded"]))
        secs = w.ticks / fps
        check("policy that doesn't stop: ends once placed and back", w.end_reason == "placed_and_back" and secs < 15,
              f"ended: {w.end_reason} after {secs:.1f} s (the real run timed out after 36 s)")

    # 3. route B: the throw takes over at the grip
    robot = FakeRobot(home, brick_jaw=17.0)
    src = ThrowSource(traj, tcfg.get("approach_speed", 60), tcfg.get("settle_s", 0.3),
                                 announce=tcfg.get("announce"))
    w = EpisodeWatch(ReplaySource(actions), home, fps=fps, grip=GripDetector(fps=fps, **grip_cfg), after_grip=src,
                     **watch_cfg)
    drive(robot, w, len(actions) + len(traj.frames) + 300)
    check("route B hands over to the throw", w.takeover is src and w.end_reason == "thrown", f"ended: {w.end_reason}")
    sent = np.stack(robot.sent)
    k0 = int(round(w.grip_s * fps)) if w.grip_s else 0
    plan_sent = sent[k0 - 1:]  # commands from the hand-over on
    if w.takeover is not src:
        return False
    held = plan_sent[: src.release_at, GRIPPER].max()
    check("gripper stays closed until the release", held < 8, f"max command {held:.1f} before the release")
    planned = k0 - 1 + src.release_at
    released = next((r for r in robot.releases if r >= k0 - 1), None)
    check("brick released at the release point", released is not None and 0 <= released - planned <= 0.3 * fps,
          f"{(released - planned) / fps:+.2f} s from plan" if released is not None else "never released")
    body_speed = np.abs(np.diff(plan_sent[:, :GRIPPER], axis=0)).max() * fps
    check("no joint faster than max_joint_speed", body_speed <= limit + 1e-3, f"peak {body_speed:.0f} units/s, limit {limit:g}")
    check("ends on the throw's last pose", np.abs(robot.q[:GRIPPER] - traj.frames[-1, :GRIPPER]).max() < 0.5)
    print(f"  (throw {'stand-in from a demo' if standin else 'from ' + traj.source}: approach {src.approach_s:.1f} s, "
          f"throw {traj.duration_s:.1f} s, release {traj.release_s:.2f} s into the throw)")
    return ok


def cmd_trajectory(cfg: dict, args) -> int:
    """No motion: list Studio datasets, or show the configured throw (length, release, joint speeds) at a speed."""
    if args.list or not (cfg.get("throw") or {}).get("dataset"):
        print("Studio datasets:")
        for d in studio_datasets():
            print(f"  {d['name']:28s} {d['episodes']:4d} episodes  task {d['task']!r:40s} {d['created']}  {d['id']}")
        if not args.list:
            print("\nset throw.dataset in config.yaml to one of these (name or id)")
        return 0
    tcfg = dict(cfg["throw"])
    if args.episode is not None:
        tcfg["episode"] = args.episode
    limit = float(tcfg.get("max_joint_speed", 250))
    try:
        traj = build_trajectory(tcfg, 30.0, cfg.get("grip"), args.speed)
    except LookupError as e:
        raise SystemExit(f"throw dataset {tcfg['dataset']!r}: {e}")
    except ValueError as e:
        if "max_joint_speed" not in str(e):
            raise SystemExit(str(e))
        print(f"REFUSED: {e}")
        tcfg["max_joint_speed"] = float("inf")
        traj = build_trajectory(tcfg, 30.0, cfg.get("grip"), args.speed)
    print(describe(traj, limit))
    return 0


def cmd_throw(cfg: dict, args) -> int:
    """Real arm, for tuning the throw without the policy: home -> open -> you put a brick between the jaws -> close
    -> grip check -> approach -> throw -> home. Logs commanded vs measured joints of each throw."""
    from physicalai.runtime import RobotRuntime

    tcfg = dict(cfg.get("throw") or {})
    if not tcfg.get("dataset"):
        raise SystemExit("no throw configured: set throw.dataset in config.yaml (see: sorter.py trajectory --list)")
    if args.episode is not None:
        tcfg["episode"] = args.episode
    speed = args.speed if args.speed is not None else float(tcfg.get("speed", 1.0))
    try:  # fail here, before the arm is touched, if the recording is not there
        build_trajectory({**tcfg, "max_joint_speed": float("inf")}, 30.0, cfg.get("grip"), speed)
    except (LookupError, ValueError) as e:
        raise SystemExit(f"throw dataset {tcfg['dataset']!r}: {e}")
    robot, _, fps = load_studio_hardware(expand(cfg["studio_runtime"]))
    home = np.asarray(cfg["home"]["pose"], np.float32)
    out = expand(cfg.get("runs_dir", "runs")) / (time.strftime("%Y%m%d_%H%M%S") + "_throw")
    out.mkdir(parents=True, exist_ok=True)
    switch = Switch()
    runtime = RobotRuntime(robot=robot, action_source=switch, fps=fps)
    hold = cfg["home"]["duration_s"]

    def go(pose, secs):
        switch.select(HomeSource(pose, secs, fps))
        runtime.run(duration_s=secs + 0.3)
        if runtime.last_run_reason == "interrupted":
            raise KeyboardInterrupt

    print("Ctrl+C stops the arm where it is. Enter = throw, a number = new speed, q = quit.")
    n = 0
    try:
        runtime.connect()
        go(home, hold)
        while True:
            try:
                traj = build_trajectory(tcfg, fps, cfg.get("grip"), speed)
            except ValueError as e:
                print(f"REFUSED: {e}")
                speed = float(input("speed > "))
                continue
            print(describe(traj, float(tcfg.get("max_joint_speed", 250))))
            key = input(f"\n[speed {speed:g}] Enter = open the gripper for a brick > ").strip().lower()
            if key == "q":
                break
            if key:
                speed = float(key)
                continue
            opened = home.copy()
            opened[GRIPPER] = 35.0
            go(opened, 1.0)
            if input("Put a brick between the jaws, then Enter to close and throw (q = cancel) > ").strip().lower() == "q":
                go(home, 1.0)
                continue
            closed = opened.copy()
            closed[GRIPPER] = 0.0
            src = ThrowSource(traj, tcfg.get("approach_speed", 60), tcfg.get("settle_s", 0.3),
                                 announce=tcfg.get("announce"))
            watch = EpisodeWatch(HomeSource(closed, 0.5, fps), home, fps=fps, leave=1e9, back=0, hold_s=1,
                                 grip=GripDetector(fps=fps, **(cfg.get("grip") or {})), after_grip=src)
            switch.select(watch)
            runtime.run(duration_s=3.0 + len(traj.frames) / fps + 30, stop_event=watch)
            if runtime.last_run_reason == "interrupted":
                raise KeyboardInterrupt
            info = watch.info()
            if watch.takeover is None:
                print("no grip detected (no brick, or it slipped): not throwing")
            else:
                trace = out / f"throw_{n:02d}_speed{speed:g}.npz"
                watch.save_trace(trace)
                t = np.array([x[0] for x in watch.trace])
                meas, cmd = np.stack([x[1] for x in watch.trace]), np.stack([x[2] for x in watch.trace])
                k = int(round(info["throw_release_s"] * fps)) - 1
                k = min(max(k, 0), len(t) - 1)
                lag = np.abs(cmd[k, :GRIPPER] - meas[k, :GRIPPER])
                lag_all = np.abs(cmd[:, :GRIPPER] - meas[:, :GRIPPER]).max(axis=0)
                print(f"thrown: jaws {info['grip_jaw']} on the brick, release {info['throw_release_s']:.2f} s after start")
                fmt = lambda v: "  ".join(f"{n} {x:.1f}" for n, x in zip(("pan", "lift", "elbow", "wrist", "roll"), v))
                print(f"  at the release the arm was behind its command by (units): {fmt(lag)}")
                print(f"  largest gap command vs arm during the move:          {fmt(lag_all)}")
                print(f"  log: {trace}")
                with (out / "throws.jsonl").open("a") as f:
                    f.write(json.dumps({"throw": n, "speed": speed, **info, "lag_at_release": [round(float(x), 1) for x in lag],
                                        "max_lag": [round(float(x), 1) for x in lag_all], "trace": trace.name}) + "\n")
                n += 1
            go(home, hold)
    except KeyboardInterrupt:
        print("\nstopped by user: arm holds its pose")
    finally:
        runtime.disconnect()
    return 0


def cmd_classify(cfg: dict, args) -> int:
    """Live verdicts from the real classifier camera; nothing moves."""
    robot, cams, _ = load_studio_hardware(expand(cfg["studio_runtime"]))
    cam_name = cfg["classifier"].get("camera", "overview")
    cam = cams[cam_name] if cam_name in cams else OpenCVCamera(int(cam_name) if str(cam_name).isdigit() else cam_name)
    clf = load_classifier(cfg["classifier"])
    os.environ["XDG_SESSION_TYPE"] = "x11"  # see cmd_view
    cam.connect()
    try:
        while True:
            frame = cam.read_latest().data
            d = clf.classify(frame)
            print(f"{paint(f'{d.label.upper():9s} -> route {d.route}', d)}  score={d.score:.3f}  ({d.ms:.0f} ms)")
            if args.show:
                cv2.imshow("classifier", cv2.cvtColor(render_inference(frame, d), cv2.COLOR_RGB2BGR))
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            else:
                time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        cam.disconnect()
    return 0


def cmd_run(cfg: dict, args) -> int:
    cell = make_cell(cfg, args, fake=False)
    cell.ask = args.ask or args.unseen
    cell.unseen = args.unseen
    print("Routes:")
    for r in cell.routes.values():
        print(f"  {r.name}: {r.policy_name} on {r.device}, timeout {r.timeout_s:.0f} s  ({r.note or r.task})")
    print("Stop any time with Ctrl+C (the arm stops and holds its pose).")
    viewer = start_viewer(cell.out, args.config) if args.show else None
    try:
        cell.connect()
        if not cell.dry_run:
            print("moving to home ...", flush=True)
            cell.go_home()
        cell.loop(args.cycles, wait="none" if args.no_wait else "enter")
    except KeyboardInterrupt:
        print("\nstopped by user: arm holds its pose")
    finally:
        cell.close()
        stop_viewer(viewer)
    return 0


def quiet_libraries(verbose: bool):
    """physicalai logs through loguru, also from the camera / robot helper processes it spawns (they inherit this
    environment and keep printing for a few seconds after we exit). Show only their warnings unless --verbose."""
    if verbose:
        return
    os.environ.setdefault("LOGURU_LEVEL", "WARNING")
    # Harmless warning from `python -m physicalai.robot.transport._owner_worker`.
    os.environ.setdefault("PYTHONWARNINGS", "ignore::RuntimeWarning:runpy")
    if "loguru" in sys.modules:  # already imported: its stderr handler was set up at DEBUG
        from loguru import logger
        logger.remove()
        logger.add(sys.stderr, level="WARNING")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(HERE / "config.yaml"))
    sub = ap.add_subparsers(dest="cmd", required=True)
    policy_help = "policy for routes that don't name their own: a key of `policies:` in config.yaml (act, pi05, pi05_pnp3)"
    ap.add_argument("--policy", help=policy_help)
    ap.add_argument("-v", "--verbose", action="store_true", help="show the physicalai / camera / robot logs")
    # The same two options are accepted after the command too (sorter.py run --policy pi05_pnp3)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--policy", default=argparse.SUPPRESS, help=policy_help)
    common.add_argument("-v", "--verbose", action="store_true", default=argparse.SUPPRESS,
                        help="show the physicalai / camera / robot logs")
    s = sub.add_parser("selftest", help="fake robot + cameras, real models", parents=[common])
    s.add_argument("--cycles", type=int, default=6)
    s.add_argument("--timeout", type=float, default=3.0, help="seconds of policy per cycle (fake arm never returns)")
    s.add_argument("--show", action="store_true", help="open the inference window (see: view)")
    s.add_argument("--speed", type=float, help="throw playback speed factor (default: throw.speed in config.yaml)")
    c = sub.add_parser("classify", help="live classifier on the real camera, no motion", parents=[common])
    c.add_argument("--show", action="store_true", help="open a preview window (q to quit)")
    r = sub.add_parser("run", help="the real cell", parents=[common])
    r.add_argument("--cycles", type=int, default=None)
    r.add_argument("--no-wait", action="store_true", help="do not wait for Enter between cycles")
    r.add_argument("--dry-run", action="store_true", help="classify and log, never move the arm")
    r.add_argument("--ask", action="store_true", help="after each cycle, type the true colour + success (for the report)")
    r.add_argument("--unseen", action="store_true",
                   help="collection with objects not seen in training: like --ask, plus the object's name per cycle")
    r.add_argument("--show", action="store_true", help="open a window with each cycle's inference image (see: view)")
    r.add_argument("--speed", type=float, help="throw playback speed factor (default: throw.speed in config.yaml)")
    t = sub.add_parser("trajectory", help="the recorded throw: length, release, joint speeds (no motion)", parents=[common])
    t.add_argument("--speed", type=float, help="playback speed factor (default: throw.speed)")
    t.add_argument("--episode", type=int, help="episode of the throw dataset (default: throw.episode)")
    t.add_argument("--list", action="store_true", help="list Studio's datasets")
    th = sub.add_parser("throw", help="real arm: grip a brick you hand it and throw it (for tuning the speed)", parents=[common])
    th.add_argument("--speed", type=float, help="playback speed factor (default: throw.speed)")
    th.add_argument("--episode", type=int, help="episode of the throw dataset (default: throw.episode)")
    v = sub.add_parser("view", help="window with the newest inference image (camera frame + classifier view + verdict)", parents=[common])
    v.add_argument("--dir", help="only this run folder (default: the newest image of any run)")
    v.add_argument("--parent", type=int, help=argparse.SUPPRESS)
    args = ap.parse_args()

    quiet_libraries(args.verbose)
    if args.verbose:
        logging.basicConfig(level=logging.DEBUG, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                            datefmt="%H:%M:%S")
    else:
        logging.basicConfig(level=logging.INFO, format="%(message)s")
    for noisy in ("physicalai", "jsonargparse"):
        logging.getLogger(noisy).setLevel(logging.DEBUG if args.verbose else logging.WARNING)
    cfg = yaml.safe_load(Path(args.config).read_text())
    if args.policy:
        cfg["policy"] = args.policy
    if getattr(args, "speed", None) is not None:
        cfg["throw"] = {**(cfg.get("throw") or {}), "speed": args.speed}
    return {"selftest": cmd_selftest, "classify": cmd_classify, "run": cmd_run, "view": cmd_view,
            "trajectory": cmd_trajectory, "throw": cmd_throw}[args.cmd](cfg, args)


if __name__ == "__main__":
    sys.exit(main())
