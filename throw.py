"""Grip detection and the recorded throw (route B: defective bricks get thrown backwards).

GripDetector: the SO-101 reports joint positions only (no current / load), but a held brick shows anyway: the gripper
is commanded closed and the jaws stay apart. In the pick_and_place_2 demos the jaws read ~2.5 when closed on nothing
and ~17 when closed on a brick.

Trajectory: one teleop episode recorded in Physical AI Studio (the leader's positions = the `action` column), cut to
the part where the brick is held, smoothed, and resampled to play `speed` times faster. The release is where the
recorded gripper opens.

ThrowSource: an action source for physicalai's RobotRuntime. From wherever the policy gripped the brick it moves
slowly to the throw's first pose (gripper kept closed), waits a moment, then plays the throw.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from dataclasses import dataclass
from pathlib import Path

import numpy as np

log = logging.getLogger("sorter.throw")
STUDIO_HOME = Path("~/.local/share/physicalai").expanduser()
GRIPPER = 5  # index of the gripper in the joint vector; 0..4 are the body joints


# --------------------------------------------------------------------------- grip detection


class GripDetector:
    """Brick held = gripper commanded below `closed_cmd`, jaws still more than `min_jaw` apart, and steady (moving
    less than `steady` units) for `hold_s`. update() returns True once: on the tick the grip is detected."""

    def __init__(self, closed_cmd: float = 8.0, min_jaw: float = 8.0, hold_s: float = 0.3, steady: float = 2.0,
                 fps: float = 30.0):
        self.closed_cmd, self.min_jaw, self.steady = float(closed_cmd), float(min_jaw), float(steady)
        self.need = max(int(round(hold_s * fps)), 1)
        self.reset()

    def reset(self) -> None:
        self.window: list[float] = []
        self.ticks = 0
        self.gripped = False
        self.tick: int | None = None  # tick (from reset) at which the grip was detected
        self.jaw: float | None = None  # jaw opening while held

    def update(self, cmd_gripper: float, jaw: float) -> bool:
        self.ticks += 1
        if self.gripped:
            return False
        if cmd_gripper < self.closed_cmd and jaw > self.min_jaw:
            self.window = (self.window + [float(jaw)])[-self.need:]
        else:
            self.window = []
        if len(self.window) >= self.need and max(self.window) - min(self.window) <= self.steady:
            self.gripped, self.tick, self.jaw = True, self.ticks, float(np.mean(self.window))
            return True
        return False


# --------------------------------------------------------------------------- Studio datasets


def studio_datasets() -> list[dict]:
    """Datasets in Studio's database (read-only): name, id, path, task, created, episodes."""
    db = STUDIO_HOME / "data" / "physicalai.db"
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        rows = con.execute("select name, id, path, default_task, created_at from datasets order by created_at").fetchall()
    finally:
        con.close()
    out = []
    for name, id_, path, task, created in rows:
        info = Path(path) / "meta" / "info.json"
        episodes = json.loads(info.read_text()).get("total_episodes", 0) if info.is_file() else 0
        out.append(dict(name=name, id=id_, path=Path(path), task=task, created=created, episodes=episodes))
    return out


def find_dataset(ref: str) -> Path:
    """A Studio dataset by name, by id, or a dataset folder."""
    path = Path(str(ref)).expanduser()
    if (path / "meta" / "info.json").is_file():
        return path
    if (STUDIO_HOME / "datasets" / str(ref) / "meta").is_dir():
        return STUDIO_HOME / "datasets" / str(ref)
    hits = [d for d in studio_datasets() if d["name"] == ref or d["id"] == ref]
    if len(hits) != 1:
        names = ", ".join(d["name"] for d in studio_datasets())
        raise LookupError(f"dataset {ref!r}: {'not found' if not hits else 'name is not unique'} (Studio has: {names})")
    return hits[0]["path"]


def load_episode(dataset: Path, episode: int) -> tuple[np.ndarray, np.ndarray, float]:
    """(action (N,6), state (N,6), fps) of one episode of a LeRobot-format dataset as Studio writes it."""
    import pandas as pd

    meta = dataset / "meta" / "info.json"
    if not meta.is_file():
        raise LookupError(f"{dataset.name}: no episodes saved yet")
    info = json.loads(meta.read_text())
    if not info.get("total_episodes"):
        raise LookupError(f"{dataset.name}: no episodes recorded yet")
    frames = []
    for f in sorted(dataset.glob("data/**/*.parquet")):
        df = pd.read_parquet(f, columns=["episode_index", "frame_index", "action", "observation.state"])
        frames.append(df[df["episode_index"] == episode])
    df = pd.concat(frames).sort_values("frame_index") if frames else None
    if df is None or df.empty:
        raise LookupError(f"{dataset.name}: no episode {episode} (it has {info['total_episodes']}, counting from 0)")
    return (np.stack(df["action"]).astype(np.float32), np.stack(df["observation.state"]).astype(np.float32),
            float(info["fps"]))


# --------------------------------------------------------------------------- the trajectory


@dataclass
class Trajectory:
    frames: np.ndarray  # (N, 6) commanded positions at fps, gripper included
    fps: float
    release: int  # first frame with the gripper opening
    speed: float
    peak: np.ndarray  # (5,) highest speed per body joint, units/s
    source: str  # where it came from, for logs
    recorded_s: float  # length of the used part of the recording, before speed-up

    @property
    def duration_s(self) -> float:
        return len(self.frames) / self.fps

    @property
    def release_s(self) -> float:
        return self.release / self.fps


def _smooth(x: np.ndarray, n: int) -> np.ndarray:
    if n <= 1:
        return x
    pad = np.pad(x, ((n // 2, n - 1 - n // 2), (0, 0)), mode="edge")
    kernel = np.ones(n) / n
    return np.stack([np.convolve(pad[:, j], kernel, mode="valid") for j in range(x.shape[1])], axis=1)


def _even_clock(length: float, cruise: float, ramp_s: float, ramp_down_s: float, fps: float) -> np.ndarray:
    """Distance along the path at each playback tick: a smooth (raised-cosine) speed-up over ramp_s, constant `cruise`
    (path units/s), a smooth slow-down over ramp_down_s that ends exactly at `length`."""
    up_d, down_d = cruise * ramp_s / 2, cruise * ramp_down_s / 2  # distance covered by each ramp
    if up_d + down_d > length:  # short path: shrink both ramps so they meet
        k = length / (up_d + down_d)
        ramp_s, ramp_down_s, up_d, down_d = ramp_s * k, ramp_down_s * k, up_d * k, down_d * k
    cruise_s = (length - up_d - down_d) / cruise
    total = ramp_s + cruise_s + ramp_down_s
    t = np.arange(0.0, total + 1e-9, 1.0 / fps)
    if t[-1] < total:
        t = np.append(t, total)

    def dist(t):  # closed-form integral of the speed profile
        if t <= ramp_s:
            return cruise / 2 * (t - ramp_s / np.pi * np.sin(np.pi * t / ramp_s)) if ramp_s > 0 else 0.0
        if t <= ramp_s + cruise_s:
            return up_d + cruise * (t - ramp_s)
        u = min(t - ramp_s - cruise_s, ramp_down_s)
        return up_d + cruise * cruise_s + cruise / 2 * (u + ramp_down_s / np.pi * np.sin(np.pi * u / ramp_down_s))

    return np.minimum([dist(x) for x in t], length)


def build_trajectory(cfg: dict, fps: float, grip_cfg: dict | None = None, speed: float | None = None) -> Trajectory:
    """The throw from config `throw:` (see config.yaml). Raises ValueError if it would move a joint too fast."""
    grip_cfg = grip_cfg or {}
    closed = float(grip_cfg.get("closed_cmd", 8.0))
    dataset = find_dataset(cfg["dataset"])
    episode = int(cfg.get("episode", 0))
    act, state, dfps = load_episode(dataset, episode)
    g = act[:, GRIPPER]

    start = cfg.get("start_s", "auto")
    if start == "auto":  # first frame with the gripper commanded closed (+ hold_s, so the jaws are shut)
        if g[0] < closed:
            i0 = 0
        else:
            shut = np.flatnonzero(g < closed)
            if not len(shut):
                raise ValueError(f"{dataset.name} episode {episode}: the gripper is never closed")
            i0 = int(shut[0] + round(float(grip_cfg.get("hold_s", 0.3)) * dfps))
    elif start == "grip":  # where the grip detector fires on the recording itself (used for demo stand-ins)
        det = GripDetector(fps=dfps, **{k: v for k, v in grip_cfg.items() if k in ("closed_cmd", "min_jaw", "hold_s")})
        hits = [i for i in range(len(act)) if det.update(act[i, GRIPPER], state[i, GRIPPER])]
        if not hits:
            raise ValueError(f"{dataset.name} episode {episode}: no grip in this recording")
        i0 = hits[0]
    else:
        i0 = int(round(float(start) * dfps))
    i1 = len(act) if cfg.get("end_s") in (None, "") else int(round(float(cfg["end_s"]) * dfps))
    seg = act[i0:i1].copy()
    if cfg.get("release_s") not in (None, ""):  # release set by time (seconds into the recorded episode)
        rel_src = int(round(float(cfg["release_s"]) * dfps)) - i0
        if not 0 < rel_src < len(seg):
            raise ValueError(f"release_s {cfg['release_s']} is outside the used part "
                             f"[{i0 / dfps:.1f}-{(i0 + len(seg)) / dfps:.1f} s] of the recording")
        seg[rel_src:, GRIPPER] = float(cfg.get("release_gripper", 45.0))  # open fully from there on
    else:  # release where the recorded gripper opens
        opened = np.flatnonzero(seg[:, GRIPPER] > float(cfg.get("release_open", 15.0)))
        if not len(opened):
            raise ValueError(f"{cfg['dataset']} episode {episode}: the gripper never opens after {i0 / dfps:.1f} s "
                             f"(above release_open = {cfg.get('release_open', 15.0)}). Set throw.release_s to "
                             f"choose the release by time")
        rel_src = int(opened[0])
    # hold the gripper as it was at the start until the release (the leader's closed value wobbles)
    seg[:rel_src, GRIPPER] = np.minimum(seg[:rel_src, GRIPPER], seg[0, GRIPPER])

    speed = float(speed if speed is not None else cfg.get("speed", 1.0))
    if speed <= 0:
        raise ValueError("speed must be > 0")
    t_src = np.arange(len(seg)) / dfps
    advance = float(cfg.get("release_advance_s", 0.0))  # open earlier than recorded, in playback seconds
    timing = cfg.get("timing", "recorded")
    if timing == "recorded":  # the teleop timing, `speed` times faster
        seg[:, :GRIPPER] = _smooth(seg[:, :GRIPPER], int(round(float(cfg.get("smooth_s", 0.1)) * dfps)) | 1)
        t_out = np.arange(0.0, t_src[-1] / speed + 1e-9, 1.0 / fps)  # playback clock
        frames = np.stack([np.interp(t_out * speed, t_src, seg[:, j]) for j in range(seg.shape[1])], axis=1)
        frames[:, GRIPPER] = np.interp((t_out + advance) * speed, t_src, seg[:, GRIPPER])
    elif timing == "even":  # the recorded path only, re-timed: smooth start, then one steady speed
        seg[:, :GRIPPER] = _smooth(seg[:, :GRIPPER], int(round(float(cfg.get("path_smooth_s", 0.3)) * dfps)) | 1)
        step = np.linalg.norm(np.diff(seg[:, :GRIPPER], axis=0), axis=1)
        arc = np.concatenate([[0.0], np.cumsum(step)])  # distance along the path (body joints, normalized units)
        moving = np.flatnonzero(step * dfps > 2.0)  # frames moving faster than 2 units/s
        length = float(arc[-1])
        if length <= 0:
            raise ValueError("the recorded throw does not move")
        moving_s = max(len(moving), 1) / dfps  # recorded time spent actually moving (idle start / pauses excluded)
        cruise = speed * length / moving_s  # `speed` x the recording's average speed while moving
        d_out = _even_clock(length, cruise, float(cfg.get("ramp_s", 0.4)), float(cfg.get("ramp_down_s", 0.3)), fps)
        # arc is non-decreasing with flat parts (pauses): interpolate on the strictly increasing points only
        keep = np.concatenate([[True], np.diff(arc) > 1e-9])
        frames = np.stack([np.interp(d_out, arc[keep], seg[keep, j]) for j in range(seg.shape[1])], axis=1)
        # gripper: open where the path reaches the recorded release point, `advance` playback seconds early
        rel_d = arc[rel_src]
        k = int(np.searchsorted(d_out, rel_d)) - int(round(advance * fps))
        k = min(max(k, 1), len(frames) - 1)
        opened = float(cfg.get("release_gripper", 45.0)) if cfg.get("release_s") not in (None, "") \
            else float(seg[rel_src:, GRIPPER].max())
        frames[:k, GRIPPER] = seg[0, GRIPPER]
        frames[k:, GRIPPER] = opened
    else:
        raise ValueError(f"throw.timing {timing!r}: use recorded or even")
    opens = np.flatnonzero(frames[:, GRIPPER] > float(cfg.get("release_open", 15.0)))
    if not len(opens):
        raise ValueError("the gripper never opens in the played throw")
    release = int(opens[0])
    peak = np.abs(np.diff(frames[:, :GRIPPER], axis=0)).max(axis=0) * fps if len(frames) > 1 else np.zeros(GRIPPER)
    traj = Trajectory(frames.astype(np.float32), fps, release, speed, peak,
                      f"{cfg['dataset']} ep {episode} [{i0 / dfps:.1f}-{(i0 + len(seg)) / dfps:.1f} s]", t_src[-1])
    traj.release_rec_s = (i0 + rel_src) / dfps  # the release, in seconds of the recording
    limit = float(cfg.get("max_joint_speed", 250.0))
    if peak.max() > limit:
        worst = int(np.argmax(peak))
        raise ValueError(f"throw at speed {speed:g} moves joint {worst} at {peak[worst]:.0f} units/s, over "
                         f"max_joint_speed {limit:g}. Highest allowed speed: {speed * limit / peak.max():.2f}")
    return traj


def describe(traj: Trajectory, limit: float) -> str:
    names = ["pan", "lift", "elbow", "wrist", "roll"]
    peaks = "  ".join(f"{n} {p:.0f}" for n, p in zip(names, traj.peak))
    text = (f"{traj.source}: {traj.recorded_s:.1f} s recorded -> {traj.duration_s:.2f} s at speed {traj.speed:g}, "
            f"release at {traj.release_s:.2f} s (recording {getattr(traj, 'release_rec_s', float('nan')):.2f} s)"
            f"\n  peak joint speeds (units/s, limit {limit:g}): {peaks}"
            f"\n  highest allowed speed: about {traj.speed * limit / max(traj.peak.max(), 1e-6):.2f}")
    try:
        f = flight(traj)
    except Exception as e:  # the estimate is optional
        return text + f"\n  (no flight estimate: {e})"
    return text + (f"\n  at release the gripper tip is {f['x']:+.2f} m (front +, behind -) and {f['z']:.2f} m up, moving "
                   f"{f['speed']:.2f} m/s at {f['elev']:+.0f} deg, {f['back']:+.2f} m/s backwards"
                   f"\n  if the arm keeps up with the command: lands about {f['land_x']:+.2f} m (front +, behind -), "
                   f"{f['land_y']:+.2f} m sideways (left +)")


# --------------------------------------------------------------------------- where does the brick go (estimate)

_URDF = None


def tip_positions(frames: np.ndarray) -> np.ndarray:
    """Gripper tip (gripper_frame_link) in metres, robot base frame (x forward, y left, z up), for (N, >=5) normalized
    joints. Uses Studio's SO-101 follower URDF and our calibration. An estimate: zero offsets follow LeRobot's
    "midpoint of the calibrated range" convention."""
    global _URDF
    import xml.etree.ElementTree as ET

    import physicalai_so101_plugin
    import yaml

    if _URDF is None:
        site = Path(physicalai_so101_plugin.__file__).resolve().parent.parent
        root = ET.parse(site / "urdf" / "so101-follower" / "so101_follower.urdf").getroot()
        by_child = {j.find("child").get("link"): j for j in root.findall("joint")}
        chain, link = [], "gripper_frame_link"
        while link in by_child:
            chain.append(by_child[link])
            link = by_child[link].find("parent").get("link")
        runtime = Path(__file__).resolve().parent / "studio_runtime" / "runtime.yaml"
        cal = yaml.safe_load(runtime.read_text())["init_args"]["robot"]["init_args"]["robot"]["init_args"]["calibration"]
        _URDF = (chain[::-1], cal)
    chain, cal = _URDF
    names = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
    deg_per_unit = {n: (cal[n]["range_max"] - cal[n]["range_min"]) / 200 * 360 / 4095 for n in names}

    def rot(r, p, y):
        cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
        return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                         [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr], [-sp, cp * sr, cp * cr]])

    out = []
    for q in np.asarray(frames)[:, :5]:
        m = np.eye(4)
        angles = {n: np.radians(v * deg_per_unit[n]) for n, v in zip(names, q)}
        for j in chain:
            o = j.find("origin")
            step = np.eye(4)
            step[:3, :3] = rot(*map(float, o.get("rpy").split()))
            step[:3, 3] = list(map(float, o.get("xyz").split()))
            m = m @ step
            if j.get("name") in angles:
                turn = np.eye(4)
                turn[:3, :3] = rot(0, 0, angles[j.get("name")])
                m = m @ turn
        out.append(m[:3, 3].copy())
    return np.array(out)


def flight(traj: Trajectory, table_z: float = 0.0) -> dict:
    """Tip position + velocity at the release and where a brick let go there lands (no drag, no servo lag)."""
    k = traj.release
    lo, hi = max(k - 2, 0), min(k + 2, len(traj.frames) - 1)
    p = tip_positions(traj.frames[[lo, k, hi]])
    v = (p[2] - p[0]) / ((hi - lo) / traj.fps)
    x, y, z = p[1]
    g = 9.81
    t = (v[2] + np.sqrt(max(v[2] ** 2 + 2 * g * (z - table_z), 0.0))) / g
    horiz = float(np.hypot(v[0], v[1]))
    return dict(x=x, y=y, z=z, speed=float(np.linalg.norm(v)), elev=float(np.degrees(np.arctan2(v[2], horiz))),
                back=float(-v[0]), land_x=float(x + v[0] * t), land_y=float(y + v[1] * t))


# --------------------------------------------------------------------------- playing it


class Announcer:
    """Says a line (text-to-speech via speech-dispatcher) or plays a sound file, in the background: never blocks the
    control loop. Config `throw.announce`: text, file (wav/ogg/mp3, played instead of the text), voice, rate,
    at (takeover | throw | release), offset_s."""

    def __init__(self, cfg: dict | None):
        cfg = dict(cfg or {})
        self.text, self.file = cfg.get("text") or "", cfg.get("file") or ""
        self.voice, self.rate = cfg.get("voice", "male3"), int(cfg.get("rate", -10))
        self.at, self.offset_s = cfg.get("at", "takeover"), float(cfg.get("offset_s", 0.0))
        self.target = str(cfg.get("target") or "")  # PipeWire sink (node name or id); empty = the default output
        self.enabled = bool(self.text or self.file) and cfg.get("enabled", True)

    def fire(self) -> None:
        if not self.enabled:
            return
        import shutil
        import subprocess
        import threading
        from pathlib import Path as _P
        if self.file:
            f = _P(self.file).expanduser()
            if not f.is_absolute():  # relative to the repo (this file's folder)
                f = _P(__file__).resolve().parent / f
            if shutil.which("pw-play") and f.suffix.lower() in (".wav", ".ogg", ".flac"):
                cmd = ["pw-play"] + (["--target", self.target] if self.target else []) + [str(f)]
            else:
                cmd = ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", str(f)]
        else:
            cmd = ["spd-say", "-o", "espeak-ng", "-t", str(self.voice), "-r", str(self.rate), self.text]

        def run():
            try:
                subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            except OSError:
                pass
        threading.Thread(target=run, daemon=True).start()


class ThrowSource:
    """Takes over from the policy once the brick is held: approach -> settle -> throw -> hold. See module docstring."""

    def __init__(self, traj: Trajectory, approach_speed: float = 60.0, settle_s: float = 0.3, hold_s: float = 0.5,
                 announce: dict | None = None):
        self.traj, self.approach_speed = traj, float(approach_speed)
        self.settle, self.hold = int(settle_s * traj.fps), int(hold_s * traj.fps)
        self.plan: np.ndarray | None = None
        self.announcer = Announcer(announce)

    def start(self, q_now: np.ndarray, grip_cmd: float) -> None:
        q_now = np.asarray(q_now, np.float32)
        first = self.traj.frames[0].copy()
        grip_cmd = float(grip_cmd)  # what the policy commanded while holding: keep it closed the same way
        dist = float(np.max(np.abs(first[:GRIPPER] - q_now[:GRIPPER])))
        # smoothstep: peak speed is 1.5x the average, so stretch the time by 1.5 to stay under approach_speed
        n = max(int(np.ceil(1.5 * dist / self.approach_speed * self.traj.fps)), int(0.5 * self.traj.fps))
        s = np.linspace(0, 1, n + 1)[1:, None]
        s = s * s * (3 - 2 * s)
        approach = q_now[None] * (1 - s) + first[None] * s
        approach[:, GRIPPER] = grip_cmd
        throw = self.traj.frames.copy()
        throw[: self.traj.release, GRIPPER] = grip_cmd  # keep squeezing like the policy did, until the release
        settle = np.repeat(approach[-1:], self.settle, axis=0)
        hold = np.repeat(throw[-1:], self.hold, axis=0)
        self.plan = np.concatenate([approach, settle, throw, hold]).astype(np.float32)
        self.throw_start = len(approach) + len(settle)
        self.release_at = self.throw_start + self.traj.release
        self.approach_s = len(approach) / self.traj.fps
        self.i = 0
        if self.announcer.at == "policy":  # fired by the EpisodeWatch, before the grip
            self.announce_at = -1
        else:
            base = {"takeover": 0, "throw": self.throw_start, "release": self.release_at}.get(self.announcer.at, 0)
            self.announce_at = max(base + int(round(self.announcer.offset_s * self.traj.fps)), 0)

    @property
    def done(self) -> bool:
        return self.plan is not None and self.i >= len(self.plan)

    def update(self) -> np.ndarray:
        if self.i == self.announce_at:
            self.announcer.fire()
        a = self.plan[min(self.i, len(self.plan) - 1)]
        self.i += 1
        return a.copy()
