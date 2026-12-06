# Sorting cell on Intel Core Ultra: anomaly detection + one Pi0.5 VLA, all on OpenVINO

Built at ERH 2026 (Zurich) for the **Intel Physical AI Challenge** ("See It. Detect It. Act on It.") with an SO-101 arm,
on an Intel Core Ultra (Panther Lake) laptop: CPU, Arc iGPU and NPU.

```
PERCEIVE            DETECT                       REASON                        EXECUTE                 ACT
RealSense D415  ->  PatchCore (Anomalib)     ->  verdict picks the prompt  ->  Pi0.5 VLA (one model) -> SO-101
overview + wrist    OpenVINO on the iGPU         good: "Pick good brick ..."   OpenVINO on the iGPU     yellow bowl (good)
                    3-frame vote, ~29 ms/frame   bad:  "Pick bad brick ..."    ~189 ms / 50-step chunk  orange bowl (defective)
```

Rule: **red brick = good -> yellow bowl; any other colour, and any object never seen before = defective -> orange bowl.**

## Results (real arm, 33 labelled objects, 6 Dec 2026)

| | |
|---|---|
| Sorted into the right bowl | **32/33 (97 %)**, incl. **10/10 objects never seen in training** |
| Classifier | 33/33 correct; **0 defective objects reached the good bowl** (the one miss: a red brick the policy put in the wrong bowl) |
| Cycle time | **20.6 s** median (classify 0.2 s, pick & place 16.8 s, return home 3.6 s) |
| Pi0.5 latency per inference step (iGPU, live) | **189 ms p50**, 201 ms p95 (570 steps); CPU: 10.2 s (55x slower); NPU: does not compile (bf16 MatMul) |
| Power while sorting | **9.5 W** SoC package average (idle 3.8 W); **350 J** whole laptop per sorted object |
| Thermals | max **78 °C** -> 22 °C headroom to Tj max; fans never spun up |

Where each object ended up (good = red = true):

| actual \ ended up in | good bowl | defective bowl |
|---|---|---|
| good (red) | 9 TP | 1 FN |
| defective (other / unseen) | 0 FP | 23 TN |

Device benchmark (OpenVINO, batch 1, ms per inference step, p50): Pi0.5 iGPU 186 / CPU 10166 / NPU fails;
ACT iGPU 3.8 / NPU 4.6 (18.5 W vs 23.9 W SoC) / CPU 95; PatchCore iGPU 10.8 / NPU 211 / CPU 151.
Raw data: `runs/20261206_111052` (training bricks), `runs/20261206_113124` (unseen objects), `bench/devices`.

## Design decisions
- **One VLA, two behaviours, switched by language.** A single Pi0.5 fine-tuned on 200 teleop episodes
  (`pick_and_place_good+bad`, 3 epochs, batch 32, trained on Modal) with two task prompts. The anomaly verdict picks the
  prompt (used verbatim from training). One model in memory; `config.yaml` `policies.pi05_gb.routes`.
- **Anomaly detection, not a colour rule.** PatchCore learns "good"; anything else is defective, so unseen objects are
  sorted out without retraining. Cropped to the pick area, 3-frame majority vote.
- **Device placement measured, not guessed** (`tools/bench_devices.py`): Pi0.5 and PatchCore on the iGPU; the NPU is
  the low-power option for small policies (ACT).
- **Studio's own runtime** (`physicalai`: PolicySource, SyncExecution, action queue + smoother) and Studio's exact robot
  and camera config (`studio_runtime/runtime.yaml`).
- **Episode end:** a VLA doesn't stop by itself; the move ends once the object was gripped, released and the arm is
  back near home (`episode_end.after_place_back`).
- **Telemetry built in** (`metrics.py`): every run logs at 10 Hz SoC + platform power (Intel RAPL), temperatures, fan,
  iGPU / NPU / CPU load, plus every inference step's latency.

## Setup
- Physical AI Studio (branch `erh2026`) installed natively; its Python env has `physicalai`, `openvino`, `torch` (XPU).
- Models: the Pi0.5 OpenVINO export (`~/hackathon/models/pi05_pnpg+b_bs32_e3/exports/openvino`) and the PatchCore export
  (`~/hackathon/anomaly/exports/patchcore_overview`); paths in `config.yaml`. Weights are not in the repo (too big).
  Studio's own download of a Modal-trained Pi0.5 downloads the 34 GiB artifact into /tmp and can fail;
  `tools/fetch_modal_export.py` extracts only the OpenVINO export on Modal and downloads that.
- Power numbers need the RAPL counters readable: `sudo chmod a+r /sys/class/powercap/intel-rapl:*/energy_uj`.

## Commands

```bash
cd ~/hackathon/sorting-pipeline
PY=~/hackathon/physical-ai-studio/application/backend/.venv/bin/python   # Studio's env: physicalai + openvino

$PY sorter.py selftest              # no hardware: fake arm + cameras, real models. Must say SELFTEST PASSED
$PY sorter.py classify --show       # real camera, no motion: live verdicts (q to quit)
$PY sorter.py run --dry-run         # real cameras: classify each brick, log, never move
$PY sorter.py run --cycles 1        # real arm: one cycle (Enter after placing the brick)
$PY sorter.py run                   # real arm: until q / Ctrl+C (default policy: pi05_gb)
$PY sorter.py run --ask             # + after each cycle type the truth: 'r s' / 'r f' / 'o s' / 'o f'
                                    #   (red / other colour, sorted / failed) -> accuracy + success in the report
$PY sorter.py run --unseen          # like --ask, plus the object's name (objects not in the training data)
                                    # at the "Place a brick" prompt: t + Enter = throw the next defective
                                    #   brick (pick, then the recorded throw; disarms after it), t again = disarm
$PY sorter.py --policy act run      # another policy from config.yaml
$PY sorter.py run --show            # any run / selftest: also open the inference window
$PY sorter.py view                  # only that window, e.g. in a second terminal; follows the newest run
```

Measurements and reports:

```bash
$PY tools/bench_devices.py --out bench/devices          # latency + power + temperature per model x CPU/GPU/NPU
python3 metrics.py 30                                   # 30 s idle baseline (power, temps, loads)
uv run --with matplotlib tools/report.py runs/<t> [runs/<t2>] --bench bench/devices --out report
uv run --with matplotlib --with pillow tools/make_assets.py \
    --seen runs/20261206_111052 --unseen runs/20261206_113124 --bench bench/devices --out assets   # slides, charts, tables
```

Each run folder: `cycles.jsonl` (per cycle: verdict, route, prompt, outcome, cycle time, truth, and `hw`: power, energy,
temperature, latency p50/p95), `metrics.csv` (10 Hz, tagged by phase), `latency.csv` (every inference step), the frame
and inference image per cycle, and `cycle_NNN_move.npz` (measured vs commanded joints).

## Defective bricks: grip, then throw (always for older policies; on demand with pi05_gb: t at the prompt)
Route B (`after_grip: throw`): Pi0.5 picks the brick as usual. The moment the brick is held (gripper commanded closed,
jaws still ~17 apart, steady for 0.3 s; config `grip:`), a recorded throw takes over: a slow move to the throw's first
pose, then the recording played `speed` times faster, opening the gripper at the release point, then home.
Route A logs the grip too but lets Pi0.5 finish into the bowl.

```bash
$PY sorter.py trajectory --list         # Studio's datasets
$PY sorter.py trajectory --speed 2.5    # the throw at that speed: joint speeds, release, estimated landing (no motion)
$PY sorter.py throw                     # real arm: hand it a brick, it throws; type a number to change the speed
```
**Sound:** `throw.announce` plays a line when the throw takes over (in the background, never slows the arm):
`file` (wav/ogg/mp3 in `sounds/`, e.g. the public-domain Apollo 13 "Houston, we've had a problem" clips) or `text`
(text-to-speech fallback), `at` / `offset_s` for the timing, `target` for the audio output. On this laptop the internal
speakers have no Linux driver firmware (TAS2783), so audio goes to the monitor or the headphone jack.

Config `throw:`: the Studio dataset + episode, `speed`, `release_s` (release by time in the recording; empty = where
the recorded gripper opens), `release_advance_s` (open earlier, for gripper lag), `max_joint_speed` (refuses faster;
250 is about the servos' maximum). Each move is logged as `cycle_NNN_move.npz` (time, measured and commanded joints).

## Seeing what the classifier decided
Every cycle prints the verdict (label, score, votes, route) and the path of its **inference image**:
the camera frame next to the classifier's own view (for Anomalib: the anomaly heatmap, with the area over the
threshold outlined in white), under a bar with the verdict. Green bar text = route A, red = route B.
`--show` (or `view`) keeps the newest one on screen in a separate window; it runs as its own process, so it cannot
slow the arm's control loop. Ctrl+click the printed path to open the file in VS Code instead.

Before `classify` / `run`: stop any session in Studio that holds the arm or cameras (Studio can stay open).
Ctrl+C stops the arm where it is; it keeps torque and holds its pose.

## Config (config.yaml)
- `policy`: the default policy (`pi05_gb`). `policies.<name>`: export, task text, timeout, device, and optional
  per-route overrides (`routes.A/B`: task prompt, note, `after_grip`).
- `routes.A` (good) / `routes.B` (defective): route settings shared by all policies.
- `classifier`: an Anomalib PatchCore export (good -> A, defective -> B). The default one looks only at the pick area
  of the overview camera: the crop comes from `roi.json` next to the model (or `classifier.roi` in the config) and is
  drawn as a yellow box in the inference image. Keep spare bricks out of that box.
- `home.pose`: start pose of the demos (normalized units). A move ends when the arm has left home and is back,
  or at `timeout_s`.
- `studio_runtime/runtime.yaml`: robot + cameras exactly as Studio has them (regenerate if Studio's setup changes).

## Plugging in the real classifier
Write a class with `classify(rgb_image) -> Decision` and point the config at it:

```python
# classifiers/my_classifier.py
from sorter import Decision
class MyClassifier:
    def __init__(self, model, device="GPU"):
        ...                                    # load the OpenVINO model
    def classify(self, image):                 # image: HxWx3 uint8 RGB from classifier.camera
        ...
        return Decision(route="A", label="whatever", score=0.93)
        # optional: Decision(..., view=rgb_image) puts your own picture (boxes, heatmap) in the inference image
```

```yaml
classifier:
  type: module
  module: classifiers/my_classifier.py:MyClassifier
  model: path/to/model.xml       # any other keys go to __init__
  device: GPU
  camera: overview
  votes: 3
```

Then `$PY sorter.py selftest` again. Each run logs to `runs/<time>/cycles.jsonl`, with the frame the decision was made on (`cycle_NNN_<route>_<label>.jpg`)
and its inference image (`..._inference.jpg`).
