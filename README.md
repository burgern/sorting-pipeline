# Brick sorting pipeline

classify brick (camera, OpenVINO) -> route A or B -> run that route's policy (OpenVINO) -> home -> repeat

```bash
cd ~/hackathon/sorting-pipeline
PY=~/hackathon/physical-ai-studio/application/backend/.venv/bin/python   # Studio's env: physicalai + openvino

$PY sorter.py selftest              # no hardware: fake arm + cameras, real models. Must say SELFTEST PASSED
$PY sorter.py classify --show       # real camera, no motion: live verdicts (q to quit)
$PY sorter.py run --dry-run         # real cameras: classify each brick, log, never move
$PY sorter.py run --cycles 1        # real arm: one cycle (Enter after placing the brick)
$PY sorter.py run                   # real arm: until q / Ctrl+C
$PY sorter.py run --no-wait         # continuous, no Enter between bricks
$PY sorter.py run --show            # any run / selftest: also open the inference window (below)
$PY sorter.py view                  # only that window, e.g. in a second terminal; follows the newest run
```

## Defective bricks: grip, then throw
Route B (`after_grip: throw`): Pi0.5 picks the brick as usual. The moment the brick is held (gripper commanded closed,
jaws still ~17 apart, steady for 0.3 s; config `grip:`), a recorded throw takes over: a slow move to the throw's first
pose, then the recording played `speed` times faster, opening the gripper at the release point, then home.
Route A logs the grip too but lets Pi0.5 finish into the bowl.

```bash
$PY sorter.py trajectory --list         # Studio's datasets
$PY sorter.py trajectory --speed 2.5    # the throw at that speed: joint speeds, release, estimated landing (no motion)
$PY sorter.py throw                     # real arm: hand it a brick, it throws; type a number to change the speed
```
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
- `routes.A` / `routes.B`: the policy export, task text, timeout. **B is a placeholder** (same right-bowl policy)
  until a left-bowl dataset is trained; then change only `routes.B.policy` (and `task`).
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
