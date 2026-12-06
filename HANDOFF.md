I'm at the Intel Physical AI hackathon (ERH2026, Zurich) with an SO-101 robot arm, working on an Intel Core Ultra laptop
(Panther Lake: CPU, Arc B390 iGPU, NPU) running Ubuntu 26.04. The setup follows
https://github.com/open-edge-platform/physical-ai-studio/blob/erh2026/ERH2026.md. Please continue helping me.

## Goal
A sorting cell that runs entirely on OpenVINO:
1. A classifier looks at a plastic brick (bricks come in different colours) and decides A or B.
2. A -> the robot grips the brick and puts it in the yellow bowl on the RIGHT (from the robot's point of view).
   B -> it puts the brick in the bowl on the LEFT.
3. The robot goes back to its home pose and the cycle repeats.

A teammate is building the real classifier. Until it's ready, a stand-in is used: an Anomalib PatchCore model that
calls green bricks good (-> A) and red bricks defective (-> B). Right now I only want the whole pipeline running end
to end. How accurate the classifier is doesn't matter yet.

## Current state (works)
Pipeline: `~/hackathon/sorting-pipeline/` (`sorter.py`, `config.yaml`, `README.md`)
- It reuses Physical AI Studio's own runtime (`physicalai` library) and Studio's exact robot and camera settings,
  taken from `studio_runtime/runtime.yaml`, which Studio's API generated. Units are Studio's "normalized" joints
  (body joints -100..100, gripper 0..100).
- Cycle: classify (3 frames, majority vote) -> route -> run the route's policy (PolicySource with SyncExecution,
  same as Studio) -> the move ends when the arm has left home and come back, or at a timeout -> drive the arm to the
  home pose -> repeat.
- Logs: `runs/<time>/cycles.jsonl`, plus per cycle the frame the decision was made on and an "inference image"
  (frame + the classifier's anomaly heatmap + verdict). `--show` on `run`/`selftest` opens a window that always shows
  the newest one; `sorter.py view` is that window alone.
- Commands. `python_intel` is a wrapper in `~/.local/bin` that starts Studio's Python
  (`~/hackathon/physical-ai-studio/application/backend/.venv`), which has `physicalai`, `openvino` and `torch` (XPU).
    cd ~/hackathon/sorting-pipeline
    python_intel sorter.py selftest                 # fake arm and cameras, real OpenVINO models (passes)
    python_intel sorter.py classify [--show]        # live classifier, arm doesn't move
    python_intel sorter.py run --dry-run            # classify and log only, arm doesn't move
    python_intel sorter.py run [--cycles N] [--no-wait]       # real arm, new Pi0.5 pi05_pnp3 (default)
    python_intel sorter.py --policy act run         # real arm, ACT
    python_intel sorter.py run --show               # any of the above + the inference window
- On the real arm: Pi0.5 picks the brick and places it in the yellow bowl reliably. ACT does not pick the brick up
  reliably (its cycles also always ran into the 25 s timeout).

## Models (OpenVINO exports, in Studio storage `~/.local/share/physicalai/models/<id>/exports/openvino`)
- ACT `351bc436-f6f0-40a4-a59c-b817e1943da4` (dataset pick_and_place_3, task "pick brick and place it into bowl").
  Moves the brick from the middle of the table to the RIGHT yellow bowl. About 6 ms per inference on the GPU.
- Pi0.5 `bf33d706-7211-412d-b11b-4750c128c2ea` (dataset pick_and_place_2, task "pick brick put it into bowl",
  3 epochs). Trained on Modal; the download failed, so I recovered the OpenVINO export by hand and imported it into
  Studio. About 180 ms per 50-step prediction on the GPU. It does NOT compile on the NPU.
- Classifier (default since 5 Dec 19:35): `~/hackathon/anomaly/exports/patchcore_overview/weights/openvino/model.xml`,
  the teammate's PatchCore, trained on the `overview` camera cropped to the pick area in front of the gripper. The crop
  is `roi.json` next to the model: [530,169]-[932,359] on a 1280x720 image = [247,113]-[515,239] in our 640x480 frames
  (conversion measured on the camera, it is exact). Input 416x192, about 10 ms per image on the GPU, plain OpenVINO.
  What I saw on our frames: empty pick area -> good; a red brick in it -> low anomaly; a light-green brick -> defective;
  a spare brick poking into the corner of the crop -> defective. So keep everything except the brick to sort out of
  the crop (the inference image shows the crop as a yellow box).
- Older stand-in: `~/hackathon/anomaly/exports/patchcore/...` (low-angle view, whole frame, green good / red
  defective). Still selectable in config.yaml; its test images are `~/hackathon/anomaly/data/bricks`.
- Home pose: [-8.2, -96.1, 95.5, 66.5, 0.2, 2.4] (normalized; the start and end pose of the demos).

- Pi0.5 `pi05_pnp3_lora_bs32_e3` (LoRA rank 32, 3 epochs, batch 32, dataset pick_and_place_3, task "pick brick and
  place it into bowl"). Trained on Modal (job 4dbd8e28); Studio's download failed (it downloads the 24 GiB artifact
  into /tmp, a RAM disk here). Fetched only the OpenVINO part with `tools/fetch_modal_export.py` into
  `~/hackathon/models/pi05_pnp3_lora_bs32_e3/exports/openvino` (not imported into Studio). Config key `pi05_pnp3`:
  `sorter.py run --policy pi05_pnp3`. Selftest passes with it; not yet tried on the arm.

- Pi0.5 `pi05_pnpg+b_bs32_e3` (full fine-tune, 3 epochs, batch 32, dataset pick_and_place_good+bad, two tasks:
  "Pick good brick place into good bowl" / "Pick and place bad bricks"). Modal job 2aa7f9c7 (fc-01M9458TKAQKDBGW1Q7XM2KJCE).
  Studio's download failed again (/tmp, Disk quota exceeded at 64% of 33.9 GiB), Studio marks the job failed.
  Fetched with `tools/fetch_modal_export.py` into `~/hackathon/models/pi05_pnpg+b_bs32_e3/exports/openvino`.
  Config key `pi05_gb` (not the default); set routes.A.task / routes.B.task for the two tasks. Selftest passes.

- pi05_pnp3 does not stop at home after placing: it comes back near home and reaches for another brick (timed out
  at 36 s). Fixed with `episode_end.after_place_back`: once placed (gripped, then gripper commanded open), the move
  ends the first time the arm is within 30 units of home and our home move finishes. Replayed on the real traces:
  36 s -> 12.9 s and 8.5 s. The policy timeout is now in wall-clock seconds (it counted control steps, which Pi0.5's
  slow inference stretches). Fixture of that run: tests/pi05_pnp3_no_stop.npz (checked by the selftest).

## Hardware
- Follower `/dev/serial/by-id/usb-1a86_USB_Single_Serial_5C93149241-if00`, leader ...5C93149412.
- Cameras: `overview` = RealSense D415, serial 243722062921. `cam_wrist` = Innomaker, serial SN0001, now on
  /dev/video10 at bus usb-0000:00:14.0-2.4.1. I edited our copy of runtime.yaml to match this port; Studio's original
  config has 1.4.2 / index 4 and is saved as `runtime.studio-original.yaml`.
- Studio: backend `uv run --extra xpu physicalai-studio serve` (port 7860), UI on port 3000. Before running the
  pipeline, stop any Studio session that is using the arm or cameras.

## Throw for defective bricks (built 5 Dec, evening)
- Route B: Pi0.5 picks; once the grip is detected the recorded throw takes over (`throw.py`, config `grip:` and
  `throw:`). Grip rule tested on the demos: fires in 100/100 episodes of pick_and_place_2 and _3, 0.27 s after the close.
- Throw recording: Studio dataset `throw`, episode 0 (11.1 s; the gripper stays closed the whole time, so the release
  is set by time: `release_s: 7.2`). From URDF kinematics: the tip rises in front until ~6.6 s, passes over the base
  at ~7.0 s, is behind it from ~7.2 s. Earlier releases land on/in front of the robot even at the top speed; 7.2 s
  lands about 0.18 m behind the base at speed 2 (0.23 m at 3), if the arm keeps up. Speed ~3.4 is the servo limit.
- `throw.timing: even` (default now): only the recorded path is kept and re-timed to a 0.4 s smooth start, one steady
  speed, 0.4 s smooth stop (the teleop timing had an idle start, a pause at 3.6 s and speed spikes). `speed` there is
  the steady speed as a multiple of the recording's average while moving: 4 (default) = 0.80 m/s at release, ~0.28 m
  behind the base; limit ~6.7. `timing: recorded` brings back the old playback. Override per run: `run --speed 5`.
- `sorter.py throw` = tuning on the real arm without the policy; logs commanded vs measured joints per throw.
- Not tested on the real arm yet. Unknowns: does the arm keep up at speed 2-3; does the gripper open fast enough
  (`release_advance_s`); does the brick leave cleanly.

## Open next steps
1. Route B is now "pick, then throw" (above); the left bowl is no longer planned.
2. Plug in the teammate's classifier: `classifier.type: module`, `module: path.py:ClassName`, where the class has
   `classify(rgb_image) -> Decision(route, label, score)`. Set `classifier.camera` to the camera it was trained on.
3. Try Pi0.5 on the real arm (`--policy pi05`). Compare ACT and Pi0.5 latency on CPU, GPU and NPU for Step 7
   (`benchmark_app` is in Studio's environment).

## Working rules
- Never start anything that moves the physical arm yourself. Give me the command and I'll run it. No-motion steps
  are fine for you to run: selftest, classify, --dry-run, reading joint positions.
- Don't install anything into Studio's environment without asking.
