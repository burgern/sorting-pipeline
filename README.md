# Sorting cell on Intel Core Ultra

Anomaly detection + one Pi0.5 VLA, all on OpenVINO, on an SO-101 arm.
Built at ERH 2026 (Zurich) for the Intel Physical AI Challenge.

<a href="media/demo.mp4"><img src="media/demo_preview.gif" width="300" alt="Demo (4x speed), click for the full video"></a>

[Full demo video (50 s)](media/demo.mp4)

## How it works

```
camera ──► PatchCore (Anomalib) ──► verdict picks the prompt ──► Pi0.5 VLA ──► SO-101
           OpenVINO, iGPU           "Pick good brick ..." /       OpenVINO,      yellow bowl (good)
           29 ms / frame            "Pick bad brick ..."          iGPU, 189 ms   orange bowl (defective)
```

Red brick = good. Any other colour, or any object never seen before = defective.
One Pi0.5 model does both jobs; the anomaly verdict only chooses its language prompt.

## Results (real arm, 33 objects)

| | |
|---|---|
| Sorted into the right bowl | **97 %** (32/33), incl. **10/10 objects never seen in training** |
| Defective objects in the good bowl | **0** |
| Cycle time | **20.6 s** |
| Pi0.5 per inference step (iGPU) | **189 ms** (CPU 10.2 s; NPU: does not compile, bf16) |
| Power while sorting | **9.5 W** SoC, **350 J** per object |
| Thermal headroom | **22 °C** (max 78 °C), fans never on |

## Run it

```bash
PY=~/hackathon/physical-ai-studio/application/backend/.venv/bin/python   # Physical AI Studio's env

$PY sorter.py selftest        # no hardware needed
$PY sorter.py run --show      # real arm; at the prompt: t = throw the next defective brick
$PY sorter.py run --ask       # + label each result, for accuracy / success stats
$PY tools/bench_devices.py    # latency + power per model on CPU / iGPU / NPU
```

Settings in `config.yaml`. Each run logs power, temperatures, iGPU / NPU / CPU load and every inference step to
`runs/<time>/`. Power needs `sudo chmod a+r /sys/class/powercap/intel-rapl:*/energy_uj`.
