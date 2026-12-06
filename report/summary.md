# Sorting cell: results

## Task

| metric | value |
|---|---|
| cycles | 24 (24 with motion) |
| classification accuracy | 23/23 = 100 % |
| sorting success (into the right bowl) | 22/23 = 96 % |
| &nbsp; good bricks | 9/10 |
| &nbsp; defective bricks | 13/13 |
| cycle time (classify -> place -> home) | median 20.1 s, min 18.3, max 22.9 |
| policy move time | median 16.3 s |
| classifier per frame | median 22 ms |
| energy per sorted brick | platform 338 J, SoC package 162 J (median) |

## Latency per inference step (live, in the loop)

| model | steps | p50 ms | p95 ms | max ms |
|---|---|---|---|---|
| classifier@GPU | 72 | 29 | 34 | 664 |
| policy:pi05_gb@GPU | 396 | 189 | 202 | 540 |

## Power and thermals by phase (all runs)

| phase | seconds | SoC pkg W avg | platform W avg | platform W max | pkg °C max | iGPU busy | NPU busy |
|---|---|---|---|---|---|---|---|
| classify | 6 | 7.0 | 15.9 | 31.89 | 73.0 | 32% | 0% |
| home | 84 | 3.8 | 12.0 | 30.93 | 55.0 | 1% | 0% |
| idle | 535 | 3.8 | 11.6 | 53.49 | 76.0 | 1% | 0% |
| policy_A | 158 | 9.5 | 18.9 | 55.71 | 71.0 | 20% | 0% |
| policy_B | 223 | 9.5 | 19.0 | 58.13 | 78.0 | 20% | 0% |

Thermal headroom: hottest package reading 78 °C vs ~100 °C Tj max -> 22 °C headroom.

## Which device: offline benchmark (OpenVINO, synchronous, batch 1)

| model | device | compile s | ms/step p50 | p95 | pkg W | platform W | mJ/step (pkg) | CPU °C max | GPU busy | NPU busy |
|---|---|---|---|---|---|---|---|---|---|---|
| idle | - | – | – | – | 3.97 | 7.57 | – | 68.0 | 0.038 | 0.0 |
| pi05_gb (Pi0.5 VLA) | GPU | 17.2 | 185.75 | 213.7 | 37.18 | 50.64 | 6906.2 | 78.0 | 1.0 | 0.0 |
| pi05_gb (Pi0.5 VLA) | NPU | – | **fails: Exception from src/inference/src/cpp/core.cpp:117:** | | | | | | | |
| pi05_gb (Pi0.5 VLA) | CPU | 9.4 | 10165.77 | 10165.77 | 19.95 | 29.18 | 202807.1 | 78.0 | 0.017 | 0.0 |
| act (ACT) | GPU | 1.3 | 3.81 | 4.93 | 23.92 | 35.15 | 91.1 | 70.0 | 1.0 | 0.0 |
| act (ACT) | NPU | 1.6 | 4.59 | 4.86 | 18.48 | 28.38 | 84.8 | 71.0 | 0.006 | 0.834 |
| act (ACT) | CPU | 0.5 | 95.0 | 99.29 | 26.04 | 34.09 | 2473.8 | 97.0 | 0.007 | 0.0 |
| patchcore (classifier) | GPU | 1.9 | 10.82 | 11.25 | 23.65 | 33.87 | 255.9 | 69.0 | 1.0 | 0.0 |
| patchcore (classifier) | NPU | 25.0 | 211.09 | 212.08 | 8.47 | 20.22 | 1787.9 | 62.0 | 0.172 | 0.996 |
| patchcore (classifier) | CPU | 0.4 | 150.78 | 217.79 | 30.19 | 42.48 | 4552.0 | 84.0 | 0.089 | 0.0 |

