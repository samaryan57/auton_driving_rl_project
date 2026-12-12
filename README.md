# Learning Deadline-Aware Perception Offloading for Connected Vehicles under Shared Edge Contention

CSCI 680 *Autonomous Driving and Connected Mobility* (Fall 2026, William & Mary), individual final project by Aryan Samantaray.

Repository: `https://github.com/samaryan57/auton_driving_rl_project`  |  Report: [`report/auton_driving_final_report.pdf`](report/auton_driving_final_report.pdf)

**Everything here is simulation.** Each vehicle is a simulated RL agent that interacts with a simulated edge server and replays recorded 5G throughput. No physical vehicles, robot cars, embedded hardware, or real edge servers were used. The only real measurements are the recorded Lumos5G throughput traces and, for one robustness check, YOLOv8 latencies timed once on a Colab T4 GPU.

## What the project does

Each of N vehicles (N = 1, 2, 4, 8) produces a camera frame every 100 ms with a 100 ms deadline and chooses, per frame, one of three actions: run the large detector onboard, run the small detector onboard, or offload the frame to one shared FIFO edge server. The server saturates when 4 vehicles offload every frame. The network is replayed from real Lumos5G per-second 5G throughput traces. We compare PPO agents (one shared-parameter network per N, 10 seeds each) with baselines tuned on validation traces.

Main findings (details in the report):

| N | Best baseline (expected mAP) | PPO, sampled | PPO, arg-max |
|---|---|---|---|
| 1 | 0.511 (threshold) | 0.501 | 0.509 |
| 2 | 0.511 (threshold) | 0.503 | 0.509 |
| 4 | 0.489 (threshold) | 0.486 | 0.481 |
| 8 | 0.413 (probabilistic threshold) | 0.407 | 0.417 |

- **H1** (at N = 8, the learned policy achieves higher expected mAP than the best baseline at no higher energy): holds narrowly for the arg-max policy (+1.0% ± 0.2, 13% less energy), not for the sampled policy (-1.5%).
- **H2** (the advantage grows with N): not supported.
- **H3** (the learned policy loses less accuracy under unseen network conditions): partly supported.
- A detector profile scaled from T4 timings gives the same pattern (3 seeds).

## Repository layout

```
notebooks/
  main_study/                      main study, assumed detector profile (95 ms / 35 ms), 10 seeds
    02_stronger_baselines.ipynb      tune and evaluate baselines, deadline sweep      (CPU, ~10 min)
    03_train_ppo.ipynb               train and evaluate PPO, 4 values of N x 10 seeds (CPU, ~2.2 h in total)
    04_analysis_H1_H2_H3.ipynb       tables and figures for H1, H2, H3               (CPU, < 1 min)
  profiling/
    05_profile_detectors.ipynb       time YOLOv8 n/s/m/l/x on a T4 and scale to an embedded-class device (GPU, 3-5 min)
  robustness_scaled_profile/       same study with the profile derived from notebook 05 (3 seeds)
    02_ROBUST_..., 03_ROBUST_..., 04_ROBUST_...   the three notebooks, in order
    CSCI680_RunAll_robust.ipynb      all three in one notebook ("Run all", CPU, ~60 min)
  prototype/
    CSCI680_offload_simulator.ipynb  first simulator with synthetic traces (kept for history, not used for results)
  executed_on_colab/               the notebooks as they were run on Colab, with their printed outputs
results/
  main_study_10_seeds/             baselines.json, meta.json, one ppo_own_N{N}_s{seed}.json (+ .pt weights) per run,
                                   table_*.csv and fig_*.png from notebook 04
  robustness_scaled_profile_3_seeds/   same files for the scaled profile
report/
  auton_driving_final_report.pdf
```

## How to run (Google Colab)

Each notebook is self-contained and runs top to bottom. The Lumos5G throughput data (driving and walking runs) is embedded in the first code cell as `LUMOS_B64`, so there is nothing to upload.

1. **Main study.** Run `02`, then `03`, then `04`.
   - Keep the settings cell identical in `02` and `03` (`USE_LUMOS`, `TRAIN_MODE`, `SEG_S`, `CFG_OVERRIDES`). `03` stops if they differ from `meta.json`.
   - Results are written to the folder named by `RESULTS_DIR` (Google Drive if it mounts, otherwise `/content`). `03` writes one JSON file per run and skips runs that already exist, so after a disconnect you can run it again.
   - Use a CPU runtime. A GPU does not help here.
2. **Detector profile (optional).** Run `05` on a T4 GPU runtime. It prints the latency tables and `CFG_OVERRIDES` for the profile used in the robustness check.
3. **Robustness check.** Either run the three `*_ROBUST_*` notebooks in order, or run `CSCI680_RunAll_robust.ipynb` once with *Runtime > Run all*. Results go to a separate folder (`csci680_offload_prof2`).

Python packages (all preinstalled on Colab): numpy, pandas, scipy, matplotlib, torch (CPU is enough). `05` also installs `ultralytics` and uses OpenCV.

## Simulator settings

| Setting | Value |
|---|---|
| Frame rate, deadline, episode | 10 Hz, 100 ms, 60 s |
| Frame size | 1.6 Mbit (about 200 KB) |
| Edge server | one FIFO queue, 25 ms per frame (saturates at 4 vehicles), 5 ms result return, lognormal jitter 0.1 |
| Onboard detectors (large / small) | 95 / 35 ms, mAP 0.55 / 0.38, 1.4 / 0.5 J (placeholders, not measured) |
| Onboard slowdown | AR(1), rho 0.95, sigma 0.15, plus lognormal jitter 0.1 |
| Radio power | 2 W while uploading |
| Observation (8 numbers) | log-scaled throughput of the previous 5 s, server queue delay reported 2 frames ago, onboard slack, deadline / 100 |
| Reward | mAP x [on time] - 0.1 x energy (J) - 0.5 x [miss] |
| Traces | Lumos5G driving runs, 90 s segments, split by run 27 / 9 / 10 (55 / 19 / 21 segments); walking runs (576 segments) only as a shift test |
| PPO | 2 x 64 tanh actor and critic, lr 3e-4, gamma 0.95, GAE lambda 0.95, clip 0.2, entropy 0.03, 1.5 M vehicle steps per run |
| Evaluation | 20 test episodes (fixed seeds), sampled and arg-max policies |

The scaled profile (robustness check) uses large = YOLOv8l at 100 ms, mAP 0.529, 1.5 J and small = YOLOv8n at 24 ms, mAP 0.373, 0.36 J (energy = assumed 15 W x latency). Latency comes from T4 timings scaled by one factor so that YOLOv8n takes 20.88 ms, as in a published Jetson Orin Nano benchmark. It is an estimate, not a measurement on embedded hardware.

## Result files

- `baselines.json`: keys `meta`, `tuned` (chosen threshold parameters), `main` (every baseline, N, and shift regime), `dsweep` (deadline sweep).
- `ppo_own_N{N}_s{seed}.json`: for one trained network, the training `curve`, the `eval` results for each shift regime (`sample` and `argmax`), and the deadline sweep `dsweep`. The matching `.pt` file holds its weights.
- `table_main.csv`, `table_H1.csv`, `table_H1_argmax.csv`, `table_H3.csv`: the analysis tables from notebook 04 (see the note on `target_met` below). Mean ± 95% confidence interval: over the 10 training seeds for PPO, over the 20 evaluation episodes for baselines. These two intervals are not directly comparable.


## Notes and known caveats

- **H1 in notebooks 02 and 04.** The code uses the final H1 (higher expected mAP than the best baseline, at no higher energy). The tables report `gain`, `beats_baseline` and `energy_ok`. The CSV files already in `results/` and the notebooks in `notebooks/executed_on_colab/` come from the earlier run, so they still show a `target_met` column for the old 15% target and the old H1 text. Ignore that column; the numbers are the same.
- **Detector profile.** The main study uses placeholder latency, accuracy, and energy values. Only the robustness check uses timings, and those are scaled estimates.
- **Entropy coefficient.** The pilot that chose 0.03 (seed 0, N = 1 and 8) was scored on the test traces, which may favor PPO slightly. The baseline parameters were tuned on validation traces only.
- **Lumos5G throughput is downlink**, used here as a proxy for uplink.

## Data and citation

Throughput traces: Lumos5G v1.0 (CC BY 4.0). A. Narayanan et al., "Lumos5G: Mapping and predicting commercial mmWave 5G throughput," *Proc. ACM IMC*, 2020, doi:10.1145/3419394.3423629. The notebooks embed only the per-second throughput series of the 118 runs (46 driving, 72 walking).

Other sources: YOLOv8 (Ultralytics) for detector accuracy, and the Jetson Orin Nano benchmark by H. Choi (github.com/hokwangchoi/jetson-orin-nano-benchmarks) for the latency anchor. Full references are in the report.

## License

The code is released under the MIT License (see `LICENSE`). The Lumos5G throughput data embedded in the notebooks is not covered by it: it remains under its own CC BY 4.0 license (see the citation above). The report text and figures are not covered by the MIT License. All rights reserved.

## AI use disclosure

The author ran all experiments on Google Colab and is responsible for the results and text. Claude (Anthropic) was used to help with the simulator code, and analysis and interpretation of the results. The Lumos5G dataset is released under CC BY 4.0.
