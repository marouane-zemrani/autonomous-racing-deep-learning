# Autonomous Racing with Deep Learning

**Vision-based autonomous driving in DonkeySim using PyTorch, behavioral cloning and DAgger (Dataset Aggregation).**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CNN-EE4C2C?logo=pytorch&logoColor=white)
![Simulator](https://img.shields.io/badge/Simulator-DonkeySim-blue)
![Team benchmark](https://img.shields.io/badge/Team%20benchmark-39%2F39%20clean%20laps-brightgreen)

![Camera views and benchmark lap times across eight circuits](docs/banner.png)

## Project overview

This academic team project develops a learned racing policy that controls a simulated vehicle using RGB camera frames and measured speed. The objective is to complete consecutive laps without collisions, leaving the road or automatic recovery interventions during the race.

- **Data:** approximately 41,000 images from 62 runs across eight circuits, according to the original project documentation.
- **Learning:** supervised behavioral cloning followed by iterative DAgger data collection.
- **Deployment:** lightweight CNN inference on CPU, with a target-speed controller for throttle and braking.
- **Evaluation:** closed-loop racing, with track geometry used for scoring rather than as an input to the learned policy.

## Architecture and learning pipeline

```mermaid
flowchart TD
    A[Expert: pure pursuit and speed planning] --> B[Camera frames and expert labels]
    B --> C[Cleaning, preprocessing and augmentation]
    C --> D[Train CNN with behavioral cloning]
    D --> E[Closed-loop simulator rollout]
    E --> F[DAgger: expert labels learner states]
    F --> B
    D --> G[Final race evaluation]
```

At inference, a 160 × 120 RGB frame is cropped and resized to 80 × 40. Four convolutional layers extract visual features, which are combined with normalized measured speed in the main checkpoint. A fully connected head predicts steering and target speed. A separate feedback rule converts target speed into throttle or brake.

```mermaid
flowchart LR
    A[RGB image] --> B[Crop and resize]
    B --> C[Four convolutional layers]
    C --> D[Fully connected head]
    S[Measured speed] --> D
    D --> E[Steering]
    D --> F[Target speed]
    F --> G[Speed controller]
    S --> G
    G --> H[Throttle and brake]
```

The expert uses track geometry to generate training labels. During racing, the learned policy does not receive track position, centerline coordinates or cross-track error. The speed controller does use measured speed.

## Experimental results

The original team's recorded benchmark for `models/race5.pt` reports **13 successful three-lap runs and 39 clean laps**. A clean lap means no detected off-road event or disallowed collision under the project's race scoring rules.

| Circuit | Successful runs | Clean laps | Best lap (s) |
|---|---:|---:|---:|
| Circuit Launch | 2/2 | 6/6 | 14.20 |
| Mini Monaco | 2/2 | 6/6 | 18.90 |
| Mountain Track | 2/2 | 6/6 | 16.65 |
| Generated Track | 3/3 | 9/9 | 8.25 |
| Robo Racing League 1 | 1/1 | 3/3 | 16.00 |
| Warren | 1/1 | 3/3 | 12.85 |
| Warehouse | 1/1 | 3/3 | 11.80 |
| Waveshare | 1/1 | 3/3 | 4.85 |
| **Total** | **13/13** | **39/39** | — |

Source: [original race logs](logs/race_tests.txt). These are team-reported simulator results, not a new independent benchmark.

![Comparison of earlier and later CNN race trajectories](report/figures/races.png)

**Limitations:** the final checkpoint was trained using all eight benchmark circuits, so these results do not establish generalization to unseen tracks. The alternative `race5_cam.pt` removes measured speed from the CNN input, but its existing throttle/brake controller still uses speed telemetry.

## Quick start

Clone the repository and install the original dependencies:

```bash
git clone https://github.com/marouane-zemrani/autonomous-racing-deep-learning.git
cd autonomous-racing-deep-learning
pip install -r requirements.txt
```

Start DonkeySim (SDSandbox) and leave it on the main menu. The original client uses TCP port 9091.

```bash
python race.py --scene mini_monaco --laps 3 --model models/race5.pt
```

### Alternative simulator client

This fork adds an SDClient-based compatibility driver for simulator builds where the original client fails to receive camera telemetry. It requires `gym_donkeycar` in addition to the original dependencies.

```bash
python test_race5_sdclient.py --check-camera
```

Restart the simulator at the menu before driving:

```bash
python test_race5_sdclient.py --scene roboracingleague_1 --seconds 60
```

The compatibility driver preserves the trained model, camera dimensions and inference pipeline. It logs controls, speed and inference latency to CSV, without automatic resets or formal lap scoring. Marouane reproduced visual driving tests using this approach on his local simulator; these tests are distinct from the team's benchmark above.

## Repository guide

| Component | Files |
|---|---|
| Simulator interface | `config.py`, `simlink.py`, `test_race5_sdclient.py` |
| Expert policy and track geometry | `expert.py`, `track.py` |
| Data collection and preprocessing | `record_all.py`, `drive.py`, `dataset.py` |
| CNN and training | `model.py`, `train.py` |
| Evaluation | `race.py`, `survey_tracks.py`, `check_setup.py` |
| Trained checkpoints | [models/](models/) |
| Experimental evidence | [logs/](logs/), [report/](report/) |

The original code layout is retained so that existing scripts and imports continue to work.

## Training and reproducibility

The raw image dataset is not committed to Git. See the [upstream releases](https://github.com/meddhajji/donkeycar-autopilot/releases) for the original dataset archive, or collect data with the simulator.

```bash
python record_all.py
python dataset.py --all
python train.py mymodel --all
python survey_tracks.py --model models/mymodel.pt --laps 2
```

For details on iterative DAgger collection, dataset splits, configuration and model variants, see:

- [ML pipeline](ML_PIPELINE.md)
- [Technical report (PDF)](report/report.pdf)
- [Developer guide](DEVELOPER_GUIDE.md)
- [Simulator setup notes](SETUP_NOTES.md)

## Team and attribution

**Transformers Prime** — academic Deep Learning project, course of Réda DEHAK.

Wendmanegda Barthélémy KABORE, Mohamed HAJJI, Bilal JAOUAD, Marouane ZEMRANI and Yassine HANNANE.

This repository is Marouane Zemrani's fork of the [original team repository](https://github.com/meddhajji/donkeycar-autopilot). The original implementation, trained checkpoints, experimental results and commit history remain attributed to the team. The fork adds documentation and an alternative simulator test client. No claim of sole authorship is made.
