![DeepSleep 2.0: sleep arousal segmentation from full-night polysomnography](https://raw.githubusercontent.com/rfonod/deepsleep2/main/assets/deepsleep2_banner.png)

[![GitHub Release](https://img.shields.io/github/v/release/rfonod/deepsleep2?include_prereleases)](https://github.com/rfonod/deepsleep2/releases) [![License](https://img.shields.io/github/license/rfonod/deepsleep2)](https://github.com/rfonod/deepsleep2/blob/main/LICENSE) [![GitHub Issues](https://img.shields.io/github/issues/rfonod/deepsleep2)](https://github.com/rfonod/deepsleep2/issues) [![Python](https://img.shields.io/badge/python-3.8%2B-blue)](https://www.python.org/) [![PyTorch](https://img.shields.io/badge/PyTorch-1.9%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/) [![Open Access](https://img.shields.io/badge/Journal-10.3390%2Fai3010010-blue)](https://doi.org/10.3390/ai3010010) [![Model Weights](https://img.shields.io/badge/🤗%20Model-rfonod%2Fdeepsleep2-yellow)](https://huggingface.co/rfonod/deepsleep2) [![Archived Code](https://img.shields.io/badge/Zenodo-Software%20Archive-blue)](https://doi.org/10.5281/zenodo.13964321)

**DeepSleep 2.0** is a compact, [U-Net](https://arxiv.org/abs/1505.04597)-inspired **1D fully convolutional network** that segments non-apnea **sleep arousals** from full-length, multi-channel **polysomnographic (PSG)** recordings at native **5-millisecond resolution**. With only **740,551 trainable parameters**, it is a lightweight successor to [DeepSleep](https://www.nature.com/articles/s42003-020-01542-8), the network that achieved the highest unofficial score in the [2018 PhysioNet/CinC Challenge](https://physionet.org/content/challenge-2018/1.0.0/), reaching comparable accuracy at a fraction of the depth, memory, and compute. Full details are in the open-access paper published in *[AI](https://doi.org/10.3390/ai3010010)* (MDPI, 2022).

![Animated 300-second, 13-channel PSG window with the predicted arousal probability and the scored arousal](assets/sample_300s_example_animation.gif)

🎬 A 300-second window of a 13-channel PSG recording with the model's predicted arousal probability (red) and the scored label (white). Hatched regions were not scored and are excluded from the loss and the metrics.

> [!NOTE]
> Training (or re-scoring) requires the ~135 GB PhysioNet/CinC 2018 Challenge `training` folder. See [`data/README.md`](data/README.md) for download instructions. The pretrained checkpoints are downloaded from [Hugging Face](https://huggingface.co/rfonod/deepsleep2) on first use and the test scores are cached in this repository, so you can reproduce the results table below **without the dataset and without a GPU**.

## Overview

Sleep arousals are brief intrusions of wakefulness that fragment sleep. Detecting them from PSG is laborious to do by hand and highly imbalanced (arousals are sparse). DeepSleep 2.0 casts this as a **dense, per-sample segmentation** problem: it consumes an entire night of raw multi-channel signal and outputs an arousal probability for every 5 ms time step in a single forward pass, with no windowing or patching at inference.

### Key Features

- 🪶 **Compact**: a 5-level encoder/decoder with just **740,551** parameters (vs. 11 levels in the original DeepSleep).
- 🌊 **Full-length input**: processes complete raw PSG recordings end-to-end, padded and centered to 2²³ (8,388,608) samples.
- ⏱️ **Native 5 ms resolution**: one prediction per input sample at 200 Hz, no post-hoc upsampling.
- 🎚️ **Aggressive multi-scale pooling**: downsampling factors of 4, 8, 16, 32 keep the network shallow yet wide in receptive field.
- 🎭 **Masked BCE loss**: unscored regions (label `-1`) are excluded from the objective.
- 📊 **AUPRC-first evaluation**: the primary metric for this heavily imbalanced task, scored with the official PhysioNet [`score2018.py`](score2018.py).
- 🧪 **Signal-space augmentations**: magnitude scaling, related-channel shuffling, and Gaussian channel injection, applied on-the-fly during training.

## Architecture

![DeepSleep 2.0 network architecture](assets/Unet.png)

🔍 The DeepSleep 2.0 architecture: a 1D U-Net with a five-level encoder/decoder and skip connections, shown as configured for the pretrained models (`LINEAR = true`).

The network ([`architectures/architecture_v1.py`](architectures/architecture_v1.py)) is a 1D adaptation of the classic 2D U-Net:

- **Building block (`DoubleConv`)**: two `Conv1d` layers (kernel size 7, padding 3, no bias), each followed by `BatchNorm1d` and `ReLU`.
- **Encoder**: an input conv (13 → 15 channels) followed by four `Down` blocks (`MaxPool1d` → `DoubleConv`) that progressively widen the representation (15 → 30 → 60 → 120 → 120) while pooling by 4, 8, 16, and 32. With transposed convolutions (`LINEAR = false`), the bottleneck has 240 channels and the network about 2.26 M parameters.
- **Decoder**: four symmetric `Up` blocks that upsample (linear interpolation by default, or transposed convolution), concatenate the corresponding encoder skip connection, and apply a `DoubleConv`.
- **Output head (`OutConv`)**: a 1×1 `Conv1d` to a single channel; a `Sigmoid` is applied only at scoring time (training uses raw logits with a numerically stable BCE-with-logits loss).
- **Initialization**: Xavier-uniform on all convolutional weights with ReLU gain.

Compared to the original DeepSleep (depth 11, 480-channel bottleneck), DeepSleep 2.0 halves the depth and quarters the bottleneck width, trading a modest accuracy drop for a much lighter, faster model.

## Dataset

The model is trained and evaluated on the [PhysioNet/CinC 2018 Challenge](https://physionet.org/content/challenge-2018/1.0.0/) *"You Snooze You Win"* dataset: **994** annotated training recordings (plus **989** test recordings whose labels are not public, so they are not used here), each roughly 7 to 8 hours long, sampled at **200 Hz**. Each recording provides **13 physiological channels**:

| # | Channel | Modality |
|---|---------|----------|
| 0–5 | F3-M2, F4-M1, C3-M2, C4-M1, O1-M2, O2-M1 | EEG (electroencephalography) |
| 6 | E1-M2 | EOG (electrooculography) |
| 7 | Chin | EMG (chin) |
| 8–9 | ABD, Chest | Respiratory effort (abdomen, chest) |
| 10 | Airflow | Respiration |
| 11 | SaO₂ | Oxygen saturation |
| 12 | ECG | Single-lead electrocardiogram |

Per-sample labels are **1** (arousal), **0** (non-arousal), or **−1** (unscored, masked from the loss). Preprocessing ([`utils.py`](utils.py)) zero-pads and centers every recording to 2²³ samples, optionally applies per-channel Z-score normalization, and caches the result as `.h5py` for fast reloading.

<p align="center">
  <img src="assets/distribution1.png" width="45%" alt="Distribution of sleep arousals across records">
  <img src="assets/distribution2.png" width="45%" alt="Relationship between arousal metrics and sleep duration">
</p>

<p align="center"><em>Left: the sparse, heterogeneous distribution of arousals across recordings. Right: arousal metrics vs. sleep duration.</em></p>

## Results

Evaluated on a held-out test set of **249 recordings**, using the official PhysioNet gross **AUPRC** (area under the precision-recall curve) and gross **AUROC**. For this highly imbalanced task, **AUPRC is the headline metric**.

| Model | Z-norm | Augmentations | Gross AUPRC | Gross AUROC | Test BCE loss |
|-------|:------:|---------------|:-----------:|:-----------:|:-------------:|
| `model_0` | ✗ | MagScale | 0.3879 | 0.8789 | 0.1770 |
| `model_1` | ✓ | MagScale | 0.4437 | 0.8944 | 0.1666 |
| **`model_2`** ⭐ | ✓ | MagScale + RandShuffle | **0.4504** | **0.9012** | **0.1643** |
| `model_3` | ✓ | MagScale + RandShuffle + Gaussian | 0.4071 | 0.8951 | 0.1700 |
| *DeepSleep (reference, ensemble)* | n/a | n/a | *0.550* | *0.927* | *n/a* |

The best configuration (`model_2`) reaches **0.4504 AUPRC / 0.9012 AUROC**, close to the far larger original DeepSleep ensemble, while remaining compact. Z-score normalization and related-channel shuffling both help; the novel Gaussian channel-injection augmentation did not improve over channel-shuffling alone.

<p align="center">
  <img src="assets/auprc.png" width="45%" alt="Per-record AUPRC distribution">
  <img src="assets/auroc.png" width="45%" alt="Per-record AUROC distribution">
</p>

<p align="center"><em>Distributions of per-record AUPRC (left) and AUROC (right) across the 249 test recordings.</em></p>

<details>
<summary><b>📈 Per-model AUPRC-vs-AUROC correlation (all four configs)</b></summary>

<p align="center">
  <img src="assets/auprc_vs_auroc_0.png" width="45%" alt="model_0 AUPRC vs AUROC">
  <img src="assets/auprc_vs_auroc_1.png" width="45%" alt="model_1 AUPRC vs AUROC">
  <br>
  <img src="assets/auprc_vs_auroc_2.png" width="45%" alt="model_2 AUPRC vs AUROC">
  <img src="assets/auprc_vs_auroc_3.png" width="45%" alt="model_3 AUPRC vs AUROC">
</p>

<p align="center"><em>Subject-wise AUPRC vs. AUROC for <code>model_0</code> to <code>model_3</code> (top-left to bottom-right).</em></p>

</details>

## Pretrained Models

Four trained configurations are available under [`models/`](models). Each folder contains the `hyperparameters.txt` config, the `records.csv` train/validation/test split, and cached `test_loss_<epoch>` / `test_score_<epoch>` pickles for the best epoch.

The checkpoints are hosted on Hugging Face at [`rfonod/deepsleep2`](https://huggingface.co/rfonod/deepsleep2), one `my_checkpoint_<epoch>.pth.tar` per training epoch (the latest one stores the full training/validation loss history). In evaluation mode, the notebook downloads the best and the latest checkpoint of the selected model (about 18 MB) when its folder has none. To get all epochs of a model (180 to 260 MB), run:

```bash
hf download rfonod/deepsleep2 --revision v1.2.0 --include "model_2/*.pth.tar" --local-dir models
```

In the legacy environment, use `huggingface-cli download` instead of `hf download`.

| Config | Z-norm | Augmentations | Best epoch | AUPRC | AUROC |
|--------|:------:|---------------|:----------:|:-----:|:-----:|
| [`model_0`](models/model_0) | ✗ | MagScale | 20 | 0.3879 | 0.8789 |
| [`model_1`](models/model_1) | ✓ | MagScale | 12 | 0.4437 | 0.8944 |
| [`model_2`](models/model_2) ⭐ | ✓ | MagScale + RandShuffle | 21 | 0.4504 | 0.9012 |
| [`model_3`](models/model_3) | ✓ | MagScale + RandShuffle + Gaussian | 18 | 0.4071 | 0.8951 |

All configs share the same recipe: Adam (lr = 1e-4, weight decay = 1e-5), batch size 2, up to 50 epochs with early stopping (patience 7), seed 1, and mixed-precision training. The "best epoch" is the checkpoint with the lowest validation loss.

## Installation

```bash
git clone https://github.com/rfonod/deepsleep2.git
cd deepsleep2

python -m venv .venv && source .venv/bin/activate   # or use conda
pip install -r requirements.txt
```

Up to v1.1.0 the checkpoints were part of the repository, so a full clone still downloads about 0.8 GB of history. Add `--depth 1` to `git clone` to skip it. A CUDA-capable GPU is strongly recommended for training (inference also runs on CPU). Install a [CUDA-enabled PyTorch build](https://pytorch.org/get-started/locally/) to use the GPU.

<details>
<summary><b>🕰️ Reproduce the exact paper environment</b></summary>

The published results were produced with Python 3.8 and PyTorch 1.9. To recreate that environment with the exact pinned package versions:

```bash
pip install -r requirements-legacy.txt
```

The notebook is backward-compatible: an AMP compatibility shim automatically uses the modern `torch.amp` API on PyTorch ≥ 2.4 and falls back to `torch.cuda.amp` on older installs, so the same code runs on both stacks.

</details>

## Usage

Everything runs through the [`deep_sleep2.ipynb`](deep_sleep2.ipynb) notebook, executed top-to-bottom. Set the **Main Switches** in the first code cell:

```python
MODEL_NAME      = 'model_2'  # which config under ./models to use: model_0 .. model_3
TRAIN_MODE      = True       # True = train; False = evaluate the existing checkpoints
LOAD_CHECKPOINT = False      # training only: resume from the latest checkpoint
```

### Evaluate a pretrained model (no dataset, no GPU needed)

Set `TRAIN_MODE = False` and run all cells. The notebook downloads the checkpoints of the selected model if needed, loads the latest one, uses its loss history to pick the epoch with the lowest validation loss, loads that checkpoint, and prints the test loss and gross AUROC / AUPRC. The pretrained models have cached test scores, so this reproduces the results table above in seconds. If the cache is missing (or you delete it), the test set is scored from scratch, which requires the dataset.

### Train a model

1. Download the PhysioNet `training` folder into `data/training` (see [`data/README.md`](data/README.md)).
2. Set `TRAIN_MODE = True` and run all cells. The notebook will:
   - build `RECORDS.txt` manifests and preprocess/cache every recording to `.h5py` (once; later runs reuse the cache);
   - split the records 60% train / 15% validation / 25% test. If the model folder already holds a `records.csv`, that split is reused, so retraining a pretrained model uses exactly the paper's split; delete `records.csv` to draw a new one;
   - train with on-the-fly augmentations and early stopping, saving `my_checkpoint_<epoch>.pth.tar` after every epoch;
   - score the best (lowest validation loss) checkpoint on the test set with the official scorer and cache the result.

Training from scratch overwrites the checkpoints and cached test results in the model folder. To continue an interrupted run instead, set `LOAD_CHECKPOINT = True`. Without a CUDA GPU the notebook falls back to the CPU, which is fine for evaluation but impractically slow for training.

### Custom configurations

To try a new configuration, create `models/<name>/hyperparameters.txt` (copy an existing one) and set `MODEL_NAME = '<name>'`. The JSON keys are:

| Key | Meaning |
|-----|---------|
| `ARCHITECTURE_NAME` | module in `architectures/` that defines `DeepSleepNet` (e.g. `architecture_v1`) |
| `CHANNELS` | strictly increasing list of channel indices to use (0–12, see the channel table above) |
| `Z_NORM` | per-channel Z-score normalization of each recording |
| `LINEAR` | decoder upsampling: linear interpolation (`true`) or transposed convolution (`false`) |
| `TRANSFORMS` | training augmentations, any of `MagScale`, `MagScaleRandCh`, `RandShuffle`, `AddRandGaussian2All`, `InjectRandGaussian`, `TimeScale` (see [`transforms.py`](transforms.py)) |
| `LEARNING_RATE`, `DECAY_RATE` | Adam learning rate and weight decay |
| `BATCH_SIZE`, `NUM_WORKERS`, `PIN_MEMORY` | DataLoader settings |
| `MAX_NUM_EPOCHS`, `STOP_STRIP` | epoch limit and early-stopping patience (in epochs) |
| `SEED`, `DEVICE` | random seed and device (`cuda`; falls back to `cpu` if no GPU is found) |

## Repository Structure

```text
deepsleep2/
├── deep_sleep2.ipynb          # main notebook: preprocessing, training, evaluation
├── architectures/
│   └── architecture_v1.py     # DeepSleepNet, the 1D U-Net
├── dataset.py                 # CustomDataset reading the cached records
├── transforms.py              # training augmentations (MagScale, RandShuffle, ...)
├── losses.py                  # masked BCE / BCE-with-logits losses
├── utils.py                   # PSG I/O, padding, Z-normalization, caching, checkpoint download
├── score2018.py               # official PhysioNet 2018 AUPRC/AUROC scorer
├── models/                    # 4 pretrained configs + results (checkpoints on Hugging Face)
├── data/                      # dataset download scripts (data itself not shipped)
├── assets/                    # figures used in this README and the paper
├── requirements.txt           # modern dependencies (Python 3.8+, PyTorch 2+)
└── requirements-legacy.txt    # exact frozen paper environment (PyTorch 1.9)
```

## Citation

If you use DeepSleep 2.0 in your research, please cite the paper:

```bibtex
@Article{Fon22a,
  author    = {Fonod, Robert},
  title     = {{DeepSleep 2.0: Automated Sleep Arousal Segmentation via Deep Learning}},
  journal   = {AI},
  year      = {2022},
  volume    = {3},
  number    = {1},
  pages     = {164-179},
  doi       = {10.3390/ai3010010},
  publisher = {MDPI},
}
```

Please also consider citing the original [**DeepSleep**](https://www.nature.com/articles/s42003-020-01542-8) paper.

## Acknowledgements

- The [PhysioNet/CinC 2018 Challenge](https://physionet.org/content/challenge-2018/1.0.0/) organizers for the *You Snooze You Win* dataset and the official [`score2018.py`](score2018.py) scoring script.
- The authors of the original [DeepSleep](https://www.nature.com/articles/s42003-020-01542-8) architecture, on which this compact model is based.

## Contributing

Contributions are welcome. Please open a [GitHub Issue](https://github.com/rfonod/deepsleep2/issues) or submit a pull request.

## License

This project is distributed under the MIT License. See the [LICENSE](LICENSE) file for details.
