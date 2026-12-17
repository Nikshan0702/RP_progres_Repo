# DAPN Slakh Training Package

A **self-contained, portable** package for training the **InverseFXNet**
(Differentiable Audio Processing Network Inverse FX Chain Predictor)
using the **Slakh2100-redux** dataset.

Move this folder + the `slakh2100_flac_redux/` dataset to any PC and run.

---

## 📁 Package Structure

```
slakh_training_package/
│
├── generate.sh                  ← Step 1: Generate training data
├── train.sh                     ← Step 2: Train the model
├── requirements.txt             ← Python dependencies
│
├── dataset/
│   ├── slakh_generator.py       ← Loads Slakh stems → applies FX → saves dry/wet pairs
│   ├── dapn_dataset.py          ← PyTorch Dataset/DataLoader for training
│   └── synthetic_slakh/         ← Generated data goes here (created by generate.sh)
│       ├── train/
│       │   ├── audio/           ← dry/wet .wav pairs
│       │   └── metadata.jsonl   ← labels for each sample
│       ├── val/
│       └── test/
│
├── models/
│   └── inverse_fx_net.py        ← InverseFXNet model architecture
│
├── common/                      ← Shared utilities
│   ├── audio_types.py
│   ├── config_loader.py
│   ├── fx_schema.py
│   ├── losses.py
│   ├── parameter_mapper.py
│   └── validation.py
│
├── dapn/                        ← Differentiable Audio Processing Network
│   ├── dapn.py
│   ├── fx_chain.py
│   ├── base_effect.py
│   └── effects/
│       ├── eq.py
│       ├── compressor.py
│       ├── delay.py
│       ├── reverb.py
│       ├── distortion.py
│       ├── chorus.py
│       └── flanger.py
│
├── config/
│   ├── system_config.yaml       ← Audio settings (sample rate, channels, etc.)
│   └── effects_config.yaml      ← FX parameter ranges
│
├── audio_io.py                  ← WAV file I/O utilities
├── train.py                     ← Main training loop (InverseFXNet)
└── checkpoints/                 ← Saved model checkpoints (created during training)
```

---

## 🗂️ Dataset Placement

Place the Slakh dataset folder **next to** (or inside) this package:

```
slakh_training_package/          ← this folder
slakh2100_flac_redux/            ← place Slakh data HERE (same level), OR
    ├── train/
    ├── validation/
    ├── test/
    └── omitted/                 ← ignored automatically
```

> ⚠️ The `omitted/` folder inside Slakh is automatically excluded.
> Never use it — it contains duplicate MIDIs that cause data leakage.

---

## ⚙️ Setup (New PC)

### 1. Install PyTorch with CUDA (for NVIDIA GPU)

If your laptop runs Windows or Linux with an NVIDIA GPU, install PyTorch with CUDA first:
```bash
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121
```

Then install the remaining dependencies:
```bash
pip install -r requirements.txt
```

> If you are on a system with a managed Python (macOS Homebrew, Debian, etc.):
> ```bash
> pip install -r requirements.txt --break-system-packages
> ```

### 2. Verify GPU (optional but recommended)

```bash
python3 -c "import torch; print('CUDA:', torch.cuda.is_available()); print('MPS:', torch.backends.mps.is_available())"
```

---

## 🚀 How to Run

### Step 1 — Generate synthetic training data

```bash
# Default (Research Scale): 30,000 train / 3,000 val / 2,000 test samples, 2s each
bash generate.sh

# Or custom sample counts (e.g. for quick test: 2000 500 250)
bash generate.sh 2000 500 250

# Custom Slakh location (if placed elsewhere)
SLAKH_DIR=/path/to/slakh2100_flac_redux bash generate.sh
```

This creates:
```
dataset/synthetic_slakh/train/metadata.jsonl   (~30,000 lines)
dataset/synthetic_slakh/val/metadata.jsonl     (~3,000 lines)
dataset/synthetic_slakh/test/metadata.jsonl    (~2,000 lines)
dataset/synthetic_slakh/train/audio/           (pairs of dry/wet .wav)
```

### Step 2 — Train the model

```bash
bash train.sh

# Or with custom settings
EPOCHS=50 BATCH_SIZE=32 LR=5e-4 bash train.sh
```

Best model is saved to `checkpoints/best_model.pth`.

---

## 🎛️ Manual Commands (without shell scripts)

```bash
# Generate train split (30,000 research clips)
python3 dataset/slakh_generator.py \
  --slakh_dir   slakh2100_flac_redux \
  --output_dir  dataset/synthetic_slakh \
  --split       train \
  --num_samples 30000 \
  --duration    2.0 \
  --seed        42

# Generate val split (3,000 clips)
python3 dataset/slakh_generator.py \
  --slakh_dir   slakh2100_flac_redux \
  --output_dir  dataset/synthetic_slakh \
  --split       val \
  --num_samples 3000 \
  --seed        123

# Generate test split (2,000 clips)
python3 dataset/slakh_generator.py \
  --slakh_dir   slakh2100_flac_redux \
  --output_dir  dataset/synthetic_slakh \
  --split       test \
  --num_samples 2000 \
  --seed        999

# Train (50 epochs, batch size 32, 4 worker threads)
python3 train.py \
  --train_metadata dataset/synthetic_slakh/train/metadata.jsonl \
  --val_metadata   dataset/synthetic_slakh/val/metadata.jsonl \
  --epochs 50 \
  --batch_size 32 \
  --num_workers 4 \
  --lr 1e-3
```

---

## 📊 Dataset Counts & Breakdown (Slakh2100-redux)

### 1. Split Counts
| Split | Tracks | Usable Stems | Total Available 2s Slices | Research Generated Clips |
|---|---|---|---|---|
| **train** | 1,289 | 13,546 | ~1,557,790 | **30,000 clips** |
| **validation** | 270 | 2,833 | ~325,795 | **3,000 clips** |
| **test** | 151 | 1,539 | ~176,985 | **2,000 clips** |
| **Total** | **1,710** | **17,918** | **~2,060,570** | **35,000 clips** |

### 2. Instrument Family Distribution (All Usable Splits)
| Instrument Class | Usable Stems | Percentage |
|---|---|---|
| **Guitar** | 4,444 | 24.8% |
| **Piano** | 2,826 | 15.8% |
| **Strings (continued)** | 2,747 | 15.3% |
| **Bass** | 1,800 | 10.0% |
| **Drums** | 1,710 | 9.5% |
| **Synth Pad** | 743 | 4.1% |
| **Brass** | 693 | 3.9% |
| **Reed** | 634 | 3.5% |
| **Organ** | 603 | 3.4% |
| **Pipe** | 554 | 3.1% |
| **Synth Lead** | 490 | 2.7% |
| **Chromatic Percussion** | 350 | 2.0% |
| **Strings** | 324 | 1.8% |
| **TOTAL** | **17,918** | **100.0%** |

---

## 🤖 Model: InverseFXNet

| Property | Value |
|---|---|
| Input | Dry audio + Wet audio (B, 1, T) |
| Front-end | Log-Mel Spectrogram (3-channel: dry, wet, delta) |
| Backbone | 4-stage 2D Residual CNN |
| Output 1 | 7-dim effect presence logits (BCE loss) |
| Output 2 | 29-dim continuous parameter predictions (MSE loss) |
| Effects | EQ, Compressor, Delay, Reverb, Distortion, Chorus, Flanger |

---

## ⚙️ Configuration

Edit `config/system_config.yaml` to change audio settings:
```yaml
audio:
  sample_rate: 44100      # Hz
  channels: 1             # mono
  max_duration_seconds: 10
```

Edit `config/effects_config.yaml` to change FX parameter ranges.

---

## 📦 What to Copy to the New PC

```
✅ slakh_training_package/     (this entire folder)
✅ slakh2100_flac_redux/        (the dataset — ~83 GB usable splits)
❌ omitted/                     (skip — duplicate data, not needed)
```

Total transfer size: ~83 GB (dataset) + ~2 MB (code)
