# DAPN: Differentiable Audio Processing Network

> **Project Context:**  
> DAPN is the differentiable DSP audio processing environment component of the undergraduate research project:  
> *"Collaborative Audio Effects Chain Synthesis via Differentiable Reinforcement Learning and Human-in-the-Loop Personalisation"*

---

## ⚡ Quick Test Commands Reference (`test1` – `test10`)

All 10 test audio pairs are in `data/samples/`. For full details, see [**`COMMANDS_README.md`**](./docs/COMMANDS_README.md).

| Test Name | Effects | Prediction Command | RL Execution Command |
| :--- | :--- | :--- | :--- |
| **`test1`** | `EQ` | `python3 src/scripts/predict_fx.py --dry data/samples/test1_dry.wav --wet data/samples/test1_wet.wav` | `python3 src/rl/process_pair.py --dry data/samples/test1_dry.wav --wet data/samples/test1_wet.wav --output results/test1_output.wav` |
| **`test2`** | `Compressor` | `python3 src/scripts/predict_fx.py --dry data/samples/test2_dry.wav --wet data/samples/test2_wet.wav` | `python3 src/rl/process_pair.py --dry data/samples/test2_dry.wav --wet data/samples/test2_wet.wav --output results/test2_output.wav` |
| **`test3`** | `Reverb` | `python3 src/scripts/predict_fx.py --dry data/samples/test3_dry.wav --wet data/samples/test3_wet.wav` | `python3 src/rl/process_pair.py --dry data/samples/test3_dry.wav --wet data/samples/test3_wet.wav --output results/test3_output.wav` |
| **`test4`** | `EQ ➔ Comp` | `python3 src/scripts/predict_fx.py --dry data/samples/test4_dry.wav --wet data/samples/test4_wet.wav` | `python3 src/rl/process_pair.py --dry data/samples/test4_dry.wav --wet data/samples/test4_wet.wav --output results/test4_output.wav` |
| **`test5`** | `Comp ➔ EQ` | `python3 src/scripts/predict_fx.py --dry data/samples/test5_dry.wav --wet data/samples/test5_wet.wav` | `python3 src/rl/process_pair.py --dry data/samples/test5_dry.wav --wet data/samples/test5_wet.wav --output results/test5_output.wav` |
| **`test6`** | `Comp ➔ Reverb` | `python3 src/scripts/predict_fx.py --dry data/samples/test6_dry.wav --wet data/samples/test6_wet.wav` | `python3 src/rl/process_pair.py --dry data/samples/test6_dry.wav --wet data/samples/test6_wet.wav --output results/test6_output.wav` |
| **`test7`** | `EQ ➔ Reverb` | `python3 src/scripts/predict_fx.py --dry data/samples/test7_dry.wav --wet data/samples/test7_wet.wav` | `python3 src/rl/process_pair.py --dry data/samples/test7_dry.wav --wet data/samples/test7_wet.wav --output results/test7_output.wav` |
| **`test8`** ★ | `EQ ➔ Comp ➔ Reverb` | `python3 src/scripts/predict_fx.py --dry data/samples/test8_dry.wav --wet data/samples/test8_wet.wav` | `python3 src/rl/process_pair.py --dry data/samples/test8_dry.wav --wet data/samples/test8_wet.wav --output results/test8_output.wav` |
| **`test9`** | `Comp ➔ EQ ➔ Reverb` | `python3 src/scripts/predict_fx.py --dry data/samples/test9_dry.wav --wet data/samples/test9_wet.wav` | `python3 src/rl/process_pair.py --dry data/samples/test9_dry.wav --wet data/samples/test9_wet.wav --output results/test9_output.wav` |
| **`test10`** | `EQ ➔ Comp ➔ Reverb` | `python3 src/scripts/predict_fx.py --dry data/samples/test10_dry.wav --wet data/samples/test10_wet.wav` | `python3 src/rl/process_pair.py --dry data/samples/test10_dry.wav --wet data/samples/test10_wet.wav --output results/test10_output.wav` |

*For Cold-Start (sequential multi-step execution from scratch), add `--cold-start` to any RL command above.*

---

> [!IMPORTANT]  
> **Scope Notice (MVP Stage):**  
> This repository contains only the **DAPN MVP** (differentiable audio processing network, canonical FX schema, parameter mapping, and unit tests).  
> The **GRRL-Agent**, **Inverse FX Chain Predictor**, **PPO/GAE Reinforcement Learning**, **PTA / preference learning / XAI**, and **Transformer models** are future integration stages and are intentionally **NOT** implemented in this repository.

---

## 1. Architecture Overview

DAPN provides a clean, PyTorch-native, end-to-end differentiable audio effects execution environment.

```
                    ┌─────────────────────────┐
                    │ Canonical FX-Chain Dict │
                    └───────────┬─────────────┘
                                │
                                ▼
                     ┌──────────────────────┐
                     │   FXChainValidator   │ (checks schema, ranges, lengths)
                     └──────────┬───────────┘
                                │ FXChainSpec
                                ▼
                     ┌──────────────────────┐
      Audio Tensor ─►│       FXChain        │
      (B, C, T)      └──────────┬───────────┘
                                │ Sequential Execution
                     ┌──────────┴───────────┐
                     │  1. EQ               │  (biquad peaking filter via TIR)
                     │  2. Compressor       │  (soft-knee RMS feedforward)
                     │  3. Delay            │  (fractional-delay multi-tap)
                     │  4. Reverb           │  (Schroeder comb + all-pass)
                     └──────────┬───────────┘
                                │
                                ▼
                    ┌─────────────────────────┐
                    │ Processed Audio Tensor  │ ──► Loss ──► loss.backward()
                    │ (same shape, float32)   │              (Autograd preserved)
                    └─────────────────────────┘
```

### Project Layout

Run every command from the project root.

```
RP2_A/
├── src/                        # all code
│   ├── common/                 # config loader, schema, losses, checkpoints, audio_io.py, paths.py
│   ├── dapn/                   # differentiable effects (EQ, Compressor, Delay, Reverb, Distortion, Chorus, Flanger)
│   ├── models/                 # InverseFXNet predictor
│   ├── rl/                     # GRRL agent, PPO baseline, training, evaluation, dashboard (rl/visualization)
│   ├── dataset/                # dataset loader, generators, migration, split tools (code only)
│   ├── scripts/                # train.py, predict_fx.py, evaluate_*.py, compare_models.py, PDF report tools
│   ├── examples/               # small runnable demos
│   └── slakh_training_package/ # stand-alone Slakh training package
├── config/                     # system_config.yaml, effects_config.yaml
├── data/                       # datasets and audio (git-ignored)
│   ├── synthetic/  synthetic_v2/  synthetic_v2_smoke/
│   ├── musdb18hq/  slakh2100_flac_redux/
│   ├── samples/                # test1..test10 dry/wet/truth pairs
│   └── test_audio/             # loose test and demo audio
├── trained_models/             # checkpoints (git-ignored)
│   ├── checkpoints_v2/         # current predictor + GRRL/PPO checkpoints
│   ├── checkpoints_v2_smoke/
│   └── legacy/                 # old-format checkpoints (not loadable by current code)
├── results/                    # generated outputs
├── tests/                      # pytest suite (run: python -m pytest)
└── docs/
```

Scripts: `python3 src/scripts/predict_fx.py ...`, `python3 src/rl/process_pair.py ...`.
Modules: `PYTHONPATH=src python -m rl.train_grrl ...`.

---

## 2. Configuration Explanation

All numeric constants, sample rates, durations, and physical ranges are driven by configuration files. **Nothing is hard-coded in the Python implementation.**

### `config/system_config.yaml`
```yaml
audio:
  sample_rate: 44100       # Hz
  channels: 1              # Mono
  audio_format: WAV
  dtype: float32
  max_duration_seconds: 10 # Pipeline rejects files longer than this

chain:
  min_chain_length: 1
  max_chain_length: 8
  allow_repeated_effects: false
```

### `config/effects_config.yaml`
Defines 8 effects: `EQ`, `Compressor`, `Reverb`, `Distortion`, `Delay`, `Chorus`, `Flanger`, and `STOP`.

For each parameter, it specifies:
- `normalized_range`: `[0.0, 1.0]` (the ML/agent facing interface)
- `physical_range`: the DSP physical unit range (e.g. `[-12.0, 12.0]` dB for EQ gain)
- `unit`: physical unit string (`Hz`, `dB`, `ms`, `s`, `dimensionless`)
- `mapping_type`: `linear` (with architectural support for `log`)
- `required`: boolean flag

> **Note on STOP**: `STOP` is defined in the config as a reserved terminal action for the future GRRL-Agent. It has no audio parameters and DAPN rejects it if included in an audio processing chain.

---

## 3. Canonical FX-Chain Schema

Chains are specified as JSON/dict objects adhering to the following contract:

```json
{
  "chain": [
    {
      "effect": "EQ",
      "parameters": {
        "frequency": 0.35,
        "gain": 0.75,
        "q": 0.40
      }
    },
    {
      "effect": "Compressor",
      "parameters": {
        "threshold": 0.50,
        "ratio": 0.40,
        "attack": 0.20,
        "release": 0.30,
        "makeup_gain": 0.35
      }
    },
    {
      "effect": "Delay",
      "parameters": {
        "delay_time": 0.05,
        "feedback": 0.35,
        "wet_mix": 0.60,
        "dry_mix": 0.40
      }
    }
  ]
}
```

### Validation Rules (enforced by `FXChainValidator`):
1. **Unknown effects** are rejected with an explicit exception.
2. **Unknown parameters** are rejected with an explicit exception.
3. **Parameters outside [0, 1]** are rejected.
4. **Missing required parameters** are rejected.
5. **Chain length** outside `[min_chain_length, max_chain_length]` is rejected.
6. **Repeated effects** are rejected when `allow_repeated_effects: false`.
7. **STOP** is rejected when passed to DAPN for audio processing.

---

## 4. Parameter Normalization & Mapping

The `ParameterMapper` (`common/parameter_mapper.py`) is the **single source of truth** for all parameter conversions:

$$\text{physical} = \text{physical\_min} + \text{clamped} \times (\text{physical\_max} - \text{physical\_min})$$

$$\text{normalized} = \frac{\text{physical} - \text{physical\_min}}{\text{physical\_max} - \text{physical\_min}}$$

- Uses `torch.clamp` in the differentiable path (soft-clamp preserves autograd gradients in $[0, 1]$ and produces $0$ gradient outside).
- Zero NumPy inside the forward path.
- Individual effects **never** duplicate this mapping logic; they call `self.map_to_physical(name, tensor)` provided by `BaseEffect`.

---

## 5. Differentiability and Autograd Design

DAPN maintains an unbroken computational graph from loss all the way back to the effect parameters:

1. **EQ (`dapn/effects/eq.py`)**:
   - Calculates Audio EQ Cookbook peaking biquad coefficients using PyTorch math.
   - Computes a truncated impulse response (TIR) via Direct-Form II recurrence.
   - Convolves audio via `F.conv1d`. Gradients flow back through the TIR to the frequency, gain, and Q parameters.
2. **Compressor (`dapn/effects/compressor.py`)**:
   - Replaces the non-differentiable hard-knee `min(0, ...)` with a smooth soft-knee `F.softplus` hinge and sigmoid interpolation.
   - Differentiable across `threshold`, `ratio`, `attack`, `release`, and `makeup_gain`.
3. **Delay (`dapn/effects/delay.py`)**:
   - Implements fractional-sample delay using linear interpolation between adjacent samples.
   - Differentiable w.r.t. `delay_time`, `feedback`, `wet_mix`, and `dry_mix`.
4. **Reverb (`dapn/effects/reverb.py`)**:
   - Differentiable Schroeder reverberator with 8 parallel comb filters and 2 all-pass diffusers.
   - Differentiable w.r.t. `room_size`, `damping`, `decay`, `wet_mix`, and `dry_mix`.

---

## 6. How to Run

### Installation
```bash
pip install torch torchaudio pyyaml pytest
```

### Running the Basic DAPN Experiment
```bash
python3 src/examples/run_basic_dapn.py
```

Expected output:
```
=================================================================
 DAPN MVP: Differentiable Audio Processing Network Demonstration
=================================================================

[Step 1] Preparing dry audio...
  Saved dry signal to: .../results/basic_dapn/dry.wav

[Step 2] Loading dry audio via audio_io...
  Loaded audio: shape=(1, 22050), sample_rate=44100 Hz
  Dry audio successfully loaded: OK

[Step 3] Defining canonical FX chain (EQ -> Compressor -> Delay)...
  FX chain defined: EQ -> Compressor -> Delay

[Step 4] Creating learnable parameter tensors (requires_grad=True)...

[Step 5] Validating FX chain and running DAPN forward pass...
  Processed audio: shape=(1, 22050), finite=True

[Step 6] Saving wet audio...
  Saved wet audio to: .../results/basic_dapn/wet.wav

[Step 7] Computing loss (MSE against half-amplitude dry target)...
  Loss value: 0.029014

[Step 8] Executing backward pass: loss.backward()...
  Backward pass completed successfully.

[Step 9] Gradient Validation Results:
-------------------------------------------------------
  EQ frequency              : PASSED (non-zero: -2.777543e-04)
  EQ gain                   : PASSED (non-zero: +3.409702e-04)
  EQ Q                      : PASSED (non-zero: -2.007866e-04)
  Compressor threshold      : PASSED (non-zero: +4.757722e-02)
  Compressor ratio          : PASSED (non-zero: -4.910794e-03)
  Compressor makeup         : PASSED (non-zero: +1.069851e-02)
  Delay delay_time          : PASSED (non-zero: -2.994070e+00)
  Delay feedback            : PASSED (non-zero: +6.985292e-03)
  Delay wet_mix             : PASSED (non-zero: +9.375209e-03)
  Delay dry_mix             : PASSED (non-zero: +5.296795e-03)
-------------------------------------------------------
  ✓ All gradient checks PASSED. Graph is fully differentiable.
=================================================================
 DAPN MVP execution completed successfully!
=================================================================
```

### Running the Test Suite
```bash
python -m pytest -v
```
All 78 unit and integration tests will execute and pass.

---

## 7. Current Limitations

1. **Mono Processing**: Default configuration is 1-channel mono. Stereo expansion is architecturally supported via the `channels: 2` config flag and `(B, C, T)` shape contract, but effect internals currently operate on single or grouped channels.
2. **FIR Truncation for IIR EQ**: Biquad IIR filters are approximated via 2048-sample truncated impulse responses (TIR) to preserve autograd efficiency. Very low frequency boosts (<30 Hz) have limited resolution with 2048 samples at 44.1 kHz.
3. **Delay Tap Count**: The delay feedback loop is truncated to $N=8$ taps as a geometric series for differentiable execution without unbounded stateful loops.
4. **Reverb Diffusion**: Schroeder reverb uses fixed all-pass feedback ($g=0.5$) with 8 fixed-ratio comb delay lengths scaled by `room_size`.
5. **Linear Mapping Only**: `mapping_type: linear` is active for MVP. The schema and mapper include an architectural hook for `log` frequency mapping to be enabled in Phase 2 of research.

---

## 8. Future Integration Roadmap

```
Phase A: DAPN MVP (CURRENT - COMPLETED)
   └── Validated differentiable DSP core, schema, and gradient propagation.

Phase B: Inverse FX Chain Predictor (FUTURE)
   └── Deep acoustic feature extractor predicting structured FXChainSpec from audio targets.

Phase C: GRRL-Agent (FUTURE)
   └── RL agent (PPO/GAE) selecting discrete effect ordering + continuous parameters with STOP action.

Phase D: Human-in-the-Loop Personalisation & PTA (FUTURE)
   └── Preference learning, pairwise feedback, and explainability (XAI).
```

---

## 9. Research pipeline status (post-repair)

The DSP, predictor, RL, training, checkpoint and dashboard layers were audited and repaired on branch
`repair/research-grade`. Start here:

* `docs/DATASET_MIGRATION.md` — the shipped wet audio was rendered by the *old* DSP; migration procedure and evidence.
* `docs/RL_DESIGN.md` — reward components/signs, action contract, bounded Beta policy, warm start, isolation, checkpoints.
* Legacy `checkpoints/` files are **schema-incompatible** (no order decoder, Gaussian-era policy) and are never loaded;
  new checkpoints are written to `trained_models/checkpoints_v2/` (`common/checkpoint.py`, schema v2).

```bash
pip install -r requirements.txt            # exact versions used for verification: environment.lock.txt
python -m pytest -q                         # full regression suite
PYTHONPATH=src python -m dataset.migrate_to_current_dsp ...  # see docs/DATASET_MIGRATION.md
python3 src/scripts/train.py --train_metadata <train> --val_metadata <valsel> --save_dir trained_models/checkpoints_v2        # ordered predictor
PYTHONPATH=src python -m rl.train_grrl --use-warm-start --predictor-checkpoint trained_models/checkpoints_v2/best_model.pth ... # GRRL (warm)
PYTHONPATH=src python -m rl.train_grrl ...                                                                       # GRRL (cold)
PYTHONPATH=src python -m rl.train_ppo --predictor-checkpoint trained_models/checkpoints_v2/best_model.pth ...                   # fixed-slot baseline
PYTHONPATH=src python -m rl.evaluate_protocol --test-metadata <test> --train-metadata <train> ...                # held-out comparison
python3 src/rl/visualize.py --mode real                                                                # dashboard (fails if no v2 checkpoint)
```
