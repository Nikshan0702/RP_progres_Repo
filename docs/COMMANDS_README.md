# Simple Execution Commands Guide (Test Files 1 – 10)

> **Quick Summary:**  
> All 10 test audio pairs are in the `data/samples/` folder.  
> You can run **Prediction** (Module 2) or **RL Execution** (Module 3) for any sample with 1 simple line.

---

## 📋 Quick Cheat Sheet (Test File & Effects)

| Test File Name | Audio Effects Included | What It Demonstrates |
| :--- | :--- | :--- |
| **`test1`** | **EQ Only** | Frequency & tonal presence boost |
| **`test2`** | **Compressor Only** | Dynamic range punch & leveling |
| **`test3`** | **Reverb Only** | Room space & acoustic decay |
| **`test4`** | **EQ ➔ Compressor** | Tonal shaping into dynamic compression |
| **`test5`** | **Compressor ➔ EQ** | Dynamic control then presence boost |
| **`test6`** | **Compressor ➔ Reverb** | Tamed dynamics into ambient space |
| **`test7`** | **EQ ➔ Reverb** | Frequency-tailored reverberation |
| **`test8`** ★ *(Recommended for Panel)* | **EQ ➔ Compressor ➔ Reverb** | **The Full 3-Effect Mixing Trinity** |
| **`test9`** | **Compressor ➔ EQ ➔ Reverb** | Vocal polish chain |
| **`test10`** | **EQ ➔ Compressor ➔ Reverb** | Aggressive punch & spacious decay |

---

## 🚀 Simple Copy-and-Paste Commands for Each Test File

### `test1` (EQ Only)
```bash
# Predict:
python3 src/scripts/predict_fx.py --dry data/samples/test1_dry.wav --wet data/samples/test1_wet.wav

# RL Execute (Warm-Start):
python3 src/rl/process_pair.py --dry data/samples/test1_dry.wav --wet data/samples/test1_wet.wav --output results/test1_output.wav

# RL Execute (Cold-Start - from scratch):
python3 src/rl/process_pair.py --dry data/samples/test1_dry.wav --wet data/samples/test1_wet.wav --cold-start --output results/test1_cold.wav
```

---

### `test2` (Compressor Only)
```bash
# Predict:
python3 src/scripts/predict_fx.py --dry data/samples/test2_dry.wav --wet data/samples/test2_wet.wav

# RL Execute (Warm-Start):
python3 src/rl/process_pair.py --dry data/samples/test2_dry.wav --wet data/samples/test2_wet.wav --output results/test2_output.wav

# RL Execute (Cold-Start - from scratch):
python3 src/rl/process_pair.py --dry data/samples/test2_dry.wav --wet data/samples/test2_wet.wav --cold-start --output results/test2_cold.wav
```

---

### `test3` (Reverb Only)
```bash
# Predict:
python3 src/scripts/predict_fx.py --dry data/samples/test3_dry.wav --wet data/samples/test3_wet.wav

# RL Execute (Warm-Start):
python3 src/rl/process_pair.py --dry data/samples/test3_dry.wav --wet data/samples/test3_wet.wav --output results/test3_output.wav

# RL Execute (Cold-Start - from scratch):
python3 src/rl/process_pair.py --dry data/samples/test3_dry.wav --wet data/samples/test3_wet.wav --cold-start --output results/test3_cold.wav
```

---

### `test4` (EQ $\rightarrow$ Compressor)
```bash
# Predict:
python3 src/scripts/predict_fx.py --dry data/samples/test4_dry.wav --wet data/samples/test4_wet.wav

# RL Execute (Warm-Start):
python3 src/rl/process_pair.py --dry data/samples/test4_dry.wav --wet data/samples/test4_wet.wav --output results/test4_output.wav

# RL Execute (Cold-Start - from scratch):
python3 src/rl/process_pair.py --dry data/samples/test4_dry.wav --wet data/samples/test4_wet.wav --cold-start --output results/test4_cold.wav
```

---

### `test5` (Compressor $\rightarrow$ EQ)
```bash
# Predict:
python3 src/scripts/predict_fx.py --dry data/samples/test5_dry.wav --wet data/samples/test5_wet.wav

# RL Execute (Warm-Start):
python3 src/rl/process_pair.py --dry data/samples/test5_dry.wav --wet data/samples/test5_wet.wav --output results/test5_output.wav

# RL Execute (Cold-Start - from scratch):
python3 src/rl/process_pair.py --dry data/samples/test5_dry.wav --wet data/samples/test5_wet.wav --cold-start --output results/test5_cold.wav
```

---

### `test6` (Compressor $\rightarrow$ Reverb)
```bash
# Predict:
python3 src/scripts/predict_fx.py --dry data/samples/test6_dry.wav --wet data/samples/test6_wet.wav

# RL Execute (Warm-Start):
python3 src/rl/process_pair.py --dry data/samples/test6_dry.wav --wet data/samples/test6_wet.wav --output results/test6_output.wav

# RL Execute (Cold-Start - from scratch):
python3 src/rl/process_pair.py --dry data/samples/test6_dry.wav --wet data/samples/test6_wet.wav --cold-start --output results/test6_cold.wav
```

---

### `test7` (EQ $\rightarrow$ Reverb)
```bash
# Predict:
python3 src/scripts/predict_fx.py --dry data/samples/test7_dry.wav --wet data/samples/test7_wet.wav

# RL Execute (Warm-Start):
python3 src/rl/process_pair.py --dry data/samples/test7_dry.wav --wet data/samples/test7_wet.wav --output results/test7_output.wav

# RL Execute (Cold-Start - from scratch):
python3 src/rl/process_pair.py --dry data/samples/test7_dry.wav --wet data/samples/test7_wet.wav --cold-start --output results/test7_cold.wav
```

---

### `test8` (EQ $\rightarrow$ Compressor $\rightarrow$ Reverb) ★ BEST FOR EVALUATION PANEL
```bash
# Predict:
python3 src/scripts/predict_fx.py --dry data/samples/test8_dry.wav --wet data/samples/test8_wet.wav

# RL Execute (Warm-Start - fast 85% loss drop):
python3 src/rl/process_pair.py --dry data/samples/test8_dry.wav --wet data/samples/test8_wet.wav --output results/test8_output.wav

# RL Execute (Cold-Start - shows multi-step loss drop across 4 steps):
python3 src/rl/process_pair.py --dry data/samples/test8_dry.wav --wet data/samples/test8_wet.wav --cold-start --output results/test8_cold.wav
```

---

### `test9` (Compressor $\rightarrow$ EQ $\rightarrow$ Reverb)
```bash
# Predict:
python3 src/scripts/predict_fx.py --dry data/samples/test9_dry.wav --wet data/samples/test9_wet.wav

# RL Execute (Warm-Start):
python3 src/rl/process_pair.py --dry data/samples/test9_dry.wav --wet data/samples/test9_wet.wav --output results/test9_output.wav

# RL Execute (Cold-Start - from scratch):
python3 src/rl/process_pair.py --dry data/samples/test9_dry.wav --wet data/samples/test9_wet.wav --cold-start --output results/test9_cold.wav
```

---

### `test10` (EQ $\rightarrow$ Compressor $\rightarrow$ Reverb)
```bash
# Predict:
python3 src/scripts/predict_fx.py --dry data/samples/test10_dry.wav --wet data/samples/test10_wet.wav

# RL Execute (Warm-Start):
python3 src/rl/process_pair.py --dry data/samples/test10_dry.wav --wet data/samples/test10_wet.wav --output results/test10_output.wav

# RL Execute (Cold-Start - from scratch):
python3 src/rl/process_pair.py --dry data/samples/test10_dry.wav --wet data/samples/test10_wet.wav --cold-start --output results/test10_cold.wav
```

---

## 📁 Where Outputs Are Saved

After executing any command, your outputs are in `results/`:
1. **Audio File (`.wav`)**: `results/<test_name>_output.wav` (Play to hear matched audio)
2. **Chart Graph (`.svg`)**: `results/<test_name>_output_charts.svg` (Open in browser to see loss curve)
3. **Metrics Report (`.json`)**: `results/<test_name>_output.json` (Exact step loss and reward numbers)
4. **Ground-Truth Truth File**: `data/samples/<test_name>_truth.json` (The true parameters to compare against)
