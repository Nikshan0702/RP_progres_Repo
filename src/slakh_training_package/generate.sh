#!/usr/bin/env bash
# =============================================================================
# generate.sh  —  Generate synthetic dry/wet training pairs from Slakh2100
# =============================================================================
# Run this script FIRST before training.
# It reads Slakh stems, applies random FX chains via DAPN, and writes
# metadata.jsonl files for each split.
#
# Usage:
#   bash generate.sh                       # default: 5000 train / 1000 val / 500 test
#   bash generate.sh --train 2000          # custom train count
#   SLAKH_DIR=/path/to/slakh bash generate.sh
# =============================================================================

set -e

# ── Configurable paths ────────────────────────────────────────────────────────
# Auto-detect SLAKH_DIR if not explicitly set
if [ -z "$SLAKH_DIR" ]; then
  if [ -d "slakh2100_flac_redux/train" ]; then
    SLAKH_DIR="slakh2100_flac_redux"
  elif [ -d "../slakh2100_flac_redux/train" ]; then
    SLAKH_DIR="../slakh2100_flac_redux"
  elif [ -d "../../data/slakh2100_flac_redux/train" ]; then
    SLAKH_DIR="../../data/slakh2100_flac_redux"
  elif [ -d "newData/slakh2100_flac_redux/train" ]; then
    SLAKH_DIR="newData/slakh2100_flac_redux"
  elif [ -d "../newData/slakh2100_flac_redux/train" ]; then
    SLAKH_DIR="../newData/slakh2100_flac_redux"
  else
    SLAKH_DIR="slakh2100_flac_redux"
  fi
fi

OUTPUT_DIR="${OUTPUT_DIR:-dataset/synthetic_slakh}"
# Research quality defaults: 30k train, 3k val, 2k test
TRAIN_SAMPLES="${1:-30000}"
VAL_SAMPLES="${2:-3000}"
TEST_SAMPLES="${3:-2000}"
DURATION="${DURATION:-2.0}"

echo "============================================================"
echo "  Slakh2100 → DAPN Synthetic Dataset Generator"
echo "============================================================"
echo "  Slakh source : $SLAKH_DIR"
echo "  Output dir   : $OUTPUT_DIR"
echo "  Train samples: $TRAIN_SAMPLES"
echo "  Val samples  : $VAL_SAMPLES"
echo "  Test samples : $TEST_SAMPLES"
echo "  Slice duration: ${DURATION}s"
echo ""

# ── Check Slakh directory ─────────────────────────────────────────────────────
if [ ! -d "$SLAKH_DIR/train" ]; then
  echo "ERROR: Slakh directory not found at '$SLAKH_DIR'"
  echo "  Please place slakh2100_flac_redux inside this package or beside it, or set:"
  echo "  SLAKH_DIR=/path/to/slakh2100_flac_redux bash generate.sh"
  exit 1
fi

# ── Generate train split ──────────────────────────────────────────────────────
echo "[1/3] Generating TRAIN split ($TRAIN_SAMPLES samples)..."
python3 dataset/slakh_generator.py \
  --slakh_dir   "$SLAKH_DIR"   \
  --output_dir  "$OUTPUT_DIR"  \
  --split       train          \
  --num_samples "$TRAIN_SAMPLES" \
  --duration    "$DURATION"    \
  --seed        42

# ── Generate val split ────────────────────────────────────────────────────────
echo ""
echo "[2/3] Generating VAL split ($VAL_SAMPLES samples)..."
python3 dataset/slakh_generator.py \
  --slakh_dir   "$SLAKH_DIR"   \
  --output_dir  "$OUTPUT_DIR"  \
  --split       val            \
  --num_samples "$VAL_SAMPLES" \
  --duration    "$DURATION"    \
  --seed        123

# ── Generate test split ───────────────────────────────────────────────────────
echo ""
echo "[3/3] Generating TEST split ($TEST_SAMPLES samples)..."
python3 dataset/slakh_generator.py \
  --slakh_dir   "$SLAKH_DIR"   \
  --output_dir  "$OUTPUT_DIR"  \
  --split       test           \
  --num_samples "$TEST_SAMPLES" \
  --duration    "$DURATION"    \
  --seed        999

echo ""
echo "============================================================"
echo "  Generation complete!"
echo "  Train : $OUTPUT_DIR/train/metadata.jsonl"
echo "  Val   : $OUTPUT_DIR/val/metadata.jsonl"
echo "  Test  : $OUTPUT_DIR/test/metadata.jsonl"
echo "============================================================"
echo ""
echo "  Next step → run:  bash train.sh"
