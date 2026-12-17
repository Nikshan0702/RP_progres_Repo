#!/usr/bin/env bash
# =============================================================================
# train.sh  —  Train InverseFXNet on Slakh-generated synthetic pairs
# =============================================================================
# Run AFTER generate.sh has created the metadata.jsonl files.
#
# Usage:
#   bash train.sh                          # default 30 epochs, batch 16
#   bash train.sh --epochs 50             # custom epochs
#   bash train.sh --batch_size 32 --lr 5e-4
# =============================================================================

set -e

TRAIN_META="${TRAIN_META:-dataset/synthetic_slakh/train/metadata.jsonl}"
VAL_META="${VAL_META:-dataset/synthetic_slakh/val/metadata.jsonl}"
EPOCHS="${EPOCHS:-50}"
BATCH_SIZE="${BATCH_SIZE:-32}"
LR="${LR:-1e-3}"
NUM_WORKERS="${NUM_WORKERS:-4}"
SAVE_DIR="${SAVE_DIR:-checkpoints}"

echo "============================================================"
echo "  InverseFXNet Research Training — Slakh2100 Dataset"
echo "============================================================"
echo "  Train metadata : $TRAIN_META"
echo "  Val metadata   : $VAL_META"
echo "  Epochs         : $EPOCHS"
echo "  Batch size     : $BATCH_SIZE"
echo "  Learning rate  : $LR"
echo "  Num workers    : $NUM_WORKERS"
echo "  Checkpoint dir : $SAVE_DIR"
echo ""

# ── Verify metadata files exist ───────────────────────────────────────────────
if [ ! -f "$TRAIN_META" ]; then
  echo "ERROR: Training metadata not found: $TRAIN_META"
  echo "  Please run: bash generate.sh  first."
  exit 1
fi

if [ ! -f "$VAL_META" ]; then
  echo "ERROR: Validation metadata not found: $VAL_META"
  echo "  Please run: bash generate.sh  first."
  exit 1
fi

# ── Run training ──────────────────────────────────────────────────────────────
python3 train.py \
  --train_metadata "$TRAIN_META"  \
  --val_metadata   "$VAL_META"    \
  --epochs         "$EPOCHS"      \
  --batch_size     "$BATCH_SIZE"  \
  --lr             "$LR"          \
  --num_workers    "$NUM_WORKERS" \
  --save_dir       "$SAVE_DIR"

echo ""
echo "============================================================"
echo "  Training complete!"
echo "  Best model saved to: $SAVE_DIR/best_model.pth"
echo "============================================================"
