#!/usr/bin/env bash
# E2: architecture benchmark on a leakage-free protocol.
# 6 models x 5-fold grouped CV over subjects (every subject tested exactly once) = 30 runs.
# 96 px, strong augmentation, AdamW 3e-4, up to 20 epochs, early stopping patience 5.
# Skips runs whose metrics.json already exists (resumable).
cd "$(dirname "$0")"
MRL=data/mrlEyes_2018_01
FOLDS="${FOLDS:-0 1 2 3 4}"
EPOCHS="${EPOCHS:-20}"
MODELS="${MODELS:-notebook_cnn mobilenetv3_small_100 resnet18 efficientnet_b0 convnext_atto deit_tiny_patch16_224}"
for f in $FOLDS; do
  for m in $MODELS; do
    run="results/E2/${m}_subjectkfold_96px_strong_s${f}"
    if [[ -f "$run/metrics.json" ]]; then echo "skip $run"; continue; fi
    lr=3e-4; [[ "$m" == notebook_cnn ]] && lr=1e-3   # from-scratch CNN needs a larger LR
    echo "=== START $run $(date +%T)"
    python -u src/train.py --data-root "$MRL" --exp E2 --model "$m" --split subjectkfold \
      --img-size 96 --aug strong --seed "$f" --epochs "$EPOCHS" --patience 5 --lr $lr \
      --batch-size 128 --workers 4 --cache-dir data/cache 2>&1 \
      | grep -E --line-buffered "n=|overlap|^ep |early|TEST|Error|Traceback|error" \
      || echo "FAILED $run"
  done
done
python src/summarize.py --root results
echo "=== E2 ALL DONE $(date +%T)"
