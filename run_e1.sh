#!/usr/bin/env bash
# E1: notebook reproduction + subject-leakage quantification (3 models x 2 splits x 5 seeds = 30 runs).
# Skips runs whose metrics.json already exists, so it can be resumed.
cd "$(dirname "$0")"
MRL=data/mrlEyes_2018_01
SEEDS="${SEEDS:-0 1 2 3 4}"
EPOCHS="${EPOCHS:-10}"   # notebook used 10 epochs
for s in $SEEDS; do
  for split in random subject; do
    for cfg in "notebook_cnn|" "inception_v3|--freeze-backbone --tag _frozen" "resnet18|"; do
      m="${cfg%%|*}"; extra="${cfg#*|}"
      tag=""; [[ "$extra" == *_frozen* ]] && tag="_frozen"
      run="results/E1/${m}_${split}_80px_notebook_s${s}${tag}"
      if [[ -f "$run/metrics.json" ]]; then echo "skip $run"; continue; fi
      echo "=== START $run $(date +%T)"
      python -u src/train.py --data-root "$MRL" --exp E1 --model "$m" --split "$split" \
        --img-size 80 --aug notebook --seed "$s" --epochs "$EPOCHS" --patience 3 --lr 1e-3 --wd 0 \
        --batch-size 128 --workers 4 --cache-dir data/cache $extra 2>&1 \
        | grep -E --line-buffered "n=|overlap|^ep |early|TEST|Error|Traceback|error" \
        || echo "FAILED $run"
    done
  done
done
python src/summarize.py --root results
echo "=== E1 ALL DONE $(date +%T)"
