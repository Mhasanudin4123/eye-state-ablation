#!/usr/bin/env bash
# Queue for all remaining experiments, run sequentially on the single GPU AFTER E2 finishes.
#   E3  leave-one-sensor-out      3 models x 3 sensors x 5 seeds  = 45 runs
#   E7a resolution ablation       2 models x {24,48,80,128} x 5 folds = 40 runs
#   E7b augmentation ablation     2 models x {none,notebook} x 5 folds = 20 runs
#   E7c data-size ablation        2 models x {1k,5k,20k} x 5 folds     = 30 runs
#   E5  latency benchmark (GPU idle), E6 Grad-CAM on E2 fold-0 CNN runs, final summary
# E7 uses the same 5-fold subject CV as E2, so E2 (96 px, strong aug, all data) is the reference.
# Resumable: runs with an existing metrics.json are skipped.
cd "$(dirname "$0")"
MRL=data/mrlEyes_2018_01
SEEDS="0 1 2 3 4"

echo "=== starting queue $(date '+%F %T')"

train() {  # exp model split size aug seed [extra...]
  local exp=$1 m=$2 split=$3 size=$4 aug=$5 seed=$6; shift 6
  local tag=""; for x in "$@"; do [[ "$x" == _n* ]] && tag="$x"; done
  local run="results/$exp/${m}_${split//:/}_${size}px_${aug}_s${seed}${tag}"
  if [[ -f "$run/metrics.json" ]]; then echo "skip $run"; return; fi
  echo "=== START $run $(date +%T)"
  python -u src/train.py --data-root "$MRL" --exp "$exp" --model "$m" --split "$split" \
    --img-size "$size" --aug "$aug" --seed "$seed" --epochs 20 --patience 5 --lr 3e-4 \
    --batch-size 128 --workers 4 --cache-dir data/cache "$@" 2>&1 \
    | grep -E --line-buffered "n=|overlap|early|external|TEST|Error|Traceback|error" \
    || echo "FAILED $run"
}

# ---- E3: cross-sensor. Train on sensor 1 only, test on held-out sensor-1 subjects (in-domain)
#      and on all of sensor 2 / sensor 3 (unseen sensor + unseen subjects). 3 models x 5 seeds.
#      (Leave-one-sensor-out was dropped: holding out sensor 1 leaves 3 training subjects, 95% open.)
for s in $SEEDS; do for m in mobilenetv3_small_100 resnet18 efficientnet_b0; do
  train E3 $m xsensor 96 strong $s
done; done

# ---- E7: ablations (5-fold subject CV, paired with E2)
for f in $SEEDS; do for m in mobilenetv3_small_100 resnet18; do
  for sz in 24 48 80 128; do train E7a $m subjectkfold $sz strong $f; done
  for aug in none notebook; do train E7b $m subjectkfold 96 $aug $f; done
  for n in 1000 5000 20000; do train E7c $m subjectkfold 96 strong $f --max-train $n --tag _n$n; done
done; done

# ---- E5: efficiency (GPU is idle now)
echo "=== START E5 latency $(date +%T)"
python -u src/benchmark_latency.py --img-size 96 --out results/E5_latency.csv 2>&1 | tail -12

# ---- E6: Grad-CAM (CNN models only; DeiT is not supported by this script)
for m in notebook_cnn mobilenetv3_small_100 resnet18 efficientnet_b0 convnext_atto; do
  python -u src/gradcam.py --run "results/E2/${m}_subjectkfold_96px_strong_s0" --n 16 2>&1 | tail -1
done

python src/summarize.py --root results > results/summary_print.txt 2>&1
echo "=== ALL REMAINING DONE $(date '+%F %T')"
