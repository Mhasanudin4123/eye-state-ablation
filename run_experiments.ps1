# Runs the full experiment matrix E1-E7. Edit the paths below first.
# Usage (from this folder):  powershell -ExecutionPolicy Bypass -File run_experiments.ps1
# Tip: set $Seeds = 0..1 and $Epochs = 3 for a quick dry run.

$MRL    = "$PSScriptRoot\data\mrlEyes_2018_01"                  # official MRL Eye zip (same data as the Kaggle mirror)
$CACHE  = "$PSScriptRoot\data\cache"
$YAWN   = "$PSScriptRoot\data\yawn-eye-dataset-new\dataset_new\test"  # serenaraju/yawn-eye-dataset-new (Open/Closed folders)
$EYEIMG = "$PSScriptRoot\data\eye-images\dataset_new\test"            # youssefwalid014/eye-images
$EXT    = @("yawn=$YAWN", "eyeimg=$EYEIMG")
$Seeds  = 0..4
$Epochs = 20
$py     = "python"

function Run($exp, $model, $split, $size, $aug, $seed, $extra = @()) {
    & $py src/train.py --data-root $MRL --exp $exp --model $model --split $split `
        --img-size $size --aug $aug --seed $seed --epochs $Epochs --cache-dir $CACHE --external @EXT @extra
}

# ---- E1: reproduce notebook + quantify subject leakage (random vs subject-disjoint split)
foreach ($s in $Seeds) { foreach ($split in "random", "subject") {
    Run "E1" "notebook_cnn" $split 80 "notebook" $s
    Run "E1" "inception_v3" $split 80 "notebook" $s @("--freeze-backbone", "--tag", "_frozen")
    Run "E1" "resnet18"     $split 80 "notebook" $s
}}

# ---- E2 (+E4 external, +E6 calibration/subgroups): architecture benchmark, subject-disjoint
$Models = "notebook_cnn", "mobilenetv3_small_100", "resnet18", "efficientnet_b0", "convnext_atto", "deit_tiny_patch16_224"
foreach ($s in $Seeds) { foreach ($m in $Models) { Run "E2" $m "subject" 96 "strong" $s } }

# ---- E3: leave-one-sensor-out domain shift
foreach ($s in $Seeds) { foreach ($m in "mobilenetv3_small_100", "resnet18", "efficientnet_b0") {
    foreach ($sens in 1, 2, 3) { Run "E3" $m "sensor:$sens" 96 "strong" $s }
}}

# ---- E5: efficiency
& $py src/benchmark_latency.py --img-size 96 --out results/E5_latency.csv

# ---- E7: ablations (resolution, augmentation, data size)
foreach ($s in $Seeds) { foreach ($m in "mobilenetv3_small_100", "resnet18") {
    foreach ($sz in 24, 48, 80, 128) { Run "E7a" $m "subject" $sz "strong" $s }
    foreach ($aug in "none", "notebook") { Run "E7b" $m "subject" 96 $aug $s }
    foreach ($n in 1000, 5000, 20000) { Run "E7c" $m "subject" 96 "strong" $s @("--max-train", "$n", "--tag", "_n$n") }
}}

& $py src/summarize.py --root results
