# Eye-state classification experiments

Training code and summary tables for a subject-disjoint ablation of input resolution, augmentation, and training-set size, plus cross-sensor tests, on the MRL Eye dataset.

## Data

The images are the MRL Eye set: 84,898 near-infrared images, 37 subjects, three sensors.

- Dataset page: https://mrl.cs.vsb.cz/eyedataset
- Archive: https://mrl.cs.vsb.cz/data/eyedataset/mrlEyes_2018_01.zip

Unpack the archive so that `data/mrlEyes_2018_01` contains the subject folders. The loader accepts filenames of the form `s0001_00001_0_0_0_0_0_01.png`. Eye state is the fifth underscore field: 0 is closed and 1 is open.

This deposit does not include the images, the model checkpoints, or the per-image prediction files. Every finished run has a `metrics.json`. Aggregates are in `results/summary.csv` and `results/all_runs.csv`.

## Subject folds

`data/subject_folds.csv` records each subject as `train`, `val`, or `test` for folds 0 to 4.

The test fold is fixed. Subjects are permuted with a NumPy Generator seeded at 42, and the fold index is the position modulo 5. Inside the remaining subjects, validation is a grouped shuffle with relative size 0.15/0.80 and with `random_state` equal to the fold index. In these files that group is six subjects. No subject is in more than one of train, validation, and test within a fold. On the command line, `--seed` is this fold index. It does not reshuffle the subjects.

## Install

```text
pip install -r requirements.txt
```

Install a CUDA build of PyTorch that matches the machine. The reported runs used Python 3.12 and PyTorch 2.11.0+cu128.

## One training run

```text
python src/train.py --data-root data/mrlEyes_2018_01 --exp E7a --model mobilenetv3_small_100 --split subjectkfold --img-size 24 --aug strong --seed 0 --epochs 20 --patience 5 --lr 3e-4 --wd 0.05 --batch-size 128 --workers 4
```

Early stopping watches validation cross-entropy. Training stops after five epochs without an improvement of 0.0001, or at 20 epochs. The weights with the lowest validation loss are reloaded before the test predictions are written. A frame is counted open when `p_open` is at least 0.5.

`run_e1.sh`, `run_e2.sh`, and `run_experiments.ps1` launch the full grids. A run is skipped when its `metrics.json` is already present.

## Interaction grid

`src/interaction_grid.py` reads the saved `metrics.json` files. It crosses resolution with augmentation and resolution with sample size. The added cells are E8a (24 and 80 pixels, no augmentation) and E8c (24 and 80 pixels at 1,000 and 5,000 images). The tables are in `results/E8_analysis/`.

## Paired tests

`src/inferential_tests.py` pairs folds by index. The endpoint is test accuracy. Equivalence margins are 1 and 2 percentage points, fixed before the tests were read. Outputs are in `results/inference/`.

## Timed closure check

`src/validate_eq1_temporal.py` scores the YawDD dash-camera videos. `results/eq1_temporal/` contains `protocol.json`, `summary.csv`, and `windows.csv`. The video column is a path under the dash subset, such as `Dash/Female/1-FemaleNoGlasses.avi`. Frame scores and the videos themselves are not included. The script needs OpenCV and MediaPipe.

## Closure percentage

`src/closure_proportion.py` reads `preds_test.csv` from the resolution runs. Those prediction files are not in this deposit. The table computed from them is `results/closure_proportion.csv`. Bias is the predicted closed share minus the labeled closed share.

## Latency

`results/E5_latency.csv` stores single-image milliseconds in `cpu_ms_b1` and `gpu_ms_b1`. The column `gpu_img_per_s_b256` is throughput at batch size 256.

## Not included

Checkpoints (`*.pt`) and per-image predictions are omitted because of size. The color photographs used for the cross-domain check are not included. `results/E4/color_eye_boxes.csv` lists every scored photograph by file name and SHA-256 digest, with the eye-pair box and the two square crops. The digest of that table is `results/E4/color_eye_boxes.csv.sha256`. `results/E4/e4_summary.csv` and `results/E4/e4_runs.csv` are the zero-shot scores. `src/export_color_boxes.py` rebuilds the box table when a local copy of the photographs is present.
