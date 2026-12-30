# Benchmark Evaluation

From the repository root, follow the [setup instructions](../README.md#image-demo) to install the dependencies and obtain the HandVista checkpoint, detector, and MANO files. Evaluation does not require PyTorch3D.

## Prepare the Data

Download the evaluation images, camera intrinsics, and ground truth for the appropriate versions from the official [FreiHAND Toolbox](https://github.com/lmb-freiburg/freihand) and [HO-3D](https://github.com/shreyashampali/ho3d) projects. HO-3D provides its ground truth separately.

| Evaluation set | Frames | Required under `--data` | Ground truth (default location) |
| --- | ---: | --- | --- |
| FreiHAND v2 | 3,960 | `evaluation/rgb/`, `evaluation_K.json` | `evaluation_xyz.json` and `evaluation_verts.json` under `--data` |
| HO-3D v2 | 11,524 | `evaluation.txt`, `evaluation/<seq>/rgb/`, `evaluation/<seq>/meta/` (with `camMat`) | `evaluation_xyz.json` and `evaluation_verts.json` under `--data/gt/` |

Use `--ground-truth` to override the ground-truth directory. The evaluator also supports `ho3d-v3` with the same directory layout, but the release benchmark uses **v2**.
Use the official HO-3D dataset export: its camera metadata is stored in pickle files, so only evaluate trusted copies.

## Run Prediction and Scoring

```bash
python -m pip install -r requirements-eval.txt
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python evaluate.py freihand --data /path/to/FreiHAND_pub_v2_eval --out-dir outputs/freihand
python evaluate.py ho3d-v2 --data /path/to/HO3D_v2_eval --out-dir outputs/ho3d-v2
paste outputs/freihand/score_print.txt <(printf '\n') outputs/ho3d-v2/score_print.txt
```

[`evaluate.py`](../evaluate.py) wraps the [FreiHAND](../benchmarks/eval_wilor_freihand.py) and [HO-3D](../benchmarks/pred_ho3d_wilor.py) prediction scripts and their scoring routines. By default, both scripts pad the detected YOLO box, then move it back to the original detector-box center without changing its padded width or height. The default crop ratio (`--ratio`) is `1.0` for FreiHAND and `0.95` for HO-3D. Both scripts pass the dataset camera intrinsics to the model. Prediction does not read `evaluation_xyz.json` or `evaluation_verts.json`.

The evaluator writes `predictions.json`, raw `scores.txt`, plots in `scores.html`, and a tab-separated row in `score_print.txt`. FreiHAND also saves its curves in `pck_data.json`. The FreiHAND row reports PA-MPJPE, PA-MPVPE, F@5, and F@15. The HO-3D row reports AUC-J, PA-MPJPE, AUC-V, PA-MPVPE, F@5, and F@15. In `score_print.txt`, errors are converted from centimeters to millimeters and rounded half up to two decimal places. AUC and F-scores are rounded half up to three places, with trailing zeros omitted.

For multiple GPUs, run one process per GPU with `--predict-only --num-shards N --shard-id ID`, where `ID` ranges from `0` to `N-1`. Pin each process with `--device cuda:<gpu_index>` or `CUDA_VISIBLE_DEVICES`. Use the same output directory for all shards of a dataset. Once all shards finish, run `--score-only --num-shards N` to merge and score them. For one GPU, omit the sharding options. HO-3D scoring uses CPU worker processes; set `--workers` to match your CPU resources.

The scoring implementations are adapted from the official FreiHAND and HO-3D evaluators.
