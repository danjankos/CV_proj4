# Causal 3D Gaussian Reconstruction from Sparse Views

AIAA 3201 Project 4. The project compares dense Gaussian initialization, Full/Sparse unposed reconstruction, and two-round generative refinement. The causal tracker seals each camera on the map available before the current frame enters mapping. We use the sealed cameras to render the final map.

- [CVPR-style report (PDF)](docs/report/main.pdf)
- [Report source and build instructions](docs/report/README.md)
- [Experiment protocols, results and file formats](docs/experiments.md)
- [Reproduction instructions](docs/reproduce.md)
- [Machine-readable results](results/README.md)

| Causal scene | Scored frames | Original LightGlue | Smooth PnP + previous-frame fallback |
|---|---:|---:|---:|
| Waymo-405841 | 179 | 25.11 | 25.30 |
| DL3DV-2 | 290 | 13.84 | 14.48 |
| KITTI 07 | 180 | 15.79 | 15.61 |
| Equal scene mean | | 18.25 | 18.46 |

Table entries are PSNR in dB after the same two 3,000-step Difix rounds. At final scoring, camera pose optimization is zero steps. The longer KITTI prefix replay remains outside the project's 0.001 tolerance. The optional motion-warm-start experiment scores 16.03 dB on KITTI and has a 105-frame replay difference of 0.001006. It is an ablation.

The report covers COLMAP, VGGT, and VGGT-Omega and includes the dense and Full/Sparse rendering comparisons. A separate same-start teacher study uses the three mandatory scenes, Waymo-405841, DL3DV-2 and RE10K-1. Both branches share the sealed cameras and run two equal 3,000-step fitting rounds. See [the experiment notes](docs/experiments.md) and [per-frame teacher results](results/teacher_control/).

## Run the causal pipeline

Start with the environment, scene data, and pretrained weights described in [reproduction](docs/reproduce.md). From the repository root:

```bash
export TORCH_HOME="$PWD/checkpoints/torch"
export HF_HUB_OFFLINE=1
native_search=$(python -c 'import sysconfig; print(sysconfig.get_path("platlib"))')
scene=waymo_405841
arm=smooth_temporal

python scripts/prepare_causal_release.py "$scene" --native-search "$native_search"
python scripts/causal_omega_inputs.py depth "$scene"
python scripts/causal_anchored_bench.py bootstrap "$scene"
python scripts/causal_anchored_bench.py track "$scene" "$arm"
python scripts/causal_anchored_bench.py score "$scene" "$arm"
python scripts/causal_anchored_bench.py refit "$scene" "$arm"
python scripts/causal_anchored_bench.py score-final "$scene" "$arm"
```

For a prefix replay, rerun `track` with `--stop 36`, then run `prefix-check` with the same arguments. The report describes the archival parity gate and the independent numerical prefix check.

![Sealed-pose rendering before and after two Difix rounds](docs/report/figures/causal_examples.jpg)

## Data and attribution

Data and model files are acquired from their original providers under their respective terms. The report includes small extracts to illustrate reconstruction and error. Numerical result files contain the run summaries, per-frame evaluations, estimated camera traces and protocol receipts.

[Waymo Open Dataset: An autonomous driving dataset (2019–2025)](https://www.waymo.com/open). [Waymo Dataset License Agreement for Non-Commercial Use](https://waymo.com/open/terms/). [DL3DV-10K](https://dl3dv-10k.github.io/DL3DV-10K/). [KITTI](https://www.cvlibs.net/datasets/kitti/eval_odometry.php). [RealEstate10K](https://google.github.io/realestate10k/).
