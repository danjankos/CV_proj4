# Reproduction

## Environment and pretrained models

The archived experiments used Linux, a single RTX 4090 per process, PyTorch 2.3.1 and CUDA 12.1 for the main Gaussian environment. A fresh setup requires a compatible CUDA toolchain and a working C++ compiler. The stock rasterizer discards Gaussians at a different near depth. Build the patched binary before using the chronological evaluation.

```bash
conda create -p envs/cv3d -c conda-forge python=3.10 cuda-toolkit=12.1 gxx=11 ninja cmake pip
conda activate "$PWD/envs/cv3d"
export CUDA_HOME="$CONDA_PREFIX"
export TORCH_CUDA_ARCH_LIST=8.9   # RTX 4090. Set to the architecture of your own GPU.
bash env/setup_cuda.sh
```

The setup script pins source versions listed in [VERSIONS.txt](../third_party/VERSIONS.txt). Run it in a clean checkout. Use a COLMAP installation for the SfM experiment. For Part 2, follow the separate S3PO setup below.

| Destination relative to this repository | Source |
|---|---|
| `checkpoints/VGGT-1B/model.safetensors` | [facebook/VGGT-1B](https://huggingface.co/facebook/VGGT-1B) |
| `checkpoints/VGGT-Omega/vggt_omega_1b_512.pt` | [facebook/VGGT-Omega](https://huggingface.co/facebook/VGGT-Omega) |
| `checkpoints/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric/` | [naver/MASt3R](https://huggingface.co/naver/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric) |
| `checkpoints/difix_ref/` | [nvidia/difix_ref](https://huggingface.co/nvidia/difix_ref) |
| `checkpoints/torch/hub/checkpoints/` | SuperPoint and SuperPoint-LightGlue weights from [LightGlue](https://github.com/cvg/LightGlue), plus torchvision LPIPS backbones |

The chronological archive uses the original VGGT-Omega 512 checkpoint, with SHA-256 `c02da418b18bb01d0392598d3f6147366bcde1bb70fd08a5e3bf7925b0667934`. Its upstream maintainers recommend the separate reproduction checkpoint for broader benchmarking. The release uses the registered original checkpoint to reproduce this course record. Download weights before setting `HF_HUB_OFFLINE=1`. [VGGT-Omega reproduction notes](https://github.com/facebookresearch/vggt-omega/blob/main/reproduction.md).

## Scene preparation

Start with the course-provided scenes under `data/Project4/`. Run `python scripts/prepare_scenes.py` to convert them to `data/scenes/<scene>/images/` with `scene.json`. The metadata binds OpenCV camera-to-world poses and calibration to the image dimensions and split IDs. The source frame list is zero-indexed. The optional KITTI input is the color-camera-2 odometry sequence 07 with its official calibration and poses. See `scripts/prepare_scenes.py --help` and `scripts/kitti_odometry_data.py` for the conversion.

For the causal stream, call `prepare_causal_release.py`, as shown in the root README. It loads the released frame inventory, verifies dimensions, intrinsics and keyframe IDs, and records the actual image and rasterizer hashes. Pass `--verify-reference-rgb` to require byte-for-byte parity with the published prepared images. Identical RGB encoded by a different PNG writer can have different file hashes. The metadata keeps that distinction visible.

## Course Parts 1 and 2

The archive commands below work from the repository root after acquiring the dependencies. For exact dense curve comparisons, preserve the archived image sizes and `gs_zn` run convention. The initialization uses the full image sequence and Gaussian fitting holds out the test images, as discussed in the report.

```bash
scene=waymo_405841
python scripts/part1_colmap.py "$scene"
python scripts/part1_vggt.py "$scene" --model vggt
python scripts/part1_vggt.py "$scene" --model omega
python scripts/train_gs.py "outputs/part1/$scene/vggt_omega" --scene "$scene" --tag gs_zn
```

Compile a second environment for S3PO-GS when running the original course Full/Sparse baseline:

```bash
git clone --recurse-submodules https://github.com/3DAgentWorld/S3PO-GS.git third_party/S3PO-GS
git -C third_party/S3PO-GS checkout --detach d3a5c0926e5c5bceac362e5d0646e60575cbcd0a
git -C third_party/S3PO-GS submodule update --init --recursive
git -C third_party/S3PO-GS apply ../../patches/S3PO-GS.patch
conda create -p envs/s3po -c conda-forge python=3.11 cuda-toolkit=12.1 gxx=11 ninja pip
conda activate "$PWD/envs/s3po"
export CUDA_HOME="$CONDA_PREFIX"
python -m pip install -r env/requirements_s3po.txt 'setuptools<70' safetensors
for package in simple-knn diff-gaussian-rasterization; do
    python -m pip install --no-build-isolation "third_party/S3PO-GS/submodules/$package"
done
(cd third_party/S3PO-GS/croco/models/curope && python setup.py build_ext --inplace)
(cd third_party/S3PO-GS/dust3r/croco/models/curope && python setup.py build_ext --inplace)
python scripts/part2_s3po_prepare.py
python scripts/part2_s3po_run.py "$scene" full
python scripts/part2_s3po_run.py "$scene" sparse
```

Switch back to the `cv3d` environment for `python scripts/part2_eval.py "$scene" --tag s3po_sparse`. The archived completed-map rendering evaluator reports its separately labeled 300-step pose adjustment as well as the zero-update score.

## Causal experiment variants

| Arm | Pose initializer |
|---|---|
| `lk` | PyrLK + PnP |
| `lightglue` | LightGlue + hard-inlier LM |
| `lightglue_temporal` | Previous-frame fallback with the original solver |
| `smooth_lightglue` | Seeded RANSAC and continuous reprojection refinement |
| `smooth_temporal` | Smooth solver with previous-frame fallback |
| `anchored` | Incoming-camera BA with earlier keyframes fixed |
| `anchored_guard` | Fixed-anchor BA with additional evidence thresholds |
| `smooth_temporal_motion` | Historical-motion warm-start ablation |

Use separate run directories for fresh trials. The script verifies the loaded native binary against the registered SHA-256. Each arrival saves a pose and the hash of the earlier map, each Gaussian update lists its sparse image IDs, and final scoring checks the sealed trace. The published scores used archived frozen-map regression fixtures. Those Gaussian maps remain external to this package. Fresh runs record whether the archival parity gate was applied and can generate a local prefix replay. The original per-frame parity receipts are included in [results/causal](../results/causal).

The release entry points were exercised on the first 36 DL3DV-2 frames in a fresh run directory, using a preinstalled CUDA environment and existing model weights. The check covered manifest creation, Omega depth, tracking, arrival scoring, two 12-step Difix rounds and final scoring. This reduced run is a software check. The published tables use the full registered streams and 3,000 updates per round.

### Same-start generation control

Run manifest preparation, depth, bootstrap, tracking and arrival scoring with the `smooth_temporal` arm for Waymo-405841, DL3DV-2, and RE10K-1. Set `scene` to `waymo_405841`, `dl3dv_2`, or `re10k_1` and run the three independent entry points in this order:

```bash
python scripts/causal_teacher_control.py real_only "$scene"
python scripts/causal_teacher_control.py difix "$scene"
python scripts/causal_teacher_control.py score "$scene"
```

The two fits read the same sealed trace, prior map revisions, and Round 0 PLY. Each fit writes two checkpoints after 3,000 steps per round. The score stage verifies all Round 0 frame metrics against the prior arrival score, then evaluates every saved checkpoint at the original image size with zero pose updates. The run returns training and per-frame scoring receipts in the sibling `smooth_temporal_teacher` directory. As with the other causal records, independent training runs can introduce small CUDA numeric differences.

## Offline Waymo BA diagnostic

The offline BA uses sparse training images jointly and can change past cameras. Use a fresh output directory and generated Omega cache. The camera stage reads only sparse RGB and known intrinsics. Its separate scoring stage compares the solution with reference cameras. A subsequent Gaussian fit can reuse the resulting cache through `part2_vggt_sparse.py --net_cache`.

```bash
python scripts/part2_vggt_sparse.py waymo_405841 --backbone omega --known_K \
  --net_only --net_cache outputs/part2/waymo_405841/o_rep/net_cache.pt
python scripts/offline_waymo_ba.py fit outputs/offline_waymo_ba --max-nfev 100
python scripts/offline_waymo_ba.py score outputs/offline_waymo_ba
```

The released offline scene tables also include the common-anchor subset and a calibrated map readout. The offline scores use reference poses and form a separate evaluation.
