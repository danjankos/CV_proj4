# Experiments

## Registered protocols

| Analysis | Pose source at scoring | Image selection | Purpose |
|---|---|---|---|
| Part 1 dense | Estimated initializer cameras | Fixed course subset, excluded from Gaussian photometric updates | Compare three archived initialization pipelines. The initializer used the full RGB sequence. |
| Part 2 Full/Sparse | Aligned reference test pose, with zero or 300 steps of final-map adjustment in separate columns | Fixed course subset | Compare S3PO input density and expose sensitivity to pose adjustment. |
| Causal tracker and final Part 3 | Pose sealed on the preceding map at arrival | Every registered non-keyframe image | Measure tracking and reconstruction together. Final scoring runs zero pose steps. |
| Offline BA, principal-point replay and teacher pilot | Reference pose mapped from sparse anchors | Shared held-out course frames | Isolate a map, calibration or teacher effect. |
| Historical 20-scene study | Reference initialization and 300 steps on the scored RGB | Run-specific held-out subset | Measure broader six-round trends under the archived pose protocol. |

The causal streams contain 199 Waymo frames with 20 sparse observations, 300 DL3DV frames with 10 sparse observations, 200 KITTI 07 color-camera-2 frames with 20 sparse observations, and 279 RE10K frames with 10 sparse observations. The course DL3DV slice contains 306 frames and 11 sparse observations. Chronological scoring uses registered original evaluation sizes of 1920×1280, 256×256, 1226×370, and 256×256, respectively. Tracking uses resized inputs and calibration derived at the new size.

## Evidence in the report

### Parts 1 and 2

[Course records](../results/course/course_parts.json) include the nine dense initializations and six Full/Sparse S3PO runs, convergence samples, initialization and fitting times, camera error, and PSNR/SSIM/VGG-LPIPS. The report shows the dense archive and the original pose protocols explicitly. The early results affected by test-gradient contamination and stock near-culling were superseded during development.

Part 1's dense RGB access is a documented limitation. Part 2's 300-step column is a completed-map, target-RGB pose adjustment. Near-culling, pixel-center convention, resolution, LPIPS backbone and frame selection are part of a score's definition.

### Chronological reconstruction

At a frame's arrival, only the current and past observations are available for localization. The native Gaussian map is frozen for the 24-step pose fit, and the pose is written before sparse mapping. Every mapping revision records its contributing sparse image IDs. Difix receives only renders of synthetic cameras and admitted sparse RGB as its references. Its final two rounds use 3,000 updates each, with matching schedule and input views across tracking arms. The evaluator renders from the sealed test poses and checks the trace and map provenance.

The three-scene equal mean of the fixed smooth + previous-frame configuration is 18.46 dB, compared with 18.25 dB for the original LightGlue. The DL3DV temporal-only control is 14.58 dB. Its isolated improvement is 0.74 dB and it removes the 13 velocity-only test initializations. Smooth PnP with the fallback is 14.48 dB there and has better replay agreement. The KITTI motion-warm-start diagnostic scores 16.03 dB, although its 105-frame replay difference of 0.001006 is slightly above the registered 0.001 tolerance. The main comparative table uses the same smooth + previous-frame variant across all three scenes.

The fixed-history BA and the tested confidence guard are ablations. The separate offline Waymo sparse BA preserves all input images, jointly adjusts their poses, and reconstructs in that new coordinate frame. A direct ranking against a literature number requires alignment on camera inputs, dataset splits, metrics and resolution.

### Matched teacher comparison

[Matched teacher records](../results/teacher_control/) extend the causal evaluation to all mandatory course scenes. The two branches start from an identical arrival-map checkpoint and use the same seal, 3,000 updates per round, fixed real camera geometry, and matching optimizer settings. The real-only branch samples sparse real images at every step. The Difix branch replaces half of the sampling probability with restored pseudo views. The scores include full per-frame PSNR, SSIM, VGG-LPIPS, and Alex-LPIPS for the shared Round 0 and both checkpoints from each branch. The Round 0 re-score matches the prior arrival scores exactly on all 738 scored views. The RE10K replay at cutoff index 95 gives a maximum pose-element difference of 0.0000241.

At the second round, real-only averages 21.80 dB to Difix's 21.31 dB, with equal weight for each scene. Real-only leads in both PSNR and VGG-LPIPS on each scene. In the reference-aligned DL3DV pilot, Difix leads by 0.55 dB from a different starting map, test subset and 700-step schedule. Together the two studies show that the effect of generated supervision depends on the evaluation setting and fit.

### Experimental ablations

- [Calibration replay](../results/course_pose_aa_pilot.json) changes the principal point on each frozen map while holding its pose, resolution and renderer fixed.
- [Same-start DL3DV experiment](../results/course/dl3dv_same_start_difix.json) compares two 700-step rounds of real-only, Difix, and a three-state image/video teacher. These arms start from the same map. The reference-aligned scoring policy and frame subset are separate from the causal benchmark.
- [Waymo depth and rendering pilots](../results/course/waymo-405841/) contain zero-TTO controls for AA, SH, dropout, depth crossover, and sparse BA.
- [Historical 20-scene study](../results/course/historical_20_scene_fzh.json) includes real-only, raw-render identity, warped observations and Difix. The controls share an optimization schedule and start from different Round 0 map bytes. Its 300-step target-pose columns document a retrospective study.

## Historical diagnostics

- The [13-scene local BRPO proxy](../results/historical/causal_13_scene_local_proxy.json) covers 2,655 non-input frames per method. Both arms use their own VGGT-Omega/PyrLK causal track and zero final pose updates. Dense25 and the local proxy average 20.206 and 20.221 dB. The `paper` column records published numbers with a different frontend. The local proxy approximates BRPO using locally implemented components.
- The [13-scene map-transfer diagnostic](../results/historical/causal_13_scene_archived_maps.json) gives 12.155 dB for a global Sim(3) alone and 20.637 dB for archived maps with local alignment and a 1,500-step refit. The local proxy reaches 20.677 dB when given the same extra fitting steps. The archive arm uses several historical map recipes. These numbers measure sensitivity to alignment and fitting choices.
- The [native S3PO KITTI-07 run](../results/historical/s3po_online_kitti07.json) provides all 180 scored frames per arm. It evaluates the last online map before the final appearance refinement. The [20-scene Dense25 trial](../results/historical/dense25_20_scene_benchmark.json) publishes both zero-update and final-map target-RGB adjustment columns under its historical split.
- The [RE10K geometry audit](../results/historical/re10k_1600_geometry_audit.json) aggregates 1,600 clips by source video and records correspondence errors and inspection flags. The flags indicate cases for manual inspection. The supplied images, cameras, and evaluation population remained intact.

## Artifacts and units

PSNR is reported in dB. ATE is a center RMSE after Sim(3) alignment, in meters where reference translations have metric scale and in reference units otherwise. The replay criterion is the largest absolute element-wise difference of paired camera-to-world matrices. A pass requires a difference below 0.001. The causal score audit compares the sealed camera and the map revision used when scoring an existing run.

Each released causal arm includes the estimated pose trace, mapping revision history, and its evaluation JSON. Assisted methods also include short and, where available, long prefix-replay receipts. For printed tables, the report rounds values for presentation, while the JSON preserves stored numerical precision.
