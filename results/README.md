# Numerical records

- [causal_smooth_pnp.json](causal_smooth_pnp.json) gives the main LightGlue, smooth solver, temporal fallback and KITTI warm-start comparisons.
- [causal_anchored_pose.json](causal_anchored_pose.json) gives the earlier controlled PyrLK, LightGlue and fixed-anchor BA comparison.
- [causal/](causal/) contains individual arrival and final metrics, per-frame scores, sealed estimated pose traces, map revision histories, and prefix tests. Some ablations stop at arrival scoring.
- [protocols/](protocols/) registers prepared RGB hashes, frame IDs, image sizes, calibration and the sparse/evaluation split. It contains only the numeric and identifier metadata.
- [teacher_control/](teacher_control/) records the matched causal real-only and Difix continuations on the three mandatory course scenes, including all test frames at each round and the frozen Round 0 parity comparison.
- [course/](course/) contains dense initialization, sparse S3PO, teacher, principal-point, and historical experiment records.
- [course_pose_aa_pilot.json](course_pose_aa_pilot.json) summarizes the offline camera, BA, AA, SH, dropout and structural diagnostics.
- [historical/](historical/) contains the 13-scene local BRPO proxy and map-transfer diagnostics, the native S3PO KITTI-07 per-frame scores, the 20-scene Dense25 trial, and the RE10K geometry audit summary. The [protocol notes](../docs/experiments.md#historical-diagnostics) identify the differences between these runs.

Paths beginning with `outputs/`, `archive/` or `build/` identify the environment where a historical result was produced. Use the release filenames in this directory for the corresponding small records. Estimated pose traces are copied with identical bytes so that their SHA-256 values still match the scoring receipts. JSON path strings elsewhere were made repository-relative or mapped to a neutral archive label. Some map and binary hashes identify inputs to obtain separately.

Run `python scripts/verify_release_records.py` to check trace checksums, prior map revisions, and scoring frame IDs without CUDA.

See [experimental protocols](../docs/experiments.md) for the meaning of each metric field and [reproduction](../docs/reproduce.md) to generate a fresh run.
