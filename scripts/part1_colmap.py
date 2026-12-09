"""Part 1 / Plan A: classical COLMAP SfM on every frame of a scene.

Writes outputs/part1/<scene>/colmap/{images/, sparse/0/, init.json}.
Intrinsics are estimated (one shared SIMPLE_PINHOLE camera, fx = fy; the frames
are already undistorted) so COLMAP and VGGT solve the same problem: images in,
cameras + sparse geometry out. (A PINHOLE model lets BA drift fx and fy apart:
on re10k_1 it returned fy = 147 vs GT 219.5.)
"""
import argparse
import os
import shutil
import time

import numpy as np
import pycolmap

from common import ROOT, load_scene, link_images, read_colmap_c2w, pose_errors, write_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene")
    ap.add_argument("--matcher", choices=["sequential", "exhaustive"], default="sequential")
    ap.add_argument("--overlap", type=int, default=20)
    ap.add_argument("--max_features", type=int, default=8192)
    ap.add_argument("--camera_model", default="SIMPLE_PINHOLE")
    ap.add_argument("--known_intrinsics", action="store_true",
                    help="fix the GT calibration (PINHOLE fx,fy,cx,cy) and do not refine it in BA")
    ap.add_argument("--tag", default="colmap")
    args = ap.parse_args()

    meta = load_scene(args.scene)
    n = len(meta["names"])
    out = os.path.join(ROOT, "outputs", "part1", args.scene, args.tag)
    if os.path.exists(out):
        shutil.rmtree(out)
    img_dir = link_images(meta, out, range(n))
    db = os.path.join(out, "database.db")

    timing = {}
    t = time.time()
    sift = pycolmap.SiftExtractionOptions()
    sift.max_num_features = args.max_features
    reader = pycolmap.ImageReaderOptions()
    model = args.camera_model
    if args.known_intrinsics:
        K = meta["K"]
        model = "PINHOLE"
        reader.camera_params = f"{K[0][0]},{K[1][1]},{K[0][2]},{K[1][2]}"
    pycolmap.extract_features(db, img_dir, camera_mode=pycolmap.CameraMode.SINGLE,
                              camera_model=model, reader_options=reader, sift_options=sift)
    timing["features_s"] = time.time() - t

    t = time.time()
    if args.matcher == "exhaustive":
        pycolmap.match_exhaustive(db)
    else:
        opts = pycolmap.SequentialMatchingOptions()
        opts.overlap = args.overlap
        opts.quadratic_overlap = True
        opts.loop_detection = False
        pycolmap.match_sequential(db, matching_options=opts)
    timing["matching_s"] = time.time() - t

    t = time.time()
    all_dir = os.path.join(out, "sparse_all")
    os.makedirs(all_dir, exist_ok=True)
    mapper = pycolmap.IncrementalPipelineOptions()
    if args.known_intrinsics:
        mapper.ba_refine_focal_length = False
        mapper.ba_refine_principal_point = False
        mapper.ba_refine_extra_params = False
    recs = pycolmap.incremental_mapping(db, img_dir, all_dir, options=mapper)
    timing["mapping_s"] = time.time() - t
    timing["total_s"] = sum(timing.values())

    if not recs:
        write_json(os.path.join(out, "init.json"), dict(method=args.tag, scene=args.scene, failed=True, timing=timing))
        raise SystemExit("COLMAP produced no model")
    best_id, best = max(recs.items(), key=lambda kv: kv[1].num_reg_images())
    model_dir = os.path.join(out, "sparse", "0")
    os.makedirs(model_dir, exist_ok=True)
    best.write(model_dir)

    est = read_colmap_c2w(model_dir)
    reg = [i for i, fn in enumerate(meta["names"]) if fn in est]
    errs = pose_errors(np.stack([est[meta["names"][i]] for i in reg]), meta["c2w"][reg])
    cam = next(iter(best.cameras.values()))
    info = dict(
        method=args.tag, scene=args.scene, n_frames=n, n_registered=len(reg), n_models=len(recs),
        n_points3d=best.num_points3D(), camera_params=list(cam.params),
        focal_gt=[meta["K"][0][0], meta["K"][1][1]], timing=timing, pose=errs,
        test_registered=sum(meta["names"][i] in est for i in meta["splits"]["test"]),
        settings=vars(args),
    )
    write_json(os.path.join(out, "init.json"), info)
    print(info)


if __name__ == "__main__":
    main()
