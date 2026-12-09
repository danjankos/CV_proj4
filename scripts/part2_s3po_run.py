"""Part 2 / Option B: run S3PO-GS (monocular 3DGS-SLAM, no GT poses) on the
full or sparse frame set prepared by part2_s3po_prepare.py.

Writes outputs/part2/<scene>/s3po_<mode>/{run.log, recon.json}; recon.json holds the
estimated camera-to-world pose of every input frame (keyed by our frame index),
the Gaussian ply path and the pose errors against GT (Sim(3)-aligned, all frames).
Run inside env/activate_s3po.sh.
"""
import argparse
import glob
import json
import os
import subprocess
import time

import numpy as np

from common import ROOT, load_scene, pose_errors, write_json

S3PO = os.path.join(ROOT, "third_party", "S3PO-GS")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene")
    ap.add_argument("mode", choices=["full", "sparse"])
    ap.add_argument("--config", default=None, help="override config (default configs/s3po/<scene>_<mode>.yaml)")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--reuse", action="store_true",
                    help="skip SLAM and only post-process an existing run (S3PO-GS can hang at exit after "
                         "writing its results, e.g. waymo_153495)")
    args = ap.parse_args()
    tag = args.tag or f"s3po_{args.mode}"
    cfg = args.config or os.path.join(ROOT, "configs", "s3po", f"{args.scene}_{args.mode}.yaml")
    out = os.path.join(ROOT, "outputs", "part2", args.scene, tag)
    os.makedirs(out, exist_ok=True)

    if args.config or args.tag:  # keep results of variants apart
        import yaml
        with open(cfg) as f:
            c = yaml.safe_load(f)
        c.setdefault("Results", {})["save_dir"] = out
        cfg = os.path.join(out, "config.yaml")
        with open(cfg, "w") as f:
            yaml.safe_dump(c, f, sort_keys=False)

    env = dict(os.environ, MAST3R_WEIGHTS=os.path.join(
        ROOT, "checkpoints", "MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric"))
    t = time.time()
    if args.reuse:
        wall = None
    else:
        with open(os.path.join(out, "run.log"), "w") as f:
            p = subprocess.run(["python", "slam.py", "--config", cfg], cwd=S3PO, env=env,
                               stdout=f, stderr=subprocess.STDOUT)
        wall = time.time() - t
        if p.returncode != 0:
            raise SystemExit(f"S3PO-GS failed, see {out}/run.log")

    run_dir = max(glob.glob(os.path.join(out, "*", "*", "trj_all_frames.json")), key=os.path.getmtime)
    run_dir = os.path.dirname(run_dir)
    with open(os.path.join(run_dir, "trj_all_frames.json")) as f:
        trj = json.load(f)
    data_dir = os.path.join(ROOT, "data", "s3po", f"{args.scene}_{args.mode}")
    with open(os.path.join(data_dir, "frame_ids.json")) as f:
        ids = json.load(f)
    est = {ids[int(k)]: np.array(v) for k, v in trj["c2w"].items()}

    meta = load_scene(args.scene)
    fr = sorted(est)
    errs = pose_errors(np.stack([est[i] for i in fr]), meta["c2w"][fr])
    rec = dict(
        scene=args.scene, mode=args.mode, tag=tag, n_input=len(ids), n_tracked=len(est),
        keyframes=[ids[k] for k in trj["kf_indices"]], slam_time_s=trj["total_time_s"], wall_time_s=wall,
        ply=os.path.relpath(os.path.join(run_dir, "point_cloud", "final", "point_cloud.ply"), ROOT),
        run_dir=os.path.relpath(run_dir, ROOT), pose=errs,
        c2w={str(i): est[i].tolist() for i in fr},
    )
    write_json(os.path.join(out, "recon.json"), rec)
    print(json.dumps({k: rec[k] for k in ("scene", "mode", "n_tracked", "slam_time_s", "pose")}))


if __name__ == "__main__":
    main()
