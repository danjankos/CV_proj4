"""Evaluate a Part 2 reconstruction (S3PO-GS Gaussians + estimated poses) on the
held-out test frames with the unified protocol of gs_eval.py.
Run in env/activate_cv3d.sh. Writes <recon dir>/eval.json and renders to <recon dir>/eval_renders/.
"""
import argparse
import json
import os

import numpy as np

from common import ROOT, load_scene, write_json
from gs_eval import evaluate, load_gaussians, test_poses_in_recon_frame


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene")
    ap.add_argument("--tag", default="s3po_sparse")
    ap.add_argument("--tto_iters", type=int, default=300)
    ap.add_argument("--split", choices=["test", "val"], default="test")
    args = ap.parse_args()
    d = os.path.join(ROOT, "outputs", "part2", args.scene, args.tag)
    with open(os.path.join(d, "recon.json")) as f:
        rec = json.load(f)
    meta = load_scene(args.scene)
    est = {int(k): np.array(v) for k, v in rec["c2w"].items()}
    test_c2w, sim = test_poses_in_recon_frame(meta, est, meta["splits"][args.split])
    g = load_gaussians(os.path.join(ROOT, rec["ply"]))
    sfx = "" if args.split == "test" else "_val"
    res = evaluate(g, meta, test_c2w, tto_iters=args.tto_iters, save_dir=os.path.join(d, "eval_renders" + sfx),
                   K=rec.get("K"))
    out = dict(scene=args.scene, tag=args.tag, split=args.split, n_gaussians=int(g.get_xyz.shape[0]), sim3=sim,
               pose=rec["pose"], slam_time_s=rec["slam_time_s"], **res)
    write_json(os.path.join(d, f"eval{sfx}.json"), out)
    print(json.dumps({k: out[k] for k in ("scene", "tag", "n_gaussians", "pose", "mean")}))


if __name__ == "__main__":
    main()
