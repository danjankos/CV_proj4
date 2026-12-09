"""Build S3PO-GS input folders + configs for the full and sparse settings.

full   : every frame except the held-out test frames
sparse : the course sparsity (1/10 Waymo, 1/30 DL3DV / Re10k)

Waymo keeps the raw (distorted) frames and S3PO-GS's own calibration/undistortion,
exactly as in its 405841.yaml. depth/ and mono_depth/ point at the RGB frames so no
LiDAR depth can leak into this RGB-only run (the DL3DV loader does the same).
"""
import glob
import json
import os

import yaml

from common import ROOT, load_scene

S3PO = os.path.join(ROOT, "third_party", "S3PO-GS")
DATA = os.path.join(ROOT, "data", "s3po")
CFG = os.path.join(ROOT, "configs", "s3po")


def s3po_config(scene):
    """Upstream config for a scene: waymo_<seg> -> the yaml whose dataset_path names <seg>."""
    if scene.startswith("waymo"):
        seg = scene.split("_")[1]
        for f in sorted(glob.glob(os.path.join(S3PO, "configs/mono/waymo/*.yaml"))):
            with open(f) as fh:
                if f"/{seg}/" in fh.read():
                    return f
    if scene.startswith("kitti"):
        return os.path.join(S3PO, f"configs/mono/KITTI/{scene.split('_')[1]}.yaml")
    return os.path.join(S3PO, "configs/mono/dl3dv/2.yaml")


def link(src, dst):
    if not os.path.lexists(dst):
        os.symlink(src, dst)


def build(scene, mode):
    meta = load_scene(scene)
    ids = meta["splits"]["dense_train" if mode == "full" else "sparse_train"]
    name = f"{scene}_{mode}"
    d = os.path.join(DATA, name)
    os.makedirs(os.path.join(d, "rgb"), exist_ok=True)
    out_dir = os.path.join(ROOT, "outputs", "part2", scene, f"s3po_{mode}")

    raw = os.path.dirname(os.path.join(ROOT, meta["source"]))  # folder holding rgb/ (+ gt/ or cameras.json)
    if scene.startswith(("waymo", "kitti")):
        kitti = scene.startswith("kitti")
        for sub in ("gt",) if kitti else ("gt", "depth", "mono_depth"):
            os.makedirs(os.path.join(d, sub), exist_ok=True)
        for k, i in enumerate(ids):
            src = meta["frames"][i]["src"]  # e.g. 000123.png
            stem = os.path.splitext(src)[0]
            link(os.path.join(raw, "rgb", src), os.path.join(d, "rgb", f"{k:06d}.png"))
            if not kitti:
                link(os.path.join(raw, "rgb", src), os.path.join(d, "depth", f"{k:06d}.png"))
                link(os.path.join(raw, "rgb", src), os.path.join(d, "mono_depth", f"{k:06d}.png"))
            link(os.path.join(raw, "gt", stem + ".txt"), os.path.join(d, "gt", f"{k:06d}.txt"))
        with open(s3po_config(scene)) as f:
            cfg = yaml.safe_load(f)
        cfg["inherit_from"] = f"configs/mono/{'KITTI' if kitti else 'waymo'}/base_config.yaml"
        cfg["Dataset"]["dataset_path"] = d
        if kitti:
            cfg["Dataset"].update(begin=0, end=len(ids))
    else:
        if os.path.exists(os.path.join(raw, "cameras.json")):
            with open(os.path.join(raw, "cameras.json")) as f:
                cams = json.load(f)
        else:  # scenes converted from a COLMAP model (Tanks and Temples, Mip-NeRF 360): GT poses in the
            # DL3DV loader's format (scalar-last quaternion + translation, camera-to-world); only used for ATE
            from scipy.spatial.transform import Rotation
            cams = [dict(cam_quat=Rotation.from_matrix(c[:3, :3]).as_quat().tolist(), cam_trans=c[:3, 3].tolist())
                    for c in meta["c2w"]]
        for k, i in enumerate(ids):
            link(os.path.join(meta["image_dir"], meta["names"][i]), os.path.join(d, "rgb", f"frame_{k:05d}.png"))
        with open(os.path.join(d, "cameras.json"), "w") as f:
            json.dump([cams[i] for i in ids], f, indent=1)
        with open(os.path.join(S3PO, "configs/mono/dl3dv/2.yaml")) as f:
            cfg = yaml.safe_load(f)
        K = meta["K"]
        cfg["inherit_from"] = "configs/mono/dl3dv/base_config.yaml"
        cfg["Dataset"].update(dataset_path=d + "/", begin=0, end=len(ids))
        cfg["Dataset"]["Calibration"].update(fx=K[0][0], fy=K[1][1], cx=K[0][2], cy=K[1][2],
                                             width=meta["width"], height=meta["height"])
    if mode == "sparse":
        # Upstream keyframe policy needs >= kf_interval (5) frames between keyframes, which on
        # 10-20 sparse frames leaves 2-4 keyframes (re10k_1: frames 0 and 5 only) and the map
        # is built from those alone. With sparse input every frame must be allowed to be one.
        cfg.setdefault("Training", {})["kf_interval"] = 1
    cfg.setdefault("Results", {})["save_dir"] = out_dir
    os.makedirs(CFG, exist_ok=True)
    with open(os.path.join(CFG, f"{name}.yaml"), "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    with open(os.path.join(d, "frame_ids.json"), "w") as f:
        json.dump(ids, f)
    print(f"{name}: {len(ids)} frames -> {d}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", nargs="*", default=["re10k_1", "dl3dv_2", "waymo_405841"])
    ap.add_argument("--modes", nargs="*", default=["full", "sparse"])
    a = ap.parse_args()
    for s in a.scenes:
        for m in a.modes:
            build(s, m)
