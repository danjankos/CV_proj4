"""Shared helpers: scene metadata, COLMAP model IO, pose alignment."""
import hashlib
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCENES = os.path.join(ROOT, "data", "scenes")
ALL_SCENES = ["re10k_1", "dl3dv_2", "waymo_405841"]


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_sha256(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def load_scene(name, protocol=None):
    metadata_path = os.path.join(SCENES, name, "scene.json")
    with open(metadata_path) as f:
        meta = json.load(f)
    meta["image_dir"] = os.path.join(SCENES, name, "images")
    meta["c2w"] = np.array([fr["c2w"] for fr in meta["frames"]])
    meta["names"] = [fr["file"] for fr in meta["frames"]]
    N = meta["splits"]["stride"]
    meta["splits"]["val"] = [i for i in range(len(meta["names"])) if i % N == N // 4]
    if protocol is None:
        return meta
    with open(protocol) as f:
        manifest = json.load(f)
    if manifest["schema"] != "cv.adags_protocol.v1":
        raise ValueError("Unsupported frame protocol")
    entry = manifest["scenes"][name]
    if entry["source_metadata_sha256"] != file_sha256(metadata_path):
        raise ValueError("Scene metadata changed after protocol registration")
    count = entry["frame_count"]
    if not isinstance(count, int) or not 0 < count <= len(meta["frames"]):
        raise ValueError("Invalid protocol frame cap")
    if entry["K"] != meta["K"] or entry["width"] != meta["width"] or entry["height"] != meta["height"]:
        raise ValueError("Protocol intrinsics/native dimensions mismatch")
    records = entry["frame_records"]
    ids = entry["input_ids"]
    if (entry["stride"] != N or ids != list(range(0, count, N)) or
            entry["eval_ids"] != [i for i in range(count) if i not in set(ids)] or
            entry["val_ids"] != [i for i in range(count) if i % N == N // 4] or
            len(records) != count):
        raise ValueError("Protocol frame partition mismatch")
    expected_mid = [a + o for a, b in zip(ids[:-1], ids[1:])
                    for o in (round(.4 * N), round(.6 * N)) if b - a == N]
    if entry["mid_ids"] != expected_mid:
        raise ValueError("Protocol all-gap validation mismatch")
    for i, row in enumerate(records):
        frame = meta["frames"][i]
        if row["id"] != i or row["file"] != frame["file"] or row["src"] != frame["src"]:
            raise ValueError("Protocol source frame order/identity mismatch")
        if i in ids and file_sha256(os.path.join(meta["image_dir"], frame["file"])) != row["image_sha256"]:
            raise ValueError("Sparse input image changed after protocol registration")
    meta["frames"] = meta["frames"][:count]
    meta["names"] = meta["names"][:count]
    meta["c2w"] = meta["c2w"][:count]
    meta["splits"].update(sparse_train=ids, val=entry["val_ids"], mid=entry["mid_ids"],
                           all_noninput=entry["eval_ids"],
                           test=[i for i in meta["splits"]["test"] if i < count and i not in ids])
    meta["protocol"] = dict(path=os.path.abspath(protocol), sha256=file_sha256(protocol), scene=entry)
    return meta


def link_images(meta, dst_dir, indices):
    """Populate dst_dir/images with symlinks to the selected frames."""
    img_dir = os.path.join(dst_dir, "images")
    os.makedirs(img_dir, exist_ok=True)
    for i in indices:
        fn = meta["names"][i]
        dst = os.path.join(img_dir, fn)
        if not os.path.lexists(dst):
            os.symlink(os.path.join(meta["image_dir"], fn), dst)
    return img_dir


def read_colmap_c2w(model_dir):
    """Return {image_name: 4x4 camera-to-world (OpenCV)} from a COLMAP model."""
    import pycolmap
    rec = pycolmap.Reconstruction(model_dir)
    out = {}
    for img in rec.images.values():
        w2c = np.eye(4)
        w2c[:3, :4] = img.cam_from_world.matrix()
        out[img.name] = np.linalg.inv(w2c)
    return out


def umeyama(src, dst, with_scale=True):
    """Sim(3) s, R, t minimising ||dst - (s R src + t)||, src/dst are Nx3."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    cov = xd.T @ xs / len(src)
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    var_s = (xs ** 2).sum() / len(src)
    s = (D * np.diag(S)).sum() / var_s if with_scale else 1.0
    t = mu_d - s * R @ mu_s
    return s, R, t


def align_pose_sim3(est_c2w, gt_c2w):
    """Sim(3) est -> gt using the camera *orientations* for R (chordal rotation average of
    R_gt R_est^T) and least squares on the centres for s, t. Unlike centre-only Umeyama,
    R stays well determined when the trajectory is close to a straight line."""
    M = sum(g[:3, :3] @ e[:3, :3].T for e, g in zip(est_c2w, gt_c2w))
    U, _, Vt = np.linalg.svd(M)
    R = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
    ce, cg = est_c2w[:, :3, 3], gt_c2w[:, :3, 3]
    xe, xg = ce - ce.mean(0), cg - cg.mean(0)
    s = float((xg * (xe @ R.T)).sum() / max((xe ** 2).sum(), 1e-12))
    t = cg.mean(0) - s * R @ ce.mean(0)
    return s, R, t


def rot_angle(Rm):
    return np.degrees(np.arccos(np.clip((np.trace(Rm) - 1) / 2, -1, 1)))


def pose_errors(est_c2w, gt_c2w):
    """ate_rmse: standard ATE (centre-only Sim(3) Umeyama, as evo). rot_err_deg: mean absolute
    rotation error after orientation-based Sim(3) alignment. rpe_rot_deg: mean error of the
    relative rotation between consecutive frames (alignment free)."""
    s, R, t = umeyama(est_c2w[:, :3, 3], gt_c2w[:, :3, 3])
    aligned_t = (s * (R @ est_c2w[:, :3, 3].T)).T + t
    ate = np.sqrt(((aligned_t - gt_c2w[:, :3, 3]) ** 2).sum(1).mean())
    _, Ra, _ = align_pose_sim3(est_c2w, gt_c2w)
    rot_err = [rot_angle(g[:3, :3].T @ Ra @ e[:3, :3]) for e, g in zip(est_c2w, gt_c2w)]
    rpe = [rot_angle((g0[:3, :3].T @ g1[:3, :3]).T @ (e0[:3, :3].T @ e1[:3, :3]))
           for e0, e1, g0, g1 in zip(est_c2w[:-1], est_c2w[1:], gt_c2w[:-1], gt_c2w[1:])]
    # scene extent: normalise ATE so scenes with arbitrary GT scale are comparable
    extent = np.linalg.norm(gt_c2w[:, :3, 3] - gt_c2w[:, :3, 3].mean(0), axis=1).max()
    return dict(ate_rmse=float(ate), ate_rel=float(ate / max(extent, 1e-9)),
                rot_err_deg=float(np.mean(rot_err)), rpe_rot_deg=float(np.mean(rpe)) if rpe else None,
                sim3_scale=float(s), n=len(gt_c2w))


def write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1)
