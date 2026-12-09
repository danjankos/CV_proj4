"""Convert the three course scenes (and the extra S3PO-GS / BRPO benchmark scenes) into one
common layout.

data/scenes/<scene>/
    images/00000.png ...      undistorted RGB, renamed by frame index
    scene.json                intrinsics, GT camera-to-world poses (OpenCV), splits

Splits (shared by Part 1/2/3 so numbers are comparable):
    sparse_train : i % N == 0          (Part 2/3 input; N = course sparsity)
    test         : i % N == N // 2     (held out everywhere)
    dense_train  : all frames not in test (Part 1 input)
"""
import argparse
import fcntl
import glob
import json
import os
from pathlib import Path
import sys
import tempfile

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "Project4")
EXTRA = os.path.join(ROOT, "data", "extra")  # S3PO-GS releases: waymo/<seg>.zip, dl3dv/<i>.zip, kitti/07.zip
OUT = os.path.join(ROOT, "data", "scenes")
S3PO_CFG = os.path.join(ROOT, "third_party", "S3PO-GS", "configs", "mono")
WAYMO_EXTRA = ["100613", "13476", "106762", "132384", "152706", "153495", "158686", "163453"]

# Waymo calibration copied from S3PO-GS configs/mono/waymo/405841.yaml
WAYMO_CALIB = dict(fx=2066.697564417299, fy=2066.697564417299,
                   cx=950.5512774150723, cy=641.1870541472169,
                   dist=[0.036260226499726975, -0.35323300768499216,
                         0.0003256378403347263, 0.00021755891240936618, 0.0])


def splits(n, stride, test_offset=None):
    """test_offset = 0 (3DGS's every-8th-image test split): sparse inputs move to i % N == N/2,
    so test frames still lie halfway between sparse inputs."""
    t_off = stride // 2 if test_offset is None else test_offset
    s_off = 0 if test_offset is None else (t_off + stride // 2) % stride
    test = [i for i in range(n) if i % stride == t_off]
    return dict(
        stride=stride,
        test_offset=t_off,
        sparse_train=[i for i in range(n) if i % stride == s_off],
        test=test,
        dense_train=[i for i in range(n) if i not in set(test)],
    )


def load_quat_cameras(scene_dir, n_expected):
    with open(os.path.join(scene_dir, "cameras.json")) as f:
        cams = json.load(f)
    assert len(cams) == n_expected, (len(cams), n_expected)
    c2ws = []
    for c in cams:
        c2w = np.eye(4)
        c2w[:3, :3] = Rotation.from_quat(c["cam_quat"]).as_matrix()  # scalar-last (x, y, z, w)
        c2w[:3, 3] = c["cam_trans"]
        c2ws.append(c2w)
    return np.stack(c2ws)


def write_scene(name, frames, K, size, c2ws, stride, undistort=None, resize=None, test_offset=None,
                *, output_root=None):
    if not frames or len(frames) != len(c2ws):
        raise ValueError("Scene image/pose count mismatch or empty scene")
    out_dir = os.path.join(OUT if output_root is None else output_root, name)
    img_dir = os.path.join(out_dir, "images")
    os.makedirs(img_dir, exist_ok=True)
    w, h = size
    maps = None
    if undistort is not None:
        maps = cv2.initUndistortRectifyMap(K, np.array(undistort), np.eye(3), K, (w, h), cv2.CV_32FC1)
    names = []
    for i, src in enumerate(frames):
        img = cv2.imread(src, cv2.IMREAD_COLOR)
        assert img is not None and img.shape[:2] == (h, w), (src, None if img is None else img.shape)
        if maps is not None:
            img = cv2.remap(img, maps[0], maps[1], cv2.INTER_LINEAR)
        if resize is not None:
            img = cv2.resize(img, resize, interpolation=cv2.INTER_AREA)
        fn = f"{i:05d}.png"
        if not cv2.imwrite(os.path.join(img_dir, fn), img):
            raise OSError(f"Image write failed: {os.path.join(img_dir, fn)}")
        names.append(fn)
    if resize is not None:
        K = K.copy()
        K[0] *= resize[0] / w
        K[1] *= resize[1] / h
        w, h = resize
    meta = dict(
        name=name, width=w, height=h,
        K=K.tolist(),
        source=os.path.relpath(os.path.dirname(frames[0]), ROOT),
        undistorted=undistort is not None,
        frames=[dict(file=fn, src=os.path.basename(s), c2w=c.tolist()) for fn, s, c in zip(names, frames, c2ws)],
        splits=splits(len(frames), stride, test_offset),
    )
    with open(os.path.join(out_dir, "scene.json"), "w") as f:
        json.dump(meta, f, indent=1)
    sp = meta["splits"]
    print(f"{name}: {len(frames)} frames {w}x{h}, sparse={len(sp['sparse_train'])} "
          f"test={len(sp['test'])} dense_train={len(sp['dense_train'])}")


def waymo_calib(seg):
    """Calibration of a Waymo segment from the S3PO-GS config whose dataset_path names it."""
    import yaml
    for f in glob.glob(os.path.join(S3PO_CFG, "waymo", "*.yaml")):
        with open(f) as fh:
            cfg = yaml.safe_load(fh)
        ds = cfg.get("Dataset", {})
        if f"/{seg}/" in ds.get("dataset_path", ""):
            c = ds["Calibration"]
            return dict(fx=c["fx"], fy=c["fy"], cx=c["cx"], cy=c["cy"], dist=[c["k1"], c["k2"], c["p1"], c["p2"], c["k3"]])
    raise KeyError(seg)


def posed_frames(d, name, K, size, stride, undistort=None):
    """rgb/*.png + gt/*.txt (4x4 camera-to-world, OpenCV axes) as in S3PO-GS's Waymo / KITTI data."""
    frames = sorted(glob.glob(os.path.join(d, "rgb", "*.png")))
    poses = sorted(glob.glob(os.path.join(d, "gt", "*.txt")))
    assert len(frames) == len(poses)
    c2ws = np.stack([np.loadtxt(p).reshape(4, 4) for p in poses])
    write_scene(name, frames, K, size, c2ws, stride=stride, undistort=undistort)


def waymo(seg="405841"):
    if seg == "405841":
        d, c = os.path.join(RAW, "405841", "FRONT"), WAYMO_CALIB
    else:
        d, c = glob.glob(os.path.join(EXTRA, "waymo", seg, "**", "FRONT"), recursive=True)[0], waymo_calib(seg)
    K = np.array([[c["fx"], 0, c["cx"]], [0, c["fy"], c["cy"]], [0, 0, 1.0]])
    posed_frames(d, f"waymo_{seg}", K, (1920, 1280), 10, undistort=c["dist"])


def kitti(seq="07"):
    # calibration from S3PO-GS configs/mono/KITTI/07.yaml (rectified, no distortion); 1/10 as in BRPO
    K = np.array([[707.0912, 0, 601.8873], [0, 707.0912, 183.1104], [0, 0, 1.0]])
    posed_frames(os.path.join(EXTRA, "kitti", seq, seq), f"kitti_{seq}", K, (1226, 370), 10)


KITTI_STANDARD_WINDOWS = {
    "00": [480, 680], "02": [1490, 1690], "03": [280, 480], "05": [0, 200],
    "06": [160, 360], "08": [2128, 2328], "10": [89, 289],
}


def _kitti_helpers():
    """Import only project-owned scripts, including under Python's isolated (-I) mode.

    The acquisition helper is deliberately deferred: legacy preparation does not depend on it.
    No raw-data or current-working-directory path is added to the import search path.
    """
    scripts = os.path.join(ROOT, "scripts")
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    import common
    import kitti_odometry_data
    for module in (common, kitti_odometry_data):
        if Path(module.__file__).resolve().parent != Path(scripts).resolve():
            raise ImportError("KITTI helpers must come from trusted project scripts")
    return common, kitti_odometry_data


def _read_json(path):
    def invalid_constant(value):
        raise ValueError(f"Nonfinite JSON constant: {value}")

    def unique_keys(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate JSON key: {key}")
            result[key] = value
        return result

    with open(path) as f:
        return json.load(f, parse_constant=invalid_constant, object_pairs_hook=unique_keys)


def _proper_poses(poses, label):
    poses = np.asarray(poses, dtype=np.float64)
    if poses.ndim != 3 or poses.shape[1:] != (4, 4) or not np.isfinite(poses).all():
        raise ValueError(f"{label}: expected finite 4x4 poses")
    rotation = poses[:, :3, :3]
    if (not np.allclose(poses[:, 3, :], [0, 0, 0, 1], rtol=0, atol=1e-10) or
            not np.allclose(rotation.transpose(0, 2, 1) @ rotation, np.eye(3), rtol=0, atol=1e-5) or
            not np.allclose(np.linalg.det(rotation), 1, rtol=0, atol=1e-5)):
        raise ValueError(f"{label}: poses are not proper rigid camera-to-world transforms")
    return poses


def read_kitti_calibration(path):
    """Return native P2 intrinsics and E_cam2_from_cam0; never use Tr/IMU/Velodyne."""
    projections = {}
    with open(path) as f:
        for number, line in enumerate(f, 1):
            label, separator, values = line.partition(":")
            if not separator or label in projections:
                raise ValueError(f"{path}:{number}: malformed or duplicate calibration row")
            try:
                row = np.array([float(v) for v in values.split()], dtype=np.float64)
            except ValueError as exc:
                raise ValueError(f"{path}:{number}: malformed calibration") from exc
            if row.size != 12 or not np.isfinite(row).all():
                raise ValueError(f"{path}:{number}: calibration must contain 12 finite values")
            projections[label] = row.reshape(3, 4)
    if not {"P0", "P2"} <= projections.keys():
        raise ValueError(f"{path}: P0 and P2 are required")
    for label in ("P0", "P2"):
        K = projections[label][:, :3]
        expected = np.array([[K[0, 0], 0, K[0, 2]], [0, K[1, 1], K[1, 2]], [0, 0, 1]])
        if K[0, 0] <= 0 or K[1, 1] <= 0 or not np.allclose(K, expected, rtol=0, atol=1e-10):
            raise ValueError(f"{path}: {label} is not standard pinhole calibration")
    if not np.allclose(projections["P0"][:, 3], 0, rtol=0, atol=1e-10):
        raise ValueError(f"{path}: P0 is not the cam0 reference [K0|0]")
    K2 = projections["P2"][:, :3].copy()
    extrinsic = np.eye(4)
    # All xyz components matter (including the small vertical/depth baseline).
    extrinsic[:3, 3] = np.linalg.solve(K2, projections["P2"][:, 3])
    if not np.isfinite(extrinsic).all():
        raise ValueError(f"{path}: invalid cam2-from-cam0 baseline")
    return K2, extrinsic


def read_kitti_poses(path, window):
    """Select literal zero-based pose rows [begin,end); a missing/blank row never shifts IDs."""
    begin, end = window
    if type(begin) is not int or type(end) is not int or begin < 0 or end <= begin:
        raise ValueError("Invalid half-open KITTI source window")
    rows = []
    with open(path) as f:
        for number, line in enumerate(f, 1):
            try:
                values = [float(v) for v in line.split()]
            except ValueError as exc:
                raise ValueError(f"{path}:{number}: malformed pose row") from exc
            if len(values) != 12:
                raise ValueError(f"{path}:{number}: expected exactly 12 pose values")
            row = np.eye(4)
            row[:3, :4] = np.asarray(values).reshape(3, 4)
            rows.append(row)
    if len(rows) < end:
        raise ValueError(f"{path}: missing original pose rows through {end - 1}")
    poses = _proper_poses(np.stack(rows), str(path))
    return poses[np.arange(begin, end)]


def _source_row(root, manifest, relative, common):
    """Bind consumed source files to their own immutable manifest rows, not a glob position."""
    row = manifest["files"].get(relative)
    path = root / relative
    if (not isinstance(row, dict) or path.is_symlink() or not path.is_file() or
            type(row.get("bytes")) is not int or row["bytes"] != path.stat().st_size or
            row.get("sha256") != common.file_sha256(path)):
        raise ValueError(f"Source file missing or differs from subset manifest: {relative}")
    return row


def _standard_contract(root, config_path):
    common, helper = _kitti_helpers()
    config = _read_json(config_path)
    if (config.get("windows") != KITTI_STANDARD_WINDOWS or config.get("audit_windows") != {"07": [0, 200]} or
            config.get("gt_pose_reference") != "cam0" or config.get("rgb_camera") != "cam2"):
        raise ValueError("Only the approved seven KITTI source windows/cameras are supported")
    manifest = helper.verify_subset(root, config)
    gate_path = root / "source_conventions.json"
    _source_row(root, manifest, "source_conventions.json", common)
    gate = _read_json(gate_path)
    if (gate.get("schema") != "cv.kitti_source_conventions.v1" or gate.get("confirmed") is not True or
            gate.get("gt_pose_reference") != "cam0" or gate.get("rgb_camera") != "cam2" or
            gate.get("pose_direction") != "camera_to_world" or gate.get("rectified_input") is not True or
            gate.get("config_sha256") != helper.config_digest(config) or
            gate.get("windows") != config["windows"] or gate.get("audit_windows") != config["audit_windows"]):
        raise ValueError("Source conventions are not confirmed and bound to this config/windows")
    documents = gate.get("documents")
    if not isinstance(documents, list) or not documents:
        raise ValueError("Source conventions require reviewed document evidence")
    for document in documents:
        relative = document.get("path") if isinstance(document, dict) else None
        if (not isinstance(relative, str) or not relative or Path(relative).is_absolute() or
                any(part in (".", "..") for part in relative.split("/"))):
            raise ValueError("Invalid source-convention document path")
        row = _source_row(root, manifest, relative, common)
        if document.get("sha256") != row["sha256"]:
            raise ValueError("Source-convention document digest mismatch")
    return config, manifest, gate


def _write_kitti_standard_sequence(root, seq, window, manifest, gate, config, *, output_root,
                                   expected_count=200):
    """Build and atomically publish one sequence. Geometry helpers also accept tiny test windows."""
    common, helper = _kitti_helpers()
    manifest_sha256 = common.file_sha256(root / "subset_manifest.json")
    if _read_json(root / "subset_manifest.json") != manifest:
        raise ValueError("Subset manifest changed before conversion")
    begin, end = window
    if end - begin != expected_count or expected_count <= 0:
        raise ValueError("Incorrect KITTI frame count")
    name = f"kitti_{seq}"
    destination = Path(output_root) / name
    if os.path.lexists(destination):
        raise FileExistsError(f"Refusing existing KITTI destination: {destination}")
    calib_relative = f"dataset/sequences/{seq}/calib.txt"
    pose_relative = f"poses/{seq}.txt"
    calib_row = _source_row(root, manifest, calib_relative, common)
    pose_row = _source_row(root, manifest, pose_relative, common)
    K, extrinsic = read_kitti_calibration(root / calib_relative)
    c2w0 = read_kitti_poses(root / pose_relative, window)
    c2w2 = _proper_poses(c2w0 @ np.linalg.inv(extrinsic), name)
    frames, records, size = [], [], None
    for local, original in enumerate(range(begin, end)):
        relative = f"dataset/sequences/{seq}/image_2/{original:06d}.png"
        row = _source_row(root, manifest, relative, common)
        path = root / relative
        image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if image is None or image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(f"Expected native uint8 RGB image: {relative}")
        this_size = (image.shape[1], image.shape[0])
        if size is not None and this_size != size:
            raise ValueError(f"Mixed native image sizes in sequence {seq}")
        size = this_size
        frames.append(str(path))
        records.append(dict(local_index=local, original_index=original, source_path=relative,
                            source_sha256=row["sha256"], pose_row_index=original,
                            pose_line_number=original + 1))
    if len(frames) != expected_count or len(c2w2) != expected_count:
        raise ValueError("KITTI image/pose count mismatch")
    with tempfile.TemporaryDirectory(prefix=f".kitti_{seq}_staging_", dir=output_root) as staging:
        write_scene(name, frames, K, size, c2w2, stride=10, output_root=staging)
        staged = Path(staging) / name
        meta_path = staged / "scene.json"
        meta = _read_json(meta_path)
        # cv2's success flag alone is insufficient: verify actual encoded outputs, no resampling.
        for local in range(expected_count):
            src = cv2.imread(frames[local], cv2.IMREAD_UNCHANGED)
            dst = cv2.imread(str(staged / "images" / f"{local:05d}.png"), cv2.IMREAD_UNCHANGED)
            if src is None or dst is None or not np.array_equal(src, dst):
                raise OSError(f"KITTI decoded pixels differ after image write: {local}")
            meta["frames"][local].update(records[local])
        sparse = meta["splits"]["sparse_train"]
        meta["splits"]["all_noninput"] = [i for i in range(expected_count) if i not in set(sparse)]
        meta["rectified_input"] = True
        meta["provenance"] = dict(
            schema="cv.kitti_standard_scene.v1", source_root=str(root), sequence=seq,
            source_window=list(window), window_semantics="half_open_original_indices",
            rgb_camera="cam2", gt_pose_reference="cam0", pose_direction="camera_to_world",
            config_sha256=helper.config_digest(config),
            subset_manifest_sha256=manifest_sha256,
            source_conventions_sha256=manifest["files"]["source_conventions.json"]["sha256"],
            source_documents=gate["documents"],
            calibration=dict(path=calib_relative, sha256=calib_row["sha256"]),
            raw_poses=dict(path=pose_relative, sha256=pose_row["sha256"]),
            conversion=dict(formula="c2w_cam2 = c2w_cam0 @ inverse(E_cam2_from_cam0)",
                            E_cam2_from_cam0=extrinsic.tolist(),
                            t_definition="solve(K2, P2[:, 3])", P0_reference_verified=True,
                            rebase=False, rectification_applied=False, resize=False, crop=False,
                            imu_or_velodyne_transform_applied=False),
            rectified_input=True, converted_gt_digest_format="sha256_canonical_json_c2w_list",
            converted_gt_sha256=common.json_sha256(c2w2.tolist()),
        )
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=1, allow_nan=False)
        # Refuse a source that changed during conversion; nothing has been published yet.
        if (helper.verify_subset(root, config) != manifest or
                common.file_sha256(root / "subset_manifest.json") != manifest_sha256):
            raise ValueError("Subset manifest changed during conversion")
        helper.atomic_directory(staged, destination)
    return destination


def import_kitti_standard(source_root, scenes, config_path, *, output_root=None):
    """Import explicitly requested, approved KITTI sequences; never dispatch legacy jobs here."""
    allowed = {f"kitti_{seq}" for seq in KITTI_STANDARD_WINDOWS}
    if not scenes or len(set(scenes)) != len(scenes) or any(scene not in allowed for scene in scenes):
        raise ValueError("Standard KITTI import requires explicit seven-only, unique scene requests (not 07)")
    root = Path(source_root).resolve(strict=True)
    output_root = Path(OUT if output_root is None else output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    # A directory lock creates no persistent lock file and serializes our own importer instances.
    lock = os.open(output_root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for scene in scenes:
            if os.path.lexists(output_root / scene):
                raise FileExistsError(f"Refusing existing KITTI destination: {output_root / scene}")
        config, manifest, gate = _standard_contract(root, config_path)
        return [_write_kitti_standard_sequence(root, scene.removeprefix("kitti_"),
                                               config["windows"][scene.removeprefix("kitti_")],
                                               manifest, gate, config, output_root=output_root)
                for scene in scenes]
    finally:
        os.close(lock)


def normalized_scene(name, subdir, img_dir, root=RAW):
    d = os.path.join(root, subdir)
    frames = sorted(glob.glob(os.path.join(d, img_dir, "*.png")))
    c2ws = load_quat_cameras(d, len(frames))
    with open(os.path.join(d, "intrinsics.json")) as f:
        k = json.load(f)
    h, w = cv2.imread(frames[0]).shape[:2]
    K = np.array([[k["fx"] * w, 0, k["cx"] * w], [0, k["fy"] * h, k["cy"] * h], [0, 0, 1.0]])
    write_scene(name, frames, K, (w, h), c2ws, stride=30)


def colmap_scene(name, d, img_sub, stride=8, max_width=1600):
    """Scenes released as undistorted images + a COLMAP model built from all of them (Mip-NeRF 360
    360_v2.zip; Tanks and Temples from 3DGS's tandt_db.zip). That model's poses serve as GT.
    Frames in file-name (capture) order; test = every 8th image from the first, as in 3DGS's
    evaluation; widths above 1600 px are downscaled as 3DGS does by default."""
    import pycolmap
    rec = pycolmap.Reconstruction(os.path.join(d, "sparse", "0"))
    ims = sorted(rec.images.values(), key=lambda im: im.name)
    cams = {im.camera_id for im in ims}
    assert len(cams) == 1, f"{name}: {len(cams)} cameras"
    cam = rec.cameras[cams.pop()]
    p = cam.params
    fx, fy, cx, cy = {"SIMPLE_PINHOLE": (p[0], p[0], p[1], p[2]), "PINHOLE": tuple(p[:4])}[cam.model.name]
    frames = [os.path.join(d, img_sub, im.name) for im in ims]
    h, w = cv2.imread(frames[0]).shape[:2]
    sx, sy = w / cam.width, h / cam.height  # the model is at full resolution, img_sub may be downsampled
    K = np.array([[fx * sx, 0, cx * sx], [0, fy * sy, cy * sy], [0, 0, 1.0]])
    c2ws = []
    for im in ims:
        w2c = np.eye(4)
        w2c[:3, :4] = im.cam_from_world.matrix()
        c2ws.append(np.linalg.inv(w2c))
    resize = (max_width, round(h * max_width / w)) if max_width and w > max_width else None
    write_scene(name, frames, K, (w, h), np.stack(c2ws), stride=stride, resize=resize, test_offset=0)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", nargs="*")
    ap.add_argument("--kitti-standard-root", help="Verified, promoted standard odometry subset root")
    ap.add_argument("--kitti-windows", help="Approved KITTI config JSON (required for standard import)")
    ap.add_argument("--output-root", help="Standard KITTI output root only (default: data/scenes)")
    args = ap.parse_args(argv)
    if args.kitti_standard_root is not None:
        if args.kitti_windows is None or not args.scenes:
            ap.error("--kitti-standard-root requires --kitti-windows and explicit --scenes")
        import_kitti_standard(args.kitti_standard_root, args.scenes, args.kitti_windows,
                              output_root=args.output_root)
        return
    if args.kitti_windows is not None or args.output_root is not None:
        ap.error("--kitti-windows/--output-root require --kitti-standard-root")
    if args.scenes is None:
        args.scenes = ["waymo_405841", "dl3dv_2", "re10k_1"]
    jobs = {
        "waymo_405841": waymo,
        "dl3dv_2": lambda: normalized_scene("dl3dv_2", "DL3DV-2", "rgb"),
        "re10k_1": lambda: normalized_scene("re10k_1", "Re10k-1", "images"),
        "dl3dv_1": lambda: normalized_scene("dl3dv_1", "dl3dv/1/1", "rgb", EXTRA),
        "dl3dv_3": lambda: normalized_scene("dl3dv_3", "dl3dv/3/3", "rgb", EXTRA),
        "kitti_07": kitti,
        **{f"waymo_{s}": (lambda s=s: waymo(s)) for s in WAYMO_EXTRA},
        # Tanks and Temples (3DGS's tandt_db.zip) and Mip-NeRF 360 (360_v2.zip; 3DGS uses images_4
        # outdoors, images_2 indoors), 1/8 sparsity
        **{f"tnt_{s}": (lambda s=s: colmap_scene(f"tnt_{s}", os.path.join(EXTRA, "tandt", s), "images"))
           for s in ["truck", "train"]},
        **{f"m360_{s}": (lambda s=s, sub=sub: colmap_scene(f"m360_{s}", os.path.join(EXTRA, "m360", s), sub))
           for s, sub in [("garden", "images_4"), ("bicycle", "images_4"), ("room", "images_2"),
                          ("counter", "images_2")]},
    }
    for s in args.scenes:
        jobs[s]()


if __name__ == "__main__":
    main()
