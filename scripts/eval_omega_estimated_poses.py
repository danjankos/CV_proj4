"""Re-evaluate the frozen KITTI 07 Difix and Dense25 models with Omega test poses."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


REPO = Path(__file__).resolve().parents[1]
SCENE = "kitti_07_cam2"
RUN = Path("/media/PM4500/CV/outputs/bench/brpo_dense25_20261116_r1")
LEASES = REPO / "outputs/gpu_leases"
ARMS = ("difix", "dense25")
OMEGA = REPO / "checkpoints/VGGT-Omega/vggt_omega_1b_512.pt"


def read(path):
    return json.loads(path.read_text())


def write(path, record):
    pending = path.with_suffix(path.suffix + ".partial")
    pending.write_text(json.dumps(record, allow_nan=False, indent=2) + "\n")
    pending.replace(path)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def pull(path, destination, expected):
    subprocess.run(["rsync", "-a", "DiamondHill:" + str(path), str(destination)], check=True)
    if expected is not None and sha(destination) != expected:
        raise ValueError(f"Digest mismatch: {path}")


def prepare(root, reuse_poses_from=None):
    root.mkdir()
    stage = root / "sources"
    stage.mkdir()
    final = REPO / "results/brpo_dense25_full_20261117_r1.json"
    reference = read(final)
    assert reference["complete"]
    sources = [x for x in reference["sources"] if f"/{SCENE}/" in x["path"]]
    roots = {}
    protocol_path = stage / "protocol.json"
    pull(RUN / "eval_standard/protocol.json", protocol_path, reference["scope"]["protocols"]["driving"])
    entry = read(protocol_path)["scenes"][SCENE]
    source_dir = REPO / "data/scenes" / SCENE
    assert sha(source_dir / "scene.json") == entry["source_metadata_sha256"]
    for source in sources:
        arm = "dense25" if "artifixer_dense25_blend25" in source["path"] else "difix"
        target = stage / arm
        target.mkdir()
        pull(source["path"], target / "prior_eval.json", source["sha256"])
        prior = read(target / "prior_eval.json")
        identity = prior["identity"]
        assert prior["complete"] and prior["frames"] == entry["eval_ids"]
        assert identity["results_sha256"] == source["source_results_sha256"]
        hashes = {}
        for key, name in {"ply": "round6.ply", "recon": "recon.json", "results": "results.json"}.items():
            hashes[name] = identity[key + "_sha256"]
            pull(prior["source_paths"][key], target / name, hashes[name])
        roots[arm] = dict(K=identity["K"], hashes=hashes, previous_eval_sha256=source["sha256"])
    assert set(roots) == set(ARMS)
    root0 = [next(x["c2w"] for x in read(stage / a / "results.json")["history"]
                  if x["round"] == "round0") for a in ARMS]
    assert root0[0] == root0[1] and sorted(map(int, root0[0])) == entry["input_ids"]
    assert roots["difix"]["K"] == roots["dense25"]["K"]
    frame_rows = sorted(entry["frame_records"], key=lambda row: row["id"])
    images = []
    for idx, row in enumerate(frame_rows):
        assert row["id"] == idx
        # The protocol binds the bytes fed to both pose estimation and scoring.
        image = source_dir / "images" / row["file"]
        assert sha(image) == row["image_sha256"], str(image)
        images.append(dict(id=idx, path=str(image), sha256=row["image_sha256"]))
    worker_source = root / "worker.py"
    worker_source.write_bytes(Path(__file__).read_bytes())
    native = REPO / "build/dgr_znear/src"
    raster, = (native / "diff_gaussian_rasterization").glob("_C*.so")
    design = dict(scene=SCENE, images=images, W=entry["width"], H=entry["height"],
                  input_ids=entry["input_ids"], eval_ids=entry["eval_ids"], model_sources=roots,
                  source_protocol_sha256=sha(protocol_path), source_final_scores_sha256=sha(final),
                  worker_sha256=sha(worker_source), repo=str(REPO),
                  joint_pose_inference=True, pose_network="VGGT-Omega-1B-512",
                  omega_weights_sha256=sha(OMEGA),
                  alignment="one orientation-based Sim(3) to matched shared Round 0 cameras, input IDs only",
                  reconstruction_weights_fixed=True, render_intrinsics="shared reconstruction K",
                  render_ground_truth_pose_used=False, tto_iters=0, dual_lpips=True, scale=1.0,
                  native_search=str(native), rasterizer_sha256=sha(raster),
                  evaluator_adapter_sha256=sha(REPO / "scripts/gs_eval.py"),
                  rasterizer_contract="original benchmark near-cull=0.01 scene units")
    if reuse_poses_from is not None:
        previous = read(reuse_poses_from / "design.json")
        for k in ("images", "omega_weights_sha256", "pose_network", "joint_pose_inference"):
            assert previous[k] == design[k]
        poses_path = reuse_poses_from / "omega_poses.json"
        digest = sha(poses_path)
        assert read(reuse_poses_from / "final_scores.json")["pose_sha256"] == digest
        (root / "omega_poses.json").write_bytes(poses_path.read_bytes())
        design["reused_omega_poses_sha256"] = digest
    write(root / "design.json", design)
    return design


def collect_poses(design):
    import numpy as np
    import torch
    from part1_vggt import load_omega, omega_preprocess

    model = load_omega().cuda()
    model.aggregator.frame_chunk = 16
    model.aggregator.cached_layer_indices = {model.aggregator.depth - 1}
    from vggt_omega.utils.load_fn import _load_rgb_image
    from vggt_omega.utils.pose_enc import encoding_to_camera

    images, _ = omega_preprocess([_load_rgb_image(x["path"]) for x in design["images"]])
    h, w = images.shape[-2:]
    x = images.unsqueeze(0).cuda()
    print("Pose input batch", tuple(x.shape), flush=True)
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    with torch.inference_mode():
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            tokens, patch_start = model.aggregator(x)
        # The official CameraHead consumes only camera/register tokens from the last layer.
        camera = model.camera_head([tokens[-1][:, :, :patch_start].contiguous().cuda()], patch_start)
        w2c, intrinsics = encoding_to_camera(camera.float(), (h, w))
    torch.cuda.synchronize()
    extr = w2c[0].cpu().numpy().astype(np.float64)
    n = len(design["images"])
    assert extr.shape == (n, 3, 4)
    homogeneous = np.repeat(np.eye(4, dtype=np.float64)[None], n, axis=0)
    homogeneous[:, :3] = extr
    poses = np.linalg.inv(homogeneous)
    assert np.isfinite(poses).all() and np.allclose(np.linalg.det(poses[:, :3, :3]), 1, atol=1e-5)
    out = dict(frames=list(range(n)), c2w=poses.tolist(), requested_raster=[h, w],
               seconds=time.monotonic() - start, dtype="bf16 aggregator; float32 camera head",
               peak_memory_bytes=torch.cuda.max_memory_allocated())
    del model, images, x, tokens, camera, w2c, intrinsics
    torch.cuda.empty_cache()
    return out


def evaluate(root, design):
    import numpy as np
    import torch
    from common import align_pose_sim3
    import gs_eval
    from diff_gaussian_rasterization import _C as raster_ext

    assert sha(raster_ext.__file__) == design["rasterizer_sha256"], raster_ext.__file__

    omega = read(root / "omega_poses.json")
    ids = design["input_ids"]
    base = read(root / "sources/difix/results.json")
    r0 = next(row["c2w"] for row in base["history"] if row["round"] == "round0")
    poses = np.asarray(omega["c2w"], dtype=np.float64)
    anchor = np.stack([r0[str(i)] for i in ids])
    scale, rotation, translation = align_pose_sim3(poses[ids], anchor)
    assert np.isfinite(scale) and scale > 0
    c2w = poses.copy()
    c2w[:, :3, :3] = rotation @ poses[:, :3, :3]
    c2w[:, :3, 3] = scale * (poses[:, :3, 3] @ rotation.T) + translation
    resid = c2w[ids, :3, 3] - anchor[:, :3, 3]
    rmse = float(np.sqrt(np.mean(np.sum(resid ** 2, axis=1))))
    span = float(np.linalg.norm(anchor[:, :3, 3] - anchor[:, :3, 3].mean(0), axis=1).max())
    frames = design["eval_ids"]
    mapped = {i: c2w[i] for i in frames}
    K = design["model_sources"]["difix"]["K"]
    images = [Path(x["path"]) for x in design["images"]]
    assert len({p.parent for p in images}) == 1
    meta = dict(name=design["scene"], width=design["W"], height=design["H"], K=K,
                names=[p.name for p in images], image_dir=str(images[0].parent))
    alignment = dict(input_ids=ids, scale=scale, rotation=rotation.tolist(),
                     translation=translation.tolist(), input_camera_rmse=rmse,
                     input_camera_rmse_fraction_of_radius=rmse / span,
                     anchor="shared Round 0 reconstruction poses", ground_truth_used=False)
    write(root / "alignment.json", alignment)
    print("Pose alignment, normalized input residual", rmse / span, flush=True)
    scores = {}
    for name in ARMS:
        model = root / "sources" / name / "round6.ply"
        frozen_hash = sha(model)
        g = gs_eval.load_gaussians(str(model))
        out = gs_eval.evaluate(
            g, meta, mapped, tto_iters=0, K=K, scale=1.0, dual_lpips=True, verify_frozen=True,
            record_dir=root / name / "per_view",
            identity=dict(arm=name, scene=design["scene"], ply_sha256=frozen_hash,
                          omega_poses_sha256=sha(root / "omega_poses.json"),
                          alignment_sha256=sha(root / "alignment.json"),
                          protocol_sha256=sha(root / "design.json"), ground_truth_pose_used=False,
                          rasterizer_sha256=sha(raster_ext.__file__)),
        )
        assert out["complete"] and out["settings"]["tto_iters"] == 0
        assert out["settings"]["initial_c2w"] == {str(i): mapped[i].tolist() for i in frames}
        assert out["frozen"]["values_unchanged"] and out["frozen"]["versions_and_gradients_unchanged"]
        assert sha(model) == frozen_hash
        write(root / name / "aggregate.json", out)
        scores[name] = {k: v for k, v in out["mean"].items() if not k.endswith("_noTTO")}
        for k, v in scores[name].items():
            assert out["mean"][k + "_noTTO"] == v
        print(name, scores[name], flush=True)
        del g
        torch.cuda.empty_cache()
    write(root / "final_scores.json",
          dict(complete=True, scene=SCENE, tto_iters=0, eval_frames=len(frames),
               arm_scores=scores, delta_dense25_minus_difix={
                   k: scores["dense25"][k] - scores["difix"][k] for k in scores["difix"]
               }, alignment=alignment, pose_sha256=sha(root / "omega_poses.json"),
               design_sha256=sha(root / "design.json"), used_s3po_model=False,
               rasterizer_sha256=sha(raster_ext.__file__), rasterizer_path=raster_ext.__file__))


def worker(root):
    design = read(root / "design.json")
    repo = Path(design["repo"])
    sys.path[:0] = [str(repo / "scripts"), design["native_search"]]
    assert sha(repo / "scripts/gs_eval.py") == design["evaluator_adapter_sha256"]
    assert sha(Path(__file__)) == design["worker_sha256"]
    assert sha(repo / "checkpoints/VGGT-Omega/vggt_omega_1b_512.pt") == design["omega_weights_sha256"]
    for row in design["images"]:
        assert sha(row["path"]) == row["sha256"]
    for arm, record in design["model_sources"].items():
        for name, digest in record["hashes"].items():
            assert sha(root / "sources" / arm / name) == digest
    if not (root / "omega_poses.json").exists():
        write(root / "omega_poses.json", collect_poses(design))
    elif "reused_omega_poses_sha256" in design:
        assert sha(root / "omega_poses.json") == design["reused_omega_poses_sha256"]
    evaluate(root, design)


def launch(root, candidates):
    design = read(root / "design.json")
    gpus = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid,memory.used,utilization.gpu",
         "--format=csv,noheader,nounits"], text=True).splitlines()
    for line in gpus:
        idx, uuid, mem, util = [x.strip() for x in line.split(",")]
        if int(idx) not in candidates or int(mem) > 128 or int(util) != 0:
            continue
        lease = (LEASES / f"{uuid}.lock").open("a")
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            lease.close()
            continue
        break
    else:
        raise RuntimeError("No idle candidate GPU")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid, HF_HUB_OFFLINE="1",
               TORCH_HOME=str(Path(design["repo"]) / "checkpoints/torch"),
               PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1",
               OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4")
    cmd = [sys.executable, "-B", str(root / "worker.py"), "worker", str(root)]
    with lease, (root / "run.log").open("x") as log:
        proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True)
        ticks = int(Path(f"/proc/{proc.pid}/stat").read_text().rsplit(")", 1)[1].split()[19])
        write(root / "startup.json", dict(pid=proc.pid, start_ticks=ticks,
                                         uid=os.getuid(), gpu=int(idx), uuid=uuid, argv=cmd))
        try:
            rc = proc.wait(timeout=3600)
        except subprocess.TimeoutExpired:
            proc.terminate()
            rc = proc.wait(timeout=30)
        write(root / "exit.json", dict(returncode=rc))
        if rc:
            raise SystemExit(rc)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("prepare", "launch", "worker"))
    p.add_argument("root", type=Path)
    p.add_argument("--gpu", type=int, nargs="+", default=[0, 1, 2, 3, 4, 5, 6])
    p.add_argument("--reuse-poses-from", type=Path)
    args = p.parse_args()
    root = args.root.resolve()
    if args.action == "prepare":
        prepare(root, args.reuse_poses_from)
    elif args.action == "launch":
        launch(root, args.gpu)
    else:
        worker(root)


if __name__ == "__main__":
    main()
