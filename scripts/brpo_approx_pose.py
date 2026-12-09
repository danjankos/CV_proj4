"""BRPO-style two-round reconstruction and a paired frozen-map pose evaluation."""
import argparse
from functools import partial
import os
from pathlib import Path
import shutil
import sys
import time

from eval_omega_estimated_poses import launch, read, sha, write


REPO = Path(__file__).resolve().parents[1]
EXPERIMENTS = REPO / "outputs/experiments"
TEACHER = EXPERIMENTS / "teacher_gain_20261114"
RUNTIME = TEACHER / "artifixer_dense25_r6_s0_dd_r1"
DL3DV = EXPERIMENTS / "brpo_dense25_20261116_r1/dl3dv_dd"
ANCHOR = EXPERIMENTS / "omega_pose_eval_kitti07_20261118_r4"
NATIVE_HASH = "8f76a56e8a181645761884ffa0cbea54564c60a7e716d0df6670db5bf2f26635"
EVAL_HASH = "e146b953ace03d9c7ee121761385602bdb9f4a8287bc6064bea3ca3c0d76a7dd"
SCENES = {"kitti_07_cam2": ("kitti", 1), "waymo_106762": ("waymo", 1), "dl3dv_1": ("dl3dv", 2)}


def asset(path, expected=None):
    path = Path(path).resolve()
    digest = sha(path)
    if expected is not None and digest != expected:
        raise ValueError(f"Hash mismatch for {path}")
    return {"path": str(path), "sha256": digest}


def verify(record):
    return Path(asset(record["path"], record["sha256"])["path"])


def prepare(root, scene):
    family, attempt = SCENES[scene]
    sources = root / "sources"
    driving = family != "dl3dv"
    stage = REPO if driving else DL3DV
    protocol = ANCHOR / "sources/protocol.json" if driving else DL3DV / "protocol.json"
    split = read(protocol)["scenes"][scene]
    ledger = sources / "ledger.json" if driving else DL3DV / "ledger.json"
    r0_name = f"{scene}_a{attempt}.pt"
    producer, = (r for r in read(ledger) if r["id"] == f"r0_{scene}_a{attempt}" and r["status"] == "complete")
    r0 = asset((sources if driving else DL3DV / "states") / r0_name,
               producer["products"][f"states/{r0_name}"]["sha256"])
    priors = sources / f"{scene}_priors.npz" if driving else (
        DL3DV / f"outputs/part2/{scene}/adagsA_brpo20_p2_s0_a1/priors.npz")
    reconstruction = sources / f"{scene}_recon.json" if driving else priors.with_name("recon.json")
    directory = stage / "data/scenes" / scene
    rows = split["frame_records"]
    inputs = split["input_ids"]
    frames = split["eval_ids"]
    if sorted(inputs + frames) != list(range(len(rows))):
        raise ValueError("Invalid sparse input and held-out partition")
    images = [dict(id=r["id"], file=r["file"], **asset(directory / "images" / r["file"], r["image_sha256"]))
              for r in rows]
    if [r["id"] for r in images] != list(range(len(images))):
        raise ValueError("Protocol frames are out of order")
    adapter_root = TEACHER / "module_train_dd_r2"
    adapter_path = adapter_root / f"models/{family}/stage12/a1/model.pt"
    adapter_receipt = asset(adapter_path.with_name("receipt.json"))
    adapter = asset(adapter_path, read(Path(adapter_receipt["path"]))["checkpoint_sha256"])
    archived_manifest = read(RUNTIME / "source_manifest.json")
    difix_assets = [asset(path, digest) for path, digest in archived_manifest["dependencies"].items()
                    if "/checkpoints/difix_ref/" in path or "/third_party/Difix3D/src/" in path]
    if not difix_assets:
        raise ValueError("Missing Difix runtime identity")
    anchor_dir = ANCHOR / "sources/dense25"
    reference = read(anchor_dir / "prior_eval.json")
    anchor_model = asset(anchor_dir / "round6.ply", reference["identity"]["ply_sha256"])
    all_anchor = read(ANCHOR / "design.json")["images"]
    anchor_ids = reference["frames"][::44]
    out = root / scene
    out.mkdir()
    shutil.copyfile(__file__, out / "worker.py")
    shutil.copyfile(REPO / "scripts/teacher_modules.py", out / "teacher_modules.py")
    shutil.copyfile(REPO / "scripts/eval_omega_estimated_poses.py", out / "eval_omega_estimated_poses.py")
    write(out / "heldout.json", dict(scene=scene, images=images, frames=frames,
                                     metadata=asset(directory / "scene.json", split["source_metadata_sha256"])))
    write(out / "design.json", dict(
        repo=str(REPO), scene=scene, family=family, worker=asset(out / "worker.py"),
        adapter_code=asset(out / "teacher_modules.py"), runtime=str(RUNTIME.resolve()),
        launch_code=asset(out / "eval_omega_estimated_poses.py"),
        native_search=str(REPO / "build/dgr_znear/src"), native_hash=NATIVE_HASH,
        scripts={name: asset(RUNTIME / "scripts" / name) for name in
                 ("common.py", "gs_eval.py", "gs_trainer.py", "part3_loop.py", "study_hooks.py")},
        protocol=asset(protocol), ledger=asset(ledger), r0=r0, priors=asset(priors),
        reconstruction=asset(reconstruction),
        adapter=adapter, adapter_receipt=adapter_receipt, difix_assets=difix_assets,
        adapter_trainer=asset(adapter_root / "scripts/teacher_module_train.py"),
        inputs=[images[i] for i in inputs], width=split["width"], height=split["height"],
        seed=0, fractions=[[0.5], [0.25, 0.5, 0.75]], iterations=3000, real_ratio=0.5,
        depth_weight=0.1, pose_lr=1e-5, max_dropout=0.2, confidence_threshold=0.1,
        tto_iters=300, heldout=asset(out / "heldout.json"),
        anchor=dict(model=anchor_model, record=asset(anchor_dir / "prior_eval.json"),
                    images={str(i): all_anchor[i] for i in anchor_ids})))


def runtime(out, design):
    import torch

    os.environ["CV_STUDY_ROOT"] = design["runtime"]
    os.environ["CV_STUDY_ARM"] = "loop_legacy"
    sys.path[:0] = [design["native_search"], str(Path(design["runtime"]) / "scripts")]
    from diff_gaussian_rasterization import _C
    native = asset(_C.__file__, design["native_hash"])
    for record in design["scripts"].values():
        verify(record)
    import gs_eval
    if sha(gs_eval.__file__) != EVAL_HASH:
        raise ValueError("Unexpected evaluator")
    write(out / "runtime.json", dict(native=native, evaluator=asset(gs_eval.__file__),
                                      python=sys.executable, torch=str(torch.__version__),
                                      cuda=torch.version.cuda, gpu=torch.cuda.get_device_name()))
    return gs_eval


def parity(out, gs_eval, anchor):
    import numpy as np
    prior = read(verify(anchor["record"]))
    g = gs_eval.load_gaussians(str(verify(anchor["model"])))
    settings = prior["evaluator"]["settings"]
    ids = sorted(map(int, anchor["images"]))
    names = [None] * (max(ids) + 1)
    for i in ids:
        p = verify(anchor["images"][str(i)])
        names[i] = p.name
    meta = dict(name="kitti_07_cam2", K=prior["identity"]["K"],
                width=settings["width"], height=settings["height"], names=names, image_dir=str(p.parent))
    gt = {i: np.asarray(settings["initial_c2w"][str(i)]) for i in ids}
    scores = gs_eval.evaluate(g, meta, gt, tto_iters=0, scale=settings["scale"],
                              white_bg=settings["white_bg"], dual_lpips=True)
    reference = {r["frame"]: r for r in prior["per_view"]}
    deltas = {key: max(abs(r[key] - reference[r["frame"]][key]) for r in scores["per_view"])
              for key in scores["mean"] if key.endswith("_noTTO")}
    if max(deltas.values()) > 1e-4:
        raise ValueError(f"Frozen KITTI raster parity failed: {deltas}")
    write(out / "parity.json", dict(frames=ids, max_abs_deltas=deltas, native_sha256=NATIVE_HASH))


def gaussian_drop_factors(g, views):
    """Approximate the paper's depth clusters and entropy-aware density score."""
    import numpy as np
    import torch
    from scipy.spatial import cKDTree

    xyz = g.get_xyz.detach().cpu().numpy()
    cameras = np.stack([view.c2w for view in views])
    _, nearest = cKDTree(cameras[:, :3, 3]).query(xyz)
    displacement = xyz - cameras[nearest, :3, 3]
    depth = np.abs(np.einsum("ij,ij->i", displacement, cameras[nearest, :3, 2]))
    clusters = np.searchsorted(np.quantile(depth, [1 / 3, 2 / 3]), depth)
    distance, _ = cKDTree(xyz).query(xyz, k=8)
    density = -np.log(distance[:, -1].clip(1e-8))
    lo, hi = np.quantile(density, [0.05, 0.95])
    density = ((density - lo) / max(hi - lo, 1e-8)).clip(0, 1)
    hist = np.histogram(density, bins=16, range=(0, 1))[0] / len(density)
    entropy = -np.sum(hist[hist > 0] * np.log(hist[hist > 0])) / np.log(16)
    depth_score = 1 - (depth / max(np.quantile(depth, 0.99), 1e-8)).clip(0, 1)
    density_score = density * (1 - 0.5 * entropy) + 0.5 * entropy
    factors = np.array([0.5, 0.75, 1.0])[clusters] * 0.5 * (depth_score + density_score)
    return torch.tensor(factors[:, None], dtype=torch.float32, device=g.get_xyz.device)


def reconstruct(out, design, gs_eval):
    import numpy as np
    from PIL import Image
    import torch
    import torch.nn.functional as F
    import gs_trainer as trainer
    from part3_loop import Difix, interp_pose, reproj_conf, restore, restore_round0
    from teacher_modules import ArtifactAdapter

    torch.manual_seed(design["seed"])
    state = torch.load(verify(design["r0"]), map_location="cpu", weights_only=True)
    if state["contract"]["priors"] != design["priors"]["sha256"]:
        raise ValueError("Wrong input-only depth priors for the shared R0")
    if state["contract"]["source"] != design["reconstruction"]["sha256"]:
        raise ValueError("Wrong reconstruction calibration for the shared R0")
    source = read(verify(design["reconstruction"]))
    ids = [r["id"] for r in design["inputs"]]
    if sorted(map(int, source["c2w"])) != ids:
        raise ValueError("Reconstruction calibration source has a different sparse partition")
    full_K = np.asarray(source["K"])
    shape = dict(name=design["scene"], width=design["width"], height=design["height"])
    r0_scale = gs_eval.eval_scale(shape)
    train_K = gs_eval.scaled_K(shape, r0_scale, full_K)
    W, H = (round(shape[key] * r0_scale) for key in ("width", "height"))
    g = gs_eval.GaussianModel(state["max_sh_degree"])
    g._xyz = torch.empty(0, 3, device="cuda")
    poses, extent = restore_round0(g, state, state["contract"], train_K, ids)
    del state
    with np.load(verify(design["priors"])) as priors:
        if list(priors["ids"]) != ids:
            raise ValueError("Depth priors must come exclusively from the sparse inputs")
        if priors["invdepth"].shape != (len(ids), H, W) or priors["weight"].shape != (len(ids), H, W):
            raise ValueError("Depth-prior dimensions do not match the snapshot camera calibration")
        depth = {i: (torch.from_numpy(inv).cuda(), torch.from_numpy(w).cuda())
                 for i, inv, w in zip(ids, priors["invdepth"], priors["weight"])}
    images = {}
    for r in design["inputs"]:
        with Image.open(verify(r)) as im:
            im = im.convert("RGB")
            if im.size != (W, H):
                im = im.resize((W, H))
            images[r["id"]] = torch.from_numpy(np.array(im)).cuda().permute(2, 0, 1).float() / 255
    ck = torch.load(verify(design["adapter"]), map_location="cpu", weights_only=True)
    receipt = read(verify(design["adapter_receipt"]))
    verify(design["adapter_trainer"])
    # The archived trainer predates the reference_mode field and directly uses
    # the two native reference RGBs. Later checkpoints declare the mode.
    for source in (ck, receipt):
        if (source["kind"], source["exclude_family"], source.get("reference_mode", "native")) != (
            "stage12", design["family"], "native"
        ):
            raise ValueError("Incompatible or overlapping adapter training fold")
    if not receipt["frozen_diffusion_unchanged"] or ck["data_sha256"] != receipt["data_sha256"]:
        raise ValueError("Inconsistent two-stage adapter receipt")
    adapter = ArtifactAdapter().cuda().eval().requires_grad_(False)
    adapter.load_state_dict(ck["state_dict"])
    for record in design["difix_assets"]:
        verify(record)
    difix = Difix()
    for module in (difix.pipe.unet, difix.pipe.vae, difix.pipe.text_encoder):
        module.eval().requires_grad_(False)

    class DepthDensityDrop(trainer.Dropped):
        def __init__(self, gaussians, p, factors):
            self.g = gaussians
            self.keep = (torch.rand_like(factors) >= p * factors).float()

    history = []
    for rnd, fractions in enumerate(design["fractions"], 1):
        started = time.monotonic()
        real = {i: trainer.View(f"real_{i:05d}", poses[i], train_K, W, H, images[i],
                                invdepth=depth[i][0], invdepth_w=depth[i][1]) for i in ids}
        pseudo = []
        supported = np.zeros(3, dtype=np.int64)
        with torch.no_grad():
            rendered = dict(zip(ids, trainer.render_views(g, [v.cam for v in real.values()])))
            for a, b in zip(ids, ids[1:]):
                neighbours = [(real[i], rendered[i]) for i in (a, b)]
                for frac in fractions:
                    pose = interp_pose(poses[a], poses[b], frac)
                    rr, = trainer.render_views(g, [gs_eval.Cam(pose, train_K, W, H)])
                    inputs = [rr["rgb"], images[a], images[b]]
                    # Inference at the adapter's 256px training patch size.
                    # Upsample only its predicted residual to preserve details.
                    small = [F.interpolate(x[None], (256, 256), mode="bilinear", align_corners=False)
                             for x in inputs]
                    delta = F.interpolate(adapter(*small) - small[0], (H, W), mode="bilinear", align_corners=False)[0]
                    conditioned = dict(rr, rgb=(rr["rgb"] + delta).clamp(0, 1))
                    target = restore(difix, conditioned, pose, train_K, neighbours, frac, bidir=True)
                    _, _, _, colours, visible = reproj_conf(target, rr["depth"], rr["alpha"], pose,
                                                              train_K, neighbours, colours=True)
                    levels = sum((ok & ((target - colour).abs().mean(0) < design["confidence_threshold"])).long()
                                 for ok, colour in zip(visible, colours))
                    supported += torch.bincount(levels.flatten(), minlength=3).cpu().numpy()
                    pseudo.append(trainer.View(f"pseudo_{a:05d}_{frac}", pose, train_K, W, H,
                                               target.cpu().pin_memory(), conf=(levels.float() * 0.5).cpu().pin_memory(),
                                               pseudo=True))
        del rendered, rr, neighbours
        print(f"Round {rnd}: {len(pseudo)} pseudo targets, mask counts {supported.tolist()}", flush=True)
        drop = trainer.Dropped
        trainer.Dropped = partial(DepthDensityDrop, factors=gaussian_drop_factors(g, list(real.values())))
        try:
            refined = trainer.train(g, list(real.values()) + pseudo, design["iterations"], extent,
                                    real_ratio=design["real_ratio"], seed=design["seed"] + rnd,
                                    densify=False, depth_weight=design["depth_weight"],
                                    dropout=design["max_dropout"], exposure=True, pose_lr=design["pose_lr"], log=print)
        finally:
            trainer.Dropped = drop
        poses = {i: refined[real[i].name] for i in ids}
        history.append(dict(round=rnd, pseudo_views=len(pseudo), mask_counts=supported.tolist(),
                            seconds=time.monotonic() - started))
        print(f"Round {rnd} complete after {history[-1]['seconds']:.1f} s", flush=True)
    g.save_ply(str(out / "G_final.ply"))
    return dict(map=asset(out / "G_final.ply"), active_sh_degree=g.active_sh_degree,
                input_poses={str(i): poses[i].tolist() for i in ids}, history=history, train_size=[W, H],
                train_K=train_K.tolist(), full_K=full_K.tolist())


def score(out, design, training, gs_eval):
    import numpy as np
    import torch

    torch.cuda.empty_cache()
    heldout = read(verify(design["heldout"]))
    labels = read(verify(heldout["metadata"]))
    for record in heldout["images"]:
        verify(record)
    meta = dict(name=labels["name"], K=labels["K"], width=labels["width"], height=labels["height"],
                c2w=[r["c2w"] for r in labels["frames"]], names=[r["file"] for r in heldout["images"]],
                image_dir=str(Path(heldout["images"][0]["path"]).parent),
                splits=dict(sparse_train=[r["id"] for r in design["inputs"]]))
    poses = {int(i): np.array(pose) for i, pose in training["input_poses"].items()}
    gt_in_map, alignment = gs_eval.test_poses_in_recon_frame(meta, poses, heldout["frames"])
    g = gs_eval.load_gaussians(str(verify(training["map"])))
    g.active_sh_degree = training["active_sh_degree"]
    scores = gs_eval.evaluate(g, meta, gt_in_map, tto_iters=design["tto_iters"], scale=1.0,
                              dual_lpips=True, verify_frozen=True, K=training["full_K"], record_dir=out / "frames",
                              identity=dict(design_sha256=sha(out / "design.json"), map=training["map"],
                                            native_sha256=design["native_hash"]))
    verify(training["map"])
    write(out / "scores.json", dict(complete=scores["complete"], scene=design["scene"], alignment=alignment,
                                    map=training["map"], freeze=scores["frozen"], frames=len(gt_in_map),
                                    metrics=scores["mean"], settings_sha256=scores["settings_sha256"]))


def worker(out):
    # launch() dispatches the sealed worker with its own directory as argument.
    design = read(out / "design.json")
    verify(design["worker"])
    verify(design["adapter_code"])
    verify(design["launch_code"])
    gs_eval = runtime(out, design)
    parity(out, gs_eval, design["anchor"])
    print("Frozen KITTI 07 raster parity passed", flush=True)
    training = reconstruct(out, design, gs_eval)
    write(out / "training_complete.json", training)
    print("Final map frozen; starting paired pose evaluation", flush=True)
    score(out, design, training, gs_eval)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "launch", "worker"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--scene", choices=SCENES)
    parser.add_argument("--gpu", type=int, nargs="+")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.root.resolve(), args.scene)
    elif args.action == "launch":
        launch(args.root.resolve() / args.scene, args.gpu)
    else:
        worker(args.root.resolve())


if __name__ == "__main__":
    main()
