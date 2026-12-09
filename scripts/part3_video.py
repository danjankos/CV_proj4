import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import signal
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from video_contract import (PROVENANCE, clip_times, letterbox, load_clip, sha256,
                            target_fractions, unletterbox, validate_manifest)


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def gpu_runtime():
    sys.path.insert(0, str(ROOT / "build/dgr_znear/src"))
    import torch
    from common import load_scene
    from gs_eval import (GaussianModel, eval_scale, evaluate, load_gaussians, load_gt_image,
                         scaled_K, test_poses_in_recon_frame)
    from gs_trainer import GRAD_KEYS, View, camera_extent, render_views, train
    from part3_loop import Cam, Difix, interp_pose, reproj_conf, restore, to_pil
    return SimpleNamespace(**locals())


def capture_rng(torch):
    nr = np.random.get_state()
    return dict(python=random.getstate(), numpy=[nr[0], nr[1].tolist(), *nr[2:]],
                torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state())


def restore_rng(torch, state):
    random.setstate(state["python"])
    nr = state["numpy"]
    np.random.set_state((nr[0], np.asarray(nr[1], dtype=np.uint32), *nr[2:]))
    torch.set_rng_state(state["torch"].cpu())
    torch.cuda.set_rng_state(state["cuda"].cpu())


def save_state(rt, ctx, path, round_number, arm, config_hash):
    torch = rt.torch
    if any(getattr(ctx.g, k).grad is not None for k in rt.GRAD_KEYS):
        raise ValueError("Training snapshot contains stale Gaussian gradients")
    state = dict(schema="routeB.state.v1", scene=ctx.scene, arm=arm, round=round_number,
                 config_hash=config_hash, source_hash=ctx.source_hash, source_ply_hash=ctx.source_ply_hash,
                 gaussians={k: getattr(ctx.g, k).detach().cpu() for k in rt.GRAD_KEYS},
                 active_sh_degree=ctx.g.active_sh_degree, max_sh_degree=ctx.g.max_sh_degree,
                 poses={str(i): p.tolist() for i, p in ctx.poses.items()}, K=ctx.K.tolist(),
                 source_K=ctx.rec.get("K"), extent=ctx.extent, training_input_hash=ctx.training_input_hash,
                 rng=capture_rng(torch))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp.pt")
    torch.save(state, temp)
    temp.replace(path)
    atomic_json(path.parent / "done.json", dict(state=str(path), sha256=sha256(path),
                                               scene=ctx.scene, arm=arm, round=round_number))


def load_context(rt, scene, config, state_path=None, evaluation=False):
    torch = rt.torch
    meta = rt.load_scene(scene)
    if not evaluation:
        meta.pop("c2w")
        meta.pop("frames")
    source = ROOT / "outputs/part2" / scene / config["source"] / "recon.json"
    rec = json.loads(source.read_text())
    poses = {int(k): np.asarray(v) for k, v in rec["c2w"].items()}
    ids = sorted(meta["splits"]["sparse_train"])
    if not set(ids) <= poses.keys():
        raise ValueError("Source is missing sparse training cameras")
    poses = {i: poses[i] for i in ids}
    scale = rt.eval_scale(meta)
    K = rt.scaled_K(meta, scale, rec.get("K"))
    W, H = round(meta["width"] * scale), round(meta["height"] * scale)
    source_ply = ROOT / rec["ply"]
    source_hash, source_ply_hash = sha256(source), sha256(source_ply)
    inputs = dict(images={str(i): sha256(Path(meta["image_dir"]) / meta["names"][i]) for i in ids},
                  priors=sha256(source.parent / "priors.npz"))
    training_input_hash = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
    state = None
    if state_path:
        state = torch.load(state_path, map_location="cpu", weights_only=True)
        if (state["schema"] != "routeB.state.v1" or state["scene"] != scene or
                state["config_hash"] != config["config_hash"] or state["source_hash"] != source_hash or
                state["source_ply_hash"] != source_ply_hash or state["training_input_hash"] != training_input_hash):
            raise ValueError("Snapshot/config/source identity mismatch")
        poses = {int(k): np.asarray(v) for k, v in state["poses"].items()}
        if sorted(poses) != ids or not np.array_equal(K, np.asarray(state["K"])):
            raise ValueError("Snapshot camera IDs/intrinsics mismatch")
        g = rt.GaussianModel(state["max_sh_degree"])
        for k in rt.GRAD_KEYS:
            setattr(g, k, torch.nn.Parameter(state["gaussians"][k].cuda().requires_grad_(True)))
        g.active_sh_degree = state["active_sh_degree"]
    else:
        g = rt.load_gaussians(str(source_ply))
    prior = {}
    if config["training"]["depth_weight"]:
        with np.load(source.parent / "priors.npz", allow_pickle=False) as data:
            prior = {int(i): (torch.from_numpy(d.copy()).cuda(), torch.from_numpy(w.copy()).cuda())
                     for i, d, w in zip(data["ids"], data["invdepth"], data["weight"])}
    real = {}
    for i in ids:
        d, w = prior.get(i, (None, None))
        real[i] = rt.View(f"real_{i:05d}", poses[i], K, W, H, rt.load_gt_image(meta, i, scale),
                          invdepth=d, invdepth_w=w)
    extent = state["extent"] if state else rt.camera_extent(list(real.values()))
    return SimpleNamespace(scene=scene, meta=meta, rec=rec, ids=ids, poses=poses, real=real,
                           K=K, W=W, H=H, g=g, extent=extent, state=state,
                           source_hash=source_hash, source_ply_hash=source_ply_hash,
                           training_input_hash=training_input_hash)


def run_fit(rt, ctx, config, views, round_number, iterations=None):
    tr = config["training"]
    if tr["lr_sched"] != "restart" or tr["adam_warm"] != "none" or not tr["no_densify"]:
        raise ValueError("Unsupported cross-process training state")
    refined = rt.train(ctx.g, views, iterations or config["iters"], ctx.extent,
                       seed=config["seed"] + round_number, log=lambda s: print(s, flush=True),
                       depth_weight=tr["depth_weight"], dropout=tr["dropout"],
                       exposure=tr["exposure"], pose_lr=tr["pose_lr"], densify=False)
    if refined is not None:
        ctx.poses = {i: refined[ctx.real[i].name] for i in ctx.ids}
        for i, old in list(ctx.real.items()):
            ctx.real[i] = rt.View(old.name, ctx.poses[i], ctx.K, ctx.W, ctx.H, old.image,
                                  invdepth=old.invdepth, invdepth_w=old.invdepth_w)


def input_state(run, scene, arm, round_number):
    if round_number == 1:
        return run / scene / "shared/round0/state.pt"
    return run / scene / arm / f"round{round_number - 1}/fit/state.pt"


def stage_dir(run, scene, arm, round_number, stage):
    return run / scene / arm / f"round{round_number}" / stage


def export_clips(rt, ctx, args, config, destination):
    times, targets = clip_times(args.round)
    clips, geometry = [], []
    for a, b in zip(ctx.ids[:-1], ctx.ids[1:]):
        if args.first_gap and clips:
            break
        started = time.monotonic()
        values = {"rgb": [], "depth": [], "alpha": []}
        for t in times:
            cam = rt.Cam(rt.interp_pose(ctx.poses[a], ctx.poses[b], t), ctx.K, ctx.W, ctx.H)
            rr = rt.render_views(ctx.g, [cam])[0]
            for k in values:
                array = rr[k].detach().cpu().numpy()
                if k != "rgb":
                    array = array[None]
                if k == "alpha":
                    array = array.clip(0, 1)
                boxed, box = letterbox(array, args.model_size, nearest=(k != "rgb"))
                values[k].append(boxed)
        data = {k: np.stack(v).astype(np.float32) for k, v in values.items()}
        data.update(ref_rgb=letterbox(ctx.real[a].image.detach().cpu().numpy(), args.model_size)[0][None],
                    content_box=np.asarray(box), original_size=np.array([ctx.W, ctx.H]))
        path = destination / f"{a:05d}_{b:05d}.npz"
        np.savez_compressed(path, **data)
        clips.append(dict(path=str(path), sha256=sha256(path), a=a, b=b, t=times,
                          targets=targets, reference_ids=[a]))
        geometry.append(dict(a=a, b=b, t=times, K=ctx.K.tolist(), content_box=box,
                             c2w=[rt.interp_pose(ctx.poses[a], ctx.poses[b], t).tolist() for t in times],
                             elapsed_s=time.monotonic() - started))
    manifest = dict(schema="routeB.clip.v1", scene=args.scene, arm=args.arm, round=args.round,
                    seed=config["seed"], config_hash=config["config_hash"],
                    state_hash=sha256(args.state), model_size=args.model_size,
                    sparse_train_ids=ctx.ids, provenance=PROVENANCE, clips=clips)
    manifest_path = destination / "manifest.json"
    atomic_json(manifest_path, manifest)
    atomic_json(destination / "geometry.json", dict(state_hash=sha256(args.state),
                provenance=PROVENANCE, original_size=[ctx.W, ctx.H], clips=geometry))
    validate_manifest(manifest_path)
    atomic_json(destination / "done.json", dict(manifest=str(manifest_path), sha256=sha256(manifest_path)))


def restore_difix(rt, args, config, manifest_path, destination):
    manifest = validate_manifest(manifest_path)
    meta = rt.load_scene(args.scene)
    meta.pop("c2w")
    scale = rt.eval_scale(meta)
    difix = rt.Difix()
    rows = []
    rt.torch.cuda.synchronize()
    t0 = time.monotonic()
    for clip in manifest["clips"]:
        data = load_clip(clip, manifest["model_size"])
        right = rt.load_gt_image(meta, clip["b"], scale).cpu().numpy()
        refs = [data["ref_rgb"][0], letterbox(right, manifest["model_size"])[0]]
        outputs = []
        for ref in refs:
            ref = rt.torch.from_numpy(ref).cuda()
            outputs.append(np.stack([difix(rt.torch.from_numpy(data["rgb"][i]).cuda(), ref).cpu().numpy()
                                     for i in clip["targets"]]))
        path = destination / Path(clip["path"]).name
        np.savez_compressed(path, rgb_left=outputs[0], rgb_right=outputs[1])
        rows.append(dict(input_sha256=clip["sha256"], path=str(path), sha256=sha256(path)))
    rt.torch.cuda.synchronize()
    atomic_json(destination / "output.json", dict(schema="routeB.candidates.v1",
                manifest_sha256=sha256(manifest_path), clips=rows, elapsed_s=time.monotonic() - t0))


def build_pseudo(rt, ctx, args, config, manifest_path, restored_dir):
    manifest = validate_manifest(manifest_path)
    if manifest["state_hash"] != sha256(args.state) or manifest["arm"] != args.arm:
        raise ValueError("Cross-arm or changed source render")
    if manifest["config_hash"] != config["config_hash"] or manifest["round"] != args.round:
        raise ValueError("Render config/round mismatch")
    output = None
    if args.arm != "C":
        output = json.loads((restored_dir / "output.json").read_text())
        schema = "routeB.candidates.v1" if args.arm == "A" else "routeB.restored.v1"
        if output["schema"] != schema or output["manifest_sha256"] != sha256(manifest_path):
            raise ValueError("Restoration identity mismatch")
        if len(output["clips"]) != len(manifest["clips"]):
            raise ValueError("Incomplete restoration")
    real_renders = dict(zip(ctx.ids, rt.render_views(ctx.g, [ctx.real[i].cam for i in ctx.ids])))
    pseudo = {}
    final_targets = args.destination / "targets"
    final_targets.mkdir()
    for ci, clip in enumerate(manifest["clips"]):
        data = load_clip(clip, manifest["model_size"])
        restored = None
        if output:
            entry = output["clips"][ci]
            if entry["input_sha256"] != clip["sha256"] or sha256(entry["path"]) != entry["sha256"]:
                raise ValueError("Changed or cross-clip restoration")
            with np.load(entry["path"], allow_pickle=False) as f:
                restored = {k: f[k] for k in f.files}
        a, b = clip["a"], clip["b"]
        result_rgb, result_conf = [], []
        for ti, frame_idx in enumerate(clip["targets"]):
            t = clip["t"][frame_idx]
            pose = rt.interp_pose(ctx.poses[a], ctx.poses[b], t)
            cam = rt.Cam(pose, ctx.K, ctx.W, ctx.H)
            rr = rt.render_views(ctx.g, [cam])[0]
            nbrs = [(ctx.real[i], real_renders[i]) for i in (a, b)]
            def original(array):
                if array.shape != (3, manifest["model_size"][1], manifest["model_size"][0]):
                    raise ValueError("Restored RGB shape mismatch")
                if not np.isfinite(array).all() or array.min() < 0 or array.max() > 1:
                    raise ValueError("Restored RGB range mismatch")
                return rt.torch.from_numpy(unletterbox(array, data["content_box"],
                                                      data["original_size"].tolist()).copy()).cuda()
            if args.arm == "A":
                candidates = iter([original(restored[k][ti]) for k in ("rgb_left", "rgb_right")])
                image = rt.restore(lambda _img, _ref: next(candidates), rr, pose, ctx.K, nbrs, t, True)
            else:
                image = original((restored["rgb"] if args.arm == "B" else data["rgb"])[frame_idx])
            conf, _, _ = rt.reproj_conf(image, rr["depth"], rr["alpha"], pose, ctx.K, nbrs,
                                        unseen=config["training"]["unseen_w"])
            name = f"pseudo_{a:05d}_{b:05d}_{t:.3f}"
            pseudo[a, b, t] = rt.View(name, pose, ctx.K, ctx.W, ctx.H, image.cpu().pin_memory(),
                                     weight=config["training"]["pseudo_weight"],
                                     conf=conf.cpu().pin_memory(), pseudo=True)
            result_rgb.append(image.cpu().numpy())
            result_conf.append(conf.cpu().numpy())
        np.savez_compressed(final_targets / Path(clip["path"]).name,
                            rgb=np.stack(result_rgb), conf=np.stack(result_conf))
    schedule = [(a, b, k / 2 ** r) for r in range(1, args.round + 1)
                for a, b in zip(ctx.ids[:-1], ctx.ids[1:]) for k in range(1, 2 ** r, 2)]
    return [pseudo[key] for key in schedule]


def equivalence_fixture(rt, args, config):
    torch = rt.torch
    ctx = load_context(rt, args.scene, config)
    run_fit(rt, ctx, config, list(ctx.real.values()), 0, iterations=8)
    expected_legacy = {k: getattr(ctx.g, k).detach().cpu().clone() for k in rt.GRAD_KEYS}
    expected_poses = {i: p.copy() for i, p in ctx.poses.items()}
    legacy_render_expected = rt.render_views(ctx.g, [ctx.real[ctx.ids[0]].cam])[0]["rgb"].cpu()
    snapshot = args.destination / "boundary/state.pt"
    save_state(rt, ctx, snapshot, 0, "shared", config["config_hash"])

    def views(c):
        a, b = c.ids[:2]
        pose = rt.interp_pose(c.poses[a], c.poses[b], .5)
        rgb = rt.render_views(c.g, [rt.Cam(pose, c.K, c.W, c.H)])[0]["rgb"]
        return list(c.real.values()) + [rt.View("fixture_pseudo", pose, c.K, c.W, c.H,
                                               rgb, weight=.5, pseudo=True)]

    train_rng = capture_rng(torch)
    continuous_views = views(ctx)
    restore_rng(torch, train_rng)
    run_fit(rt, ctx, config, continuous_views, 1, iterations=8)
    expected = {k: getattr(ctx.g, k).detach().cpu().clone() for k in rt.GRAD_KEYS}
    render_expected = rt.render_views(ctx.g, [ctx.real[ctx.ids[0]].cam])[0]["rgb"].cpu()
    poses_expected = {i: p.copy() for i, p in ctx.poses.items()}
    extent = ctx.extent
    ctx_K, fixture_W, fixture_H = ctx.K.copy(), ctx.W, ctx.H
    differences = {}

    def compare(g, tensors, label):
        for k in rt.GRAD_KEYS:
            error = (getattr(g, k).detach().cpu() - tensors[k]).abs()
            stats = dict(max=float(error.max()) if error.numel() else 0.0,
                         mean=float(error.mean()) if error.numel() else 0.0,
                         q9999=float(np.quantile(error.numpy(), .9999)) if error.numel() else 0.0)
            differences[label + k] = stats
            atomic_json(args.destination / "differences.json", differences)
            if stats["max"] > .02 or stats["mean"] > 1e-5:
                raise AssertionError(f"{label}{k}: {stats}")

    for k in rt.GRAD_KEYS:
        setattr(ctx.g, k, torch.nn.Parameter(expected_legacy[k].cuda().clone()))
    ctx.poses = expected_poses
    for i, old in list(ctx.real.items()):
        ctx.real[i] = rt.View(old.name, ctx.poses[i], ctx.K, ctx.W, ctx.H, old.image,
                              invdepth=old.invdepth, invdepth_w=old.invdepth_w)
    control_views = views(ctx)
    restore_rng(torch, train_rng)
    run_fit(rt, ctx, config, control_views, 1, iterations=8)
    compare(ctx.g, expected, "in_memory_repeat")
    del ctx, continuous_views, control_views
    torch.cuda.empty_cache()
    loaded = load_context(rt, args.scene, config, snapshot)
    if loaded.extent != extent:
        raise ValueError("Reload changed the original camera extent")
    for k in rt.GRAD_KEYS:
        if not torch.equal(getattr(loaded.g, k).detach().cpu(), expected_legacy[k]):
            raise AssertionError("Snapshot changed a Gaussian tensor")
    for i in loaded.ids:
        np.testing.assert_array_equal(loaded.poses[i], expected_poses[i])
    restore_rng(torch, train_rng)
    rng_probe = (random.random(), np.random.rand(), torch.rand(32), torch.rand(32, device="cuda"))
    restore_rng(torch, loaded.state["rng"])
    assert random.random() == rng_probe[0] and np.random.rand() == rng_probe[1]
    assert torch.equal(torch.rand(32), rng_probe[2])
    assert torch.equal(torch.rand(32, device="cuda"), rng_probe[3])
    reloaded_views = views(loaded)
    restore_rng(torch, loaded.state["rng"])
    run_fit(rt, loaded, config, reloaded_views, 1, iterations=8)
    compare(loaded.g, expected, "reload")
    for i in loaded.ids:
        np.testing.assert_allclose(loaded.poses[i], poses_expected[i], atol=1e-5, rtol=1e-5)
    actual_render = rt.render_views(loaded.g, [loaded.real[loaded.ids[0]].cam])[0]["rgb"].cpu()
    error = (actual_render - render_expected).abs()
    differences["render"] = dict(max=float(error.max()), mean=float(error.mean()))
    if error.max() > 2 / 255 or error.mean() > 1e-5:
        raise AssertionError(f"Reloaded render: {differences['render']}")
    del loaded, reloaded_views
    torch.cuda.empty_cache()

    import part3_loop
    tag = "routeB_regression_20261110"
    legacy = ROOT / "outputs/part3" / args.scene / tag
    if legacy.exists():
        raise ValueError("Legacy fixture output already exists; refusing to overwrite")
    saved_argv = sys.argv
    sys.argv = ["part3_loop.py", args.scene, "--source", config["source"],
                "--rounds", "0", "--iters", "8", "--seed", "0", "--depth_weight", "0.1",
                "--dropout", "0.2", "--pose_lr", "0.00001", "--no_densify", "--split", "val",
                "--tto_iters", "0", "--tag", tag]
    try:
        part3_loop.main()
    finally:
        sys.argv = saved_argv
    legacy_g = rt.load_gaussians(str(legacy / "ply/round0.ply"))
    compare(legacy_g, expected_legacy, "legacy")
    legacy_poses = json.loads((legacy / "results.json").read_text())["history"][0]["c2w"]
    for i, pose in expected_poses.items():
        np.testing.assert_allclose(legacy_poses[str(i)], pose, atol=1e-5, rtol=1e-5)
    legacy_cam = rt.Cam(expected_poses[min(expected_poses)], np.asarray(ctx_K), fixture_W, fixture_H)
    legacy_render = rt.render_views(legacy_g, [legacy_cam])[0]["rgb"].cpu()
    error = (legacy_render - legacy_render_expected).abs()
    differences["legacy_render"] = dict(max=float(error.max()), mean=float(error.mean()))
    if error.max() > 2 / 255 or error.mean() > 1e-5:
        raise AssertionError(f"Legacy render: {differences['legacy_render']}")
    floors = dict(mean=1e-7, q9999=1e-5)
    for label in ("reload", "legacy"):
        for k in rt.GRAD_KEYS:
            for statistic, floor in floors.items():
                limit = max(floor, 5 * differences["in_memory_repeat" + k][statistic])
                if differences[label + k][statistic] > limit:
                    raise AssertionError(f"{label}{k}/{statistic} exceeds in-memory repeat envelope: {limit}")
    atomic_json(args.destination / "equivalence.json", dict(passed=True, training_iterations=8,
                snapshot_tensor_equality="exact", rng_probe_equality="exact",
                gaussian_absolute_caps=dict(max=.02, mean=1e-5),
                repeat_envelope_multiplier=5, repeat_envelope_floors=floors, render_max_abs=2 / 255,
                render_mean_abs=1e-5, pose_atol=1e-5, pose_rtol=1e-5,
                differences=differences, legacy=str(legacy)))


def validation_frames(meta, ids, config):
    n = meta["splits"]["stride"]
    if any(b - a != n for a, b in zip(ids[:-1], ids[1:])):
        raise ValueError("Pilot requires every adjacent sparse-training gap")
    mid = [a + round(t * n) for a, b in zip(ids[:-1], ids[1:])
           for t in config["evaluation"]["mid_fractions"]]
    splits = dict(val_mid=mid, val=meta["splits"]["val"])
    forbidden = set(ids) | set(meta["splits"]["test"])
    if (any(set(frames) & forbidden for frames in splits.values()) or
            set(mid) & set(splits["val"]) or len(set(mid)) != 2 * (len(ids) - 1)):
        raise ValueError("Validation overlaps training/test or omits gaps")
    return splits


def stage_coverage(rt, ctx, args, config):
    masks = {}
    for split, frames in validation_frames(ctx.meta, ctx.ids, config).items():
        poses, _ = rt.test_poses_in_recon_frame(ctx.meta, ctx.poses, frames)
        for frame, pose in sorted(poses.items()):
            rr = rt.render_views(ctx.g, [rt.Cam(pose, ctx.K, ctx.W, ctx.H)])[0]
            masks[str(frame)] = (rr["alpha"] <= .5).cpu().numpy()
    np.savez_compressed(args.destination / "coverage.npz", **masks)
    atomic_json(args.destination / "coverage.json", dict(state_sha256=sha256(args.state),
                alpha_threshold=.5, alignment="shared_round0_Sim3_noTTO", frames=sorted(map(int, masks))))


def stage_evaluate(rt, ctx, args, config):
    import lpips
    from gs_eval import Cam, Frozen, PIPE, metrics, refine_pose, render
    splits = validation_frames(ctx.meta, ctx.ids, config)
    if args.coverage is None:
        raise ValueError("Evaluation requires fixed shared-round0 coverage masks")
    with np.load(args.coverage, allow_pickle=False) as data:
        fixed_masks = {int(k): rt.torch.from_numpy(data[k].copy()).cuda() for k in data.files}
    alex = lpips.LPIPS(net="alex", verbose=False).cuda().eval()
    bg = rt.torch.zeros(3, device="cuda")
    xyz = ctx.g.get_xyz.detach()
    extent = float((xyz - xyz.median(0).values).norm(dim=1).median())
    results = {}
    for split, frames in splits.items():
        poses, sim = rt.test_poses_in_recon_frame(ctx.meta, ctx.poses, frames)
        rows = []
        for frame, pose in sorted(poses.items()):
            cam = Cam(pose, ctx.K, ctx.W, ctx.H)
            gt = rt.load_gt_image(ctx.meta, frame, rt.eval_scale(ctx.meta))
            with rt.torch.no_grad():
                raw = render(cam, Frozen(ctx.g), PIPE, bg)["render"].clamp(0, 1)
                row = dict(frame=frame, **{f"{k}_noTTO": v for k, v in metrics(raw, gt).items()})
                row["lpips_alex_noTTO"] = float(alex(raw[None] * 2 - 1, gt[None] * 2 - 1))
                fixed = fixed_masks[frame]
                row["fixed_hole_pixels"] = int(fixed.sum())
                row["fixed_hole_sse_noTTO"] = float(((raw - gt) ** 2).mean(0)[fixed].sum())
            refined = refine_pose(ctx.g, cam, gt, bg, iters=config["evaluation"]["tto_iters"], extent=extent)
            with rt.torch.no_grad():
                pred = render(cam, refined, PIPE, bg)["render"].clamp(0, 1)
                row.update(metrics(pred, gt))
                row["lpips_alex"] = float(alex(pred[None] * 2 - 1, gt[None] * 2 - 1))
                alpha = render(cam, refined, PIPE, bg,
                               override_color=rt.torch.ones(len(xyz), 3, device="cuda"))["render"][0]
                err = ((pred - gt) ** 2).mean(0)
                row["hole_a05_pixels"] = int((alpha <= .5).sum())
                row["hole_a05_sse"] = float(err[alpha <= .5].sum())
                row["sse"] = float(err.sum())
                row["fixed_hole_sse"] = float(err[fixed].sum())
                rt.to_pil(rt.torch.cat([pred, gt], 2)).save(args.destination / f"{split}_{frame:05d}.png")
            if any(getattr(ctx.g, k).grad is not None for k in rt.GRAD_KEYS):
                raise ValueError("Evaluation leaked Gaussian gradients")
            rows.append(row)
        results[split] = dict(per_view=rows, sim3=sim,
                              mean={k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k != "frame"})
    atomic_json(args.destination / "evaluation.json", dict(scene=args.scene, arm=args.arm,
                round=args.round, state_sha256=sha256(args.state), lpips_network="alex",
                existing_lpips_network="vgg", fixed_coverage_sha256=sha256(args.coverage), splits=results))


def gpu_stage(args, config):
    rt = gpu_runtime()
    rt.torch.manual_seed(config["seed"])
    np.random.seed(config["seed"])
    random.seed(config["seed"])
    args.destination.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    if args.stage == "equivalence":
        equivalence_fixture(rt, args, config)
    elif args.stage == "difix":
        restore_difix(rt, args, config, args.manifest, args.destination)
    else:
        ctx = load_context(rt, args.scene, config, args.state, evaluation=args.stage in ("coverage", "eval"))
        if ctx.state:
            expected_round = args.round if args.stage in ("coverage", "eval") else args.round - 1
            expected_arm = "shared" if expected_round == 0 else args.arm
            if ctx.state["round"] != expected_round or ctx.state["arm"] != expected_arm:
                raise ValueError("Cross-arm or incorrect round state")
        if args.stage == "init":
            run_fit(rt, ctx, config, list(ctx.real.values()), 0)
            save_state(rt, ctx, args.destination / "state.pt", 0, "shared", config["config_hash"])
        elif args.stage == "render":
            export_clips(rt, ctx, args, config, args.destination)
        elif args.stage == "fit":
            pseudo = build_pseudo(rt, ctx, args, config, args.manifest, args.restored)
            restore_rng(rt.torch, ctx.state["rng"])
            run_fit(rt, ctx, config, list(ctx.real.values()) + pseudo, args.round)
            save_state(rt, ctx, args.destination / "state.pt", args.round, args.arm, config["config_hash"])
        elif args.stage == "coverage":
            stage_coverage(rt, ctx, args, config)
        elif args.stage == "eval":
            stage_evaluate(rt, ctx, args, config)
    rt.torch.cuda.synchronize()
    outputs = {str(p.relative_to(args.destination)): sha256(p)
               for p in args.destination.rglob("*") if p.is_file()}
    atomic_json(args.destination / "stage.json", dict(stage=args.stage, scene=args.scene, arm=args.arm,
                round=args.round, first_gap=args.first_gap, model_size=args.model_size, outputs=outputs,
                elapsed_s=time.monotonic() - t0, config_hash=config["config_hash"],
                state_sha256=sha256(args.state) if args.state else None,
                peak_allocated_bytes=rt.torch.cuda.max_memory_allocated(),
                peak_reserved_bytes=rt.torch.cuda.max_memory_reserved(), torch=rt.torch.__version__,
                cuda=rt.torch.version.cuda, visible_device=os.environ.get("CUDA_VISIBLE_DEVICES")))


def idle_gpu(allowed):
    rows = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid,memory.total,memory.used",
                                    "--format=csv,noheader,nounits"], text=True)
    apps = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid",
                                    "--format=csv,noheader"], text=True).splitlines()
    candidates = {}
    for row in rows.splitlines():
        i, uuid, total, used = [v.strip() for v in row.split(",")]
        if int(i) in allowed and uuid not in {s.strip() for s in apps}:
            candidates[int(i)] = dict(uuid=uuid, total_mib=int(total), used_mib=int(used))
    for i in (6, 7, 3, 4, 5, 0):
        if i in candidates:
            return i, candidates[i]
    raise RuntimeError("No allowed GPU has zero compute applications")


def storage_bytes(paths):
    total = 0
    for path in paths:
        if Path(path).exists():
            total += int(subprocess.check_output(["du", "-s", "-B1", str(path)], text=True).split()[0])
    return total


def start_device_monitor(gpu, entry):
    stopped = threading.Event()
    def sample():
        while not stopped.is_set():
            try:
                value = subprocess.check_output(["nvidia-smi", "-i", str(gpu),
                        "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True, timeout=3)
                entry["device_peak_used_mib"] = max(entry.get("device_peak_used_mib", 0), int(value.strip()))
            except (OSError, ValueError, subprocess.SubprocessError) as error:
                entry["device_monitor_error"] = type(error).__name__
            stopped.wait(1)
    thread = threading.Thread(target=sample, daemon=True)
    thread.start()
    return stopped, thread


class Runner:
    def __init__(self, args, config):
        self.args, self.config = args, config
        self.run = args.run_dir
        self.run.mkdir(parents=True, exist_ok=True)
        self.lock = (self.run / "controller.lock").open("a+")
        fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.ledger_path = self.run / "budget.json"
        self.ledger = json.loads(self.ledger_path.read_text()) if self.ledger_path.exists() else dict(
            schema="routeB.budget.v1", config_hash=config["config_hash"], stages=[])
        if self.ledger["config_hash"] != config["config_hash"]:
            raise ValueError("Existing run uses a different experiment config")
        if any(s["status"] == "running" for s in self.ledger["stages"]):
            raise RuntimeError("Interrupted stage has a reserved budget; inspect its owned process before resuming")
        snapshot = self.run / "config.json"
        if snapshot.exists() and sha256(snapshot) != config["config_hash"]:
            raise ValueError("Run config snapshot changed")
        if not snapshot.exists():
            shutil.copyfile(args.config, snapshot)
        self.storage_paths = [self.run, ROOT / "envs/video_routeB", ROOT / "third_party/GenFusion_642312c",
                              ROOT / "checkpoints/routeB_genfusion_12e5377", ROOT / "env/routeB_pkg_cache",
                              ROOT / "outputs/part3/dl3dv_2/routeB_regression_20261110"]

    def check_storage(self):
        budget = self.config["budget"]
        if shutil.disk_usage(ROOT).free < budget["minimum_free_bytes"]:
            raise RuntimeError("Filesystem free space below experiment safety floor")
        if storage_bytes(self.storage_paths) > budget["additional_disk_bytes"]:
            raise RuntimeError("Experiment storage budget exceeded")

    def used(self, smoke=False):
        return sum(s["charged_seconds"] for s in self.ledger["stages"] if not smoke or s["smoke"])

    def launch(self, label, command, log, timeout, smoke=False, video=False):
        self.check_storage()
        remaining = self.config["budget"]["gpu_seconds"] - self.used()
        if smoke:
            remaining = min(remaining, self.config["budget"]["smoke_gpu_seconds"] - self.used(smoke=True))
        timeout = min(timeout, int(remaining))
        if timeout < 10:
            raise RuntimeError("GPU budget exhausted")
        gpu, identity = idle_gpu(self.config["budget"]["allowed_dd_gpus"])
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), CV_ROOT=str(ROOT),
                   OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", HF_HUB_OFFLINE="1",
                   TRANSFORMERS_OFFLINE="1", TORCH_HOME=str(ROOT / "checkpoints/torch"))
        if not video:
            env["PYTHONPATH"] = str(ROOT / "build/dgr_znear/src")
        entry = dict(label=label, smoke=smoke, gpu=gpu, device=identity, status="running",
                     charged_seconds=timeout + 5, started_unix=time.time(), command=command)
        # Reserve the termination grace as well as the worker deadline.
        if entry["charged_seconds"] > remaining:
            timeout -= 5
            entry["charged_seconds"] = timeout + 5
        self.ledger["stages"].append(entry)
        atomic_json(self.ledger_path, self.ledger)
        log = Path(log)
        log.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.monotonic()
        process, monitor = None, None
        try:
            with log.open("w") as output:
                print(f"{label}: gated GPU{gpu}, limit={timeout}s", flush=True)
                process = subprocess.Popen(command, env=env, stdout=output, stderr=subprocess.STDOUT,
                                           start_new_session=True)
                entry["pid"] = process.pid
                atomic_json(self.ledger_path, self.ledger)
                monitor = start_device_monitor(gpu, entry)
                try:
                    code = process.wait(timeout=timeout)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGTERM)
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()
                    raise RuntimeError(f"{label} exceeded its bounded GPU deadline")
                entry["returncode"] = code
                if code:
                    raise RuntimeError(f"{label} exited {code}; inspect {log}")
            entry["status"] = "complete"
        except BaseException:
            if process and process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            entry["status"] = "failed"
            raise
        finally:
            entry["charged_seconds"] = time.monotonic() - t0
            if monitor:
                monitor[0].set()
                monitor[1].join(timeout=4)
            atomic_json(self.ledger_path, self.ledger)
        self.check_storage()
        return entry

    def local_stage(self, stage, scene, arm, round_number, destination, state=None,
                    manifest=None, restored=None, first_gap=False, model_size=None, smoke=False, coverage=None):
        destination = Path(destination)
        if (destination / "stage.json").is_file():
            prior = json.loads((destination / "stage.json").read_text())
            expected = dict(config_hash=self.config["config_hash"], stage=stage, scene=scene,
                            arm=arm, round=round_number, first_gap=first_gap,
                            model_size=model_size or [960, 512])
            if any(prior[k] != v for k, v in expected.items()):
                raise ValueError("Stage identity mismatch")
            if state and prior["state_sha256"] != sha256(state):
                raise ValueError("Stage source changed")
            for relative, checksum in prior["outputs"].items():
                if sha256(destination / relative) != checksum:
                    raise ValueError("Completed stage output changed")
            return
        if destination.exists() and any(destination.iterdir()):
            raise RuntimeError(f"Incomplete stage directory requires inspection: {destination}")
        destination.mkdir(parents=True, exist_ok=True)
        command = [str(ROOT / "envs/cv3d/bin/python"), "-I", "-B", str(Path(__file__).resolve()),
                   "--stage", stage, "--scene", scene, "--arm", arm, "--round", str(round_number),
                   "--config", str(self.args.config), "--destination", str(destination)]
        for flag, value in (("--state", state), ("--manifest", manifest), ("--restored", restored),
                            ("--coverage", coverage)):
            if value:
                command += [flag, str(value)]
        if first_gap:
            command += ["--first-gap"]
        if model_size:
            command += ["--model-size", *map(str, model_size)]
        self.launch(f"{scene}/{arm}/r{round_number}/{stage}", command,
                    destination.parent / f"{destination.name}.log", 1200, smoke=smoke)

    def video_stage(self, manifest, destination, smoke=False):
        destination = Path(destination)
        if (destination / "output.json").exists():
            out = json.loads((destination / "output.json").read_text())
            if out["manifest_sha256"] != sha256(manifest):
                raise ValueError("Video result identity mismatch")
            return
        if destination.exists() and any(destination.iterdir()):
            raise RuntimeError(f"Incomplete video directory requires inspection: {destination}")
        command = [str(ROOT / "envs/video_routeB/bin/python"), "-I", "-B",
                   str(ROOT / "scripts/video_restore.py"), "--manifest", str(manifest),
                   "--out", str(destination), "--vendor", str(self.args.vendor),
                   "--checkpoint", str(self.args.checkpoint), "--vae-config", str(self.args.vae_config),
                   "--seed", str(self.config["seed"])]
        return self.launch(f"video/{destination}", command, destination.parent / f"{destination.name}.log",
                           1700 if smoke else 5400, smoke=smoke, video=True)


def prepare(runner):
    run, config = runner.run, runner.config
    scene = config["scenes"][0]
    runner.local_stage("equivalence", scene, "shared", 0, run / "equivalence", smoke=True)
    state_dir = run / scene / "shared/round0"
    runner.local_stage("init", scene, "shared", 0, state_dir, smoke=True)
    render_dir = run / "smoke/native/render"
    runner.local_stage("render", scene, "B", 1, render_dir, state=state_dir / "state.pt",
                       first_gap=True, model_size=config["video"]["model_size"], smoke=True)
    return render_dir / "manifest.json"


def checked_video(manifest_path, output_path):
    import zipfile
    manifest = validate_manifest(manifest_path)
    output = json.loads(Path(output_path).read_text())
    if (output["schema"] != "routeB.restored.v1" or
            output["manifest_sha256"] != sha256(manifest_path) or
            len(output["clips"]) != len(manifest["clips"])):
        raise ValueError("Video output does not cover the exact input manifest")
    w, h = manifest["model_size"]
    for clip, row in zip(manifest["clips"], output["clips"]):
        path = Path(row["path"])
        if (not path.resolve().is_relative_to(Path(output_path).parent.resolve()) or
                row["input_sha256"] != clip["sha256"] or sha256(path) != row["sha256"]):
            raise ValueError("Video clip identity mismatch")
        with zipfile.ZipFile(path) as z:
            if sum(i.file_size for i in z.infolist()) > 200 * 1024 ** 2:
                raise ValueError("Video output exceeds the clip size limit")
        with np.load(path, allow_pickle=False) as z:
            if z.files != ["rgb"]:
                raise ValueError("Unexpected video output arrays")
            rgb = z["rgb"]
        if (rgb.dtype != np.float32 or rgb.shape != (16, 3, h, w) or
                not np.isfinite(rgb).all() or rgb.min() < 0 or rgb.max() > 1):
            raise ValueError("Invalid video output shape/dtype/range")
    return manifest, output


def backend_ready(args, config):
    path = args.run_dir / "backend_inspection/output.json"
    if not path.is_file():
        raise RuntimeError("A genuine CPU weights-only strict-load inspection is required before video GPU work")
    report = json.loads(path.read_text())
    if (report["schema"] != "routeB.inspected.v1" or not report["checkpoint_audit"]["strict"] or
            report["checkpoint_audit"]["missing_keys"] or report["checkpoint_audit"]["unexpected_keys"] or
            report["identity"]["model_revision"] != config["sources"]["model_revision"]):
        raise ValueError("Invalid checkpoint coverage/identity inspection")
    if (args.checkpoint.stat().st_size != config["sources"]["model_bytes"] or
            sha256(args.checkpoint) != report["identity"]["checkpoint_sha256"]):
        raise ValueError("Complete inspected checkpoint is unavailable or changed")


def calibrate(runner, native_manifest):
    run, args, config = runner.run, runner.args, runner.config
    backend_ready(args, config)
    completed = run / "smoke.json"
    if completed.exists():
        result = json.loads(completed.read_text())
        checked_video(result["manifest"], result["output"])
        if sha256(result["output"]) != result["output_sha256"]:
            raise ValueError("Calibration output changed")
        return result
    for size_name, size in (("native", config["video"]["model_size"]),
                            ("fallback", config["video"]["resource_fallback_size"])):
        destination = run / "smoke" / size_name / "video"
        attempt = destination.parent / "attempt.json"
        if attempt.exists():
            raise RuntimeError("Previous calibration attempt requires inspection; no implicit retry")
        manifest = native_manifest
        if size_name == "fallback":
            render_dir = destination.parent / "render"
            runner.local_stage("render", config["scenes"][0], "B", 1, render_dir,
                               state=input_state(run, config["scenes"][0], "B", 1), first_gap=True,
                               model_size=size, smoke=True)
            manifest = render_dir / "manifest.json"
        atomic_json(attempt, dict(model_size=size, started_unix=time.time()))
        try:
            entry = runner.video_stage(manifest, destination, smoke=True)
        except RuntimeError:
            if size_name == "native" and runner.ledger["stages"][-1].get("returncode") == 2:
                atomic_json(attempt, dict(model_size=size, result="cuda_oom"))
                continue
            raise
        _, output = checked_video(manifest, destination / "output.json")
        total = entry["device"]["total_mib"] * 1024 ** 2
        if output["peak_reserved_bytes"] > total - 1024 ** 3:
            atomic_json(attempt, dict(model_size=size, result="less_than_1GiB_memory_margin"))
            if size_name == "native":
                continue
            raise RuntimeError("Fallback also lacks the registered safety margin")
        clip_seconds = max(output["encode_seconds"] + output["sample_seconds"] + output["decode_seconds"],
                           output["gpu_seconds"] - output["load_to_gpu_seconds"])
        result = dict(schema="routeB.smoke.v1", config_hash=config["config_hash"], model_size=size,
                      manifest=str(manifest), output=str(destination / "output.json"),
                      output_sha256=sha256(destination / "output.json"), clip_seconds=clip_seconds,
                      cold_seconds=max(0.0, entry["charged_seconds"] - clip_seconds),
                      peak_reserved_bytes=output["peak_reserved_bytes"], resource_fallback=size_name == "fallback")
        atomic_json(attempt, dict(model_size=size, result="complete"))
        atomic_json(completed, result)
        return result
    raise RuntimeError("No registered video resolution is feasible")


def purge_consumed(run, render_dir, restored_dir, arm):
    manifest = json.loads((render_dir / "manifest.json").read_text())
    candidates = [c["path"] for c in manifest["clips"][1:]]
    if arm != "C":
        output = json.loads((restored_dir / "output.json").read_text())
        candidates += [c["path"] for c in output["clips"][1:]]
    removed = []
    for name in candidates:
        path = Path(name)
        if not path.resolve().is_relative_to(run.resolve()) or path.suffix != ".npz":
            raise ValueError("Refusing to remove a non-owned transient")
        if path.is_file():
            removed.append(dict(path=str(path), sha256=sha256(path)))
            path.unlink()
    atomic_json(render_dir.parent / "consumed_context.json", dict(removed=removed, retained="first gap plus all fitted targets"))


def forecast(runner, smoke):
    path = runner.run / "forecast.json"
    if path.exists():
        result = json.loads(path.read_text())
        if result["smoke_output_sha256"] != smoke["output_sha256"]:
            raise ValueError("Forecast calibration changed")
    else:
        geometry = json.loads((Path(smoke["manifest"]).parent / "geometry.json").read_text())
        render_clip = geometry["clips"][0]["elapsed_s"]
        remaining_cost = (96 * smoke["clip_seconds"] + 6 * smoke["cold_seconds"] +
                          3 * 1783.7 + 288 * render_clip + 600)
        required = runner.config["budget"]["forecast_margin"] * remaining_cost
        remaining = runner.config["budget"]["gpu_seconds"] - runner.used()
        result = dict(smoke_output_sha256=smoke["output_sha256"], forecast_seconds=required,
                      remaining_seconds=remaining, fits=required <= remaining,
                      historical_nonvideo_seconds=3 * 1783.7, rendered_clip_seconds=render_clip,
                      additional_process_overhead_seconds=600, full_video_clips=96)
        atomic_json(path, result)
    if not result["fits"]:
        raise RuntimeError("Measured forecast plus 30% margin does not fit the remaining GPU budget")
    return result


def summarize_pilot(runner):
    rows = {}
    for scene in runner.config["scenes"]:
        rows[scene] = {}
        for arm in runner.config["arms"]:
            path = stage_dir(runner.run, scene, arm, 2, "eval") / "evaluation.json"
            rows[scene][arm] = json.loads(path.read_text())["splits"]
    differences = {}
    for scene, arms in rows.items():
        differences[scene] = dict(mid_psnr=arms["B"]["val_mid"]["mean"]["psnr"] - arms["A"]["val_mid"]["mean"]["psnr"],
                                 mid_lpips=arms["B"]["val_mid"]["mean"]["lpips_alex"] - arms["A"]["val_mid"]["mean"]["lpips_alex"],
                                 val_psnr=arms["B"]["val"]["mean"]["psnr"] - arms["A"]["val"]["mean"]["psnr"])
    means = {k: float(np.mean([d[k] for d in differences.values()])) for k in ("mid_psnr", "mid_lpips", "val_psnr")}
    gate = runner.config["evaluation"]["gate"]
    passed = (means["mid_psnr"] >= gate["equal_scene_mid_psnr_gain"] and
              sum(d["mid_psnr"] >= 0 for d in differences.values()) >= gate["minimum_nonnegative_scenes"] and
              min(d["mid_psnr"] for d in differences.values()) >= gate["minimum_scene_mid_psnr_gain"] and
              means["mid_lpips"] <= gate["maximum_mean_mid_lpips_increase"] and
              means["val_psnr"] >= gate["minimum_mean_val_psnr_gain"])
    atomic_json(runner.run / "results.json", dict(schema="routeB.pilot_result.v1", complete=True,
                config_hash=runner.config["config_hash"], fixed_round=2, seed=0, scenes=rows,
                b_minus_a=differences, equal_scene_b_minus_a=means, expansion_gate_passed=passed,
                charged_gpu_seconds=runner.used(), formal_results_updated=False))


def pilot(runner, smoke):
    inspection = runner.run / "visual_inspection.json"
    if not inspection.is_file():
        raise RuntimeError("Inspect the smoke RGB output and record visual_inspection.json before pilot expansion")
    checked = json.loads(inspection.read_text())
    if (not checked["accepted"] or checked["smoke_output_sha256"] != smoke["output_sha256"] or
            not checked.get("notes")):
        raise ValueError("Smoke visual inspection is missing or mismatched")
    forecast(runner, smoke)
    config, run = runner.config, runner.run
    size = smoke["model_size"]
    for scene in config["scenes"]:
        initial = run / scene / "shared/round0"
        runner.local_stage("init", scene, "shared", 0, initial)
        masks = run / scene / "shared/coverage"
        runner.local_stage("coverage", scene, "shared", 0, masks, state=initial / "state.pt")
        for arm in ("B", "A", "C"):
            for r in (1, 2):
                state = input_state(run, scene, arm, r)
                render = stage_dir(run, scene, arm, r, "render")
                restored = stage_dir(run, scene, arm, r, "restored")
                fitted = stage_dir(run, scene, arm, r, "fit")
                if not (fitted / "stage.json").is_file():
                    runner.local_stage("render", scene, arm, r, render, state=state, model_size=size)
                    if arm == "B":
                        runner.video_stage(render / "manifest.json", restored)
                        checked_video(render / "manifest.json", restored / "output.json")
                    elif arm == "A":
                        runner.local_stage("difix", scene, arm, r, restored, manifest=render / "manifest.json", model_size=size)
                runner.local_stage("fit", scene, arm, r, fitted, state=state,
                                   manifest=render / "manifest.json", restored=restored, model_size=size)
                purge_consumed(run, render, restored, arm)
            runner.local_stage("eval", scene, arm, 2, stage_dir(run, scene, arm, 2, "eval"),
                               state=fitted / "state.pt", coverage=masks / "coverage.npz", model_size=size)
    summarize_pilot(runner)


def parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["equivalence", "init", "render", "difix", "fit", "coverage", "eval"])
    ap.add_argument("--config", type=Path, default=ROOT / "configs/routeB_pilot.json")
    ap.add_argument("--scene", choices=["dl3dv_2", "waymo_405841", "kitti_07"])
    ap.add_argument("--arm", choices=["shared", "A", "B", "C"], default="B")
    ap.add_argument("--round", type=int, default=1)
    ap.add_argument("--state", type=Path)
    ap.add_argument("--manifest", type=Path)
    ap.add_argument("--restored", type=Path)
    ap.add_argument("--coverage", type=Path)
    ap.add_argument("--destination", type=Path)
    ap.add_argument("--model-size", nargs=2, type=int, default=[960, 512])
    ap.add_argument("--first-gap", action="store_true")
    ap.add_argument("--run-dir", type=Path, default=ROOT / "outputs/bench/routeB_20261110")
    ap.add_argument("--mode", choices=["prepare", "smoke", "pilot"], default="smoke")
    ap.add_argument("--vendor", type=Path, default=ROOT / "third_party/GenFusion_642312c/Inception3D-GenFusion-642312c")
    ap.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints/routeB_genfusion_12e5377/model.ckpt")
    ap.add_argument("--vae-config", type=Path, default=ROOT / "checkpoints/routeB_genfusion_12e5377/vae_c13fe5c/config.json")
    return ap


def main():
    args = parser().parse_args()
    args.config = args.config.resolve()
    config = json.loads(args.config.read_text())
    config["config_hash"] = sha256(args.config)
    if args.stage:
        if not args.scene or not args.destination:
            raise ValueError("Stage requires scene and destination")
        gpu_stage(args, config)
    else:
        args.run_dir = args.run_dir.resolve()
        if args.run_dir != ROOT / "outputs/bench/routeB_20261110":
            raise ValueError("The registered pilot has exactly one shared budget/run directory")
        runner = Runner(args, config)
        manifest = prepare(runner)
        if args.mode == "prepare":
            print(json.dumps(dict(prepared_manifest=str(manifest), charged_gpu_seconds=runner.used())), flush=True)
        else:
            smoke = calibrate(runner, manifest)
            if args.mode == "pilot":
                pilot(runner, smoke)
            else:
                print(json.dumps(smoke), flush=True)


if __name__ == "__main__":
    main()
