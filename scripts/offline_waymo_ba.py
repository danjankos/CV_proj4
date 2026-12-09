"""Fit fixed-intrinsic sparse Waymo BA from the registered input images and Omega cache."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from causal_omega_inputs import ROOT, read, sha, write
from common import load_scene, umeyama

LOCAL_SCENE = "waymo_405841"
SOURCE_CACHE = ROOT / "outputs/part2" / LOCAL_SCENE / "o_rep/net_cache.pt"


def matched_pixels(images, design):
    import cv2
    import numpy as np
    import torch
    from lightglue import LightGlue, SuperPoint
    from lightglue.utils import rbd

    sp = SuperPoint(max_num_keypoints=design["max_points"]).eval().cuda()
    lg = LightGlue(features="superpoint").eval().cuda()
    cv2.setRNGSeed(design["seed"])
    rng = np.random.default_rng(design["seed"])
    with torch.inference_mode():
        features = [sp.extract(torch.from_numpy(np.array(im)).cuda().permute(2, 0, 1).float() / 255,
                               resize=design["fit_long_side"]) for im in images]
        pairs = []
        threshold = design["match_px_threshold"] / min(1, design["fit_long_side"] / max(images[0].size))
        for hop in design["match_hops"]:
            for i in range(len(images) - hop):
                j = i + hop
                matches = rbd(lg({"image0": features[i], "image1": features[j]}))["matches"]
                a = features[i]["keypoints"][0, matches[:, 0]].cpu().numpy().astype(np.float64)
                b = features[j]["keypoints"][0, matches[:, 1]].cpu().numpy().astype(np.float64)
                if len(a) < 16:
                    continue
                _, good = cv2.findFundamentalMat(a, b, cv2.USAC_MAGSAC, threshold, 0.999, 10000)
                if good is None:
                    continue
                keep = np.flatnonzero(good[:, 0])
                if len(keep) >= 16:
                    if len(keep) > design["max_pair_matches"]:
                        keep = np.sort(rng.choice(keep, design["max_pair_matches"], replace=False))
                    pairs.append((i, j, a[keep], b[keep]))
    return pairs


def track_components(pairs):
    """Join observations with shared feature IDs, merging only unambiguous tracks."""
    parents, members = {}, {}

    def root(x):
        if x not in parents:
            parents[x] = x
            members[x] = {x[0]: x}
        while x != parents[x]:
            parents[x] = parents[parents[x]]
            x = parents[x]
        return x

    conflicts = 0
    for i, j, a, b in pairs:
        for pa, pb in zip(a, b):
            ra, rb = root((i, *map(float, pa))), root((j, *map(float, pb)))
            if ra == rb:
                continue
            if members[ra].keys() & members[rb].keys():
                conflicts += 1
                continue
            if len(members[ra]) < len(members[rb]):
                ra, rb = rb, ra
            parents[rb] = ra
            members[ra].update(members.pop(rb))
    tracks = [np.asarray(sorted(c.values()), dtype=np.float64) for c in members.values() if len(c) >= 3]
    return tracks, conflicts


def triangulated_tracks(pairs, initial, K, scale, d):
    tracks, conflict = track_components(pairs)
    Kinv = np.linalg.inv(K)
    result = []
    for track in tracks:
        ids = track[:, 0].astype(int)
        xy = track[:, 1:]
        rays = np.c_[xy, np.ones(len(track))] @ Kinv.T
        world = np.einsum("mij,mj->mi", initial[ids, :3, :3], rays)
        directions = world / np.linalg.norm(world, axis=1, keepdims=True)
        if (directions @ directions.T).min() > np.cos(np.deg2rad(d["min_parallax_deg"])):
            continue
        proj = np.eye(3) - directions[:, :, None] * directions[:, None, :]
        centres = initial[ids, :3, 3]
        rhs = np.einsum("mij,mj->i", proj, centres)
        xyz = np.linalg.solve(proj.sum(axis=0), rhs)
        local = np.einsum("mji,mj->mi", initial[ids, :3, :3], xyz - centres) @ K.T
        reproj = np.linalg.norm(local[:, :2] / local[:, 2, None].clip(1e-8) - xy, axis=1) * scale
        if (local[:, 2] > 0).all() and np.max(reproj) <= d["track_max_initial_error_px"]:
            result.append((ids, xy, xyz))
    return result, dict(components_at_least_3=len(tracks), conflicting_merges=conflict)


def bundle(initial, K, size, tracks, loss_scale):
    import pycolmap as colmap

    # Fix the world frame to camera 0 and one baseline component for scale.
    first = initial[0]
    relative = np.linalg.inv(first) @ initial
    extr = np.linalg.inv(relative)
    obs = [[] for _ in initial]
    locations = []
    for ids, uv, xyz in tracks:
        track = colmap.Track()
        for i, xy in zip(ids, uv):
            track.add_element(int(i) + 1, len(obs[i]))
            obs[i].append(xy + 0.5)
        locations.append((first[:3, :3].T @ (xyz - first[:3, 3]), track))
    # Require a connected camera/track graph before treating a solution as a comparison.
    coverage = np.asarray([len(x) for x in obs])
    reachable = {0}
    for _ in initial:
        for ids, _, _ in tracks:
            if not reachable.isdisjoint(ids):
                reachable.update(ids)
        if len(reachable) == len(initial):
            break
    if not (len(reachable) == len(initial) and min(coverage) >= 3):
        return None, dict(reason="insufficient connected multiview observations", coverage=coverage.tolist())
    rec = colmap.Reconstruction()
    rec.add_camera(colmap.Camera(camera_id=1, model="PINHOLE", width=size[0], height=size[1],
                                 params=[K[0, 0], K[1, 1], K[0, 2] + 0.5, K[1, 2] + 0.5]))
    cfg = colmap.BundleAdjustmentConfig()
    for i, xy in enumerate(obs, 1):
        T = extr[i - 1]
        cam = colmap.Rigid3d(colmap.Rotation3d(T[:3, :3]), T[:3, 3])
        rec.add_image(colmap.Image(id=i, name=str(i), camera_id=1, cam_from_world=cam, keypoints=np.asarray(xy)))
        rec.register_image(i)
        cfg.add_image(i)
    for xyz, track in locations:
        rec.add_point3D(xyz, track)
    cfg.set_constant_cam_intrinsics(1)
    cfg.set_constant_cam_pose(1)
    gauge = int(np.argmax(np.linalg.norm(relative[:, :3, 3], axis=1)))
    cfg.set_constant_cam_positions(gauge + 1, [int(np.argmax(np.abs(extr[gauge, :3, 3])))])
    opt = colmap.BundleAdjustmentOptions()
    opt.loss_function_type = colmap.LossFunctionType.CAUCHY
    opt.loss_function_scale = loss_scale
    if not colmap.BundleAdjuster(opt, cfg).solve(rec):
        return None, dict(reason="bundle solver failed", coverage=coverage.tolist())
    solution = []
    for i in range(len(initial)):
        w2c = np.eye(4)
        w2c[:3] = rec.images[i + 1].cam_from_world.matrix()
        solution.append(first @ np.linalg.inv(w2c))
    return np.asarray(solution), dict(tracks=len(tracks), coverage=coverage.tolist(), scale_anchor_index=gauge)


def soft_bundle(initial, warm, K, tracks, loss_scale, max_nfev):
    from scipy.optimize import least_squares
    from scipy.sparse import lil_matrix
    from scipy.spatial.transform import Rotation

    # The first camera fixes the reference frame. Scale stays tied to the input
    # trajectory through position priors, expressed in median-baseline units.
    frame_count = len(initial)
    baseline = np.median(np.linalg.norm(np.diff(initial[:, :3, 3], axis=0), axis=1))
    origin = initial[0, :3, 3]
    centres = (initial[:, :3, 3] - origin) / baseline
    rotations = initial[:, :3, :3]
    camera = np.concatenate([track[0] for track in tracks])
    observed = np.concatenate([track[1] for track in tracks])
    point = np.repeat(np.arange(len(tracks)), [len(track[0]) for track in tracks])
    landmarks = (np.stack([track[2] for track in tracks]) - origin) / baseline
    pose_dim = 6 * (frame_count - 1)
    prior = np.array([loss_scale / np.deg2rad(1)] * 3 + [loss_scale / 0.1] * 3)

    def residual(params):
        offsets = params[:pose_dim].reshape(-1, 6)
        delta = np.vstack((np.zeros(6), offsets))
        orient = rotations @ Rotation.from_rotvec(delta[:, :3]).as_matrix()
        displacement = params[pose_dim:].reshape(-1, 3)[point] - (centres + delta[:, 3:])[camera]
        projected = np.einsum("oij,oi->oj", orient[camera], displacement) @ K.T
        xy = projected[:, :2] / projected[:, 2, None].clip(1e-6)
        return np.r_[(xy - observed).ravel(), (offsets * prior).ravel()]

    num_image_residuals = 2 * len(camera)
    sparsity = lil_matrix((num_image_residuals + pose_dim, pose_dim + landmarks.size), dtype=np.int8)
    rows = np.repeat(np.arange(num_image_residuals), 3)
    cols = (pose_dim + 3 * point[:, None] + np.arange(3)).repeat(2, axis=0).ravel()
    sparsity[rows, cols] = 1
    rows = np.flatnonzero(np.repeat(camera > 0, 2))
    cols = ((camera[rows // 2, None] - 1) * 6 + np.arange(6)).ravel()
    sparsity[np.repeat(rows, 6), cols] = 1
    diagonal = np.arange(pose_dim)
    sparsity[num_image_residuals + diagonal, diagonal] = 1
    warm_angles = Rotation.from_matrix(np.swapaxes(rotations, 1, 2) @ warm[:, :3, :3]).as_rotvec()
    warm_centres = (warm[:, :3, 3] - initial[:, :3, 3]) / baseline
    parameters = np.r_[np.column_stack((warm_angles, warm_centres))[1:].ravel(), landmarks.ravel()]
    start = np.abs(residual(parameters))
    start_cost = np.where(start <= loss_scale, start**2 / 2, loss_scale * (start - loss_scale / 2)).sum()
    solved = least_squares(residual, parameters, loss="huber", f_scale=loss_scale, x_scale="jac",
                           jac_sparsity=sparsity.tocsr(), max_nfev=max_nfev, ftol=1e-5)
    if not np.isfinite(solved.x).all() or not solved.cost < start_cost:
        raise RuntimeError(solved.message)
    delta = np.vstack((np.zeros(6), solved.x[:pose_dim].reshape(-1, 6)))
    result = initial.copy()
    result[:, :3, :3] = rotations @ Rotation.from_rotvec(delta[:, :3]).as_matrix()
    result[:, :3, 3] += delta[:, 3:] * baseline
    return result, dict(tracks=len(tracks), nfev=solved.nfev, converged=bool(solved.success),
                        initial_cost=float(start_cost), cost=float(solved.cost),
                        max_pose_change=float(np.abs(solved.x[:pose_dim] - parameters[:pose_dim]).max()),
                        message=solved.message)


def fit(output, max_nfev, source_cache):
    import cv2

    if (output / "proposal.json").exists() or (output / "net_ba.pt").exists():
        raise FileExistsError("Choose a fresh BA output directory")
    output.mkdir(parents=True, exist_ok=True)
    scene_dir = ROOT / "data/scenes" / LOCAL_SCENE
    meta = read(scene_dir / "scene.json")
    ids = meta["splits"]["sparse_train"]
    files = [scene_dir / "images" / meta["frames"][i]["file"] for i in ids]
    # Our legacy o_rep archive stores NumPy arrays alongside tensors.
    cache = torch.load(source_cache, map_location="cpu", weights_only=False)
    assert cache["backbone"] == "omega" and [file.name for file in files] == cache["paths"]
    assert len(ids) == 20 and not set(ids).intersection(meta["splits"]["test"])
    w2c = np.broadcast_to(np.eye(4), (len(ids), 4, 4)).copy()
    w2c[:, :3] = cache["extrinsic"]
    initial = np.linalg.inv(w2c)
    K = np.asarray(meta["K"])
    design = dict(size=[meta["width"], meta["height"]], match_hops=[1, 2, 3],
                  max_points=4096, max_pair_matches=1000, fit_long_side=1024, seed=0,
                  match_px_threshold=1.5, min_parallax_deg=0.5, track_max_initial_error_px=8,
                  loss_scale_px=2)
    images = [Image.open(path).convert("RGB") for path in files]
    assert all(image.size == tuple(design["size"]) for image in images)
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    torch.manual_seed(0)
    scale = min(1, design["fit_long_side"] / max(design["size"]))
    pairs = matched_pixels(images, design)
    tracks, track_stats = triangulated_tracks(pairs, initial, K, scale, design)
    solution, solver = bundle(initial, K, design["size"], tracks, design["loss_scale_px"] / scale)
    if solution is None:
        raise RuntimeError(solver)
    cache["extrinsic"] = np.linalg.inv(solution)[:, :3].astype(cache["extrinsic"].dtype)
    temp = output / "net_ba.tmp"
    torch.save(cache, temp)
    temp.replace(output / "net_ba.pt")
    warm_tracks, _ = triangulated_tracks(pairs, solution, K, scale, design)
    anchored, anchored_info = soft_bundle(initial, solution, K, warm_tracks, design["loss_scale_px"] / scale, max_nfev)
    cache["extrinsic"] = np.linalg.inv(anchored)[:, :3].astype(cache["extrinsic"].dtype)
    temp = output / "net_soft_ba.tmp"
    torch.save(cache, temp)
    temp.replace(output / "net_soft_ba.pt")
    write(output / "proposal.json", dict(
        inputs=[dict(id=i, path=str(path), sha256=sha(path)) for i, path in zip(ids, files)],
        K=K.tolist(), design=design, source_cache_sha=sha(source_cache), ba_cache_sha=sha(output / "net_ba.pt"),
        source_c2w=initial.tolist(), ba_c2w=solution.tolist(), matched_pairs=len(pairs), solver=solver,
        soft_ba_c2w=anchored.tolist(), soft_solver=anchored_info, soft_ba_cache_sha=sha(output / "net_soft_ba.pt"),
        track_stats=track_stats, peak_reserved_mib=torch.cuda.max_memory_reserved() / 1024**2))


def score(output):
    proposal = read(output / "proposal.json")
    ids = [row["id"] for row in proposal["inputs"]]
    metadata = load_scene(LOCAL_SCENE)
    assert ids == metadata["splits"]["sparse_train"]
    ground_truth = metadata["c2w"][ids, :3, 3]
    result = {}
    for branch in ("source_c2w", "ba_c2w", "soft_ba_c2w"):
        estimates = np.asarray(proposal[branch])[:, :3, 3]
        scale, rotation, position = umeyama(estimates, ground_truth)
        aligned = scale * estimates @ rotation.T + position
        distances = np.linalg.norm(np.diff(aligned, axis=0), axis=1)
        truth = np.linalg.norm(np.diff(ground_truth, axis=0), axis=1)
        result[branch] = dict(center_rmse=float(np.sqrt(np.mean(np.sum(
            (aligned-ground_truth)**2, axis=1)))),
                              step_length_rmse=float(np.sqrt(np.mean((distances-truth)**2))))
    write(output / "local_pose_scores.json", result)
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "score"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--cache", type=Path, default=SOURCE_CACHE)
    parser.add_argument("--max-nfev", type=int, default=100)
    args = parser.parse_args()
    if args.stage == "fit":
        fit(args.output, args.max_nfev, args.cache)
    else:
        score(args.output)
