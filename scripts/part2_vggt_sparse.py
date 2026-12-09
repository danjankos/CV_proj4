"""Part 2, alternative unposed pipeline: VGGT feed-forward on the sparse frames only
(no poses given), then 3DGS on those frames.

Output has the same format as part2_s3po_run.py (outputs/part2/<scene>/<tag>/recon.json
+ ply), so part2_eval.py and part3_loop.py --source <tag> work unchanged.
Uncalibrated: VGGT's poses and depth are only consistent with its *own* focal length
(on re10k_1 it is 21% too long), so training and evaluation use VGGT's estimated
intrinsics (stored as "K" in recon.json; gs_eval/part3 pick it up). S3PO-GS, a calibrated
SLAM system, uses the GT intrinsics instead.

Sparse-view recipe (--init all, --depth_weight, --dropout, --exposure, --pose_lr): initial
points from every pixel (not only confident ones, which on dl3dv_2 leaves the background
empty), VGGT inverse depth as a training prior, DropGaussian, per-view exposure and joint
pose refinement. The inverse-depth priors are saved to priors.npz for part3_loop.py.
--mono <model>: a monocular inverse depth (mono_depth.py, sharper and at the training resolution)
aligned per view to VGGT's inverse depth (confidence-weighted affine least squares, worst 20%
residuals trimmed) replaces VGGT's as the prior (--prior mono / mono_w) and/or as the depth
the initial points are back-projected from (--init_depth mono); VGGT still gives poses, focal
length and the scale of every view.
--backbone omega: VGGT-Omega (1B-512 checkpoint, part1_vggt.omega_infer) gives the poses, focal, depth
and confidence instead of VGGT; everything downstream is unchanged.
Run in env/activate_cv3d.sh.
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from common import ROOT, file_sha256, load_scene, pose_errors, write_json
from gs_eval import eval_scale, load_gt_image, scaled_K
from gs_trainer import View, camera_extent, train
from mono_depth import align_inv
from part1_vggt import omega_infer, vggt_infer
from scene.gaussian_model import GaussianModel  # noqa: E402  (3DGS on sys.path via gs_eval)
from utils.graphics_utils import BasicPointCloud  # noqa: E402
from vggt.utils.geometry import unproject_depth_map_to_point_map  # noqa: E402


@torch.no_grad()
def views_seeing(pts, depth, w2c, K, inside, tol=0.1):
    """For every pixel's back-projected point (pts: S x H x W x 3), the number of views whose network depth map sees it
    (projects inside the view's image, depth within tol): S x H x W, >= 1 (its own view)."""
    S, H, W = depth.shape
    P = torch.from_numpy(pts.reshape(-1, 3)).double().cuda()
    n = torch.zeros(len(P), device="cuda")
    for t in range(S):
        q = P @ torch.from_numpy(w2c[t, :, :3]).double().cuda().T + torch.from_numpy(w2c[t, :, 3]).double().cuda()
        z = q[:, 2]
        ui = (K[t, 0, 0] * q[:, 0] / z.clamp_min(1e-9) + K[t, 0, 2]).round().long()
        vi = (K[t, 1, 1] * q[:, 1] / z.clamp_min(1e-9) + K[t, 1, 2]).round().long()
        ok = (z > 0) & (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
        ui, vi = ui.clamp(0, W - 1), vi.clamp(0, H - 1)
        d = torch.from_numpy(depth[t]).double().cuda()[vi, ui]
        ok &= torch.from_numpy(inside[t]).cuda()[vi, ui] & ((z - d).abs() < tol * d)
        n += ok
    return n.clamp_min(1).reshape(S, H, W).cpu().numpy()


def skirt_points(r, Kin, c2w, frac, band=0.1, seed=0, unseen=False):  # noqa: C901
    """Near ground below each input's bottom edge, from the inputs alone: a RANSAC plane (normal within 45 deg of the camera's down axis,
    inliers within 2% of the median depth, >= 60% inliers) through the back-projected bottom `band` of the image, intersected with the rays
    of `frac` x image height virtual rows below the edge (network resolution); colour of the bottom image row in the same column.
    unseen: keep only points no other input observes: a point is dropped if it projects inside another input's image (coords) in front of
    the camera and not behind that input's network depth by > 10% (seen there, or floating in front of what it sees).
    Returns world points, colours, the number of views with a plane and each point's view index."""
    rng = np.random.default_rng(seed)
    xs, cs, vs_, n_ok = [], [], [], 0
    for k, c in enumerate(r["coords"].numpy().astype(int)):
        x1, y1, x2, y2 = c[:4]
        h, K = y2 - y1, Kin[k]
        vs, us = np.mgrid[y2 - max(2, int(band * h)):y2, x1:x2]
        z = r["depth"][k, vs, us, 0]
        P = np.stack([(us - K[0, 2]) / K[0, 0] * z, (vs - K[1, 2]) / K[1, 1] * z, z], -1).reshape(-1, 3)[z.reshape(-1) > 0]
        if len(P) < 50:
            continue
        tol, best, best_n = 0.02 * np.median(P[:, 2]), None, 0
        for _ in range(200):
            a, b, e = P[rng.choice(len(P), 3, replace=False)]
            nrm = np.cross(b - a, e - a)
            if np.linalg.norm(nrm) < 1e-12:
                continue
            nrm = nrm / np.linalg.norm(nrm)
            nrm = nrm if nrm[1] > 0 else -nrm
            if nrm[1] < np.cos(np.radians(45)):
                continue
            k_in = int((np.abs(P @ nrm - nrm @ a) < tol).sum())
            if k_in > best_n:
                best, best_n = (nrm, float(nrm @ a)), k_in
        if best is None or best_n < 0.6 * len(P) or best[1] <= 0:
            continue
        nrm, dist = best
        vv, uu = np.mgrid[y2:y2 + int(frac * h), x1:x2]
        ray = np.stack([(uu - K[0, 2]) / K[0, 0], (vv - K[1, 2]) / K[1, 1], np.ones(uu.shape)], -1).reshape(-1, 3)
        t = dist / np.maximum(ray @ nrm, 1e-9)
        ok = (ray @ nrm > 1e-6) & (t > 0) & (t < np.median(P[:, 2]))
        X = ray[ok] * t[ok, None]
        Xw = X @ c2w[k][:3, :3].T + c2w[k][:3, 3]
        cc = r["images"][k].numpy()[:, y2 - 1, uu.reshape(-1)[ok]].T
        if unseen:
            keep = np.ones(len(Xw), bool)
            for j, cj in enumerate(r["coords"].numpy().astype(int)):
                if j == k:
                    continue
                q = Xw @ r["extrinsic"][j][:, :3].T + r["extrinsic"][j][:, 3]
                zj = q[:, 2]
                uj = np.round(Kin[j][0, 0] * q[:, 0] / np.maximum(zj, 1e-9) + Kin[j][0, 2]).astype(int)
                vj = np.round(Kin[j][1, 1] * q[:, 1] / np.maximum(zj, 1e-9) + Kin[j][1, 2]).astype(int)
                ins = (zj > 0) & (uj >= cj[0]) & (uj < cj[2]) & (vj >= cj[1]) & (vj < cj[3])
                dj = np.zeros(len(Xw)); dj[ins] = r["depth"][j, vj[ins], uj[ins], 0]
                keep &= ~(ins & (zj < 1.1 * dj))
            Xw, cc = Xw[keep], cc[keep]
        xs.append(Xw)
        cs.append(cc)
        vs_.append(np.full(len(Xw), k))
        n_ok += 1
    if not xs:
        return np.zeros((0, 3)), np.zeros((0, 3)), 0, np.zeros(0, int)
    return np.concatenate(xs), np.concatenate(cs), n_ok, np.concatenate(vs_)


def skirt_holes(sk_x, sk_v, pts, mask, c2w, Kin, coords, ts=(0.25, 0.5, 0.75), cell=8):
    """Keep the skirt points of inputs a, a+1 that fall into the empty cells (cell x cell px) of a camera interpolated between them
    (part3_loop.interp_pose, t in ts), where empty = no back-projected input pixel (pts[mask], all inputs) projects; inputs only."""
    from part3_loop import interp_pose
    P = pts[mask].reshape(-1, 3).astype(np.float32)
    keep = np.zeros(len(sk_x), bool)
    for a in range(len(c2w) - 1):
        x1, y1, x2, y2 = coords[a][:4]
        Hc, Wc = (y2 - y1 + cell - 1) // cell, (x2 - x1 + cell - 1) // cell
        cand = np.flatnonzero((sk_v == a) | (sk_v == a + 1))
        for t in ts:
            w2c = np.linalg.inv(interp_pose(c2w[a], c2w[a + 1], t)).astype(np.float32)
            def cells(X):
                q = X @ w2c[:3, :3].T + w2c[:3, 3]
                z = np.maximum(q[:, 2], 1e-9)
                u = (Kin[a][0, 0] * q[:, 0] / z + Kin[a][0, 2] - x1) // cell
                v = (Kin[a][1, 1] * q[:, 1] / z + Kin[a][1, 2] - y1) // cell
                ok = (q[:, 2] > 0) & (u >= 0) & (u < Wc) & (v >= 0) & (v < Hc)
                return ok, v.astype(np.int64), u.astype(np.int64)
            ok, v, u = cells(P)
            occ = np.zeros((Hc, Wc), bool); occ[v[ok], u[ok]] = True
            ok, v, u = cells(sk_x[cand].astype(np.float32))
            hit = np.zeros(len(cand), bool); hit[ok] = ~occ[v[ok], u[ok]]
            keep[cand[hit]] = True
    return keep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene")
    ap.add_argument("--iters", type=int, default=7000)
    ap.add_argument("--conf_thres", type=float, default=5.0)
    ap.add_argument("--max_points", type=int, default=100000)
    ap.add_argument("--no_densify", action="store_true",
                    help="sparse-view recipe (as InstantSplat): keep the dense VGGT points, no densification")
    ap.add_argument("--init", choices=["conf", "all"], default="conf",
                    help="conf: pixels with conf >= conf_thres; all: every pixel above a per-view conf quantile")
    ap.add_argument("--min_conf_q", type=float, default=0.05, help="--init all: drop this conf quantile per view")
    ap.add_argument("--init_balance", action="store_true",
                    help="subsample the initial points with probability 1 / (#views that see the point), so content few "
                         "views see (near field at the image sides of forward-moving cameras) gets the same per-pixel "
                         "density as content every view shares")
    ap.add_argument("--skirt", type=float, default=0.0,
                    help="add extrapolated near-ground points below each input's bottom edge (skirt_points, this fraction of the image "
                         "height), at most 10%% of --max_points, replacing random initial points (the total stays the same)")
    ap.add_argument("--skirt_mode", choices=["all", "unseen", "holes"], default="all",
                    help="--skirt: all candidates; unseen: only those no other input observes; holes: only those in the empty cells of "
                         "cameras interpolated between consecutive inputs (skirt_holes)")
    ap.add_argument("--sh", type=int, default=0)
    ap.add_argument("--depth_weight", type=float, default=0.0)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--exposure", action="store_true")
    ap.add_argument("--pose_lr", type=float, default=0.0)
    ap.add_argument("--mono", default=None, help="outputs/mono_depth/<scene>/<MONO>.npz from mono_depth.py")
    ap.add_argument("--prior", choices=["vggt", "mono", "mono_w"], default="vggt",
                    help="mono: aligned mono inverse depth, weight 1; mono_w: weighted by VGGT's relative confidence")
    ap.add_argument("--init_depth", choices=["vggt", "mono"], default="vggt")
    ap.add_argument("--agreement_depth", default=None,
                    help="NPZ of independent sparse inverse depths with ids and invdepth. Filter initial depth points "
                         "and downweight training depths where the aligned models disagree.")
    ap.add_argument("--backbone", choices=["vggt", "omega"], default="vggt",
                    help="omega: VGGT-Omega 1B-512 (balanced ~512^2 input, no padding) instead of VGGT")
    ap.add_argument("--known_K", action="store_true",
                    help="calibrated: the dataset intrinsics (as S3PO-GS / BRPO) replace the network focal for the initial "
                         "points, training and evaluation; poses and depth still come from the network")
    ap.add_argument("--tag", default="vggt_sparse")
    ap.add_argument("--net_cache", default=None,
                    help="network outputs file: loaded if it exists, else written after inference (run the network on "
                         "one machine, the 3DGS fit on another, e.g. VGGT-Omega on dd and the fits on DiamondHill)")
    ap.add_argument("--net_only", action="store_true", help="stop after writing --net_cache")
    ap.add_argument("--protocol", default=None)
    ap.add_argument("--holdout", type=int, default=None,
                    help="leave this sparse input out entirely (network and 3DGS see the other inputs only); "
                         "make_loo_pairs.py renders it to build self-supervised Difix pairs")
    args = ap.parse_args()
    np.random.seed(0)
    torch.manual_seed(0)

    meta = load_scene(args.scene, args.protocol)
    if args.protocol and (args.holdout is not None or not args.tag.startswith("adagsA_") or os.path.basename(args.tag) != args.tag):
        raise ValueError("Protocol training needs an isolated tag and the complete registered input set")
    ids = [i for i in meta["splits"]["sparse_train"] if i != args.holdout]
    assert args.holdout is None or len(ids) == len(meta["splits"]["sparse_train"]) - 1, "--holdout must be a sparse input"
    paths = [os.path.join(meta["image_dir"], meta["names"][i]) for i in ids]
    out = os.path.join(ROOT, "outputs", "part2", args.scene, args.tag)
    if args.protocol and os.path.exists(out) and os.listdir(out):
        raise FileExistsError("Protocol Part2 output already contains artifacts")
    os.makedirs(out, exist_ok=True)
    contract = None
    if args.protocol:
        from part1_vggt import OMEGA_WEIGHTS, WEIGHTS
        contract = dict(protocol_sha256=meta["protocol"]["sha256"], input_ids=ids,
                        input_hashes=[file_sha256(p) for p in paths], backbone=args.backbone,
                        preprocessing_sha256=file_sha256(os.path.join(ROOT, "scripts", "part1_vggt.py")),
                        weights_sha256=file_sha256(OMEGA_WEIGHTS if args.backbone == "omega" else WEIGHTS),
                        known_K=meta["K"] if args.known_K else None)
    if args.net_cache and os.path.exists(args.net_cache):
        r = torch.load(args.net_cache, map_location="cpu", weights_only=bool(args.protocol))
        assert r["paths"] == [os.path.basename(p) for p in paths], "net cache built for other inputs"
        if args.protocol:
            if r.get("contract") != contract:
                raise ValueError("Network cache protocol/input/backbone/preprocessing mismatch")
            for key in ("extrinsic", "intrinsic", "depth", "conf"):
                r[key] = r[key].numpy()
    else:
        r = vggt_infer(paths) if args.backbone == "vggt" else omega_infer(paths)
        if args.net_cache:
            os.makedirs(os.path.dirname(os.path.abspath(args.net_cache)), exist_ok=True)
            saved = dict(r, paths=[os.path.basename(p) for p in paths], backbone=args.backbone)
            if args.protocol:
                saved = {k: torch.from_numpy(v) if isinstance(v, np.ndarray) else v for k, v in saved.items()}
                saved["contract"] = contract
            if args.protocol:
                temporary = args.net_cache + f".{os.getpid()}.tmp"
                torch.save(saved, temporary)
                os.link(temporary, args.net_cache)
                os.unlink(temporary)
            else:
                torch.save(saved, args.net_cache)
    if args.net_only:
        return
    w2c = np.tile(np.eye(4), (len(ids), 1, 1))
    w2c[:, :3, :4] = r["extrinsic"]
    c2w = np.linalg.inv(w2c)

    # initial points: VGGT depth back-projected with VGGT's intrinsics, padding removed
    # (--known_K: with the dataset intrinsics mapped to the network input: resize + padding offset)
    Kin = r["intrinsic"]
    if args.known_K:
        c = r["coords"].numpy().astype(np.float64)
        sx, sy = (c[:, 2] - c[:, 0]) / c[:, 4], (c[:, 3] - c[:, 1]) / c[:, 5]
        Kg = np.array(meta["K"], dtype=np.float64)
        Kin = np.zeros_like(r["intrinsic"])
        Kin[:, 0, 0], Kin[:, 1, 1] = Kg[0, 0] * sx, Kg[1, 1] * sy
        Kin[:, 0, 2], Kin[:, 1, 2], Kin[:, 2, 2] = Kg[0, 2] * sx + c[:, 0], Kg[1, 2] * sy + c[:, 1], 1.0
    pts = unproject_depth_map_to_point_map(r["depth"], r["extrinsic"], Kin)
    rgb = r["images"].numpy().transpose(0, 2, 3, 1)
    S, H5, W5 = pts.shape[:3]
    v, u = np.mgrid[:H5, :W5]
    inside = np.stack([(u >= c[0]) & (u < c[2]) & (v >= c[1]) & (v < c[3]) for c in r["coords"].numpy()])
    if args.init == "all":
        q = np.stack([np.quantile(c[m], args.min_conf_q) for c, m in zip(r["conf"], inside)])
        mask = (r["conf"] >= q[:, None, None]) & inside
        point_rule = f"all_q{args.min_conf_q}"
    else:
        mask = (r["conf"] >= args.conf_thres) & inside
        point_rule = f"conf>={args.conf_thres}"
    agreement = None
    if args.agreement_depth:
        with np.load(args.agreement_depth) as archive:
            assert list(archive["ids"]) == ids
            independent = archive["invdepth"]
        scale = eval_scale(meta)
        assert independent.shape == (len(ids), round(meta["height"] * scale), round(meta["width"] * scale))
        assert np.isfinite(independent).all() and (independent >= 0).all()
        agreement = np.zeros_like(mask)
        for j, coords in enumerate(r["coords"].numpy().astype(int)):
            x1, y1, x2, y2 = coords[:4]
            d = torch.from_numpy(r["depth"][j, y1:y2, x1:x2, 0]).float().cuda()
            inv = torch.where(d > 1e-6, d.clamp_min(1e-6).reciprocal(), 0.)
            weights = torch.from_numpy(r["conf"][j, y1:y2, x1:x2]).float().cuda()
            mono = F.interpolate(torch.from_numpy(independent[j]).cuda()[None, None], d.shape,
                                 mode="bilinear", align_corners=False)[0, 0]
            aligned, _ = align_inv(mono, inv, weights)
            agreement[j, y1:y2, x1:x2] = ((inv > 0) & (aligned > 0) & ((aligned - inv).abs() <= .15 * inv)).cpu()
        mask &= agreement
        point_rule += "_depthagree15"
    sel = np.flatnonzero(mask)
    if args.init == "conf" and len(sel) < args.max_points // 10:
        # wide-baseline sparse views give low VGGT confidence (dl3dv_2: 1 pixel >= 5);
        # fall back to the most confident pixels
        cand = np.flatnonzero(inside if agreement is None else (inside & agreement))
        sel = cand[np.argsort(-r["conf"].reshape(-1)[cand])[: args.max_points]]
        point_rule = f"top{args.max_points}_conf"
    if args.init_balance:
        nview = views_seeing(pts, r["depth"][..., 0], r["extrinsic"], Kin, inside).reshape(-1)
        point_rule += "_bal"
    if len(sel) > args.max_points:
        if args.init_balance:  # weighted sampling without replacement (Efraimidis-Spirakis keys log(u) / w)
            keys = np.log(np.random.rand(len(sel))) * nview[sel]
            pick = sel[np.argpartition(-keys, args.max_points)[: args.max_points]]
            print(f"init_balance: candidates seen by <= 2 views {np.mean(nview[sel] <= 2):.3f} -> kept "
                  f"{np.mean(nview[pick] <= 2):.3f}, mean #views {nview[sel].mean():.2f} -> {nview[pick].mean():.2f}")
            sel = pick
        else:
            sel = np.random.choice(sel, args.max_points, replace=False)
    xyz, col = pts.reshape(-1, 3)[sel], rgb.reshape(-1, 3)[sel]
    skirt_stats = None
    if args.skirt > 0:
        sk_x, sk_c, n_views, sk_v = skirt_points(r, Kin, c2w, args.skirt, unseen=args.skirt_mode == "unseen")
        n_cand = len(sk_x)
        if args.skirt_mode == "holes":
            hk = skirt_holes(sk_x, sk_v, pts, mask, c2w, Kin, r["coords"].numpy().astype(int))
            sk_x, sk_c = sk_x[hk], sk_c[hk]
        n_sk = min(len(sk_x), int(0.1 * args.max_points))
        rs = np.random.default_rng(1)  # separate stream: the main selection above is unchanged
        if n_sk:
            pick = rs.choice(len(sk_x), n_sk, replace=False)
            keep = rs.choice(len(xyz), min(len(xyz), args.max_points - n_sk), replace=False)
            xyz, col = np.concatenate([xyz[keep], sk_x[pick]]), np.concatenate([col[keep], sk_c[pick]])
        skirt_stats = dict(mode=args.skirt_mode, views_with_plane=n_views, candidates=int(n_cand), kept=int(len(sk_x)), added=int(n_sk))
        point_rule += f"_skirt{args.skirt}" + {"all": "", "unseen": "u", "holes": "h"}[args.skirt_mode]
        print("skirt:", skirt_stats)

    # VGGT focal (518-px padded square) -> original pixels; principal point at the image centre
    coords = r["coords"].numpy()
    if args.backbone == "vggt":
        max_dim = np.maximum(coords[:, 4], coords[:, 5])
        f = float(np.mean((r["intrinsic"][:, 0, 0] + r["intrinsic"][:, 1, 1]) / 2 * max_dim / 518.0))
    else:  # VGGT-Omega: aspect-preserving resize of the (padded) frame, the image at coords[:, :4]
        f = float(np.mean((r["intrinsic"][:, 0, 0] * coords[:, 4] / (coords[:, 2] - coords[:, 0])
                           + r["intrinsic"][:, 1, 1] * coords[:, 5] / (coords[:, 3] - coords[:, 1])) / 2))
    K_est = np.array([[f, 0, meta["width"] / 2], [0, f, meta["height"] / 2], [0, 0, 1.0]])
    if args.known_K:
        K_est = np.array(meta["K"], dtype=np.float64)
    scale = eval_scale(meta)
    K = scaled_K(meta, scale, K_est)
    W, Hh = round(meta["width"] * scale), round(meta["height"] * scale)
    # VGGT inverse depth at the training resolution (crop away the square padding), weight =
    # confidence relative to the view's median, capped at 1
    invd, invw = [], []
    for k, c in enumerate(coords.astype(int)):
        x1, y1, x2, y2 = c[:4]
        d = torch.from_numpy(r["depth"][k, y1:y2, x1:x2, 0])[None, None].float()
        cf = torch.from_numpy(r["conf"][k, y1:y2, x1:x2])[None, None].float()
        d = F.interpolate(d, (Hh, W), mode="bilinear", align_corners=False)[0, 0]
        cf = F.interpolate(cf, (Hh, W), mode="bilinear", align_corners=False)[0, 0]
        invd.append(torch.where(d > 1e-6, 1.0 / d.clamp_min(1e-6), torch.zeros_like(d)))
        weight = (cf / cf.median()).clamp(max=1.0)
        if agreement is not None:
            support = torch.from_numpy(agreement[k, y1:y2, x1:x2]).float()[None, None]
            support = F.interpolate(support, (Hh, W), mode="nearest")[0, 0]
            weight *= .15 + .85 * support
        invw.append(weight)
    mono_stats = None
    if args.mono:
        mz = np.load(os.path.join(ROOT, "outputs", "mono_depth", args.scene, args.mono + ".npz"))
        mono = dict(zip(mz["ids"].tolist(), mz["invdepth"]))
        aligned, mono_stats = zip(*[align_inv(torch.from_numpy(mono[i]).float(), d, w)
                                    for i, d, w in zip(ids, invd, invw)])
        if args.init_depth == "mono":
            # back-project the aligned mono depth at the training resolution with VGGT's cameras;
            # pixels beyond VGGT's depth range (sky: mono disparity ~ 0) keep VGGT's depth
            vv, uu = torch.meshgrid(torch.arange(Hh).float(), torch.arange(W).float(), indexing="ij")
            pts_m, col_m = [], []
            for k, (al, d, cw) in enumerate(zip(aligned, invd, c2w)):
                cf = F.interpolate(torch.from_numpy(r["conf"][k][None, None]).float()[..., int(coords[k, 1]):int(coords[k, 3]),
                                   int(coords[k, 0]):int(coords[k, 2])], (Hh, W), mode="bilinear", align_corners=False)[0, 0]
                inv = torch.where(al >= torch.quantile(d[d > 0], 0.01), al, d)
                z = 1.0 / inv.clamp_min(1e-6)
                ok = (inv > 0) & (cf >= torch.quantile(cf, args.min_conf_q))
                pc = torch.stack([(uu - K[0, 2]) / K[0, 0] * z, (vv - K[1, 2]) / K[1, 1] * z, z], -1)[ok].double().numpy()
                pts_m.append(pc @ cw[:3, :3].T + cw[:3, 3])
                col_m.append(load_gt_image(meta, ids[k], scale).permute(1, 2, 0).cpu()[ok].numpy())
            xyz, col = np.concatenate(pts_m), np.concatenate(col_m)
            if len(xyz) > args.max_points:
                pick = np.random.choice(len(xyz), args.max_points, replace=False)
                xyz, col = xyz[pick], col[pick]
            point_rule += "_monodepth"
        if args.prior != "vggt":
            invw = [w if args.prior == "mono_w" else torch.ones_like(w) for w in invw]
            invd = list(aligned)
    np.savez_compressed(os.path.join(out, "priors.npz"), ids=np.array(ids), invdepth=torch.stack(invd).numpy(),
                        weight=torch.stack(invw).numpy())
    views = [View(f"real_{i:05d}", c, K, W, Hh, load_gt_image(meta, i, scale), invdepth=dv.cuda(), invdepth_w=wv.cuda())
             for i, c, dv, wv in zip(ids, c2w, invd, invw)]
    extent = camera_extent(views)
    g = GaussianModel(args.sh)
    g.create_from_pcd(BasicPointCloud(points=xyz, colors=col, normals=np.zeros_like(xyz)), [], extent)
    t = time.time()
    refined = train(g, views, args.iters, extent, log=print, densify=not args.no_densify,
                    depth_weight=args.depth_weight, dropout=args.dropout, exposure=args.exposure, pose_lr=args.pose_lr)
    train_s = time.time() - t
    c2w_vggt = c2w.copy()
    if refined is not None:
        c2w = np.stack([refined[v.name] for v in views])
    ply = os.path.join(out, "point_cloud", "point_cloud.ply")
    g.save_ply(ply)

    est = {i: c for i, c in zip(ids, c2w)}
    rec = dict(scene=args.scene, mode="sparse", tag=args.tag, n_input=len(ids), n_tracked=len(ids), keyframes=ids,
               slam_time_s=r["timing"]["network_s"], train_time_s=train_s, vggt_timing=r["timing"],
               n_init_points=int(len(xyz)), point_rule=point_rule, mono_align=mono_stats, skirt=skirt_stats, ply=os.path.relpath(ply, ROOT), K=K_est.tolist(),
               focal_err=abs(f / meta["K"][0][0] - 1),
               pose=pose_errors(c2w, meta["c2w"][ids]), pose_vggt=pose_errors(c2w_vggt, meta["c2w"][ids]),
               settings=vars(args).copy(), c2w={str(i): est[i].tolist() for i in ids})
    if agreement is None:
        rec["settings"].pop("agreement_depth")
    else:
        rec["depth_agreement"] = dict(sha256=file_sha256(args.agreement_depth),
                                      input_fractions=(agreement.sum((1, 2)) / inside.sum((1, 2))).tolist())
    if args.protocol:
        rec["protocol"] = dict(sha256=meta["protocol"]["sha256"], network_contract=contract)
    write_json(os.path.join(out, "recon.json"), rec)
    print(json.dumps({k: rec[k] for k in ("scene", "tag", "n_input", "slam_time_s", "train_time_s", "pose")}))


if __name__ == "__main__":
    main()
