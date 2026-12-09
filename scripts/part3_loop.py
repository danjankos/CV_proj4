"""Part 3: closed-loop generative reconstruction (Route A, image-diffusion restoration).

Start: the Part 2 sparse reconstruction (S3PO-GS Gaussians + estimated poses of the
sparse input frames; no GT poses are used for training).
Round 0: fine-tune on the real sparse views only.
Round r >= 1:
  1. view selection   - poses interpolated between consecutive sparse inputs
                        (r=1: t=1/2; r=2: t=1/4, 3/4; r=3: t=1/8..7/8), SLERP + lerp;
                        --extrap: also t = 1.5 (r=1), 1.25 (r=2) past the last input;
  2. generation       - render every pseudo pose with the current model, restore it
                        with Difix (reference = nearest real input view; --bidir: restore
                        once per neighbouring real view and blend the two results per pixel
                        by how well each neighbour explains the pixel, cf. BRPO);
                        ablations --restorer identity (target = the render itself) / warp
                        (the neighbouring real images reprojected through the rendered depth) /
                        hybrid (warp where a real neighbour sees the pixel, Difix elsewhere);
  3. fusion           - optional per-pixel confidence from geometric consistency:
                        unproject the pseudo view with its rendered depth, reproject into
                        the two neighbouring real views (z-test against their rendered
                        depth), compare colours; unseen pixels get a fixed low weight;
  3b. geometry        - --geo omega: the restored pseudo views go back through VGGT-Omega
                        with their neighbouring real views; its depth (scaled to the
                        reconstruction on the real views) is the pseudo views' depth prior,
                        --geo_fill adds Gaussians where the model has no coverage
                        (omega_geometry: the image prior fixes appearance, the 3D prior geometry);
  4. reconstruction   - continue training on real + pseudo views.
All pseudo views are regenerated from the latest model each round (closed loop).
Optional sparse-view regularisers of gs_trainer.train (depth prior from the source's
priors.npz, DropGaussian, exposure, pose refinement) apply to the real views in every round;
refined poses also move the pseudo poses and the evaluation alignment.
Evaluation after every round uses gs_eval.py (same protocol as Part 2).
Run in env/activate_cv3d.sh.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.spatial.transform import Rotation, Slerp

from common import ROOT, file_sha256, load_scene, write_json
from gs_eval import (PIPE, Cam, eval_scale, evaluate, l1_loss, load_gaussians, load_gt_image, render, scaled_K, ssim,
                     test_poses_in_recon_frame)
from gs_trainer import GRAD_KEYS, View, camera_extent, render_views, train

DIFIX = os.path.join(ROOT, "checkpoints", "difix_ref")
FRACTIONS = {r: [k / 2 ** r for k in range(1, 2 ** r, 2)] for r in range(1, 8)}  # round r adds the odd k / 2^r
# --extrap: poses past the last real view (fractions of the last gap); the test frames of the driving
# scenes run half a stride past the last sparse input, none precede the first
EXTRAP = {1: [1.5], 2: [1.25]}


def interp_pose(a, b, t):
    if 0 <= t <= 1:
        R = Slerp([0, 1], Rotation.from_matrix([a[:3, :3], b[:3, :3]]))([t]).as_matrix()[0]
    else:  # geodesic extrapolation of the relative rotation
        R = a[:3, :3] @ Rotation.from_rotvec(t * Rotation.from_matrix(a[:3, :3].T @ b[:3, :3]).as_rotvec()).as_matrix()
    c2w = np.eye(4)
    c2w[:3, :3] = R
    c2w[:3, 3] = (1 - t) * a[:3, 3] + t * b[:3, 3]
    return c2w


def round0_snapshot(g, poses, K, extent, contract, rng):
    if any(getattr(g, key).grad is not None for key in GRAD_KEYS):
        raise ValueError("Round0 snapshot contains stale Gaussian gradients")
    return dict(schema="cv.adags_round0.v1", contract=contract,
                gaussians={key: getattr(g, key).detach().cpu().clone() for key in GRAD_KEYS},
                active_sh_degree=g.active_sh_degree, max_sh_degree=g.max_sh_degree,
                poses={str(i): poses[i].tolist() for i in sorted(poses)}, K=K.tolist(), extent=extent, rng=rng)


def restore_round0(g, state, contract, K, ids):
    if state["schema"] != "cv.adags_round0.v1" or state["contract"] != contract:
        raise ValueError("Shared round0 source/settings identity mismatch")
    if not np.array_equal(K, state["K"]) or sorted(map(int, state["poses"])) != ids:
        raise ValueError("Shared round0 intrinsics/input identity mismatch")
    device = g.get_xyz.device
    for key in GRAD_KEYS:
        setattr(g, key, torch.nn.Parameter(state["gaussians"][key].to(device).clone()))
    g.active_sh_degree = state["active_sh_degree"]
    g.max_sh_degree = state["max_sh_degree"]
    return {int(i): np.array(p) for i, p in state["poses"].items()}, state["extent"]


def to_pil(t):
    return Image.fromarray((t.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8))


def from_pil(im):
    return torch.from_numpy(np.asarray(im)).float().permute(2, 0, 1).cuda() / 255.0


class Difix:
    def __init__(self, lora=None, torch_dtype=None):
        sys.path.insert(0, os.path.join(ROOT, "third_party", "Difix3D", "src"))
        from pipeline_difix import DifixPipeline
        options = {} if torch_dtype is None else {"torch_dtype": torch_dtype}
        self.pipe = DifixPipeline.from_pretrained(DIFIX, trust_remote_code=True, **options).to("cuda")
        self.pipe.set_progress_bar_config(disable=True)
        if lora:  # LoRA from finetune_difix.py
            from peft import LoraConfig
            from peft.utils import set_peft_model_state_dict
            ck = torch.load(lora, map_location="cuda")
            self.pipe.unet.add_adapter(LoraConfig(r=ck["rank"], lora_alpha=ck["rank"], target_modules=ck["targets"]))
            set_peft_model_state_dict(self.pipe.unet, ck["state_dict"])

    @torch.no_grad()
    def __call__(self, img, ref):
        H, W = img.shape[1:]
        # SD-Turbo backbone: run at >= 512 px, but at most 1024 px on the long side (fp32 Difix needs
        # 17 GiB at 1297x840 and OOMs a 24 GiB GPU at 1557x1038; every scene <= 1024 px is unaffected)
        s = min(max(1.0, 512.0 / min(H, W)), 1024.0 / max(H, W))
        size = (int(round(W * s / 8)) * 8, int(round(H * s / 8)) * 8)
        out = self.pipe("remove degradation", image=to_pil(img).resize(size, Image.BICUBIC),
                        ref_image=to_pil(ref).resize(size, Image.BICUBIC), num_inference_steps=1,
                        timesteps=[199], guidance_scale=0.0, height=size[1], width=size[0]).images[0]
        return from_pil(out.resize((W, H), Image.LANCZOS))


def sample(img, u, v):
    """Bilinear sample img (C, H, W) at pixel coords u, v (H', W')."""
    H, W = img.shape[-2:]
    grid = torch.stack([u / (W - 1) * 2 - 1, v / (H - 1) * 2 - 1], -1)[None]
    return F.grid_sample(img[None], grid, align_corners=True)[0]


@torch.no_grad()
def reproj_conf(rgb, depth, alpha, c2w, K, neighbours, sigma=0.1, unseen=0.3, depth_tol=0.05, colours=False):
    """neighbours: list of (real View, its render dict). Returns (conf, seen) maps and the
    per-neighbour confidence (0 where the neighbour does not see the pixel); colours: also the
    per-neighbour reprojected real colours and visibility masks."""
    H, W = rgb.shape[1:]
    fx, fy, cx, cy = K[0][0], K[1][1], K[0][2], K[1][2]
    v, u = torch.meshgrid(torch.arange(H, device="cuda").float(), torch.arange(W, device="cuda").float(), indexing="ij")
    valid = (alpha > 0.5) & (depth > 0)
    pc = torch.stack([(u - cx) / fx * depth, (v - cy) / fy * depth, depth], 0).reshape(3, -1)
    Rp, tp = torch.tensor(c2w[:3, :3], device="cuda").float(), torch.tensor(c2w[:3, 3], device="cuda").float()
    pw = Rp @ pc + tp[:, None]
    best = torch.full((H, W), float("inf"), device="cuda")
    seen = torch.zeros((H, W), dtype=torch.bool, device="cuda")
    per, cols, oks = [], [], []
    for view, rend in neighbours:
        w2c = np.linalg.inv(view.c2w)
        Rr, tr = torch.tensor(w2c[:3, :3], device="cuda").float(), torch.tensor(w2c[:3, 3], device="cuda").float()
        q = (Rr @ pw + tr[:, None]).reshape(3, H, W)
        z = q[2]
        uu = view.K[0][0] * q[0] / z.clamp_min(1e-6) + view.K[0][2]
        vv = view.K[1][1] * q[1] / z.clamp_min(1e-6) + view.K[1][2]
        inb = (z > 1e-6) & (uu >= 0) & (uu <= view.W - 1) & (vv >= 0) & (vv <= view.H - 1)
        d_real = sample(rend["depth"][None], uu, vv)[0]
        visible = inb & (d_real > 0) & ((z - d_real).abs() < depth_tol * z)
        col = sample(view.image, uu, vv)
        err = (rgb - col).abs().mean(0)
        ok = valid & visible
        best = torch.where(ok, torch.minimum(best, err), best)
        seen |= ok
        per.append(torch.where(ok, torch.exp(-(err / sigma) ** 2), torch.zeros_like(err)))
        cols.append(col)
        oks.append(ok)
    conf = torch.where(seen, torch.exp(-(best / sigma) ** 2), torch.full_like(best, unseen))
    return (conf, seen, per, cols, oks) if colours else (conf, seen, per)


@torch.no_grad()
def xref_unseen(conf, seen, valid, cands, unseen, sigma=0.1):
    """--conf xref: pixels no real neighbour sees get a weight from the agreement of the two Difix candidates (one per
    reference view), a = exp(-(|c0 - c1| / sigma)^2), rescaled so that their mean over the view stays `unseen`
    (redistributes the unseen weight, does not change its total), capped at 1. Seen pixels keep the reprojection
    confidence. Returns (conf, mean agreement over the unseen pixels)."""
    agree = torch.exp(-((cands[0] - cands[1]).abs().mean(0) / sigma) ** 2)
    un = (~seen) & valid
    if not bool(un.any()):
        return conf, float("nan")
    m = agree[un].mean().clamp_min(1e-6)
    return torch.where(un, (unseen * agree / m).clamp(max=1.0), conf), float(m)


@torch.no_grad()
def warp_real(rr, c2w, K, nbrs, t, fallback=None):
    """--restorer warp (ablation without a generative prior): the pseudo target is the two neighbouring real images
    reprojected through the rendered depth (z-tested as in reproj_conf), blended by the pose prior (1 - t, t) where
    both see the pixel; pixels neither sees keep fallback (default: the render; --restorer hybrid: Difix). t > 1
    (past b): b only."""
    _, _, _, cols, oks = reproj_conf(rr["rgb"], rr["depth"], rr["alpha"], c2w, K, nbrs, colours=True)
    ws = [w * ok.float() for w, ok in zip([1 - t, t] if t <= 1 else [0.0, 1.0], oks)]
    den = ws[0] + ws[1]
    fb = rr["rgb"] if fallback is None else fallback
    return torch.where(den > 0, (cols[0] * ws[0] + cols[1] * ws[1]) / den.clamp_min(1e-8), fb)


def restore(difix, rr, c2w, K, nbrs, t, bidir, cands_out=None):
    """Difix restoration of the render rr (dict rgb/depth/alpha) at pose c2w, a fraction t of
    the way between the real neighbours nbrs = [(view a, its render), (view b, its render)].
    Single reference: the nearer neighbour. bidir: restore once per neighbour and blend per
    pixel, each candidate weighted by its own consistency with its reference view times the
    pose prior (1 - t, t); pixels a neighbour cannot see: pose prior only. t > 1 (past b): b only.
    cands_out (list): receives the two per-reference candidates (bidir only; --conf xref)."""
    if not bidir or t > 1:
        return difix(rr["rgb"], nbrs[0 if t < 0.5 else 1][0].image)
    cands = [difix(rr["rgb"], nbrs[0][0].image), difix(rr["rgb"], nbrs[1][0].image)]
    torch.cuda.synchronize()
    if cands_out is not None:
        cands_out.extend(cands)
    ws = []
    for k, (cand, prior_w) in enumerate(zip(cands, [1 - t, t])):
        _, seen_k, per_k = reproj_conf(cand, rr["depth"], rr["alpha"], c2w, K, [nbrs[k]])
        ws.append(prior_w * torch.where(seen_k, per_k[0], torch.full_like(per_k[0], 0.5)) + 1e-4)
    return (cands[0] * ws[0] + cands[1] * ws[1]) / (ws[0] + ws[1])


@torch.no_grad()
def omega_geometry(model, ids, real, real_renders, specs, pseudo, alphas, K, W, H, fill):
    """--geo omega: geometry for the restored pseudo views from VGGT-Omega. Per gap (a, b): one network
    run on the real views a-1, a, b, b+1 and the gap's restored pseudo views; its depth is brought to
    the reconstruction by one scale per run (median of rendered / predicted depth over the real views'
    covered pixels of at least median confidence) and becomes each pseudo view's inverse-depth prior,
    weighted like the real views' priors (confidence / view median, capped at 1). fill > 0: up to `fill`
    points back-projected from pseudo-view pixels the model does not cover (rendered alpha < 0.5,
    weight >= 0.5) are returned as new Gaussians (xyz, rgb). Returns (xyz, rgb, per-run scales)."""
    from part1_vggt import omega_infer
    gaps = {}
    for k, (a, b, t) in enumerate(specs):
        gaps.setdefault((a, b), []).append(k)
    fx, fy, cx, cy = K[0][0], K[1][1], K[0][2], K[1][2]
    v, u = torch.meshgrid(torch.arange(H, device="cuda").float(), torch.arange(W, device="cuda").float(), indexing="ij")
    xyz, rgb, scales = [], [], []
    for (a, b), ks in gaps.items():
        j = ids.index(a)
        win = ids[max(0, j - 1): j + 3]
        r = omega_infer([to_pil(real[i].image) for i in win] + [to_pil(pseudo[k].image) for k in ks], model=model)
        D, C = [], []
        for c, d, cf in zip(r["coords"].numpy(), r["depth"][..., 0], r["conf"]):
            x1, y1, x2, y2 = c[:4]
            crop = lambda m: F.interpolate(torch.from_numpy(m[y1:y2, x1:x2])[None, None].float().cuda(), (H, W),  # noqa: E731
                                           mode="bilinear", align_corners=False)[0, 0]
            D.append(crop(d))
            C.append(crop(cf))
        ratio = []
        for n, i in enumerate(win):
            rd, al = real_renders[i]["depth"], real_renders[i]["alpha"]
            m = (al > 0.5) & (rd > 0) & (D[n] > 1e-6) & (C[n] >= C[n].median())
            ratio.append(rd[m] / D[n][m])
        s = torch.cat(ratio).median()
        scales.append(float(s))
        for n, k in enumerate(ks, start=len(win)):
            d = s * D[n]
            w = (C[n] / C[n].median()).clamp(max=1.0)
            pseudo[k].invdepth = torch.where(d > 1e-6, 1.0 / d.clamp_min(1e-6), torch.zeros_like(d)).cpu().pin_memory()
            pseudo[k].invdepth_w = w.cpu().pin_memory()
            if fill:
                hole = (alphas[k].cuda() < 0.5) & (w >= 0.5) & (d > 1e-6)
                pc = torch.stack([(u - cx) / fx * d, (v - cy) / fy * d, d], -1)[hole]
                c2w = torch.tensor(pseudo[k].c2w, device="cuda").float()
                xyz.append(pc @ c2w[:3, :3].T + c2w[:3, 3])
                rgb.append(pseudo[k].image.cuda().permute(1, 2, 0)[hole])
    if not xyz:
        return None, None, scales
    xyz, rgb = torch.cat(xyz), torch.cat(rgb)
    if len(xyz) > fill:
        pick = torch.randperm(len(xyz), device="cuda")[:fill]
        xyz, rgb = xyz[pick], rgb[pick]
    return xyz, rgb, scales


def add_points(g, xyz, rgb):
    """Append Gaussians initialised as GaussianModel.create_from_pcd does (SH DC from the colour,
    isotropic scale from the 3 nearest neighbours among all points, opacity 0.1, no rotation);
    train() builds a fresh optimizer every round, so only the parameter tensors change."""
    from simple_knn._C import distCUDA2
    from torch import nn
    from utils.sh_utils import RGB2SH
    n = len(xyz)
    dist2 = torch.clamp_min(distCUDA2(torch.cat([g._xyz.detach(), xyz]).float())[-n:], 1e-7)
    rot = torch.zeros(n, 4, device="cuda")
    rot[:, 0] = 1
    new = dict(_xyz=xyz, _features_dc=RGB2SH(rgb)[:, None, :],
               _features_rest=torch.zeros(n, *g._features_rest.shape[1:], device="cuda"),
               _scaling=torch.log(torch.sqrt(dist2))[:, None].repeat(1, 3), _rotation=rot,
               _opacity=g.inverse_opacity_activation(0.1 * torch.ones(n, 1, device="cuda")))
    for name, x in new.items():
        setattr(g, name, nn.Parameter(torch.cat([getattr(g, name).detach(), x.float()]).requires_grad_(True)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene")
    ap.add_argument("--source", default="s3po_sparse", help="Part 2 reconstruction tag")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--iters", type=int, default=3000, help="training iterations per round")
    ap.add_argument("--pseudo_weight", type=float, default=0.5)
    ap.add_argument("--conf", choices=["none", "reproj", "xref"], default="reproj",
                    help="xref: reproj + unseen pixels weighted by the agreement of the two bidir Difix candidates")
    ap.add_argument("--tto_iters", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no_gen", action="store_true",
                    help="control: same rounds/iterations, real views only (no pseudo views)")
    ap.add_argument("--bidir", action="store_true", help="restore with both neighbouring views and blend")
    ap.add_argument("--extrap", action="store_true", help="also pseudo views past the last real view (EXTRAP)")
    ap.add_argument("--geo", choices=["none", "omega"], default="none",
                    help="omega: VGGT-Omega depth priors for the pseudo views every round (omega_geometry)")
    ap.add_argument("--geo_fill", type=int, default=0, help="--geo omega: max new Gaussians per round at uncovered pixels")
    ap.add_argument("--depth_weight", type=float, default=0.0, help="needs <source>/priors.npz")
    ap.add_argument("--depth_sched", choices=["const", "decay", "late0", "first1", "first2", "off"], default="const",
                    help="per-round multiplier on --depth_weight: decay = 0.5^r, late0 = 0 from round 4, firstK = 0 from round K, off = 0 in every round")
    ap.add_argument("--pseudo_pos", choices=["interp", "inputs"], default="interp",
                    help="inputs: every pseudo view sits on the nearer input camera instead of t (same count; mechanism test for --restorer identity)")
    ap.add_argument("--t_select", choices=["all", "near", "mid", "half"], default="all",
                    help="pseudo views per gap in round r: all = every k/2^r; else a budget of 2^(r-1) of them: near / mid = closest to / farthest from "
                         "an input, half = every other one (uniform spacing)")
    ap.add_argument("--geo_every", type=int, default=1,
                    help="--geo omega: re-run Omega only in rounds r with r %% geo_every == 0; other rounds reuse the last priors of pseudo views with the same (a, b, t)")
    ap.add_argument("--depth_loss", choices=["l1", "rel"], default="l1", help="gs_trainer depth_loss")
    ap.add_argument("--lr_sched", choices=["restart", "cont", "decay"], default="restart",
                    help="position lr across rounds: restart = full 3DGS schedule and fresh Adam every round; cont = one "
                         "decay over all rounds, Adam state kept; decay = restart with the peak scaled by lr_gamma^round")
    ap.add_argument("--lr_gamma", type=float, default=0.5)
    ap.add_argument("--adam_warm", choices=["none", "train"], default="none",
                    help="control for the 10-28 TTO grad leak: rounds >= 1 start with the gradient a TTO would have left "
                         "on the Gaussians, but from the real TRAINING views (no eval frame) -> same second-moment "
                         "throttle, no eval information")
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--exposure", action="store_true")
    ap.add_argument("--pose_lr", type=float, default=0.0)
    ap.add_argument("--no_densify", action="store_true")
    ap.add_argument("--match_weight", type=float, default=0.0,
                    help="L1 on rendered inverse depth at triangulated input-to-input matches (needs <source>/match_prior.npz, match_prior.py)")
    ap.add_argument("--dens_cap", type=float, default=0.0,
                    help="capped densification in rounds >= 1 (needs --no_densify): ~dens_cap x #Gaussians added per round, "
                         "top mean view-space gradient (gs_trainer.densify_topk)")
    ap.add_argument("--dens_src", choices=["pseudo", "all"], default="pseudo",
                    help="--dens_cap: gradient statistics from pseudo-view steps only (generator-guided) or all steps")
    ap.add_argument("--difix_lora", default=None, help="LoRA from finetune_difix.py (leave-scene-out)")
    ap.add_argument("--restorer", choices=["difix", "identity", "warp", "hybrid", "ema"], default="difix",
                    help="pseudo-view target (ablations: identity = the render itself, warp = warp_real; no Difix; "
                         "hybrid = warp_real where a real neighbour sees the pixel, Difix elsewhere; ema = no cached "
                         "pseudo views, Mean Teacher on uniformly sampled interpolated poses, gs_trainer teacher)")
    ap.add_argument("--ema_decay", type=float, default=0.999)
    ap.add_argument("--ema_mode", choices=["ema", "snap", "delay"], default="ema",
                    help="--restorer ema teacher: ema = moving average (--ema_decay); snap = hard copy every --ema_k steps; delay = the weights of --ema_k steps ago")
    ap.add_argument("--ema_k", type=int, default=0)
    ap.add_argument("--add_teacher", action="store_true",
                    help="Difix restorer + the --ema_mode teacher on uniformly sampled interpolated poses (rounds >= 1): the teacher takes "
                         "--teacher_share of the non-real steps, the cached Difix views the rest")
    ap.add_argument("--teacher_weight", type=float, default=0.5)
    ap.add_argument("--teacher_share", type=float, default=0.5)
    ap.add_argument("--unseen_w", type=float, default=0.3, help="--conf reproj: weight of pixels no real neighbour sees")
    ap.add_argument("--split", choices=["test", "val"], default="test", help="frames evaluated after each round")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--protocol", default=None)
    ap.add_argument("--save_round0", default=None)
    ap.add_argument("--load_round0", default=None)
    args = ap.parse_args()
    if (args.save_round0 or args.load_round0) and not (args.protocol and args.no_densify and
            args.lr_sched == "restart" and args.adam_warm == "none" and not args.exposure):
        raise ValueError("Shared round0 requires protocol, fixed Gaussians and restarted optimization")
    assert args.conf != "xref" or (args.bidir and args.restorer == "difix"), "--conf xref needs --bidir and the Difix restorer"
    assert not args.add_teacher or (args.restorer == "difix" and not args.no_gen), "--add_teacher goes with the Difix restorer"
    assert args.dens_cap == 0 or (args.no_densify and not args.no_gen and args.lr_sched != "cont" and args.adam_warm == "none"), \
        "--dens_cap needs --no_densify, pseudo views and a per-round optimizer"
    tag = args.tag or (f"nogen_r{args.rounds}" if args.no_gen else f"loop_r{args.rounds}_{args.conf}")
    if args.split == "val" and not args.tag:
        tag += "_val"
    if args.seed and not args.tag:
        tag += f"_s{args.seed}"
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    out = os.path.join(ROOT, "outputs", "part3", args.scene, tag)
    if args.protocol:
        if not tag.startswith("adagsA_") or os.path.basename(tag) != tag:
            raise ValueError("Protocol training requires an isolated adagsA_ tag")
        if os.path.exists(out) and os.listdir(out):
            raise FileExistsError("Protocol loop output already contains artifacts")
    os.makedirs(out, exist_ok=True)
    logf = open(os.path.join(out, "log.txt"), "w")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    meta = load_scene(args.scene, args.protocol)
    source_path = os.path.join(ROOT, "outputs", "part2", args.scene, args.source, "recon.json")
    with open(source_path) as f:
        rec = json.load(f)
    est = {int(k): np.array(v) for k, v in rec["c2w"].items()}
    if args.protocol:
        if sorted(est) != meta["splits"]["sparse_train"]:
            raise ValueError("Source cameras do not exactly match registered inputs")
        if "protocol" in rec and rec["protocol"]["sha256"] != meta["protocol"]["sha256"]:
            raise ValueError("Source was trained under a different protocol")
    ids = sorted(i for i in meta["splits"]["sparse_train"] if i in est)
    scale = eval_scale(meta)
    K = scaled_K(meta, scale, rec.get("K"))  # uncalibrated sources carry their own intrinsics
    W, H = round(meta["width"] * scale), round(meta["height"] * scale)
    prior = {}
    if args.depth_weight > 0:
        pz = np.load(os.path.join(ROOT, "outputs", "part2", args.scene, args.source, "priors.npz"))
        prior = {int(i): (torch.from_numpy(d).cuda(), torch.from_numpy(w).cuda())
                 for i, d, w in zip(pz["ids"], pz["invdepth"], pz["weight"])}

    sparse = {}
    if args.match_weight > 0:
        mp = np.load(os.path.join(ROOT, "outputs", "part2", args.scene, args.source, "match_prior.npz"))
        for i in map(int, mp.files):
            a = torch.from_numpy(mp[str(i)]).cuda()
            su, sv = a[:, 0].round().long().clamp(0, W - 1), a[:, 1].round().long().clamp(0, H - 1)
            sparse[i] = (su, sv, a[:, 2], a[:, 3])

    def make_real(i, c2w):
        d, w = prior.get(i, (None, None))
        return View(f"real_{i:05d}", c2w, K, W, H, load_gt_image(meta, i, scale), invdepth=d, invdepth_w=w, sparse=sparse.get(i))

    real = {i: make_real(i, est[i]) for i in ids}
    g = load_gaussians(os.path.join(ROOT, rec["ply"]))
    extent = camera_extent(list(real.values()))
    reg = dict(depth_weight=args.depth_weight, depth_loss=args.depth_loss, dropout=args.dropout, exposure=args.exposure,
               pose_lr=args.pose_lr, densify=not args.no_densify, match_weight=args.match_weight)

    def warm_grads():
        """What the leaky TTO left on the Gaussians (tto_iters backward passes per eval view, the eval-frame loss),
        with the real training views in place of the eval frames, rescaled to the same number of passes."""
        bg = torch.zeros(3, device="cuda")
        for k in GRAD_KEYS:
            getattr(g, k).grad = None
        for i in ids:
            img = render(real[i].cam, g, PIPE, bg)["render"]
            (0.8 * l1_loss(img, real[i].image) + 0.2 * (1 - ssim(img, real[i].image))).backward()
        n = args.tto_iters * len(eval_frames) / len(ids)
        out = {}
        for k in GRAD_KEYS:
            p = getattr(g, k)
            out[k] = torch.zeros_like(p) if p.grad is None else p.grad * n
            p.grad = None
        return out

    def fit(views, seed, r):
        sched = {}
        if args.lr_sched == "cont":
            sched = dict(lr_total=(args.rounds + 1) * args.iters, lr_offset=r * args.iters, keep_optimizer=True)
        elif args.lr_sched == "decay":
            sched = dict(lr_scale=args.lr_gamma ** r)
        if args.adam_warm == "train" and r > 0:
            sched["init_grads"] = warm_grads()
        if args.dens_cap > 0 and r > 0:
            sched.update(dens_cap=args.dens_cap, dens_src=args.dens_src)
        if (args.restorer == "ema" or args.add_teacher) and r > 0:
            def sample(rng):
                k = rng.randrange(len(ids) - 1)
                return interp_pose(est[ids[k]], est[ids[k + 1]], rng.random()), K, W, H
            sched["teacher"] = dict(sample=sample, decay=args.ema_decay, mode=args.ema_mode, k=args.ema_k,
                                    weight=args.teacher_weight if args.add_teacher else args.pseudo_weight, share=args.teacher_share)
        reg_r = dict(reg, depth_weight=args.depth_weight * {"const": 1.0, "decay": 0.5 ** r, "late0": float(r < 4), "first1": float(r < 1), "first2": float(r < 2), "off": 0.0}[args.depth_sched])
        log(f"round {r}: depth weight {reg_r['depth_weight']:.5f}")
        refined = train(g, views, args.iters, extent, seed=seed, log=log, **reg_r, **sched)
        if refined is not None:  # refined real poses: rebuild the real views, pseudo poses follow next round
            for i in ids:
                est[i] = refined[real[i].name]
                real[i] = make_real(i, est[i])

    eval_frames = meta["splits"][args.split]
    log(f"{args.scene}: {len(ids)} real views, {g.get_xyz.shape[0]} init Gaussians, extent {extent:.3f}")

    history = []
    t0 = time.time()

    def checkpoint(name, n_pseudo, extra=None):
        test_c2w, sim = test_poses_in_recon_frame(meta, est, eval_frames)
        res = evaluate(g, meta, test_c2w, tto_iters=args.tto_iters, save_dir=os.path.join(out, "test_renders", name),
                       K=rec.get("K"), **(dict(dual_lpips=True, verify_frozen=True) if args.protocol else {}))
        history.append(dict(round=name, n_pseudo=n_pseudo, n_gaussians=int(g.get_xyz.shape[0]),
                            elapsed_s=time.time() - t0, mean=res["mean"], per_view=res["per_view"], **(extra or {})))
        history[-1]["sim3"] = sim
        history[-1]["c2w"] = {str(i): est[i].tolist() for i in ids}
        write_json(os.path.join(out, "results.json"), dict(scene=args.scene, tag=tag, settings=vars(args),
                   sim3=sim, history=history,
                   **({"protocol": {"sha256": meta["protocol"]["sha256"]}} if args.protocol else {})))
        log(f"[{name}] " + " ".join(f"{k}={v:.4f}" for k, v in res["mean"].items()))
        g.save_ply(os.path.join(out, "ply", f"{name}.ply"))

    round0_contract = None
    pending_rng = None
    if args.save_round0 or args.load_round0:
        from part3_video import capture_rng, restore_rng
        ignored = {"rounds", "tag", "save_round0", "load_round0", "unseen_w", "split", "tto_iters", "protocol"}
        round0_contract = dict(protocol=meta["protocol"]["sha256"], source=file_sha256(source_path),
                               ply=file_sha256(os.path.join(ROOT, rec["ply"])),
                               priors=file_sha256(os.path.join(os.path.dirname(source_path), "priors.npz")),
                               settings={k: v for k, v in vars(args).items() if k not in ignored})
    if args.load_round0:
        state = torch.load(args.load_round0, map_location="cpu", weights_only=True)
        est, extent = restore_round0(g, state, round0_contract, K, ids)
        real = {i: make_real(i, est[i]) for i in ids}
        pending_rng = state["rng"]
    else:
        fit(list(real.values()), args.seed, 0)
    checkpoint("round0", 0)
    if args.save_round0:
        if os.path.exists(args.save_round0):
            raise FileExistsError("Shared round0 snapshot already exists")
        os.makedirs(os.path.dirname(os.path.abspath(args.save_round0)), exist_ok=True)
        state = round0_snapshot(g, est, K, extent, round0_contract, capture_rng(torch))
        torch.save(state, args.save_round0 + ".tmp")
        os.replace(args.save_round0 + ".tmp", args.save_round0)

    if args.restorer == "ema":
        for r in range(1, args.rounds + 1):
            fit(list(real.values()), args.seed + r, r)
            checkpoint(f"round{r}", 0)
        g.save_ply(os.path.join(out, "point_cloud.ply"))
        logf.close()
        return
    use_difix = args.rounds > 0 and not args.no_gen and args.restorer in ("difix", "hybrid")
    difix = Difix(args.difix_lora) if use_difix and args.rounds > 0 else None
    if pending_rng is not None:
        restore_rng(torch, pending_rng)
    geo = None
    if args.geo == "omega" and not args.no_gen:
        from part1_vggt import load_omega
        geo = load_omega()  # kept on the CPU between rounds
    specs = []
    geo_cache = {}  # pseudo view name -> (inverse-depth prior, weight) from the last Omega round (--geo_every > 1)
    for r in range(1, args.rounds + 1):
        if args.no_gen:
            fit(list(real.values()), args.seed + r, r)
            checkpoint(f"round{r}", 0)
            continue
        if args.t_select == "all":
            specs += [(a, b, t) for a, b in zip(ids[:-1], ids[1:]) for t in FRACTIONS[r]]
        else:  # equal budget 2^(r-1) per gap out of the 2^r - 1 candidates k/2^r
            C = [k / 2 ** r for k in range(1, 2 ** r)]
            sel = {"near": sorted(C, key=lambda t: (min(t, 1 - t), t)), "mid": sorted(C, key=lambda t: (-min(t, 1 - t), t)), "half": C[0::2]}[args.t_select][:2 ** (r - 1)]
            specs = [(a, b, t) for a, b in zip(ids[:-1], ids[1:]) for t in sorted(sel)]
        if args.extrap:
            specs += [(ids[-2], ids[-1], t) for t in EXTRAP.get(r, [])]
        cams = [Cam(interp_pose(est[a], est[b], t if args.pseudo_pos == "interp" else float(t > 0.5)), K, W, H) for a, b, t in specs]
        need_real = args.conf in ("reproj", "xref") or args.bidir or geo is not None or args.restorer in ("warp", "hybrid")
        real_renders = dict(zip(ids, render_views(g, [real[i].cam for i in ids]))) if need_real else {}
        pseudo, t_gen, conf_stats, alphas = [], 0.0, [], []
        vis_dir = os.path.join(out, "pseudo", f"round{r}")
        os.makedirs(vis_dir, exist_ok=True)
        torch.cuda.empty_cache()
        for (a, b, t), cam in zip(specs, cams):
            # rendered one at a time: holding all renders of round 2 at 1557x1038 (76 views) OOMed with Difix
            rr = render_views(g, [cam])[0]
            nbrs = [(real[a], real_renders.get(a)), (real[b], real_renders.get(b))]
            torch.cuda.synchronize()
            tg = time.time()
            cands = []
            if args.restorer == "difix":
                restored = restore(difix, rr, cam.c2w, K, nbrs, t, args.bidir, cands_out=cands)
            elif args.restorer == "warp":
                restored = warp_real(rr, cam.c2w, K, nbrs, t)
            elif args.restorer == "hybrid":
                gen = restore(difix, rr, cam.c2w, K, nbrs, t, args.bidir)
                restored = warp_real(rr, cam.c2w, K, nbrs, t, fallback=gen)
            else:
                restored = rr["rgb"]
            t_gen += time.time() - tg
            conf = None
            if args.conf in ("reproj", "xref"):
                conf, seen, _ = reproj_conf(restored, rr["depth"], rr["alpha"], cam.c2w, K, nbrs, unseen=args.unseen_w)
                st = dict(seen=float(seen.float().mean()))
                if args.conf == "xref" and len(cands) == 2:
                    conf, st["agree"] = xref_unseen(conf, seen, (rr["alpha"] > 0.5) & (rr["depth"] > 0), cands, args.unseen_w)
                conf_stats.append(dict(st, conf=float(conf.mean())))
            name = f"pseudo_{a:05d}_{b:05d}_{t:.3f}"
            # parked in pinned CPU memory: 4 rounds at 1557x1038 = 285 views x 26 MB would not fit next to Difix
            pseudo.append(View(name, cam.c2w, K, W, H, restored.cpu().pin_memory(), weight=args.pseudo_weight,
                               conf=None if conf is None else conf.cpu().pin_memory(), pseudo=True))
            if geo is not None and args.geo_fill:
                alphas.append(rr["alpha"].cpu())
            row = [rr["rgb"], restored] + ([conf[None].expand(3, -1, -1)] if conf is not None else [])
            to_pil(torch.cat(row, 2)).save(os.path.join(vis_dir, name + ".png"))
        log(f"round {r}: {len(pseudo)} pseudo views, {args.restorer} {t_gen / len(pseudo):.3f} s/view")
        extra = dict(difix_s_per_view=t_gen / len(pseudo))
        if geo is not None and r % args.geo_every:
            for p in pseudo:
                if p.name in geo_cache:
                    p.invdepth, p.invdepth_w = geo_cache[p.name]
            n_re = sum(p.name in geo_cache for p in pseudo)
            extra.update(geo_reused=n_re)
            log(f"round {r}: no Omega run (--geo_every {args.geo_every}), {n_re} of {len(pseudo)} pseudo views reuse earlier priors")
        elif geo is not None:
            torch.cuda.empty_cache()
            tg = time.time()
            new_xyz, new_rgb, scales = omega_geometry(geo, ids, real, real_renders, specs, pseudo, alphas, K, W, H,
                                                      args.geo_fill)
            n_new = 0 if new_xyz is None else len(new_xyz)
            if n_new:
                add_points(g, new_xyz, new_rgb)
            extra.update(geo_s=time.time() - tg, geo_scales=scales, geo_new_points=n_new)
            log(f"round {r}: Omega depth for {len(pseudo)} pseudo views in {time.time() - tg:.0f} s, run scales "
                f"{min(scales):.3f}..{max(scales):.3f}, {n_new} new Gaussians")
            geo_cache = {p.name: (p.invdepth, p.invdepth_w) for p in pseudo}
            del real_renders, alphas
            torch.cuda.empty_cache()
        fit(list(real.values()) + pseudo, args.seed + r, r)
        if conf_stats:
            extra.update(seen_frac=float(np.mean([c["seen"] for c in conf_stats])),
                         conf_mean=float(np.mean([c["conf"] for c in conf_stats])))
            ag = [c["agree"] for c in conf_stats if "agree" in c and np.isfinite(c["agree"])]
            if ag:
                extra.update(xref_agree=float(np.mean(ag)))
        checkpoint(f"round{r}", len(pseudo), extra)
    g.save_ply(os.path.join(out, "point_cloud.ply"))
    logf.close()


if __name__ == "__main__":
    main()
