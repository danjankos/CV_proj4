"""Small 3DGS trainer on an explicit camera list (official GaussianModel + rasterizer).

Used by Part 2 (VGGT sparse) and Part 3: real sparse views and generated pseudo views are
both `View`s; pseudo views carry a scalar weight and an optional per-pixel confidence map.
Optional sparse-view regularisers (all off by default, so earlier runs are unchanged):
  depth_weight  L1 on rendered inverse depth vs a per-view prior (View.invdepth), weight
                decayed 1 -> 0.01 as in official 3DGS depth regularisation; depth_loss "rel"
                scales each pixel's error by median(prior) / prior (same strength at the view's
                median depth, no domination by near pixels whose inverse depth is large);
  dropout       DropGaussian: drop a random fraction of Gaussians each step (rate ramps
                linearly to `dropout`) and rescale the remaining opacities;
  exposure      per-real-view affine colour correction (official 3DGS exposure module);
  pose_lr       joint refinement of the real views' poses (rigid correction per view,
                first view fixed), returned as refined camera-to-world matrices.
Schedules over several train() calls (Part 3 rounds): lr_scale multiplies the position learning
rate; lr_total / lr_offset run one position-lr decay across the calls; keep_optimizer keeps the
Adam state of the previous call (no densification in between).
teacher: Mean Teacher on novel poses (direction d): a non-real step renders a pose from teacher["sample"](rng) with an EMA copy of the Gaussians (stop-gradient, no
dropout) as the target of the dropped-out student, weight teacher["weight"]; without cached pseudo views it takes every non-real step, with them (Difix + teacher)
a share teacher["share"] of the non-real steps (the rest stay on the pseudo views). The EMA starts from the Gaussians at the start of the call.
match_weight: L1 on rendered inverse depth at the sparse matched pixels of a real view (View.sparse, match_prior.py), constant over the call.
Capped densification (dens_cap > 0, instead of the threshold-based `densify`): at each of the official densification
events the dens_cap * N0 / n_events Gaussians with the largest mean view-space gradient are cloned / split (N0 = count at
the start of the call; no pruning), so a call adds ~dens_cap * N0. dens_src "pseudo" accumulates the gradient statistics
only on pseudo-view steps (where the generator's targets drive the gradient), "all" on every step.
"""
import random
from argparse import ArgumentParser

import numpy as np
import torch

from gs_eval import Cam, PIPE, Rigid, render  # noqa: F401  (also puts 3DGS on sys.path)
from arguments import OptimizationParams  # noqa: E402
from utils.general_utils import build_rotation  # noqa: E402
from utils.loss_utils import ssim  # noqa: E402

if torch.version.hip:  # ROCm: MIOpen runs SSIM's 11x11 depthwise conv as Winograd, 13 ms fwd+bwd per 960x640 step on an
    # MI250 GCD vs 1.75 ms for fused_ssim (same SSIM; value 6e-6 / grads 2e-4 rel. from the conv version, as MIOpen's own)
    from fused_ssim import fused_ssim

    def ssim(img1, img2):  # noqa: F811
        return fused_ssim(img1[None], img2[None])


class View:
    def __init__(self, name, c2w, K, W, H, image, weight=1.0, conf=None, pseudo=False, invdepth=None, invdepth_w=None,
                 sparse=None):
        self.name, self.c2w, self.K, self.W, self.H = name, c2w, K, W, H
        self.cam = Cam(c2w, K, W, H)
        self.cam.image_name = name
        self.image = image          # (3, H, W) cuda (or pinned CPU), [0, 1]
        self.weight = weight
        self.conf = conf            # (H, W) cuda (or pinned CPU) in [0, 1] or None
        self.pseudo = pseudo
        self.invdepth = invdepth    # (H, W) cuda (or pinned CPU) inverse-depth prior or None
        self.invdepth_w = invdepth_w  # (H, W) cuda (or pinned CPU) weight for the prior or None
        self.sparse = sparse        # (u, v, inverse depth, weight) of match_prior.py on the GPU, or None


class Dropped:
    """Gaussians with a random subset removed for one step (DropGaussian, Park et al. 2025):
    each Gaussian is kept with probability 1 - p and the kept opacities are divided by 1 - p."""

    def __init__(self, g, p):
        self.g = g
        self.keep = (torch.rand(g.get_xyz.shape[0], 1, device="cuda") > p).float() / (1 - p)

    def __getattr__(self, name):
        return getattr(self.g, name)

    @property
    def get_opacity(self):
        return self.g.get_opacity * self.keep


GRAD_KEYS = ("_xyz", "_features_dc", "_features_rest", "_opacity", "_scaling", "_rotation")


class EMAGaussians:
    """The EMA parameter copy of a GaussianModel, seen through its activations (no gradient: the tensors are detached)."""

    def __init__(self, g, ema):
        self.g, self.ema = g, ema

    def __getattr__(self, name):
        return getattr(self.g, name)

    get_xyz = property(lambda self: self.ema["_xyz"])
    get_features_dc = property(lambda self: self.ema["_features_dc"])
    get_features_rest = property(lambda self: self.ema["_features_rest"])
    get_features = property(lambda self: torch.cat((self.ema["_features_dc"], self.ema["_features_rest"]), dim=1))
    get_opacity = property(lambda self: self.g.opacity_activation(self.ema["_opacity"]))
    get_scaling = property(lambda self: self.g.scaling_activation(self.ema["_scaling"]))
    get_rotation = property(lambda self: self.g.rotation_activation(self.ema["_rotation"]))


def default_opt(iterations):
    parser = ArgumentParser()
    op = OptimizationParams(parser)
    opt = op.extract(parser.parse_args([]))
    opt.iterations = iterations
    opt.position_lr_max_steps = iterations
    opt.densify_from_iter = min(500, iterations // 4)
    opt.densify_until_iter = iterations // 2
    opt.opacity_reset_interval = 10 ** 9  # short fine-tuning runs: no opacity reset
    return opt


def camera_extent(views):
    centers = np.stack([v.c2w[:3, 3] for v in views if not v.pseudo])
    return float(np.linalg.norm(centers - centers.mean(0), axis=1).max() * 1.1)


def prepare(gaussians, extent, names=()):
    """Give a ply-loaded GaussianModel what training_setup expects (one exposure per name)."""
    gaussians.spatial_lr_scale = extent
    gaussians.exposure_mapping = {n: i for i, n in enumerate(names)}
    gaussians.pretrained_exposures = None
    gaussians._exposure = torch.nn.Parameter(torch.eye(3, 4, device="cuda")[None].repeat(max(1, len(names)), 1, 1))
    gaussians.max_radii2D = torch.zeros(gaussians.get_xyz.shape[0], device="cuda")  # load_ply leaves it empty on CPU


def densify_topk(gaussians, k, extent):
    """Clone / split the k Gaussians with the largest mean view-space gradient since the last event (ties may add a
    few more); the official postfix then resets the statistics. Returns the number of Gaussians added."""
    grads = gaussians.xyz_gradient_accum / gaussians.denom
    grads[grads.isnan()] = 0.0
    n_pos = int((grads > 0).sum())
    n0 = gaussians.get_xyz.shape[0]
    if k <= 0 or n_pos == 0:
        return 0
    thr = float(torch.topk(grads.squeeze(1), min(k, n_pos)).values[-1])
    gaussians.tmp_radii = torch.zeros(n0, device="cuda")
    gaussians.densify_and_clone(grads, thr, extent)
    gaussians.densify_and_split(grads, thr, extent)
    gaussians.tmp_radii = None
    gaussians.xyz_gradient_accum.zero_()
    gaussians.denom.zero_()
    return gaussians.get_xyz.shape[0] - n0


def train(gaussians, views, iterations, extent, real_ratio=0.5, seed=0, log=None, densify=True,
          depth_weight=0.0, dropout=0.0, exposure=False, pose_lr=0.0, depth_loss="l1", lr_scale=1.0, lr_total=None,
          lr_offset=0, keep_optimizer=False, init_grads=None, dens_cap=0.0, dens_src="pseudo", match_weight=0.0, teacher=None):
    """Optimise `gaussians` on `views`. When pseudo views are present, each step draws a
    real view with probability `real_ratio` so the few real views are not drowned out.
    Returns {real view name: refined c2w} when pose_lr > 0, else None."""
    rng = random.Random(seed)
    opt = default_opt(iterations)
    if lr_total:
        opt.position_lr_max_steps = lr_total
    opt.position_lr_init *= lr_scale
    opt.position_lr_final *= lr_scale
    real = [v for v in views if not v.pseudo]
    pseudo = [v for v in views if v.pseudo]
    keep = keep_optimizer and getattr(gaussians, "optimizer", None) is not None
    assert not (keep and (exposure or densify)), "keep_optimizer needs a fixed Gaussian set and no exposure module"
    prepare(gaussians, extent, [v.name for v in real] if exposure else ())
    if not keep:
        gaussians.training_setup(opt)
    assert init_grads is None or not densify, "init_grads needs a fixed Gaussian set"
    assert not (dens_cap > 0 and (densify or keep or init_grads is not None)), "capped densification replaces densify"
    if dens_cap > 0:
        events = [it for it in range(opt.densify_from_iter + 1, opt.densify_until_iter)
                  if it % opt.densification_interval == 0]
        k_event = int(np.ceil(dens_cap * gaussians.get_xyz.shape[0] / len(events)))
        n_added = 0
    for k in GRAD_KEYS:
        # nothing stale (e.g. from an evaluation) may enter the first step; init_grads: deliberate warm start (control)
        getattr(gaussians, k).grad = None if init_grads is None else init_grads[k].clone()
    bg = torch.zeros(3, device="cuda")
    assert teacher is None or not (densify or dens_cap > 0), "the teacher needs a fixed Gaussian set"
    ema = {k: getattr(gaussians, k).detach().clone() for k in GRAD_KEYS} if teacher else None
    ring = []  # teacher mode "delay": snapshots every 100 steps
    n_teacher = 0
    if pose_lr > 0:  # rigid correction of the Gaussians per real view == camera pose correction
        dq = torch.zeros(len(real), 3, device="cuda", requires_grad=True)  # axis-angle * 1/2 (small)
        dt = torch.zeros(len(real), 3, device="cuda", requires_grad=True)
        pose_opt = torch.optim.Adam([dq, dt], lr=pose_lr)
        ridx = {v.name: k for k, v in enumerate(real)}
    for it in range(1, iterations + 1):
        gaussians.update_learning_rate(lr_offset + it)
        if teacher is not None and pseudo:  # real / teacher / cached pseudo views
            u = rng.random()
            use_t = real_ratio <= u < real_ratio + (1 - real_ratio) * teacher["share"]
            v = None if use_t else rng.choice(real if u < real_ratio else pseudo)
        else:
            use_t = teacher is not None and rng.random() >= real_ratio
            v = None if use_t else rng.choice(real if (not pseudo or rng.random() < real_ratio) else pseudo)
        if use_t:
            n_teacher += 1
            c2w_t, K_t, W_t, H_t = teacher["sample"](rng)
            with torch.no_grad():
                tgt = render(Cam(c2w_t, K_t, W_t, H_t), EMAGaussians(gaussians, ema), PIPE, bg)["render"].clamp(0, 1)
            v = View("teacher", c2w_t, K_t, W_t, H_t, tgt, weight=teacher["weight"], pseudo=True)
        pc = gaussians
        if pose_lr > 0 and not v.pseudo and ridx[v.name] > 0:
            k = ridx[v.name]
            pc = Rigid(pc, torch.cat([torch.ones(1, device="cuda"), dq[k]]), dt[k] * extent)
        if dropout > 0:
            pc = Dropped(pc, dropout * it / iterations)
        pkg = render(v.cam, pc, PIPE, bg, use_trained_exp=exposure and not v.pseudo)
        img = pkg["render"]
        # .cuda(): pseudo views may be parked in pinned CPU memory (no-op for GPU tensors)
        gt = v.image.cuda(non_blocking=True)
        conf = None if v.conf is None else v.conf.cuda(non_blocking=True)
        l1_map = (img - gt).abs().mean(0)
        if conf is not None:
            l1 = (l1_map * conf).sum() / conf.sum().clamp_min(1.0)
            d_ssim = 1 - ssim(img * conf, gt * conf)
        else:
            l1 = l1_map.mean()
            d_ssim = 1 - ssim(img, gt)
        loss = v.weight * ((1 - opt.lambda_dssim) * l1 + opt.lambda_dssim * d_ssim)
        if depth_weight > 0 and v.invdepth is not None:
            w = depth_weight * 0.01 ** (it / iterations)
            inv, inv_w = v.invdepth.cuda(non_blocking=True), v.invdepth_w.cuda(non_blocking=True)
            err = (pkg["depth"][0] - inv).abs()
            if depth_loss == "rel":
                med = inv[inv_w > 0].median() if bool((inv_w > 0).any()) else inv.median()
                err = err * (med / inv.clamp_min(0.05 * float(med)))
            loss = loss + w * (err * inv_w).mean()
        if match_weight > 0 and v.sparse is not None and len(v.sparse[0]):
            su, sv, sinv, sw = v.sparse
            loss = loss + match_weight * ((pkg["depth"][0][sv, su] - sinv).abs() * sw).sum() / sw.sum()
        loss.backward()
        with torch.no_grad():
            vis, radii = pkg["visibility_filter"], pkg["radii"]
            if densify and it < opt.densify_until_iter:
                gaussians.max_radii2D[vis] = torch.max(gaussians.max_radii2D[vis], radii[vis])
                gaussians.add_densification_stats(pkg["viewspace_points"], vis)
                if it > opt.densify_from_iter and it % opt.densification_interval == 0:
                    gaussians.densify_and_prune(opt.densify_grad_threshold, 0.005, extent, 20, radii)
            if dens_cap > 0 and it < opt.densify_until_iter:
                if dens_src == "all" or v.pseudo:
                    gaussians.add_densification_stats(pkg["viewspace_points"], vis)
                if it in events:
                    n_added += densify_topk(gaussians, k_event, extent)
            gaussians.optimizer.step()
            gaussians.optimizer.zero_grad(set_to_none=True)
            if teacher is not None:
                mode, tk = teacher.get("mode", "ema"), teacher.get("k", 0)
                if mode == "ema":
                    for k in GRAD_KEYS:
                        ema[k].lerp_(getattr(gaussians, k).detach(), 1 - teacher["decay"])
                elif mode == "snap" and it % tk == 0:  # teacher = a hard copy, refreshed every tk steps (no averaging)
                    for k in GRAD_KEYS:
                        ema[k].copy_(getattr(gaussians, k).detach())
                elif mode == "delay" and it % 100 == 0:  # teacher = the weights of tk steps ago, refreshed every 100 steps (no averaging)
                    ring.append({k: getattr(gaussians, k).detach().clone() for k in GRAD_KEYS})
                    if len(ring) > tk // 100:
                        ema.update(ring.pop(0))
            if exposure:
                gaussians.exposure_optimizer.step()
                gaussians.exposure_optimizer.zero_grad(set_to_none=True)
            if pose_lr > 0:
                pose_opt.step()
                pose_opt.zero_grad(set_to_none=True)
        if log is not None and it % 1000 == 0:
            log(f"  iter {it}/{iterations} loss {loss.item():.4f} #G {gaussians.get_xyz.shape[0]}")
    if teacher is not None and log is not None:
        log(f"  teacher ({teacher.get('mode', 'ema')}, weight {teacher['weight']}): {n_teacher}/{iterations} steps")
    if dens_cap > 0 and log is not None:
        log(f"  capped densification ({dens_src}): +{n_added} Gaussians in {len(events)} events")
    if pose_lr <= 0:
        return None
    refined = {}
    with torch.no_grad():
        for v in real:
            k = ridx[v.name]
            T = np.eye(4)
            if k > 0:  # x -> R x + t on the Gaussians == camera c2w' = T^-1 c2w
                q = torch.nn.functional.normalize(torch.cat([torch.ones(1, device="cuda"), dq[k]]), dim=0)
                T[:3, :3] = build_rotation(q[None])[0].cpu().numpy()
                T[:3, 3] = (dt[k] * extent).cpu().numpy()
            refined[v.name] = np.linalg.inv(T) @ v.c2w
    return refined


@torch.no_grad()
def render_views(gaussians, cams):
    """Colour, depth (z) and accumulated opacity for a list of `Cam`s."""
    bg = torch.zeros(3, device="cuda")
    out = []
    for cam in cams:
        pkg = render(cam, gaussians, PIPE, bg)
        n = gaussians.get_xyz.shape[0]
        alpha = render(cam, gaussians, PIPE, bg, override_color=torch.ones(n, 3, device="cuda"))["render"][0]
        inv = pkg["depth"][0]  # rasterizer returns sum_i alpha_i T_i / z_i (not alpha-normalised)
        depth = torch.where((alpha > 0.5) & (inv > 1e-8), alpha / inv.clamp_min(1e-8), torch.zeros_like(inv))
        out.append(dict(rgb=pkg["render"].clamp(0, 1), depth=depth, alpha=alpha))
    return out
