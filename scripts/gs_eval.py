"""Unified novel-view evaluation for reconstructions with *estimated* poses (Part 2/3).

Protocol (same for every unposed method):
 1. Sim(3)-align the estimated training cameras to their GT poses (R from the camera
    orientations, s and t from the centres; common.align_pose_sim3).
 2. Map each held-out GT test pose into the reconstruction frame with that Sim(3).
 3. Optional test-time pose refinement (TTO): freeze the Gaussians and optimise a
    small rigid correction per test view on the photometric loss, as in
    CF-3DGS / InstantSplat. This removes residual pose drift so the metric
    measures the reconstruction, not the alignment.
 4. PSNR / SSIM / LPIPS(vgg) with the official 3DGS metric code.

Waymo is evaluated at half resolution (960x640), matching Part 1 (-r 2).
"""
import fcntl
import hashlib
import importlib.metadata
import io
import json
import math
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image

from common import ROOT, align_pose_sim3, umeyama

GS = os.path.join(ROOT, "third_party", "gaussian-splatting")
sys.path.insert(0, GS)
from gaussian_renderer import render  # noqa: E402
from lpipsPyTorch import lpips  # noqa: E402
from scene.gaussian_model import GaussianModel  # noqa: E402
from utils.general_utils import build_rotation  # noqa: E402
from utils.image_utils import psnr  # noqa: E402
from utils.loss_utils import l1_loss  # noqa: E402
from utils.loss_utils import ssim as _ssim_conv  # noqa: E402

def ssim(img1, img2):
    """3DGS conv SSIM. On ROCm with MIOpen off: ATen's depthwise kernel, as CUDA uses, gives bit-identical values
    (MIOpen's Winograd differs by ~4e-6 and is 2x slower)."""
    if torch.version.hip:
        with torch.backends.cudnn.flags(enabled=False):
            return _ssim_conv(img1, img2)
    return _ssim_conv(img1, img2)


PIPE = SimpleNamespace(debug=False, antialiasing=False, compute_cov3D_python=False, convert_SHs_python=False)


def eval_scale(meta):
    return 0.5 if meta["name"].startswith("waymo") else 1.0


def projection(znear, zfar, K, W, H):
    """OpenGL-style projection with an off-centre principal point (MonoGS getProjectionMatrix2)."""
    fx, fy, cx, cy = K[0][0], K[1][1], K[0][2], K[1][2]
    # gives P[0,2] = 2cx/W - 1 and P[1,2] = 2cy/H - 1 under 3DGS's ndc2Pix
    left = znear / fx * (cx - W)
    right = znear / fx * cx
    top = znear / fy * cy
    bottom = znear / fy * (cy - H)
    P = torch.zeros(4, 4)
    P[0, 0] = 2.0 * znear / (right - left)
    P[1, 1] = 2.0 * znear / (top - bottom)
    P[0, 2] = (right + left) / (right - left)
    P[1, 2] = (top + bottom) / (top - bottom)
    P[3, 2] = 1.0
    P[2, 2] = zfar / (zfar - znear)
    P[2, 3] = -(zfar * znear) / (zfar - znear)
    return P


class Cam:
    """Minimal camera accepted by gaussian_renderer.render (pinhole, OpenCV c2w)."""

    def __init__(self, c2w, K, W, H, znear=0.01, zfar=1000.0):
        self.image_width, self.image_height = int(W), int(H)
        self.FoVx = 2 * math.atan(W / (2 * K[0][0]))
        self.FoVy = 2 * math.atan(H / (2 * K[1][1]))
        w2c = torch.tensor(np.linalg.inv(c2w), dtype=torch.float32)
        self.world_view_transform = w2c.T.cuda()
        P = projection(znear, zfar, K, W, H).T.cuda()
        self.full_proj_transform = self.world_view_transform @ P
        self.camera_center = torch.tensor(c2w[:3, 3], dtype=torch.float32).cuda()
        self.c2w = c2w


class Frozen:
    """The Gaussians with every tensor attribute detached. Test-time pose refinement must not leave gradients on the
    model: before 10-28 refine_pose accumulated them (~4000x one training step on 93% of the Gaussians), and part3_loop's
    next round took them into its first Adam steps (leaking eval-frame gradients) and then crawled with an inflated
    second moment."""

    def __init__(self, g):
        self.g = g

    def __getattr__(self, name):
        v = getattr(self.g, name)
        return v.detach() if torch.is_tensor(v) else v


class Rigid:
    """Gaussians seen through a rigid transform x -> R x + t (differentiable).
    Optimising (R, t) with the camera fixed is equivalent to refining the camera pose,
    which the official rasterizer cannot differentiate directly."""

    def __init__(self, g, q, t):
        self.g, self.q, self.t = g, q, t

    def __getattr__(self, name):
        return getattr(self.g, name)

    @property
    def get_xyz(self):
        R = build_rotation(self.q[None])[0]
        return self.g.get_xyz @ R.T + self.t

    @property
    def get_rotation(self):
        q = torch.nn.functional.normalize(self.q, dim=0)
        r = self.g.get_rotation
        w1, x1, y1, z1 = q
        w2, x2, y2, z2 = r.unbind(-1)
        return torch.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], -1)


def load_gt_image(meta, idx, scale):
    img = Image.open(os.path.join(meta["image_dir"], meta["names"][idx])).convert("RGB")
    if scale != 1.0:
        img = img.resize((round(img.width * scale), round(img.height * scale)))
    return torch.from_numpy(np.asarray(img)).float().permute(2, 0, 1).cuda() / 255.0


def scaled_K(meta, scale, K=None):
    """Intrinsics at the evaluation scale; K overrides the GT calibration (uncalibrated methods)."""
    K = np.array(meta["K"] if K is None else K, dtype=np.float64)
    K[:2] *= scale
    return K


def test_poses_in_recon_frame(meta, est_train_c2w, frames=None, alignment="orientation"):
    ids = sorted(est_train_c2w)
    if len(ids) < 2 or not set(ids).issubset(meta["splits"]["sparse_train"]):
        raise ValueError("Sim(3) requires at least two sparse-input camera poses")
    est = np.asarray([est_train_c2w[i] for i in ids], dtype=np.float64)
    gt = np.asarray(meta["c2w"], dtype=np.float64)[ids]
    if est.shape != (len(ids), 4, 4) or gt.shape != est.shape or not np.isfinite([est, gt]).all():
        raise ValueError("Invalid input camera matrices")
    if alignment == "orientation":
        s, R, t = align_pose_sim3(est, gt)
    elif alignment == "centres":
        s, R, t = umeyama(est[:, :3, 3], gt[:, :3, 3])
    else:
        raise ValueError(f"Unknown alignment: {alignment}")
    if not math.isfinite(s) or s <= 0 or not np.isfinite(R).all() or not np.isfinite(t).all():
        raise ValueError("Sim(3) must have finite parameters and positive scale")
    if not np.allclose(R.T @ R, np.eye(3), atol=1e-8) or not np.isclose(np.linalg.det(R), 1, atol=1e-8):
        raise ValueError("Sim(3) rotation is not proper orthogonal")
    aligned_centres = s * (est[:, :3, 3] @ R.T) + t
    aligned_rotations = R[None] @ est[:, :3, :3]
    angles = np.degrees(np.arccos(np.clip((np.trace(
        np.swapaxes(gt[:, :3, :3], 1, 2) @ aligned_rotations, axis1=1, axis2=2) - 1) / 2, -1, 1)))
    out = {}
    inverse_error = 0.0
    for j in (meta["splits"]["test"] if frames is None else frames):
        g = np.asarray(meta["c2w"][j], dtype=np.float64)
        if g.shape != (4, 4) or not np.isfinite(g).all():
            raise ValueError(f"Invalid target pose: {j}")
        c2w = np.eye(4)
        c2w[:3, :3] = R.T @ g[:3, :3]
        c2w[:3, 3] = R.T @ (g[:3, 3] - t) / s
        restored = np.eye(4)
        restored[:3, :3] = R @ c2w[:3, :3]
        restored[:3, 3] = s * R @ c2w[:3, 3] + t
        error = float(np.max(np.abs(restored - g)))
        inverse_error = max(inverse_error, error)
        if not np.allclose(restored, g, rtol=1e-8, atol=1e-8):
            raise ValueError(f"Sim(3) inverse mapping failed: {j}")
        out[j] = c2w
    sim = dict(scale=float(s), rotation=R.tolist(), translation=t.tolist(),
               direction="gt_xyz = scale * rotation @ recon_xyz + translation", alignment=alignment,
               input_ids=ids, input_residual=dict(
                   unaligned_numeric_centre_rmse=float(np.sqrt(np.mean(np.sum(
                       (est[:, :3, 3] - gt[:, :3, 3]) ** 2, axis=1)))),
                   aligned_centre_rmse=float(np.sqrt(np.mean(np.sum(
                       (aligned_centres - gt[:, :3, 3]) ** 2, axis=1)))),
                   aligned_rotation_mean_deg=float(angles.mean())),
               inverse_mapping_max_abs_error=inverse_error)
    return out, sim


def refine_pose(gaussians, cam, gt, bg, iters=300, lr=1e-3, extent=1.0):
    q = torch.tensor([1.0, 0, 0, 0], device="cuda", requires_grad=True)
    t_raw = torch.zeros(3, device="cuda", requires_grad=True)
    opt = torch.optim.Adam([q, t_raw], lr=lr)
    for _ in range(iters):
        img = render(cam, Rigid(Frozen(gaussians), q, t_raw * extent), PIPE, bg)["render"]
        loss = 0.8 * l1_loss(img, gt) + 0.2 * (1 - ssim(img, gt))
        opt.zero_grad()
        loss.backward()
        opt.step()
    return Rigid(Frozen(gaussians), q.detach(), (t_raw * extent).detach())


@torch.no_grad()
def metrics(img, gt):
    img = img.clamp(0, 1)[None]
    gt = gt[None]
    return dict(psnr=float(psnr(img, gt).mean()), ssim=float(ssim(img, gt)),
                lpips=float(lpips(img, gt, net_type="vgg")))


def _evaluate_legacy(gaussians, meta, test_c2w, tto_iters=300, save_dir=None, white_bg=False, K=None):
    """Render every test view; returns per-view and mean metrics with and without TTO.
    K: the reconstruction's own intrinsics (original resolution) if it is uncalibrated."""
    scale = eval_scale(meta)
    K = scaled_K(meta, scale, K)
    W, H = round(meta["width"] * scale), round(meta["height"] * scale)
    bg = torch.tensor([1.0, 1, 1] if white_bg else [0.0, 0, 0], device="cuda")
    xyz = gaussians.get_xyz.detach()
    extent = float((xyz - xyz.median(0).values).norm(dim=1).median())
    rows = []
    for j, c2w in sorted(test_c2w.items()):
        cam = Cam(c2w, K, W, H)
        gt = load_gt_image(meta, j, scale)
        with torch.no_grad():
            raw = render(cam, gaussians, PIPE, bg)["render"]
        row = dict(frame=j, **{f"{k}_noTTO": v for k, v in metrics(raw, gt).items()})
        out = raw
        if tto_iters > 0:
            refined = refine_pose(gaussians, cam, gt, bg, iters=tto_iters, extent=extent)
            with torch.no_grad():
                out = render(cam, refined, PIPE, bg)["render"]
            row.update(metrics(out, gt))
        rows.append(row)
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
            vis = torch.cat([out.clamp(0, 1), gt], 2).permute(1, 2, 0).cpu().numpy()
            Image.fromarray((vis * 255).astype(np.uint8)).save(os.path.join(save_dir, f"{j:05d}.png"))
    mean = {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k != "frame"}
    return dict(mean=mean, per_view=rows)


def _file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _json_sha256(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode()).hexdigest()


def _atomic_eval_json(path, value):
    path = Path(path)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    created = False
    try:
        with temporary.open("x") as stream:
            created = True
            json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        if created:
            temporary.unlink(missing_ok=True)


def _local_lpips(device, dual):
    from lpipsPyTorch.modules.lpips import LPIPS as LegacyLPIPS
    from lpipsPyTorch.modules.networks import BaseNet, LinLayers, VGG16
    from torchvision import models

    cache = Path(torch.hub.get_dir()) / "checkpoints"
    files = {"vgg_imagenet": cache / "vgg16-397923af.pth", "vgg_calibration": cache / "vgg.pth"}
    if dual:
        import lpips as alex_lpips
        files.update(alex_imagenet=cache / "alexnet-owt-7be5be79.pth",
                     alex_calibration=Path(alex_lpips.__file__).parent / "weights" / "v0.1" / "alex.pth")
    missing = [str(path) for path in files.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("LPIPS requires existing local weights; downloads disabled: " + ", ".join(missing))
    identities = {name: dict(path=str(path.resolve()), sha256=_file_sha256(path)) for name, path in files.items()}
    expected_hashes = dict(
        vgg_imagenet="397923af8e79cdbb6a7127f12361acd7a2f83e06b05044ddf496e83de57a5bf0",
        vgg_calibration="a78928a0af1e5f0fcb1f3b9e8f8c3a2a5a3de244d830ad5c1feddc79b8432868",
        alex_imagenet="7be5be791159472b1fbf3c69796f7cb30dca7ad8466c2df70058c37116cdee02",
        alex_calibration="df73285e35b22355a2df87cdb6b70b343713b667eddbda73e1977e0c860835c0",
    )
    for name, entry in identities.items():
        if entry["sha256"] != expected_hashes[name]:
            raise ValueError(f"LPIPS weight checksum mismatch: {name}")
    with torch.random.fork_rng(devices=[]):
        vgg = LegacyLPIPS.__new__(LegacyLPIPS)
        torch.nn.Module.__init__(vgg)
        vgg.net = VGG16.__new__(VGG16)
        BaseNet.__init__(vgg.net)
        vgg.net.layers = models.vgg16(weights=None).features
        vgg.net.target_layers = [4, 9, 16, 23, 30]
        vgg.net.n_channels_list = [64, 128, 256, 512, 512]
        backbone = torch.load(files["vgg_imagenet"], map_location="cpu", weights_only=True)
        vgg.net.layers.load_state_dict({key.removeprefix("features."): value for key, value in backbone.items()
                                       if key.startswith("features.")}, strict=True)
        del backbone
        vgg.lin = LinLayers(vgg.net.n_channels_list)
        calibration = torch.load(files["vgg_calibration"], map_location="cpu", weights_only=True)
        vgg.lin.load_state_dict({key.replace("lin", "").replace("model.", ""): value
                                for key, value in calibration.items()}, strict=True)
        vgg.eval().requires_grad_(False)
        alex = None
        if dual:
            alex = alex_lpips.LPIPS(net="alex", version="0.1", pretrained=False, pnet_rand=True, verbose=False)
            backbone = torch.load(files["alex_imagenet"], map_location="cpu", weights_only=True)
            calibration = torch.load(files["alex_calibration"], map_location="cpu", weights_only=True)
            expected_calibration = {f"lin{i}.model.1.weight" for i in range(5)}
            if set(calibration) != expected_calibration:
                raise ValueError("Unexpected Alex LPIPS calibration keys")
            state = {}
            for key, initial in alex.state_dict().items():
                if key.startswith("net."):
                    _, _, layer, parameter = key.split(".")
                    state[key] = backbone[f"features.{layer}.{parameter}"]
                elif key.startswith("lins."):
                    _, layer, suffix = key.split(".", 2)
                    state[key] = calibration[f"lin{layer}.{suffix}"]
                elif key.startswith("lin"):
                    state[key] = calibration[key]
                elif key in ("scaling_layer.shift", "scaling_layer.scale"):
                    state[key] = initial
                else:
                    raise ValueError(f"Unexpected Alex LPIPS tensor: {key}")
            alex.load_state_dict(state, strict=True)
            alex.eval().requires_grad_(False)
            del backbone, calibration, state
    metadata = dict(weights=identities, vgg_implementation="lpipsPyTorch 0.1; existing [0,1] input convention",
                    alex_implementation="lpips 0.1 Alex; [0,1] mapped to [-1,1]" if dual else None,
                    clamp="render and GT [0,1]; no PNG quantization",
                    lpips_package_version=importlib.metadata.version("lpips") if dual else None)
    return vgg.to(device), alex.to(device) if alex is not None else None, metadata


@torch.no_grad()
def _named_metrics(img, gt, vgg, alex):
    a, b = img.clamp(0, 1)[None], gt.clamp(0, 1)[None]
    values = dict(psnr=float(psnr(a, b).mean()), ssim=float(ssim(a, b)), lpips_vgg=float(vgg(a, b)))
    if alex is not None:
        values["lpips_alex"] = float(alex(a * 2 - 1, b * 2 - 1))
    if not all(math.isfinite(value) for value in values.values()):
        raise ValueError("Non-finite image metric")
    return values


def _gaussian_snapshot(gaussians):
    tensors = {}
    digest = hashlib.sha256()
    for name, value in sorted(vars(gaussians).items()):
        if not torch.is_tensor(value):
            continue
        if value.grad is not None:
            raise RuntimeError(f"Gaussian has a gradient before evaluation: {name}")
        saved = value.detach().cpu().clone()
        if not torch.isfinite(saved).all():
            raise ValueError(f"Non-finite Gaussian tensor: {name}")
        tensors[name] = (value, value._version, value.requires_grad, saved)
        digest.update(f"{name}:{saved.dtype}:{tuple(saved.shape)}".encode())
        digest.update(saved.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    if not tensors:
        raise ValueError("No Gaussian tensors to verify")
    metadata = {name: getattr(gaussians, name) for name in ("active_sh_degree", "max_sh_degree", "spatial_lr_scale")}
    digest.update(json.dumps(metadata, sort_keys=True, allow_nan=False).encode())
    return dict(tensors=tensors, metadata=metadata, sha256=digest.hexdigest())


def _check_gaussians(gaussians, snapshot, values=False):
    names = {name for name, value in vars(gaussians).items() if torch.is_tensor(value)}
    if names != set(snapshot["tensors"]):
        raise RuntimeError("Gaussian tensor attributes changed during evaluation")
    for name, (original, version, requires_grad, saved) in snapshot["tensors"].items():
        current = getattr(gaussians, name)
        if current is not original or current._version != version or current.requires_grad != requires_grad:
            raise RuntimeError(f"Gaussian tensor identity/version changed: {name}")
        if current.grad is not None:
            raise RuntimeError(f"Evaluation left a Gaussian gradient: {name}")
        if values and not torch.equal(current.detach().cpu(), saved):
            raise RuntimeError(f"Gaussian values changed during evaluation: {name}")
    if any(getattr(gaussians, name) != value for name, value in snapshot["metadata"].items()):
        raise RuntimeError("Gaussian rendering metadata changed during evaluation")
    return dict(enabled=True, tensor_count=len(names), versions_and_gradients_unchanged=True,
                values_unchanged=bool(values), gaussian_sha256=snapshot["sha256"])


def _correction_record(q, t, c2w):
    q, t = np.asarray(q, dtype=np.float64), np.asarray(t, dtype=np.float64)
    if q.shape != (4,) or t.shape != (3,) or not np.isfinite(q).all() or not np.isfinite(t).all():
        raise ValueError("Non-finite TTO correction")
    norm = float(np.linalg.norm(q))
    if not math.isfinite(norm) or norm <= 1e-12:
        raise ValueError("Invalid TTO quaternion")
    w, x, y, z = q / norm
    matrix = np.eye(4)
    matrix[:3, :3] = [[1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)],
                     [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
                     [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]]
    matrix[:3, 3] = t
    effective_c2w = np.linalg.inv(matrix) @ c2w
    return dict(quaternion_wxyz=q.tolist(), translation=t.tolist(), matrix=matrix.tolist(),
                direction="corrected_xyz = R @ original_xyz + t; effective_c2w = inv(matrix) @ initial_c2w",
                effective_c2w=effective_c2w.tolist())


def _validate_frame_record(record, frame, c2w, settings_hash, metric_keys, gaussian_sha256,
                           tto_iters, render_file, quantization_bridge):
    if record.get("schema") != "cv.gs_eval.frame.v1" or record.get("complete") is not True:
        raise ValueError(f"Incomplete frame record: {frame}")
    if (record.get("settings_sha256") != settings_hash or record.get("frame") != frame
            or record.get("tto_iters") != tto_iters):
        raise ValueError(f"Frame identity mismatch: {frame}")
    saved_pose = np.asarray(record.get("initial_c2w"), dtype=np.float64)
    if saved_pose.shape != (4, 4) or not np.array_equal(saved_pose, c2w):
        raise ValueError(f"Initial camera mismatch: {frame}")
    values = record.get("metrics", {})
    if set(values) != set(metric_keys) or not all(isinstance(value, (int, float)) and math.isfinite(value)
                                                for value in values.values()):
        raise ValueError(f"Invalid frame metrics: {frame}")
    correction = record.get("correction", {})
    expected = _correction_record(correction.get("quaternion_wxyz"), correction.get("translation"), c2w)
    for name in ("matrix", "effective_c2w"):
        actual = np.asarray(correction.get(name), dtype=np.float64)
        if actual.shape != (4, 4) or not np.allclose(actual, expected[name], rtol=1e-10, atol=1e-10):
            raise ValueError(f"TTO correction mismatch: {frame}")
    frozen = record.get("frozen", {})
    if frozen.get("versions_and_gradients_unchanged") is not True or frozen.get("gaussian_sha256") != gaussian_sha256:
        raise ValueError(f"Missing frozen-Gaussian verification: {frame}")
    if not isinstance(record.get("elapsed_s"), (int, float)) or not math.isfinite(record["elapsed_s"]) or record["elapsed_s"] < 0:
        raise ValueError(f"Invalid frame timing: {frame}")
    if record.get("render_file") != render_file:
        raise ValueError(f"Saved render identity mismatch: {frame}")
    if render_file is not None:
        path = Path(render_file)
        if not path.is_file() or _file_sha256(path) != record.get("render_sha256"):
            raise ValueError(f"Saved render missing or modified: {frame}")
    elif record.get("render_sha256") is not None:
        raise ValueError(f"Unexpected render checksum: {frame}")
    bridge = record.get("quantization_bridge")
    if quantization_bridge:
        if not isinstance(bridge, dict) or bridge.get("conversion") != "clamp[0,1]*255 -> uint8 truncate -> float32/255; render and GT":
            raise ValueError(f"Missing quantization bridge: {frame}")
        quantized, deltas = bridge.get("quantized_metrics", {}), bridge.get("quantized_minus_float", {})
        if set(quantized) != set(metric_keys) or set(deltas) != set(metric_keys):
            raise ValueError(f"Incomplete quantization bridge: {frame}")
        for key in metric_keys:
            if (not isinstance(quantized[key], (int, float)) or not math.isfinite(quantized[key])
                    or not isinstance(deltas[key], (int, float)) or not math.isfinite(deltas[key])
                    or not math.isclose(deltas[key], quantized[key] - values[key], rel_tol=1e-10, abs_tol=1e-10)):
                raise ValueError(f"Invalid quantization bridge metric: {frame}")
    elif bridge is not None:
        raise ValueError(f"Unexpected quantization bridge: {frame}")
    return dict(frame=frame, **values)


@torch.no_grad()
def _quantized_metrics(img, gt, vgg, alex):
    a = (img.clamp(0, 1) * 255).to(torch.uint8).float() / 255
    b = (gt.clamp(0, 1) * 255).to(torch.uint8).float() / 255
    return _named_metrics(a, b, vgg, alex)


def _save_eval_png(path, image, resume):
    with io.BytesIO() as stream:
        image.save(stream, format="PNG")
        content = stream.getvalue()
    if path.exists():
        if resume and _file_sha256(path) == hashlib.sha256(content).hexdigest():
            return
        raise FileExistsError(f"Refusing to overwrite a saved render: {path}")
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    created = False
    try:
        with temporary.open("xb") as stream:
            created = True
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
    finally:
        if created:
            temporary.unlink(missing_ok=True)


def evaluate(gaussians, meta, test_c2w, tto_iters=300, save_dir=None, white_bg=False, K=None, *,
             scale=None, dual_lpips=False, record_dir=None, identity=None, verify_frozen=False,
             quantization_bridge=False):
    modern = scale is not None or dual_lpips or record_dir is not None or verify_frozen or quantization_bridge
    if not modern:
        return _evaluate_legacy(gaussians, meta, test_c2w, tto_iters, save_dir, white_bg, K)
    scale = eval_scale(meta) if scale is None else float(scale)
    if not math.isfinite(scale) or scale <= 0 or not isinstance(tto_iters, int) or tto_iters < 0:
        raise ValueError("Evaluation scale must be positive and TTO iterations non-negative")
    if not test_c2w or any(not isinstance(frame, (int, np.integer)) or frame < 0 for frame in test_c2w):
        raise ValueError("Evaluation requires nonempty integer frame IDs")
    poses = {int(frame): np.asarray(pose, dtype=np.float64) for frame, pose in sorted(test_c2w.items())}
    if any(pose.shape != (4, 4) or not np.isfinite(pose).all() for pose in poses.values()):
        raise ValueError("Evaluation camera matrices must be finite 4x4 arrays")
    if any(frame >= len(meta["names"]) for frame in poses):
        raise ValueError("Evaluation frame is outside the dataset")
    if record_dir is not None and identity is None:
        raise ValueError("Persistent evaluation requires an explicit source/protocol identity")
    if quantization_bridge and (not dual_lpips or record_dir is None):
        raise ValueError("Quantization bridge requires dual LPIPS and persistent frame records")
    K = scaled_K(meta, scale, K)
    W, H = round(meta["width"] * scale), round(meta["height"] * scale)
    if K.shape != (3, 3) or not np.isfinite(K).all() or K[0, 0] <= 0 or K[1, 1] <= 0 or min(W, H) <= 0:
        raise ValueError("Invalid evaluation image dimensions or intrinsics")
    checked = verify_frozen or record_dir is not None
    snapshot = _gaussian_snapshot(gaussians) if checked else None
    vgg, alex, metric_identity = _local_lpips(gaussians.get_xyz.device, dual_lpips)
    xyz = gaussians.get_xyz.detach()
    extent = float((xyz - xyz.median(0).values).norm(dim=1).median())
    if not math.isfinite(extent) or extent <= 0:
        raise ValueError("Invalid Gaussian extent")
    settings = dict(schema="cv.gs_eval.settings.v1", identity=identity, scene=meta["name"],
                    frames=list(poses), image_names=[meta["names"][frame] for frame in poses],
                    initial_c2w={str(frame): pose.tolist() for frame, pose in poses.items()},
                    K=K.tolist(), width=W, height=H, scale=scale, white_bg=bool(white_bg),
                    tto_iters=tto_iters, tto_lr=1e-3, tto_loss="0.8*L1+0.2*(1-SSIM)",
                    tto_extent=extent, tto_initial_quaternion=[1, 0, 0, 0], tto_initial_translation=[0, 0, 0],
                    dual_lpips=bool(dual_lpips), metric_identity=metric_identity,
                    quantization_bridge=bool(quantization_bridge),
                    resize="Pillow RGB resize default, no crop", pillow=importlib.metadata.version("Pillow"),
                    torch=str(torch.__version__), numpy=np.__version__,
                    gs_eval_sha256=_file_sha256(__file__),
                    gaussian_sha256=snapshot["sha256"] if snapshot else None,
                    verify_frozen=bool(checked), save_dir=str(Path(save_dir).resolve()) if save_dir else None)
    settings = json.loads(json.dumps(settings, allow_nan=False))
    settings_hash = _json_sha256(settings)
    metric_keys = ["psnr", "ssim", "lpips_vgg"] + (["lpips_alex"] if dual_lpips else [])
    metric_keys += [f"{key}_noTTO" for key in tuple(metric_keys)]
    directory, lock, lock_acquired = None, None, False
    try:
        if record_dir is not None:
            directory = Path(record_dir)
            directory.mkdir(parents=True, exist_ok=True)
            lock = (directory / ".eval.lock").open("a+")
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            lock_acquired = True
            if (directory / "integrity_failed.json").exists():
                raise RuntimeError("A previous frozen-Gaussian check failed; frame records cannot be reused")
            manifest_path = directory / "manifest.json"
            if manifest_path.exists():
                manifest = json.loads(manifest_path.read_text())
                if manifest.get("settings_sha256") != settings_hash or manifest.get("settings") != settings:
                    raise ValueError("Existing evaluation has a different identity or settings")
            else:
                if any(path.name != ".eval.lock" for path in directory.iterdir()):
                    raise ValueError("Refusing to adopt a nonempty evaluation directory without a manifest")
                _atomic_eval_json(manifest_path, dict(settings_sha256=settings_hash, settings=settings))
            expected_files = {f"frame_{frame:05d}.json" for frame in poses}
            if any(path.name not in expected_files for path in directory.glob("frame_*.json")):
                raise ValueError("Evaluation directory contains frames outside the manifest")
            complete_path = directory / "complete.json"
            if complete_path.exists():
                previous = json.loads(complete_path.read_text())
                if (previous.get("schema") != "cv.gs_eval.complete.v1" or previous.get("complete") is not True
                        or previous.get("settings_sha256") != settings_hash or previous.get("frames") != list(poses)
                        or set(previous.get("frame_records", {})) != expected_files):
                    raise ValueError("Completed evaluation manifest is inconsistent")
                for filename, digest in previous["frame_records"].items():
                    path = directory / filename
                    if not path.is_file() or _file_sha256(path) != digest:
                        raise ValueError(f"Completed frame record missing or modified: {filename}")
        bg = torch.tensor([1.0, 1, 1] if white_bg else [0.0, 0, 0], device=xyz.device)
        rows, frame_records, bridges = [], {}, []
        for frame, c2w in poses.items():
            record_path = directory / f"frame_{frame:05d}.json" if directory is not None else None
            expected_render = str((Path(save_dir) / f"{frame:05d}.png").resolve()) if save_dir else None
            if record_path is not None and record_path.exists():
                record = json.loads(record_path.read_text())
                row = _validate_frame_record(record, frame, c2w, settings_hash, metric_keys, snapshot["sha256"],
                                                 tto_iters, expected_render, quantization_bridge)
                _check_gaussians(gaussians, snapshot)
            else:
                started = time.monotonic()
                cam = Cam(c2w, K, W, H)
                gt = load_gt_image(meta, frame, scale)
                if tuple(gt.shape) != (3, H, W):
                    raise ValueError(f"Image/intrinsics dimensions do not agree: {frame}")
                with torch.no_grad():
                    raw = render(cam, gaussians, PIPE, bg)["render"]
                baseline = _named_metrics(raw, gt, vgg, alex)
                quantized_baseline = _quantized_metrics(raw, gt, vgg, alex) if quantization_bridge else None
                row = dict(frame=frame, **{f"{key}_noTTO": value for key, value in baseline.items()})
                quantized = {f"{key}_noTTO": value for key, value in quantized_baseline.items()} if quantization_bridge else None
                out = raw
                correction = _correction_record([1, 0, 0, 0], [0, 0, 0], c2w)
                if tto_iters:
                    refined = refine_pose(gaussians, cam, gt, bg, iters=tto_iters, extent=extent)
                    with torch.no_grad():
                        out = render(cam, refined, PIPE, bg)["render"]
                    row.update(_named_metrics(out, gt, vgg, alex))
                    if quantization_bridge:
                        quantized.update(_quantized_metrics(out, gt, vgg, alex))
                    correction = _correction_record(refined.q.cpu().numpy(), refined.t.cpu().numpy(), c2w)
                else:
                    row.update(baseline)
                    if quantization_bridge:
                        quantized.update(quantized_baseline)
                frozen = _check_gaussians(gaussians, snapshot) if checked else dict(enabled=False)
                render_file = None
                if save_dir:
                    destination = Path(save_dir)
                    destination.mkdir(parents=True, exist_ok=True)
                    render_file = destination / f"{frame:05d}.png"
                    vis = torch.cat([out.clamp(0, 1), gt], 2).permute(1, 2, 0).cpu().numpy()
                    _save_eval_png(render_file, Image.fromarray((vis * 255).astype(np.uint8)), directory is not None)
                record = dict(schema="cv.gs_eval.frame.v1", complete=True, frame=frame,
                              frame_name=meta["names"][frame], settings_sha256=settings_hash,
                              metrics={key: row[key] for key in metric_keys}, initial_c2w=c2w.tolist(),
                              correction=correction, tto_iters=tto_iters, frozen=frozen,
                              elapsed_s=time.monotonic() - started,
                              render_file=str(render_file.resolve()) if render_file is not None else None,
                              render_sha256=_file_sha256(render_file) if render_file is not None else None,
                              quantization_bridge=dict(
                                  conversion="clamp[0,1]*255 -> uint8 truncate -> float32/255; render and GT",
                                  quantized_metrics=quantized,
                                  quantized_minus_float={key: quantized[key] - row[key] for key in metric_keys}
                              ) if quantization_bridge else None)
                if record_path is not None:
                    _validate_frame_record(record, frame, c2w, settings_hash, metric_keys, snapshot["sha256"],
                                                 tto_iters, expected_render, quantization_bridge)
                    _atomic_eval_json(record_path, record)
            rows.append(row)
            if quantization_bridge:
                bridges.append(record["quantization_bridge"])
            if record_path is not None:
                frame_records[record_path.name] = _file_sha256(record_path)
        if [row["frame"] for row in rows] != list(poses) or any(set(row) != {"frame", *metric_keys} for row in rows):
            raise RuntimeError("Cannot aggregate an incomplete or inconsistent evaluation")
        frozen = _check_gaussians(gaussians, snapshot, values=True) if checked else dict(enabled=False)
        result = dict(mean={key: float(np.mean([row[key] for row in rows])) for key in metric_keys},
                      per_view=rows, complete=True, settings_sha256=settings_hash, settings=settings, frozen=frozen)
        if quantization_bridge:
            result["quantization_bridge"] = dict(
                mean={key: float(np.mean([bridge["quantized_metrics"][key] for bridge in bridges])) for key in metric_keys},
                quantized_minus_float={key: float(np.mean([bridge["quantized_minus_float"][key] for bridge in bridges]))
                                       for key in metric_keys})
        if directory is not None:
            _atomic_eval_json(directory / "complete.json", dict(schema="cv.gs_eval.complete.v1", complete=True,
                              settings_sha256=settings_hash, frames=list(poses), frame_records=frame_records,
                              mean=result["mean"], frozen=frozen, quantization_bridge=result.get("quantization_bridge")))
        return result
    except BaseException as error:
        if snapshot is not None:
            try:
                _check_gaussians(gaussians, snapshot, values=True)
            except RuntimeError as failure:
                if directory is not None and lock_acquired:
                    _atomic_eval_json(directory / "integrity_failed.json", dict(settings_sha256=settings_hash,
                                      error=type(failure).__name__))
                raise failure from error
        raise
    finally:
        if lock is not None:
            lock.close()


def load_gaussians(ply, sh_degree=None):
    if sh_degree is None:
        from plyfile import PlyData
        n_rest = sum(p.name.startswith("f_rest_") for p in PlyData.read(ply).elements[0].properties)
        sh_degree = int(round(math.sqrt((n_rest + 3) / 3))) - 1
    g = GaussianModel(sh_degree)
    g.load_ply(ply)
    g.active_sh_degree = sh_degree
    return g
