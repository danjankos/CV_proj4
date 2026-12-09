"""Part 1 / Plan B: VGGT feed-forward cameras + depth -> COLMAP model.

Follows the feed-forward (no BA) branch of the official vggt/demo_colmap.py,
with four memory changes so ~300 frames (~400k tokens in global attention)
fit on a 24 GB RTX 4090:
  * images are loaded directly at 518 (the official demo first puts all frames on
    the GPU at 1024, ~3.5 GB for 279 frames, then downsamples to 518);
  * each transformer block is evaluated in token chunks: qkv/RoPE/MLP are per-token
    and attention sees all keys, so the result equals the unchunked block up to
    floating-point summation order;
  * cached layer outputs are parked on the CPU while the aggregator runs;
  * weights are cast to bf16 (official: fp32 weights under bf16 autocast). On the
    first 80 re10k_1 frames this moved camera centres by 0.3% of the scene extent and
    rotations by 0.6 deg, with the same error vs GT (ATE 0.0174 vs 0.0175).
--model omega: VGGT-Omega-1B-512 (facebookresearch/vggt-omega, checkpoints/VGGT-Omega/
vggt_omega_1b_512.pt) instead, with its own preprocessing (no square padding; "balanced": about
512^2 pixels per frame, e.g. 624x416 for Waymo, 512x512 for the 256^2 scenes) and official fp32
weights under bf16 autocast. Only memory change: the four cached layer outputs (fp32, ~10 GB
for 300 frames) are parked on the CPU while the aggregator runs and moved back for the heads,
which then run exactly as in VGGTOmega.forward. Points are kept above the 20th confidence
percentile, as in the official demo.
Writes outputs/part1/<scene>/<tag>/{images/, sparse/0/, init.json}.
"""
import argparse
import glob
import os
import shutil
import sys
import time

import numpy as np
import pycolmap
import torch
import trimesh

from common import ROOT, load_scene, link_images, read_colmap_c2w, pose_errors, write_json

sys.path.insert(0, os.path.join(ROOT, "third_party", "vggt"))
from demo_colmap import rename_colmap_recons_and_rescale_camera  # noqa: E402
from vggt.dependency.np_to_pycolmap import batch_np_matrix_to_pycolmap_wo_track  # noqa: E402
from vggt.layers.block import Block  # noqa: E402
from vggt.models.aggregator import Aggregator, slice_expand_and_flatten  # noqa: E402
from vggt.models.vggt import VGGT  # noqa: E402
from vggt.utils.geometry import unproject_depth_map_to_point_map  # noqa: E402
from vggt.utils.helper import create_pixel_coordinate_grid, randomly_limit_trues  # noqa: E402
from vggt.utils.load_fn import load_and_preprocess_images_square  # noqa: E402
from vggt.utils.pose_enc import pose_encoding_to_extri_intri  # noqa: E402

WEIGHTS = os.path.join(ROOT, "checkpoints", "VGGT-1B", "model.safetensors")
OMEGA_WEIGHTS = os.path.join(ROOT, "checkpoints", "VGGT-Omega", "vggt_omega_1b_512.pt")
RES = 518


def make_chunked_forward(chunk):
    """Inference-only Block.forward that never materialises per-token temporaries
    for all N tokens at once (only q, k, v and the output)."""
    import torch.nn.functional as F

    def forward(self, x, pos=None):
        B, N, C = x.shape
        if self.training or B * N <= chunk:
            return orig_forward(self, x, pos=pos)
        if B > 1:  # frame attention: frames are independent, split the batch
            step = max(1, chunk // N)
            return torch.cat([orig_forward(self, x[b:b + step], pos=None if pos is None else pos[b:b + step])
                              for b in range(0, B, step)])
        attn = self.attn
        H, D = attn.num_heads, attn.head_dim
        q = k = v = None
        for s in range(0, N, chunk):
            e = min(s + chunk, N)
            qkv = attn.qkv(self.norm1(x[:, s:e])).reshape(B, e - s, 3, H, D).permute(2, 0, 3, 1, 4)
            qs, ks, vs = qkv.unbind(0)
            qs, ks = attn.q_norm(qs), attn.k_norm(ks)
            if attn.rope is not None:
                qs, ks = attn.rope(qs, pos[:, s:e]), attn.rope(ks, pos[:, s:e])
            if q is None:  # keep q/k/v in the autocast dtype (bf16), not the fp32 residual dtype
                q, k, v = (x.new_empty(B, H, N, D, dtype=t.dtype) for t in (qs, ks, vs))
            q[:, :, s:e], k[:, :, s:e], v[:, :, s:e] = qs, ks, vs
        out = torch.empty_like(x)
        for s in range(0, N, chunk):
            e = min(s + chunk, N)
            o = F.scaled_dot_product_attention(q[:, :, s:e], k, v)
            o = attn.proj(o.transpose(1, 2).reshape(B, e - s, C))
            xs = x[:, s:e] + self.ls1(o)
            out[:, s:e] = xs + self.ls2(self.mlp(self.norm2(xs)))
        return out

    orig_forward = Block.forward
    return forward


def offload_aggregator_forward(self, images):
    """Aggregator.forward from vggt (models/aggregator.py) with one change: each cached
    layer output is moved to CPU as soon as it is produced, so the four cached
    (S x P x 2C) tensors do not sit on the GPU during the remaining attention blocks.
    The caller moves them back before running the heads."""
    B, S, C_in, H, W = images.shape
    images = (images - self._resnet_mean) / self._resnet_std
    images = images.view(B * S, C_in, H, W)
    patch_tokens = self.patch_embed(images)
    if isinstance(patch_tokens, dict):
        patch_tokens = patch_tokens["x_norm_patchtokens"]
    _, P, C = patch_tokens.shape
    camera_token = slice_expand_and_flatten(self.camera_token, B, S)
    register_token = slice_expand_and_flatten(self.register_token, B, S)
    tokens = torch.cat([camera_token, register_token, patch_tokens], dim=1)
    pos = None
    if self.rope is not None:
        pos = self.position_getter(B * S, H // self.patch_size, W // self.patch_size, device=images.device)
    if self.patch_start_idx > 0:
        pos = pos + 1
        pos_special = torch.zeros(B * S, self.patch_start_idx, 2).to(images.device).to(pos.dtype)
        pos = torch.cat([pos_special, pos], dim=1)
    _, P, C = tokens.shape
    frame_idx = global_idx = 0
    output_list = []
    for _ in range(self.aa_block_num):
        for attn_type in self.aa_order:
            if attn_type == "frame":
                tokens, frame_idx, frame_intermediates = self._process_frame_attention(
                    tokens, B, S, P, C, frame_idx, pos=pos)
            elif attn_type == "global":
                tokens, global_idx, global_intermediates = self._process_global_attention(
                    tokens, B, S, P, C, global_idx, pos=pos)
            else:
                raise ValueError(f"Unknown attention type: {attn_type}")
        for i in range(len(frame_intermediates)):
            if len(output_list) in self.cached_layer_indices:
                output_list.append(torch.cat([frame_intermediates[i], global_intermediates[i]], dim=-1).cpu())
            else:
                output_list.append(None)
    del frame_intermediates
    del global_intermediates
    return output_list, self.patch_start_idx


def vggt_infer(paths, fp32_weights=False, chunk=16384, offload=True):
    """Run VGGT on image paths (square-padded to 518). Returns OpenCV w2c extrinsics (S,3,4),
    intrinsics at 518 (S,3,3), depth/conf maps, the 518 images, crop coords and timings."""
    timing = {}
    t = time.time()
    from safetensors.torch import load_file
    model = VGGT()
    model.load_state_dict(load_file(WEIGHTS))
    dtype = torch.bfloat16
    model = model.eval().cuda()
    if not fp32_weights:
        model = model.to(dtype)
    if chunk > 0:
        Block.forward = make_chunked_forward(chunk)
    if offload:
        Aggregator.forward = offload_aggregator_forward
    timing["load_model_s"] = time.time() - t

    t = time.time()
    images, coords = load_and_preprocess_images_square(paths, RES)  # (S, 3, 518, 518) on CPU
    timing["load_images_s"] = time.time() - t

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t = time.time()
    with torch.no_grad(), torch.cuda.amp.autocast(dtype=dtype):
        x = images.cuda()[None]
        if not fp32_weights:
            x = x.to(dtype)
        tokens, ps_idx = model.aggregator(x)
        tokens = [t if t is None else t.cuda() for t in tokens]
        pose_enc = model.camera_head(tokens)[-1]
        extrinsic, intrinsic = pose_encoding_to_extri_intri(pose_enc.float(), x.shape[-2:])
        depth_map, depth_conf = model.depth_head(tokens, x, ps_idx)
    torch.cuda.synchronize()
    timing["network_s"] = time.time() - t
    timing["peak_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9
    out = dict(extrinsic=extrinsic[0].cpu().numpy(), intrinsic=intrinsic[0].cpu().numpy(),
               depth=depth_map[0].float().cpu().numpy(), conf=depth_conf[0].float().cpu().numpy(),
               images=images, coords=coords, timing=timing)
    del tokens, x, model
    torch.cuda.empty_cache()
    return out


def omega_aggregator_forward(self, images):
    """vggt_omega Aggregator.forward with each cached output moved to the CPU when produced. With
    self.frame_chunk set, the per-frame parts (patch embedding, frame attention) run on that many frames
    at a time: the same function, less peak memory (fallback after an OOM, e.g. dl3dv_2: 306 frames)."""
    chunk = getattr(self, "frame_chunk", None)

    def per_frame(fn, x):
        return fn(x) if not chunk else torch.cat([fn(x[i:i + chunk]) for i in range(0, len(x), chunk)])

    def embed(x):
        p = self.patch_embed(x)
        return p["x_norm_patchtokens"] if isinstance(p, dict) else p

    batch_size, num_frames, num_channels, height, width = images.shape
    images = (images - self._resnet_mean) / self._resnet_std
    images = images.view(batch_size * num_frames, num_channels, height, width)
    from vggt_omega.models.aggregator import slice_expand_and_flatten as omega_expand
    camera_token = omega_expand(self.camera_token, batch_size, num_frames)
    register_token = omega_expand(self.register_token, batch_size, num_frames)
    patch_tokens = per_frame(embed, images)
    tokens = torch.cat([camera_token, register_token, patch_tokens], dim=1)
    _, num_tokens, embed_dim = tokens.shape
    with torch.no_grad():
        rope_sin, rope_cos = self.rope_embed(H=height // self.patch_size, W=width // self.patch_size)
        frame_rope = (rope_sin.to(device=patch_tokens.device, dtype=torch.float32),
                      rope_cos.to(device=patch_tokens.device, dtype=torch.float32))
    outputs = []
    for block_idx in range(self.depth):
        tokens = per_frame(lambda t: self._run_block(self.frame_blocks[block_idx], t, frame_rope),
                           tokens.view(batch_size * num_frames, num_tokens, embed_dim))
        frame_tokens = tokens.view(batch_size, num_frames, num_tokens, embed_dim)
        tokens = self._run_inter_frame_attention_block(tokens, batch_size, num_frames, num_tokens, embed_dim,
                                                       block_idx, self.inter_frame_attention_types[block_idx])
        outputs.append(torch.cat([frame_tokens, tokens], dim=-1).cpu() if block_idx in self.cached_layer_indices
                       else None)
    return outputs, self.patch_token_start


def load_omega(offload=True):
    """VGGT-Omega-1B-512 (fp32 weights, on the CPU; move it with .cuda())."""
    sys.path.insert(0, os.path.join(ROOT, "third_party", "vggt-omega"))
    from vggt_omega.models import VGGTOmega
    from vggt_omega.models.aggregator import Aggregator as OmegaAggregator
    model = VGGTOmega()
    model.load_state_dict(torch.load(OMEGA_WEIGHTS, map_location="cpu", weights_only=True), strict=True)
    if offload:
        OmegaAggregator.forward = omega_aggregator_forward
    return model.eval()


def omega_preprocess(pils, res=512, mode="balanced"):
    """VGGT-Omega's load_and_preprocess_images on PIL images, except that aspect ratios outside its
    supported [0.5, 2] are padded (white, as its own padding) instead of centre-cropped: the crop
    dropped 40% of every KITTI frame (1226x370 -> 724x370) while the outputs were used as if they
    covered the whole frame. Returns (S, 3, H', W') and coords rows [x1, y1, x2, y2, W, H]: the
    original image occupies [x1, x2) x [y1, y2) of the network input (identical to the official
    preprocessing, coords [0, 0, W', H', W, H], for every other aspect ratio)."""
    sys.path.insert(0, os.path.join(ROOT, "third_party", "vggt-omega"))
    from PIL import Image
    from torchvision import transforms as TF
    from vggt_omega.utils.load_fn import _balanced_target_shape, _max_size_target_shape
    images, coords = [], []
    for im in pils:
        W0, H0 = im.size
        Wa, Ha = max(W0, -(-H0 // 2)), max(H0, -(-W0 // 2))  # padded size, aspect in [0.5, 2]
        if (Wa, Ha) != (W0, H0):
            canvas = Image.new("RGB", (Wa, Ha), (255, 255, 255))
            canvas.paste(im, ((Wa - W0) // 2, (Ha - H0) // 2))
            im = canvas
        shape = _balanced_target_shape if mode == "balanced" else _max_size_target_shape
        Hp, Wp = shape(Ha / max(Wa, 1), res, 16)
        images.append(TF.ToTensor()(im.resize((Wp, Hp), Image.Resampling.BICUBIC)))
        sx, sy = Wp / Wa, Hp / Ha
        x0, y0 = (Wa - W0) // 2, (Ha - H0) // 2
        coords.append([round(x0 * sx), round(y0 * sy), round((x0 + W0) * sx), round((y0 + H0) * sy), W0, H0])
    return torch.stack(images), torch.tensor(coords, dtype=torch.int64)  # ints: pycolmap rejects float sizes


def omega_infer(paths, res=512, mode="balanced", offload=True, model=None):
    """VGGT-Omega on image paths (or PIL images). Same outputs as vggt_infer; coords rows as omega_preprocess.
    model: a load_omega() model to reuse (moved to the GPU for the call and back to the CPU)."""
    sys.path.insert(0, os.path.join(ROOT, "third_party", "vggt-omega"))
    from PIL import Image
    from vggt_omega.utils.load_fn import _load_rgb_image
    from vggt_omega.utils.pose_enc import encoding_to_camera
    timing = {}
    t = time.time()
    keep = model is not None
    model = (model or load_omega(offload)).cuda()
    timing["load_model_s"] = time.time() - t

    t = time.time()
    pils = [p if isinstance(p, Image.Image) else _load_rgb_image(p) for p in paths]  # paths or PIL images
    images, coords = omega_preprocess(pils, res, mode)  # (S, 3, H', W') on CPU
    Hp, Wp = images.shape[-2:]
    timing["load_images_s"] = time.time() - t

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t = time.time()
    with torch.no_grad():
        x = images.cuda()[None]
        oom = False
        try:
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                tokens, start = model.aggregator(x)
        except torch.cuda.OutOfMemoryError:
            oom = True  # retry outside the handler: the traceback still holds the partial activations
        if oom:
            torch.cuda.empty_cache()
            model.aggregator.frame_chunk = timing["frame_chunk"] = 32
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                tokens, start = model.aggregator(x)
        tokens = [t if t is None else t.cuda() for t in tokens]
        with torch.autocast(device_type="cuda", enabled=False):  # heads in fp32, as VGGTOmega.forward
            pose_enc = model.camera_head(tokens, patch_token_start=start)
            depth_map, depth_conf = model.dense_head(tokens, images=x, patch_token_start=start)
        extrinsic, intrinsic = encoding_to_camera(pose_enc.float(), (Hp, Wp))
    torch.cuda.synchronize()
    timing["network_s"] = time.time() - t
    timing["peak_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9
    out = dict(extrinsic=extrinsic[0].cpu().numpy(), intrinsic=intrinsic[0].cpu().numpy(),
               depth=depth_map[0].float().cpu().numpy(), conf=depth_conf[0].float().cpu().numpy(),
               images=images, coords=coords, timing=timing)
    del tokens, x
    if keep:
        model.cpu()
    del model
    torch.cuda.empty_cache()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene")
    ap.add_argument("--conf_thres_value", type=float, default=5.0)
    ap.add_argument("--max_points", type=int, default=100000)
    ap.add_argument("--fp32_weights", action="store_true",
                    help="official fp32 weights; needs ~40 GB for 279 frames, so bf16 is the default here")
    ap.add_argument("--chunk", type=int, default=16384, help="tokens per chunk (0 = official unchunked)")
    ap.add_argument("--no_offload", action="store_true", help="keep cached layer outputs on the GPU")
    ap.add_argument("--model", choices=["vggt", "omega"], default="vggt")
    ap.add_argument("--omega_mode", choices=["balanced", "max_size"], default="balanced")
    ap.add_argument("--conf_pct", type=float, default=20.0, help="omega: drop this confidence percentile")
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()
    np.random.seed(42)
    torch.manual_seed(42)

    args.tag = args.tag or ("vggt" if args.model == "vggt" else "vggt_omega")
    meta = load_scene(args.scene)
    n = len(meta["names"])
    out = os.path.join(ROOT, "outputs", "part1", args.scene, args.tag)
    if os.path.exists(out):
        shutil.rmtree(out)
    img_dir = link_images(meta, out, range(n))
    paths = sorted(glob.glob(os.path.join(img_dir, "*.png")))
    names = [os.path.basename(p) for p in paths]

    if args.model == "vggt":
        r = vggt_infer(paths, fp32_weights=args.fp32_weights, chunk=args.chunk, offload=not args.no_offload)
    else:
        r = omega_infer(paths, mode=args.omega_mode, offload=not args.no_offload)
    extrinsic, intrinsic, depth_map, depth_conf = r["extrinsic"], r["intrinsic"], r["depth"], r["conf"]
    images, coords, timing = r["images"], r["coords"], r["timing"]

    # --- COLMAP export, identical to demo_colmap.py's feed-forward branch ---
    t = time.time()
    points_3d = unproject_depth_map_to_point_map(depth_map, extrinsic, intrinsic)
    points_rgb = (images.numpy() * 255).astype(np.uint8).transpose(0, 2, 3, 1)
    points_xyf = create_pixel_coordinate_grid(*points_3d.shape[:3])
    thres = args.conf_thres_value if args.model == "vggt" else np.percentile(depth_conf, args.conf_pct)
    keep = depth_conf >= thres
    if keep.sum() < args.max_points:  # m360_bicycle: no VGGT pixel reaches 5.0 -> keep the most confident
        thres = float(np.partition(depth_conf, -args.max_points, axis=None)[-args.max_points])
        keep = depth_conf >= thres
    mask = randomly_limit_trues(keep, args.max_points)
    Hp, Wp = images.shape[-2:]  # 518 x 518 (VGGT, padded) or the VGGT-Omega input size
    rec = batch_np_matrix_to_pycolmap_wo_track(
        points_3d[mask], points_xyf[mask], points_rgb[mask], extrinsic, intrinsic,
        np.array([Wp, Hp]), shared_camera=False, camera_type="PINHOLE")
    rec = rename_colmap_recons_and_rescale_camera(
        rec, names, coords.numpy(), img_size=max(Hp, Wp), shift_point2d_to_original_res=True, shared_camera=False)
    model_dir = os.path.join(out, "sparse", "0")
    os.makedirs(model_dir, exist_ok=True)
    rec.write(model_dir)
    trimesh.PointCloud(points_3d[mask], colors=points_rgb[mask]).export(os.path.join(out, "points.ply"))
    timing["export_s"] = time.time() - t
    timing["total_s"] = timing["load_images_s"] + timing["network_s"] + timing["export_s"]

    est = read_colmap_c2w(model_dir)
    reg = [i for i, fn in enumerate(meta["names"]) if fn in est]
    errs = pose_errors(np.stack([est[meta["names"][i]] for i in reg]), meta["c2w"][reg])
    rec = pycolmap.Reconstruction(model_dir)
    focals = np.array([c.params[:2] for c in rec.cameras.values()])
    info = dict(
        method=args.tag, scene=args.scene, n_frames=n, n_registered=len(reg),
        n_points3d=rec.num_points3D(), conf_thres_used=float(thres), focal_est_mean=focals.mean(0).tolist(),
        focal_gt=[meta["K"][0][0], meta["K"][1][1]], timing=timing, pose=errs,
        settings=vars(args), gpu=torch.cuda.get_device_name(),
    )
    write_json(os.path.join(out, "init.json"), info)
    print(info)


if __name__ == "__main__":
    main()
