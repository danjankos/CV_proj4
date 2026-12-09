"""Monocular depth for the depth-prior and pseudo-view gating experiments.

  dav2      Depth Anything V2 Large: affine-invariant inverse depth (relative disparity)
  depthpro  Depth Pro: canonical inverse depth (metric inverse depth up to the focal factor;
            used only up to scale)
Weights: ModelScope mirrors of the HF checkpoints in checkpoints/{depth_anything_v2_large_hf,
depthpro_hf}. Needs transformers >= 4.49 -> run in envs/depth (a venv on top of envs/cv3d that
only adds a newer transformers).

  python mono_depth.py --model dav2 --scene waymo_405841 [--frames sparse_train] [--res 518]
      -> outputs/mono_depth/<scene>/<model>[_r<res>].npz  (ids, invdepth at the training resolution)
  python mono_depth.py --model depthpro --images a.png ... --out x.npz   (inverse depth at each image's size)
"""
import argparse
import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from common import ROOT, load_scene

MODELS = {"dav2": "depth_anything_v2_large_hf", "depthpro": "depthpro_hf"}


def align_inv(mono, ref, w, iters=3, trim=0.8):
    """a * mono + b ~ ref (inverse depths), weighted least squares on pixels with w > 0, refitted
    on the `trim` fraction with the smallest residuals. Returns the aligned map (>= 0) and stats."""
    # float64 normal equations: float32 torch.linalg.lstsq (gelsy) returned a = 0.7 instead of 30
    # on a 614k-pixel Waymo view
    m, r, ww = mono.flatten().double(), ref.flatten().double(), (w * (ref > 0)).flatten().double()
    keep = ww > 0
    for _ in range(iters):
        mk, rk, wk = m[keep], r[keep], ww[keep]
        S = torch.stack([torch.stack([(wk * mk * mk).sum(), (wk * mk).sum()]), torch.stack([(wk * mk).sum(), wk.sum()])])
        a, b = torch.linalg.solve(S, torch.stack([(wk * mk * rk).sum(), (wk * rk).sum()]))
        res = (a * m + b - r).abs()
        keep = (ww > 0) & (res <= torch.quantile(res[ww > 0], trim))
    rel = (res / r.clamp_min(1e-6))[ww > 0]
    return (a * mono + b).clamp_min(0).to(mono.dtype), dict(a=float(a), b=float(b), rel_med=float(rel.median()))


class Mono:
    def __init__(self, model, res=None):
        from transformers import AutoImageProcessor, DepthAnythingForDepthEstimation, DepthProForDepthEstimation
        path = os.path.join(ROOT, "checkpoints", MODELS[model])
        self.proc = AutoImageProcessor.from_pretrained(path)
        if res:  # dav2: short side of the network input (keeps aspect, multiple of 14); depthpro is fixed at 1536
            assert model == "dav2"
            self.proc.size = {"height": res, "width": res}
        cls = DepthAnythingForDepthEstimation if model == "dav2" else DepthProForDepthEstimation
        self.dtype = torch.float16 if model == "depthpro" else torch.float32
        self.net = cls.from_pretrained(path, torch_dtype=self.dtype).cuda().eval()

    @torch.no_grad()
    def __call__(self, img, size):
        """img: PIL RGB; size: (H, W) of the output. Returns inverse depth (up to scale [and shift for dav2])."""
        x = self.proc(images=img, return_tensors="pt")["pixel_values"].cuda().to(self.dtype)
        d = self.net(pixel_values=x).predicted_depth.float()
        return F.interpolate(d[:, None], size, mode="bilinear", align_corners=False)[0, 0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(MODELS), required=True)
    ap.add_argument("--scene")
    ap.add_argument("--frames", default="sparse_train", help="split name of the scene")
    ap.add_argument("--res", type=int, default=None)
    ap.add_argument("--images", nargs="*")
    ap.add_argument("--out")
    args = ap.parse_args()
    net = Mono(args.model, args.res)
    if args.scene:
        from gs_eval import eval_scale
        meta = load_scene(args.scene)
        ids = meta["splits"][args.frames]
        s = eval_scale(meta)
        size = (round(meta["height"] * s), round(meta["width"] * s))
        inv = [net(Image.open(os.path.join(meta["image_dir"], meta["names"][i])).convert("RGB"), size).cpu().numpy()
               for i in ids]
        out = args.out or os.path.join(ROOT, "outputs", "mono_depth", args.scene,
                                       args.model + (f"_r{args.res}" if args.res else "") + ".npz")
        keys = dict(ids=np.array(ids))
    else:
        ims = [Image.open(f).convert("RGB") for f in args.images]
        inv = [net(im, (im.height, im.width)).cpu().numpy() for im in ims]
        out, keys = args.out, dict(files=np.array(args.images))
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    np.savez_compressed(out, invdepth=np.stack(inv).astype(np.float32), model=args.model, **keys)
    print(f"{out}: {len(inv)} maps {inv[0].shape}")


if __name__ == "__main__":
    main()
