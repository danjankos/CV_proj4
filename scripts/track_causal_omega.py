"""Track each arrival on the previous Gaussian map, then map sparse keyframes in a fixed gauge."""

import argparse
import json
import cv2
import numpy as np
import torch
from PIL import Image
from causal_omega_inputs import RUN, CACHE, read, write, sha
import brpo_approx_pose as brpo


def localize(gray, ref, K, previous, prior_pose):
    """2D tracking plus PnP with the existing map's keyframe depth; constant velocity fallback."""
    default = previous @ np.linalg.inv(prior_pose) @ previous
    pts = cv2.goodFeaturesToTrack(ref["gray"], 1600, 0.008, 4, mask=(ref["depth"] > 0).astype("uint8"))
    if pts is None or len(pts) < 12:
        return default, 0
    lk = dict(winSize=(25, 25), maxLevel=4)
    match, ok, _ = cv2.calcOpticalFlowPyrLK(ref["gray"], gray, pts, None, **lk)
    back, rev, _ = cv2.calcOpticalFlowPyrLK(gray, ref["gray"], match, None, **lk)
    xy = pts[:, 0]
    uv = match[:, 0]
    h, w = gray.shape
    valid = (
        ok.ravel().astype(bool) & rev.ravel().astype(bool) & (np.linalg.norm(back[:, 0] - xy, axis=1) < 1.25)
    )
    valid &= (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
    xy = xy[valid]
    uv = uv[valid]
    if len(xy) < 12:
        return default, 0
    p = np.round(xy).astype(int)
    z = ref["depth"][p[:, 1], p[:, 0]]
    cam = np.c_[xy, np.ones(len(xy))] @ np.linalg.inv(ref.get("K", K)).T * z[:, None]
    world = cam @ ref["pose"][:3, :3].T + ref["pose"][:3, 3]
    success, r, t, inside = cv2.solvePnPRansac(
        world,
        uv,
        K,
        None,
        iterationsCount=180,
        reprojectionError=2.5,
        confidence=0.999,
        flags=cv2.SOLVEPNP_EPNP,
    )
    if not success or len(inside) < 12:
        return default, 0
    ind = inside.ravel()
    r, t = cv2.solvePnPRefineLM(world[ind], uv[ind], K, None, r, t)
    m = np.eye(4)
    m[:3, :3] = cv2.Rodrigues(r)[0]
    m[:3, 3] = t.ravel()
    return np.linalg.inv(m), len(ind)


def add_gaussians(g, img, dep, pose, K, stride=4):
    h, w = dep.shape
    y, x = np.mgrid[stride // 2 : h : stride, stride // 2 : w : stride]
    z = dep[y, x]
    valid = np.isfinite(z) & (z > 0.025) & (z < 60.0)
    z = z[valid]
    x = x[valid]
    y = y[valid]
    assert len(z) > 100
    xyz = np.c_[x, y, np.ones(len(x))] @ np.linalg.inv(K).T * z[:, None]
    xyz = xyz @ pose[:3, :3].T + pose[:3, 3]
    color = img[:, y, x].T
    scale = np.log(z * stride * 0.60 / np.sqrt(K[0, 0] * K[1, 1]))
    n = len(z)

    def tensor(v):
        return torch.as_tensor(v, dtype=torch.float32, device="cuda")

    vals = dict(
        _xyz=tensor(xyz),
        _features_dc=((color - 0.5) / 0.28209479177387814)[:, None],
        _features_rest=color.new_empty((n, 0, 3)),
        _opacity=color.new_full((n, 1), 1.75),
        _scaling=tensor(np.repeat(scale[:, None], 3, axis=1)),
        _rotation=tensor(np.tile([1.0, 0.0, 0.0, 0.0], (n, 1))),
    )
    for name, val in vals.items():
        old = getattr(g, name).detach()
        setattr(g, name, torch.cat([old, val], dim=0) if old.numel() or old.ndim == val.ndim else val)


def update_map(gs, g, views, pseudo, arm):
    from gs_trainer import Dropped

    opt = torch.optim.Adam(
        [
            dict(params=[g._features_dc], lr=0.015),
            dict(params=[g._opacity], lr=0.018),
            dict(params=[g._scaling], lr=0.006),
        ]
    )
    for group in opt.param_groups:
        group["params"][0].requires_grad_(True)
    factors = brpo.gaussian_drop_factors(g, views) if arm == "brpo" and pseudo else None
    for step in range(24):
        # Latest and all earlier sparse RGB are the only real mapping targets.
        v = views[-1] if step % 2 == 0 else views[(step // 2) % len(views)]
        obj = g
        if factors is not None:
            obj = object.__new__(Dropped)
            obj.g = g
            obj.keep = (torch.rand_like(factors) >= 0.2 * factors).float()
        real = gs.render(v.cam, obj, gs.PIPE, BLACK)["render"]
        loss = (real - v.image).abs().mean()
        if pseudo:
            cam, target, conf, _ = pseudo
            pred = gs.render(cam, obj, gs.PIPE, BLACK)["render"]
            loss = loss + 0.5 * ((pred - target).abs() * conf).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    opt.zero_grad(set_to_none=True)
    for group in opt.param_groups:
        group["params"][0].requires_grad_(False)


def track(scene, arm):
    global BLACK
    d = RUN / scene
    out = d / arm
    out.mkdir(exist_ok=True)
    assert (d / "parity/scene_pass.json").is_file()
    m = read(d / "manifest.json")
    spec = read(d / "native_spec.json")
    gs = brpo.runtime(out, spec)
    from gs_trainer import View, render_views
    from causal_omega_teacher import MidpointTeacher

    shared = read(d / "teacher_spec.json")
    torch.manual_seed(876)
    cv2.setRNGSeed(876)
    cv2.setNumThreads(1)
    BLACK = torch.zeros(3, device="cuda")
    w = min(512, m["W"])
    h = round(w * m["H"] / m["W"])
    K = np.asarray(m["K"]).copy()
    K[:2] *= [[w / m["W"]], [h / m["H"]]]
    g = gs.GaussianModel(0)
    g.active_sh_degree = 0
    teacher = MidpointTeacher(arm, shared, out)
    trace = out / "trace.jsonl"
    assert not trace.exists(), "Use a fresh experiment directory on retry"
    prev = prev2 = np.eye(4)
    views = []
    mapped = []
    ref = None
    snap = None
    try:
        with trace.open("x", buffering=1) as log:
            for frame, im in enumerate(m["images"]):
                assert frame == im["id"] and sha(im["path"]) == im["sha256"]
                with Image.open(im["path"]) as pil:
                    assert pil.size == (m["W"], m["H"])
                    rgb = np.asarray(pil.convert("RGB").resize((w, h), Image.Resampling.LANCZOS)).copy()
                gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
                image = torch.from_numpy(rgb).cuda().permute(2, 0, 1).float() / 255
                pose = np.eye(4)
                if frame:
                    assert ref["id"] < frame
                    init, n = localize(gray, ref, K, prev, prev2)
                    camera = gs.Cam(init, K, w, h)
                    optimized = gs.refine_pose(
                        g, camera, image, BLACK, iters=24, lr=0.0005, extent=ref["extent"]
                    )
                    corr = gs._correction_record(optimized.q.cpu().numpy(), optimized.t.cpu().numpy(), init)
                    pose = np.asarray(corr["effective_c2w"])
                    gs._check_gaussians(g, snap, values=False)
                    log.write(
                        json.dumps(
                            dict(
                                frame=frame,
                                last_keyframe=ref["id"],
                                map_sha=snap["sha256"],
                                pose=pose.tolist(),
                                init=init.tolist(),
                                pnp_inliers=n,
                                tto_steps=24,
                            ),
                            allow_nan=False,
                        )
                        + "\n"
                    )
                prev2, prev = prev, pose
                if frame not in m["keyframes"]:
                    continue
                if snap:
                    gs._check_gaussians(g, snap, values=True)
                f = CACHE / scene / f"depth_{frame:04d}.npz"
                ids = ([ref["id"]] if ref else []) + [frame]
                record = read(f.with_suffix(".json"))
                assert record["frames"] == ids and record["sha256"] == sha(f)
                assert record["images"] == [m["images"][i]["sha256"] for i in ids]
                with np.load(f) as npz:
                    assert list(npz["ids"]) == ids
                    dep = [cv2.resize(v, (w, h), interpolation=cv2.INTER_LINEAR) for v in npz["depth"]]
                if ref:
                    mask = (ref["depth"] > 0.025) & np.isfinite(dep[0]) & (dep[0] > 0.01)
                    assert mask.sum() > 100
                    scale = float(np.median(ref["depth"][mask] / dep[0][mask]))
                else:
                    scale = 1 / float(np.median(dep[0][np.isfinite(dep[0]) & (dep[0] > 0)]))
                add_gaussians(g, image, dep[-1] * scale, pose, K)
                view = View(str(frame), pose, K, w, h, image)
                pseudo = teacher.target(g, views[-1], view, ids, scene) if views else None
                views.append(view)
                update_map(gs, g, views, pseudo, arm)
                with torch.no_grad():
                    (rr,) = render_views(g, [view.cam])
                depth = rr["depth"].cpu().numpy()
                ref = dict(
                    id=frame, gray=gray, pose=pose, depth=depth, extent=float(np.median(depth[depth > 0]))
                )
                snap = gs._gaussian_snapshot(g)
                mapped.append(
                    dict(
                        frame=frame,
                        fit_ids=[int(v.name) for v in views],
                        map_sha=snap["sha256"],
                        scale=scale,
                        pose=pose.tolist(),
                        omega_inputs=ids,
                        omega_sha=record["omega_sha256"],
                        map_gaussians=len(g.get_xyz),
                        pseudo=pseudo[3] if pseudo else None,
                    )
                )
                write(out / "mapping.json", mapped)
                print(scene, arm, "mapped", frame, len(g.get_xyz), flush=True)
        gs._check_gaussians(g, snap, values=True)
        path = CACHE / scene / f"{arm}_final.ply"
        g.save_ply(str(path))
        write(
            out / "tracking_complete.json",
            dict(
                trace=sha(trace),
                map=dict(path=str(path), sha256=sha(path)),
                manifest=sha(d / "manifest.json"),
                map_history=sha(out / "mapping.json"),
                track_size=[w, h],
                K=K.tolist(),
                track_steps=24,
                map_steps=24,
                final_map_has_same_gauge=True,
            ),
        )
    finally:
        teacher.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("scene")
    p.add_argument("arm", choices=["dense25", "brpo"])
    a = p.parse_args()
    track(a.scene, a.arm)
