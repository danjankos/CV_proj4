"""Feature PnP and pose-only-window BA in a gauge fixed by admitted keyframes."""

import cv2
import numpy as np


def project(points, pose, k):
    camera = (points - pose[:3, 3]) @ pose[:3, :3]
    z = camera[:, 2]
    pixels = camera @ k.T
    return pixels[:, :2] / np.maximum(z[:, None], 1e-8), z


def smooth_pnp_refinement(xyz, xy, k, rotation, translation, radius=2.0):
    """Refine on every finite correspondence with a radial, bounded reprojection loss."""
    from scipy.optimize import least_squares

    centre = np.median(xyz, axis=0)
    scale = max(float(np.median(np.linalg.norm(xyz-centre, axis=1))), 1e-6)
    points = np.ascontiguousarray((xyz-centre)/scale)
    initial_R = cv2.Rodrigues(rotation)[0]
    initial = np.r_[rotation.ravel(), (translation.ravel()+initial_R@centre)/scale]

    def evaluate(params):
        pixels, jacobian = cv2.projectPoints(points, params[:3], params[3:], k, None)
        residual = pixels[:, 0, :]-xy
        inverse = 1.0 / np.sqrt(1.0+np.square(residual/radius).sum(axis=1))
        derivative = inverse[:, None, None] * np.eye(2)
        derivative -= (inverse**3/radius**2)[:, None, None] * residual[:, :, None] * residual[:, None, :]
        ordinary = jacobian[:, :6].reshape(-1, 2, 6)
        return (inverse[:, None]*residual).ravel(), (derivative@ordinary).reshape(-1, 6)

    result = least_squares(lambda p: evaluate(p)[0], initial, jac=lambda p: evaluate(p)[1],
                           method="lm", max_nfev=30, ftol=1e-10, xtol=1e-10, gtol=1e-10)
    if not np.isfinite(result.x).all() or result.cost > .5*np.square(evaluate(initial)[0]).sum()+1e-9:
        return rotation, translation
    updated_rotation = result.x[:3]
    updated_translation = scale*result.x[3:]-cv2.Rodrigues(updated_rotation)[0]@centre
    return updated_rotation, updated_translation


def pnp(xyz, xy, k, minimum=12, *, seed=None, smooth=False, motion_hint=None, diagnostics=None):
    if len(xyz) < minimum:
        return None, np.empty(0, dtype=int)
    if seed is not None:
        cv2.setRNGSeed(seed)
    ok, r, t, inside = cv2.solvePnPRansac(
        np.ascontiguousarray(xyz, dtype=np.float64), np.ascontiguousarray(xy, dtype=np.float64),
        k, None, iterationsCount=180, reprojectionError=2.5, confidence=.999, flags=cv2.SOLVEPNP_EPNP)
    if not ok or inside is None or len(inside) < minimum:
        return None, np.empty(0, dtype=int)
    keep = inside.ravel()
    if smooth:
        r, t = smooth_pnp_refinement(xyz, xy, k, r, t)
        # The diagnostic support count does not select the refinement inputs.
        keep = np.arange(len(xyz))
    else:
        r, t = cv2.solvePnPRefineLM(xyz[keep], xy[keep], k, None, r, t)
    w2c = np.eye(4)
    w2c[:3, :3] = cv2.Rodrigues(r)[0]
    w2c[:3, 3] = t.ravel()
    pose = np.linalg.inv(w2c)
    predicted, depth = project(xyz[keep], pose, k)
    keep = keep[(depth > 0) & (np.linalg.norm(xy[keep]-predicted, axis=1) <= 3)]
    if motion_hint is not None:
        # Warm-start in the motion basin when it explains enough of the same matches.
        predicted, depth = project(xyz, motion_hint, k)
        initial_support = (depth > 0) & (np.linalg.norm(xy-predicted, axis=1) < 6)
        if initial_support.sum() >= 24:
            hinted = np.linalg.inv(motion_hint)
            guess = cv2.Rodrigues(hinted[:3, :3])[0]
            warm_r, warm_t = smooth_pnp_refinement(xyz, xy, k, guess, hinted[:3, 3])
            warm = np.eye(4)
            warm[:3, :3], warm[:3, 3] = cv2.Rodrigues(warm_r)[0], warm_t.ravel()
            warm = np.linalg.inv(warm)
            uv, z = project(xyz, warm, k)
            warm_keep = np.flatnonzero((z > 0) & (np.linalg.norm(xy-uv, axis=1) <= 3))
            if len(warm_keep) >= max(24, .75*len(keep)):
                if diagnostics is not None:
                    diagnostics["motion_warm_start"] = True
                return warm, warm_keep
    return (pose, keep) if len(keep) >= minimum else (None, keep)


class Features:
    def __init__(self):
        from lightglue import LightGlue, SuperPoint

        self.detector = SuperPoint(max_num_keypoints=2048).eval().cuda()
        self.matcher = LightGlue(features="superpoint").eval().cuda()

    def extract(self, rgb):
        import torch

        with torch.inference_mode():
            return self.detector.extract(rgb, resize=None)

    def pairs(self, query, ref):
        import torch

        with torch.inference_mode():
            pred = self.matcher(dict(image0=ref["features"], image1=query))
            indices = pred["matches"][0].cpu().numpy()
            scores = pred["scores"][0].cpu().numpy()
        left = ref["features"]["keypoints"][0].cpu().numpy()[indices[:, 0]]
        right = query["keypoints"][0].cpu().numpy()[indices[:, 1]]
        ok = scores >= .15
        return indices[ok, 1], left[ok].astype(np.float64), right[ok].astype(np.float64)


def localize(matches, intrinsics, fallback, *, seed=None, smooth=False, use_motion_hint=False, diagnostics=None):
    xyz_parts, xy_parts, query_parts = [], [], []
    for ref, (ids, uv, xy) in matches[:2]:
        rounded = np.rint(uv).astype(int)
        h, w = ref["depth"].shape
        inside = (rounded >= 0).all(1) & (rounded < [w, h]).all(1)
        ids, rounded, uv, xy = ids[inside], rounded[inside], uv[inside], xy[inside]
        z = ref["depth"][rounded[:, 1], rounded[:, 0]]
        ok = np.isfinite(z) & (z > .025)
        camera = (np.c_[uv[ok], np.ones(ok.sum())] @ np.linalg.inv(ref["K"]).T) * z[ok, None]
        xyz_parts.append(camera @ ref["pose"][:3,:3].T + ref["pose"][:3,3])
        xy_parts.append(xy[ok])
        query_parts.append(ids[ok])
    if not xyz_parts:
        return fallback, 0
    xyz, xy, query = map(np.concatenate, (xyz_parts, xy_parts, query_parts))
    # Prefer the most recent geometry when a target feature matches both anchors.
    keep = np.sort(np.unique(query, return_index=True)[1])
    hint = fallback if use_motion_hint else None
    pose, inliers = pnp(xyz[keep], xy[keep], intrinsics, seed=seed, smooth=smooth,
                        motion_hint=hint, diagnostics=diagnostics)
    return (pose, len(inliers)) if pose is not None else (fallback, 0)


def anchored_tracks(matches):
    collected = {}
    for j, (_, (indices, pixels, query)) in enumerate(matches):
        for i, xy, current in zip(indices.tolist(), pixels, query):
            if i not in collected:
                collected[i] = (current, [])
            collected[i][1].append((j, xy))
    resolved = []
    for current, history in collected.values():
        if len(history) < 2:
            continue
        rays, centres, projections = [], [], []
        for j, xy in history:
            ref = matches[j][0]
            ray = np.linalg.solve(ref["K"], [*xy, 1.]) @ ref["pose"][:3, :3].T
            rays.append(ray / np.linalg.norm(ray))
            centres.append(ref["pose"][:3, 3])
            projections.append(ref["K"] @ np.linalg.inv(ref["pose"])[:3])
        rays = np.array(rays)
        if (rays @ rays.T).min() > np.cos(np.deg2rad(.4)):
            continue
        normals = np.eye(3) - rays[:, :, None] * rays[:, None, :]
        point = np.linalg.solve(normals.sum(axis=0), np.einsum("nij,nj->i", normals, centres))
        proj = np.asarray(projections) @ np.r_[point, 1.]
        observed = np.array([xy for _, xy in history])
        if (proj[:,2] > .025).all() and np.linalg.norm(
                proj[:,:2] / proj[:,2:] - observed, axis=1).max() < 2.5:
            resolved.append((point, current, projections, observed))
    return resolved


def refine(matches, k, initial, prior_depth, recent_step, history_ids):
    """Update the incoming pose and local landmarks. Historical cameras are constants."""
    from scipy.optimize import least_squares
    from scipy.sparse import lil_matrix
    from scipy.spatial.transform import Rotation

    tracks = anchored_tracks(matches)
    info = dict(history_ids=history_ids, tracks=len(tracks), inliers=0, used=False)
    if len(tracks) < 15:
        return initial, info
    points = np.array([row[0] for row in tracks])
    uv = np.array([row[1] for row in tracks])
    proposal, keep = pnp(points, uv, k)
    info["inliers"] = len(keep)
    if proposal is None:
        return initial, info
    if len(keep) > 350:
        keep = np.sort(np.random.default_rng(876).choice(keep, 350, replace=False))
    tracks = [tracks[i] for i in keep]
    points, uv = points[keep], uv[keep]
    origin = proposal[:3, 3]
    unit = max(float(recent_step), .01)
    p0 = (points-origin) / unit
    old_point = np.repeat(np.arange(len(tracks)), [len(v[2]) for v in tracks])
    old_proj = np.concatenate([v[2] for v in tracks])
    old_uv = np.concatenate([v[3] for v in tracks])
    h, w = prior_depth.shape
    ix = np.clip(np.rint(uv).astype(int), 0, [w-1,h-1])
    prior_z = prior_depth[ix[:,1],ix[:,0]]
    prior_ok = np.isfinite(prior_z) & (prior_z > .025)
    start_rot = Rotation.from_matrix(proposal[:3,:3])
    prior_rot = (Rotation.from_matrix(initial[:3,:3]) * start_rot.inv()).as_rotvec()
    prior_t = (initial[:3,3]-origin) / unit
    # Wide priors regularize degenerate forward-motion solutions without recentering the gauge.
    coarse = np.r_[prior_rot, prior_t]
    weight = np.array([12.] * 3 + [1.5] * 3)

    def decoded(x):
        pose = np.eye(4)
        pose[:3,:3] = (Rotation.from_rotvec(x[:3]) * start_rot).as_matrix()
        pose[:3,3] = x[3:6]*unit + origin
        return pose, x[6:].reshape(-1, 3)*unit + origin

    def residual(x):
        pose, current = decoded(x)
        predicted, z = project(current, pose, k)
        old = np.einsum("nij,nj->ni", old_proj, np.c_[current[old_point], np.ones(len(old_point))])
        return np.r_[(predicted-uv).ravel(),
                     (old[:,:2]/np.maximum(old[:,2:],1e-8)-old_uv).ravel(),
                     .3*np.log(np.maximum(z[prior_ok],1e-6)/prior_z[prior_ok]),
                     (x[:6]-coarse)*weight]

    n = len(points)
    current_rows, old_rows = 2*n, 2*len(old_point)
    prior_points = np.flatnonzero(prior_ok)
    size = current_rows + old_rows + len(prior_points) + 6
    pattern = lil_matrix((size, 6+3*n), dtype=np.int8)
    pattern[:current_rows, :6] = 1
    for offset, index in ((0, np.arange(n)), (current_rows, old_point)):
        rows = np.arange(offset, offset+2*len(index))
        cols = ((6+3*index[:,None]+np.arange(3)).repeat(2, axis=0)).ravel()
        pattern[np.repeat(rows,3),cols] = 1
    start = current_rows + old_rows
    pattern[start:start+len(prior_points), :6] = 1
    pattern[np.repeat(np.arange(start,start+len(prior_points)),3),
            (6+3*prior_points[:,None]+np.arange(3)).ravel()] = 1
    pattern[-6:,:6] = np.eye(6, dtype=np.int8)
    x0 = np.r_[np.zeros(6), p0.ravel()]
    result = least_squares(residual, x0, jac_sparsity=pattern.tocsr(),
                           loss="huber", f_scale=2., x_scale="jac", max_nfev=40, ftol=1e-5)
    pose, final_xyz = decoded(result.x)
    predicted, z = project(final_xyz, pose, k)
    median = float(np.median(np.linalg.norm(predicted-uv, axis=1)))
    info.update(optimized_tracks=n, reprojection_px=median, converged=bool(result.success), nfev=result.nfev)
    if not np.isfinite(pose).all() or median > 2 or (z > 0).mean() < .95:
        return initial, info
    info["used"] = True
    return pose, info
