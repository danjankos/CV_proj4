"""Replay locked chronological poses in the native renderer, with a frozen reference gate."""

import argparse
import json
import numpy as np
from pathlib import Path
from causal_omega_inputs import ROOT, RUN, read, write, sha, registered_map
import brpo_approx_pose as brpo


def source(scene):
    return next(
        r for r in read(ROOT / "results/brpo_approx_pose_20261118_r4.json")["rows"] if r["scene"] == scene
    )


def evaluate(gs, model, m, poses):
    meta = dict(
        name=m["scene"],
        width=m["W"],
        height=m["H"],
        K=m["K"],
        names=[r["file"] for r in m["images"]],
        image_dir=str(Path(m["images"][0]["path"]).parent),
    )
    return gs.evaluate(
        model, meta, poses, K=m["K"], scale=1.0, tto_iters=0, dual_lpips=True, verify_frozen=True
    )


def parity(scene):
    d = RUN / scene
    spec = read(d / "native_spec.json")
    dest = d / "parity"
    dest.mkdir(exist_ok=True)
    gs = brpo.runtime(dest, spec)
    brpo.parity(dest, gs, spec["anchor"])
    row = source(scene)
    src = Path(row["run_scene"])
    m = read(d / "manifest.json")
    model = gs.load_gaussians(str(brpo.verify(row["map"])))
    model.active_sh_degree = read(src / "training_complete.json")["active_sh_degree"]
    ids = m["eval_ids"]
    frames = [read(src / f"frames/frame_{i:05d}.json") for i in (ids[0], ids[len(ids) // 2], ids[-1])]
    test = evaluate(gs, model, m, {x["frame"]: np.asarray(x["initial_c2w"]) for x in frames})
    diffs = {
        r["frame"]: {k: abs(r[k] - f["metrics"][k]) for k in r if k.endswith("_noTTO")}
        for r, f in zip(test["per_view"], frames)
    }
    assert max(max(v.values()) for v in diffs.values()) < 1e-4, diffs
    write(
        dest / "scene_pass.json",
        dict(frames=diffs, map=row["map"], frozen=test["frozen"], calibration=m["calibration"]),
    )


def score(scene, arm):
    d = RUN / scene
    out = d / arm
    m = read(d / "manifest.json")
    receipt = read(out / "tracking_complete.json")
    assert sha(d / "manifest.json") == receipt["manifest"] and sha(out / "trace.jsonl") == receipt["trace"]
    assert sha(out / "mapping.json") == receipt["map_history"]
    map_path = registered_map(scene, receipt["map"])
    assert (d / "parity/scene_pass.json").is_file()
    for im in m["images"]:
        assert sha(im["path"]) == im["sha256"]
    trace = [json.loads(x) for x in (out / "trace.jsonl").read_text().splitlines()]
    assert [r["frame"] for r in trace] == list(range(1, len(m["images"])))
    maps = read(out / "mapping.json")
    assert [r["frame"] for r in maps] == m["keyframes"] and all(
        r["fit_ids"] == [i for i in m["keyframes"] if i <= r["frame"]] for r in maps
    )
    for r in trace:
        prev = max(i for i in m["keyframes"] if i < r["frame"])
        assert r["last_keyframe"] == prev and r["map_sha"] == next(
            x["map_sha"] for x in maps if x["frame"] == prev
        )
    spec = read(d / "native_spec.json")
    gs = brpo.runtime(out, spec)
    g = gs.load_gaussians(str(map_path))
    poses = {r["frame"]: np.asarray(r["pose"]) for r in trace if r["frame"] in m["eval_ids"]}
    assert list(poses) == m["eval_ids"]
    result = evaluate(gs, g, m, poses)
    keys = ("psnr", "ssim", "lpips_alex", "lpips_vgg")
    write(
        out / "scores.json",
        dict(
            complete=True,
            scene=scene,
            arm=arm,
            frames=len(poses),
            map=receipt["map"],
            trace_sha=receipt["trace"],
            scoring_tto_steps=0,
            metrics={k: result["mean"][k + "_noTTO"] for k in keys},
            per_frame=result["per_view"],
            freeze=result["frozen"],
        ),
    )

    if arm.endswith("_two_rounds"):
        s3po_psnr(scene, arm, gs, g)


def s3po_psnr(scene, arm, gs=None, g=None):
    import torch

    d = RUN / scene
    out = d / arm
    m = read(d / "manifest.json")
    result = read(out / "scores.json")
    assert sha(out / "trace.jsonl") == result["trace_sha"]
    map_path = registered_map(scene, result["map"])
    if gs is None:
        gs = brpo.runtime(out, read(d / "native_spec.json"))
        g = gs.load_gaussians(str(map_path))
    trace = {r["frame"]: r["pose"] for r in map(json.loads, (out / "trace.jsonl").read_text().splitlines())}
    by_frame = {r["frame"]: r for r in result["per_frame"]}
    rows = []
    meta = dict(image_dir=str(Path(m["images"][0]["path"]).parent), names=[r["file"] for r in m["images"]])
    bg = torch.zeros(3, device="cuda")
    with torch.no_grad():
        for i in m["eval_ids"]:
            im = m["images"][i]
            assert (
                sha(im["path"]) == im["sha256"]
                and (Path(meta["image_dir"]) / im["file"]).resolve() == Path(im["path"]).resolve()
            )
            cam = gs.Cam(np.asarray(trace[i]), m["K"], m["W"], m["H"])
            rgb = gs.render(cam, g, gs.PIPE, bg)["render"].clamp(0, 1)
            gt = gs.load_gt_image(meta, i, 1)
            full = float(gs.psnr(rgb[None], gt[None]).mean())
            assert abs(full - by_frame[i]["psnr_noTTO"]) < 1e-4
            mask = gt > 0
            masked = float(gs.psnr(rgb[mask][None], gt[mask][None]).mean())
            rows.append(dict(frame=i, full=full, masked=masked, nonzero_fraction=float(mask.float().mean())))
    keep = [r for r in rows if r["frame"] < len(m["images"]) - 1]
    write(
        out / "s3po_metric.json",
        dict(
            full_all=float(np.mean([r["full"] for r in rows])),
            masked_all=float(np.mean([r["masked"] for r in rows])),
            masked_skip_last=float(np.mean([r["masked"] for r in keep])),
            frames_all=len(rows),
            frames_skip_last=len(keep),
            per_frame=rows,
            scores_sha=sha(out / "scores.json"),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["parity", "score", "mask"])
    p.add_argument("scene")
    p.add_argument("arm", nargs="?")
    a = p.parse_args()
    if a.stage == "parity":
        parity(a.scene)
    elif a.stage == "score":
        score(a.scene, a.arm)
    else:
        s3po_psnr(a.scene, a.arm)
