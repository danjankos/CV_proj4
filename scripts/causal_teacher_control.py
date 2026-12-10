"""Compare real-only and Difix round by round on one sealed causal trajectory."""
import argparse

import numpy as np

from causal_anchored_bench import ARMS, locked, refit, runtime, size_calibration
from causal_omega_inputs import read, sha, write


BRANCHES = ("real_only", "difix")
METRICS = ("psnr", "ssim", "lpips_vgg", "lpips_alex")


def score(scene, arm):
    from score_causal_omega import evaluate

    manifest_dir, manifest, tracked, sealed, trace, _ = locked(scene, arm)
    real_ids = set(manifest["keyframes"])
    test_ids = manifest["eval_ids"]
    assert len(manifest["images"]) == sealed["available_frames"]
    assert not real_ids.intersection(test_ids)
    poses = {row["frame"]: np.asarray(row["pose"]) for row in trace if row["frame"] in test_ids}
    assert list(poses) == test_ids
    for frame in test_ids:
        row = manifest["images"][frame]
        assert row["sha256"] == sha(row["path"])

    arms = tracked.with_name(f"{arm}_teacher")
    runtime_dir = arms / "score_runtime"
    runtime_dir.mkdir(exist_ok=True)
    gs = runtime(manifest_dir, runtime_dir)
    native = read(runtime_dir / "runtime.json")["native"]
    assert native["sha256"] == sealed["native"]["sha256"]
    base = sealed["map"]
    accepted = read(tracked / "scores.json")
    assert accepted["map"]["sha256"] == base["sha256"]
    assert accepted["trace"] == sealed["trace"] and accepted["scoring_tto_steps"] == 0
    assert [row["frame"] for row in accepted["per_frame"]] == test_ids
    width, height = manifest["W"], manifest["H"]
    _, k = size_calibration(manifest, width, height)
    eval_manifest = dict(manifest, K=k.tolist())

    def render(name, record):
        assert sha(record["path"]) == record["sha256"]
        identity = dict(map_sha=record["sha256"], manifest=sealed["manifest"], trace=sealed["trace"],
                        native_sha=native["sha256"], evaluator=sha(gs.__file__),
                        eval_size=[width,height], K=k.tolist(), scoring_tto_steps=0)
        cache = runtime_dir / f"{name}.json"
        if cache.is_file():
            saved = read(cache)
            if saved["identity"] != identity:
                raise ValueError(f"Cached metrics have a different run identity: {cache}")
            return saved["result"]
        result = evaluate(gs, gs.load_gaussians(record["path"]), eval_manifest, poses)
        settings = result["settings"]
        assert settings["initial_c2w"] == {str(frame):pose.tolist() for frame, pose in poses.items()}
        assert settings["frames"] == list(poses) and settings["tto_iters"] == 0
        assert settings["K"] == k.tolist() and [settings["width"], settings["height"]] == [width,height]
        recorded = dict(map_sha=record["sha256"], metrics={key:result["mean"][key] for key in METRICS},
                        per_frame=[dict(frame=row["frame"], **{key:row[key] for key in METRICS})
                                   for row in result["per_view"]])
        write(cache, dict(identity=identity, result=recorded))
        return recorded

    r0 = render("r0", base)
    parity = [{"frame": row["frame"], **{key: abs(row[key]-previous[key]) for key in METRICS}}
              for row, previous in zip(r0["per_frame"], accepted["per_frame"], strict=True)]
    maximum = max(max(row[key] for key in METRICS) for row in parity)
    if maximum >= 1e-4:
        raise ValueError(f"Frozen Round 0 differs from its accepted score by {maximum:.6g}")
    write(arms / "parity.json", dict(base_sha=base["sha256"], trace=sealed["trace"], reference=sha(tracked/"scores.json"),
                                    eval_size=[width, height], K=k.tolist(), max_abs_difference=maximum,
                                    per_frame=parity))
    print(scene, "Round 0 parity", maximum, r0["metrics"], flush=True)

    schedules = []
    results = {}
    for branch in BRANCHES:
        summary = read(arms / branch / "refit.json")
        assert summary["base_sha"] == base["sha256"] and summary["teacher_control"] == branch
        assert summary["trace"] == sealed["trace"] and summary["mapping"] == sealed["map_history"]
        assert summary["pose_steps"] == 0
        fit_width, fit_height = manifest["calibration"]["train_size"]
        _, fit_k = size_calibration(manifest, fit_width, fit_height)
        assert summary["train_size"] == [fit_width, fit_height] and np.array_equal(summary["K_raster"], fit_k)
        schedules.append([row["steps"] for row in summary["rounds"]])
        assert [row["round"] for row in summary["rounds"]] == [1, 2]
        results[branch] = []
        for row in summary["rounds"]:
            assert row["sparse"] == manifest["keyframes"]
            expected_pseudo = 0 if branch == "real_only" else (len(real_ids)-1)*len(row["fractions"])
            assert row["pseudo"] == expected_pseudo
            recorded = render(f'{branch}_r{row["round"]}', row["map"])
            results[branch].append(dict(round=row["round"], steps=row["steps"], pseudo=row["pseudo"], **recorded))
            print(scene, branch, row["round"], recorded["metrics"], flush=True)
    assert schedules[0] == schedules[1]
    assert sha(tracked/"trace.jsonl") == sealed["trace"] and sha(tracked/"mapping.json") == sealed["map_history"]
    assert sha(base["path"]) == base["sha256"]
    write(arms / "scores.json", dict(scene=scene, tracker=arm, sparse_ids=manifest["keyframes"], test_ids=test_ids,
                                    eval_size=[width,height], K=k.tolist(), trace=sealed["trace"],
                                    mapping=sealed["map_history"], native_sha=native["sha256"],
                                    scoring_tto_steps=0, parity_sha=sha(arms/"parity.json"),
                                    r0=r0, branches=results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=(*BRANCHES, "score"))
    parser.add_argument("scene")
    parser.add_argument("--tracker", choices=ARMS, default="smooth_temporal")
    parser.add_argument("--steps", type=int, default=3000)
    args = parser.parse_args()
    if args.stage == "score":
        score(args.scene, args.tracker)
    else:
        refit(args.scene, args.tracker, args.steps, teacher_control=args.stage)
