"""Evaluate saved Part 2/3 models without changing their source runs.

Without --protocol, retain the historical sampled Part 3 eval_all.json workflow.
With --protocol, evaluate manifest IDs, bind resumable records to all inputs, and
write only beneath --out/<scene>/<tag>/<round>/ (Part 2 uses round0).
"""
import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import re
import sys
import tempfile

import numpy as np

from common import ROOT, align_pose_sim3, load_scene, pose_errors, umeyama, write_json


def _parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("scene")
    ap.add_argument("runs", nargs="*", help="Part 3 tags under outputs/part3/<scene>/")
    ap.add_argument("--n_views", type=int, default=None, help="Legacy only (default: 40)")
    ap.add_argument("--rounds", nargs="+", default=None,
                    help="Required for protocol-mode loop runs; legacy default: round0 round2")
    ap.add_argument("--protocol", type=Path)
    ap.add_argument("--out", type=Path, help="New output root, required with --protocol")
    ap.add_argument("--part2_tags", nargs="*", default=[])
    ap.add_argument("--frames", choices=("all_noninput", "val", "mid", "smoke"), default="all_noninput")
    ap.add_argument("--tto_iters", type=int, default=300)
    ap.add_argument("--scale", type=float, default=None)
    ap.add_argument("--alignment", choices=("orientation", "centres"), default="orientation")
    ap.add_argument("--dual_lpips", action="store_true")
    ap.add_argument("--verify_frozen", action="store_true")
    ap.add_argument("--quantization_bridge", action="store_true",
                    help="Smoke + dual LPIPS only: record float vs uint8-PNG-equivalent metrics")
    ap.add_argument("--resource_only", action="store_true",
                    help="Smoke only: allow legacy input-ID mismatch; never benchmark evidence")
    return ap


def parse_args(argv=None):
    ap = _parser()
    args = ap.parse_args(argv)
    if args.protocol is None:
        if not args.runs:
            ap.error("legacy mode requires at least one Part 3 run")
        if (args.out is not None or args.part2_tags or args.resource_only or args.scale is not None
                or args.frames != "all_noninput" or args.alignment != "orientation"
                or args.dual_lpips or args.verify_frozen or args.quantization_bridge or args.tto_iters != 300):
            ap.error("new evaluation options require --protocol (legacy behavior is unchanged)")
        args.n_views = 40 if args.n_views is None else args.n_views
        args.rounds = ["round0", "round2"] if args.rounds is None else args.rounds
    else:
        if args.out is None:
            ap.error("--protocol requires --out; source runs are read-only")
        if not args.runs and not args.part2_tags:
            ap.error("provide loop runs and/or --part2_tags")
        if args.runs and args.rounds is None:
            ap.error("protocol-mode loop runs require explicit --rounds")
        if args.n_views is not None:
            ap.error("--n_views is forbidden with --protocol; use manifest IDs or --frames smoke")
        if args.resource_only and args.frames != "smoke":
            ap.error("--resource_only is allowed only with --frames smoke")
        if args.quantization_bridge and (args.frames != "smoke" or not args.dual_lpips):
            ap.error("--quantization_bridge requires --frames smoke and --dual_lpips")
        if args.tto_iters < 0:
            ap.error("--tto_iters must be nonnegative")
        if args.scale is not None and (not math.isfinite(args.scale) or args.scale <= 0):
            ap.error("--scale must be finite and positive")
        for name in [args.scene, *args.runs, *args.part2_tags]:
            if name in (".", "..") or not re.fullmatch(r"[A-Za-z0-9_.-]+", name):
                ap.error(f"unsafe scene/tag: {name!r}")
        if len(set(args.runs + args.part2_tags)) != len(args.runs + args.part2_tags):
            ap.error("duplicate/colliding Part 2 and Part 3 tags")
        if args.rounds is not None:
            if len(set(args.rounds)) != len(args.rounds) or any(
                    not re.fullmatch(r"round(?:0|[1-9][0-9]*)", r) for r in args.rounds):
                ap.error("--rounds must contain unique roundN names")
    return args


def legacy_main(args):
    # Keep the old sampling, fallback/skip policy, and source output location.
    from gs_eval import evaluate, load_gaussians, test_poses_in_recon_frame

    meta = load_scene(args.scene)
    sparse = set(meta["splits"]["sparse_train"])
    held = [i for i in range(len(meta["names"])) if i not in sparse]
    frames = held[:: max(1, len(held) // args.n_views)]
    for tag in args.runs:
        d = os.path.join(ROOT, "outputs", "part3", args.scene, tag)
        with open(os.path.join(d, "results.json")) as f:
            res_json = json.load(f)
        src = res_json["settings"]["source"]
        hist = {h["round"]: h for h in res_json["history"]}
        with open(os.path.join(ROOT, "outputs", "part2", args.scene, src, "recon.json")) as f:
            rec = json.load(f)
        out = dict(scene=args.scene, tag=tag, frames=frames, rounds={})
        for rnd in args.rounds:
            cams = hist.get(rnd, {}).get("c2w", rec["c2w"])
            est = {int(k): np.array(v) for k, v in cams.items()}
            c2w, _ = test_poses_in_recon_frame(meta, est, frames)
            ply = os.path.join(d, "ply", f"{rnd}.ply")
            if not os.path.exists(ply) and rnd == f"round{res_json['settings']['rounds']}":
                ply = os.path.join(d, "point_cloud.ply")
            if not os.path.exists(ply):
                continue
            res = evaluate(load_gaussians(ply), meta, c2w, K=rec.get("K"))
            out["rounds"][rnd] = res["mean"]
            print(tag, rnd, {k: round(v, 3) for k, v in res["mean"].items()}, flush=True)
        write_json(os.path.join(d, "eval_all.json"), out)


def _jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def _json_bytes(value):
    return json.dumps(_jsonable(value), sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _object_hash(value):
    return hashlib.sha256(_json_bytes(value)).hexdigest()


def _file_hash(path):
    path = Path(path)
    before = path.stat()
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    after = path.stat()
    if (before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
            after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns):
        raise RuntimeError(f"source changed while hashing: {path}")
    return digest.hexdigest()


def _remember_hash(path, snapshot):
    path = Path(path).resolve(strict=True)
    digest = _file_hash(path)
    if path in snapshot and snapshot[path] != digest:
        raise RuntimeError(f"source/code changed during preflight: {path}")
    snapshot[path] = digest
    return digest


def _read_json(path):
    with Path(path).open() as f:
        return json.load(f)


def _snapshot_json(path, snapshot):
    path = Path(path).resolve(strict=True)
    digest = _remember_hash(path, snapshot)
    value = _read_json(path)
    if _file_hash(path) != digest:
        raise RuntimeError(f"source changed while reading: {path}")
    return value


def _verify_snapshot(snapshot):
    for path, expected in snapshot.items():
        if _file_hash(path) != expected:
            raise RuntimeError(f"source/code changed; refusing stale evaluation: {path}")


def _ids(values, count, label):
    if not isinstance(values, list) or any(type(i) is not int for i in values):
        raise ValueError(f"{label} must be a list of integer frame IDs")
    if len(set(values)) != len(values) or any(i < 0 or i >= count for i in values):
        raise ValueError(f"duplicate/out-of-range IDs in {label}")
    return sorted(values)


def _manifest(args, snapshot):
    path = args.protocol.resolve(strict=True)
    doc = _snapshot_json(path, snapshot)
    if doc.get("schema") != "cv.adags_protocol.v1":
        raise ValueError("expected protocol schema cv.adags_protocol.v1")
    scene = doc["scenes"][args.scene]
    count = scene["frame_count"]
    if type(count) is not int or count <= 0:
        raise ValueError("frame_count must be a positive integer")
    ids = {key: _ids(scene[key], count, key) for key in ("input_ids", "eval_ids", "val_ids", "mid_ids")}
    if len(ids["input_ids"]) < 2 or not ids["eval_ids"]:
        raise ValueError("protocol needs at least two inputs and one evaluation frame")
    if set(ids["eval_ids"]) != set(range(count)) - set(ids["input_ids"]):
        raise ValueError("eval_ids must be every noninput frame within frame_count")
    for key in ("val_ids", "mid_ids"):
        if not set(ids[key]) <= set(ids["eval_ids"]):
            raise ValueError(f"{key} is not a subset of eval_ids")
    records = scene["frame_records"]
    if not isinstance(records, list) or len(records) != count:
        raise ValueError("frame_records must cover the complete capped scene")
    record_ids = _ids([r["id"] for r in records], count, "frame_records.id")
    if record_ids != list(range(count)):
        raise ValueError("frame_records do not cover every capped ID")
    records = sorted(records, key=lambda r: r["id"])
    meta_path = Path(ROOT) / "data" / "scenes" / args.scene / "scene.json"
    original = _snapshot_json(meta_path, snapshot)
    if snapshot[meta_path.resolve()] != scene["source_metadata_sha256"]:
        raise ValueError("source_metadata_sha256 does not match the original scene.json")
    meta = load_scene(args.scene, protocol=str(path))
    _verify_snapshot(snapshot)
    provenance = meta.get("protocol", {})
    if (provenance.get("sha256") != snapshot[path] or provenance.get("scene") != scene
            or Path(provenance.get("path", "")).resolve() != path):
        raise ValueError("load_scene returned mismatched protocol identity")
    if len(meta["names"]) != count or len(meta["c2w"]) != count:
        raise ValueError("load_scene did not enforce the protocol cap")
    image_root = (meta_path.parent / "images").resolve(strict=True)
    if Path(meta["image_dir"]).resolve(strict=True) != image_root:
        raise ValueError("protocol metadata must retain the original image_dir")
    expected_splits = dict(sparse_train=ids["input_ids"], all_noninput=ids["eval_ids"],
                           val=ids["val_ids"], mid=ids["mid_ids"],
                           test=sorted(i for i in original["splits"]["test"]
                                       if i < count and i not in ids["input_ids"]))
    for key, expected in expected_splits.items():
        if sorted(meta["splits"][key]) != expected:
            raise ValueError(f"load_scene returned mismatched split {key}")
    if count > len(original["frames"]):
        raise ValueError("protocol cap exceeds the original scene")
    for record in records:
        i = record["id"]
        old = original["frames"][i]
        if (record["file"] != old["file"] or record["src"] != old["src"]
                or meta["names"][i] != record["file"]):
            raise ValueError(f"frame {i}: file/src mismatch against original metadata")
        if not np.array_equal(np.asarray(meta["c2w"][i]), np.asarray(old["c2w"])):
            raise ValueError(f"frame {i}: protocol loader changed the GT pose")
        relative = Path(record["file"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"frame {i}: unsafe image filename")
        # Original scene images may themselves be links into the read-only dataset.
        image = (image_root / relative).resolve(strict=True)
        _remember_hash(image, snapshot)
        if snapshot[image] != record["image_sha256"]:
            raise ValueError(f"frame {i}: image_sha256 mismatch")
    if args.frames == "smoke":
        val = ids["val_ids"]
        if len(val) < 2:
            raise ValueError("smoke requires at least two manifest validation frames")
        frames = [val[i] for i in np.linspace(0, len(val) - 1, 2, dtype=int)]
    else:
        frames = ids[{"all_noninput": "eval_ids", "val": "val_ids", "mid": "mid_ids"}[args.frames]]
    if not frames:
        raise ValueError(f"empty evaluation selection: {args.frames}")
    return meta, scene, ids, frames


def _poses(cameras, label):
    if not isinstance(cameras, dict) or not cameras:
        raise ValueError(f"{label}: missing input c2w dictionary (no fallback permitted)")
    est = {}
    for key, value in cameras.items():
        if not re.fullmatch(r"0|[1-9][0-9]*", str(key)) or int(key) in est:
            raise ValueError(f"{label}: invalid/duplicate input frame {key!r}")
        mat = np.asarray(value, dtype=np.float64)
        if (mat.shape != (4, 4) or not np.isfinite(mat).all()
                or not np.allclose(mat[3], [0, 0, 0, 1], atol=1e-6)
                or not np.allclose(mat[:3, :3].T @ mat[:3, :3], np.eye(3), atol=1e-3)
                or not np.isclose(np.linalg.det(mat[:3, :3]), 1, atol=1e-3)):
            raise ValueError(f"{label}: frame {key} is not a finite rigid c2w pose")
        est[int(key)] = mat
    if len(est) < 2:
        raise ValueError(f"{label}: at least two input poses are required")
    return dict(sorted(est.items()))


def _check_protocol_claim(claim, expected, label):
    if isinstance(claim, str):
        if _file_hash(claim) != expected["protocol_sha256"]:
            raise ValueError(f"{label}: protocol path hash mismatch")
    elif isinstance(claim, dict):
        digest = claim.get("sha256", claim.get("protocol_sha256"))
        scene = claim.get("scene")
        if digest != expected["protocol_sha256"] or (scene is not None and scene not in (
                expected["scene"], expected["protocol_scene"])):
            raise ValueError(f"{label}: protocol hash/scene mismatch")
        # Paths are provenance, not identity: a copied source may name another host's path.
        if claim.get("path") and Path(claim["path"]).is_file():
            if _file_hash(claim["path"]) != digest:
                raise ValueError(f"{label}: advertised protocol path has different content")
    else:
        raise ValueError(f"{label}: invalid protocol provenance")


def _check_network_contract(rec, expected, meta_K, snapshot, label):
    protocol = rec.get("protocol")
    if not isinstance(protocol, dict) or "network_contract" not in protocol:
        return None
    contract = protocol["network_contract"]
    if not isinstance(contract, dict):
        raise ValueError(f"{label}: invalid network_contract")
    records = {r["id"]: r for r in expected["protocol_scene"]["frame_records"]}
    wanted = dict(protocol_sha256=expected["protocol_sha256"], input_ids=expected["input_ids"],
                  input_hashes=[records[i]["image_sha256"] for i in expected["input_ids"]])
    settings = rec.get("settings", {})
    backbone = settings.get("backbone")
    if backbone not in ("vggt", "omega") or type(settings.get("known_K")) is not bool:
        raise ValueError(f"{label}: missing backbone/known_K settings for network contract")
    wanted.update(backbone=backbone, known_K=meta_K if settings["known_K"] else None)
    for key, value in wanted.items():
        if key not in contract or contract[key] != value:
            raise ValueError(f"{label}: network_contract.{key} mismatch")
    paths = dict(preprocessing_sha256=Path(ROOT) / "scripts" / "part1_vggt.py",
                 weights_sha256=Path(ROOT) / "checkpoints" / (
                     "VGGT-Omega/vggt_omega_1b_512.pt" if backbone == "omega" else "VGGT-1B/model.safetensors"))
    for key, path in paths.items():
        path = path.resolve(strict=True)
        if path not in snapshot:
            snapshot[path] = _file_hash(path)
        if contract.get(key) != snapshot[path]:
            raise ValueError(f"{label}: network_contract.{key} mismatch against local frozen source")
    return dict(sha256=_object_hash(contract), contract=contract)


def _check_identity_claim(claim, expected, label):
    """Fail closed on unrecognised hash claims rather than treating them as legacy.

    Accept flat *_sha256 claims and {ply,recon,results,source_metadata}: {sha256}
    containers, as well as protocol metadata. Paths are never used as identity.
    """
    if not isinstance(claim, dict) or not claim:
        raise ValueError(f"{label}: source identity must be a nonempty dictionary")
    checked = 0
    for key, value in claim.items():
        if key == "protocol" and value is not None:
            _check_protocol_claim(value, expected, label + ".protocol")
            checked += 1
        elif key in expected:
            if _jsonable(value) != expected[key]:
                raise ValueError(f"{label}: {key} mismatch")
            checked += 1
        elif key in ("ply", "recon", "results", "source_metadata") and isinstance(value, dict):
            digest_key = key + "_sha256"
            if digest_key not in expected or value.get("sha256") != expected[digest_key]:
                raise ValueError(f"{label}: {key} hash mismatch")
            checked += 1
        elif isinstance(value, dict):
            checked += _check_identity_claim(value, expected, label + "." + key)
        elif key.endswith(("_sha256", "_hash")) or key in ("sha256", "input_ids"):
            raise ValueError(f"{label}: unsupported identity field {key!r}; cannot verify")
    if not checked:
        raise ValueError(f"{label}: no verifiable source identity claims")
    return checked


def _provenance(record, expected, label, self_tag):
    if record.get("scene", expected["scene"]) != expected["scene"]:
        raise ValueError(f"{label}: scene mismatch")
    if record.get("tag", self_tag) != self_tag:
        raise ValueError(f"{label}: tag mismatch")
    found = []
    for location, obj in (("record", record), ("settings", record.get("settings", {}))):
        if not isinstance(obj, dict):
            raise ValueError(f"{label}: invalid {location}")
        if obj.get("protocol") is not None:
            _check_protocol_claim(obj["protocol"], expected, label + "." + location)
            found.append(location + ".protocol")
        for key in ("identity", "source_identity"):
            if obj.get(key) is not None:
                _check_identity_claim(obj[key], expected, label + "." + location + "." + key)
                found.append(location + "." + key)
        for key in ("input_ids", "protocol_sha256", "source_metadata_sha256", "recon_sha256", "ply_sha256"):
            if key in obj:
                if _jsonable(obj[key]) != expected[key]:
                    raise ValueError(f"{label}: {location}.{key} mismatch")
                if key != "input_ids":
                    found.append(location + "." + key)
    return dict(legacy_provenance=not found, verified_claims=found,
                input_ids=expected["input_ids"],
                note="No stored protocol/source identity; poses and current bytes verified" if not found else None)


def _safe_output(path, out_root, source_roots):
    path = Path(path).resolve()
    if not path.is_relative_to(out_root):
        raise ValueError(f"output escapes --out: {path}")
    # Protect every run, not only the requested tags, including symlink aliases.
    for part in ("part2", "part3"):
        tree = (Path(ROOT) / "outputs" / part).resolve()
        if path.is_relative_to(tree):
            raise ValueError(f"output cannot be under source run tree: {path}")
    if any(path.is_relative_to(root) or root.is_relative_to(path) for root in source_roots):
        raise ValueError(f"output overlaps a source run: {path}")
    if path.exists():
        if not path.is_dir():
            raise ValueError(f"output is not a directory: {path}")
        for base, dirs, files in os.walk(path, followlinks=False):
            for name in dirs + files:
                entry = Path(base) / name
                if entry.is_symlink() or (entry.is_file() and entry.stat().st_nlink != 1):
                    raise ValueError(f"output contains a symlink/hardlink: {entry}")
    return path


def _models(args, manifest, input_ids, snapshot, meta_K):
    models, source_roots = [], set()
    base = Path(ROOT) / "outputs"
    protocol_hash = snapshot[args.protocol.resolve()]
    for kind, tags in (("part2", args.part2_tags), ("part3", args.runs)):
        for tag in tags:
            run = (base / kind / args.scene / tag).resolve(strict=True)
            source_roots.add(run)
            results_path = run / "results.json" if kind == "part3" else None
            results = _snapshot_json(results_path, snapshot) if results_path else None
            src = results["settings"]["source"] if results is not None else tag
            if not isinstance(src, str) or src in (".", "..") or not re.fullmatch(r"[A-Za-z0-9_.-]+", src):
                raise ValueError(f"{tag}: unsafe Part 2 source tag")
            source = (base / "part2" / args.scene / src).resolve(strict=True)
            source_roots.add(source)
            rec_path = source / "recon.json"
            rec = _snapshot_json(rec_path, snapshot)
            source_ply = (Path(ROOT) / rec["ply"]).resolve(strict=True)
            if not source_ply.is_relative_to(source):
                raise ValueError(f"{rec_path}: rec['ply'] escapes its source run")
            _remember_hash(source_ply, snapshot)
            source_est = _poses(rec.get("c2w"), str(rec_path))
            actual_ids = list(source_est)
            if actual_ids != input_ids and not args.resource_only:
                raise ValueError(f"{tag}: source input IDs differ from protocol: {actual_ids} != {input_ids}")
            expected = dict(scene=args.scene, tag=src, source=src, input_ids=actual_ids,
                            protocol_sha256=protocol_hash, protocol_scene=manifest,
                            source_metadata_sha256=manifest["source_metadata_sha256"],
                            recon_sha256=snapshot[rec_path.resolve()], ply_sha256=snapshot[source_ply])
            if results_path:
                expected["results_sha256"] = snapshot[results_path.resolve()]
            provenance = {"part2": _provenance(rec, expected, str(rec_path), src)}
            network = _check_network_contract(rec, expected, meta_K, snapshot, str(rec_path))
            if network is not None:
                provenance["part2"]["network_contract"] = network
            if results is not None:
                provenance["loop"] = _provenance(results, expected, str(results_path), tag)
                history = results.get("history")
                if not isinstance(history, list):
                    raise ValueError(f"{tag}: missing history")
                hist = {}
                for h in history:
                    if not isinstance(h, dict) or h.get("round") in hist:
                        raise ValueError(f"{tag}: invalid/duplicate history round")
                    hist[h.get("round")] = h
            for rnd in args.rounds if kind == "part3" else ["round0"]:
                if kind == "part3":
                    if rnd not in hist:
                        raise ValueError(f"{tag}: missing history {rnd}; no fallback permitted")
                    est = _poses(hist[rnd].get("c2w"), f"{tag}/{rnd}")
                    if list(est) != actual_ids:
                        raise ValueError(f"{tag}/{rnd}: round input IDs differ from its Part 2 source")
                    ply = (run / "ply" / (rnd + ".ply")).resolve(strict=True)
                    if not ply.is_relative_to(run):
                        raise ValueError(f"{tag}/{rnd}: round PLY escapes the source run")
                else:
                    est, ply = source_est, source_ply
                _remember_hash(ply, snapshot)
                round_provenance = dict(provenance)
                if kind == "part3":
                    round_expected = dict(expected, ply_sha256=snapshot[ply], round=rnd,
                                          pose_sha256=_object_hash(est))
                    round_provenance["round"] = _provenance(hist[rnd], round_expected, f"{tag}/{rnd}", tag)
                K = np.asarray(rec["K"], dtype=np.float64) if rec.get("K") is not None else None
                if K is not None and (K.shape != (3, 3) or not np.isfinite(K).all()
                                      or K[0, 0] <= 0 or K[1, 1] <= 0):
                    raise ValueError(f"{tag}: invalid reconstruction K")
                models.append(dict(kind=kind, tag=tag, round=rnd, est=est, ply=ply, K=K,
                                   provenance=round_provenance, source_tag=src,
                                   source_hashes=dict(ply_sha256=snapshot[ply],
                                                      source_ply_sha256=snapshot[source_ply],
                                                      recon_sha256=snapshot[rec_path.resolve()],
                                                      results_sha256=snapshot[results_path.resolve()] if results_path else None),
                                   source_paths=dict(ply=str(ply), recon=str(rec_path),
                                                     results=str(results_path) if results_path else None)))
    # Even resource smoke comparisons must use one and the same actual input set.
    if any(list(m["est"]) != list(models[0]["est"]) for m in models):
        raise ValueError("requested models do not use the same input set")
    out_root = args.out.resolve()
    _safe_output(out_root, out_root, source_roots)
    for model in models:
        model["out"] = _safe_output(out_root / args.scene / model["tag"] / model["round"], out_root, source_roots)
    return models, source_roots


def _runtime_identity(gs_eval, snapshot):
    """Only called for actual evaluation, never by parsing or CPU-only helpers."""
    packages = {}
    for name in ("numpy", "torch", "torchvision", "Pillow", "lpips", "plyfile"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    code = {"part3_eval_all": _remember_hash(__file__, snapshot)}
    prefixes = ("common", "gs_eval", "gaussian_renderer", "scene", "utils", "lpipsPyTorch",
                "diff_gaussian_rasterization", "simple_knn")
    for name, mod in list(sys.modules.items()):
        file = getattr(mod, "__file__", None)
        if file and any(name == p or name.startswith(p + ".") for p in prefixes):
            path = Path(file).resolve()
            if path.is_file():
                code[name] = _remember_hash(path, snapshot)
    torch = gs_eval.torch
    gpu = torch.cuda.get_device_properties(torch.cuda.current_device())
    return dict(python=platform.python_version(), implementation=platform.python_implementation(),
                platform=platform.platform(), packages=packages, code_sha256=code,
                code_bundle_sha256=_object_hash(code), torch_cuda=torch.version.cuda,
                torch_hip=torch.version.hip, gpu=dict(name=gpu.name, total_memory=gpu.total_memory,
                                                      major=gpu.major, minor=gpu.minor),
                cudnn_version=torch.backends.cudnn.version(),
                deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                cudnn_benchmark=torch.backends.cudnn.benchmark,
                cudnn_deterministic=torch.backends.cudnn.deterministic,
                environment={key: os.environ.get(key) for key in (
                    "CUBLAS_WORKSPACE_CONFIG", "PYTORCH_ROCM_ARCH", "MIOPEN_FIND_MODE",
                    "HIPBLAS_WORKSPACE_CONFIG", "NVIDIA_TF32_OVERRIDE")})


def _alignment(meta, est, frames, alignment, gs_eval):
    ids = list(est)
    gt = np.asarray(meta["c2w"])[ids]
    cams = np.stack(list(est.values()))
    if any(np.sum((x[:, :3, 3] - x[:, :3, 3].mean(0)) ** 2) < 1e-12 for x in (cams, gt)):
        raise ValueError("input trajectory has zero extent; Sim(3)/ATE is undefined")
    s, R, t = (align_pose_sim3(cams, gt) if alignment == "orientation"
               else umeyama(cams[:, :3, 3], gt[:, :3, 3]))
    if not np.isfinite(s) or s <= 0 or not np.isfinite(R).all() or not np.isfinite(t).all():
        raise ValueError("nonfinite/nonpositive Sim(3) alignment")
    mapped, reported = gs_eval.test_poses_in_recon_frame(meta, est, frames=frames, alignment=alignment)
    if set(mapped) != set(frames):
        raise ValueError("alignment API did not return exactly the requested frame IDs")
    for i in frames:
        expected = np.eye(4)
        expected[:3, :3] = R.T @ meta["c2w"][i][:3, :3]
        expected[:3, 3] = R.T @ (meta["c2w"][i][:3, 3] - t) / s
        if not np.allclose(mapped[i], expected, atol=1e-7, rtol=1e-6):
            raise ValueError(f"alignment API returned a different Sim(3) for frame {i}")
    sim3 = dict(alignment=alignment, scale=float(s), rotation=R.tolist(), translation=t.tolist(),
                input_ids=ids, direction="reconstruction_to_gt", equation="x_gt = scale * rotation @ x_recon + translation",
                api_metadata=_jsonable(reported))
    # common.pose_errors receives ONLY the actual input poses, never evaluation poses.
    errors = _jsonable(pose_errors(cams, gt))
    _json_bytes(errors)
    return mapped, sim3, errors


def _source_input_records(meta, ids, snapshot):
    """Observed current input bytes; NOT an attestation of legacy training inputs."""
    records = []
    for i in ids:
        frame = meta["frames"][i]
        image = (Path(meta["image_dir"]) / frame["file"]).resolve(strict=True)
        digest = snapshot[image] if image in snapshot else _remember_hash(image, snapshot)
        records.append(dict(id=i, file=frame["file"], src=frame["src"], image_sha256=digest))
    return records


def _metric_keys(args):
    base = ["psnr", "ssim", "lpips_alex", "lpips_vgg"] if args.dual_lpips else ["psnr", "ssim", "lpips_vgg"]
    # The modern evaluator names the backbone explicitly and returns both stages even at 0 iterations.
    return [k + "_noTTO" for k in base] + base


def _checked_result(result, frames, keys):
    rows = result.get("per_view")
    if not isinstance(rows, list):
        raise ValueError("evaluation did not return a per_view list")
    seen = {}
    for row in rows:
        if not isinstance(row, dict) or type(row.get("frame")) is not int:
            raise ValueError("per_view row has no integer frame ID")
        i = row["frame"]
        if i in seen or i not in frames:
            raise ValueError(f"unexpected/duplicate per_view frame {i}")
        for key in keys:
            if (isinstance(row.get(key), bool) or not isinstance(row.get(key), (int, float))
                    or not math.isfinite(row[key])):
                raise ValueError(f"frame {i}: missing/nonfinite metric {key}")
        seen[i] = row
    if set(seen) != set(frames):
        raise RuntimeError(f"incomplete evaluation: got {len(seen)}/{len(frames)}; missing {sorted(set(frames) - set(seen))}")
    mean = {key: math.fsum(seen[i][key] for i in frames) / len(frames) for key in keys}
    for key, value in mean.items():
        supplied = result.get("mean", {}).get(key)
        if not isinstance(supplied, (int, float)) or not math.isclose(supplied, value, rel_tol=1e-9, abs_tol=1e-8):
            raise ValueError(f"returned mean is inconsistent with per_view: {key}")
    return [seen[i] for i in frames], mean


def _summaries(rows, frames, keys, iters):
    selected = {row["frame"]: row for row in rows}
    mean = {key: math.fsum(selected[i][key] for i in frames) / len(frames) for key in keys} if frames else {}
    return dict(count=len(frames), frames=frames, mean=mean,
                noTTO={key[:-6]: value for key, value in mean.items() if key.endswith("_noTTO")},
                tto=dict(iters=iters, mean={key: value for key, value in mean.items() if not key.endswith("_noTTO")}))


def _audit_records(out, identity, rows, mean, mapped):
    """CPU-only audit of the evaluator's durable evidence, including on aggregate reuse."""
    from gs_eval import _validate_frame_record
    directory = out / "per_view"
    manifest_path, complete_path = directory / "manifest.json", directory / "complete.json"
    manifest, complete = _read_json(manifest_path), _read_json(complete_path)
    settings = manifest["settings"]
    digest = _object_hash(settings)
    if (settings.get("schema") != "cv.gs_eval.settings.v1" or settings.get("identity") != identity
            or manifest.get("settings_sha256") != digest or complete.get("settings_sha256") != digest
            or complete.get("schema") != "cv.gs_eval.complete.v1" or complete.get("complete") is not True
            or settings.get("frames") != identity["frames"] or settings.get("K") != identity["scaled_K"]
            or settings.get("initial_c2w") != {str(i): _jsonable(mapped[i]) for i in identity["frames"]}
            or settings.get("quantization_bridge", False) != identity["quantization_bridge"]):
        raise ValueError("evaluator evidence has mismatched settings/completeness")
    saved_mean = complete.get("mean", {})
    if set(saved_mean) != set(mean) or any(not math.isclose(saved_mean[k], value, rel_tol=1e-9, abs_tol=1e-8)
                                          for k, value in mean.items()):
        raise ValueError("evaluator completion mean differs from per-view metrics")
    frozen = complete.get("frozen", {})
    if (frozen.get("versions_and_gradients_unchanged") is not True
            or frozen.get("values_unchanged") is not True
            or frozen.get("gaussian_sha256") != settings.get("gaussian_sha256")):
        raise ValueError("evaluator completion lacks frozen-Gaussian verification")
    expected = {f"frame_{i:05d}.json" for i in identity["frames"]}
    hashes = complete.get("frame_records", {})
    if set(hashes) != expected or {p.name for p in directory.glob("frame_*.json")} != expected:
        raise ValueError("evaluator frame record set is incomplete or contains extra frames")
    records, by_frame = {}, {row["frame"]: row for row in rows}
    for i in identity["frames"]:
        filename = f"frame_{i:05d}.json"
        path = directory / filename
        if _file_hash(path) != hashes[filename]:
            raise ValueError(f"evaluator frame record missing/modified: {filename}")
        record = _read_json(path)
        metrics = {key: value for key, value in by_frame[i].items() if key != "frame"}
        expected_render = str((out / "renders" / f"{i:05d}.png").resolve()) if identity["save_renders"] else None
        _validate_frame_record(record, i, np.asarray(mapped[i]), digest, list(mean), frozen["gaussian_sha256"],
                               identity["tto_iters"], expected_render, identity["quantization_bridge"])
        if (record.get("schema") != "cv.gs_eval.frame.v1" or record.get("complete") is not True
                or record.get("frame") != i or record.get("settings_sha256") != digest
                or record.get("metrics") != metrics or record.get("initial_c2w") != _jsonable(mapped[i])
                or record.get("frozen", {}).get("gaussian_sha256") != frozen["gaussian_sha256"]
                or record.get("frozen", {}).get("versions_and_gradients_unchanged") is not True
                or not isinstance(record.get("correction"), dict)
                or not isinstance(record.get("elapsed_s"), (int, float))
                or not math.isfinite(record["elapsed_s"]) or record["elapsed_s"] < 0):
            raise ValueError(f"evaluator frame metadata/metrics mismatch: {filename}")
        if identity["quantization_bridge"] and not isinstance(record.get("quantization_bridge"), dict):
            raise ValueError(f"missing quantization bridge: {filename}")
        if identity["save_renders"]:
            render_path = (out / "renders" / f"{i:05d}.png").resolve()
            if record.get("render_file") != str(render_path) or _file_hash(render_path) != record.get("render_sha256"):
                raise ValueError(f"saved smoke render missing/modified: {filename}")
        elif record.get("render_file") is not None or record.get("render_sha256") is not None:
            raise ValueError(f"unexpected render output: {filename}")
        records[filename] = dict(sha256=hashes[filename], frame=i, elapsed_s=record["elapsed_s"],
                                 correction=record["correction"], frozen=record["frozen"],
                                 quantization_bridge=record.get("quantization_bridge"))
    for name, weight in settings["metric_identity"]["weights"].items():
        if _file_hash(weight["path"]) != weight["sha256"]:
            raise ValueError(f"LPIPS weight changed since evaluation: {name}")
    return dict(settings_sha256=digest, settings=settings, frozen=frozen, records=records,
                quantization_bridge=complete.get("quantization_bridge"),
                manifest_sha256=_file_hash(manifest_path), complete_sha256=_file_hash(complete_path))


def _aggregate(identity, rows, mean, sim3, errors, model, args, evidence=None):
    frames, inputs = identity["frames"], identity["input_ids"]
    groups = {}
    for group, selected in (
            ("interpolation", [i for i in frames if inputs[0] < i < inputs[-1]]),
            ("extrapolation", [i for i in frames if i < inputs[0] or i > inputs[-1]]),
            ("input_overlap", [i for i in frames if i in inputs])):
        groups[group] = _summaries(rows, selected, _metric_keys(args), args.tto_iters)
    out = dict(schema="cv.adags_evaluation.v1", identity=identity, identity_sha256=_object_hash(identity),
               model_sha256=identity["model_sha256"], complete=True,
               expected_count=len(frames), count=len(rows), completeness_scope="selected_frames",
               protocol_eval_count=len(identity["eval_ids"]), source_input_count=len(inputs),
               protocol_input_count=len(identity.get("protocol_input_ids", inputs)),
               resource_only=args.resource_only,
               benchmark_eligible=not args.resource_only and args.frames != "smoke",
               full_eval_complete=frames == identity["eval_ids"],
               scene=args.scene, tag=model["tag"], round=model["round"], frames=frames,
               mean=mean, per_view=rows, pose=errors, sim3=sim3, subgroups=groups,
               provenance=model["provenance"], source_paths=model["source_paths"])
    out.update({key: value for key, value in _summaries(rows, frames, _metric_keys(args), args.tto_iters).items()
                if key in ("noTTO", "tto")})
    if evidence is not None:
        out["evaluator"] = evidence
        if evidence.get("quantization_bridge") is not None:
            out["quantization_bridge"] = evidence["quantization_bridge"]
    out["aggregate_sha256"] = _object_hash(out)
    return out


def _reuse(aggregate, identity, args, sim3, errors, model, evidence=None):
    if aggregate.get("identity") != identity or aggregate.get("identity_sha256") != _object_hash(identity):
        raise ValueError("existing aggregate has a different evaluation identity")
    if aggregate.get("model_sha256") != identity["model_sha256"]:
        raise ValueError("existing aggregate has a different model hash")
    check = dict(aggregate)
    digest = check.pop("aggregate_sha256", None)
    if digest != _object_hash(check):
        raise ValueError("existing aggregate checksum mismatch")
    rows, mean = _checked_result(aggregate, identity["frames"], _metric_keys(args))
    rebuilt = _aggregate(identity, rows, mean, sim3, errors, model, args, evidence)
    # Source paths are diagnostic only and may legitimately change when relocating a run.
    for key in rebuilt:
        if key not in ("aggregate_sha256", "source_paths") and aggregate.get(key) != rebuilt[key]:
            raise ValueError(f"existing aggregate failed completeness/metadata verification: {key}")
    return aggregate


def _write_new_json(path, value):
    """Atomic, exclusive publish: never replace an existing binding or aggregate."""
    content = _json_bytes(value)
    fd, name = tempfile.mkstemp(prefix=".pending-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        os.link(name, path)  # EEXIST is intentional; no overwrite on races.
    finally:
        os.unlink(name)


@contextmanager
def _model_lock(out):
    out.mkdir(parents=True, exist_ok=True)
    fd = os.open(out / ".eval.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        if os.fstat(fd).st_nlink != 1:
            raise ValueError("output lock is hardlinked")
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        os.close(fd)


def protocol_main(args):
    snapshot = {}
    # Bind the exact on-disk code before imports; a parallel edit must fail, not mislabel a run.
    for name in ("part3_eval_all.py", "common.py", "gs_eval.py"):
        path = Path(__file__).resolve().parent / name
        snapshot[path] = _file_hash(path)
    meta, manifest, ids, frames = _manifest(args, snapshot)
    models, source_roots = _models(args, manifest, ids["input_ids"], snapshot, _jsonable(meta["K"]))
    alignment_meta = meta
    if list(models[0]["est"]) != ids["input_ids"]:
        # Resource-only legacy smoke may contain inputs outside the manifest cap.
        alignment_meta = load_scene(args.scene)
    actual_inputs = list(models[0]["est"])
    if any(i >= len(alignment_meta["c2w"]) for i in actual_inputs):
        raise ValueError("source input pose is outside the original scene")
    if set(actual_inputs) & set(frames) and not args.resource_only:
        raise ValueError("evaluation frames overlap source inputs")
    source_inputs = _source_input_records(alignment_meta, actual_inputs, snapshot)
    import gs_eval

    _verify_snapshot(snapshot)
    runtime = _runtime_identity(gs_eval, snapshot)
    scale = args.scale if args.scale is not None else float(gs_eval.eval_scale(meta))
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("invalid effective evaluation scale")
    for model in models:
        mapped, sim3, errors = _alignment(alignment_meta, model["est"], frames, args.alignment, gs_eval)
        K = np.asarray(meta["K"] if model["K"] is None else model["K"], dtype=np.float64)
        model_identity = dict(kind=model["kind"], scene=args.scene, tag=model["tag"], round=model["round"],
                              source_tag=model["source_tag"], **model["source_hashes"],
                              pose_sha256=_object_hash(model["est"]), input_ids=actual_inputs, K=K.tolist(),
                              source_input_records_sha256=_object_hash(source_inputs))
        identity = dict(schema="cv.adags_evaluation_identity.v1", **model_identity,
                        model_sha256=_object_hash(model_identity), protocol_sha256=snapshot[args.protocol.resolve()],
                        source_metadata_sha256=manifest["source_metadata_sha256"],
                        frame_records_sha256=_object_hash(manifest["frame_records"]),
                        gt_c2w_sha256=_object_hash(alignment_meta["c2w"]),
                        protocol_input_ids=ids["input_ids"], source_input_records=source_inputs,
                        source_input_hash_scope="current_bytes_not_legacy_training_attestation",
                        eval_ids=ids["eval_ids"], frames=frames,
                        frames_mode=args.frames, scale=scale, scale_override=args.scale,
                        scaled_K=(K * np.array([[scale], [scale], [1.0]])).tolist(),
                        image_size=[round(meta["width"] * scale), round(meta["height"] * scale)],
                        tto_iters=args.tto_iters, alignment=args.alignment, dual_lpips=args.dual_lpips,
                        verify_frozen=args.verify_frozen, resource_only=args.resource_only,
                        quantization_bridge=args.quantization_bridge,
                        white_bg=False, save_renders=args.frames == "smoke", sim3=sim3, runtime=runtime)
        # No output path is part of either model or evaluation identity.
        identity = _jsonable(identity)
        out = _safe_output(model["out"], args.out.resolve(), source_roots)
        with _model_lock(out):
            _safe_output(out, args.out.resolve(), source_roots)
            binding = dict(schema="cv.adags_evaluation_binding.v1", identity=identity,
                           identity_sha256=_object_hash(identity), model_sha256=identity["model_sha256"])
            binding_path, aggregate_path = out / "binding.json", out / "aggregate.json"
            if binding_path.exists():
                if _read_json(binding_path) != binding:
                    raise ValueError(f"{out}: existing binding belongs to different source/model/settings")
            else:
                if any(p.name != ".eval.lock" for p in out.iterdir()):
                    raise ValueError(f"{out}: refusing to adopt unbound pre-existing outputs")
                _write_new_json(binding_path, binding)
            _verify_snapshot(snapshot)
            if aggregate_path.exists():
                saved = _read_json(aggregate_path)
                rows, mean = _checked_result(saved, frames, _metric_keys(args))
                evidence = _audit_records(out, identity, rows, mean, mapped)
                aggregate = _reuse(saved, identity, args, sim3, errors, model, evidence)
                print(f"REUSED {args.scene}/{model['tag']}/{model['round']} count={aggregate['count']}", flush=True)
                continue
            g = gs_eval.load_gaussians(str(model["ply"]))
            try:
                result = gs_eval.evaluate(g, meta, mapped, tto_iters=args.tto_iters, K=K.tolist(),
                                          save_dir=str(out / "renders") if args.frames == "smoke" else None,
                                          scale=scale, dual_lpips=args.dual_lpips, record_dir=str(out / "per_view"),
                                          identity=identity, verify_frozen=args.verify_frozen,
                                          quantization_bridge=args.quantization_bridge)
            finally:
                del g
            rows, mean = _checked_result(result, frames, _metric_keys(args))
            _verify_snapshot(snapshot)
            evidence = _audit_records(out, identity, rows, mean, mapped)
            aggregate = _aggregate(identity, rows, mean, sim3, errors, model, args, evidence)
            _write_new_json(aggregate_path, aggregate)
            print(f"COMPLETE {args.scene}/{model['tag']}/{model['round']} count={len(rows)}/{len(frames)} "
                  f"resource_only={args.resource_only} mean={mean}", flush=True)


def main(argv=None):
    args = parse_args(argv)
    if args.protocol is None:
        legacy_main(args)
    else:
        protocol_main(args)


if __name__ == "__main__":
    main()
