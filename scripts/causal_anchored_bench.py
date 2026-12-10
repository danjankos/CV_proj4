"""Chronological RGB-only tracking, fixed-anchor BA, and locked-pose replay."""

import argparse
import json
import os
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image

import brpo_approx_pose as brpo
from causal_omega_inputs import CACHE, ROOT, RUN, read, sha, write

BENCH = ROOT / "outputs/bench/causal_anchored_pose"
ARMS = ("lk", "lightglue", "anchored", "anchored_guard", "lightglue_temporal", "smooth_lightglue",
        "smooth_temporal", "smooth_temporal_motion")
OMEGA_SHA = "c02da418b18bb01d0392598d3f6147366bcde1bb70fd08a5e3bf7925b0667934"


def size_calibration(m, width, height):
    ratio = np.array([width/m["W"], height/m["H"]])
    optical = np.array(m["K"], dtype=float)
    optical[:2] *= ratio[:, None]
    optical[:2, 2] += (ratio-1)/2
    raster = optical.copy()
    raster[:2, 2] += .5
    return optical, raster


def source_manifest(scene):
    d = RUN / scene
    m = read(d / "manifest.json")
    c = m["calibration"]
    assert c["original_size"] == [m["W"], m["H"]]
    w, h = c["train_size"]
    prior_k = np.array(m["K"])
    prior_k[:2] *= np.array([w/m["W"], h/m["H"]])[:,None]
    assert np.allclose(prior_k, c["train_K"])
    assert m["keyframes"][0] == 0
    assert [row["id"] for row in m["images"]] == list(range(len(m["images"])))
    assert sorted(m["eval_ids"] + m["keyframes"]) == list(range(len(m["images"])))
    return d, m


def rgb(m, i, size=None):
    im = m["images"][i]
    assert im["id"] == i and sha(im["path"]) == im["sha256"]
    with Image.open(im["path"]) as handle:
        assert handle.size == (m["W"], m["H"])
        image = handle.convert("RGB")
        return image.resize(size, Image.Resampling.LANCZOS) if size else image


def bootstrap(scene):
    from part1_vggt import OMEGA_WEIGHTS, load_omega, omega_infer

    d, m = source_manifest(scene)
    assert sha(OMEGA_WEIGHTS) == OMEGA_SHA
    ids = m["keyframes"][:2]
    model = load_omega(offload=False)
    prediction = omega_infer([rgb(m, i) for i in ids], model=model, offload=False)
    matrix = np.broadcast_to(np.eye(4), (2,4,4)).copy()
    matrix[:, :3] = prediction["extrinsic"]
    relative = matrix[0] @ np.linalg.inv(matrix[1])
    assert np.isfinite(relative).all() and np.linalg.norm(relative[:3,3]) > 1e-6
    out = BENCH / scene
    out.mkdir(parents=True, exist_ok=True)
    write(out / "bootstrap.json", dict(ids=ids, relative=relative.tolist(), omega_sha=OMEGA_SHA,
          inputs=[m["images"][i]["sha256"] for i in ids], inference=prediction["timing"],
          manifest=sha(d/"manifest.json")))


def depth_packet(scene, m, frame, references, size):
    packet = CACHE / scene / f"depth_{frame:04d}.npz"
    if not packet.is_file():
        packet = RUN / "depth" / scene / packet.name
    record = read(packet.with_suffix(".json"))
    ids = ([references[0]["frame"]] if references else []) + [frame]
    assert record["frames"] == ids and record["sha256"] == sha(packet)
    assert record["images"] == [m["images"][i]["sha256"] for i in ids]
    assert record["omega_sha256"] == OMEGA_SHA and max(ids) == frame
    with np.load(packet) as data:
        assert data["ids"].tolist() == ids
        depth = [cv2.resize(z, size, interpolation=cv2.INTER_LINEAR) for z in data["depth"]]
    if not references:
        good = np.isfinite(depth[0]) & (depth[0] > .01)
        scale = 1 / float(np.median(depth[0][good]))
    else:
        latest = references[0]["depth"]
        good = np.isfinite(latest) & (latest > .025) & np.isfinite(depth[0]) & (depth[0] > .01)
        scale = float(np.median(latest[good]/depth[0][good])) if good.sum() >= 100 else references[0]["scale"]
    assert np.isfinite(scale) and scale > 0
    return depth[-1]*scale, scale, ids, record["sha256"]


def runtime(d, out):
    assert "diff_gaussian_rasterization" not in sys.modules
    spec = read(d / "native_spec.json")
    if not spec.get("public_run"):
        return brpo.runtime(out, spec)
    import torch

    native_root = Path(spec["native_search"]).resolve()
    sys.path.insert(0, str(native_root))
    from diff_gaussian_rasterization import _C
    binary = Path(_C.__file__).resolve()
    if not binary.is_relative_to(native_root) or sha(binary) != spec["native_hash"]:
        raise ValueError("Loaded rasterizer differs from the registered binary.")
    import gs_eval
    write(out/"runtime.json", dict(native=dict(path=str(binary),sha256=sha(binary)),
                                  python=sys.executable,torch=str(torch.__version__)))
    return gs_eval


def track(scene, arm, stop=None):
    import torch
    import causal_anchored_pose as front
    import track_causal_omega as mapping

    d, m = source_manifest(scene)
    if stop is not None:
        m = dict(m, images=m["images"][:stop+1], keyframes=[i for i in m["keyframes"] if i <= stop],
                 eval_ids=[i for i in m["eval_ids"] if i <= stop])
    root = BENCH / scene
    out = root / (arm if stop is None else f"{arm}_prefix{stop}")
    out.mkdir(parents=True)
    gs = runtime(d, out)
    from gs_trainer import View, render_views

    use_motion_hint = arm == "smooth_temporal_motion"
    smooth = arm in ("smooth_lightglue", "smooth_temporal") or use_motion_hint
    use_temporal = arm in ("anchored_guard", "lightglue_temporal", "smooth_temporal") or use_motion_hint
    if smooth:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(876)
    torch.set_num_threads(4)
    cv2.setRNGSeed(876)
    cv2.setNumThreads(1)
    batch = m["images"]
    available = m["keyframes"]
    bootstrap_path = root / "bootstrap.json"
    first_key, *remaining = available
    second_key = remaining[0] if remaining else None
    w = min(512, m["W"])
    h = round(m["H"]*w/m["W"])
    k, raster_k = size_calibration(m,w,h)
    prior, prior2 = np.eye(4), np.eye(4)
    g = gs.GaussianModel(0)
    g.active_sh_degree = 0
    mapping.BLACK = torch.zeros(3, device="cuda")
    features = None if arm == "lk" else front.Features()
    versions, views, refs = [], [], []
    snap = None
    ref_by_frame = {}
    previous_observation = None

    with (out/"trace.jsonl").open("x", buffering=1) as journal:
        for row in batch:
            i = row["id"]
            seed = 876+i if smooth else None
            im = np.array(rgb(m, i, (w,h)))
            gray = cv2.cvtColor(im,cv2.COLOR_RGB2GRAY)
            image = torch.tensor(im, device="cuda").permute(2,0,1).float()/255
            admit = i in available
            query = features.extract(image) if features is not None else None
            if admit:
                depth, scale, depth_ids, depth_hash = depth_packet(scene, m, i, refs, (w,h))
            ba = dict(used=False)
            localization = {}
            if i == first_key:
                pose = np.eye(4)
            else:
                assert refs[0]["frame"] == versions[-1]["frame"] < i
                fallback = prior @ np.linalg.inv(prior2) @ prior
                if i == second_key:
                    boot = read(bootstrap_path)
                    assert boot["manifest"] == sha(d/"manifest.json") and boot["ids"] == available[:2]
                    assert boot["omega_sha"] == OMEGA_SHA
                    assert boot["inputs"] == [m["images"][j]["sha256"] for j in available[:2]]
                    relative = np.array(boot["relative"])
                    relative[:3,3] *= scale
                    init, inliers = refs[0]["pose"] @ relative, 0
                    method = "omega_bootstrap"
                elif features is None:
                    init, inliers = mapping.localize(gray, refs[0], k, prior, prior2)
                    method = "lk_pnp" if inliers else "velocity"
                else:
                    anchored = arm in ("anchored", "anchored_guard")
                    count = 3 if admit and anchored else 2
                    selected = refs[:count]
                    matches = [(ref, features.pairs(query, ref)) for ref in selected]
                    init, inliers = front.localize(matches,k,fallback,seed=seed,smooth=smooth,
                                                   use_motion_hint=use_motion_hint,diagnostics=localization)
                    method = "lightglue_pnp" if inliers else "velocity"
                    if use_temporal and inliers < 32:
                        same_ref = previous_observation["frame"] == refs[0]["frame"]
                        if not same_ref:
                            prior_cam = gs.Cam(previous_observation["pose"],raster_k,w,h)
                            (rendered,) = render_views(g,[prior_cam])
                            temporal = dict(previous_observation,depth=rendered["depth"].cpu().numpy())
                            temporal["depth"][rendered["alpha"].cpu().numpy() < .5] = 0
                            temporal_info = {}
                            candidate, temporal_inliers = front.localize([(temporal,features.pairs(query,temporal))],
                                k, fallback, seed=seed, smooth=smooth, use_motion_hint=use_motion_hint,
                                diagnostics=temporal_info)
                            if temporal_inliers >= max(32,inliers):
                                init,inliers,method = candidate,temporal_inliers,"temporal_lightglue_pnp"
                                localization = temporal_info
                        if inliers < 32 and arm == "anchored_guard":
                            init,inliers,method = fallback,0,"velocity"
                    if admit and anchored:
                        ids = [ref["frame"] for ref in selected]
                        assert all(j < i for j in ids)
                        step = np.linalg.norm(refs[0]["pose"][:3,3]-refs[1]["pose"][:3,3])
                        candidate, ba = front.refine(matches,k,init,depth,step,ids)
                        if arm == "anchored_guard" and ba["used"]:
                            jump = np.linalg.norm(candidate[:3,3]-init[:3,3])
                            angle = np.degrees(np.arccos(np.clip((np.trace(init[:3,:3].T @ candidate[:3,:3])-1)/2,-1,1)))
                            ba["used"] = bool(ba["inliers"] >= 25 and jump <= max(.01,.5*step) and angle <= 5)
                            ba.update(change_in_step_units=float(jump/max(step,.01)),change_deg=float(angle))
                        if ba["used"]:
                            init, method = candidate, "anchored_ba"
                refined = gs.refine_pose(g, gs.Cam(init,raster_k,w,h), image, mapping.BLACK,
                                         iters=24, lr=.0005, extent=refs[0]["extent"])
                corr = gs._correction_record(refined.q.cpu().numpy(), refined.t.cpu().numpy(), init)
                pose = np.asarray(corr["effective_c2w"])
                gs._check_gaussians(g,snap,values=False)
                trace = dict(frame=i,last_keyframe=refs[0]["frame"],map_sha=snap["sha256"],pose=pose.tolist(),
                             init=init.tolist(),method=method,pnp_inliers=inliers,tto_steps=24,ba=ba)
                if use_motion_hint:
                    trace["localization"] = localization
                journal.write(json.dumps(trace,allow_nan=False)+"\n")
                if admit:
                    journal.flush()
                    os.fsync(journal.fileno())
            prior2, prior = prior, pose
            if use_temporal:
                previous_observation = dict(frame=i,pose=pose,K=k,features=query)
            if not admit:
                continue
            if snap is not None:
                gs._check_gaussians(g,snap,values=True)
            geom_pose = pose.copy()
            geom_pose.flags.writeable = False
            mapping.add_gaussians(g,image,depth,geom_pose,k)
            view = View(str(i),geom_pose,raster_k,w,h,image)
            views.append(view)
            mapping.update_map(gs,g,views,None,"tracking")
            ref_by_frame[i] = dict(frame=i,gray=gray,pose=geom_pose,K=k,features=query,scale=scale)
            selected_views = views[-3:]
            refs = []
            for anchored, rendered in zip(reversed(selected_views), render_views(g,[v.cam for v in reversed(selected_views)])):
                ref = ref_by_frame[int(anchored.name)]
                z = rendered["depth"].cpu().numpy()
                z[rendered["alpha"].cpu().numpy() < .5] = 0
                valid = np.isfinite(z) & (z > 0)
                refs.append(dict(ref,depth=z,extent=float(np.median(z[valid])) if valid.any() else 1.))
            if len(views) > 3:
                expired = int(views[-4].name)
                del ref_by_frame[expired]
            snap = gs._gaussian_snapshot(g)
            versions.append(dict(frame=i,fit_ids=[int(v.name) for v in views],map_sha=snap["sha256"],
                                 pose=pose.tolist(),scale=scale,ba=ba,omega_inputs=depth_ids,
                                 depth_sha=depth_hash,map_gaussians=len(g.get_xyz)))
            print(scene,arm,"mapped",i,"points",len(g.get_xyz),"BA",ba,flush=True)
    gs._check_gaussians(g,snap,values=True)
    ply = out/"arrival_map.ply"
    g.save_ply(str(ply))
    write(out/"mapping.json",versions)
    write(out/"tracking_complete.json",dict(manifest=sha(d/"manifest.json"),trace=sha(out/"trace.jsonl"),
          map_history=sha(out/"mapping.json"),map=dict(path=str(ply),sha256=sha(ply)),track_size=[w,h],
          K_pixels=k.tolist(),K_raster=raster_k.tolist(),available_frames=len(batch),keyframes=available,
          pose_steps=24,map_steps=24,native=read(out/"runtime.json")["native"],
          pnp_refinement="smooth_radial" if smooth else "legacy_inlier_lm",temporal_fallback=use_temporal,
          motion_warm_start=use_motion_hint,
          per_frame_pnp_seed=smooth,cudnn_deterministic=torch.backends.cudnn.deterministic,
          cudnn_tf32=torch.backends.cudnn.allow_tf32,matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
          peak_reserved_mib=torch.cuda.max_memory_reserved()/1024**2))


def locked(scene, arm, prefix=None):
    d,m = source_manifest(scene)
    out = BENCH/scene/(arm if prefix is None else f"{arm}_prefix{prefix}")
    receipt = read(out/"tracking_complete.json")
    assert receipt["manifest"] == sha(d/"manifest.json") and receipt["map_history"] == sha(out/"mapping.json")
    assert receipt["trace"] == sha(out/"trace.jsonl") and receipt["map"]["sha256"] == sha(receipt["map"]["path"])
    trace = [json.loads(line) for line in (out/"trace.jsonl").read_text().splitlines()]
    mapped = read(out/"mapping.json")
    ids = receipt["keyframes"]
    assert [r["frame"] for r in trace] == list(range(1,receipt["available_frames"]))
    assert ids == [r["frame"] for r in mapped]
    assert all(r["fit_ids"] == ids[:j+1] for j,r in enumerate(mapped))
    assert all(r["omega_inputs"] == ids[max(j-1,0):j+1] for j,r in enumerate(mapped))
    version = {r["frame"]:r for r in mapped}
    for r in trace:
        i = r["frame"]
        last = max(j for j in ids if j < i)
        assert r["last_keyframe"] == last and r["map_sha"] == version[last]["map_sha"]
        assert np.isfinite(r["pose"]).all() and set(r["ba"].get("history_ids",[])) <= {j for j in ids if j < i}
        if i in version:
            assert r["pose"] == version[i]["pose"], "Keyframe pose was changed after its arrival"
    return d,m,out,receipt,trace,mapped


def score(scene, arm, final=False):
    from score_causal_omega import evaluate, source
    from common import load_scene, pose_errors

    d,m,out,receipt,trace,mapped = locked(scene,arm)
    assert receipt["available_frames"] == len(m["images"])
    stage = out/("final_runtime" if final else "score_runtime")
    stage.mkdir(exist_ok=True)
    gs = runtime(d,stage)
    spec = read(d/"native_spec.json")
    if not spec.get("public_run"):
        brpo.parity(stage,gs,spec["anchor"])
        gate = read(d/"parity/scene_pass.json")
        reference_scene = gate.get("reference_scene",scene)
        ref_dir, ref_m = source_manifest(reference_scene)
        if "frozen_replay_sha" in gate:
            assert gate["frozen_replay_sha"] == sha(ref_dir/"parity/scene_pass.json")
        anchor = source(reference_scene)
        anchor_dir = Path(anchor["run_scene"])
        frozen = gs.load_gaussians(str(brpo.verify(anchor["map"])))
        frozen.active_sh_degree = read(anchor_dir/"training_complete.json")["active_sh_degree"]
        ordered = ref_m["eval_ids"]
        old = [read(anchor_dir/f"frames/frame_{i:05d}.json") for i in (ordered[0],ordered[len(ordered)//2],ordered[-1])]
        replay = evaluate(gs,frozen,ref_m,{r["frame"]:np.array(r["initial_c2w"]) for r in old})
        parity = {row["frame"]:{key:abs(row[key]-prior["metrics"][key]) for key in row if key.endswith("_noTTO")}
                  for row,prior in zip(replay["per_view"],old)}
        assert max(max(row.values()) for row in parity.values()) < 1e-4
        write(out/"same_dataset_parity.json",dict(scene=reference_scene,per_frame=parity,map=anchor["map"]))
        del frozen
    for i in m["eval_ids"]:
        assert m["images"][i]["sha256"] == sha(m["images"][i]["path"])
    poses = {r["frame"]:np.array(r["pose"]) for r in trace if r["frame"] in m["eval_ids"]}
    assert list(poses) == m["eval_ids"]
    _, k = size_calibration(m,m["W"],m["H"])
    record = receipt["map"]
    if final:
        refit = read(out/"refit.json")
        assert refit["trace"] == receipt["trace"] and refit["mapping"] == receipt["map_history"]
        record = refit["map"]
    assert sha(record["path"]) == record["sha256"]
    g = gs.load_gaussians(record["path"])
    result = evaluate(gs,g,dict(m,K=k.tolist()),poses)
    truth = load_scene(scene)["c2w"]
    keys = m["keyframes"]
    all_ids = sorted([*poses,*keys])
    posed = {**poses, **{r["frame"]:np.array(r["pose"]) for r in mapped}}
    key_metrics = pose_errors(np.array([posed[i] for i in keys]),truth[keys])
    # Use an independent centre alignment across the sparse anchors and apply that same Sim(3) to every test frame.
    from common import umeyama
    s,r,t = umeyama(np.array([posed[i][:3,3] for i in keys]),truth[keys,:3,3])
    def calibrated(ids):
        before = np.array([posed[i][:3,3] for i in ids])
        diff = (s*before@r.T+t)-truth[ids,:3,3]
        return float(np.sqrt((diff**2).sum(1).mean()))
    output = dict(scene=scene,arm=arm,final=final,trace=receipt["trace"],map=record,frames=len(poses),
                  keyframe_ate_centers=calibrated(keys),test_ate_in_keyframe_alignment=calibrated(list(poses)),
                  all_ate_in_keyframe_alignment=calibrated(all_ids),pose_errors_orientation_alignment=key_metrics,
                  test_pose_fallbacks=sum(row["method"]=="velocity" for row in trace if row["frame"] in poses),
                  ba_keyframes=sum(row["ba"]["used"] for row in mapped),
                  scoring_tto_steps=0,metrics=result["mean"],per_frame=result["per_view"],native=receipt["native"],
                  archived_parity_gate_applied=not spec.get("public_run",False))
    write(out/("scores_final.json" if final else "scores.json"),output)
    print(scene,arm,final,output["metrics"],"ATE",output["keyframe_ate_centers"],
          output["test_ate_in_keyframe_alignment"],flush=True)


def refit(scene, arm, steps, *, teacher_control=None):
    import importlib.util
    import torch
    from types import SimpleNamespace

    d,m,out,receipt,_,mapped = locked(scene,arm)
    assert receipt["available_frames"] == len(m["images"])
    if teacher_control is not None:
        assert teacher_control in ("difix", "real_only")
        out = out.with_name(f"{arm}_teacher") / teacher_control
        out.mkdir(parents=True)
    stage = out/"refit_runtime"
    stage.mkdir(exist_ok=True)
    gs = runtime(d,stage)
    from gs_trainer import View, camera_extent, render_views, train

    source = Path(__file__).with_name("part3_loop.py")
    spec = importlib.util.spec_from_file_location("causal_difix_helpers",source)
    helpers = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helpers)

    w,h = m["calibration"]["train_size"]
    geo,raster = size_calibration(m,w,h)
    g = gs.load_gaussians(receipt["map"]["path"])
    assert receipt["keyframes"] == m["keyframes"]
    ids = m["keyframes"]
    views = {}
    refs = []
    for row in mapped:
        i = row["frame"]
        image = torch.tensor(np.array(rgb(m,i,(w,h))),device="cuda").permute(2,0,1).float()/255
        cache = RUN/"depth"/scene/f"depth_{i:04d}.npz"
        if not cache.exists():
            cache = CACHE/scene/cache.name
        assert sha(cache) == row["depth_sha"]
        with np.load(cache) as data:
            assert data["ids"].tolist() == row["omega_inputs"]
            depth = cv2.resize(data["depth"][-1],(w,h),interpolation=cv2.INTER_LINEAR)*row["scale"]
        depth = torch.as_tensor(depth,device="cuda")
        support = torch.isfinite(depth)&(depth>.025)&(depth<60)
        inv = torch.where(support,depth.clamp_min(.025).reciprocal(),0.)
        views[i] = View(str(i),np.array(row["pose"]),raster,w,h,image,invdepth=inv,invdepth_w=support.float())
        refs.append(i)
    assert refs == ids and not set(refs).intersection(m["eval_ids"])
    extent = max(camera_extent(list(views.values())),.01)
    torch.manual_seed(0)
    teacher = None if teacher_control == "real_only" else helpers.Difix(torch_dtype=torch.float16)
    rounds = []
    for round_id,fractions in enumerate(((.5,),(.25,.5,.75)),1):
        pseudo = []
        if teacher is not None:
            if round_id > 1:
                teacher.pipe.to("cuda")
            with torch.no_grad():
                anchors = dict(zip(ids,render_views(g,[views[i].cam for i in ids])))
                for a,b in zip(ids[:-1],ids[1:]):
                    neighbors = [(SimpleNamespace(**dict(vars(views[i]),K=geo)),anchors[i]) for i in (a,b)]
                    for t in fractions:
                        pose = helpers.interp_pose(views[a].c2w,views[b].c2w,t)
                        cam = gs.Cam(pose,raster,w,h)
                        (render,) = render_views(g,[cam])
                        fixed = helpers.restore(teacher,render,pose,geo,neighbors,t,True)
                        conf,_,_ = helpers.reproj_conf(fixed,render["depth"],render["alpha"],pose,geo,neighbors)
                        if teacher_control == "difix" and round_id == 1 and a == ids[(len(ids)-2)//2]:
                            preview = Image.new("RGB", (3*w,h))
                            for column, pixels in enumerate((render["rgb"], fixed, conf.expand(3,-1,-1))):
                                preview.paste(helpers.to_pil(pixels), (column*w,0))
                            preview.save(out/"teacher_example.png")
                            write(out/"teacher_example.json", dict(scene=scene,anchors=[a,b],fraction=t,
                                  training_size=[w,h],round=round_id,base_sha=receipt["map"]["sha256"]))
                        pseudo.append(View(f"synthetic_{a}_{b}_{t}",pose,raster,w,h,fixed.cpu(),conf=conf.cpu(),pseudo=True))
            del anchors
            teacher.pipe.to("cpu")
            torch.cuda.empty_cache()
        if teacher_control is not None:
            torch.manual_seed(round_id)
        train(g,list(views.values()) + pseudo,steps,extent,real_ratio=.5,seed=round_id,densify=False,
              depth_weight=.1,dropout=.2,exposure=False,pose_lr=0,log=print)
        rounds.append(dict(round=round_id,steps=steps,sparse=ids,pseudo=len(pseudo),fractions=fractions))
        if teacher_control is not None:
            snapshot = out / f"r{round_id}.ply"
            g.save_ply(str(snapshot))
            rounds[-1]["map"] = dict(path=str(snapshot), sha256=sha(snapshot))
        del pseudo
        print(scene,arm,"refit round",round_id,"complete",flush=True)
    locked_out = BENCH / scene / arm
    assert receipt["trace"] == sha(locked_out/"trace.jsonl") and receipt["map_history"] == sha(locked_out/"mapping.json")
    assert receipt["map"]["sha256"] == sha(receipt["map"]["path"])
    if teacher_control is None:
        result = out/"difix_r2.ply"
        g.save_ply(str(result))
        final_map = dict(path=str(result),sha256=sha(result))
    else:
        final_map = rounds[-1]["map"]
    write(out/"refit.json",dict(trace=receipt["trace"],mapping=receipt["map_history"],train_size=[w,h],
          K_raster=raster.tolist(),map=final_map,rounds=rounds,pose_steps=0,
          base_sha=receipt["map"]["sha256"],teacher_control=teacher_control,
          peak_reserved_mib=torch.cuda.max_memory_reserved()/1024**2))


def prefix_check(scene, arm, stop):
    _,_,out,receipt,full,_ = locked(scene,arm)
    _,_,_,prefix,past,_ = locked(scene,arm,stop)
    assert prefix["available_frames"] == stop+1 and len(past) == stop
    diffs = []
    for a,b in zip(full,past):
        assert a["frame"] == b["frame"] and a["last_keyframe"] == b["last_keyframe"]
        diffs.append(dict(frame=a["frame"],max_abs_c2w=float(np.abs(np.subtract(a["pose"],b["pose"])).max()),
                          same_revision=a["map_sha"] == b["map_sha"],same_method=a["method"]==b["method"]))
    maximum = max(row["max_abs_c2w"] for row in diffs)
    write(out/f"prefix_check_{stop}.json",dict(full=receipt["trace"],prefix=prefix["trace"],stop=stop,
           max_abs_c2w=maximum,per_frame=diffs,passed=maximum < 1e-3))
    assert maximum < 1e-3, maximum


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("bootstrap","track","score","refit","score-final","prefix-check"))
    p.add_argument("scene")
    p.add_argument("arm",nargs="?",choices=ARMS)
    p.add_argument("--stop",type=int)
    p.add_argument("--steps",type=int,default=3000)
    a = p.parse_args()
    if a.stage == "bootstrap":
        bootstrap(a.scene)
    elif a.stage == "track":
        track(a.scene,a.arm,a.stop)
    elif a.stage == "refit":
        refit(a.scene,a.arm,a.steps)
    elif a.stage == "prefix-check":
        prefix_check(a.scene,a.arm,a.stop)
    else:
        score(a.scene,a.arm,a.stage=="score-final")


if __name__ == "__main__":
    main()
