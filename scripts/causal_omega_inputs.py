"""Register calibrated inputs and cache independent Omega depth pairs for chronological mapping."""

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "outputs/bench/brpo_causal_20261125"
CACHE = RUN / "depth"


def read(path):
    return json.loads(Path(path).read_text())


def write(path, data):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def registered_map(scene, record):
    """Locate a sealed map in the scratch run or the restart-safe archive."""
    original = Path(record["path"])
    path = original if original.is_file() else RUN / "maps" / scene / original.name
    if sha(path) != record["sha256"]:
        raise ValueError(f"Wrong map for {scene}: {path}")
    return path


def prepare():
    import numpy as np
    import torch

    for row in read(ROOT / "results/brpo_approx_pose_20261118_r4.json")["rows"]:
        src = Path(row["run_scene"])
        dest = RUN / row["scene"]
        dest.mkdir(exist_ok=True)
        h = read(src / "heldout.json")
        design = read(src / "design.json")
        md = read(h["metadata"]["path"])
        original = design.get("reconstruction")
        if not original:
            a = read(src / "calibration_audit.json")
            original = dict(path=a["source"], sha256=a["source_sha256"])
        assert sha(original["path"]) == original["sha256"]
        assert sha(design["r0"]["path"]) == design["r0"]["sha256"]
        assert sha(design["priors"]["path"]) == design["priors"]["sha256"]
        K = np.asarray(read(original["path"])["K"])
        assert np.allclose(K, md["K"]) and np.allclose(K, row["eval_K"])
        state = torch.load(design["r0"]["path"], map_location="cpu", weights_only=True)
        ids = [r["id"] for r in design["inputs"]]
        with np.load(design["priors"]["path"]) as prior:
            n, ph, pw = prior["invdepth"].shape
            assert prior["weight"].shape == (n, ph, pw) and prior["ids"].tolist() == ids
        W, H = row["eval_size"]
        assert (W, H) == (md["width"], md["height"])
        train_K = K.copy()
        train_K[:2] *= [[pw / W], [ph / H]]
        assert np.allclose(state["K"], train_K) and state["contract"]["source"] == original["sha256"]
        assert state["contract"]["priors"] == design["priors"]["sha256"]
        assert ids[0] == 0 and sorted(ids + h["frames"]) == list(range(len(h["images"])))
        write(
            dest / "manifest.json",
            dict(
                scene=row["scene"],
                W=W,
                H=H,
                K=K.tolist(),
                images=h["images"],
                keyframes=ids,
                eval_ids=h["frames"],
                calibration=dict(
                    source_sha=original["sha256"],
                    train_size=[pw, ph],
                    train_K=train_K.tolist(),
                    original_size=[W, H],
                ),
            ),
        )
        write(
            dest / "native_spec.json",
            {k: design[k] for k in ("native_search", "native_hash", "scripts", "runtime", "anchor")},
        )
        write(
            dest / "teacher_spec.json",
            dict(
                adapter=design["adapter"],
                family=design["family"],
                teacher_scripts=str(Path(design["runtime"]) / "scripts"),
                arti_config=str(ROOT / "outputs/experiments/s3po_online_kitti07_20261117_r6/artifixer.json"),
            ),
        )


def depths(scene):
    import numpy as np
    from PIL import Image
    from part1_vggt import load_omega, omega_infer, OMEGA_WEIGHTS

    d = RUN / scene
    m = read(d / "manifest.json")
    dest = CACHE / scene
    dest.mkdir(parents=True, exist_ok=True)
    model = load_omega(offload=False)
    weight = sha(OMEGA_WEIGHTS)
    for j, frame in enumerate(m["keyframes"]):
        ids = m["keyframes"][max(0, j - 1) : j + 1]
        paths = [m["images"][i]["path"] for i in ids]
        assert all(sha(p) == m["images"][i]["sha256"] for p, i in zip(paths, ids))
        images = [Image.open(p).convert("RGB") for p in paths]
        assert all(im.size == (m["W"], m["H"]) for im in images)
        pred = omega_infer(images, model=model, offload=False)
        maps = []
        for dep, coords in zip(pred["depth"], pred["coords"].tolist()):
            x, y, right, bottom, _, _ = coords
            maps.append(np.ascontiguousarray(dep.squeeze()[y:bottom, x:right], dtype=np.float32))
        f = dest / f"depth_{frame:04d}.npz"
        np.savez_compressed(f, depth=np.stack(maps), ids=ids)
        write(
            dest / f"depth_{frame:04d}.json",
            dict(
                sha256=sha(f), frames=ids, omega_sha256=weight, images=[m["images"][i]["sha256"] for i in ids]
            ),
        )
        print(scene, ids, flush=True)


if __name__ == "__main__":
    pa = argparse.ArgumentParser()
    pa.add_argument("stage", choices=["prepare", "depth"])
    pa.add_argument("scene", nargs="?")
    a = pa.parse_args()
    if a.stage == "prepare":
        prepare()
    else:
        depths(a.scene)
