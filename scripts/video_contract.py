import hashlib
import json
from pathlib import Path
import re
import zipfile

import numpy as np
from PIL import Image


PROVENANCE = "sparse_train_estimated_poses"


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def target_fractions(round_number):
    if round_number not in (1, 2):
        raise ValueError("The pilot supports only rounds 1 and 2")
    return [k / 2 ** round_number for k in range(1, 2 ** round_number)]


def clip_times(round_number):
    times = [0.0, *target_fractions(round_number), 1.0]
    while len(times) < 16:
        i = max(range(len(times) - 1), key=lambda k: (times[k + 1] - times[k], -times[k]))
        times.insert(i + 1, (times[i] + times[i + 1]) / 2)
    return times, [times.index(t) for t in target_fractions(round_number)]


def clip_seed(seed, scene, round_number, a, b):
    key = json.dumps([seed, scene, round_number, a, b], separators=(",", ":")).encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:4], "big")


def content_box(original_size, model_size):
    w, h = original_size
    mw, mh = model_size
    if any(type(v) is not int or v <= 0 for v in (w, h, mw, mh)):
        raise ValueError("Image dimensions must be positive integers")
    scale = min(mw / w, mh / h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    return [(mw - nw) // 2, (mh - nh) // 2, nw, nh]


def resize_channels(image, size, nearest=False):
    image = np.asarray(image, dtype=np.float32)
    if image.ndim != 3 or not np.isfinite(image).all():
        raise ValueError("Expected a finite CHW image")
    mode = Image.Resampling.NEAREST if nearest else Image.Resampling.BILINEAR
    return np.stack([np.asarray(Image.fromarray(c).resize(tuple(size), mode)) for c in image])


def letterbox(image, model_size, nearest=False):
    image = np.asarray(image, dtype=np.float32)
    box = content_box([image.shape[2], image.shape[1]], model_size)
    x, y, w, h = box
    result = np.zeros((image.shape[0], model_size[1], model_size[0]), dtype=np.float32)
    result[:, y:y + h, x:x + w] = resize_channels(image, [w, h], nearest)
    return result, box


def unletterbox(image, box, original_size):
    x, y, w, h = box
    if content_box(original_size, [image.shape[2], image.shape[1]]) != list(box):
        raise ValueError("Spatial transform does not match original image dimensions")
    return resize_channels(image[:, y:y + h, x:x + w], original_size)


def letterbox_intrinsics(K, original_size, model_size):
    x, y, w, h = content_box(original_size, model_size)
    sx, sy = w / original_size[0], h / original_size[1]
    transform = np.array([[sx, 0, x + (sx - 1) / 2], [0, sy, y + (sy - 1) / 2], [0, 0, 1]])
    return transform @ np.asarray(K)


def normalized_inverse_depth(depth, alpha, box):
    depth, alpha = np.asarray(depth), np.asarray(alpha)
    if depth.shape != alpha.shape or depth.ndim != 4 or depth.shape[1] != 1:
        raise ValueError("Depth and alpha must have matching T1HW shapes")
    if not np.isfinite(depth).all() or not np.isfinite(alpha).all() or (depth < 0).any():
        raise ValueError("Invalid depth or alpha")
    x, y, w, h = box
    if min(x, y) < 0 or min(w, h) <= 0 or x + w > depth.shape[3] or y + h > depth.shape[2]:
        raise ValueError("Content box outside depth image")
    valid = (depth > 0) & (alpha > 0.5)
    content = np.zeros(depth.shape[-2:], dtype=bool)
    content[y:y + h, x:x + w] = True
    valid &= content[None, None]
    if not valid.any():
        raise ValueError("Clip has no covered positive depth")
    inv = 1.0 / depth[valid].astype(np.float64)
    lo, hi = inv.min(), inv.max()
    result = np.full(depth.shape, -1.0, dtype=np.float32)
    # Constant depth carries no relative scale; use the normalization midpoint.
    result[valid] = 0.0 if hi == lo else (2 * (inv - lo) / (hi - lo) - 1).astype(np.float32)
    return result


def validate_manifest(path):
    path = Path(path)
    if path.stat().st_size > 1024 * 1024:
        raise ValueError("Manifest exceeds the pilot size limit")
    manifest = json.loads(path.read_text())
    expected = {"schema", "scene", "arm", "round", "seed", "state_hash", "config_hash",
                "model_size", "sparse_train_ids", "provenance", "clips"}
    if set(manifest) != expected or manifest["schema"] != "routeB.clip.v1":
        raise ValueError("Unexpected manifest schema or fields")
    if manifest["provenance"] != PROVENANCE or manifest["arm"] not in ("A", "B", "C"):
        raise ValueError("Invalid arm or training provenance")
    for name in ("state_hash", "config_hash"):
        if not isinstance(manifest[name], str) or not re.fullmatch(r"[a-f0-9]{64}", manifest[name]):
            raise ValueError(f"Invalid {name}")
    if type(manifest["seed"]) is not int or not 0 <= manifest["seed"] < 2 ** 32:
        raise ValueError("Invalid seed")
    ids = manifest["sparse_train_ids"]
    if not isinstance(ids, list) or any(type(v) is not int or v < 0 for v in ids) or ids != sorted(set(ids)) or len(ids) < 2:
        raise ValueError("Invalid sparse training IDs")
    if manifest["model_size"] not in ([960, 512], [512, 320]):
        raise ValueError("Unregistered model resolution")
    times, targets = clip_times(manifest["round"])
    seen = set()
    clips = manifest["clips"]
    if not isinstance(clips, list) or not 1 <= len(clips) <= len(ids) - 1:
        raise ValueError("Invalid number of clips")
    pairs = set(zip(ids[:-1], ids[1:]))
    for clip in clips:
        if set(clip) != {"path", "sha256", "a", "b", "t", "targets", "reference_ids"}:
            raise ValueError("Unexpected clip fields")
        pair = (clip["a"], clip["b"])
        if pair not in pairs or pair in seen or clip["reference_ids"] != [clip["a"]]:
            raise ValueError("Non-training, duplicate gap or incorrect reference")
        seen.add(pair)
        if clip["t"] != times or clip["targets"] != targets:
            raise ValueError("Unordered context or incorrect target mapping")
        p = Path(clip["path"])
        if not p.is_absolute() or p.suffix != ".npz" or not re.fullmatch(r"[a-f0-9]{64}", clip["sha256"]):
            raise ValueError("Invalid clip file identity")
        if sha256(p) != clip["sha256"]:
            raise ValueError("Clip checksum mismatch")
    return manifest


def load_clip(clip, model_size):
    path = Path(clip["path"])
    if sha256(path) != clip["sha256"]:
        raise ValueError("Clip changed after manifest validation")
    with zipfile.ZipFile(path) as archive:
        if sum(v.file_size for v in archive.infolist()) > 200 * 1024 ** 2:
            raise ValueError("Clip exceeds the uncompressed size limit")
    with np.load(path, allow_pickle=False) as data:
        if set(data.files) != {"rgb", "depth", "alpha", "ref_rgb", "content_box", "original_size"}:
            raise ValueError("Unexpected clip arrays")
        result = {k: data[k] for k in data.files}
    w, h = model_size
    shapes = {"rgb": (16, 3, h, w), "depth": (16, 1, h, w),
              "alpha": (16, 1, h, w), "ref_rgb": (1, 3, h, w)}
    for key, shape in shapes.items():
        a = result[key]
        if a.dtype != np.float32 or a.shape != shape or not np.isfinite(a).all():
            raise ValueError(f"Invalid {key} dtype, shape or finite values")
        if (a < 0).any() or (key != "depth" and (a > 1).any()):
            raise ValueError(f"Invalid {key} range")
    for key, size in (("content_box", 4), ("original_size", 2)):
        a = result[key]
        if a.shape != (size,) or not np.issubdtype(a.dtype, np.integer):
            raise ValueError(f"Invalid {key}")
    box = result["content_box"].tolist()
    if box != content_box(result["original_size"].tolist(), model_size):
        raise ValueError("Inconsistent spatial transform")
    normalized_inverse_depth(result["depth"], result["alpha"], box)
    return result
