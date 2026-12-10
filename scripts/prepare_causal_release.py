"""Register a locally prepared dataset and rasterizer for a fresh causal run."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from causal_omega_inputs import ROOT, RUN, read, sha, write


def register(scene, native_search, exact_rgb):
    protocol = read(ROOT / "results" / "protocols" / f"{scene}.json")
    source = ROOT / "data" / "scenes" / scene
    meta = read(source / "scene.json")
    assert [meta["width"], meta["height"]] == [protocol["W"], protocol["H"]]
    assert np.allclose(meta["K"], protocol["K"], rtol=0, atol=1e-7)
    keyframes = [i for i in meta["splits"]["sparse_train"] if i < len(protocol["images"])]
    assert keyframes == protocol["keyframes"]
    rays = []
    for row in protocol["images"]:
        index = row["id"]
        name = meta["frames"][index]["file"]
        assert row["file"] == name
        image = source / "images" / name
        with Image.open(image) as f:
            assert list(f.size) == [protocol["W"], protocol["H"]]
        checksum = sha(image)
        rays.append(checksum == row["sha256"])
        row.update(path=str(image), sha256=checksum)
    if exact_rgb and not all(rays):
        raise ValueError("Prepared RGB bytes differ from the archived inputs.")
    native_search = native_search.resolve()
    binaries = sorted((native_search / "diff_gaussian_rasterization").glob("_C*.so"))
    if len(binaries) != 1:
        raise ValueError("Point --native-search to the import root of one built rasterizer extension.")
    dest = RUN / scene
    dest.mkdir(parents=True)
    write(dest/"manifest.json", protocol)
    write(dest/"native_spec.json", dict(public_run=True,native_search=str(native_search),
                                        native_hash=sha(binaries[0])))
    write(dest/"data_registration.json", dict(reference_rgb_byte_match=all(rays),
                                              matching_images=sum(rays), frames=len(rays)))
    print(scene, sum(rays), "/", len(rays), "images have the archived bytes")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scene", choices=("waymo_405841", "dl3dv_2", "kitti_07_cam2", "re10k_1"))
    p.add_argument("--native-search", type=Path, required=True)
    p.add_argument("--verify-reference-rgb", action="store_true")
    args = p.parse_args()
    register(args.scene,args.native_search,args.verify_reference_rgb)
