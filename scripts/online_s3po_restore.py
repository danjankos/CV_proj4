"""Reuse the existing frozen Difix and ArtiFixer teachers via CPU tensors."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import subprocess
import sys
import time

import torch


def atomic(path, value):
    temp = path.with_suffix(".tmp")
    torch.save(value, temp)
    temp.replace(path)


def wait_for(proc, target):
    deadline = time.monotonic() + 240
    while not target.exists():
        if proc.poll() is not None:
            raise RuntimeError(f"ArtiFixer child returned {proc.returncode}")
        if time.monotonic() > deadline:
            raise TimeoutError("ArtiFixer timeout")
        time.sleep(0.1)


class Arti:
    def __init__(self, root, scripts, config):
        self.root = root / "arti"
        self.log = (root / "arti.log").open("x")
        self.proc = subprocess.Popen(
            [json.loads(config.read_text())["python"], "-I", "-B",
             str(scripts / "teacher_artifixer.py"),
             "--config", str(config), "--serve", "--out", str(self.root)],
            stdin=subprocess.PIPE, stdout=self.log, stderr=subprocess.STDOUT, text=True,
        )
        wait_for(self.proc, self.root / "ready.json")

    def restore(self, n, data):
        from teacher_temporal_batch_policy import POLICY, window
        src = self.root / f"in_{n}.pt"
        dst = self.root / f"out_{n}.pt"
        data.update(reference_gap=data["reference_ids"], reference_selection="original_endpoints",
                    temporal_context=POLICY, context_from_current_GS=True,
                    benchmark_heldout_used=False, gt_camera_used=False, **window(1, [0.5]))
        # These flags describe teacher inputs, which contain only current-map
        # renders and input keyframes. Online tracker separately reads RGB.
        atomic(src, data)
        self.proc.stdin.write(json.dumps(dict(input=str(src), output=str(dst))) + "\n")
        self.proc.stdin.flush()
        wait_for(self.proc, dst)
        result = torch.load(dst, map_location="cpu", weights_only=True)
        dst.unlink()
        return result

    def residency(self, device):
        dst = self.root / "residency.json"
        self.proc.stdin.write(json.dumps(dict(residency=device, output=str(dst))) + "\n")
        self.proc.stdin.flush()
        wait_for(self.proc, dst)
        assert json.loads(dst.read_text())["residency"] == device
        dst.unlink()

    def close(self):
        self.proc.stdin.close()
        rc = self.proc.wait(timeout=30)
        self.log.close()
        if rc:
            raise RuntimeError(f"ArtiFixer returned {rc}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("arm", choices=["difix", "dense25"])
    parser.add_argument("teacher", type=Path)
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    scripts = args.teacher / "scripts"
    sys.path.insert(0, str(scripts))
    from part3_loop import Difix, reproj_conf, restore

    difix = Difix()
    arti = None
    (args.root / "ready.json").write_text("{}\n")
    try:
        for line in sys.stdin:
            request = json.loads(line)
            data = torch.load(request["src"], map_location="cpu", weights_only=True)
            ids = data["reference_ids"]
            assert ids[1] == ids[0] + 10 and all(i % 10 == 0 for i in ids)
            i = len(data["targets"]) // 2
            pose = data["c2ws"][i].numpy()
            matrix = data["K"].tolist()
            rgb = data["targets"][i].cuda()
            rr = dict(rgb=rgb, depth=data["midpoint_depth"].cuda(), alpha=data["opacity"][i].cuda())
            neighbors = []
            for j in range(2):
                ref = data["references"][j].cuda()
                neighbors.append((SimpleNamespace(K=matrix, c2w=data["reference_c2ws"][j].numpy(),
                                                   image=ref, H=ref.shape[1], W=ref.shape[2]),
                                  dict(depth=data["reference_depths"][j].cuda())))
            with torch.no_grad():
                torch.manual_seed(data["seed"])
                out = restore(difix, rr, pose, matrix, neighbors, 0.5, True)
            details = dict(difix_weight=1.0, aritifixer_weight=0.0)
            if args.arm == "dense25":
                difix.pipe.to("cpu")
                torch.cuda.empty_cache()
                if arti is None:
                    arti = Arti(args.root, scripts, args.config)
                else:
                    arti.residency("cuda")
                result = arti.restore(ids[1], data)
                arti.residency("cpu")
                receipt = result["receipt"]
                assert receipt["context_raw_frames"] == 25 and receipt["steps"] == 4
                assert receipt["raw_targets"] == 1
                out = 0.75 * out + 0.25 * result["image"][0].cuda()
                details = dict(difix_weight=0.75, aritifixer_weight=0.25,
                               context_frames=25, teacher_receipt=receipt)
            with torch.no_grad():
                weight, _, _ = reproj_conf(out, rr["depth"], rr["alpha"], pose, matrix, neighbors)
            assert torch.isfinite(out).all() and torch.isfinite(weight).all()
            atomic(Path(request["dst"]), dict(image=out.cpu(), weight=weight.cpu(),
                                              teacher=dict(reference_ids=ids, details=details)))
            if args.arm == "dense25":
                difix.pipe.to("cuda")
    finally:
        if arti is not None:
            arti.close()


if __name__ == "__main__":
    main()
