"""Train + evaluate official 3DGS on a COLMAP-format directory.

<method_dir>/ must contain images/ and sparse/0/. This script writes the
held-out test list to sparse/0/test.txt (read by our 3DGS patch), trains with
periodic test evaluation (convergence curve), renders the test set and runs
the official metrics. Results go to <method_dir>/gs/ and <method_dir>/gs_result.json.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time

from common import ROOT, load_scene, write_json

GS = os.path.join(ROOT, "third_party", "gaussian-splatting")
TEST_ITERS = [500, 1000, 2000, 3000, 5000, 7000, 10000, 15000, 20000, 25000, 30000]


def run(cmd, log):
    with open(log, "w") as f:
        t = time.time()
        p = subprocess.run(cmd, cwd=GS, stdout=f, stderr=subprocess.STDOUT)
        dt = time.time() - t
    if p.returncode != 0:
        raise SystemExit(f"failed ({p.returncode}): {' '.join(cmd)}; see {log}")
    return dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("method_dir")
    ap.add_argument("--scene", required=True)
    ap.add_argument("--resolution", type=int, default=None, help="3DGS -r; default 2 for Waymo, 1 otherwise")
    ap.add_argument("--iterations", type=int, default=30000)
    ap.add_argument("--skip_train", action="store_true", help="reuse a finished training run; only render + metrics")
    ap.add_argument("--tag", default="gs", help="output name: <method_dir>/<tag>/ and <tag>_{result,train_time}.json, <tag>_*.log "
                    "(11-05: gs_zn = the re-run with the patched near cull, PYTHONPATH)")
    ap.add_argument("--extra", nargs=argparse.REMAINDER, default=[])
    args = ap.parse_args()

    meta = load_scene(args.scene)
    mdir = os.path.abspath(args.method_dir)
    test_names = [meta["names"][i] for i in meta["splits"]["test"]]
    with open(os.path.join(mdir, "sparse", "0", "test.txt"), "w") as f:
        f.write("\n".join(test_names) + "\n")
    res = args.resolution or (2 if args.scene.startswith("waymo") else 1)
    out = os.path.join(mdir, args.tag)
    iters = [i for i in TEST_ITERS if i <= args.iterations]

    py = sys.executable
    time_file = os.path.join(mdir, f"{args.tag}_train_time.json")
    if args.skip_train:
        with open(time_file) as f:
            t_train = json.load(f)["train_time_s"]
    else:
        t_train = run([py, "train.py", "-s", mdir, "-m", out, "--eval", "-r", str(res), "--disable_viewer",
                       "--iterations", str(args.iterations), "--test_iterations", *map(str, iters),
                       "--save_iterations", str(args.iterations), *args.extra],
                      os.path.join(mdir, f"{args.tag}_train.log"))
        write_json(time_file, dict(train_time_s=t_train))
    run([py, "render.py", "-m", out, "--skip_train", "--iteration", str(args.iterations)],
        os.path.join(mdir, f"{args.tag}_render.log"))
    run([py, "metrics.py", "-m", out], os.path.join(mdir, f"{args.tag}_metrics.log"))

    curve = []
    with open(os.path.join(mdir, f"{args.tag}_train.log")) as f:
        for m in re.finditer(r"\[ITER (\d+)\] Evaluating (test|train): L1 ([\d.e-]+) PSNR ([\d.e-]+)", f.read()):
            curve.append(dict(iter=int(m.group(1)), split=m.group(2), l1=float(m.group(3)), psnr=float(m.group(4))))
    with open(os.path.join(out, "results.json")) as f:
        metrics = json.load(f)[f"ours_{args.iterations}"]
    result = dict(scene=args.scene, method_dir=os.path.relpath(mdir, ROOT), resolution=res,
                  iterations=args.iterations, n_test=len(test_names), train_time_s=t_train,
                  metrics=metrics, curve=curve, pythonpath=os.environ.get("PYTHONPATH"))
    write_json(os.path.join(mdir, f"{args.tag}_result.json"), result)
    print(json.dumps({k: result[k] for k in ("scene", "method_dir", "train_time_s", "metrics")}))


if __name__ == "__main__":
    main()
