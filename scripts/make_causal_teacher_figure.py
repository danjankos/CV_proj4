"""Render fixed same-start teacher examples from the verified checkpoint receipts."""
import json

import numpy as np
import torch

from causal_anchored_bench import locked, runtime, size_calibration
from causal_omega_inputs import read, sha
from make_course_comparison_figures import ROOT, draw_panel


EXAMPLES = (("waymo_405841", "Waymo-405841", (95,)),
            ("dl3dv_2", "DL3DV-2", (195, 225)),
            ("re10k_1", "RE10K-1", (135,)))


def main():
    from PIL import Image

    panels = []
    proofs = []
    gs = None
    for scene, label, indices in EXAMPLES:
        root, manifest, tracked, receipt, trace, _ = locked(scene, "smooth_temporal")
        output = tracked.with_name("smooth_temporal_teacher")
        scored = read(output / "scores.json")
        runtime_dir = output / "score_runtime"
        if gs is None:
            figure_runtime = output / "figure_runtime"
            figure_runtime.mkdir(exist_ok=True)
            gs = runtime(root, figure_runtime)
        native = read(runtime_dir / "runtime.json")["native"]
        assert sha(native["path"]) == receipt["native"]["sha256"] == scored["native_sha"]
        assert scored["trace"] == receipt["trace"] and scored["scoring_tto_steps"] == 0
        width, height = manifest["W"], manifest["H"]
        _, k = size_calibration(manifest, width, height)
        pose = {row["frame"]:np.asarray(row["pose"]) for row in trace if row["frame"] in indices}
        records = {"r0": receipt["map"]}
        expected = {"r0": scored["r0"]}
        for branch in ("real_only", "difix"):
            records[branch] = read(output / branch / "refit.json")["map"]
            expected[branch] = scored["branches"][branch][-1]
        for frame in indices:
            inputs = manifest["images"][frame]
            assert sha(inputs["path"]) == inputs["sha256"]
            with Image.open(inputs["path"]) as image:
                reference = image.convert("RGB")
            assert reference.size == (width, height)
            gt = torch.tensor(np.array(reference), device="cuda").permute(2,0,1).float() / 255
            cam = gs.Cam(pose[frame], k, width, height)
            row = [(reference, None)]
            noted = {}
            for name, map_info in records.items():
                assert sha(map_info["path"]) == map_info["sha256"] == expected[name]["map_sha"]
                g = gs.load_gaussians(map_info["path"])
                with torch.no_grad():
                    rendered = gs.render(cam, g, gs.PIPE, torch.zeros(3,device="cuda"))["render"].clamp(0,1)
                    measured = float(gs.psnr(rendered[None],gt[None]).mean())
                known = next(item["psnr"] for item in expected[name]["per_frame"] if item["frame"] == frame)
                assert abs(measured-known) < 1e-4, (scene, frame, name, measured, known)
                display = Image.fromarray((rendered.permute(1,2,0).cpu().numpy()*255).astype(np.uint8))
                row.append((display, known))
                noted[name] = dict(psnr=known, map_sha=map_info["sha256"])
            panels.append((label, frame, row))
            proofs.append(dict(scene=scene,frame=frame,trace=scored["trace"],eval_size=[width,height],panels=noted))
    draw_panel(ROOT / "docs/report/figures/causal_teacher_comparison.jpg",
               ("Reference", "Round 0", "Real only, round 2", "Difix, round 2"), panels, "DejaVuSans.ttf")
    (ROOT / "results/teacher_control/report_panels.json").write_text(json.dumps(proofs, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
