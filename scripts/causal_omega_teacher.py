"""Causal midpoint supervision, using only two already admitted mapping keyframes."""

from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from causal_omega_inputs import sha
from online_s3po_restore import Arti
from teacher_modules import ArtifactAdapter


class MidpointTeacher:
    def __init__(self, arm, spec, dest, difix_dtype=None):
        from part3_loop import Difix

        self.arm, self.spec, self.dest = arm, spec, dest
        self.difix = Difix(torch_dtype=difix_dtype)
        self.arti = None
        if arm == "brpo":
            rec = spec["adapter"]
            assert sha(rec["path"]) == rec["sha256"]
            ck = torch.load(rec["path"], weights_only=True, map_location="cpu")
            assert ck["exclude_family"] == spec["family"] and ck["kind"] == "stage12"
            self.adapter = ArtifactAdapter().cuda().eval().requires_grad_(False)
            self.adapter.load_state_dict(ck["state_dict"])

    @torch.no_grad()
    def target(self, g, a, b, ids, scene):
        from gs_trainer import render_views
        from gs_eval import Cam
        from part3_loop import interp_pose, reproj_conf, restore

        K, W, H = a.K, a.W, a.H
        neighbors = list(zip([a, b], render_views(g, [a.cam, b.cam])))
        p = interp_pose(a.c2w, b.c2w, 0.5)
        cam = Cam(p, K, W, H)
        (mid,) = render_views(g, [cam])
        conditioned = mid.copy()
        if self.arm == "brpo":
            small = [
                F.interpolate(x[None], (256, 256), mode="bilinear", align_corners=False)
                for x in (mid["rgb"], a.image, b.image)
            ]
            delta = F.interpolate(
                self.adapter(*small) - small[0], (H, W), mode="bilinear", align_corners=False
            )[0]
            conditioned["rgb"] = (mid["rgb"] + delta).clamp(0, 1)
        corrected = restore(self.difix, conditioned, p, K, neighbors, 0.5, True)
        receipt = dict(references=ids)
        if self.arm == "dense25":
            poses = [interp_pose(a.c2w, b.c2w, float(t)) for t in np.linspace(0, 1, 25)]
            views = render_views(g, [Cam(q, K, W, H) for q in poses])
            payload = dict(
                targets=torch.stack([v["rgb"].cpu() for v in views]),
                opacity=torch.stack([v["alpha"].cpu() for v in views]),
                c2ws=torch.tensor(np.stack(poses)).float(),
                references=torch.stack([a.image.cpu(), b.image.cpu()]),
                reference_c2ws=torch.tensor(np.stack([a.c2w, b.c2w])).float(),
                K=torch.tensor(K).float(),
                midpoint_depth=mid["depth"].cpu(),
                reference_depths=torch.stack([v["depth"].cpu() for _, v in neighbors]),
                reference_ids=ids,
                camera_scale=1.0,
                scene=scene,
                seed=ids[1],
            )
            del views
            self.difix.pipe.to("cpu")
            torch.cuda.empty_cache()
            if self.arti is None:
                self.arti = Arti(
                    self.dest, Path(self.spec["teacher_scripts"]), Path(self.spec["arti_config"])
                )
            else:
                self.arti.residency("cuda")
            answer = self.arti.restore(ids[1], payload)
            self.arti.residency("cpu")
            self.difix.pipe.to("cuda")
            assert answer["receipt"]["context_raw_frames"] == 25 and answer["receipt"]["steps"] == 4
            corrected = 0.75 * corrected + 0.25 * answer["image"][0].cuda()
            conf, _, _ = reproj_conf(corrected, mid["depth"], mid["alpha"], p, K, neighbors)
            receipt["context_frames"] = 25
        else:
            _, _, _, cols, ok = reproj_conf(
                corrected, mid["depth"], mid["alpha"], p, K, neighbors, colours=True
            )
            conf = sum((v & ((corrected - c).abs().mean(0) < 0.1)).float() for c, v in zip(cols, ok)) * 0.5
        assert torch.isfinite(corrected).all() and torch.isfinite(conf).all()
        receipt["mean_weight"] = float(conf.mean())
        return cam, corrected, conf, receipt

    def close(self):
        if self.arti is not None:
            self.arti.close()
