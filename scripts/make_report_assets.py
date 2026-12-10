"""Build report tables and scientific plots from the released numerical records."""
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "docs/report/tables"
FIGURES = ROOT / "docs/report/figures"


def read(path):
    return json.loads((ROOT / "results" / path).read_text())


def table(name, labels, rows, fmt):
    def line(vals):
        return " & ".join(str(v) for v in vals) + r" \\" + "\n"
    (TABLES / (name + ".tex")).write_text(
        r"\begin{tabular}{" + fmt + "}\n" + "\\toprule\n" + line(labels)
        + "\\midrule\n" + "".join(map(line, rows)) + "\\bottomrule\n\\end{tabular}\n")


names = {"waymo_405841": "Waymo-405841", "dl3dv_2": "DL3DV-2", "re10k_1": "RE10K-1",
         "kitti_07_cam2": "KITTI 07"}
scene_order = ("waymo_405841", "dl3dv_2", "re10k_1")
causal_order = ("waymo_405841", "dl3dv_2", "kitti_07_cam2")
models = {"colmap": "COLMAP", "vggt": "VGGT", "vggt_omega": r"VGGT-$\Omega$"}
course = read("course/course_parts.json")
smooth = read("causal_smooth_pnp.json")
anchored = read("causal_anchored_pose.json")
pilot = read("course_pose_aa_pilot.json")


def tables():
    rows = []
    for scene in scene_order:
        for row in [r for r in course["part1"] if r["scene"] == scene]:
            rows.append((names[scene], models[row["method"]], f'{row["PSNR"]:.2f}',
                         f'{row["SSIM"]:.3f}', f'{row["LPIPS"]:.3f}', f'{row["ATE"]:.4g}',
                         f'{row["init_seconds"]:.1f}', f'{row["train_seconds"]:.1f}'))
    table("dense", ("Scene", "Initializer", "PSNR", "SSIM", "LPIPS", "ATE", "Init. (s)", "3DGS (s)"), rows, "llrrrrrr")
    rows = []
    for scene in scene_order:
        for row in [r for r in course["part2"] if r["scene"] == scene]:
            m = row["metrics"]
            rows.append((names[scene], row["method"].split("_")[-1].capitalize(), row["input_poses"],
                         f'{row["pose"]["ate_rmse"]:.4g}', f'{row["wall_seconds"]:.1f}',
                         f'{m["psnr_noTTO"]:.2f}', f'{m["psnr"]:.2f}', f'{m["ssim"]:.3f}', f'{m["lpips"]:.3f}'))
    table("s3po", ("Scene", "Input", "Views", "ATE", "Wall (s)", "PSNR 0", "PSNR 300",
                   "SSIM 300", "LPIPS 300"), rows, "llrrrrrrr")
    rows = []
    for scene in causal_order:
        baseline = smooth["scene_results"][scene]["lightglue"]
        final = smooth["scene_results"][scene]["smooth_temporal"]
        lk = anchored["scene_results"][scene]["lk"]
        ba = anchored["scene_results"][scene]["anchored"]
        a, b, c = (r["final_metrics"] for r in (baseline, final, ba))
        rows.append((names[scene], final["frames"], f'{lk["final_metrics"]["psnr"]:.2f}',
                     f'{a["psnr"]:.2f}', f'{c["psnr"]:.2f}', f'{b["psnr"]:.2f}', f'{b["ssim"]:.3f}',
                     f'{b["lpips_vgg"]:.3f}', f'{b["lpips_alex"]:.3f}'))
    table("causal", ("Scene", "Test", "PyrLK", "LightGlue", r"LG + BA", "Smooth + prev.",
                     "SSIM", "VGG", "Alex"), rows, "lrrrrrrrr")
    rows = []
    for scene in causal_order:
        block = smooth["scene_results"][scene]
        baseline = block["lightglue"]
        current = block["smooth_temporal"]
        short, long = current["prefix"].values()
        rows.append((names[scene], baseline["methods"].get("velocity",0), current["methods"].get("velocity",0),
                     current["methods"].get("temporal_lightglue_pnp",0),
                     f'{short["max_pose_element_diff"]:.2g}', f'{long["max_pose_element_diff"]:.2g}'))
    table("replay", ("Scene", "LG vel.", "Ours vel.", "Prev. PnP", "Short", "Long"), rows, "lrrrrr")
    pilot = read("course/dl3dv_same_start_difix.json")
    base = pilot["baseline"]["mean"]
    rows = []
    for branch, label in (("real_only", "Real only"), ("difix", "Bidirectional Difix"), ("three_state", "Image/video gate")):
        r1, r2 = pilot["results"][branch]
        m = r2["score"]["mean"]
        rows.append((label, f'{base["psnr"]:.2f}', f'{r1["psnr"]:.2f}', f'{r2["psnr"]:.2f}',
                     f'{m["ssim"]:.3f}', f'{m["lpips"]:.3f}'))
    table("teacher_pilot", ("Supervision", "$R_0$", "$R_1$", "$R_2$", "SSIM", "VGG"), rows, "lrrrrr")
    if (ROOT / "results/teacher_control/waymo_405841/scores.json").is_file():
        rows = []
        for scene in scene_order:
            control = read(f"teacher_control/{scene}/scores.json")
            real, generated = (control["branches"][arm] for arm in ("real_only", "difix"))
            psnr = control["r0"]["metrics"]["psnr"]
            diff = generated[1]["metrics"]["psnr"]-real[1]["metrics"]["psnr"]
            perceptual = generated[1]["metrics"]["lpips_vgg"]-real[1]["metrics"]["lpips_vgg"]
            scores = [f'{row["metrics"]["psnr"]:.2f}' for row in (real[0], generated[0], real[1], generated[1])]
            rows.append((names[scene], len(control["test_ids"]), f'{psnr:.2f}', *scores, f'{diff:+.2f}', f'{perceptual:+.3f}'))
        table("causal_teacher", ("Scene", "Test", "$R_0$", "Real $R_1$", "Difix $R_1$", "Real $R_2$", "Difix $R_2$",
                                 r"$\Delta$ PSNR", r"$\Delta$ VGG"), rows, "lrrrrrrrr")


def figures():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "savefig.bbox": "tight", "text.color": "#21364d"})
    colors = {"colmap":"#134c8a", "vggt":"#b4562a", "vggt_omega":"#39866d"}
    fig,axes = plt.subplots(1,3,figsize=(7.05,2.10),sharex=True)
    for axis,scene in zip(axes,scene_order):
        for record in [r for r in course["part1"] if r["scene"] == scene]:
            curve=record["curve"]
            axis.plot([v["iter"]/1000 for v in curve],[v["psnr"] for v in curve],marker=".",lw=1.25,
                      color=colors[record["method"]],label=models[record["method"]])
        axis.set_title(names[scene],loc="left")
        axis.set_xlabel("Updates (thousands)")
        axis.grid(axis="y",alpha=.22)
    axes[0].set_ylabel("Test PSNR (dB)")
    handles,labels=axes[-1].get_legend_handles_labels()
    fig.legend(handles,labels,loc="upper center",bbox_to_anchor=(.50,1.12),ncol=3,frameon=False)
    fig.tight_layout(w_pad=1)
    fig.savefig(FIGURES/"dense_curves.pdf")
    plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(7.05,2.05),sharey=True)
    for ax,s in zip(axes,causal_order):
        for arm,label,color in (("lightglue","LightGlue","#b4562a"),
                                ("smooth_temporal","Smooth + previous","#134c8a")):
            row=smooth["scene_results"][s][arm]
            paths=list(row["prefix"].values())
            path=Path(paths[-1]["path"])
            path=ROOT/"results/causal"/s/arm/path.name
            pairs=json.loads(path.read_text())["per_frame"]
            ax.plot([r["frame"] for r in pairs],np.maximum([r["max_abs_c2w"] for r in pairs],1e-9),
                    color=color,lw=1.15,label=label)
        ax.axhline(.001,color="#626d77",lw=.85,ls="--")
        ax.set_yscale("log")
        ax.set_title(names[s],loc="left")
        ax.set_xlabel("Frame index")
        ax.grid(axis="y",alpha=.22)
    axes[0].set_ylabel("Max. pose-element difference")
    fig.legend(*axes[-1].get_legend_handles_labels(),loc="upper center",bbox_to_anchor=(.52,1.12),ncol=2,frameon=False)
    fig.tight_layout(w_pad=1)
    fig.savefig(FIGURES/"prefix_replay.pdf")
    plt.close(fig)
    fig,axis=plt.subplots(figsize=(7.2,1.54))
    axis.set_xlim(0,1)
    axis.set_ylim(0,1)
    axis.axis('off')
    cards=(("1. Localize", "Current RGB + frozen map\nLightGlue / PnP / 24 steps"),
           ("2. Seal", "Save pose and map revision\nbefore any mapping"),
           ("3. Update", "Admit sparse keyframes\nKeep held-out RGB out"),
           ("4. Refine", "Two Difix rounds after\nall poses are saved"))
    xs=[.12,.37,.62,.87]
    for x,(head,body) in zip(xs,cards):
        axis.text(x,.69,head,fontsize=11,color='#17436e',ha='center',weight='bold')
        axis.text(x,.36,body,fontsize=8.8,color='#21364d',ha='center',va='center',linespacing=1.4)
    for x in (.245,.495,.745):
        axis.annotate('',xy=(x+.032,.51),xytext=(x-.029,.51),
                      arrowprops=dict(arrowstyle='-|>',color='#507b92',lw=1.1))
    axis.text(.5,.075,"Evaluation renders the final map from the sealed test poses.",ha='center',
              fontsize=9.0,color='#17436e')
    fig.savefig(FIGURES/"causal_pipeline.pdf")
    plt.close(fig)


if __name__ == "__main__":
    tables()
    figures()
