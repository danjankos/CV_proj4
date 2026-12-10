"""Build report tables and scientific plots from the released numerical records."""
from pathlib import Path
from statistics import mean
import json

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "docs/report/tables"
FIGURES = ROOT / "docs/report/figures"


def read(path):
    return json.loads((ROOT / "results" / path).read_text())


def table(name, labels, rows, fmt, footer=None):
    def line(vals):
        return " & ".join(str(v) for v in vals) + r" \\" + "\n"
    tail = ("\\midrule\n" + line(footer)) if footer is not None else ""
    (TABLES / (name + ".tex")).write_text(
        r"\begin{tabular}{" + fmt + "}\n" + "\\toprule\n" + line(labels)
        + "\\midrule\n" + "".join(map(line, rows)) + tail + "\\bottomrule\n\\end{tabular}\n")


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
    causal_vals = []
    total_causal_frames = 0
    for scene in causal_order:
        baseline = smooth["scene_results"][scene]["lightglue"]
        final = smooth["scene_results"][scene]["smooth_temporal"]
        lk = anchored["scene_results"][scene]["lk"]
        ba = anchored["scene_results"][scene]["anchored"]
        a, b, c = (r["final_metrics"] for r in (baseline, final, ba))
        total_causal_frames += final["frames"]
        vals = (lk["final_metrics"]["psnr"], a["psnr"], c["psnr"], b["psnr"],
                b["ssim"], b["lpips_vgg"], b["lpips_alex"])
        causal_vals.append(vals)
        rows.append((names[scene], final["frames"], f'{vals[0]:.2f}',
                     f'{vals[1]:.2f}', f'{vals[2]:.2f}', f'{vals[3]:.2f}', f'{vals[4]:.3f}',
                     f'{vals[5]:.3f}', f'{vals[6]:.3f}'))
    c_means = [mean(col) for col in zip(*causal_vals)]
    causal_footer = ("Mean", total_causal_frames, *(f"{v:.2f}" for v in c_means[:4]),
                     *(f"{v:.3f}" for v in c_means[4:]))
    table("causal", ("Scene", "Test", "PyrLK", "LightGlue", r"LG + BA", "Smooth + prev.",
                     "SSIM", "VGG", "Alex"), rows, "lrrrrrrrr", footer=causal_footer)
    rows = []
    for scene in causal_order:
        block = smooth["scene_results"][scene]
        baseline = block["lightglue"]
        current = block["smooth_temporal"]
        short, long = current["prefix"].values()
        rows.append((names[scene], baseline["methods"].get("velocity", 0), current["methods"].get("velocity", 0),
                     current["methods"].get("temporal_lightglue_pnp", 0),
                     f'{short["max_pose_element_diff"]:.2g}', f'{long["max_pose_element_diff"]:.2g}'))
    table("replay", ("Scene", "LG vel.", "Ours vel.", "Prev. PnP", "Short", "Long"), rows, "lrrrrr")
    pilot_data = read("course/dl3dv_same_start_difix.json")
    base = pilot_data["baseline"]["mean"]
    rows = []
    for branch, label in (("real_only", "Real only"), ("difix", "Bidirectional Difix"), ("three_state", "Image/video gate")):
        r1, r2 = pilot_data["results"][branch]
        m = r2["score"]["mean"]
        rows.append((label, f'{base["psnr"]:.2f}', f'{r1["psnr"]:.2f}', f'{r2["psnr"]:.2f}',
                     f'{m["ssim"]:.3f}', f'{m["lpips"]:.3f}'))
    table("teacher_pilot", ("Supervision", "$R_0$", "$R_1$", "$R_2$", "SSIM", "VGG"), rows, "lrrrrr")
    if (ROOT / "results/teacher_control/waymo_405841/scores.json").is_file():
        rows = []
        tc_vals = []
        total_tc_frames = 0
        for scene in scene_order:
            control = read(f"teacher_control/{scene}/scores.json")
            real, generated = (control["branches"][arm] for arm in ("real_only", "difix"))
            psnr = control["r0"]["metrics"]["psnr"]
            diff = generated[1]["metrics"]["psnr"] - real[1]["metrics"]["psnr"]
            perceptual = generated[1]["metrics"]["lpips_vgg"] - real[1]["metrics"]["lpips_vgg"]
            raw_scores = [row["metrics"]["psnr"] for row in (real[0], generated[0], real[1], generated[1])]
            total_tc_frames += len(control["test_ids"])
            tc_vals.append((psnr, *raw_scores, diff, perceptual))
            scores = [f"{v:.2f}" for v in raw_scores]
            rows.append((names[scene], len(control["test_ids"]), f"{psnr:.2f}", *scores,
                         f"{diff:+.2f}", f"{perceptual:+.3f}"))
        t_means = [mean(col) for col in zip(*tc_vals)]
        tc_footer = ("Mean", total_tc_frames, *(f"{v:.2f}" for v in t_means[:5]),
                     f"{t_means[5]:+.2f}", f"{t_means[6]:+.3f}")
        table("causal_teacher", ("Scene", "Test", "$R_0$", "Real $R_1$", "Difix $R_1$", "Real $R_2$", "Difix $R_2$",
                                 r"$\Delta$ PSNR", r"$\Delta$ VGG"), rows, "lrrrrrrrr", footer=tc_footer)


def figures():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch
    import numpy as np

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "savefig.bbox": "tight", "text.color": "#21364d"})
    colors = {"colmap": "#134c8a", "vggt": "#b4562a", "vggt_omega": "#39866d"}
    fig, axes = plt.subplots(1, 3, figsize=(7.05, 2.10), sharex=True)
    for axis, scene in zip(axes, scene_order):
        for record in [r for r in course["part1"] if r["scene"] == scene]:
            curve = record["curve"]
            axis.plot([v["iter"] / 1000 for v in curve], [v["psnr"] for v in curve], marker=".", lw=1.25,
                      color=colors[record["method"]], label=models[record["method"]])
        axis.set_title(names[scene], loc="left")
        axis.set_xlabel("Updates (thousands)")
        axis.grid(axis="y", alpha=.22)
    axes[0].set_ylabel("Test PSNR (dB)")
    handles, labels = axes[-1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.50, 1.12), ncol=3, frameon=False)
    fig.tight_layout(w_pad=1)
    fig.savefig(FIGURES / "dense_curves.pdf")
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(7.05, 2.05), sharey=True)
    for ax, s in zip(axes, causal_order):
        for arm, label, color in (("lightglue", "LightGlue", "#b4562a"),
                                  ("smooth_temporal", "Smooth + previous", "#134c8a")):
            row = smooth["scene_results"][s][arm]
            paths = list(row["prefix"].values())
            path = Path(paths[-1]["path"])
            path = ROOT / "results/causal" / s / arm / path.name
            pairs = json.loads(path.read_text())["per_frame"]
            ax.plot([r["frame"] for r in pairs], np.maximum([r["max_abs_c2w"] for r in pairs], 1e-9),
                    color=color, lw=1.15, label=label)
        ax.axhline(.001, color="#626d77", lw=.85, ls="--")
        ax.set_yscale("log")
        ax.set_title(names[s], loc="left")
        ax.set_xlabel("Frame index")
        ax.grid(axis="y", alpha=.22)
    axes[0].set_ylabel("Max. pose-element difference")
    fig.legend(*axes[-1].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.52, 1.12), ncol=2, frameon=False)
    fig.tight_layout(w_pad=1)
    fig.savefig(FIGURES / "prefix_replay.pdf")
    plt.close(fig)
    fig, axis = plt.subplots(figsize=(9.6, 1.70))
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.axis("off")
    cards = (("1. Localize", "Current RGB + frozen map\nLightGlue PnP + 24 steps"),
             ("2. Seal", "Save pose & map revision\nbefore any map update"),
             ("3. Update", "Admit sparse keyframes\nKeep held-out RGB out"),
             ("4. Refine", "Two Difix rounds after\nall poses are saved"))
    xs = (0.112, 0.371, 0.629, 0.888)
    w, h, y0 = 0.194, 0.64, 0.25
    for xc, (head, body) in zip(xs, cards):
        box = FancyBboxPatch((xc - w / 2, y0), w, h, boxstyle="round,pad=0.010,rounding_size=0.020",
                             facecolor="#f5f8fb", edgecolor="#bccdd9", linewidth=0.9)
        axis.add_patch(box)
        axis.text(xc, 0.74, head, fontsize=10.0, color="#17436e", ha="center", va="center", weight="bold")
        axis.text(xc, 0.45, body, fontsize=7.6, color="#21364d", ha="center", va="center", linespacing=1.38)
    for xl, xr in zip(xs[:-1], xs[1:]):
        axis.annotate("", xy=(xr - w / 2 - 0.016, y0 + h / 2), xytext=(xl + w / 2 + 0.016, y0 + h / 2),
                      arrowprops=dict(arrowstyle="-|>", color="#507b92", lw=1.2, mutation_scale=11))
    axis.text(0.5, 0.075, "Evaluation renders the final map from the unchanged sealed test poses (zero scoring pose steps).",
              ha="center", va="center", fontsize=8.6, color="#17436e")
    fig.savefig(FIGURES / "causal_pipeline.pdf")
    plt.close(fig)


if __name__ == "__main__":
    tables()
    figures()
