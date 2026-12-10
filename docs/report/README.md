# CVPR-style course report

[Download the compiled PDF](main.pdf). The report uses the official [CVPR 2026 LaTeX author kit](https://github.com/cvpr-org/author-kit) in letter-size two-column format. It is a course report.

From the repository root:

```bash
python scripts/make_report_assets.py
latexmk -cd -pdf -halt-on-error -interaction=nonstopmode docs/report/main.tex
```

The asset script rebuilds the tabular files and numerical plots from `results/`. The qualitative panels use small extracts of the registered sealed-camera renders and the corresponding reference views. The full Gaussian checkpoints and source RGB frames are obtained separately for a fresh reproduction.

To rebuild the Part 1 and Part 2 comparison panels from the prepared course images and archived render directories, run `python scripts/make_course_comparison_figures.py --archive /path/to/course/run`. The exact frame IDs, source pixel hashes and labels are in [report_panels.json](../../results/course/report_panels.json).

To recreate the matched real-only and Difix figure after completing the same-start control on the three course scenes, run `python scripts/make_causal_teacher_figure.py`. It checks each source checkpoint and verifies the full-image PSNR before display cropping. The RE10K pseudo-view sample is saved during the first Difix round.
