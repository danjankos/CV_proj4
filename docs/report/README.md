# CVPR-style course report

[Download the compiled PDF](main.pdf). The report uses the official [CVPR 2026 LaTeX author kit](https://github.com/cvpr-org/author-kit) in letter-size two-column format. It is a course report.

From the repository root:

```bash
python scripts/make_report_assets.py
latexmk -cd -pdf -halt-on-error -interaction=nonstopmode docs/report/main.tex
```

The asset script rebuilds the tabular files and numerical plots from `results/`. The checked-in qualitative figure is made from the registered sealed-camera renders and the corresponding reference views. The associated frames and settings are described in the report. The full set of Gaussian checkpoints and source RGB frames is obtained separately for a fresh reproduction.
