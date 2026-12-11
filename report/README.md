# Report (Springer LNCS)

Source of [main.pdf](main.pdf), split by section. On Overleaf, upload this folder and compile `main.tex` with pdfLaTeX.
Red `\todo{...}` notes must be resolved before submission. `Tables/` and `Images/` are generated:

```bash
python -m tools.collect_results                                # refresh results/ from W&B
python -m tools.report_assets --data-root data/processed       # -> report/Tables, report/Images
cd report && latexmk -pdf main.tex
```

The analyses of Sects. 5.2 and 5.4 use the saved checkpoints and predictions of the repeated runs (`RUNS`); their
hashes are in `results/`:

```bash
R="yolo_baseline_on_s123 yolo_refine_on_s123 yolo_baseline_on_s2026 yolo_refine_on_s2026"
python -m tools.error_analysis --data-root data/processed --runs-dir RUNS --runs $R \
  --figure report/Images/examples.pdf --figure-run yolo_refine_on_s123 \
  --images "0924=(a) correct" "0600=(b) missed" "0651=(c) wrong class" "1664=(d) unlabelled sign"
python -m tools.leakage_check --data-root data/processed --runs-dir RUNS --runs $R
python -m tools.robustness --data-root data/processed --runs-dir RUNS --runs $R yolo_refine_on_s21 --device cuda
```
