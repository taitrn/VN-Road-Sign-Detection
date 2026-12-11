# Report (Springer LNCS)

```bash
python -m tools.collect_results                                # refresh results/ from W&B
python -m tools.report_assets --data-root data/processed       # tables and figures -> report/generated/
# Table 5 and Fig. 4 need the saved predictions of the repeated runs (results/error_analysis.json holds their hashes)
python -m tools.error_analysis --data-root data/processed --runs-dir RUNS \
  --runs yolo_baseline_on_s123 yolo_refine_on_s123 yolo_baseline_on_s2026 yolo_refine_on_s2026 \
  --figure report/generated/examples.pdf --figure-run yolo_refine_on_s123 \
  --images "0924=(a) correct" "0600=(b) missed" "0651=(c) wrong class" "1664=(d) unlabelled sign"
cd report && latexmk -pdf main.tex
```

On Overleaf, upload this folder. Resolve every red `\pending{...}` note before submitting.
