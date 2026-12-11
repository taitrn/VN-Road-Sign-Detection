# Report (Springer LNCS)

Source of [main.pdf](main.pdf), split by section. On Overleaf, upload this folder and compile `main.tex` with pdfLaTeX.
`Tables/` and `Images/` are generated:

```bash
R="$(for s in 42 7 21 123 2026; do echo yolo_baseline_on_s$s yolo_refine_on_s$s; done)"
python -m tools.import_final_runs --sessions SESSIONS            # downloaded Kaggle outputs -> results/scene
python -m tools.error_analysis --data-root data/processed_scene --runs-dir RUNS --runs $R \
  --output results/scene/error_analysis.json --figure report/Images/examples.pdf --figure-run yolo_refine_on_s42 \
  --images "1360=(a) correct" "0659=(b) missed" "0104=(c) wrong class" "1501=(d) unlabelled sign"
python -m tools.scene_sensitivity --data-root data/processed_scene --runs-dir RUNS
python -m tools.report_assets --data-root data/processed_scene --old-data-root data/processed
cd report && latexmk -pdf main.tex
```

`RUNS` holds the run folders of all sessions. The tag `report-fallback` is the previous version, based on the hash-based split.
