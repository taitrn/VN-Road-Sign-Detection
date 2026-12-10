# Report (Springer LNCS)

```bash
python -m tools.collect_results                                # refresh results/ from W&B
python -m tools.report_assets --data-root data/processed       # tables and figures -> report/generated/
cd report && latexmk -pdf main.tex
```

On Overleaf, upload this folder. Resolve every red `\pending{...}` note before submitting.
