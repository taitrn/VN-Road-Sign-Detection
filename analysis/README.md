# Analysis

Reused from CO3057, see `docs/REUSED_COMPONENTS.md`. The same command detects the raw or the processed layout.

```bash
python -m analysis.eda --data-root data/raw         # 8 figures
python -m analysis.eda --data-root data/processed   # 9 figures, including the cross-split dHash leakage check
```

Figures go to `analysis/figures/` (not committed).
