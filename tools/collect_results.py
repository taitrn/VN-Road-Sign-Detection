"""Collect the report's numbers from W&B into results/ (read-only; trains nothing).

    python -m tools.collect_results

Writes results/runs.csv (one row per run, with its W&B id) and results/summary.md.
Three sources are kept apart:
  CO3133  runs trained with this repository (entity HCMUT_DL).
  CO3133-rerun  second execution of five cells, used only to measure run-to-run variation.
  CO3057  final five-seed runs of our earlier course project (entity HCMUT_IPCV), reused
          as reference results. Same processed cache and test split, different recipe.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path
from typing import Any

repo_root = Path(__file__).resolve().parents[1]
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

# Final locked configuration of the CO3057 project, seeds 42, 7, 21, 123, 2026.
CO3057_RUNS = {
    "faster_rcnn_co3057": {42: "ahgf5kge", 7: "e7dcff6b", 21: "f6e787cc", 123: "cd051bc1", 2026: "2273ba21"},
    "yolo26m_co3057": {42: "gyumagt9", 7: "6ya1dsz7", 21: "1u4xpyrs", 123: "8z4krpuc", 2026: "nbfzij8n"},
}
# AP by size for the CO3057 Faster R-CNN runs, computed later from their saved test predictions.
RESCORED = {"faster_rcnn_co3057": repo_root / "results/co3057_faster_rcnn_rescored.json"}
# This run was evaluated at score threshold 0.05; its checkpoint was re-evaluated at the shared 0.001.
REEVALUATED = repo_root / "results/faster_rcnn_s42_rescored.json"
RERUNS = repo_root / "results/same_seed_reruns.json"
METRICS = ("mAP50-95", "mAP50", "mAP75", "AR100", "AP_small", "mAP_medium", "mAP_large")
FIELDS = ("source", "group", "seed", "run_id", "name", "state", "best_epoch", "refine_alpha", "val_mAP50-95", "val_AP_small",
          *(f"test_{key}" for key in METRICS), "url")


def _number(value: Any) -> float | None:
    return round(float(value), 6) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def new_group(config: dict[str, Any]) -> str:
    online = "online" if (config.get("online_preprocess") or {}).get("enabled") else "offline"
    if config.get("pipeline") == "faster_rcnn":
        return f"faster_rcnn_{config.get('experiment') or online}"
    refine = ((config.get("model") or {}).get("refine") or {}).get("enabled")
    return f"yolo26m_{'refine' if refine else 'baseline'}_{online}"


def make_row(run: Any, source: str, group: str, seed: int) -> dict[str, Any]:
    summary = run.summary
    # Older runs log only the last epoch's val metrics, which is not the selected checkpoint.
    return dict(source=source, group=group, seed=seed, run_id=run.id, name=run.name, state=run.state,
                best_epoch=summary.get("best_epoch"), refine_alpha=_number(summary.get("refine/alpha_mean")),
                **{"val_mAP50-95": _number(summary.get("best_val/mAP50-95")),
                   "val_AP_small": _number(summary.get("best_val/AP_small"))},
                **{f"test_{key}": _number(summary.get(f"test/{key}")) for key in METRICS}, url=run.url)


def merge_rescored(row: dict[str, Any], rescored: dict[str, Any]) -> None:
    """Add size-wise AP, after checking that re-scoring reproduces the logged metrics."""
    for key, value in rescored["metrics"].items():
        if abs(row[f"test_{key}"] - value) > 1e-5:
            raise ValueError(f"Re-scored {key} differs from W&B for {row['name']}")
    for key in ("AP_small", "mAP_medium", "mAP_large"):
        row[f"test_{key}"] = _number(rescored["extended"][key])


def rerun_rows() -> list[dict[str, Any]]:
    """Same-seed reruns under their own source, so they can never replace a primary run."""
    if not RERUNS.is_file():
        return []
    rows = []
    for run in json.loads(RERUNS.read_text(encoding="utf-8"))["runs"]:
        test = {**run["test"], **run["test_extended"]}
        rows.append(dict(source="CO3133-rerun", group=run["group"], seed=run["seed"], run_id="", name=run["name"],
                         state="finished", best_epoch=run["best_epoch"], refine_alpha=None,
                         **{"val_mAP50-95": _number(run["val"]["mAP50-95"]),
                            "val_AP_small": _number(run["val_extended"]["AP_small"])},
                         **{f"test_{key}": _number(test.get(key)) for key in METRICS}, url=""))
    return rows


def rerun_pairs(rows: list[dict[str, Any]]) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """(primary run, rerun) for every cell that was executed twice."""
    first = {(r["group"], r["seed"]): r for r in rows if r["source"] == "CO3133"}
    return [(first[key], r) for r in rows if r["source"] == "CO3133-rerun"
            if (key := (r["group"], r["seed"])) in first]


def rerun_sd(rows: list[dict[str, Any]], metric: str) -> float:
    """Within-cell standard deviation from duplicate runs: sqrt(sum(d^2) / 2n)."""
    gaps = [b[metric] - a[metric] for a, b in rerun_pairs(rows)]
    return (sum(g * g for g in gaps) / (2 * len(gaps))) ** 0.5 if gaps else float("nan")


def averaged_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Sensitivity check: replace each cell that was run twice by the mean of its two runs."""
    again = {(a["group"], a["seed"]): b for a, b in rerun_pairs(rows)}
    out = []
    for row in rows:
        if row["source"] != "CO3133":
            continue
        other = again.get((row["group"], row["seed"]))
        out.append({k: (v + other[k]) / 2 if other and k.startswith(("val_", "test_")) and v is not None
                    and other[k] is not None else v for k, v in row.items()})
    return out


T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776}  # two-sided 95% Student t, by degrees of freedom


def ci95(values: list[float]) -> float:
    """Half width of the 95% t interval for the mean."""
    return T95[len(values) - 1] * statistics.stdev(values) / len(values) ** 0.5 if len(values) > 1 else float("nan")


def apply_reevaluation(rows: list[dict[str, Any]], record: dict[str, Any]) -> None:
    """Replace the test metrics of one run by those of its re-evaluated checkpoint."""
    for row in rows:
        if row["run_id"] == record["run_id"]:
            for key, value in {**record["metrics"], **record["extended"]}.items():
                if key in METRICS:
                    row[f"test_{key}"] = _number(value)


def mean_std(values: list[float]) -> str:
    if not values:
        return "-"
    if len(values) == 1:
        return f"{values[0]:.3f}"
    return f"{statistics.mean(values):.3f} ± {statistics.stdev(values):.3f}"


def paired_effects(rows: list[dict[str, Any]], metric: str, online: str) -> dict[int, float]:
    """Refine minus baseline on the same seed and augmentation setting."""
    by = {(r["group"], r["seed"]): r[metric] for r in rows if r["source"] == "CO3133" and r[metric] is not None}
    left, right = f"yolo26m_refine_{online}", f"yolo26m_baseline_{online}"
    return {seed: by[(left, seed)] - by[(right, seed)]
            for group, seed in by if group == left and (right, seed) in by}


def summary_markdown(rows: list[dict[str, Any]]) -> str:
    lines = ["# Results summary", "", "Generated by `python -m tools.collect_results`; per-run values and W&B links are in "
             "`runs.csv`.", "Test split, mean ± sample standard deviation over seeds.", "",
             "| Source | Group | Seeds | mAP50-95 | mAP50 | mAP75 | AP_small | AR100 |", "|---|---|---|---|---|---|---|---|"]
    for source, group in dict.fromkeys((r["source"], r["group"]) for r in rows):
        # One run per seed: a rerun of the same seed replaces the earlier one (runs.csv keeps both).
        done = list({r["seed"]: r for r in rows if (r["source"], r["group"]) == (source, group)
                     and r["test_mAP50-95"] is not None}.values())
        if not done:
            continue
        cells = [mean_std([r[f"test_{k}"] for r in done if r[f"test_{k}"] is not None])
                 for k in ("mAP50-95", "mAP50", "mAP75", "AP_small", "AR100")]
        lines.append(f"| {source} | {group} | {', '.join(str(r['seed']) for r in done)} | " + " | ".join(cells) + " |")
    lines += ["", "## Paired effect of P3 refinement (refine - baseline, same seed)", "",
              "| Augmentation | Split / metric | Per seed | Mean ± 95% CI | Seeds up |", "|---|---|---|---|---|"]
    for online in ("offline", "online"):
        for metric in ("val_mAP50-95", "val_AP_small", "test_mAP50-95", "test_AP_small"):
            effect = paired_effects(rows, metric, online)
            if effect:
                per_seed = ", ".join(f"s{s}: {v:+.3f}" for s, v in sorted(effect.items()))
                lines.append(f"| {online} | {metric} | {per_seed} | {statistics.mean(effect.values()):+.3f} ± "
                             f"{ci95(list(effect.values())):.3f} | {sum(v > 0 for v in effect.values())}/{len(effect)} |")
    pairs = rerun_pairs(rows)
    if pairs:
        lines += ["", "## Same-seed reruns (run-to-run variation)", "",
                  "Same commit, libraries, data, weights, seed and GPU type; `CO3133-rerun` rows are not used above.", "",
                  "| Group | Seed | mAP first / second | AP_small first / second |", "|---|---|---|---|"]
        lines += [f"| {a['group']} | {a['seed']} | {a['test_mAP50-95']:.3f} / {b['test_mAP50-95']:.3f} "
                  f"| {a['test_AP_small']:.3f} / {b['test_AP_small']:.3f} |" for a, b in pairs]
        lines += ["", f"Standard deviation between identical runs: mAP {rerun_sd(rows, 'test_mAP50-95'):.3f}, "
                  f"AP_small {rerun_sd(rows, 'test_AP_small'):.3f}."]
        for metric in ("test_mAP50-95", "test_AP_small"):
            effect = list(paired_effects(averaged_rows(rows), metric, "online").values())
            lines.append(f"Online paired effect with duplicated cells averaged, {metric}: "
                         f"{statistics.mean(effect):+.3f} ± {ci95(effect):.3f}.")
    lines += ["", "`faster_rcnn_offline` is one 20-epoch run; its checkpoint was re-evaluated at the shared score threshold 0.001 "
              "(`faster_rcnn_s42_rescored.json`).", "",
              "CO3057 rows come from our earlier course project (same data and test split; batch 24, up to 100 epochs, "
              "other hyperparameters). They are reference results, not runs of this repository. Faster R-CNN AP_small was "
              "computed from the saved predictions; YOLO26m predictions were not available.", ""]
    return "\n".join(lines)


def collect(api: Any, entity: str, project: str) -> list[dict[str, Any]]:
    rows = []
    for run in api.runs(f"{entity}/{project}", order="+created_at"):
        config = dict(run.config)
        if run.state == "finished" and config.get("pipeline") in ("faster_rcnn", "yolo26m"):
            rows.append(make_row(run, "CO3133", new_group(config), int(config["seed"])))
    if REEVALUATED.is_file():
        apply_reevaluation(rows, json.loads(REEVALUATED.read_text(encoding="utf-8")))
    rows += rerun_rows()
    for group, runs in CO3057_RUNS.items():
        rescored = {}
        if group in RESCORED and RESCORED[group].is_file():
            rescored = json.loads(RESCORED[group].read_text(encoding="utf-8"))["seeds"]
        for seed, run_id in runs.items():
            row = make_row(api.run(f"HCMUT_IPCV/BTL/{run_id}"), "CO3057", group, seed)
            if str(seed) in rescored:
                merge_rescored(row, rescored[str(seed)])
            rows.append(row)
    return rows


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--entity", default="HCMUT_DL")
    p.add_argument("--project", default="BTL")
    p.add_argument("--output", default="results")
    args = p.parse_args(argv)
    import wandb

    rows = collect(wandb.Api(timeout=60), args.entity, args.project)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "runs.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    (output / "summary.md").write_text(summary_markdown(rows), encoding="utf-8", newline="\n")
    print(f"{len(rows)} runs -> {output / 'runs.csv'}, {output / 'summary.md'}")


if __name__ == "__main__":
    main()
