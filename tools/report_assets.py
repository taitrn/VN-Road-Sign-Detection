"""Build the report's tables and figures.

    python -m tools.import_final_runs --sessions DIR               # -> results/scene/
    python -m tools.report_assets --data-root data/processed_scene --old-data-root data/processed

Main results come from results/scene/ (scene-level split). results/runs.csv holds the earlier runs on the hash-based
split, used for the split comparison and for the same-seed reruns.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

repo_root = Path(__file__).resolve().parents[1]
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from tools.collect_results import ci95, paired_effects, rerun_pairs

ROWS = (
    ("faster_rcnn_offline", "Faster R-CNN R50-FPN"),
    ("faster_rcnn_online", "Faster R-CNN + aug."),
    ("yolo26m_baseline_offline", "YOLO26m"),
    ("yolo26m_refine_offline", "YOLO26m + P3 refine"),
    ("yolo26m_baseline_online", "YOLO26m + aug."),
    ("yolo26m_refine_online", "YOLO26m + aug. + P3 refine"),
)
PAIRED = (("val_mAP50-95", "Val mAP"), ("val_AP_small", "Val AP$_S$"),
          ("test_mAP50-95", "Test mAP"), ("test_AP_small", "Test AP$_S$"))


def load_rows(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            row["seed"] = int(row["seed"])
            for key in row:
                if key.startswith(("val_", "test_", "refine_alpha")):
                    row[key] = float(row[key]) if row[key] else None
            rows.append(row)
    return rows


def _cell(values: list[float]) -> str:
    if not values:
        return "--"
    if len(values) == 1:
        return f"{100 * values[0]:.1f}"
    return f"{100 * statistics.mean(values):.1f}$\\pm${100 * statistics.stdev(values):.1f}"


def primary(rows: list[dict]) -> list[dict]:
    """Drop same-seed reruns; they only measure run-to-run variation."""
    return [r for r in rows if r["source"] != "CO3133-rerun"]


def main_table(rows: list[dict]) -> str:
    rows = primary(rows)
    out = ["\\begin{tabular}{lcccccc}", "\\toprule", "Method & Seeds & mAP & AP$_{50}$ & AP$_{75}$ & AP$_S$ & AR$_{100}$ \\\\", "\\midrule"]
    for group, label in ROWS:
        done = list({r["seed"]: r for r in rows if r["group"] == group and r["test_mAP50-95"] is not None}.values())
        cells = [_cell([r[f"test_{k}"] for r in done if r[f"test_{k}"] is not None])
                 for k in ("mAP50-95", "mAP50", "mAP75", "AP_small", "AR100")]
        out.append(f"{label} & {len(done)} & " + " & ".join(cells) + " \\\\")
        if group == "faster_rcnn_online":
            out.append("\\midrule")
    return "\n".join(out + ["\\bottomrule", "\\end{tabular}", ""])


def paired_table(rows: list[dict]) -> str:
    seeds = (42, 7, 21, 123, 2026)
    out = ["\\begin{tabular}{ll" + "r" * len(seeds) + "rc}", "\\toprule",
           "Aug. & Metric & " + " & ".join(f"s{s}" for s in seeds) + " & Mean $\\pm$ 95\\% CI & Up \\\\", "\\midrule"]
    for online, label in (("offline", "off"), ("online", "on")):
        for metric, name in PAIRED:
            effect = paired_effects(rows, metric, online)
            values = list(effect.values())
            cells = [f"${100 * effect[s]:+.1f}$" if s in effect else "--" for s in seeds]
            mean = f"${100 * statistics.mean(values):+.1f}\\pm{100 * ci95(values):.1f}$" if len(values) > 1 else "--"
            out.append(f"{label} & {name} & " + " & ".join(cells)
                       + f" & {mean} & {sum(v > 0 for v in values)}/{len(values)} \\\\")
        if online == "offline":
            out.append("\\midrule")
    return "\n".join(out + ["\\bottomrule", "\\end{tabular}", ""])


def rerun_table(rows: list[dict]) -> str:
    out = ["\\begin{tabular}{lcccrccr}", "\\toprule",
           "& & \\multicolumn{3}{c}{Test mAP} & \\multicolumn{3}{c}{Test AP$_S$} \\\\",
           "Model (aug. on) & Seed & run 1 & run 2 & diff. & run 1 & run 2 & diff. \\\\", "\\midrule"]
    for first, second in sorted(rerun_pairs(rows), key=lambda p: (p[0]["group"], p[0]["seed"])):
        label = "+ P3 refine" if "refine" in first["group"] else "baseline"
        cells = []
        for key in ("test_mAP50-95", "test_AP_small"):
            a, b = 100 * first[key], 100 * second[key]
            cells += [f"{a:.1f}", f"{b:.1f}", f"${b - a:+.1f}$"]
        out.append(f"{label} & {first['seed']} & " + " & ".join(cells) + " \\\\")
    return "\n".join(out + ["\\bottomrule", "\\end{tabular}", ""])


def split_table(hashed: list[dict], scene: list[dict]) -> str:
    """The same YOLO26m configurations trained and tested on the two splits."""
    out = ["\\begin{tabular}{lcccccc}", "\\toprule",
           "& \\multicolumn{2}{c}{Hash-based split} & \\multicolumn{2}{c}{Scene-level split} & \\multicolumn{2}{c}{Change} \\\\",
           "Model & mAP & AP$_S$ & mAP & AP$_S$ & mAP & AP$_S$ \\\\", "\\midrule"]
    for group, label in ROWS[2:]:
        cells, means = [], []
        for rows in (primary(hashed), scene):
            for key in ("test_mAP50-95", "test_AP_small"):
                values = [r[key] for r in rows if r["group"] == group and r["source"] == "CO3133"]
                cells.append(_cell(values))
                means.append(100 * statistics.mean(values))
        out.append(f"{label} & " + " & ".join(cells) + f" & ${means[2] - means[0]:+.1f}$ & ${means[3] - means[1]:+.1f}$ \\\\")
    return "\n".join(out + ["\\bottomrule", "\\end{tabular}", ""])


def error_table(report: dict) -> str:
    """Outcome of every test box at score >= 0.25, summed over the analysed seeds."""
    names = {"<16^2": "$<16^2$", "16^2-32^2": "$16^2$--$32^2$", ">=32^2": "$\\geq32^2$"}
    out = ["\\begin{tabular}{lrcccccc}", "\\toprule",
           "& & \\multicolumn{3}{c}{Baseline} & \\multicolumn{3}{c}{+ P3 refine} \\\\",
           "Box area (px) & Boxes & correct & class & missed & correct & class & missed \\\\", "\\midrule"]
    for size, label in names.items():
        cells, boxes = [], 0
        for arm in ("baseline", "refine"):
            runs = [r["by_size"][size] for name, r in report["runs"].items() if arm in name]
            total = sum(sum(r.values()) for r in runs)
            boxes = total // len(runs)
            cells += [f"{100 * sum(r[k] for r in runs) / total:.1f}" for k in ("correct", "wrong_class", "missed")]
        out.append(f"{label} & {boxes} & " + " & ".join(cells) + " \\\\")
    return "\n".join(out + ["\\bottomrule", "\\end{tabular}", ""])


def paired_figure(rows: list[dict], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    by = {(r["group"], r["seed"]): r for r in primary(rows)}
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.5), sharey=True)
    for ax, (metric, title) in zip(axes, (("val_AP_small", "Validation"), ("test_AP_small", "Test"))):
        for online, color, label in (("offline", "#7a7a7a", "aug. off"), ("online", "#1f6fb4", "aug. on")):
            for seed in (42, 7, 21, 123, 2026):
                pair = [by.get((f"yolo26m_{arm}_{online}", seed)) for arm in ("baseline", "refine")]
                if all(p and p[metric] is not None for p in pair):
                    ax.plot([0, 1], [100 * p[metric] for p in pair], marker="o", ms=4, color=color, label=label)
                    label = None
        ax.set_xticks([0, 1], ["baseline", "+ P3 refine"])
        ax.set_xlim(-0.25, 1.25)
        ax.set_title(title, fontsize=9)
        ax.grid(axis="y", alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("AP small (%)")
    axes[1].legend(fontsize=7, frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def dataset_figure(data_root: str, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from collections import Counter
    from vn_tsd.data.dataset_contract import load_cache

    cache = load_cache({"data": {"root": data_root, "class_table": "configs/classes.csv"}})
    boxes = {split: [b for r in records for b in r["boxes"]] for split, records in cache.records.items()}
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.6, 2.4))
    counts = Counter(b["class_id"] for b in boxes["train"])
    left.bar(range(52), sorted((counts[i] for i in range(52)), reverse=True), color="#1f6fb4", width=0.9)
    left.set_yscale("log")
    left.set_xlabel("class rank")
    left.set_ylabel("train boxes (log)")
    bins = (("small\n$<32^2$", 0, 1024), ("medium", 1024, 9216), ("large\n$>96^2$", 9216, float("inf")))
    for offset, (split, color) in zip((-0.27, 0, 0.27), (("train", "#1f6fb4"), ("val", "#e08a1e"), ("test", "#4a9a4a"))):
        share = [100 * sum(lo <= b["area"] < hi for b in boxes[split]) / len(boxes[split]) for _, lo, hi in bins]
        right.bar([i + offset for i in range(3)], share, width=0.26, color=color, label=split)
    right.set_xticks(range(3), [name for name, _, _ in bins])
    right.set_ylabel("boxes (%)")
    right.legend(fontsize=7, frameon=False)
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


SAMPLES = (("2009", "(a) training frame"), ("2010", "(b) next frame, in test"), ("0772", "(c) small, dense signs"),
           ("1354", "(d) sideways frame"))


def samples_figure(data_root: str, path: Path) -> None:
    """Labelled frames: a train/test neighbour pair, dense small signs, and an orientation defect."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from PIL import Image
    from vn_tsd.data.dataset_contract import load_cache

    cache = load_cache({"data": {"root": data_root, "class_table": "configs/classes.csv"}})
    truth = {split: cache.ground_truth(split) for split in cache.records}
    by_stem = {Path(i["file_name"]).stem: (split, i["id"]) for split, t in truth.items() for i in t["images"]}
    paths = {r["path"].stem: r["path"] for records in cache.records.values() for r in records}
    fig, axes = plt.subplots(1, len(SAMPLES), figsize=(6.6, 1.95))
    for ax, (stem, title) in zip(axes, SAMPLES):
        split, key = by_stem[stem]
        with Image.open(paths[stem]) as image:
            ax.imshow(image.convert("RGB"))
        for a in truth[split]["annotations"]:
            if a["image_id"] == key:
                x, y, w, h = a["bbox"]
                ax.add_patch(Rectangle((x, y), w, h, fill=False, ec="#ff2d2d", lw=1.0))
        ax.set_title(title, fontsize=7)
        ax.set_xticks([]), ax.set_yticks([])
    fig.tight_layout(pad=0.3)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print("sample splits:", {stem: by_stem[stem][0] for stem, _ in SAMPLES})


ROBUST = (("clean", "Clean"), ("blur_mild", "Gaussian blur, $\\sigma=1$ px"), ("blur_strong", "Gaussian blur, $\\sigma=2$ px"),
          ("dark_mild", "Brightness $\\times0.5$"), ("dark_strong", "Brightness $\\times0.25$"),
          ("noise_mild", "Gaussian noise, $\\sigma=10$"), ("noise_strong", "Gaussian noise, $\\sigma=25$"),
          ("lowres_mild", "Resolution $/1.5$"), ("lowres_strong", "Resolution $/2$"))


def robustness_table(report: dict) -> str:
    """Mean over the seeds that have both arms, and the paired AP_small difference with its 95% interval."""
    runs = report["runs"]
    seeds = [s for s in (42, 7, 21, 123, 2026) if all(f"yolo_{arm}_on_s{s}" in runs for arm in ("baseline", "refine"))]
    out = ["\\begin{tabular}{lccccr}", "\\toprule",
           "& \\multicolumn{2}{c}{Baseline} & \\multicolumn{2}{c}{+ P3 refine} & Paired \\\\",
           "Condition & mAP & AP$_S$ & mAP & AP$_S$ & $\\Delta$AP$_S$ \\\\", "\\midrule"]
    for key, label in ROBUST:
        value = {(arm, s, m): 100 * runs[f"yolo_{arm}_on_s{s}"]["scores"][key][m]
                 for arm in ("baseline", "refine") for s in seeds for m in ("mAP50-95", "AP_small")}
        cells = [f"{statistics.mean(value[arm, s, m] for s in seeds):.1f}"
                 for arm in ("baseline", "refine") for m in ("mAP50-95", "AP_small")]
        gaps = [value["refine", s, "AP_small"] - value["baseline", s, "AP_small"] for s in seeds]
        interval = f"\\pm{ci95(gaps):.1f}" if len(gaps) > 1 else ""
        out.append(f"{label} & " + " & ".join(cells) + f" & ${statistics.mean(gaps):+.1f}{interval}$ \\\\")
        if key == "clean":
            out.append("\\midrule")
    return "\n".join(out + ["\\bottomrule", "\\end{tabular}", ""])


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, default=Path("results/scene"))
    p.add_argument("--hash-runs", type=Path, default=Path("results/runs.csv"))
    p.add_argument("--output", type=Path, default=Path("report"))
    p.add_argument("--data-root", default=None, help="Scene-level cache; needed only for the dataset figure")
    p.add_argument("--old-data-root", default=None, help="Hash-split cache; needed only for the sample figure")
    args = p.parse_args(argv)
    rows, hashed = load_rows(args.results / "runs.csv"), load_rows(args.hash_runs)
    tables, images = args.output / "Tables", args.output / "Images"
    tables.mkdir(parents=True, exist_ok=True)
    images.mkdir(parents=True, exist_ok=True)
    content = dict(table_main=main_table(rows), table_paired=paired_table(rows), table_split=split_table(hashed, rows),
                   table_rerun=rerun_table(hashed))
    for name, builder in (("robustness", robustness_table), ("error_analysis", error_table)):
        if (args.results / f"{name}.json").is_file():
            content["table_" + dict(robustness="robustness", error_analysis="errors")[name]] = builder(
                json.loads((args.results / f"{name}.json").read_text(encoding="utf-8")))
    for name, text in content.items():
        (tables / f"{name}.tex").write_text(text, encoding="utf-8", newline="\n")
    paired_figure(rows, images / "paired_ap_small.pdf")
    if args.data_root:
        dataset_figure(args.data_root, images / "dataset.pdf")
    if args.old_data_root:
        samples_figure(args.old_data_root, images / "samples.pdf")
    print("written:", sorted(content), "->", args.output)


if __name__ == "__main__":
    main()
