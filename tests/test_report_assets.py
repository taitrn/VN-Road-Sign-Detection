from pathlib import Path

import pytest

from tools.collect_results import averaged_rows, paired_effects, rerun_pairs, rerun_sd
from tools.report_assets import load_rows, main_table, paired_table, rerun_table

ROWS = load_rows(Path(__file__).resolve().parents[1] / "results/runs.csv")


def test_tables_build_from_committed_results():
    assert "Faster R-CNN" in main_table(ROWS)
    assert paired_table(ROWS).count("\\\\") == 9
    assert rerun_table(ROWS).count("\\\\") == 7


def test_reruns_never_replace_primary_runs():
    """Seed 21 refine scored 59.0 first and 65.7 when repeated; the first run is the reported one."""
    primary = [r for r in ROWS if r["source"] != "CO3133-rerun"]
    assert main_table(ROWS) == main_table(primary)
    assert paired_effects(ROWS, "test_mAP50-95", "online") == paired_effects(primary, "test_mAP50-95", "online")
    assert paired_effects(ROWS, "test_mAP50-95", "online")[21] == pytest.approx(-0.0753, abs=1e-3)


def test_rerun_spread_and_averaging():
    first = dict(source="CO3133", group="yolo26m_refine_online", seed=1, **{"test_mAP50-95": 0.60})
    again = dict(first, source="CO3133-rerun", **{"test_mAP50-95": 0.64})
    assert len(rerun_pairs([first, again])) == 1
    assert rerun_sd([first, again], "test_mAP50-95") == pytest.approx(0.04 / 2 ** 0.5)
    assert averaged_rows([first, again])[0]["test_mAP50-95"] == pytest.approx(0.62)
