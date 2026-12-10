from tools.report_assets import load_rows, main_table, paired_table


def test_tables_build_from_committed_results():
    rows = load_rows(__import__("pathlib").Path(__file__).resolve().parents[1] / "results/runs.csv")
    assert "Faster R-CNN" in main_table(rows)
    assert paired_table(rows).count("\\\\") == 9
