import pytest
from tools.collect_results import mean_std, new_group, paired_effects, summary_markdown


def _row(group, seed, value, source="CO3133"):
    row = {"source": source, "group": group, "seed": seed, "val_mAP50-95": None, "val_AP_small": None}
    row.update({f"test_{k}": value for k in ("mAP50-95", "mAP50", "mAP75", "AP_small", "AR100")})
    return row


def test_groups_follow_the_run_config():
    assert new_group({"pipeline": "yolo26m", "model": {"refine": {"enabled": True}},
                      "online_preprocess": {"enabled": True}}) == "yolo26m_refine_online"
    assert new_group({"pipeline": "faster_rcnn"}) == "faster_rcnn_offline"


def test_paired_effect_uses_only_seeds_present_in_both_arms():
    rows = [_row("yolo26m_baseline_online", 42, 0.60), _row("yolo26m_refine_online", 42, 0.65),
            _row("yolo26m_refine_online", 7, 0.70), _row("yolo26m_co3057", 42, 0.61, "CO3057")]
    assert paired_effects(rows, "test_AP_small", "online") == {42: pytest.approx(0.05)}
    text = summary_markdown(rows)
    assert "CO3057" in text and "s42: +0.050" in text


def test_sample_standard_deviation():
    assert mean_std([0.5, 0.6, 0.7]) == "0.600 ± 0.100"
    assert mean_std([0.5]) == "0.500"
