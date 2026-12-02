"""Old, intentionally minimal public contracts must remain readable as the studio grows."""

from pathlib import Path

from evalscope.models import EvalSnapshot


def test_original_binary_capture_without_cohort_index():
    path = Path(__file__).parent / "fixtures" / "binary-snapshot-v1.json"
    saved = EvalSnapshot.model_validate_json(path.read_bytes())
    assert saved.report.confusions["Policy"]["FN"] == 1
    assert saved.report.privacy.redacted
    assert saved.state and saved.state.active_model == "Policy"
    assert saved.report.cohorts == ()
    assert saved.report.leaderboard["Policy"]["roc_auc"].reason
