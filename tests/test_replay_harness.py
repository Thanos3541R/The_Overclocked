"""Unit tests for the deterministic Sober-FPR & Intoxication Replay Regression Harness."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from main import CSVLogger
from pipeline.feature_extractor import FrameFeatures
from tools.replay_benchmark import (
    build_builtin_scenarios,
    format_report_table,
    load_features_from_csv,
    load_features_from_npz,
    replay_frames,
)


def test_builtin_adversarial_replay_suite_passes_all_gates():
    """All 5 adversarial sober scenarios must achieve 0% lockout & <=2% intoxication FPR,
    while true intoxication scenario must trigger HIGH_RISK_INTOXICATED."""
    scenarios = build_builtin_scenarios(duration_sec=6.0, fps=30.0)
    results = [
        replay_frames(
            name=name,
            frames=spec["frames"],
            expected_sober=spec["expected_sober"],
            max_intoxication_fpr=0.02,
            min_intoxication_tpr=0.80,
        )
        for name, spec in scenarios.items()
    ]
    table = format_report_table(results)
    assert "sober_drowsy_fatigued_only" in table
    for r in results:
        assert r.passed, f"Scenario '{r.name}' failed: {r.failure_reason}\n{table}"

    drowsy_res = next(r for r in results if r.name == "sober_drowsy_fatigued_only")
    assert drowsy_res.drowsy_frames > 0
    assert drowsy_res.high_risk_frames == 0
    assert drowsy_res.lockout_armed is False


def test_replay_from_csv_roundtrip(tmp_path):
    """Verify CSVLogger output replays cleanly through load_features_from_csv + replay_frames."""
    csv_path = tmp_path / "sober_drive.csv"
    logger = CSVLogger(str(csv_path))
    for i in range(60):
        logger.log(
            FrameFeatures(
                timestamp=i / 30.0,
                frame_id=i + 1,
                face_valid=True,
                ear_avg=0.30,
                perclos=0.04,
                blink_opening_velocity=2.5,
                gaze_yaw_dispersion=0.09,
            )
        )
    logger.close()

    loaded = load_features_from_csv(str(csv_path))
    assert len(loaded) == 60
    res = replay_frames("csv_sober", loaded, expected_sober=True)
    assert res.passed is True
    assert res.intoxication_fpr == 0.0
    assert res.lockout_armed is False


def test_replay_from_npz_roundtrip(tmp_path):
    """Verify .npz training archive replays cleanly through load_features_from_npz + replay_frames."""
    npz_path = tmp_path / "sober_clip.npz"
    fnames = np.array(["ear_avg", "perclos", "blink_opening_velocity", "gaze_yaw_dispersion"])
    feats = np.zeros((2, 30, 4), dtype=np.float32)
    feats[:, :, 0] = 0.30
    feats[:, :, 1] = 0.03
    feats[:, :, 2] = 2.6
    feats[:, :, 3] = 0.10
    np.savez(
        str(npz_path),
        features=feats,
        feature_names=fnames,
        valid_masks=np.ones((2, 30), dtype=bool),
        labels=np.array(["sober", "sober"]),
        subject_ids=np.array(["s1", "s1"]),
    )
    loaded = load_features_from_npz(str(npz_path))
    assert len(loaded) == 45  # 15 non-overlapping from win 0 + 30 from last win
    res = replay_frames("npz_sober", loaded, expected_sober=True)
    assert res.passed is True
    assert res.intoxication_fpr == 0.0
