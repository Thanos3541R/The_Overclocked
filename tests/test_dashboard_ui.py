import numpy as np

from pipeline.bayesian_filter import BayesianState
from pipeline.classifier import ImpairmentAssessment
from pipeline.feature_extractor import FrameFeatures
from utils.visualization import Visualizer


def test_dashboard_mode_output_dimensions_480p_and_720p():
    viz = Visualizer(hud_mode="dashboard", overlay_mode="regions")
    feats = FrameFeatures(face_valid=True, ear_avg=0.29, perclos=0.05, rppg_pulse_bpm=72.0)
    assessment = ImpairmentAssessment(classification="SOBER", risk_score=8.5, involuntary_risk_score=8.5)
    b_state = BayesianState(posterior_probability=0.01, sustained_high_confidence_s=0.0, lockout_confirmed=False)

    out_480 = viz.render_dashboard(
        np.zeros((480, 640, 3), dtype=np.uint8),
        landmarks=None,
        features=feats,
        assessment=assessment,
        bayesian_state=b_state,
        calibration_progress=0.5,
        cam_fps=30.0,
        hil_connected=True,
    )
    assert out_480.shape == (480, 640 + 340, 3)

    out_720 = viz.render_dashboard(
        np.zeros((720, 1280, 3), dtype=np.uint8),
        landmarks=None,
        features=feats,
        assessment=assessment,
        bayesian_state=b_state,
        calibration_progress=1.0,
        cam_fps=30.0,
        hil_connected=False,
    )
    assert out_720.shape == (720, 1280 + 380, 3)


def test_dashboard_mode_leaves_center_face_unobstructed_at_480p():
    """Verify the center face region on a 640x480 camera pane is untouched by HUD panels in dashboard mode."""
    viz = Visualizer(hud_mode="dashboard", overlay_mode="off")
    frame = np.full((480, 640, 3), 123, dtype=np.uint8)
    feats = FrameFeatures(face_valid=True, ear_avg=0.30, perclos=0.02, mic_active=True)
    assessment = ImpairmentAssessment(classification="SOBER", risk_score=4.0, involuntary_risk_score=4.0)

    out = viz.render_dashboard(frame, landmarks=None, features=feats, assessment=assessment)
    # Center 300x300 face area must remain completely unobstructed (exact pixel value 123)
    center_crop = out[90:390, 170:470]
    assert np.all(center_crop == 123)


def test_hud_mode_hotkey_d_cycles_cleanly():
    viz = Visualizer(hud_mode="dashboard")
    assert viz.hud_mode == "dashboard"
    assert viz.handle_key(ord("d")) is True
    assert viz.hud_mode == "clean"
    assert viz.handle_key(ord("D")) is True
    assert viz.hud_mode == "debug"
    assert viz.handle_key(ord("d")) is True
    assert viz.hud_mode == "dashboard"


def test_clean_and_debug_modes_preserve_camera_dimensions():
    feats = FrameFeatures(face_valid=True, microsleep_detected=True, voice_slurred_detected=True, imu_gated=True)
    assessment = ImpairmentAssessment(classification="HIGH_RISK_INTOXICATED", risk_score=92.0, involuntary_risk_score=92.0)
    b_state = BayesianState(posterior_probability=0.999, sustained_high_confidence_s=15.5, lockout_confirmed=True)

    for mode in ("clean", "debug"):
        viz = Visualizer(hud_mode=mode)
        out = viz.render_dashboard(
            np.zeros((480, 640, 3), dtype=np.uint8),
            landmarks=None,
            features=feats,
            assessment=assessment,
            bayesian_state=b_state,
            hil_connected=True,
        )
        assert out.shape == (480, 640, 3)


def test_debug_mode_480p_does_not_overwrite_top_banner_accent_bar():
    """On 480p in debug mode, the compact text panel starts below y=60 so it never collides with the top banner."""
    viz = Visualizer(hud_mode="debug")
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    feats = FrameFeatures(face_valid=True, ear_avg=0.28)
    assessment = ImpairmentAssessment(classification="HIGH_RISK_INTOXICATED", risk_score=80.0, involuntary_risk_score=80.0)
    out = viz.draw(frame, landmarks=None, features=feats, assessment=assessment)
    assert out is frame
    assert np.array_equal(out[12, 320], [0, 0, 220])
