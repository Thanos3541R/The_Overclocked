"""Unit tests for Intoxication-Focused Upgrades:
1. Decoupled intoxication vs. drowsiness scoring in ImpairmentClassifier
2. Persistent sober calibration profile save/load and ingress poisoning rejection
3. AsyncFrameRenderer decoupled background HUD rendering
4. Active Pre-Drive Intoxication Micro-Challenge (Smooth Pursuit + HGN + Fixed-Phrase Voice)
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

from pipeline.bayesian_filter import BayesianEvidenceAccumulator
from pipeline.calibration import (
    PersonalBaselineCalibrator,
    PHYSIOLOGICAL_EAR_MIN,
    PHYSIOLOGICAL_EAR_MAX,
    PHYSIOLOGICAL_BLINK_UP_MIN,
)
from pipeline.classifier import ImpairmentClassifier
from pipeline.feature_extractor import FrameFeatures
from pipeline.pre_drive_check import PreDriveCheckConfig, PreDriveMicroCheck
from main import AsyncFrameRenderer


class TestIntoxicationVsDrowsiness:
    """Verify pure drowsiness/fatigue never masquerades as HIGH_RISK_INTOXICATED."""

    def test_pure_drowsiness_never_triggers_intoxication_lockout(self):
        clf = ImpairmentClassifier()
        drowsy = FrameFeatures(
            face_valid=True,
            ear_avg=0.22,
            perclos=0.35,
            microsleep_detected=True,
            yawn_detected=True,
            blink_opening_velocity=1.10,
            gen_detected=False,
            lack_of_convergence=False,
            pursuit_fragmentation_ratio=0.04,
            gaze_yaw_dispersion=0.12,
        )
        assessment = clf.evaluate_temporal_stream(drowsy)
        assert assessment.classification == "DROWSY_FATIGUED"
        assert assessment.impairment_category == "DROWSY_FATIGUED"
        assert assessment.lockout_recommended is False
        assert assessment.drowsiness_risk_score >= 60.0
        assert assessment.intoxication_risk_score <= 18.0

    def test_alcohol_oculomotor_signs_trigger_intoxication_suspected(self):
        clf = ImpairmentClassifier()
        intox = FrameFeatures(
            face_valid=True,
            ear_avg=0.28,
            perclos=0.05,
            microsleep_detected=False,
            gen_detected=True,
            gen_beat_count=3,
            gen_slow_phase_vel=9.0,
            pursuit_fragmentation_ratio=0.38,
            lack_of_convergence=True,
            vergence_angle_deg=-5.0,
            blink_opening_velocity=1.0,
        )
        assessment = clf.evaluate_temporal_stream(intox)
        assert assessment.classification == "HIGH_RISK_INTOXICATED"
        assert assessment.impairment_category == "INTOXICATION_SUSPECTED"
        assert assessment.lockout_recommended is True
        assert assessment.intoxication_risk_score >= 50.0


class TestPersistentCalibrationProfiles:
    """Verify save/load of sober personal baselines and rejection of poisoned drunk profiles."""

    def test_save_and_load_sober_profile_roundtrip(self, tmp_path):
        profile_file = tmp_path / "driver_sober.json"
        cal = PersonalBaselineCalibrator(calibration_duration_sec=1.0, min_samples=30, fps=30.0)
        for i in range(40):
            cal.update(
                FrameFeatures(
                    timestamp=i * 0.04,
                    face_valid=True,
                    ear_avg=0.31,
                    ear_left=0.315,
                    ear_right=0.305,
                    mar=0.12,
                    blink_opening_velocity=2.6 if i % 10 == 0 else 0.0,
                    facial_flushing_ratio=1.25,
                    flushing_valid=True,
                    brow_eye_distance_ratio=0.42,
                    head_pitch=-2.0,
                    head_roll=1.0,
                    head_yaw=0.5,
                )
            )
        assert cal.is_calibrated is True
        assert cal.save_profile(str(profile_file), driver_id="akhil") is True
        assert profile_file.exists()

        cal2 = PersonalBaselineCalibrator()
        loaded = cal2.load_profile(str(profile_file))
        assert loaded is not None
        assert cal2.is_calibrated is True
        assert loaded.ear_baseline == pytest.approx(0.31, abs=1e-3)
        assert loaded.blink_upstroke_baseline == pytest.approx(2.6, abs=1e-2)
        assert loaded.ingress_impairment_detected is False

    def test_refuses_to_save_or_load_poisoned_ingress_profile(self, tmp_path):
        profile_file = tmp_path / "drunk_ingress.json"
        cal = PersonalBaselineCalibrator(calibration_duration_sec=1.0, min_samples=30, fps=30.0)
        for i in range(40):
            cal.update(
                FrameFeatures(
                    timestamp=i * 0.04,
                    face_valid=True,
                    ear_avg=0.19,  # severe ptosis -> ingress impairment
                    blink_opening_velocity=1.0 if i % 8 == 0 else 0.0,
                )
            )
        assert cal.is_calibrated is True
        assert cal.get_baselines().ingress_impairment_detected is True
        assert cal.save_profile(str(profile_file), driver_id="drunk_driver") is False
        assert not profile_file.exists()

        # Manually write a tampered profile with ingress_impairment_detected=True and out-of-range EAR
        profile_file.write_text(
            json.dumps({
                "schema_version": "1.0",
                "driver_id": "tampered",
                "baselines": {"ear_baseline": 0.12, "ingress_impairment_detected": True},
            }),
            encoding="utf-8",
        )
        cal_load = PersonalBaselineCalibrator()
        assert cal_load.load_profile(str(profile_file)) is None

    def test_load_profile_clamps_out_of_bounds_values(self, tmp_path):
        profile_file = tmp_path / "clamped.json"
        profile_file.write_text(
            json.dumps({
                "schema_version": "1.0",
                "driver_id": "edge",
                "baselines": {
                    "ear_baseline": 0.99,
                    "blink_upstroke_baseline": 0.50,
                    "asymmetry_baseline": 0.50,
                    "ingress_impairment_detected": False,
                },
            }),
            encoding="utf-8",
        )
        cal = PersonalBaselineCalibrator()
        loaded = cal.load_profile(str(profile_file))
        assert loaded is not None
        assert loaded.ear_baseline == pytest.approx(PHYSIOLOGICAL_EAR_MAX)
        assert loaded.blink_upstroke_baseline == pytest.approx(PHYSIOLOGICAL_BLINK_UP_MIN)
        assert loaded.ear_baseline >= PHYSIOLOGICAL_EAR_MIN


class TestAsyncFrameRenderer:
    """Verify non-blocking background HUD rendering and latest-frame overwrite semantics."""

    def test_async_renderer_with_real_visualizer_produces_frame_without_error(self):
        from pipeline.bayesian_filter import BayesianState
        from pipeline.classifier import ImpairmentAssessment
        from utils.visualization import Visualizer

        viz = Visualizer(hud_mode="dashboard", overlay_mode="regions")
        renderer = AsyncFrameRenderer(viz, target_fps=0.0)
        try:
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
            feats = FrameFeatures(face_valid=True, ear_avg=0.30)
            assess = ImpairmentAssessment(classification="SOBER", risk_score=5.0)
            bstate = BayesianState()
            assert renderer.submit(
                frame,
                landmarks=None,
                features=feats,
                pnp_normalizer=None,
                pnp_success=False,
                assessment=assess,
                bayesian_state=bstate,
                calibration_progress=0.5,
                roi_bounds=None,
                shift_vector=(0.0, 0.0),
                cam_fps=30.0,
                hil_connected=False,
            ) is True
            rendered = None
            deadline = time.perf_counter() + 3.0
            while rendered is None and time.perf_counter() < deadline:
                rendered = renderer.get_latest_frame()
                if rendered is None:
                    time.sleep(0.01)
            assert renderer.last_error is None, f"AsyncFrameRenderer failed: {renderer.last_error}"
            assert rendered is not None
            assert rendered.ndim == 3 and rendered.shape[0] == 480 and rendered.shape[1] >= 640
            # Second poll without new submission returns None
            assert renderer.get_latest_frame() is None
        finally:
            renderer.stop()


class TestPreDriveMicroCheck:
    """Verify active closed-loop smooth pursuit + HGN + fixed-phrase voice screening."""

    def test_sober_tracking_passes_micro_check(self):
        cfg = PreDriveCheckConfig(
            pursuit_duration_s=2.0,
            hgn_left_duration_s=1.0,
            hgn_right_duration_s=1.0,
            voice_duration_s=1.0,
            enable_voice_phase=True,
        )
        check = PreDriveMicroCheck(cfg)
        dt = 1.0 / 30.0
        t = 0.0
        while not check.is_complete and t < 7.0:
            stim = check.get_stimulus(t)
            # Sober eyes track target smoothly with gain ~0.85, zero GEN, steady head, clear voice
            iris_x = stim.target_x * 0.85 if stim.phase in ("PURSUIT", "HGN_LEFT", "HGN_RIGHT") else 0.0
            feat = FrameFeatures(
                timestamp=t,
                face_valid=True,
                left_iris_x=iris_x,
                right_iris_x=iris_x,
                saccade_detected=False,
                gen_detected=False,
                gen_beat_count=0,
                head_yaw=0.5,
                audio_valid=(stim.phase == "VOICE"),
                voice_impairment_score=12.0 if stim.phase == "VOICE" else 0.0,
                voice_slurred_detected=False,
            )
            check.update(t, feat)
            t += dt

        res = check.evaluate()
        assert res.passed is True
        assert res.status == "PASS"
        assert res.pursuit_correlation >= 0.95
        assert res.pursuit_gain >= 0.75
        assert res.hgn_detected is False
        assert res.voice_slurred is False
        assert res.intoxication_risk_score < 20.0

    def test_intoxicated_pursuit_breakdown_and_hgn_fails_and_seeds_bayesian(self):
        cfg = PreDriveCheckConfig(
            pursuit_duration_s=2.0,
            hgn_left_duration_s=1.0,
            hgn_right_duration_s=1.0,
            voice_duration_s=1.0,
            enable_voice_phase=True,
        )
        check = PreDriveMicroCheck(cfg)
        dt = 1.0 / 30.0
        t = 0.0
        idx = 0
        while not check.is_complete and t < 7.0:
            stim = check.get_stimulus(t)
            if stim.phase == "PURSUIT":
                # Fragmented, low-gain tracking with frequent catch-up saccades
                iris_x = 0.08 * (1.0 if idx % 6 < 3 else -1.0)
                saccade = (idx % 2 == 0)
            elif stim.phase in ("HGN_LEFT", "HGN_RIGHT"):
                # Sawtooth nystagmus rebound oscillations
                iris_x = stim.target_x + (0.09 if idx % 2 == 0 else -0.09)
                saccade = False
            else:
                iris_x = 0.0
                saccade = False

            feat = FrameFeatures(
                timestamp=t,
                face_valid=True,
                left_iris_x=iris_x,
                right_iris_x=iris_x,
                saccade_detected=saccade,
                gen_detected=(stim.phase in ("HGN_LEFT", "HGN_RIGHT")),
                gen_beat_count=3 if stim.phase in ("HGN_LEFT", "HGN_RIGHT") else 0,
                head_yaw=0.2,
                audio_valid=(stim.phase == "VOICE"),
                voice_impairment_score=72.0 if stim.phase == "VOICE" else 0.0,
                voice_slurred_detected=(stim.phase == "VOICE"),
            )
            check.update(t, feat)
            t += dt
            idx += 1

        res = check.evaluate()
        assert res.passed is False
        assert res.status == "FAIL_INTOXICATION_SUSPECTED"
        assert res.hgn_detected is True
        assert res.voice_slurred is True
        assert res.intoxication_risk_score >= 60.0

        bf = BayesianEvidenceAccumulator()
        lo_before = bf.log_odds
        PreDriveMicroCheck.apply_to_bayesian_filter(bf, res)
        assert bf.log_odds > lo_before
        assert bf.posterior >= 0.40
        assert bf._lockout_armed is False  # never auto-arms lockout without passive confirmation

    def test_head_cheating_flags_incomplete(self):
        cfg = PreDriveCheckConfig(pursuit_duration_s=2.0, enable_voice_phase=False)
        check = PreDriveMicroCheck(cfg)
        dt = 1.0 / 30.0
        t = 0.0
        while not check.is_complete and t < 5.0:
            stim = check.get_stimulus(t)
            feat = FrameFeatures(
                timestamp=t,
                face_valid=True,
                left_iris_x=stim.target_x * 0.85,
                right_iris_x=stim.target_x * 0.85,
                head_yaw=stim.target_x * 30.0 if stim.phase == "PURSUIT" else 0.0,
            )
            check.update(t, feat)
            t += dt
        res = check.evaluate()
        assert res.head_cheat_detected is True
        assert res.passed is False
        assert res.status == "INCOMPLETE"

    def test_render_stimulus_overlay_returns_valid_bgr(self):
        check = PreDriveMicroCheck()
        stim = check.get_stimulus(0.5)
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        out = check.render_stimulus_overlay(frame, stim)
        assert out.shape == (480, 640, 3)
        assert np.count_nonzero(out) > 0


class TestShortcutFilteringAndFPRCalibration:
    """Verify RGB/validity shortcut removal and FPR-constrained threshold calibration."""

    def test_filter_shortcut_features_drops_rppg_flushing_and_validity_flags(self):
        from train_baseline import filter_shortcut_features

        names = [
            "rppg_valid_mean",
            "rppg_pulse_bpm_p10",
            "flushing_delta_max",
            "facial_flushing_ratio_std",
            "audio_valid_mean",
            "imu_gated_mean",
            "eyeball_tremor_hz_window",
            "ear_right_min",
            "gaze_yaw_dispersion_p10",
            "formant_f2_slope_hz_ms_mean",
        ]
        X = np.arange(20, dtype=np.float32).reshape(2, 10)
        Xf, kept = filter_shortcut_features(X, names)
        assert kept == [
            "eyeball_tremor_hz_window",
            "ear_right_min",
            "gaze_yaw_dispersion_p10",
            "formant_f2_slope_hz_ms_mean",
        ]
        assert Xf.shape == (2, 4)

    def test_select_threshold_at_max_fpr_respects_bound(self):
        from train_baseline import select_threshold_at_max_fpr

        rng = np.random.RandomState(42)
        y_true = np.array([0] * 100 + [1] * 100)
        probs = np.concatenate([rng.uniform(0.0, 0.55, 100), rng.uniform(0.35, 1.0, 100)])
        op5 = select_threshold_at_max_fpr(y_true, probs, max_fpr=0.05)
        op10 = select_threshold_at_max_fpr(y_true, probs, max_fpr=0.10)
        assert op5["fpr"] <= 0.05
        assert op10["fpr"] <= 0.10
        assert op5["threshold"] >= op10["threshold"]
        assert op5["sensitivity"] > 0.50


class TestLiveTelemetryBugFixes:
    """Regression tests for live webcam telemetry issues (FPS tremor scaling, yaw ramp, alert blink suppression)."""

    def test_eyeball_tremor_hz_window_is_fps_invariant_with_timestamps(self):
        from train_baseline import compute_window_summary_features
        from pipeline.training_buffer import TrainingBuffer

        feature_names = list(TrainingBuffer.EXTENDED_FEATURE_NAMES)
        lx_idx = feature_names.index("left_iris_x")
        rx_idx = feature_names.index("right_iris_x")

        hz_by_fps = {}
        for fps in (15.0, 30.0, 60.0):
            n_frames = int(round(fps * 3.0))
            t = np.arange(n_frames, dtype=np.float64) / fps
            # 3.0 Hz triangle wave (constant slope with asymmetric vertex phase so diffs stay inside (0.001, 0.045))
            phase = (3.0 * t + 0.01) % 1.0
            osc = 0.025 * (4.0 * np.abs(phase - 0.5) - 1.0)
            win = np.zeros((1, n_frames, len(feature_names)), dtype=np.float32)
            win[0, :, lx_idx] = osc
            win[0, :, rx_idx] = osc
            f2, sn = compute_window_summary_features(win, feature_names, timestamps=t[None, :])
            hz_by_fps[fps] = float(f2[0, sn.index("eyeball_tremor_hz_window")])

        # Without timestamps, 15 FPS would inflate by 2x (~6 Hz) and 60 FPS would halve (~1.5 Hz).
        # With timestamps, all three framerates must agree closely near 3.0 Hz.
        for fps, val in hz_by_fps.items():
            assert 2.4 <= val <= 3.6, f"Expected ~3.0 Hz at {fps} FPS, got {val:.2f} Hz"

    def test_alert_sober_blink_suppression_does_not_inflate_voluntary_masking(self):
        clf = ImpairmentClassifier(enable_ml_model=False)
        # Alert sober screen viewer: 8s since last blink, open crisp eyes, brisk blink velocity
        alert_feat = FrameFeatures(
            timestamp=10.0,
            face_valid=True,
            ear_left=0.33,
            ear_right=0.33,
            ear_avg=0.33,
            perclos=0.02,
            blink_opening_velocity=1.80,
            deliberate_blink_suppression=True,
            stare_fixation_duration_s=7.0,
        )
        assess = clf.evaluate_temporal_stream(alert_feat)
        assert assess.voluntary_masking_score == 0.0
        assert assess.classification == "SOBER"

        # True masking with sluggish blinks must STILL register deliberate_blink_suppression
        masking_feat = FrameFeatures(
            timestamp=11.0,
            face_valid=True,
            ear_left=0.33,
            ear_right=0.33,
            ear_avg=0.33,
            perclos=0.05,
            blink_opening_velocity=0.95,
            deliberate_blink_suppression=True,
        )
        assess_mask = clf.evaluate_temporal_stream(masking_feat)
        assert assess_mask.marker_scores["deliberate_blink_suppression"] == 70.0
        assert assess_mask.voluntary_masking_score >= 70.0

    def test_pnp_yaw_regularization_is_continuous_across_15deg_boundary(self):
        from pipeline.pnp_normalizer import PnPNormalizer
        from tests.test_pnp import make_frontal_face_landmarks

        norm = PnPNormalizer(frame_width=1280, frame_height=720)
        yaws = []
        # Sweep nose horizontal offset smoothly across the geometric-vs-PnP regularization zone
        for shift_px in np.linspace(0.0, 40.0, 41):
            lm = make_frontal_face_landmarks(frame_width=1280, frame_height=720)
            lm[4, 0] += float(shift_px)
            norm.reset()
            assert norm.solve_pose(lm)
            euler = norm.get_euler_angles()
            assert euler is not None
            yaws.append(euler[1])

        max_step = max(abs(b - a) for a, b in zip(yaws, yaws[1:]))
        # Old hard cliff at 15° produced ~10° single-step jumps; smooth ramp stays gradual
        assert max_step < 5.0, f"Discontinuous yaw snap detected: max_step={max_step:.2f}°"


