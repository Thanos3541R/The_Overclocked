"""Unit tests for the Impairment Classifier.

Tests verify:
  - Sober awake face produces low risk score (< 30%) and "SOBER" verdict
  - Ptosis (droopy eyes) and head slump produce high risk score (> 65%) and "HIGH_RISK_INTOXICATED"
  - Temporal stream evaluation detects PERCLOS, sluggish blink upstroke, and gaze tunneling
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest
from pipeline.classifier import ImpairmentClassifier
from pipeline.feature_extractor import FrameFeatures
from tests.test_alcohol_signals import make_full_landmarks


class TestImpairmentClassifier:
    """Test suite for impairment classification and scoring."""

    def test_sober_face_classified_as_sober(self):
        """A face with open eyes, upright pose, and normal mouth should be SOBER."""
        classifier = ImpairmentClassifier()
        dummy_frame = np.full((480, 640, 3), 180, dtype=np.uint8)
        landmarks = make_full_landmarks(ear_val=0.30)

        assessment = classifier.evaluate_static_image(
            frame=dummy_frame,
            landmarks=landmarks,
            ear_left=0.30,
            ear_right=0.30,
            mar=0.10,
            head_pitch=0.0,
            head_roll=0.0
        )

        assert assessment.classification == "SOBER"
        assert assessment.risk_score < 30.0, f"Sober face had high risk: {assessment.risk_score}"

    def test_severe_ptosis_and_slump_classified_as_intoxicated(self):
        """Heavy eyelid droop (EAR 0.15) + forward head slump (pitch -18°) should trigger HIGH_RISK."""
        classifier = ImpairmentClassifier()
        dummy_frame = np.full((480, 640, 3), 180, dtype=np.uint8)
        landmarks = make_full_landmarks(ear_val=0.15)

        assessment = classifier.evaluate_static_image(
            frame=dummy_frame,
            landmarks=landmarks,
            ear_left=0.15,
            ear_right=0.16,
            mar=0.28,
            head_pitch=-20.0,  # forward slumped head
            head_roll=5.0
        )

        assert assessment.classification == "HIGH_RISK_INTOXICATED"
        assert assessment.risk_score >= 60.0, f"Intoxicated face had low risk: {assessment.risk_score}"
        assert any("droop" in ind.lower() or "slump" in ind.lower() for ind in assessment.primary_indicators)

    def test_temporal_stream_evaluation(self):
        """Temporal features with sluggish blink upstroke and gaze tunneling trigger high risk."""
        classifier = ImpairmentClassifier()
        features = FrameFeatures(
            perclos=0.25,                 # elevated eye closure
            blink_opening_velocity=0.8,   # very sluggish upstroke (< 1.2)
            gaze_yaw_dispersion=0.02,     # visual tunneling (< 0.03)
            lack_of_convergence=True,     # DRE sign: divergent drift
            pursuit_fragmentation_ratio=0.35,  # severe catch-up saccade intrusions
            vor_gain=0.55,                # depressed VOR gain (PMC8997842)
            microsleep_detected=False
        )

        assessment = classifier.evaluate_temporal_stream(features)
        assert assessment.classification in ("MILD_IMPAIRMENT", "HIGH_RISK_INTOXICATED")
        assert assessment.risk_score > 50.0
        assert any("blink" in ind.lower() for ind in assessment.primary_indicators)

    def test_monochrome_nir_weight_redistribution(self):
        """Monochrome / NIR frames must bypass sclera chromaticity and redistribute weight without score penalty."""
        classifier = ImpairmentClassifier()
        # Single channel monochrome NIR frame
        mono_frame = np.full((480, 640), 150, dtype=np.uint8)
        landmarks = make_full_landmarks(ear_val=0.15)

        assessment = classifier.evaluate_static_image(
            frame=mono_frame,
            landmarks=landmarks,
            ear_left=0.15,
            ear_right=0.15,
            mar=0.25,
            head_pitch=-20.0,
            head_roll=0.0
        )

        assert any("Monochrome/NIR active" in ind for ind in assessment.primary_indicators)
        assert assessment.classification == "HIGH_RISK_INTOXICATED"
        assert assessment.risk_score >= 60.0

    def test_ingress_impairment_flag_elevates_temporal_and_static_risk(self):
        """Ingress impairment flag should elevate static and temporal evaluation to high risk."""
        classifier = ImpairmentClassifier()
        classifier.ingress_impairment_detected = True
        classifier.ingress_reason = "Resting EAR 0.20 < 0.25"

        # Even with otherwise borderline features, ingress alert triggers high risk
        features = FrameFeatures(
            perclos=0.05,
            blink_opening_velocity=2.5,
            gaze_yaw_dispersion=0.15
        )
        assessment = classifier.evaluate_temporal_stream(features)
        assert assessment.risk_score >= 55.0
        assert any("INGRESS ALERT" in ind for ind in assessment.primary_indicators)

    def test_strict_schema_raises_on_unknown_feature(self, tmp_path):
        """strict_schema=True raises ValueError when a model expects an unknown/missing feature name."""
        import joblib
        from sklearn.linear_model import LogisticRegression
        from config import MODEL_SCHEMA_VERSION

        model = LogisticRegression()
        model.fit(np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float32), np.array([0, 1]))

        bad_artifact = tmp_path / "bad_schema_model.joblib"
        joblib.dump(
            {
                "model": model,
                "feature_names": ["ear_avg_mean", "unknown_nonexistent_feature"],
                "schema_version": MODEL_SCHEMA_VERSION,
            },
            str(bad_artifact),
        )

        with pytest.raises(ValueError, match="unknown_nonexistent_feature"):
            ImpairmentClassifier(model_path=str(bad_artifact), strict_schema=True)

        # Also verify _predict_ml_probability raises ValueError if missing features occur at inference time
        clf = ImpairmentClassifier(strict_schema=True)
        clf._ml_model = model
        clf._ml_feature_names = ["ear_avg_mean", "unknown_runtime_feature"]
        clf._ml_min_infer_len = 1
        clf._ml_infer_stride = 1
        with pytest.raises(ValueError, match="unknown_runtime_feature"):
            clf._predict_ml_probability(FrameFeatures(face_valid=True, ear_avg=0.28))

    def test_non_strict_schema_refuses_zero_fill_and_falls_back_to_none(self, tmp_path, caplog):
        """strict_schema=False refuses silent zero-filling and returns None (clean rule-only fallback)."""
        import logging
        import joblib
        from sklearn.linear_model import LogisticRegression
        from config import MODEL_SCHEMA_VERSION

        model = LogisticRegression()
        model.fit(np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float32), np.array([0, 1]))

        bad_artifact = tmp_path / "incompatible_model.joblib"
        joblib.dump(
            {
                "model": model,
                "feature_names": ["ear_avg_mean", "missing_voice_feature"],
                "schema_version": MODEL_SCHEMA_VERSION,
            },
            str(bad_artifact),
        )

        with caplog.at_level(logging.WARNING):
            clf_from_disk = ImpairmentClassifier(model_path=str(bad_artifact), strict_schema=False)

        assert clf_from_disk._ml_model is None
        assert any("Disabling incompatible ML model" in rec.message for rec in caplog.records)
        assert clf_from_disk._predict_ml_probability(FrameFeatures(face_valid=True, ear_avg=0.28)) is None
        assessment = clf_from_disk.evaluate_temporal_stream(FrameFeatures(face_valid=True, ear_avg=0.28))
        assert assessment.ml_model_active is False
        assert assessment.ml_probability is None
        assert assessment.classification == "SOBER"

        # Also verify _predict_ml_probability directly refuses silent zero-filling and logs once
        caplog.clear()
        clf_runtime = ImpairmentClassifier(strict_schema=False)
        clf_runtime._ml_model = model
        clf_runtime._ml_feature_names = ["ear_avg_mean", "missing_runtime_feature"]
        clf_runtime._ml_min_infer_len = 1
        clf_runtime._ml_infer_stride = 1
        clf_runtime._last_ml_prob = 0.85

        with caplog.at_level(logging.WARNING):
            prob1 = clf_runtime._predict_ml_probability(FrameFeatures(face_valid=True, ear_avg=0.28))
            prob2 = clf_runtime._predict_ml_probability(FrameFeatures(face_valid=True, ear_avg=0.28))

        assert prob1 is None
        assert prob2 is None
        assert clf_runtime._schema_mismatch_logged is True
        mismatch_logs = [rec for rec in caplog.records if "missing_runtime_feature" in rec.message]
        assert len(mismatch_logs) == 1

    def test_validate_model_schema_duplicates_empty_and_version(self, caplog):
        """_validate_model_schema rejects empty/duplicate features and checks artifact_version."""
        import logging

        clf_non_strict = ImpairmentClassifier(strict_schema=False)
        with pytest.raises(ValueError, match="empty"):
            clf_non_strict._validate_model_schema([])

        with pytest.raises(ValueError, match="duplicate"):
            clf_non_strict._validate_model_schema(["ear_avg_mean", "ear_avg_mean"])

        with caplog.at_level(logging.WARNING):
            clf_non_strict._validate_model_schema(["ear_avg_mean"], artifact_version=None)
            clf_non_strict._validate_model_schema(["ear_avg_mean"], artifact_version=None)
        legacy_warnings = [rec for rec in caplog.records if "Legacy ML model" in rec.message]
        assert len(legacy_warnings) == 1

        caplog.clear()
        with caplog.at_level(logging.WARNING):
            clf_non_strict._schema_version_warned = False
            clf_non_strict._validate_model_schema(["ear_avg_mean"], artifact_version="0.0-mismatch")
        assert any("schema_version mismatch" in rec.message for rec in caplog.records)

        clf_strict = ImpairmentClassifier(strict_schema=True)
        with pytest.raises(ValueError, match="schema_version mismatch"):
            clf_strict._validate_model_schema(["ear_avg_mean"], artifact_version="0.0-mismatch")

    def test_non_strict_handles_joblib_load_value_error(self, tmp_path, monkeypatch, caplog):
        """strict_schema=False handles ValueError from joblib.load gracefully; strict_schema=True re-raises."""
        import logging
        import joblib

        bad_pickle = tmp_path / "corrupt.joblib"
        bad_pickle.write_bytes(b"corrupt")

        def fake_load(*args, **kwargs):
            raise ValueError("incompatible pickle format")

        monkeypatch.setattr(joblib, "load", fake_load)

        with caplog.at_level(logging.WARNING):
            clf = ImpairmentClassifier(model_path=str(bad_pickle), strict_schema=False)

        assert clf._ml_model is None
        assert any("Failed to load ML model" in rec.message for rec in caplog.records)

        with pytest.raises(ValueError, match="incompatible pickle format"):
            ImpairmentClassifier(model_path=str(bad_pickle), strict_schema=True)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
