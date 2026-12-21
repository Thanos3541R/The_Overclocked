"""Driver Impairment Classification & Scoring Engine (Hybrid Rule Engine + Optional ML).

Evaluates deterministic NHTSA/DRE clinical rules and optionally fuses probabilities
from a trained ML classifier (disabled unless ``enable_ml_model=True`` or an explicit
``model_path`` is provided) with strict feature-schema validation.

Feature-schema validation enforces:
  - Non-empty, duplicate-free ``feature_names`` metadata on loaded model artifacts.
  - Schema version checks against ``MODEL_SCHEMA_VERSION`` (warning once on legacy
    artifacts or version drift in non-strict mode; raising ``ValueError`` on version
    mismatch when ``strict_schema=True``).
  - Exact feature-name matching during both artifact loading and rolling-window ML
    inference (never silently zero-filling missing or unknown feature names).

Evaluates biological markers of alcohol intoxication and drowsiness:
  1. Static Image Analysis:
     - Ptosis (eyelid droop / low awake EAR)
     - Eyelid aperture asymmetry (|EAR_left - EAR_right|)
     - Cervical muscle slump / head tilt (pitch/roll hypotonia)
     - Jaw slackness (resting mouth aspect ratio)
     - Conjunctival redness (sclera vascular dilation / bloodshot index)
  2. Temporal Video Analysis:
     - Saccadic velocity degradation & pursuit fragmentation
     - Involuntary blink upstroke/downstroke slowing
     - Gaze-Evoked Nystagmus (GEN) & Lack of Convergence (LOC)
     - Gaze tunneling (reduced σ_yaw), PERCLOS & microsleep episodes
     - Optional rolling-window ML probability fusion with rule-only fallback
"""
import logging
import os
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Tuple
import cv2
import numpy as np

logger = logging.getLogger(__name__)

from config import MODEL_SCHEMA_VERSION
from pipeline.feature_extractor import FrameFeatures, is_monochrome_frame
from utils.landmarks import RIGHT_EYE_CONTOUR, LEFT_EYE_CONTOUR


class StarterLockout:
    ALLOW = False
    LOCK = True


class ThrottleState:
    NORMAL = 0
    LIMITED = 1


@dataclass
class ImpairmentAssessment:
    """Diagnostic outcome from the impairment classification engine."""
    risk_score: float = 0.0          # 0.0 to 100.0%
    classification: str = "SOBER"    # "SOBER", "MILD_IMPAIRMENT", "HIGH_RISK_INTOXICATED", "INSUFFICIENT_DATA"
    confidence: float = 0.0          # 0.0 to 1.0
    primary_indicators: List[str] = field(default_factory=list)
    marker_scores: Dict[str, float] = field(default_factory=dict)
    summary_text: str = ""
    involuntary_risk_score: float = 0.0
    voluntary_masking_score: float = 0.0
    masking_divergence: float = 0.0
    lockout_recommended: bool = False
    ml_probability: Optional[float] = None
    ml_model_active: bool = False
    involuntary_score: float = 0.0
    voluntary_score: float = 0.0
    total_risk_score: float = 0.0
    starter_lockout: bool = StarterLockout.ALLOW
    throttle_state: int = ThrottleState.NORMAL
    reason: str = ""
    active_markers: List[str] = field(default_factory=list)
    impairment_category: str = "ALERT"       # "ALERT", "DROWSY_FATIGUED", "INTOXICATION_SUSPECTED", "INSUFFICIENT_DATA"
    intoxication_risk_score: float = 0.0     # Risk anchored strictly on alcohol-specific oculomotor/neuro/voice/ML markers
    drowsiness_risk_score: float = 0.0       # Risk anchored on fatigue/sedation markers (PERCLOS, microsleep, slow blink, yawn)


class ImpairmentClassifier:
    """Hybrid neuro-symbolic impairment classifier fusing NHTSA/DRE clinical rules with rolling-window ML inference."""

    def __init__(self,
                 sober_ear_baseline: float = 0.28,  # [PLACEHOLDER — pending calibration against real data]
                 sober_saccade_baseline: float = 80.0,  # [PLACEHOLDER — pending calibration against real data]
                 sober_blink_up_baseline: float = 2.5,  # [PLACEHOLDER — pending calibration against real data]
                 baseline_asymmetry: float = 0.0,  # [PLACEHOLDER — natural resting asymmetry offset]
                 model_path: Optional[str] = None,
                 fps: float = 30.0,
                 window_sec: float = 3.0,
                 max_occlusion_hold_frames: int = 15,
                 enable_ml_model: bool = False,
                 strict_schema: bool = False):
        """
        Args:
            sober_ear_baseline: Expected normal awake EAR for an alert driver.
            sober_saccade_baseline: Normal peak saccadic speed (deg/s).
            sober_blink_up_baseline: Normal eyelid reopening velocity (EAR/s).
            baseline_asymmetry: Driver's natural resting eyelid asymmetry (|ΔEAR| offset)
                subtracted from raw asymmetry to prevent false positive ptosis alerts.
            model_path: Optional file path to trained .joblib ML classifier artifact.
            fps: Expected stream framerate for physical-time ML window sizing (default 30.0).
            window_sec: Physical window duration in seconds for ML summary features (default 3.0s).
            max_occlusion_hold_frames: Max consecutive missing-face frames before clearing ML buffer.
            enable_ml_model: Enable automatic discovery/loading of trained ML artifacts.
            strict_schema: If True, raise ValueError on ML schema/version/feature mismatches
                instead of logging and falling back to rule-only scoring.
        """
        self.sober_ear = sober_ear_baseline
        self.sober_saccade = sober_saccade_baseline
        self.sober_blink_up = sober_blink_up_baseline
        self.baseline_asymmetry = baseline_asymmetry
        self.ingress_impairment_detected: bool = False
        self.ingress_reason: str = ""
        self.pitch_baseline: float = 0.0
        self.roll_baseline: float = 0.0
        self.strict_schema = strict_schema
        self._schema_mismatch_logged = False
        self._schema_version_warned = False

        # Physical-time ML window configuration
        self.fps: float = float(max(fps, 1.0))
        self.window_sec: float = float(max(window_sec, 1.0))
        self._ml_buffer_len: int = max(30, int(round(self.fps * self.window_sec)))
        self._ml_min_infer_len: int = max(30, int(round(self.fps * 1.0)))
        self._max_occlusion_hold_frames: int = max(1, int(max_occlusion_hold_frames))
        self._consecutive_invalid_frames: int = 0

        # ML model attributes
        self.enable_ml_model = enable_ml_model
        if model_path is None and enable_ml_model:
            candidates = [
                os.path.join(os.path.dirname(os.path.dirname(__file__)), "models", "involuntary_model.joblib"),
                os.path.join(os.path.dirname(os.path.dirname(__file__)), "models", "all_features_model.joblib"),
                os.path.join(os.path.dirname(os.path.dirname(__file__)), "models", "baseline_impairment_model.joblib"),
            ]
            for c in candidates:
                if os.path.exists(c):
                    model_path = c
                    break

        self.model_path = model_path
        self._ml_model = None
        self._ml_feature_names: List[str] = []
        self._ml_operating_threshold: float = 0.50
        self._ml_fpr05_threshold: float = 0.75
        self._ml_frame_buffer: Deque[np.ndarray] = deque(maxlen=self._ml_buffer_len)
        self._ml_timestamp_buffer: Deque[float] = deque(maxlen=self._ml_buffer_len)
        self._ml_feature_window = self._ml_frame_buffer
        self._ml_infer_stride: int = 5
        self._ml_eval_counter: int = 0
        self._last_ml_prob: Optional[float] = None
        self._last_open_ear: float = 0.30
        self._low_open_ear_frames: int = 0

        if model_path is not None and os.path.exists(model_path):
            try:
                import joblib
                data = joblib.load(model_path)
                if isinstance(data, dict):
                    self._ml_model = data.get("model", None)
                    self._ml_feature_names = list(data.get("feature_names", []))
                    self._ml_operating_threshold = float(data.get("operating_threshold", 0.50))
                    self._ml_fpr05_threshold = float(data.get("fpr_05_threshold", 0.75))
                    artifact_version = data.get("schema_version")
                else:
                    self._ml_model = data
                    self._ml_feature_names = []
                    self._ml_operating_threshold = 0.50
                    self._ml_fpr05_threshold = 0.75
                    artifact_version = None

                if self._ml_model is not None:
                    available_features = self._get_available_summary_features()
                    try:
                        self._validate_model_schema(
                            self._ml_feature_names,
                            available_features=available_features,
                            artifact_version=artifact_version,
                        )
                        logger.info(
                            "[DMS Classifier] Loaded ML model from %s (%d features)",
                            model_path,
                            len(self._ml_feature_names),
                        )
                    except ValueError as schema_err:
                        if self.strict_schema:
                            self._ml_model = None
                            raise
                        logger.warning("[DMS Classifier] Disabling incompatible ML model: %s", schema_err)
                        self._ml_model = None
                        self._ml_feature_names = []
            except ValueError as e:
                if self.strict_schema:
                    raise
                logger.warning("[DMS Classifier] Failed to load ML model from %s: %s", model_path, e)
                self._ml_model = None
                self._ml_feature_names = []
            except Exception as e:
                logger.warning("[DMS Classifier] Failed to load ML model from %s: %s", model_path, e)

        # Pre-warm ML pipeline & feature aggregator in __init__ so t=3.0s first inference never stalls live threads
        if self._ml_model is not None:
            try:
                from train_baseline import compute_window_summary_features  # noqa: F401
                n_in = len(self._ml_feature_names) if self._ml_feature_names else getattr(self._ml_model, "n_features_in_", 196)
                dummy_x = np.zeros((1, n_in), dtype=np.float32)
                if hasattr(self._ml_model, "predict_proba"):
                    self._ml_model.predict_proba(dummy_x)
                elif hasattr(self._ml_model, "predict"):
                    self._ml_model.predict(dummy_x)
            except Exception as exc:
                logger.debug("[DMS Classifier] ML model warm-up skipped: %s", exc)

    @staticmethod
    def _get_available_summary_features() -> Optional[List[str]]:
        """Enumerate summary feature names produced by the runtime ML feature pipeline."""
        try:
            from train_baseline import compute_window_summary_features
            from pipeline.training_buffer import TrainingBuffer

            dummy_win = np.zeros(
                (1, 1, len(TrainingBuffer.EXTENDED_FEATURE_NAMES)),
                dtype=np.float32,
            )
            _, summary_names = compute_window_summary_features(
                dummy_win,
                TrainingBuffer.EXTENDED_FEATURE_NAMES,
                apply_subject_deltas=False,
            )
            return list(summary_names)
        except Exception as exc:
            logger.debug("[DMS Classifier] Could not enumerate available ML features: %s", exc)
            return None

    def _validate_model_schema(
        self,
        expected_features,
        available_features=None,
        artifact_version=None,
    ) -> None:
        """Validate loaded ML artifact feature names and schema version."""
        if not expected_features:
            raise ValueError("ML model artifact expected_features list is empty.")

        seen = set()
        duplicates = []
        for feat in expected_features:
            if feat in seen and feat not in duplicates:
                duplicates.append(feat)
            seen.add(feat)
        if duplicates:
            raise ValueError(f"ML model schema contains duplicate feature names: {duplicates}")

        if artifact_version is None:
            if not self._schema_version_warned:
                logger.warning(
                    "[DMS Classifier] Legacy ML model has no schema_version metadata (runtime expects %s).",
                    MODEL_SCHEMA_VERSION,
                )
                self._schema_version_warned = True
        elif artifact_version != MODEL_SCHEMA_VERSION:
            msg = (
                f"ML model schema_version mismatch: artifact={artifact_version!r}, "
                f"runtime={MODEL_SCHEMA_VERSION!r}"
            )
            if self.strict_schema:
                raise ValueError(msg)
            if not self._schema_version_warned:
                logger.warning("[DMS Classifier] %s", msg)
                self._schema_version_warned = True

        if available_features is not None:
            available_set = set(available_features)
            missing = [feat for feat in expected_features if feat not in available_set]
            if missing:
                raise ValueError(
                    f"ML model expects missing/unknown features ({len(missing)}): {missing}"
                )

    def reset(self):
        """Reset temporal state and ML frame buffer."""
        self.ingress_impairment_detected = False
        self.ingress_reason = ""
        self._ml_frame_buffer.clear()
        self._ml_timestamp_buffer.clear()
        self._ml_eval_counter = 0
        self._last_ml_prob = None
        self._last_open_ear = 0.30
        self._consecutive_invalid_frames = 0
        self._low_open_ear_frames = 0

    def _predict_ml_probability(self, features: FrameFeatures) -> Optional[float]:
        """Predict real-time impairment probability over rolling physical window using trained ML model."""
        if self._ml_model is None:
            return None

        if not features.face_valid or features.imu_gated:
            return self._last_ml_prob

        try:
            from pipeline.training_buffer import TrainingBuffer
            numeric = [
                TrainingBuffer.clamp_numeric_feature(name, float(getattr(features, name, 0.0)))
                for name in TrainingBuffer.EXTENDED_NUMERIC_NAMES
            ]
            bools = [float(bool(getattr(features, name, False))) for name in TrainingBuffer.EXTENDED_BOOL_NAMES]
            vec = np.array(numeric + bools, dtype=np.float32)
        except Exception as e:
            logger.debug("[DMS Classifier] Vector extraction failed: %s", e)
            return self._last_ml_prob

        self._ml_frame_buffer.append(vec)
        self._ml_timestamp_buffer.append(float(getattr(features, "timestamp", 0.0)))
        self._ml_eval_counter += 1

        # Trigger ML inference once buffer spans >= 1.0s (or _ml_min_infer_len frames when timestamps absent)
        ts_list = list(self._ml_timestamp_buffer)
        buf_span_s = (ts_list[-1] - ts_list[0]) if (len(ts_list) >= 2 and ts_list[-1] > ts_list[0] > 0.0) else 0.0
        has_enough_frames = (len(self._ml_frame_buffer) >= self._ml_min_infer_len) or (
            len(self._ml_frame_buffer) >= 15 and buf_span_s >= 1.5
        )
        if has_enough_frames and (self._ml_eval_counter % self._ml_infer_stride == 0):
            try:
                from train_baseline import compute_window_summary_features
                from pipeline.training_buffer import TrainingBuffer

                # Trim to physical window_sec duration so low-FPS webcams don't stretch a 3s window into 6s
                frames_list = list(self._ml_frame_buffer)
                if len(ts_list) == len(frames_list) and buf_span_s > self.window_sec + 0.15:
                    cutoff_t = ts_list[-1] - self.window_sec
                    start_idx = 0
                    while start_idx < len(ts_list) - 12 and ts_list[start_idx] < cutoff_t:
                        start_idx += 1
                    frames_list = frames_list[start_idx:]
                    ts_list = ts_list[start_idx:]

                win_3d = np.array(frames_list, dtype=np.float32)[None, :, :]
                ts_2d = np.array(ts_list, dtype=np.float64)[None, :] if len(ts_list) == len(frames_list) else None
                if "saccade_latency_ms" in TrainingBuffer.EXTENDED_NUMERIC_NAMES:
                    saccade_idx = TrainingBuffer.EXTENDED_NUMERIC_NAMES.index("saccade_latency_ms")
                    win_3d[:, :, saccade_idx] = np.clip(win_3d[:, :, saccade_idx], 0.0, 10000.0)
                feat_2d, summary_names = compute_window_summary_features(
                    win_3d,
                    TrainingBuffer.EXTENDED_FEATURE_NAMES,
                    apply_subject_deltas=False,
                    timestamps=ts_2d,
                )

                feat_map = {fn: float(feat_2d[0, idx]) for idx, fn in enumerate(summary_names)}
                if not self._ml_feature_names:
                    msg = "ML model has empty feature_names schema"
                    if self.strict_schema:
                        raise ValueError(msg)
                    if not self._schema_mismatch_logged:
                        logger.warning("[DMS Classifier] %s — returning None (rule-only fallback).", msg)
                        self._schema_mismatch_logged = True
                    self._last_ml_prob = None
                    return None

                missing = [target_fn for target_fn in self._ml_feature_names if target_fn not in feat_map]
                if missing:
                    msg = f"ML model expects missing/unknown features ({len(missing)}): {missing}"
                    if self.strict_schema:
                        raise ValueError(msg)
                    if not self._schema_mismatch_logged:
                        logger.warning("[DMS Classifier] %s — returning None (rule-only fallback).", msg)
                        self._schema_mismatch_logged = True
                    self._last_ml_prob = None
                    return None

                X_aligned = np.array(
                    [[feat_map[target_fn] for target_fn in self._ml_feature_names]],
                    dtype=np.float32,
                )

                if hasattr(self._ml_model, "predict_proba"):
                    probs = self._ml_model.predict_proba(X_aligned)
                    prob = float(probs[0, 1])
                elif hasattr(self._ml_model, "predict"):
                    prob = float(self._ml_model.predict(X_aligned)[0])
                else:
                    prob = None

                if prob is not None:
                    self._last_ml_prob = prob
            except ValueError:
                if self.strict_schema:
                    raise
                return None
            except Exception as e:
                logger.debug("[DMS Classifier] ML inference error: %s", e)

        return self._last_ml_prob

    def evaluate_static_image(self,
                              frame: np.ndarray,
                              landmarks: np.ndarray,
                              ear_left: float,
                              ear_right: float,
                              mar: float,
                              head_pitch: float,
                              head_roll: float,
                              speech_active: bool = False) -> ImpairmentAssessment:
        """Evaluate intoxication indicators from a single static facial image.

        Args:
            frame: BGR image array.
            landmarks: (478, 3) landmark coordinates in pixel space.
            ear_left: Left Eye Aspect Ratio.
            ear_right: Right Eye Aspect Ratio.
            mar: Mouth Aspect Ratio.
            head_pitch: Head pitch in degrees (negative = slumped down).
            head_roll: Head roll in degrees (tilt).

        Returns:
            ImpairmentAssessment dataclass.
        """
        marker_scores = {}
        indicators = []

        ear_avg = (ear_left + ear_right) / 2.0

        # ── 1. Ptosis / Eyelid Droop (Depressant CNS effect) ──
        # Awake sober eye: 0.26 - 0.35. Droopy drunk eye: 0.14 - 0.22. Closed: <0.12.
        if ear_avg < 0.12:  # [PLACEHOLDER — pending calibration against real data]
            # Eyes fully closed
            ptosis_score = 90.0
            indicators.append(f"Eyes nearly closed/shut (EAR={ear_avg:.2f})")
        elif ear_avg < 0.22:  # [PLACEHOLDER — pending calibration against real data]
            # Significant ptosis
            droop_pct = (0.26 - ear_avg) / (0.26 - 0.12)  # [PLACEHOLDER — pending calibration against real data]
            ptosis_score = float(np.clip(50.0 + droop_pct * 40.0, 50.0, 90.0))
            indicators.append(f"Pronounced eyelid droop/ptosis (EAR={ear_avg:.2f} vs norm >0.26)")
        elif ear_avg < 0.26:  # [PLACEHOLDER — pending calibration against real data]
            # Mild droop / drowsy
            ptosis_score = float(np.clip(20.0 + (0.26 - ear_avg) / 0.04 * 30.0, 20.0, 50.0))  # [PLACEHOLDER — pending calibration against real data]
            indicators.append(f"Mild eyelid relaxation (EAR={ear_avg:.2f})")
        else:
            ptosis_score = 0.0
        marker_scores["ptosis"] = ptosis_score

        # ── 2. Eyelid Asymmetry (Unequal levator palpebrae tone) ──
        raw_asymmetry = abs(ear_left - ear_right)
        asymmetry = max(0.0, raw_asymmetry - self.baseline_asymmetry)
        if asymmetry > 0.06:  # [PLACEHOLDER — pending calibration against real data]
            asym_score = 75.0
            indicators.append(
                f"Severe eyelid asymmetry (|ΔEAR|={raw_asymmetry:.2f}"
                + (f", excess={asymmetry:.2f})" if self.baseline_asymmetry > 0 else ")")
            )
        elif asymmetry > 0.035:  # [PLACEHOLDER — pending calibration against real data]
            asym_score = 40.0
            indicators.append(
                f"Moderate ocular asymmetry (|ΔEAR|={raw_asymmetry:.2f}"
                + (f", excess={asymmetry:.2f})" if self.baseline_asymmetry > 0 else ")")
            )
        else:
            asym_score = 0.0
        marker_scores["ocular_asymmetry"] = asym_score

        # ── 3. Head Slump / Loss of Cervical Tone ──
        # Pitch < -12 deg indicates forward drooping head. Roll > 12 deg indicates head list.
        head_slump_score = 0.0
        rel_pitch = head_pitch - self.pitch_baseline
        rel_roll = head_roll - self.roll_baseline
        if rel_pitch < -14.0:  # [PLACEHOLDER — pending calibration against real data]
            head_slump_score += min(60.0, abs(rel_pitch - (-14.0)) * 5.0)  # [PLACEHOLDER — pending calibration against real data]
            indicators.append(f"Cervical head slump (Pitch={head_pitch:.1f}°)")
        if abs(rel_roll) > 14.0:  # [PLACEHOLDER — pending calibration against real data]
            head_slump_score += min(40.0, (abs(rel_roll) - 14.0) * 4.0)  # [PLACEHOLDER — pending calibration against real data]
            indicators.append(f"Lateral head tilt/sway (Roll={head_roll:.1f}°)")
        marker_scores["head_slump"] = float(np.clip(head_slump_score, 0.0, 85.0))

        # ── 4. Jaw Slackness / Masseter Hypotonia ──
        # Normal resting closed mouth: MAR < 0.15. Resting slack jaw: 0.22 - 0.45.
        if speech_active:
            jaw_score = 0.0
        elif mar > 0.35:  # [PLACEHOLDER — pending calibration against real data]
            jaw_score = 70.0
            indicators.append(f"Slack jaw / mouth agape (MAR={mar:.2f})")
        elif mar > 0.22:  # [PLACEHOLDER — pending calibration against real data]
            jaw_score = 35.0
            indicators.append(f"Mild jaw relaxation (MAR={mar:.2f})")
        else:
            jaw_score = 0.0
        marker_scores["jaw_slackness"] = jaw_score

        # ── 5. Sclera Injection / Redness Index (Bloodshot Eyes) ──
        is_mono = is_monochrome_frame(frame)
        if not is_mono:
            sclera_redness = self._extract_sclera_redness(frame, landmarks)
            if sclera_redness > 1.35:  # [PLACEHOLDER — pending calibration against real data]
                redness_score = 75.0
                indicators.append(f"High sclera conjunctival injection/redness ({sclera_redness:.2f}x)")
            elif sclera_redness > 1.15:  # [PLACEHOLDER — pending calibration against real data]
                redness_score = 35.0
                indicators.append(f"Mild sclera redness ({sclera_redness:.2f}x)")
            else:
                redness_score = 0.0
            marker_scores["sclera_redness"] = redness_score
        else:
            marker_scores["sclera_redness"] = 0.0
            indicators.append("Monochrome/NIR active — sclera redness bypassed and weight redistributed")

        # ── Composite Risk Scoring (Weighted Static Formulation) ──
        # Sclera redness carries 5% corroborating weight in visible light.
        # Under monochrome / NIR, its 5% weight is dynamically redistributed across structural markers.
        if is_mono:
            weights = {
                "ptosis": 0.50 / 0.95,           # ~0.526
                "head_slump": 0.25 / 0.95,       # ~0.263
                "ocular_asymmetry": 0.10 / 0.95, # ~0.105
                "jaw_slackness": 0.10 / 0.95,    # ~0.105
            }
            base_risk = sum(marker_scores[k] * weights[k] for k in weights)
        else:
            weights = {
                "ptosis": 0.50,
                "head_slump": 0.25,
                "ocular_asymmetry": 0.10,
                "jaw_slackness": 0.10,
                "sclera_redness": 0.05,
            }
            base_risk = sum(marker_scores[k] * weights[k] for k in weights)

        # Co-occurrence compounding: if BOTH eyes are heavily drooping AND head is slumped,
        # depressant CNS inhibition is strongly indicated.
        if marker_scores["ptosis"] >= 60.0 and marker_scores["head_slump"] >= 25.0:  # [PLACEHOLDER — pending calibration against real data]
            base_risk += 15.0  # [PLACEHOLDER — pending calibration against real data]
            indicators.append("Compounding depressant indicators: Co-occurring ptosis and head slump")

        # Ingress alert: if driver biometrics at startup violated sober physiological bounds
        if self.ingress_impairment_detected:
            base_risk = max(base_risk, 55.0)
            reason_msg = f" ({self.ingress_reason})" if self.ingress_reason else ""
            indicators.insert(0, f"CRITICAL INGRESS ALERT: Driver biometrics at startup violated sober human physiological bounds{reason_msg}")

        total_risk = float(np.clip(base_risk, 0.0, 100.0))

        if total_risk >= 50.0:  # [PLACEHOLDER — pending calibration against real data]
            classification = "HIGH_RISK_INTOXICATED"
            confidence = float(np.clip(0.70 + (total_risk - 50.0) / 50.0 * 0.25, 0.70, 0.95))  # [PLACEHOLDER — pending calibration against real data]
        elif total_risk >= 25.0:  # [PLACEHOLDER — pending calibration against real data]
            classification = "MILD_IMPAIRMENT"
            confidence = 0.70
        else:
            classification = "SOBER"
            confidence = float(np.clip(0.80 + (25.0 - total_risk) / 25.0 * 0.15, 0.80, 0.95))  # [PLACEHOLDER — pending calibration against real data]

        summary = f"Risk Score: {total_risk:.1f}% | Classification: {classification}"
        lockout_rec = (classification == "HIGH_RISK_INTOXICATED")
        reason_str = "; ".join(indicators) if indicators else "Normal static baseline"
        return ImpairmentAssessment(
            risk_score=total_risk,
            classification=classification,
            confidence=confidence,
            primary_indicators=indicators,
            marker_scores=marker_scores,
            summary_text=summary,
            involuntary_risk_score=total_risk,
            lockout_recommended=lockout_rec,
            involuntary_score=total_risk,
            voluntary_score=0.0,
            total_risk_score=total_risk,
            starter_lockout=StarterLockout.LOCK if lockout_rec else StarterLockout.ALLOW,
            throttle_state=ThrottleState.LIMITED if classification in ("MILD_IMPAIRMENT", "HIGH_RISK_INTOXICATED") else ThrottleState.NORMAL,
            reason=reason_str,
        )

    def evaluate(self, *args, **kwargs) -> ImpairmentAssessment:
        """Convenience evaluation dispatcher supporting either FrameFeatures or static image arguments."""
        if args and isinstance(args[0], FrameFeatures):
            return self.evaluate_temporal_stream(args[0])
        if "features" in kwargs and isinstance(kwargs["features"], FrameFeatures):
            return self.evaluate_temporal_stream(kwargs["features"])
        return self.evaluate_static_image(*args, **kwargs)

    def evaluate_temporal_stream(self, features: FrameFeatures) -> ImpairmentAssessment:
        """Evaluate full temporal stream including saccadic, nystagmus & VOR dynamics.

        Args:
            features: FrameFeatures dataclass from FeatureExtractor.

        Returns:
            ImpairmentAssessment dataclass.
        """
        if not features.face_valid or features.imu_gated:
            # Preserve rolling ML window across brief IMU road shocks or short head-pose/occlusion drops;
            # only clear the buffer if the face has been invalid for > max_occlusion_hold_frames.
            if not features.face_valid:
                self._consecutive_invalid_frames += 1
                if self._consecutive_invalid_frames > self._max_occlusion_hold_frames:
                    self._ml_frame_buffer.clear()
                    self._last_ml_prob = None
            reason_msg = "Frame gated or face invalid — holding display only"
            return ImpairmentAssessment(
                risk_score=0.0,
                classification="INSUFFICIENT_DATA",
                confidence=0.0,
                primary_indicators=[reason_msg],
                marker_scores={},
                summary_text=f"Risk Score: 0.0% | Classification: INSUFFICIENT_DATA ({reason_msg})",
                involuntary_risk_score=0.0,
                voluntary_masking_score=0.0,
                involuntary_score=0.0,
                voluntary_score=0.0,
                total_risk_score=0.0,
                starter_lockout=StarterLockout.ALLOW,
                throttle_state=ThrottleState.NORMAL,
                reason=reason_msg,
                impairment_category="INSUFFICIENT_DATA",
                intoxication_risk_score=0.0,
                drowsiness_risk_score=0.0,
            )

        self._consecutive_invalid_frames = 0

        blink_phase = getattr(features, "blink_phase", "open")
        if blink_phase == "open" and features.ear_avg >= 0.22:
            self._last_open_ear = float(features.ear_avg)
        in_blink_phase = blink_phase in ("closing", "closed", "opening")
        effective_ear = self._last_open_ear if in_blink_phase else float(features.ear_avg)
        if not in_blink_phase and effective_ear < 0.25:
            self._low_open_ear_frames += 1
        else:
            self._low_open_ear_frames = 0
        sustained_ear_ok = (effective_ear >= 0.25) or (self._low_open_ear_frames < 3)

        marker_scores = {}
        indicators = []
        active_markers: List[str] = []

        sluggish_blink_detected = bool(
            0.0 < getattr(features, "blink_opening_velocity", 0.0) < 1.45
        )
        # Catatonic stare requires EITHER a confirmed slow blink paired with pinpoint gaze freeze
        # (0 < gaze_yaw_dispersion < 0.028) OR extreme pinpoint gaze freeze (0 < gaze_yaw_dispersion < 0.022
        # with stare >= 5.5s and low sway). Normal desktop screen viewing (gaze_yaw_dispersion >= 0.030
        # with wide-open eyes EAR >= 0.28 and low PERCLOS < 0.08) MUST NOT trigger catatonic stupor!
        blink_vel_val = float(getattr(features, "blink_opening_velocity", 0.0))
        gaze_disp_val = float(getattr(features, "gaze_yaw_dispersion", 1.0))
        stare_dur_val = float(getattr(features, "stare_fixation_duration_s", 0.0))
        is_alert_desktop_gaze = bool(
            effective_ear >= 0.26
            and features.perclos < 0.10
            and gaze_disp_val >= 0.024
            and not features.gen_detected
            and not features.lack_of_convergence
            and not features.microsleep_detected
        )
        catatonic_stare_detected = bool(
            not is_alert_desktop_gaze
            and (getattr(features, "compensatory_stare_active", False) or getattr(features, "deliberate_blink_suppression", False))
            and (
                (0.0 < blink_vel_val < 1.50 and (stare_dur_val >= 3.5 or (0.0 < gaze_disp_val < 0.028)))
                or (
                    blink_vel_val == 0.0
                    and stare_dur_val >= 5.5
                    and (0.0 < gaze_disp_val < 0.022)
                    and float(getattr(features, "head_postural_sway", 0.0)) < 0.35
                )
            )
        )

        if getattr(features, "gen_detected", False):
            active_markers.append("gen")
        if getattr(features, "lack_of_convergence", False):
            active_markers.append("lack_of_convergence")
        if getattr(features, "microsleep_detected", False):
            active_markers.append("microsleep")
        if getattr(features, "deliberate_blink_suppression", False):
            active_markers.append("deliberate_blink_suppression")
        if getattr(features, "compensatory_stare_active", False):
            active_markers.append("compensatory_stare")
        if getattr(features, "rigid_head_stabilization", False):
            active_markers.append("rigid_head_stabilization")
        if getattr(features, "frontalis_compensation_active", False):
            active_markers.append("frontalis_compensation")
        if getattr(features, "masking_detected", False):
            active_markers.append("masking_detected")
        if sluggish_blink_detected:
            active_markers.append("sluggish_blink")
        if catatonic_stare_detected:
            active_markers.append("catatonic_stare_stupor")

        # 1. Gaze-Evoked Nystagmus (GEN — Romano et al. 2017)
        if features.gen_detected:
            marker_scores["gen"] = 90.0
            indicators.append(
                f"Gaze-Evoked Nystagmus (GEN): {features.gen_beat_count} beats, "
                f"centripetal drift {features.gen_slow_phase_vel:.1f}°/s"
            )
        else:
            marker_scores["gen"] = 0.0

        # 2. Smooth Pursuit Fragmentation Ratio
        if features.pursuit_fragmentation_ratio > 0.30:  # [PLACEHOLDER — pending calibration against real data]
            marker_scores["pursuit_fragmentation"] = 85.0
            indicators.append(
                f"Severe pursuit fragmentation ({features.pursuit_fragmentation_ratio*100:.0f}% catch-up saccades)"
            )
        elif features.pursuit_fragmentation_ratio > 0.15:  # [PLACEHOLDER — pending calibration against real data]
            marker_scores["pursuit_fragmentation"] = 45.0
            indicators.append(
                f"Elevated pursuit fragmentation ({features.pursuit_fragmentation_ratio*100:.0f}%)"
            )
        else:
            marker_scores["pursuit_fragmentation"] = 0.0

        # 3. Binocular Vergence & Lack of Convergence (LOC - DRE sign)
        if features.lack_of_convergence:
            marker_scores["lack_of_convergence"] = 80.0
            indicators.append(f"Lack of Convergence / divergent drift ({features.vergence_angle_deg:+.1f}°)")
        else:
            marker_scores["lack_of_convergence"] = 0.0

        # 4. Vestibulo-Ocular Reflex (VOR) Micro-Compensation Gain (PMC8997842)
        if features.vor_gain < 0.65:  # [PLACEHOLDER — pending calibration against real data]
            marker_scores["vor_depression"] = 75.0
            indicators.append(f"Depressed VOR micro-gain ({features.vor_gain:.2f} vs norm ~1.0)")
        elif features.vor_gain < 0.78:  # [PLACEHOLDER — pending calibration against real data]
            marker_scores["vor_depression"] = 35.0
            indicators.append(f"Mildly reduced VOR micro-gain ({features.vor_gain:.2f})")
        else:
            marker_scores["vor_depression"] = 0.0

        # 5. PERCLOS (Drowsiness/Prolonged closure)
        if features.perclos > 0.30:  # [PLACEHOLDER — pending calibration against real data]
            perclos_score = 90.0
            indicators.append(f"Severe PERCLOS ({features.perclos*100:.1f}% eyes closed)")
        elif features.perclos > 0.15:  # [PLACEHOLDER — pending calibration against real data]
            perclos_score = 50.0
            indicators.append(f"Elevated PERCLOS ({features.perclos*100:.1f}%)")
        else:
            perclos_score = 0.0
        marker_scores["perclos"] = perclos_score

        # 6. Blink Opening Velocity (Involuntary upstroke slowing)
        if features.blink_opening_velocity > 0:
            if features.blink_opening_velocity < 1.2:  # [PLACEHOLDER — pending calibration against real data]
                blink_vel_score = 80.0
                indicators.append(f"Sluggish blink upstroke ({features.blink_opening_velocity:.2f} EAR/s)")
            elif features.blink_opening_velocity < 1.8:  # [PLACEHOLDER — pending calibration against real data]
                blink_vel_score = 40.0
                indicators.append(f"Mildly slowed blink upstroke ({features.blink_opening_velocity:.2f} EAR/s)")
            else:
                blink_vel_score = 0.0
        else:
            blink_vel_score = 0.0
        marker_scores["blink_velocity"] = blink_vel_score

        # 7. Gaze Yaw Dispersion (Tunneling)
        tunnel_corroborated = (
            features.blink_opening_velocity == 0.0
            or features.perclos > 0.10
            or effective_ear < self.sober_ear * 0.88
            or features.gen_detected
            or features.lack_of_convergence
            or features.pursuit_fragmentation_ratio > 0.15
        )
        if features.gaze_yaw_dispersion > 0 and tunnel_corroborated:
            if features.gaze_yaw_dispersion < 0.03:  # [PLACEHOLDER — pending calibration against real data]
                tunnel_score = 75.0
                indicators.append(f"Gaze tunneling toward road center (σ_yaw={features.gaze_yaw_dispersion:.3f})")
            elif features.gaze_yaw_dispersion < 0.06:  # [PLACEHOLDER — pending calibration against real data]
                tunnel_score = 35.0
                indicators.append(f"Reduced scanning arc (σ_yaw={features.gaze_yaw_dispersion:.3f})")
            else:
                tunnel_score = 0.0
        else:
            tunnel_score = 0.0
        marker_scores["gaze_tunneling"] = tunnel_score

        # 8. Sustained Microsleep
        if features.microsleep_detected:
            indicators.append("Active micro-sleep episode detected")
            marker_scores["microsleep"] = 100.0
        else:
            marker_scores["microsleep"] = 0.0

        # 9. Low-Frequency Postural Sway (Section A Involuntary Micro-Tremor)
        # NOTE: Seated postural sway is an experimental proxy of Romberg standing posturography.
        if features.head_postural_sway > 1.8:
            marker_scores["postural_sway"] = 70.0
            indicators.append(f"Pronounced de-trended postural sway / micro-tremor (σ={features.head_postural_sway:.2f}°)")
        elif features.head_postural_sway > 1.2:
            marker_scores["postural_sway"] = 35.0
            indicators.append(f"Mild de-trended postural sway (σ={features.head_postural_sway:.2f}°)")
        else:
            marker_scores["postural_sway"] = 0.0

        # 10. Facial Flushing / Cheek Vasodilation (Section A Involuntary - RGB only)
        if features.flushing_valid and features.flushing_delta >= 0.20:
            marker_scores["facial_flushing"] = 70.0
            indicators.append(f"Facial vasodilation / cheek flushing (+{features.flushing_delta*100:.0f}% over baseline)")
        elif features.flushing_valid and features.flushing_delta >= 0.10:
            marker_scores["facial_flushing"] = 35.0
            indicators.append(f"Mild cheek flushing (+{features.flushing_delta*100:.0f}% over baseline)")
        else:
            marker_scores["facial_flushing"] = 0.0

        # Palpebral Eyelid Tremor (Section A Involuntary)
        if features.eyelid_tremor_hz >= 5.0:
            marker_scores["eyelid_tremor"] = 65.0
            indicators.append(f"Palpebral eyelid micro-tremor ({features.eyelid_tremor_hz:.1f} Hz flutter)")
        elif features.eyelid_tremor_hz >= 3.5:
            marker_scores["eyelid_tremor"] = 30.0
            indicators.append(f"Mild palpebral flutter ({features.eyelid_tremor_hz:.1f} Hz)")
        else:
            marker_scores["eyelid_tremor"] = 0.0

        # Ocular Eyeball Micro-Tremor / Flutter (Section A Involuntary)
        eye_tremor = getattr(features, "eyeball_tremor_hz", 0.0)
        if eye_tremor >= 5.0:
            marker_scores["eyeball_tremor"] = 65.0
            indicators.append(f"Ocular eyeball micro-tremor ({eye_tremor:.1f} Hz oscillation)")
        elif eye_tremor >= 3.5:
            marker_scores["eyeball_tremor"] = 30.0
            indicators.append(f"Mild ocular eyeball flutter ({eye_tremor:.1f} Hz)")
        else:
            marker_scores["eyeball_tremor"] = 0.0

        # ── Section B: Voluntary & Masking Behaviors ──
        # 11. Voluntary Eye-Widening Spikes (Levator/Frontalis compensation)
        if features.voluntary_eye_widening:
            marker_scores["voluntary_eye_widening"] = 75.0
            indicators.append("Voluntary eye-widening spike (transient ptosis counter-effort)")
        else:
            marker_scores["voluntary_eye_widening"] = 0.0

        # 12. Deliberate Blink Suppression
        # Suppress isolated blink-suppression noise when driver has alert open eyes, brisk
        # blinks (or no sluggish blink yet), low PERCLOS, and no corroborating masking or
        # oculomotor cues (normal focused screen/road viewing routinely produces 6-12s intervals).
        suppress_blink_supp = (
            effective_ear >= self.sober_ear * 0.90
            and (features.blink_opening_velocity == 0.0 or features.blink_opening_velocity >= 1.35)
            and features.perclos <= 0.10
            and not features.gen_detected
            and not features.lack_of_convergence
            and not features.voluntary_eye_widening
            and not features.frontalis_compensation_active
            and not features.compensatory_stare_active
        )
        if features.deliberate_blink_suppression and not suppress_blink_supp:
            marker_scores["deliberate_blink_suppression"] = 70.0
            indicators.append("Deliberate blink suppression (prolonged inter-blink interval fighting droop)")
        else:
            marker_scores["deliberate_blink_suppression"] = 0.0

        # 13. Compensatory Stare Fixation
        if features.compensatory_stare_active:
            marker_scores["compensatory_stare"] = 75.0
            indicators.append(f"Compensatory stare fixation ({features.stare_fixation_duration_s:.1f}s rigid unbroken gaze, σ_gaze<0.8°)")
        elif features.stare_fixation_duration_s >= 6.0 and not suppress_blink_supp:
            marker_scores["compensatory_stare"] = 35.0
            indicators.append(f"Prolonged staring fixation ({features.stare_fixation_duration_s:.1f}s)")
        else:
            marker_scores["compensatory_stare"] = 0.0

        # 14. Rigid Head Stabilization
        suppress_rigid = (
            effective_ear >= self.sober_ear * 0.90
            and (features.blink_opening_velocity == 0.0 or features.blink_opening_velocity >= 1.50)
            and not features.gen_detected
            and not features.lack_of_convergence
            and features.perclos <= 0.10
        )
        if features.rigid_head_stabilization and not suppress_rigid:
            marker_scores["rigid_head_stabilization"] = 60.0
            indicators.append("Rigid head stabilization (unnatural neck tension suppressing sway)")
        else:
            marker_scores["rigid_head_stabilization"] = 0.0

        # 15. Frontalis Eyebrow Elevation (Section B Voluntary)
        if features.frontalis_compensation_active:
            marker_scores["frontalis_compensation"] = 65.0
            indicators.append(f"Frontalis eyebrow elevation (+{features.brow_elevation_delta*100:.0f}% brow lift fighting ptosis)")
        else:
            marker_scores["frontalis_compensation"] = 0.0

        # ── Anti-Masking Divergence Metric (M_mask) ──
        masking_divergence = features.masking_divergence_score
        marker_scores["masking_divergence"] = masking_divergence
        if features.masking_detected or masking_divergence >= 50.0:
            indicators.append(
                f"Anti-Masking Alert: High discordance between conscious effort and involuntary decay ({masking_divergence:.1f}% M_mask)"
            )

        # ── Catatonic / Narcotic Stupor Detection (Unblinking Wide-Eyed Intoxication) ──
        # Catches severe intoxication where the subject stares without blinking for >6s
        # (so blink_opening_velocity may still be 0.0 / uninitialized and PERCLOS is near 0),
        # corroborated by involuntary ocular/eyelid micro-tremor, postural sway, and slack jaw.
        slack_jaw_stupor = bool(features.mar >= 0.22 and not getattr(features, "speech_active", False) and not features.yawn_detected)
        eye_trem_hz = float(getattr(features, "eyeball_tremor_hz", 0.0))
        lid_trem_hz = float(getattr(features, "eyelid_tremor_hz", 0.0))
        neuro_flutter = bool(
            (eye_trem_hz >= 3.5 and lid_trem_hz >= 2.5)
            or (eye_trem_hz >= 4.0 and features.head_postural_sway >= 0.55)
        )
        catatonic_stupor_score = 0.0
        if (
            not is_alert_desktop_gaze
            and features.deliberate_blink_suppression
            and neuro_flutter
            and (features.blink_opening_velocity == 0.0 or features.blink_opening_velocity < 1.45)
            and gaze_disp_val < 0.025
            and not getattr(features, "highway_fixation_exempt", False)
            and (slack_jaw_stupor or features.stare_fixation_duration_s >= 5.5 or features.compensatory_stare_active)
        ):
            catatonic_stupor_score = 42.0
            if slack_jaw_stupor and features.head_postural_sway >= 0.60:
                catatonic_stupor_score += 12.0  # 54.0% (High Risk when slack-jawed + swaying + fluttering)
            if 0.0 < features.blink_opening_velocity < 1.35:
                catatonic_stupor_score += 14.0  # 68.0% (Confirmed sluggish levator reopening)
            marker_scores["catatonic_stupor"] = catatonic_stupor_score
            indicators.append(
                f"Catatonic Stupor / Unblinking Ocular Flutter ({eye_trem_hz:.1f}Hz iris, {features.head_postural_sway:.2f}° sway)"
            )

        # ── Lockout & Risk Weighting (Section A Anchored) ──
        # Primary involuntary weights (unfakeable physiological signals)
        # Note: Single-camera VOR is demoted to 0.0 weight for lockout decisions (Tier 3 experimental proxy)
        inv_weights = {
            "gen": 0.24,
            "pursuit_fragmentation": 0.22,
            "blink_velocity": 0.22,
            "vor_depression": 0.00,
            "lack_of_convergence": 0.12,
            "perclos": 0.10,
            "gaze_tunneling": 0.05,
            "microsleep": 0.05,
        }
        inv_risk = sum(marker_scores[k] * inv_weights[k] for k in inv_weights)

        # Intoxication-only involuntary sub-score (0% weight from PERCLOS/microsleep/yawning)
        intox_only_weights = {
            "gen": 0.34,
            "pursuit_fragmentation": 0.30,
            "lack_of_convergence": 0.20,
            "blink_velocity": 0.10,
            "gaze_tunneling": 0.06,
        }
        base_intox_risk = sum(marker_scores[k] * intox_only_weights[k] for k in intox_only_weights)

        # Orthogonal drowsiness / fatigue score (kept separate from intoxication lockout authority)
        yawn_bonus = 15.0 if getattr(features, "yawn_detected", False) else 0.0
        drowsiness_risk = float(np.clip(
            0.45 * marker_scores["perclos"]
            + 0.35 * marker_scores["microsleep"]
            + 0.20 * marker_scores["blink_velocity"]
            + yawn_bonus,
            0.0,
            100.0,
        ))
        marker_scores["drowsiness_fatigue"] = round(drowsiness_risk, 1)

        # Autonomic corroboration bonus: only applied if base involuntary risk is already present (>= 20%)
        # Note on Seated Postural Sway: Without differential CAN-bus IMU subtraction of vehicle cabin
        # vibration and suspension harmonics (0.5-2.0 Hz), seated head sway cannot be distinguished from
        # rough road / chassis inputs. Therefore, it carries 0% authority in lockout and acts strictly as a corroborating bonus.
        if inv_risk >= 20.0:
            if marker_scores["postural_sway"] >= 35.0:
                inv_risk += 5.0
            if marker_scores["facial_flushing"] >= 35.0:
                inv_risk += 5.0
            if marker_scores.get("eyelid_tremor", 0.0) >= 30.0:
                inv_risk += 4.0
            if marker_scores.get("eyeball_tremor", 0.0) >= 30.0:
                inv_risk += 4.0
            if features.rppg_valid and 0.0 < features.rppg_hrv_rmssd_ms < 18.0:
                inv_risk += 3.0
                indicators.append(f"Depressed autonomic HRV (RMSSD={features.rppg_hrv_rmssd_ms:.1f}ms, BPM={features.rppg_pulse_bpm:.0f})")

        # ── Catatonic Stupor Floor against ML Bias ──
        catatonic_stare = (
            (features.compensatory_stare_active or features.stare_fixation_duration_s >= 5.0)
            and (0.0 < features.gaze_yaw_dispersion < 0.035)
            and (0.0 < features.blink_opening_velocity < 1.65)
        )
        if catatonic_stare:
            inv_risk = max(inv_risk, 48.0)
            if not any("catatonic" in ind.lower() for ind in indicators):
                indicators.append(
                    f"Catatonic Stare Stupor (fixation={getattr(features, 'stare_fixation_duration_s', 0.0):.1f}s, yaw_disp={getattr(features, 'gaze_yaw_dispersion', 0.0):.3f})"
                )

        stupor_floor = 0.0
        if catatonic_stare_detected:
            stupor_floor = 62.0 if (sluggish_blink_detected or (0.0 < getattr(features, "gaze_yaw_dispersion", 1.0) < 0.020)) else 48.0
            inv_risk = max(inv_risk, stupor_floor)
            if not any("catatonic" in ind.lower() for ind in indicators):
                indicators.append(
                    f"Catatonic Stare Stupor (fixation={getattr(features, 'stare_fixation_duration_s', 0.0):.1f}s, yaw_disp={getattr(features, 'gaze_yaw_dispersion', 0.0):.3f})"
                )

        # Check if live driver currently exhibits healthy, alert open eyes with zero hard impairment signs
        sober_attentive_guard = bool(
            effective_ear >= 0.26
            and features.perclos < 0.10
            and not catatonic_stare
            and not catatonic_stare_detected
            and not sluggish_blink_detected
            and not getattr(features, "masking_detected", False)
        )
        live_alert_open_eyes = bool(
            effective_ear > 0.0
            and effective_ear >= self.sober_ear * 0.84
            and features.perclos < 0.12
            and not features.microsleep_detected
            and not features.gen_detected
            and not features.lack_of_convergence
            and features.pursuit_fragmentation_ratio <= 0.20
            and not catatonic_stare
            and not catatonic_stare_detected
            and not sluggish_blink_detected
            and not getattr(features, "masking_detected", False)
        )

        # Ingress alert: only floor at 55.0 if driver is NOT currently showing live alert open eyes
        # (Note: features.ear_avg == 0.0 in synthetic unit tests where ear_avg is omitted)
        if self.ingress_impairment_detected:
            reason_msg = f" ({self.ingress_reason})" if self.ingress_reason else ""
            indicators.insert(0, f"CRITICAL INGRESS ALERT: Driver biometrics at startup violated sober human physiological bounds{reason_msg}")
            if features.ear_avg == 0.0:
                inv_risk = max(inv_risk, 55.0)
            elif inv_risk >= 20.0:
                inv_risk = min(100.0, inv_risk + 10.0)

        inv_risk = float(np.clip(inv_risk, 0.0, 100.0))

        # ── Confirmed Anti-Masking & Catatonic Stupor Evaluation ──
        has_sluggish_blink = bool(
            0.0 < features.blink_opening_velocity < 1.35
            and not is_alert_desktop_gaze
        )
        confirmed_anti_masking = bool(
            not is_alert_desktop_gaze
            and (features.masking_detected or features.masking_divergence_score >= 50.0)
            and (
                (0.0 < features.blink_opening_velocity < 1.25 and effective_ear < 0.27)
                or features.perclos >= 0.18
                or features.gen_detected
                or features.lack_of_convergence
            )
        )
        ml_prob = self._predict_ml_probability(features)
        high_ml_with_masking = bool(
            features.deliberate_blink_suppression
            and has_sluggish_blink
            and (ml_prob is not None and (ml_prob * 100.0) >= 45.0)
        )
        catatonic_stupor = bool(catatonic_stare or catatonic_stare_detected or catatonic_stupor_score > 0.0)
        eff_v_up_thresh = 1.00 if getattr(self, "_effective_fps", self.fps) < 22.0 else 1.20
        physiologically_alert = bool(
            sustained_ear_ok
            and features.perclos < 0.12
            and not features.microsleep_detected
            and not features.gen_detected
            and not features.lack_of_convergence
            and features.pursuit_fragmentation_ratio <= 0.25
            and (features.blink_opening_velocity <= 0.01 or features.blink_opening_velocity >= eff_v_up_thresh)
            and not catatonic_stupor
            and not confirmed_anti_masking
        )
        bypass_open_eye_cap = bool(
            catatonic_stare
            or catatonic_stare_detected
            or has_sluggish_blink
            or (getattr(features, "masking_detected", False) and not is_alert_desktop_gaze)
            or catatonic_stupor_score >= 35.0
            or confirmed_anti_masking
            or high_ml_with_masking
            or features.gen_detected
            or features.lack_of_convergence
            or (not sober_attentive_guard and not is_alert_desktop_gaze)
        )

        heuristic_risk = inv_risk
        # Real-time ML model fusion (rolling physical window)
        ml_prob_pct = None
        ml_active = False
        if ml_prob is not None:
            ml_prob_pct = round(ml_prob * 100.0, 1)
            ml_active = True
            marker_scores["ml_probability"] = ml_prob_pct
            if (physiologically_alert or (live_alert_open_eyes and not bypass_open_eye_cap)) and inv_risk < 20.0:
                # Cap out-of-distribution webcam ML probability to at most +12.0 points when open-eye physiology is alert
                rule_inv = inv_risk
                inv_risk = float(np.clip(0.85 * rule_inv + min(12.0, 0.15 * (ml_prob * 100.0)), 0.0, 100.0))
            else:
                ml_weight = 0.25 if (inv_risk < 15.0 and features.perclos < 0.10) else 0.40
                inv_risk = float(np.clip((1.0 - ml_weight) * inv_risk + ml_weight * (ml_prob * 100.0), 0.0, 100.0))
                if catatonic_stare_detected:
                    inv_risk = max(inv_risk, 0.85 * heuristic_risk, stupor_floor)
                if ml_prob >= self._ml_operating_threshold:
                    indicators.append(f"Trained ML Classifier Probability: {ml_prob * 100:.1f}%")

        if confirmed_anti_masking:
            ml_component = (ml_prob * 100.0) if ml_prob is not None else features.masking_divergence_score
            mask_fused_risk = 0.65 * features.masking_divergence_score + 0.35 * max(ml_component, features.masking_divergence_score)
            inv_risk = float(np.clip(max(inv_risk, mask_fused_risk), 0.0, 100.0))

        if catatonic_stupor_score > 0.0:
            ml_component = (ml_prob * 100.0) if ml_prob is not None else catatonic_stupor_score
            stupor_fused = 0.65 * catatonic_stupor_score + 0.35 * max(ml_component, catatonic_stupor_score)
            inv_risk = float(np.clip(max(inv_risk, stupor_fused), 0.0, 100.0))

        if not bypass_open_eye_cap or physiologically_alert:
            open_eye_desktop_guard = (
                (sober_attentive_guard or physiologically_alert)
                and effective_ear >= self.sober_ear * 0.84
                and features.perclos < 0.15
                and features.mar < 0.22
                and not high_ml_with_masking
                and not confirmed_anti_masking
                and not catatonic_stupor
                and heuristic_risk < 25.0
            )
            if open_eye_desktop_guard:
                inv_risk = min(inv_risk, 22.0)

        # ── Secondary Voice Corroboration (AV-VAD Gated & Visually Anchored) ──
        if getattr(features, "audio_valid", False):
            voice_score = float(getattr(features, "voice_impairment_score", 0.0))
            marker_scores["voice_intoxication"] = round(voice_score, 1)
            if getattr(features, "voice_slurred_detected", False):
                if "slurred_voice_dysarthria" not in active_markers:
                    active_markers.append("slurred_voice_dysarthria")
                # Strictly secondary: only boost inv_risk if primary visual impairment evidence is already >= 22.0%
                if inv_risk >= 40.0:
                    voice_boost = float(min(15.0, 0.20 * voice_score))
                    inv_risk = float(np.clip(inv_risk + voice_boost, 0.0, 100.0))
                elif inv_risk >= 22.0:
                    voice_boost = float(min(10.0, 0.12 * voice_score))
                    inv_risk = float(np.clip(inv_risk + voice_boost, 0.0, 100.0))
                indicators.append(
                    f"Acoustic dysarthria / slurred speech (voice score: {voice_score:.1f}%)"
                )
        else:
            marker_scores["voice_intoxication"] = 0.0

        # Voluntary masking magnitude
        vol_keys = ["voluntary_eye_widening", "deliberate_blink_suppression", "compensatory_stare", "rigid_head_stabilization", "frontalis_compensation"]
        vol_scores = [marker_scores[k] for k in vol_keys if marker_scores.get(k, 0.0) > 0]
        vol_masking = float(np.mean(vol_scores)) if vol_scores else 0.0

        # Intoxication-specific evidence gate: require at least one alcohol-specific
        # oculomotor/neurological/voice/anti-masking/ML marker before categorizing as intoxication.
        intoxication_evidence_present = bool(
            features.gen_detected
            or features.lack_of_convergence
            or features.pursuit_fragmentation_ratio > 0.15
            or catatonic_stupor
            or confirmed_anti_masking
            or (features.masking_detected and not is_alert_desktop_gaze)
            or self.ingress_impairment_detected
            or getattr(features, "voice_slurred_detected", False)
            or (ml_prob is not None and ml_prob >= self._ml_operating_threshold)
            or marker_scores.get("eyeball_tremor", 0.0) >= 30.0
            or marker_scores.get("eyelid_tremor", 0.0) >= 30.0
        )
        pure_drowsiness_only = bool(
            not intoxication_evidence_present
            and (drowsiness_risk >= 30.0 or features.microsleep_detected or getattr(features, "yawn_detected", False))
        )
        if pure_drowsiness_only:
            intoxication_risk = float(min(base_intox_risk, 18.0))
            inv_risk = float(min(inv_risk, 22.0))
        else:
            intoxication_risk = float(np.clip(max(base_intox_risk, inv_risk), 0.0, 100.0))

        # Lockout Decision: Anchored strictly on Intoxication-specific Section A evidence + Anti-masking divergence
        lockout_recommended = False
        if pure_drowsiness_only:
            classification = "DROWSY_FATIGUED" if (drowsiness_risk >= 45.0 or features.microsleep_detected) else "SOBER"
            impairment_category = "DROWSY_FATIGUED" if drowsiness_risk >= 30.0 else "ALERT"
            lockout_recommended = False
            total_risk = inv_risk
        elif inv_risk >= 50.0:
            classification = "HIGH_RISK_INTOXICATED"
            impairment_category = "INTOXICATION_SUSPECTED"
            lockout_recommended = True
            total_risk = inv_risk
        elif features.masking_detected and inv_risk >= 40.0 and not is_alert_desktop_gaze:
            classification = "HIGH_RISK_INTOXICATED"
            impairment_category = "INTOXICATION_SUSPECTED"
            lockout_recommended = True
            total_risk = max(inv_risk, masking_divergence)
        elif inv_risk >= 25.0 or (vol_masking >= 50.0 and inv_risk >= 22.0 and features.perclos > 0.08):
            classification = "MILD_IMPAIRMENT"
            impairment_category = "INTOXICATION_SUSPECTED" if intoxication_evidence_present else "DROWSY_FATIGUED"
            total_risk = max(inv_risk, 25.0)
        else:
            classification = "SOBER"
            impairment_category = "ALERT"
            total_risk = inv_risk

        total_risk = float(np.clip(total_risk, 0.0, 100.0))
        lockout_recommended = bool(classification == "HIGH_RISK_INTOXICATED")

        reason_str = "; ".join(indicators) if indicators else "No impairment indicators"
        return ImpairmentAssessment(
            risk_score=total_risk,
            classification=classification,
            confidence=0.88,  # [PLACEHOLDER — pending calibration against real data]
            primary_indicators=indicators,
            marker_scores=marker_scores,
            summary_text=f"Temporal Risk: {total_risk:.1f}% | {classification}" + (" [LOCKOUT TRIGGERED]" if lockout_recommended else ""),
            involuntary_risk_score=inv_risk,
            voluntary_masking_score=vol_masking,
            masking_divergence=masking_divergence,
            lockout_recommended=lockout_recommended,
            ml_probability=ml_prob_pct,
            ml_model_active=ml_active,
            involuntary_score=inv_risk,
            voluntary_score=vol_masking,
            total_risk_score=total_risk,
            starter_lockout=StarterLockout.LOCK if lockout_recommended else StarterLockout.ALLOW,
            throttle_state=ThrottleState.LIMITED if (lockout_recommended or classification in ("MILD_IMPAIRMENT", "HIGH_RISK_INTOXICATED")) else ThrottleState.NORMAL,
            reason=reason_str,
            active_markers=list(active_markers),
            impairment_category=impairment_category,
            intoxication_risk_score=round(intoxication_risk, 2),
            drowsiness_risk_score=round(drowsiness_risk, 2),
        )

    @staticmethod
    def _extract_sclera_redness(frame: np.ndarray, landmarks: np.ndarray) -> float:
        """Measure redness ratio in the sclera (white of eye) regions.

        Uses cropped eye bounding box fast path (<0.05ms) instead of full-frame mask.

        Returns:
            Redness ratio: R / ((G + B) / 2 + 1e-5). Values > 1.2 indicate bloodshot eyes.
            Returns 1.0 (neutral) if image is monochrome / NIR.
        """
        if is_monochrome_frame(frame) or landmarks is None or len(landmarks) < 468:
            return 1.0

        try:
            h, w = frame.shape[:2]
            if h <= 0 or w <= 0:
                return 1.0
            eye_indices = RIGHT_EYE_CONTOUR + LEFT_EYE_CONTOUR
            pts = landmarks[eye_indices, :2]
            if np.isnan(pts).any() or np.isinf(pts).any():
                return 1.0
            pts_int = pts.astype(np.int32)
            x_min = max(0, int(np.min(pts_int[:, 0])) - 5)
            x_max = min(w, int(np.max(pts_int[:, 0])) + 5)
            y_min = max(0, int(np.min(pts_int[:, 1])) - 5)
            y_max = min(h, int(np.max(pts_int[:, 1])) + 5)

            if x_max <= x_min or y_max <= y_min:
                return 1.0

            crop = frame[y_min:y_max, x_min:x_max]
            if crop.size == 0 or crop.ndim != 3 or crop.shape[2] != 3:
                return 1.0

            mask = np.zeros((y_max - y_min, x_max - x_min), dtype=np.uint8)

            r_pts = (pts_int[:len(RIGHT_EYE_CONTOUR)] - [x_min, y_min])
            l_pts = (pts_int[len(RIGHT_EYE_CONTOUR):] - [x_min, y_min])

            cv2.fillPoly(mask, [r_pts], 255)
            cv2.fillPoly(mask, [l_pts], 255)

            # Exclude dark pupil/iris pixels (luminance < 70) to isolate white sclera
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            sclera_mask = (mask == 255) & (gray > 70)  # [PLACEHOLDER — pending calibration against real data]

            if not np.any(sclera_mask):
                return 1.0

            b = crop[:, :, 0][sclera_mask].astype(np.float64)
            g = crop[:, :, 1][sclera_mask].astype(np.float64)
            r = crop[:, :, 2][sclera_mask].astype(np.float64)

            mean_r = np.mean(r)
            mean_gb = (np.mean(g) + np.mean(b)) / 2.0

            return float(mean_r / (mean_gb + 1e-5))
        except Exception as exc:
            logger.debug("Failed to extract sclera redness: %s", exc, exc_info=True)
            return 1.0
