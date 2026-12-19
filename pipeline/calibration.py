"""Personal baseline auto-calibration engine for driver monitoring.

Establishes driver-specific biometric baselines during the initial drive period (30-60 seconds)
to prevent false positives from natural anatomical variation (e.g. resting eyelid asymmetry,
monolid vs double eyelid morphology, natural facial chromaticity, and unique blink kinetics).

Baseline metrics tracked:
  - awake_ear_baseline: median EAR when eyes are open (non-blink)
  - resting_mar_baseline: median mouth aspect ratio when mouth is closed
  - blink_upstroke_baseline: median eyelid reopening velocity (EAR/s)
  - facial_flushing_baseline: median cheek chromaticity ratio R/((G+B)/2)
  - resting_asymmetry_baseline: median |EAR_left - EAR_right|
  - resting_head_pitch / roll: median natural seating posture
"""
from collections import deque
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
import logging
import os
from typing import Any, Deque, Dict, List, Optional
import numpy as np

from pipeline.feature_extractor import FrameFeatures

logger = logging.getLogger(__name__)
PROFILE_SCHEMA_VERSION: str = "1.0"

# ── Physiological Bounds for Alert Sober Adult Humans ──
# Awake resting open EAR naturally sits between 0.25 and 0.38 (median ~0.28).
# Involuntary levator palpebrae reopening velocity in sober humans is 1.80 to 3.50 EAR/s.
PHYSIOLOGICAL_EAR_MIN: float = 0.25
PHYSIOLOGICAL_EAR_MAX: float = 0.38
PHYSIOLOGICAL_BLINK_UP_MIN: float = 1.80
PHYSIOLOGICAL_BLINK_UP_MAX: float = 3.20
MAX_ALLOWABLE_ASYMMETRY: float = 0.05
DEFAULT_BLINK_UP_VEL: float = 2.5


@dataclass
class PersonalBaselines:
    """Calibrated biometric baseline parameters for an individual driver."""
    ear_baseline: float = 0.28
    mar_baseline: float = 0.15
    blink_upstroke_baseline: float = 2.5
    flushing_baseline: float = 1.35
    asymmetry_baseline: float = 0.0
    brow_ratio_baseline: float = 0.0
    head_pitch_baseline: float = 0.0
    head_roll_baseline: float = 0.0
    head_yaw_baseline: float = 0.0
    is_calibrated: bool = False
    samples_collected: int = 0
    duration_s: float = 0.0
    ingress_impairment_detected: bool = False
    ingress_reason: str = ""


class PersonalBaselineCalibrator:
    """Accumulates driver-specific biometric features over initial drive time to compute median baselines."""

    def __init__(self,
                 calibration_duration_sec: float = 45.0,
                 min_samples: int = 150,
                 fps: float = 30.0):
        """
        Args:
            calibration_duration_sec: Duration in seconds over which to accumulate baseline samples.
            min_samples: Minimum valid frame samples required before marking calibration as ready.
            fps: Expected video stream frame rate.
        """
        self.calibration_duration_sec = calibration_duration_sec
        self.min_samples = min_samples
        self.fps = fps
        self.PHYSIOLOGICAL_EAR_MIN = PHYSIOLOGICAL_EAR_MIN
        self.PHYSIOLOGICAL_BLINK_UP_MIN = PHYSIOLOGICAL_BLINK_UP_MIN
        self.PHYSIOLOGICAL_ASYMMETRY_MAX = MAX_ALLOWABLE_ASYMMETRY
        self.DEFAULT_BLINK_UP_VEL = DEFAULT_BLINK_UP_VEL

        max_history = int(calibration_duration_sec * fps * 1.5)
        self._ear_samples: Deque[float] = deque(maxlen=max_history)
        self._mar_samples: Deque[float] = deque(maxlen=max_history)
        self._blink_up_samples: Deque[float] = deque(maxlen=100)
        self._seen_blink_up_samples: Deque[float] = deque(maxlen=100)
        self._flushing_samples: Deque[float] = deque(maxlen=max_history)
        self._asymmetry_samples: Deque[float] = deque(maxlen=max_history)
        self._brow_samples: Deque[float] = deque(maxlen=max_history)
        self._pitch_samples: Deque[float] = deque(maxlen=max_history)
        self._roll_samples: Deque[float] = deque(maxlen=max_history)
        self._yaw_samples: Deque[float] = deque(maxlen=max_history)

        self._start_timestamp: Optional[float] = None
        self._last_timestamp: float = 0.0
        self._is_calibrated: bool = False
        self._frozen_baselines: Optional[PersonalBaselines] = None

    @property
    def _baselines(self) -> PersonalBaselines:
        """Property alias for current baselines."""
        return self.get_baselines()

    @property
    def is_calibrated(self) -> bool:
        """Returns True if the calibrator has finalized baseline estimates."""
        return self._is_calibrated

    @property
    def progress(self) -> float:
        """Calibration progress fraction from 0.0 to 1.0."""
        if self._is_calibrated:
            return 1.0
        if self._start_timestamp is None:
            return 0.0
        elapsed = max(0.0, self._last_timestamp - self._start_timestamp)
        time_ratio = min(1.0, elapsed / max(1.0, self.calibration_duration_sec))
        sample_ratio = min(1.0, len(self._ear_samples) / max(1, self.min_samples))
        return float(min(time_ratio, sample_ratio))

    def update(self, features: FrameFeatures) -> PersonalBaselines:
        """Ingest a single frame features object into the calibration buffer.

        Gated frames (imu_gated or not face_valid) are excluded to prevent corrupted samples.
        """
        if self._is_calibrated:
            return self._baselines

        if not features.face_valid or features.imu_gated:
            return self._baselines

        if self._start_timestamp is None:
            self._start_timestamp = features.timestamp
        self._last_timestamp = features.timestamp

        # Only accumulate open-eye EAR (exclude blinks and microsleeps)
        if features.ear_avg > 0.18 and not features.blink_detected:
            self._ear_samples.append(features.ear_avg)
            asym = abs(features.ear_left - features.ear_right)
            self._asymmetry_samples.append(asym)

        # Only accumulate resting MAR (exclude yawns and mouth open speech)
        if 0.02 < features.mar < 0.40 and not features.yawn_detected:
            self._mar_samples.append(features.mar)

        # Accumulate completed blink upstroke velocities (avoid duplicating held low-FPS values across non-blink frames)
        if features.blink_opening_velocity > 0.20:
            self._seen_blink_up_samples.append(features.blink_opening_velocity)
            if getattr(features, "blink_detected", False):
                self._blink_up_samples.append(features.blink_opening_velocity)

        # Accumulate valid RGB facial flushing ratios
        if features.flushing_valid and features.facial_flushing_ratio > 0.5:
            self._flushing_samples.append(features.facial_flushing_ratio)

        # Accumulate eyebrow elevation ratio (exclude active frontalis compensation and blinks)
        if features.brow_eye_distance_ratio > 0.05 and not features.frontalis_compensation_active and not features.blink_detected:
            self._brow_samples.append(features.brow_eye_distance_ratio)

        # Accumulate head pose
        self._pitch_samples.append(features.head_pitch)
        self._roll_samples.append(features.head_roll)
        self._yaw_samples.append(features.head_yaw)

        # Check if calibration criteria met
        elapsed = features.timestamp - self._start_timestamp
        if elapsed >= self.calibration_duration_sec and len(self._ear_samples) >= self.min_samples:
            self.finalize()

        return self._baselines

    def _compute_metrics(self) -> PersonalBaselines:
        """Compute baseline parameters with physiological sanity bounding and Drunk Ingress rejection."""
        has_min_ear = len(self._ear_samples) >= 30
        has_min_blink = len(self._blink_up_samples) >= 3

        raw_ear = float(np.median(self._ear_samples)) if self._ear_samples else 0.28
        raw_mar = float(np.median(self._mar_samples)) if self._mar_samples else 0.15

        if len(self._blink_up_samples) > 0:
            raw_blink_up = float(np.median(self._blink_up_samples))
        elif len(self._seen_blink_up_samples) > 0 and raw_ear < self.PHYSIOLOGICAL_EAR_MIN:
            raw_blink_up = float(np.median(self._seen_blink_up_samples))
        elif len(self._seen_blink_up_samples) > 0:
            raw_blink_up = float(np.median(self._seen_blink_up_samples))
        else:
            raw_blink_up = self.DEFAULT_BLINK_UP_VEL

        raw_flush = float(np.median(self._flushing_samples)) if self._flushing_samples else 1.35
        raw_asym = float(np.median(self._asymmetry_samples)) if self._asymmetry_samples else 0.0
        raw_brow = float(np.median(self._brow_samples)) if self._brow_samples else 0.0
        pitch_base = float(np.median(self._pitch_samples)) if self._pitch_samples else 0.0
        roll_base = float(np.median(self._roll_samples)) if self._roll_samples else 0.0
        yaw_base = float(np.median(self._yaw_samples)) if self._yaw_samples else 0.0

        # Check for Drunk Ingress: if driver enters with impaired open EAR or sluggish eyelid velocity
        ear_impaired = (raw_ear < self.PHYSIOLOGICAL_EAR_MIN)
        blink_impaired = (
            (len(self._blink_up_samples) >= 3 or len(self._seen_blink_up_samples) >= 3)
            and (raw_blink_up < self.PHYSIOLOGICAL_BLINK_UP_MIN)
        )
        ingress_flag = False
        reasons = []
        if (ear_impaired and blink_impaired) or (raw_ear < 0.21) or (raw_asym > self.PHYSIOLOGICAL_ASYMMETRY_MAX + 0.03):
            ingress_flag = True
            if ear_impaired and blink_impaired:
                reasons.append(
                    f"Resting open EAR {raw_ear:.3f} < {self.PHYSIOLOGICAL_EAR_MIN:.2f} and blink reopening {raw_blink_up:.2f} < {self.PHYSIOLOGICAL_BLINK_UP_MIN:.2f}"
                )
            elif raw_ear < 0.21:
                reasons.append(f"Severe ptosis: resting open EAR {raw_ear:.3f} < 0.21")
            elif raw_asym > self.PHYSIOLOGICAL_ASYMMETRY_MAX + 0.03:
                reasons.append(f"Severe facial/palpebral asymmetry {raw_asym:.3f} > {self.PHYSIOLOGICAL_ASYMMETRY_MAX + 0.03:.2f}")

        if ingress_flag:
            # Reject poisoned calibration: clamp/reset to conservative population sober baselines
            ear_base = 0.28
            blink_up_base = 2.5
            asym_base = min(raw_asym, MAX_ALLOWABLE_ASYMMETRY)
            ingress_reason = "DRUNK INGRESS DETECTED: " + "; ".join(reasons)
        else:
            # Clamp within plausible physiological limits
            ear_base = float(np.clip(raw_ear, PHYSIOLOGICAL_EAR_MIN, PHYSIOLOGICAL_EAR_MAX))
            blink_up_base = float(np.clip(raw_blink_up, PHYSIOLOGICAL_BLINK_UP_MIN, PHYSIOLOGICAL_BLINK_UP_MAX))
            asym_base = float(min(raw_asym, MAX_ALLOWABLE_ASYMMETRY))
            ingress_reason = ""

        elapsed = (self._last_timestamp - self._start_timestamp) if self._start_timestamp else 0.0

        return PersonalBaselines(
            ear_baseline=ear_base,
            mar_baseline=raw_mar,
            blink_upstroke_baseline=blink_up_base,
            flushing_baseline=raw_flush,
            asymmetry_baseline=asym_base,
            brow_ratio_baseline=raw_brow,
            head_pitch_baseline=pitch_base,
            head_roll_baseline=roll_base,
            head_yaw_baseline=yaw_base,
            is_calibrated=self._is_calibrated,
            samples_collected=len(self._ear_samples),
            duration_s=float(elapsed),
            ingress_impairment_detected=ingress_flag,
            ingress_reason=ingress_reason,
        )

    def finalize(self) -> PersonalBaselines:
        """Lock in calibration and calculate final baseline medians."""
        self._is_calibrated = True
        self._frozen_baselines = self._compute_metrics()
        self._frozen_baselines.is_calibrated = True
        return self._frozen_baselines

    def get_baselines(self) -> PersonalBaselines:
        """Return current baselines (or default baselines if calibration not yet complete)."""
        if self._frozen_baselines is not None:
            return self._frozen_baselines
        return self._compute_metrics()

    def apply_to(self, extractor: Any, classifier: Optional[Any] = None, pose_gate: Optional[Any] = None) -> None:
        """Inject calibrated personal baselines into FeatureExtractor, ImpairmentClassifier, and HeadPoseGate instances."""
        b = self.get_baselines()
        if hasattr(extractor, "sober_ear_baseline"):
            extractor.sober_ear_baseline = b.ear_baseline
        if hasattr(extractor, "sober_blink_up_baseline"):
            extractor.sober_blink_up_baseline = b.blink_upstroke_baseline
        if hasattr(extractor, "baseline_flushing"):
            extractor.baseline_flushing = b.flushing_baseline
        if b.brow_ratio_baseline > 0.0 and hasattr(extractor, "baseline_brow_ratio"):
            extractor.baseline_brow_ratio = b.brow_ratio_baseline

        if classifier is not None:
            if hasattr(classifier, "sober_ear"):
                classifier.sober_ear = b.ear_baseline
            if hasattr(classifier, "sober_blink_up"):
                classifier.sober_blink_up = b.blink_upstroke_baseline
            if hasattr(classifier, "baseline_asymmetry"):
                classifier.baseline_asymmetry = b.asymmetry_baseline
            if hasattr(classifier, "ingress_impairment_detected"):
                classifier.ingress_impairment_detected = b.ingress_impairment_detected
            if hasattr(classifier, "ingress_reason"):
                classifier.ingress_reason = b.ingress_reason
            classifier.pitch_baseline = b.head_pitch_baseline
            classifier.roll_baseline = b.head_roll_baseline

        if pose_gate is not None:
            pose_gate.pitch_offset = b.head_pitch_baseline
            pose_gate.yaw_offset = b.head_yaw_baseline
            pose_gate.roll_offset = b.head_roll_baseline

    def save_profile(
        self,
        filepath: str,
        driver_id: str = "default",
        force: bool = False,
    ) -> bool:
        """Persist verified sober personal baselines to a JSON profile on disk.

        Refuses to save if ``ingress_impairment_detected`` is True so an
        intoxicated driver cannot overwrite a clean sober profile.

        Returns:
            True if profile was written, False if skipped/refused.
        """
        b = self.get_baselines()
        if b.ingress_impairment_detected:
            logger.warning(
                "[Calibration] Refusing to save profile '%s': ingress impairment detected (%s)",
                driver_id,
                b.ingress_reason,
            )
            return False
        if not force and not (self._is_calibrated or b.samples_collected >= 30):
            logger.info(
                "[Calibration] Skipping profile save for '%s': insufficient samples (%d)",
                driver_id,
                b.samples_collected,
            )
            return False

        payload = {
            "schema_version": PROFILE_SCHEMA_VERSION,
            "driver_id": str(driver_id),
            "saved_at": datetime.now(timezone.utc).isoformat(),
            "baselines": asdict(b),
        }
        parent = os.path.dirname(os.path.abspath(filepath))
        if parent:
            os.makedirs(parent, exist_ok=True)
        tmp_path = f"{filepath}.tmp"
        with open(tmp_path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
        os.replace(tmp_path, filepath)
        logger.info("[Calibration] Saved sober baseline profile for '%s' to %s", driver_id, filepath)
        return True

    def load_profile(self, filepath: str) -> Optional[PersonalBaselines]:
        """Load a previously saved sober baseline profile from disk.

        Validates physiological bounds and rejects any profile flagged with
        ``ingress_impairment_detected=True``.
        """
        if not filepath or not os.path.exists(filepath):
            return None
        try:
            with open(filepath, "r", encoding="utf-8") as fh:
                payload = json.load(fh)
            if not isinstance(payload, dict) or not isinstance(payload.get("baselines"), dict):
                logger.warning("[Calibration] Invalid profile structure in %s", filepath)
                return None

            raw = payload["baselines"]
            if bool(raw.get("ingress_impairment_detected", False)):
                logger.warning("[Calibration] Rejecting poisoned profile in %s (ingress_impairment_detected=True)", filepath)
                return None

            ear_val = float(raw.get("ear_baseline", 0.28))
            blink_val = float(raw.get("blink_upstroke_baseline", DEFAULT_BLINK_UP_VEL))
            asym_val = float(raw.get("asymmetry_baseline", 0.0))
            if not np.isfinite(ear_val) or not np.isfinite(blink_val) or not np.isfinite(asym_val):
                logger.warning("[Calibration] Rejecting profile with non-finite baselines in %s", filepath)
                return None

            loaded = PersonalBaselines(
                ear_baseline=float(np.clip(ear_val, PHYSIOLOGICAL_EAR_MIN, PHYSIOLOGICAL_EAR_MAX)),
                mar_baseline=float(np.clip(float(raw.get("mar_baseline", 0.15)), 0.02, 0.45)),
                blink_upstroke_baseline=float(np.clip(blink_val, PHYSIOLOGICAL_BLINK_UP_MIN, PHYSIOLOGICAL_BLINK_UP_MAX)),
                flushing_baseline=float(np.clip(float(raw.get("flushing_baseline", 1.35)), 0.7, 2.5)),
                asymmetry_baseline=float(np.clip(asym_val, 0.0, MAX_ALLOWABLE_ASYMMETRY)),
                brow_ratio_baseline=float(max(0.0, float(raw.get("brow_ratio_baseline", 0.0)))),
                head_pitch_baseline=float(np.clip(float(raw.get("head_pitch_baseline", 0.0)), -25.0, 25.0)),
                head_roll_baseline=float(np.clip(float(raw.get("head_roll_baseline", 0.0)), -25.0, 25.0)),
                head_yaw_baseline=float(np.clip(float(raw.get("head_yaw_baseline", 0.0)), -25.0, 25.0)),
                is_calibrated=True,
                samples_collected=int(max(self.min_samples, int(raw.get("samples_collected", self.min_samples)))),
                duration_s=float(max(self.calibration_duration_sec, float(raw.get("duration_s", self.calibration_duration_sec)))),
                ingress_impairment_detected=False,
                ingress_reason="",
            )
            self._frozen_baselines = loaded
            self._is_calibrated = True
            logger.info(
                "[Calibration] Loaded sober baseline profile '%s' from %s (EAR=%.3f, blink_up=%.2f)",
                payload.get("driver_id", "default"),
                filepath,
                loaded.ear_baseline,
                loaded.blink_upstroke_baseline,
            )
            return loaded
        except Exception as exc:
            logger.warning("[Calibration] Failed to load profile from %s: %s", filepath, exc)
            return None
