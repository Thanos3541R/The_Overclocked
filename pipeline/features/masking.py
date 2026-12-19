"""Voluntary masking & anti-masking divergence (M_mask) biomarker methods (Section B)."""
import logging
from typing import Any, Tuple
import numpy as np

from utils.landmarks import LEFT_EYEBROW_ARCH, RIGHT_EYEBROW_ARCH

logger = logging.getLogger(__name__)


class AntiMaskingMixin:
    """Mixin providing voluntary masking and anti-masking divergence methods for FeatureExtractor."""

    def _compute_voluntary_eye_widening(
        self,
        ear_avg: float,
        timestamp: float,
        frontalis_compensation_active: bool = False,
        head_yaw: float = 0.0,
    ) -> bool:
        """Detect voluntary eye-widening spikes (Section B)."""
        self._ear_time_history.append((timestamp, ear_avg))
        cutoff = timestamp - 3.5
        recent = [e for t, e in self._ear_time_history if t >= cutoff]

        if abs(head_yaw) >= 20.0:
            return False

        widening_threshold = max(0.36, getattr(self, "_open_ear_baseline", self.sober_ear_baseline) * 1.22)
        if ear_avg > widening_threshold:
            if recent and (min(recent) < 0.24 or (ear_avg - min(recent)) > 0.08):
                return True
            if frontalis_compensation_active and recent and min(recent) < 0.24:
                return True

        return False

    def _compute_anti_masking_signals(
        self,
        ear_avg: float,
        timestamp: float,
        frontalis_compensation_active: bool = False,
        head_yaw: float = 0.0,
    ) -> bool:
        """Alias for voluntary eye-widening and anti-masking detection."""
        return self._compute_voluntary_eye_widening(
            ear_avg, timestamp, frontalis_compensation_active=frontalis_compensation_active, head_yaw=head_yaw
        )

    def _compute_deliberate_blink_suppression(self, blink_detected: bool, ear_avg: float, timestamp: float) -> bool:
        """Detect deliberate blink suppression (Section B)."""
        if self._last_blink_time <= 0.0:
            self._last_blink_time = timestamp

        if blink_detected:
            self._last_blink_time = timestamp
            return False

        if ear_avg >= self.blink_threshold:
            interval = timestamp - self._last_blink_time
            return bool(interval >= 6.0 and timestamp >= 6.0)

        return False

    def _compute_fixation_stare(
        self,
        avg_iris_x: float,
        avg_iris_y: float,
        saccade_detected: bool,
        blink_detected: bool,
        timestamp: float,
    ) -> Tuple[float, bool]:
        """Track compensatory staring fixation duration and spatial variance (Section B)."""
        if self._stare_start_time is None or self._stare_anchor_x is None or self._stare_anchor_y is None:
            self._stare_start_time = timestamp
            self._stare_anchor_x = avg_iris_x
            self._stare_anchor_y = avg_iris_y
            self._stare_iris_samples.clear()
            self._stare_iris_samples.append((avg_iris_x, avg_iris_y))
            self._highway_fixation_exempt = False
            return (0.0, False)

        drift_deg = np.sqrt(
            ((avg_iris_x - self._stare_anchor_x) * self.deg_per_iris_unit) ** 2
            + ((avg_iris_y - self._stare_anchor_y) * self.deg_per_iris_unit) ** 2
        )

        if saccade_detected or blink_detected or drift_deg > 2.5:
            self._stare_start_time = timestamp
            self._stare_anchor_x = avg_iris_x
            self._stare_anchor_y = avg_iris_y
            self._stare_iris_samples.clear()
            self._stare_iris_samples.append((avg_iris_x, avg_iris_y))
            self._highway_fixation_exempt = False
            return (0.0, False)

        self._stare_iris_samples.append((avg_iris_x, avg_iris_y))
        duration = float(timestamp - self._stare_start_time)

        compensatory_stare = False
        if duration >= 6.0 and len(self._stare_iris_samples) >= 15:
            xs = [x for x, _ in self._stare_iris_samples]
            ys = [y for _, y in self._stare_iris_samples]
            sigma_deg = float(np.sqrt(np.std(xs) ** 2 + np.std(ys) ** 2) * self.deg_per_iris_unit)
            if 0.15 <= sigma_deg < 0.8 and self._last_blink_opening_vel >= 1.8:
                compensatory_stare = False
                self._highway_fixation_exempt = True
            else:
                compensatory_stare = bool(sigma_deg < 0.8)
                self._highway_fixation_exempt = False
        else:
            self._highway_fixation_exempt = False

        return (duration, compensatory_stare)

    def _compute_brow_micromotion(
        self,
        landmarks: np.ndarray,
        ear_avg: float,
        head_pitch: float = 0.0,
    ) -> Tuple[float, float, bool]:
        """Compute vertical eyebrow-to-canthus ratio, delta, and frontalis activation."""
        if landmarks is None or len(landmarks) < 337 or np.isnan(landmarks).any():
            return (0.0, 0.0, False)

        try:
            w_r = float(np.linalg.norm(landmarks[133, :2] - landmarks[33, :2]))
            w_l = float(np.linalg.norm(landmarks[263, :2] - landmarks[362, :2]))
            if w_r < 1e-4 or w_l < 1e-4:
                return (0.0, 0.0, False)

            eye_r_y = float(0.5 * (landmarks[33, 1] + landmarks[133, 1]))
            eye_l_y = float(0.5 * (landmarks[263, 1] + landmarks[362, 1]))
            brow_r_y = float(np.mean(landmarks[RIGHT_EYEBROW_ARCH, 1]))
            brow_l_y = float(np.mean(landmarks[LEFT_EYEBROW_ARCH, 1]))

            if brow_r_y <= 1.0 and brow_l_y <= 1.0:
                return (0.0, 0.0, False)

            ratio_r = (eye_r_y - brow_r_y) / w_r
            ratio_l = (eye_l_y - brow_l_y) / w_l
            raw_ratio = float(0.5 * (ratio_r + ratio_l))

            raw_ratio = float(raw_ratio * (1.0 + 0.006 * np.clip(head_pitch, -20.0, 20.0)))

            self._brow_frame_count = getattr(self, "_brow_frame_count", 0) + 1

            if not getattr(self, "_brow_initialized", False) or self._smoothed_brow_ratio <= 0.0:
                self._smoothed_brow_ratio = raw_ratio
                self._brow_initialized = True
            else:
                self._smoothed_brow_ratio = float(0.80 * self._smoothed_brow_ratio + 0.20 * raw_ratio)

            if self.baseline_brow_ratio <= 0.0:
                self._brow_cal_samples.append(raw_ratio)
                if len(self._brow_cal_samples) >= 15:
                    self.baseline_brow_ratio = float(np.median(self._brow_cal_samples))
                else:
                    return (float(self._smoothed_brow_ratio), 0.0, False)
            elif ear_avg >= self.blink_threshold:
                brow_delta_temp = (raw_ratio - self.baseline_brow_ratio) / max(0.1, abs(self.baseline_brow_ratio))
                if brow_delta_temp < 0.10:
                    alpha = 0.15 if self._brow_frame_count <= 25 else 0.005
                    self.baseline_brow_ratio = float((1.0 - alpha) * self.baseline_brow_ratio + alpha * raw_ratio)

            brow_delta = float((self._smoothed_brow_ratio - self.baseline_brow_ratio) / max(0.1, abs(self.baseline_brow_ratio)))
            frontalis_active = bool(brow_delta >= 0.12)
            return (float(self._smoothed_brow_ratio), float(brow_delta), frontalis_active)
        except Exception as exc:
            logger.debug("Brow ratio computation failed: %s", exc, exc_info=True)
            return (0.0, 0.0, False)

    _compute_frontalis_compensation = _compute_brow_micromotion

    def _compute_anti_masking_divergence(self, features: Any, timestamp: float = 0.0) -> Tuple[float, bool]:
        """Compute Anti-Masking Divergence Metric (M_mask)."""
        cutoff = timestamp - 60.0
        recent_blinks = [t for t in self._blink_times if t >= cutoff]
        if timestamp >= 10.0 and len(recent_blinks) >= 2:
            dt_window = min(60.0, timestamp)
            current_f = len(recent_blinks) / max(1.0, dt_window)
        else:
            current_f = self.sober_blink_freq_baseline

        r_rate = float(current_f / max(0.05, self.sober_blink_freq_baseline))

        v_up = features.blink_opening_velocity
        if v_up <= 0.05:
            v_up = self._last_blink_opening_vel if self._last_blink_opening_vel > 0.05 else self.sober_blink_up_baseline

        r_sluggish = float(self.sober_blink_up_baseline / max(0.1, v_up))

        kinetic_mismatch = 0.0
        if r_sluggish > 1.25 and r_rate >= 0.80:
            sluggish_excess = r_sluggish - 1.25
            kinetic_mismatch = min(100.0, 50.0 * min(2.0, r_rate) * sluggish_excess)
            if self._last_blink_time > 0.0 and (timestamp - self._last_blink_time) > 8.0:
                if not features.deliberate_blink_suppression and not features.compensatory_stare_active:
                    stale_sec = (timestamp - self._last_blink_time) - 8.0
                    kinetic_mismatch *= float(np.exp(-stale_sec / 5.0))

        invol_count = 0
        if features.gen_detected:
            invol_count += 1
        if features.lack_of_convergence:
            invol_count += 1
        if features.pursuit_fragmentation_ratio > 0.20:
            invol_count += 1
        if r_sluggish > 1.30 or (0.0 < features.blink_opening_velocity < 1.35):
            invol_count += 1
        if features.perclos > 0.15:
            invol_count += 1

        any_voluntary_flag = bool(
            features.voluntary_eye_widening
            or features.deliberate_blink_suppression
            or features.compensatory_stare_active
            or features.rigid_head_stabilization
            or features.frontalis_compensation_active
        )

        bonus = 0.0
        if invol_count >= 1:
            if features.voluntary_eye_widening:
                bonus += 25.0
            if features.compensatory_stare_active:
                bonus += 25.0
            if features.deliberate_blink_suppression:
                bonus += 20.0
            if features.rigid_head_stabilization:
                bonus += 15.0
            if features.frontalis_compensation_active:
                bonus += 20.0

        if not any_voluntary_flag or invol_count == 0:
            total_m_mask = 0.0
            detected = False
        else:
            total_m_mask = min(100.0, kinetic_mismatch + bonus)
            detected = bool(total_m_mask >= 50.0)

        return (float(round(total_m_mask, 1)), detected)
