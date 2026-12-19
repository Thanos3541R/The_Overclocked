"""Oculomotor & postural-sway involuntary biomarker methods (GEN, LOC, VOR, pursuit, gaze dispersion)."""
import logging
from typing import Optional, Tuple
import numpy as np

logger = logging.getLogger(__name__)


class OculomotorMixin:
    """Mixin providing Section A oculomotor & postural sway biomarker methods for FeatureExtractor."""

    def _compute_gaze_yaw_dispersion(self, gaze_x: float) -> float:
        """Compute rolling standard deviation of horizontal gaze angle."""
        self._gaze_yaw_history.append(gaze_x)

        if len(self._gaze_yaw_history) < 10:
            return 0.0

        return float(np.std(self._gaze_yaw_history))

    def _compute_binocular_vergence(self, left_iris_x: float, right_iris_x: float) -> Tuple[float, bool]:
        """Compute binocular vergence angle and test for Lack of Convergence (LOC)."""
        vergence = (right_iris_x - left_iris_x) * self.deg_per_iris_unit
        loc = bool(vergence < self.loc_vergence_threshold_deg)
        return (float(vergence), loc)

    def _compute_vor_gain(
        self,
        avg_iris_x: float,
        head_yaw: float,
        timestamp: float,
        blink_phase: str = "open",
        head_pitch: float = 0.0,
    ) -> float:
        """Compute Vestibulo-Ocular Reflex (VOR) micro-compensation gain (PMC8997842)."""
        if abs(head_pitch) > 12.0:
            self._smoothed_vor_gain = float(np.clip(self._smoothed_vor_gain, 0.0, 2.0))
            return round(self._smoothed_vor_gain, 4)

        if self._prev_head_yaw is None or self._prev_head_timestamp is None:
            self._smoothed_vor_gain = float(np.clip(self._smoothed_vor_gain, 0.0, 2.0))
            return round(self._smoothed_vor_gain, 4)

        dt = timestamp - self._prev_head_timestamp
        if dt <= 1e-6:
            self._smoothed_vor_gain = float(np.clip(self._smoothed_vor_gain, 0.0, 2.0))
            return round(self._smoothed_vor_gain, 4)

        d_yaw = (head_yaw - self._prev_head_yaw + 180.0) % 360.0 - 180.0
        head_vel = d_yaw / dt

        if blink_phase == "open" and self._prev_iris_x is not None:
            d_iris_deg = (avg_iris_x - self._prev_iris_x) * self.deg_per_iris_unit
            eye_vel = d_iris_deg / dt

            if abs(d_yaw) > 0.45 and abs(d_yaw) < 8.0:
                if abs(d_iris_deg) > 0.20:
                    ratio = -d_iris_deg / d_yaw
                    ratio_clamped = float(np.clip(ratio, 0.0, 2.0))
                    self._vor_ratios.append(ratio_clamped)
                    self._smoothed_vor_gain = float(np.median(self._vor_ratios))
                elif abs(d_iris_deg) <= 0.15 and abs(d_yaw) > 1.5:
                    self._vor_ratios.append(0.0)
                    self._smoothed_vor_gain = float(np.median(self._vor_ratios))
            elif self.vor_min_head_speed <= abs(head_vel) <= self.vor_max_head_speed:
                raw_gain = -(eye_vel / head_vel)
                if raw_gain > 0.05:
                    clamped_gain = float(np.clip(raw_gain, 0.0, 2.0))
                    self._smoothed_vor_gain = 0.85 * self._smoothed_vor_gain + 0.15 * clamped_gain

        self._smoothed_vor_gain = float(np.clip(self._smoothed_vor_gain, 0.0, 2.0))
        return round(self._smoothed_vor_gain, 4)

    def _compute_gaze_nystagmus(self, iris_x: Optional[float] = None) -> float:
        """Compute gaze nystagmus power in 2.0-6.0 Hz band with linear detrending and Hann window."""
        if iris_x is not None:
            self._iris_x_history.append(float(iris_x))
        if len(self._iris_x_history) < 15:
            return 0.0

        arr = np.array(self._iris_x_history, dtype=np.float64)
        x_idx = np.arange(len(arr), dtype=np.float64)
        slope, intercept = np.polyfit(x_idx, arr, 1)
        sig = (arr - (slope * x_idx + intercept)) * np.hanning(len(arr))
        if np.std(sig) < 0.002:
            return 0.0

        fft_vals = np.abs(np.fft.rfft(sig))
        freqs = np.fft.rfftfreq(len(sig), d=1.0 / self._fps)
        band_mask = (freqs >= 2.0) & (freqs <= 6.0)
        if not np.any(band_mask):
            return 0.0
        return float(np.sum(fft_vals[band_mask]))

    def _compute_smooth_pursuit_fragmentation(self, saccade_vel: float = 0.0, timestamp: float = 0.0) -> float:
        """Compute smooth pursuit fragmentation ratio, filtering out sub-pixel fixation noise."""
        if 4.0 < saccade_vel < 45.0:
            return self._compute_pursuit_fragmentation(saccade_vel > self.saccade_offset_velocity, timestamp)
        return self._compute_pursuit_fragmentation(False, timestamp)

    def _compute_gen(
        self,
        avg_iris_x: float,
        timestamp: float,
        head_vel_deg_s: float = 0.0,
        avg_iris_y: float = 0.0,
    ) -> Tuple[bool, int, float]:
        """Gaze-Evoked Nystagmus (GEN) Detector (Romano et al. 2017)."""
        if self._prev_iris_x is None or self._prev_timestamp is None:
            return (False, 0, 0.0)

        dt = timestamp - self._prev_timestamp
        if dt <= 1e-6:
            recent_beats = sum(1 for t in self._gen_beat_times if timestamp - t <= 1.5)
            return (recent_beats >= 2, recent_beats, self._gen_drift_vel)

        is_eccentric = abs(avg_iris_x) >= self.eccentric_gaze_threshold
        iris_vel = (avg_iris_x - self._prev_iris_x) * self.deg_per_iris_unit / dt

        prev_y = self._prev_iris_y if self._prev_iris_y is not None else avg_iris_y
        vert_vel = abs(avg_iris_y - prev_y) / max(dt, 1e-4) * self.deg_per_iris_unit
        suppress_okn = bool(head_vel_deg_s > 10.0 or vert_vel > 25.0)

        if not suppress_okn and is_eccentric:
            inward_drift_speed = -iris_vel if avg_iris_x > 0 else iris_vel
            outward_beat_speed = iris_vel if avg_iris_x > 0 else -iris_vel

            if self.gen_drift_min_vel <= inward_drift_speed <= self.gen_drift_max_vel:
                self._gen_drift_detected = True
                self._gen_drift_vel = inward_drift_speed

            elif self._gen_drift_detected and outward_beat_speed >= self.gen_reset_min_vel:
                self._gen_beat_times.append(timestamp)
                self._gen_drift_detected = False
        else:
            self._gen_drift_detected = False

        recent_beats = sum(1 for t in self._gen_beat_times if timestamp - t <= 1.5)
        gen_detected = recent_beats >= 2
        return (gen_detected, recent_beats, self._gen_drift_vel if gen_detected else 0.0)

    def _compute_pursuit_fragmentation(self, saccade_detected: bool, timestamp: float) -> float:
        """Compute smooth pursuit fragmentation ratio over a rolling window."""
        self._pursuit_history.append((saccade_detected, timestamp))

        if len(self._pursuit_history) < 10:
            return 0.0

        cutoff_time = timestamp - self.pursuit_window_sec
        recent_samples = [s for s, t in self._pursuit_history if t >= cutoff_time]
        if not recent_samples:
            return 0.0

        saccadic_samples = sum(1 for s in recent_samples if s)
        return float(saccadic_samples / len(recent_samples))

    def _compute_postural_sway(
        self,
        head_pitch: float,
        head_roll: float,
        timestamp: float,
        head_angular_vel: float = 0.0,
        vibration_score: float = 0.0,
    ) -> Tuple[float, bool]:
        """Compute high-pass detrended postural sway (Section A) and rigid neck stabilization (Section B)."""
        if vibration_score > 0.35:
            sway_val = float(self._last_features.head_postural_sway) if hasattr(self, "_last_features") else 0.0
            return (sway_val, False)

        if head_angular_vel > self.sway_yaw_gate_deg_s and len(self._head_pose_history) > 0:
            return (float(self._last_features.head_postural_sway), False)

        self._head_pose_history.append((timestamp, head_pitch, head_roll))
        cutoff = timestamp - self.sway_window_sec
        recent = [(t, p, r) for t, p, r in self._head_pose_history if t >= cutoff]
        if len(recent) < 10:
            return (0.0, False)

        times = np.array([t for t, _, _ in recent], dtype=np.float64)
        pitches = np.array([p for _, p, _ in recent], dtype=np.float64)
        rolls = np.array([r for _, _, r in recent], dtype=np.float64)

        try:
            if len(times) >= 2 and (times[-1] - times[0]) > 1e-4:
                t_rel = times - times[0]
                p_slope, p_intercept = np.polyfit(t_rel, pitches, 1)
                detrended_pitches = pitches - (p_slope * t_rel + p_intercept)
                r_slope, r_intercept = np.polyfit(t_rel, rolls, 1)
                detrended_rolls = rolls - (r_slope * t_rel + r_intercept)
            else:
                detrended_pitches = pitches - np.mean(pitches)
                detrended_rolls = rolls - np.mean(rolls)
        except Exception as exc:
            logger.debug("Postural sway polyfit detrending fallback: %s", exc, exc_info=True)
            detrended_pitches = pitches - np.mean(pitches)
            detrended_rolls = rolls - np.mean(rolls)

        std_p = float(np.std(detrended_pitches))
        std_r = float(np.std(detrended_rolls))
        sway = float(np.sqrt(std_p**2 + std_r**2))
        rigid_stabilization = bool(sway < self.rigid_head_sway_threshold and len(recent) >= 20)
        return (sway, rigid_stabilization)
