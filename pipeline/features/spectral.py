"""Spectral & photometric biomarker methods (T-zone RGB sampling, flushing, eyelid/eyeball tremor, rPPG)."""
import logging
from typing import Optional, Tuple
import numpy as np

from pipeline.features.geometry import is_monochrome_frame

logger = logging.getLogger(__name__)


class SpectralBiomarkerMixin:
    """Mixin providing T-zone photometric, tremor-frequency, and rPPG methods for FeatureExtractor."""

    def _sample_tzone_rgb(
        self, frame: Optional[np.ndarray], landmarks: np.ndarray
    ) -> Optional[Tuple[float, float, float]]:
        """Sample mean (R, G, B) across VASODILATION_LANDMARKS in a single vectorized pass."""
        if frame is None or frame.size == 0 or is_monochrome_frame(frame) or landmarks is None or len(landmarks) < 468:
            return None

        try:
            h, w = frame.shape[:2]
            valid_idx = self._tzone_indices[self._tzone_indices < len(landmarks)]
            if len(valid_idx) == 0:
                return None

            pts = np.asarray(landmarks[valid_idx, :2], dtype=np.float64)
            finite_row_mask = np.isfinite(pts).all(axis=1)
            pts = pts[finite_row_mask]
            if len(pts) == 0:
                return None

            is_normalized_coords = bool(np.all((pts >= 0.0) & (pts <= 1.0)))
            if is_normalized_coords:
                xs_raw = pts[:, 0] * w
                ys_raw = pts[:, 1] * h
            else:
                xs_raw = pts[:, 0]
                ys_raw = pts[:, 1]

            mask_init = (xs_raw > 3.0) | (ys_raw > 3.0)
            if not np.any(mask_init):
                return None

            xs = np.clip(xs_raw[mask_init].astype(np.intp), 2, w - 3)
            ys = np.clip(ys_raw[mask_init].astype(np.intp), 2, h - 3)

            patches = (
                frame[ys, xs].astype(np.float64)
                + frame[ys - 1, xs].astype(np.float64)
                + frame[ys + 1, xs].astype(np.float64)
                + frame[ys, xs - 1].astype(np.float64)
                + frame[ys, xs + 1].astype(np.float64)
            ) * 0.2

            b_vals = patches[:, 0]
            g_vals = patches[:, 1]
            r_vals = patches[:, 2]

            lum = 0.299 * r_vals + 0.587 * g_vals + 0.114 * b_vals
            valid_mask = (lum >= 25.0) & (lum <= 240.0)
            if np.count_nonzero(valid_mask) >= 10:
                mean_b = float(np.mean(b_vals[valid_mask]))
                mean_g = float(np.mean(g_vals[valid_mask]))
                mean_r = float(np.mean(r_vals[valid_mask]))
            elif len(patches) > 0:
                mean_b = float(np.mean(b_vals))
                mean_g = float(np.mean(g_vals))
                mean_r = float(np.mean(r_vals))
            else:
                return None

            return (mean_r, mean_g, mean_b)
        except Exception as exc:
            logger.debug("T-zone RGB patch sampling failed: %s", exc, exc_info=True)
            return None

    def _compute_facial_flushing(
        self,
        frame: Optional[np.ndarray],
        landmarks: np.ndarray,
        tzone_rgb: Optional[Tuple[float, float, float]] = None,
    ) -> Tuple[float, bool, float]:
        """Measure micro-vascular facial flushing / vasodilation across cheeks and forehead T-zone."""
        if frame is None or is_monochrome_frame(frame) or landmarks is None or len(landmarks) < 468:
            return (1.0, False, 0.0)

        try:
            rgb = tzone_rgb if tzone_rgb is not None else self._sample_tzone_rgb(frame, landmarks)
            if rgb is not None:
                mean_r, mean_g, mean_b = rgb
                mean_gb = float((mean_g + mean_b) / 2.0)
                raw_ratio = float(mean_r / (mean_gb + 1e-5))
                clamped = float(np.clip(raw_ratio, 0.5, 2.5))
                if not getattr(self, "_flushing_initialized", False):
                    self._smoothed_flushing = clamped
                    self._flushing_initialized = True
                else:
                    self._smoothed_flushing = 0.90 * self._smoothed_flushing + 0.10 * clamped

                if not getattr(self, "_flushing_cal_locked", False) and self.baseline_flushing == 1.35:
                    self._flushing_cal_samples.append(clamped)
                    if len(self._flushing_cal_samples) >= 15:
                        med = float(np.median(self._flushing_cal_samples))
                        if med < 1.65:
                            self.baseline_flushing = med
                        self._flushing_cal_locked = True

                if self.baseline_flushing is not None and (self._prev_ear_avg or 0.0) >= 0.26:
                    if getattr(self, "_flushing_cal_locked", False) or abs(self.baseline_flushing - 1.35) > 1e-4:
                        if abs(self._smoothed_flushing - self.baseline_flushing) / max(0.1, self.baseline_flushing) < 0.18:
                            self.baseline_flushing = 0.996 * self.baseline_flushing + 0.004 * clamped

                flushing_delta = float((self._smoothed_flushing - self.baseline_flushing) / max(0.1, self.baseline_flushing))
                return (float(self._smoothed_flushing), True, flushing_delta)
        except Exception as exc:
            logger.debug("Facial flushing computation failed: %s", exc, exc_info=True)

        return (float(self._smoothed_flushing), False, 0.0)

    @staticmethod
    def _count_adjacent_valid_reversals(diffs: np.ndarray, valid_mask: np.ndarray) -> int:
        if len(diffs) < 2 or int(np.count_nonzero(valid_mask)) < 6:
            return -1
        signs = np.sign(diffs)
        adjacent_valid = valid_mask[:-1] & valid_mask[1:]
        reversals = int(np.sum(adjacent_valid & ((signs[:-1] * signs[1:]) < 0)))
        return reversals

    def _compute_eyelid_tremor(
        self,
        ear_avg: float,
        timestamp: float,
        blink_phase: str,
        vibration_score: float = 0.0,
        prev_ear: Optional[float] = None,
        prev_ts: Optional[float] = None,
    ) -> float:
        """Track high-frequency palpebral micro-flutter (3-15 Hz)."""
        if blink_phase != "open":
            return 0.0

        p_ear = prev_ear if prev_ear is not None else self._prev_ear_avg
        p_ts = prev_ts if prev_ts is not None else self._prev_ear_timestamp
        ear_change = 0.0
        dt = 1.0 / self._fps
        if p_ear is not None and p_ts is not None:
            dt_raw = timestamp - p_ts
            if 1e-6 < dt_raw < 0.25:
                dt = dt_raw
                ear_change = abs(ear_avg - p_ear)

        if dt > 1e-6 and (ear_change / dt) > 0.80:
            return 0.0

        self._ear_tremor_history.append((timestamp, ear_avg))
        cutoff = timestamp - 2.0
        samples = [(t, e) for t, e in self._ear_tremor_history if t >= cutoff]

        if len(samples) < 12:
            return 0.0

        duration = samples[-1][0] - samples[0][0]
        if duration < 0.4:
            return 0.0

        ears = np.array([e for t, e in samples], dtype=np.float64)
        diffs = np.diff(ears)
        valid_mask = (np.abs(diffs) > 0.001) & (np.abs(diffs) < 0.025)

        reversals = self._count_adjacent_valid_reversals(diffs, valid_mask)
        if reversals < 0:
            return 0.0

        tremor_hz = float(reversals / (2.0 * duration))
        if vibration_score > 0.35:
            tremor_hz *= max(0.0, 1.0 - vibration_score)
        return float(round(tremor_hz, 2))

    def _compute_eyeball_tremor(
        self,
        avg_iris_x: float,
        timestamp: float,
        blink_phase: str,
        saccade_detected: bool,
        vibration_score: float = 0.0,
    ) -> float:
        """Track high-frequency horizontal eyeball/iris micro-flutter (1-15 Hz)."""
        if blink_phase != "open" or saccade_detected:
            return 0.0

        self._iris_tremor_history.append((timestamp, avg_iris_x))
        cutoff = timestamp - 2.0
        samples = [(t, x) for t, x in self._iris_tremor_history if t >= cutoff]

        if len(samples) < 12:
            return 0.0

        duration = samples[-1][0] - samples[0][0]
        if duration < 0.4:
            return 0.0

        xs = np.array([x for _, x in samples], dtype=np.float64)
        diffs = np.diff(xs)
        valid_mask = (np.abs(diffs) > 0.001) & (np.abs(diffs) < 0.045)

        reversals = self._count_adjacent_valid_reversals(diffs, valid_mask)
        if reversals < 0:
            return 0.0

        tremor_hz = float(reversals / (2.0 * duration))
        if vibration_score > 0.35:
            tremor_hz *= max(0.0, 1.0 - vibration_score)
        return float(round(tremor_hz, 2))

    def _compute_rppg_pulse(
        self,
        frame: Optional[np.ndarray],
        landmarks: np.ndarray,
        timestamp: float,
        tzone_rgb: Optional[Tuple[float, float, float]] = None,
    ) -> Tuple[float, float, bool]:
        """Extract T-zone green-channel photoplethysmography heart rate & HRV."""
        if frame is None or is_monochrome_frame(frame) or landmarks is None or len(landmarks) < 468:
            return (0.0, 0.0, False)

        try:
            rgb = tzone_rgb if tzone_rgb is not None else self._sample_tzone_rgb(frame, landmarks)
            if rgb is None:
                return (0.0, 0.0, False)

            mean_r, mean_g, mean_b = rgb
            norm_g = float(mean_g / ((mean_r + mean_g + mean_b) / 3.0 + 1e-5) * 120.0)
            self._rppg_green_history.append((timestamp, norm_g))
            self._rppg_sample_counter += 1
            self._rppg_fft_stride_counter += 1

            times = [t for t, _ in self._rppg_green_history]
            duration = times[-1] - times[0]
            if len(self._rppg_green_history) < 60 or duration < 4.0:
                return (self._last_rppg_bpm, self._last_rppg_rmssd, self._last_rppg_valid)

            actual_fps = (len(times) - 1) / max(duration, 1e-6)
            if actual_fps < 18.0:
                self._last_rppg_valid = False
                self._last_rppg_bpm = 0.0
                self._last_rppg_rmssd = 0.0
                return (0.0, 0.0, False)

            if self._last_rppg_valid and (self._rppg_fft_stride_counter % 5 != 0):
                return (self._last_rppg_bpm, self._last_rppg_rmssd, True)

            t_arr = np.array(times, dtype=np.float64)
            g_arr = np.array([g for _, g in self._rppg_green_history], dtype=np.float64)

            t_rel = t_arr - t_arr[0]
            p = np.polyfit(t_rel, g_arr, 1)
            sig = g_arr - np.polyval(p, t_rel)
            std_val = float(np.std(sig))
            if std_val > 1e-4:
                sig = sig / std_val

            dt = float(np.median(np.diff(t_arr)))
            if dt <= 1e-4:
                return (self._last_rppg_bpm, self._last_rppg_rmssd, self._last_rppg_valid)

            n_fft = max(len(sig), 1024)
            freqs = np.fft.rfftfreq(n_fft, d=dt)
            fft_mag = np.abs(np.fft.rfft(sig, n=n_fft))

            band_mask = (freqs >= 0.75) & (freqs <= 2.5)
            if not np.any(band_mask):
                return (self._last_rppg_bpm, self._last_rppg_rmssd, self._last_rppg_valid)

            peak_idx = int(np.argmax(fft_mag * band_mask))
            peak_freq = float(freqs[peak_idx])
            bpm = float(round(peak_freq * 60.0, 1))

            zc = []
            for i in range(len(sig) - 1):
                if sig[i] <= 0.0 and sig[i + 1] > 0.0:
                    t_zero = t_arr[i] + (-sig[i]) / (sig[i + 1] - sig[i] + 1e-9) * (t_arr[i + 1] - t_arr[i])
                    zc.append(t_zero)

            rmssd = 0.0
            if len(zc) >= 3:
                ibis = np.diff(zc)
                valid_ibis = ibis[(ibis >= 0.40) & (ibis <= 1.35)]
                if len(valid_ibis) >= 3:
                    med_ibi = float(np.median(valid_ibis))
                    clean_ibis = valid_ibis[np.abs(valid_ibis - med_ibi) <= 0.22 * med_ibi]
                    if len(clean_ibis) >= 3:
                        succ_diffs = np.diff(clean_ibis)
                        rmssd_ms = float(np.clip(np.sqrt(np.mean(succ_diffs ** 2)) * 1000.0, 10.0, 135.0))
                        rmssd = float(round(rmssd_ms, 2))
                    elif len(valid_ibis) >= 2:
                        succ_diffs = np.diff(valid_ibis)
                        rmssd_ms = float(np.clip(np.sqrt(np.mean(succ_diffs ** 2)) * 1000.0, 10.0, 135.0))
                        rmssd = float(round(rmssd_ms, 2))
                elif len(valid_ibis) >= 2:
                    succ_diffs = np.diff(valid_ibis)
                    rmssd_ms = float(np.clip(np.sqrt(np.mean(succ_diffs ** 2)) * 1000.0, 10.0, 135.0))
                    rmssd = float(round(rmssd_ms, 2))

            if rmssd == 0.0 and self._last_rppg_rmssd > 0.0:
                rmssd = self._last_rppg_rmssd

            self._last_rppg_bpm = bpm
            self._last_rppg_rmssd = rmssd
            self._last_rppg_valid = True
            return (bpm, rmssd, True)
        except Exception as exc:
            logger.debug("rPPG pulse FFT/HRV computation failed: %s", exc, exc_info=True)
            return (self._last_rppg_bpm, self._last_rppg_rmssd, self._last_rppg_valid)

    _compute_rppg = _compute_rppg_pulse
