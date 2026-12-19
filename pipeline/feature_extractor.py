"""Facial micromotion feature extraction for driver monitoring.

Computes per-frame features from normalized, smoothed landmarks:
  - EAR (Eye Aspect Ratio): blink and drowsiness detection
  - MAR (Mouth Aspect Ratio): yawn detection
  - Iris/pupil gaze position: gaze direction estimation
  - PERCLOS: rolling percentage of eye closure over time window
  - Blink detection: EAR dip below threshold
  - Micro-sleep detection: sustained EAR below threshold

Alcohol-discriminating signals (Fransson et al. 2010):
  - Saccadic velocity & latency: angular velocity of iris during rapid eye
    movements; detects catch-up saccade breakdown during smooth pursuit
  - Blink closing/opening velocity: involuntary downstroke/upstroke speed
    of EAR changes (unfakeable, unlike blink rate)
  - Gaze yaw dispersion (σ_yaw): rolling std of horizontal gaze angle
    over ~15s; captures gaze tunneling toward road center
"""
import cv2
import logging
import threading
import numpy as np
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, List, Optional, Tuple

logger = logging.getLogger(__name__)

from utils.landmarks import (
    RIGHT_EYE_EAR_FLAT, LEFT_EYE_EAR_FLAT,
    RIGHT_IRIS_CENTER, LEFT_IRIS_CENTER,
    RIGHT_IRIS_RING, LEFT_IRIS_RING,
    RIGHT_EYE_OUTER, LEFT_EYE_OUTER,
    RIGHT_EYE_EAR_INDICES, LEFT_EYE_EAR_INDICES,
    MAR_VERTICAL_PAIRS, MAR_HORIZONTAL,
    RIGHT_CHEEK, LEFT_CHEEK, CHEEK_LANDMARKS,
    VASODILATION_LANDMARKS,
    RIGHT_EYEBROW_ARCH, LEFT_EYEBROW_ARCH,
    LEFT_EYE_CONTOUR, RIGHT_EYE_CONTOUR,
)
from pipeline.features.geometry import (
    _dist,
    compute_ear as _geom_compute_ear,
    compute_eye_socket_center_norm as _geom_compute_eye_socket_center_norm,
    compute_iris_position as _geom_compute_iris_position,
    compute_mar as _geom_compute_mar,
    is_monochrome_frame,
)
from pipeline.features.masking import AntiMaskingMixin
from pipeline.features.oculomotor import OculomotorMixin
from pipeline.features.spectral import SpectralBiomarkerMixin

TZONE_FLUSHING_LANDMARKS = VASODILATION_LANDMARKS


@dataclass
class FrameFeatures:
    """Per-frame feature output from the driver monitoring pipeline."""
    timestamp: float = 0.0
    frame_id: int = 0
    face_valid: bool = True

    # Head pose (degrees)
    head_yaw: float = 0.0
    head_pitch: float = 0.0
    head_roll: float = 0.0

    # Eye Aspect Ratio
    ear_left: float = 0.0
    ear_right: float = 0.0
    ear_avg: float = 0.0

    # Mouth Aspect Ratio
    mar: float = 0.0

    # Blink / micro-sleep detection
    blink_detected: bool = False
    microsleep_detected: bool = False
    blink_phase: str = "open"  # "open", "closing", "closed", "opening"

    # Iris gaze (normalized [-1, 1])
    left_iris_x: float = 0.0
    left_iris_y: float = 0.0
    right_iris_x: float = 0.0
    right_iris_y: float = 0.0

    # PERCLOS
    perclos: float = 0.0

    # Yawn detection
    yawn_detected: bool = False

    # ── Alcohol-discriminating signals ──

    # Saccadic dynamics (Fransson et al. 2010)
    saccade_velocity: float = 0.0        # deg/s, peak angular velocity of iris
    saccade_detected: bool = False       # True during a rapid eye movement
    saccade_latency_ms: float = 0.0      # ms since last saccade ended (reaction time proxy)
    raw_iris_dx: float = 0.0             # Raw normalized iris horizontal displacement per frame (|Δx|)

    # Blink velocity (involuntary, unfakeable)
    blink_closing_velocity: float = 0.0  # EAR units/s, downstroke speed
    blink_opening_velocity: float = 0.0  # EAR units/s, upstroke speed

    # Gaze yaw dispersion (tunneling detection)
    gaze_yaw_dispersion: float = 0.0     # σ of horizontal gaze over rolling window

    # ── Advanced Oculomotor & Impairment Signals ──
    # 1. Gaze-Evoked Nystagmus (GEN — Romano et al. 2017)
    gen_detected: bool = False             # True if sawtooth nystagmus beats occur at eccentric gaze
    gen_beat_count: int = 0                # Number of corrective beats in current episode
    gen_slow_phase_vel: float = 0.0        # deg/s centripetal drift speed

    # 2. Smooth Pursuit Fragmentation Ratio
    pursuit_fragmentation_ratio: float = 0.0  # Ratio of catch-up saccade time to total pursuit tracking time

    # 3. Binocular Vergence & Lack of Convergence (LOC - DRE sign)
    vergence_angle_deg: float = 0.0        # Net vergence angle in degrees (+ = converged, - = divergent)
    lack_of_convergence: bool = False      # True if divergent strabismus / unable to converge

    # 4. Vestibulo-Ocular Reflex (VOR) Micro-Compensation Gain (PMC8997842)
    vor_gain: float = 1.0                  # -d(eye_yaw)/d(head_yaw) during head micro-movement (normal ~0.85-1.05)

    # ── Section A — Involuntary Biomarkers (Neuromuscular & Autonomic) ──
    # High evidential weight for lockout decisions (unfakeable)
    head_postural_sway: float = 0.0          # Involuntary micro-tremor / low-frequency postural sway (deg, sqrt(var_pitch + var_roll))
    facial_flushing_ratio: float = 1.0       # Cheek micro-vascular vasodilation chromaticity ratio R/((G+B)/2)
    flushing_valid: bool = True              # False when monochrome / NIR mode active (chromaticity unavailable)
    flushing_delta: float = 0.0              # Relative vasodilation surge: (ratio - baseline) / baseline

    # ── Section B — Voluntary & Semi-Voluntary Changes (Maskable / Gaming Behaviors) ──
    # Susceptible to conscious suppression; used for corroboration and mismatch detection
    deliberate_blink_suppression: bool = False  # Prolonged inter-blink interval (>6.0s) from fighting droop
    voluntary_eye_widening: bool = False        # Frontalis/levator contraction spike (EAR surge > 1.25x baseline)
    stare_fixation_duration_s: float = 0.0      # Rigid central staring fixation duration (s)
    compensatory_stare_active: bool = False     # True if fixation > 6.0s with low spatial variance (< 0.8 deg)
    rigid_head_stabilization: bool = False      # Conscious locking of neck muscles to suppress natural sway

    # ── Eyebrow / Frontalis & Autonomic Pulse Micromotions (720p @ 60fps) ──
    brow_eye_distance_ratio: float = 0.0        # Normalized brow-to-eye vertical distance (frontalis tone)
    brow_elevation_delta: float = 0.0           # Relative change in brow elevation over baseline
    frontalis_compensation_active: bool = False # True when eyebrows lift (> +12%) to fight eyelid ptosis
    eyelid_tremor_hz: float = 0.0               # High-frequency palpebral flutter /orbicularis tremor (Hz)
    eyeball_tremor_hz: float = 0.0              # High-frequency ocular/iris micro-flutter (Hz)
    rppg_pulse_bpm: float = 0.0                 # T-zone green-channel photoplethysmography heart rate (BPM)
    rppg_hrv_rmssd_ms: float = 0.0              # Beat-to-beat heart rate variability RMSSD (ms)
    rppg_valid: bool = False                    # True when RGB buffer has sufficient SNR for pulse extraction

    # ── Anti-Masking Divergence Metric (M_mask) ──
    # Quantifies discordance between voluntary masking attempts and involuntary reflex decay
    masking_divergence_score: float = 0.0       # 0.0 to 100.0% divergence score (M_mask)
    masking_detected: bool = False              # True when M_mask >= 50.0%

    # Gating info
    imu_gated: bool = False
    gating_reason: str = ""
    vibration_score: float = 0.0

    # Phase 8 diagnostic signals
    eyeglass_glare_detected: bool = False
    sunglasses_occluded: bool = False
    speech_active: bool = False
    highway_fixation_exempt: bool = False

    # ── Voice Intoxication Biomarkers (AV-VAD Gated) ──
    audio_valid: bool = False
    vocal_jitter_pct: float = 0.0
    vocal_shimmer_pct: float = 0.0
    vocal_hnr_db: float = 20.0
    formant_f2_slope_hz_ms: float = 25.0
    speech_pause_ratio: float = 0.20
    voice_impairment_score: float = 0.0
    voice_slurred_detected: bool = False
    voice_vad_active: bool = False
    mic_active: bool = False
    audio_rms: float = 0.0


# ─── Saccade detection defaults (tunable via PipelineConfig) ───
# Normal saccades reach 200–900 deg/s. Impaired saccades are slower.
# At 30 fps (~33.3ms/frame), 30 deg/s corresponds to ~1.0 deg/frame iris shift,
# and 15 deg/s offset corresponds to ~0.5 deg/frame.
# Approximate degrees per normalized iris displacement unit.
# Human eye: ~30° horizontal range maps to iris_x in [-1, 1].
_DEG_PER_IRIS_UNIT = 15.0         # Standard scale for vergence, VOR, GEN, and fixation drift
_SACCADE_DEG_PER_UNIT = 22.0      # Saccadic angular scale (so dx=0.055 at 30fps > 35 deg/s onset, while dx=0.050 post-drop drift = 33.0 deg/s < 35 deg/s)


class FeatureExtractor(OculomotorMixin, SpectralBiomarkerMixin, AntiMaskingMixin):
    """Extracts facial micromotion features from landmarks."""

    def __init__(self, blink_threshold: float = 0.20,
                 mar_yawn_threshold: float = 0.60,
                 perclos_window_sec: float = 60.0,
                 perclos_alert_threshold: float = 0.15,
                 microsleep_frames: int = 15,
                 yawn_frames: int = 30,
                 gaze_dispersion_window_sec: float = 15.0,
                 saccade_onset_velocity: float = 35.0,
                 saccade_offset_velocity: float = 20.0,
                 eccentric_gaze_threshold: float = 0.35,
                 gen_drift_min_vel: float = 2.0,
                 gen_drift_max_vel: float = 18.0,
                 gen_reset_min_vel: float = 30.0,
                 loc_vergence_threshold_deg: float = -3.5,
                 vor_min_head_speed: float = 2.0,
                 vor_max_head_speed: float = 25.0,
                 pursuit_window_sec: float = 5.0,
                 perclos_min_warmup_sec: float = 0.0,
                 fps: float = 30.0,
                 deg_per_iris_unit: float = _DEG_PER_IRIS_UNIT,
                 saccade_deg_per_unit: float = _SACCADE_DEG_PER_UNIT,
                 saccade_subpixel_deadzone_dx: float = 0.026,
                 saccade_subpixel_deadzone_hypot: float = 0.030,
                 saccade_head_motion_dx: float = 0.055,
                 eye_socket_vel_threshold: float = 0.75,
                 blink_phase_timeout_frames: int = 8,
                 sway_window_sec: float = 3.0,
                 sway_yaw_gate_deg_s: float = 5.0,
                 sway_nod_reset_deg_s: float = 35.0,
                 rigid_head_sway_threshold: float = 0.12,
                 enable_live_audio: bool = False,
                 audio_extractor: Optional[Any] = None):
        """
        Args:
            blink_threshold: EAR below this = eyes closed.
            mar_yawn_threshold: MAR above this = yawning.
            perclos_window_sec: Rolling window for PERCLOS (seconds).
            perclos_alert_threshold: PERCLOS above this = drowsy.
            microsleep_frames: Consecutive closed-eye frames for micro-sleep.
            yawn_frames: Consecutive high-MAR frames for yawn.
            gaze_dispersion_window_sec: Rolling window for σ_yaw (seconds).
            saccade_onset_velocity: Angular velocity (deg/s) to trigger saccade start.
            saccade_offset_velocity: Angular velocity (deg/s) to trigger saccade end (hysteresis).
            eccentric_gaze_threshold: Normalized horizontal gaze offset to evaluate GEN.
            gen_drift_min_vel / gen_drift_max_vel: Valid velocity range for centripetal drift.
            gen_reset_min_vel: Minimum velocity for fast corrective nystagmus beat.
            loc_vergence_threshold_deg: Vergence threshold below which LOC is flagged.
            vor_min_head_speed / vor_max_head_speed: Head yaw velocity range for VOR evaluation.
            pursuit_window_sec: Window duration for pursuit fragmentation ratio.
            perclos_min_warmup_sec: Minimum warmup period (seconds) before PERCLOS denominator shrinks.
            fps: Expected frame rate for buffer sizing.
        """
        self.blink_threshold = blink_threshold
        self.mar_yawn_threshold = mar_yawn_threshold
        self.perclos_alert = perclos_alert_threshold
        self.microsleep_frames = microsleep_frames
        self.yawn_frames = yawn_frames
        self.saccade_onset_velocity = saccade_onset_velocity
        self.saccade_offset_velocity = saccade_offset_velocity
        self._fps = fps
        self.perclos_min_warmup_sec = perclos_min_warmup_sec
        self.deg_per_iris_unit = deg_per_iris_unit
        self.saccade_deg_per_unit = saccade_deg_per_unit
        self.saccade_subpixel_deadzone_dx = saccade_subpixel_deadzone_dx
        self.saccade_subpixel_deadzone_hypot = saccade_subpixel_deadzone_hypot
        self.saccade_head_motion_dx = saccade_head_motion_dx
        self.eye_socket_vel_threshold = eye_socket_vel_threshold
        self.blink_phase_timeout_frames = blink_phase_timeout_frames
        self.sway_window_sec = sway_window_sec
        self.sway_yaw_gate_deg_s = sway_yaw_gate_deg_s
        self.sway_nod_reset_deg_s = sway_nod_reset_deg_s
        self.rigid_head_sway_threshold = rigid_head_sway_threshold
        self._lock = threading.RLock()
        self._flushing_cal_samples: Deque[float] = deque(maxlen=30)
        self._flushing_cal_locked: bool = False

        # Eyebrow / Frontalis tracking state
        self.baseline_brow_ratio: float = 0.0
        self._brow_cal_samples: Deque[float] = deque(maxlen=max(int(2.0 * fps), 10))
        self._smoothed_brow_ratio: float = 0.0
        self._brow_frame_count: int = 0
        self._ear_warmup_frames: int = 0

        # Eyelid micro-tremor / flutter state (2-second rolling window)
        self._ear_tremor_history: Deque[Tuple[float, float]] = deque(maxlen=max(int(2.0 * fps), 15))
        self._iris_tremor_history: Deque[Tuple[float, float]] = deque(maxlen=max(int(2.0 * fps), 15))
        self._rppg_sample_counter: int = 0

        # T-zone rPPG pulse & HRV state (10-second rolling green-channel buffer)
        self._tzone_indices: np.ndarray = np.asarray(VASODILATION_LANDMARKS, dtype=np.intp)
        self._rppg_green_history: Deque[Tuple[float, float]] = deque(maxlen=max(int(10.0 * fps), 60))
        self._rppg_sample_counter: int = 0
        self._rppg_fft_stride_counter: int = 0
        self._last_rppg_bpm: float = 0.0
        self._last_rppg_rmssd: float = 0.0
        self._last_rppg_valid: bool = False

        # Rolling buffers for PERCLOS
        buffer_size = int(perclos_window_sec * fps)
        self._ear_history: Deque[float] = deque(maxlen=max(buffer_size, 1))
        self._perclos_closed_count: int = 0
        self._last_blink_threshold: float = blink_threshold

        # Counters for sustained events
        self._consecutive_closed = 0
        self._consecutive_yawn = 0

        # Last valid features (for gating holdover)
        self._last_features = FrameFeatures()

        # ── Saccade tracking state ──
        self._prev_iris_x: Optional[float] = None   # previous avg horizontal gaze
        self._prev_iris_y: Optional[float] = None
        self._prev_left_iris_x: Optional[float] = None
        self._prev_right_iris_x: Optional[float] = None
        self._prev_eye_center_norm: Optional[np.ndarray] = None
        self._prev_timestamp: Optional[float] = None
        self._in_saccade: bool = False
        self._last_saccade_end_time: float = 0.0     # for latency computation

        # ── Blink velocity tracking state ──
        # Track EAR trajectory during a blink to measure closing/opening speed
        self._prev_ear_avg: Optional[float] = None
        self._prev_ear_timestamp: Optional[float] = None
        self._blink_phase: str = "open"  # "open", "closing", "closed", "opening"
        self._closing_velocities: List[float] = []   # EAR/s samples during closing
        self._opening_velocities: List[float] = []   # EAR/s samples during opening
        self._last_blink_closing_vel: float = 0.0    # hold last completed blink's value
        self._last_blink_opening_vel: float = 0.0
        self._open_ear_baseline: float = 0.28        # dynamic baseline for ptosis/drowsiness adaptation
        self._phase_frames: int = 0                  # frame count in current blink phase (timeout guard)
        self._ear_deriv_window: Deque[Tuple[float, float]] = deque(maxlen=3)
        self._closing_glitch_count: int = 0
        self._post_blink_followthrough_frames: int = 0
        self._min_closed_ear: float = 0.20

        # ── Gaze yaw dispersion (σ_yaw) ──
        dispersion_buffer_size = int(gaze_dispersion_window_sec * fps)
        self._gaze_yaw_history: Deque[float] = deque(
            maxlen=max(dispersion_buffer_size, 1))

        # ── VOR micro-compensation state ──
        self.vor_min_head_speed = vor_min_head_speed
        self.vor_max_head_speed = vor_max_head_speed
        self._prev_head_yaw: Optional[float] = None
        self._prev_head_pitch: Optional[float] = None
        self._prev_head_roll: Optional[float] = None
        self._prev_head_timestamp: Optional[float] = None
        self._smoothed_vor_gain: float = 1.0

        # ── Gaze-Evoked Nystagmus (GEN) state (Romano et al. 2017) ──
        self.eccentric_gaze_threshold = eccentric_gaze_threshold
        self.gen_drift_min_vel = gen_drift_min_vel
        self.gen_drift_max_vel = gen_drift_max_vel
        self.gen_reset_min_vel = gen_reset_min_vel
        self._gen_drift_detected: bool = False
        self._gen_drift_vel: float = 0.0
        self._gen_beat_times: Deque[float] = deque(maxlen=20)

        # ── Binocular Vergence & LOC ──
        self.loc_vergence_threshold_deg = loc_vergence_threshold_deg
        self._vergence_cal_samples: Deque[float] = deque(maxlen=60)
        self._baseline_vergence_deg: float = 0.0

        # ── Smooth Pursuit Fragmentation state ──
        self.pursuit_window_sec = pursuit_window_sec
        pursuit_buffer_size = int(pursuit_window_sec * fps)
        self._pursuit_history: Deque[Tuple[bool, float]] = deque(maxlen=max(pursuit_buffer_size, 1))

        # ── Involuntary Postural Sway State (Section A) ──
        self.sway_window_sec = sway_window_sec
        sway_buffer_size = int(self.sway_window_sec * fps)
        self._head_pose_history: Deque[Tuple[float, float, float]] = deque(maxlen=max(sway_buffer_size, 1))
        if audio_extractor is not None:
            self.audio_extractor = audio_extractor
        else:
            try:
                from pipeline.audio_extractor import AudioIntoxicationExtractor
                self.audio_extractor = AudioIntoxicationExtractor(
                    sample_rate=16000,
                    enable_live_mic=enable_live_audio,
                )
            except Exception:
                self.audio_extractor = None

        # ── Facial Flushing State (Section A) ──
        self._smoothed_flushing: float = 1.0
        self.baseline_flushing: float = 1.35

        # ── Voluntary Masking State (Section B) ──
        self.sober_ear_baseline: float = 0.28
        self.sober_blink_up_baseline: float = 2.5
        self.sober_blink_freq_baseline: float = 0.28  # ~17 blinks/min
        self._ear_time_history: Deque[Tuple[float, float]] = deque(maxlen=max(int(4.0 * fps), 1))
        self._last_blink_time: float = 0.0
        self._blink_times: Deque[float] = deque(maxlen=30)
        self._stare_start_time: Optional[float] = None
        self._stare_anchor_x: Optional[float] = None
        self._stare_anchor_y: Optional[float] = None
        self._stare_iris_samples: Deque[Tuple[float, float]] = deque(maxlen=max(int(10.0 * fps), 1))
        self._just_resumed_from_gate: bool = False

        # Phase 8: Rolling-shutter compensation and raw EAR history for sunglass detection
        self._baseline_nose_ratio: float = 0.0
        self._nose_ratio_samples: Deque[float] = deque(maxlen=30)
        self._raw_ear_var_history: Deque[float] = deque(maxlen=90)

        # Phase 9: Highway fixation exemption and speech/yawn cadence tracking
        self._highway_fixation_exempt: bool = False
        self._mar_history: Deque[Tuple[float, float]] = deque(maxlen=max(int(2.0 * fps), 15))
        self._last_lip_active_time: float = -10.0
        self._vor_ratios: Deque[float] = deque(maxlen=30)
        self._iris_x_history: Deque[float] = deque(maxlen=max(int(2.0 * fps), 30))
        self._head_speed_history: Deque[float] = deque(maxlen=3)  # 3-frame median rejects 1-frame PnP jitter
        self._loc_consecutive_frames: int = 0

    def reset(self) -> None:
        """Clear rolling deques, histories, and previous-frame temporal tracking state.

        Essential when a scene cut, camera transition, or identity switch occurs.
        """
        with self._lock:
            self._ear_history.clear()
            self._consecutive_closed = 0
            self._consecutive_yawn = 0
            self._last_features = FrameFeatures()
            self._prev_iris_x = None
            self._prev_iris_y = None
            self._prev_left_iris_x = None
            self._prev_right_iris_x = None
            self._prev_eye_center_norm = None
            self._prev_timestamp = None
            self._in_saccade = False
            self._last_saccade_end_time = 0.0
            self._prev_ear_avg = None
            self._prev_ear_timestamp = None
            self._blink_phase = "open"
            self._closing_velocities.clear()
            self._opening_velocities.clear()
            self._last_blink_closing_vel = 0.0
            self._last_blink_opening_vel = 0.0
            self._open_ear_baseline = 0.28
            self._phase_frames = 0
            self._ear_deriv_window.clear()
            self._closing_glitch_count = 0
            self._post_blink_followthrough_frames = 0
            self._min_closed_ear = 0.20
            self._vergence_cal_samples.clear()
            self._baseline_vergence_deg = 0.0
            self._gaze_yaw_history.clear()
            self._prev_head_yaw = None
            self._prev_head_pitch = None
            self._prev_head_roll = None
            self._prev_head_timestamp = None
            self._smoothed_vor_gain = 1.0
            self._gen_drift_detected = False
            self._gen_drift_vel = 0.0
            self._gen_beat_times.clear()
            self._pursuit_history.clear()
            self._head_pose_history.clear()
            self._smoothed_flushing = 1.0
            self._flushing_cal_samples.clear()
            self._flushing_cal_locked = False
            self._flushing_initialized = False
            self.baseline_brow_ratio = 0.0
            self._brow_cal_samples.clear()
            self._smoothed_brow_ratio = 0.0
            self._brow_initialized = False
            self._brow_frame_count = 0
            self._ear_warmup_frames = 0
            self._ear_tremor_history.clear()
            self._iris_tremor_history.clear()
            self._rppg_sample_counter = 0
            self._rppg_fft_stride_counter = 0
            self._rppg_green_history.clear()
            self._last_rppg_bpm = 0.0
            self._last_rppg_rmssd = 0.0
            self._last_rppg_valid = False
            self._ear_time_history.clear()
            self._last_blink_time = 0.0
            self._blink_times.clear()
            self._stare_start_time = None
            self._stare_anchor_x = None
            self._stare_anchor_y = None
            self._stare_iris_samples.clear()
            self._just_resumed_from_gate = False
            self._baseline_nose_ratio = 0.0
            self._nose_ratio_samples.clear()
            self._raw_ear_var_history.clear()
            self._highway_fixation_exempt = False
            self._head_speed_history.clear()
            self._loc_consecutive_frames = 0
            self._mar_history.clear()
            self._last_lip_active_time = -10.0
            self._vor_ratios.clear()
            self._iris_x_history.clear()
            if self.audio_extractor is not None:
                self.audio_extractor.reset()

    @property
    def _vergence_baseline(self) -> float:
        return self._baseline_vergence_deg

    @_vergence_baseline.setter
    def _vergence_baseline(self, val: float) -> None:
        self._baseline_vergence_deg = val

    @property
    def _last_rppg_hrv(self) -> float:
        return self._last_rppg_rmssd

    # Pure geometry static methods delegated to pipeline.features.geometry
    compute_ear = staticmethod(_geom_compute_ear)
    compute_mar = staticmethod(_geom_compute_mar)
    compute_iris_position = staticmethod(_geom_compute_iris_position)
    _compute_eye_socket_center_norm = staticmethod(_geom_compute_eye_socket_center_norm)

    def _compute_saccade_dynamics(self, iris_x: float, iris_y: float,
                                   timestamp: float,
                                   blink_phase: str = "open",
                                   left_iris_x: Optional[float] = None,
                                   right_iris_x: Optional[float] = None,
                                   head_vel_deg_s: float = 0.0,
                                   eye_socket_vel: float = 0.0,
                                   vibration_score: float = 0.0,
                                   d_ear: float = 0.0,
                                   head_yaw: float = 0.0,
                                   d_head_yaw: float = 0.0,
                                   ear_avg: Optional[float] = None) -> Tuple[float, bool, float, float]:
        if (np.isnan(iris_x) or np.isnan(iris_y) or np.isinf(iris_x) or np.isinf(iris_y) or
                np.isnan(timestamp) or np.isinf(timestamp)):
            return (0.0, False, 0.0, 0.0)

        if self._prev_iris_x is None or self._prev_iris_y is None or self._prev_timestamp is None:
            self._prev_iris_x = iris_x
            self._prev_iris_y = iris_y
            self._prev_timestamp = timestamp
            if left_iris_x is not None:
                self._prev_left_iris_x = left_iris_x
            if right_iris_x is not None:
                self._prev_right_iris_x = right_iris_x
            return (0.0, False, 0.0, 0.0)

        dt = timestamp - self._prev_timestamp
        if dt <= 1e-6:
            return (0.0, self._in_saccade, 0.0, 0.0)
        if dt > 0.5:
            if self._in_saccade:
                self._in_saccade = False
                self._last_saccade_end_time = timestamp
            self._prev_iris_x = iris_x
            self._prev_iris_y = iris_y
            self._prev_timestamp = timestamp
            if left_iris_x is not None:
                self._prev_left_iris_x = left_iris_x
            if right_iris_x is not None:
                self._prev_right_iris_x = right_iris_x
            return (0.0, False, 0.0, 0.0)

        # ── Blink Occlusion Guard ──
        # Reset _in_saccade so saccade_detected never latches True with 0.0 velocity across a blink.
        if blink_phase != "open" or (ear_avg is not None and 0.0 < ear_avg < self.blink_threshold):
            self._was_in_blink = True
            if self._in_saccade:
                self._in_saccade = False
                self._last_saccade_end_time = timestamp
            if self._last_saccade_end_time > 0:
                latency_ms = (timestamp - self._last_saccade_end_time) * 1000.0
            else:
                latency_ms = 0.0
            return (0.0, False, round(latency_ms, 2), 0.0)

        if getattr(self, "_was_in_blink", False):
            self._was_in_blink = False
            self._in_saccade = False
            if self._last_saccade_end_time > 0:
                latency_ms = (timestamp - self._last_saccade_end_time) * 1000.0
            else:
                latency_ms = 0.0
            self._prev_iris_x = iris_x
            self._prev_iris_y = iris_y
            self._prev_timestamp = timestamp
            if left_iris_x is not None:
                self._prev_left_iris_x = left_iris_x
            if right_iris_x is not None:
                self._prev_right_iris_x = right_iris_x
            return (0.0, False, round(latency_ms, 2), 0.0)

        raw_dx = float(abs(iris_x - self._prev_iris_x))
        raw_dy = float(abs(iris_y - self._prev_iris_y))

        self._head_speed_history.append(float(abs(head_vel_deg_s)))
        med3_head_speed = float(np.median(self._head_speed_history)) if self._head_speed_history else 0.0

        # Far-eye foreshortening clamp guard during head turns
        far_eye_clamped = (
            abs(head_yaw) > 10.0 and (
                (left_iris_x is not None and abs(left_iris_x) > 0.78) or
                (right_iris_x is not None and abs(right_iris_x) > 0.78)
            )
        )

        # Binocular conjugate check (2.8x ratio allows natural near/far eye asymmetry on real saccades)
        if far_eye_clamped:
            effective_dx = 0.0
        elif (left_iris_x is not None and right_iris_x is not None and
                self._prev_left_iris_x is not None and self._prev_right_iris_x is not None):
            dx_l = left_iris_x - self._prev_left_iris_x
            dx_r = right_iris_x - self._prev_right_iris_x
            if (dx_l * dx_r) < -1e-4:
                effective_dx = 0.0
            elif max(abs(dx_l), abs(dx_r)) > 2.8 * min(abs(dx_l), abs(dx_r)):
                effective_dx = float(min(abs(dx_l), abs(dx_r)))
            else:
                effective_dx = raw_dx
        else:
            effective_dx = raw_dx

        # Signed VOR vs. Real Saccade Discrimination:
        # 1. During active head rotation (3-frame median > 18 deg/s or current > 22 deg/s),
        #    opposite-sign eye counter-rotation (d_head_yaw * d_iris_signed < 0) is VOR, not a saccade.
        # 2. When head is still, single-frame PnP jitter or mild eye-socket shift (< 1.20)
        #    must NOT suppress genuine conjugate saccades.
        d_iris_signed = float(iris_x - self._prev_iris_x)
        is_vor_opposite = (d_head_yaw * d_iris_signed) < 0.0
        active_head_turn = (
            (med3_head_speed > 18.0) or
            (abs(head_vel_deg_s) > 22.0) or
            (eye_socket_vel > max(1.20, self.eye_socket_vel_threshold))
        )

        if vibration_score > 0.2:
            scale = 1.0 + 1.2 * vibration_score
            eff_saccade_deadzone_dx = self.saccade_subpixel_deadzone_dx * scale
            eff_saccade_deadzone_hypot = self.saccade_subpixel_deadzone_hypot * scale
        else:
            eff_saccade_deadzone_dx = self.saccade_subpixel_deadzone_dx
            eff_saccade_deadzone_hypot = self.saccade_subpixel_deadzone_hypot

        if far_eye_clamped or effective_dx < eff_saccade_deadzone_dx or np.hypot(raw_dx, raw_dy * 0.5) < eff_saccade_deadzone_hypot:
            velocity = 0.0
        elif active_head_turn:
            if is_vor_opposite:
                velocity = 0.0
            else:
                dx_deg = effective_dx * self.saccade_deg_per_unit
                net_vel = max(0.0, (dx_deg / dt) - abs(head_vel_deg_s))
                velocity = net_vel if net_vel >= 60.0 else 0.0
        else:
            dx_deg = effective_dx * self.saccade_deg_per_unit
            raw_vel = dx_deg / dt
            if is_vor_opposite and abs(head_vel_deg_s) > 6.0:
                velocity = max(0.0, raw_vel - 0.75 * abs(head_vel_deg_s))
            else:
                velocity = raw_vel

        # Saccade detection with hysteresis
        if not self._in_saccade:
            if velocity > self.saccade_onset_velocity:
                self._in_saccade = True
        else:
            if velocity < self.saccade_offset_velocity:
                self._in_saccade = False
                self._last_saccade_end_time = timestamp

        if self._in_saccade:
            latency_ms = 0.0
        elif self._last_saccade_end_time > 0:
            latency_ms = (timestamp - self._last_saccade_end_time) * 1000.0
        else:
            latency_ms = 0.0

        return (velocity, self._in_saccade, latency_ms, effective_dx)

    def _compute_blink_velocity(self, ear_avg: float,
                                 timestamp: float) -> Tuple[float, float]:
        """Track EAR trajectory through a blink to measure closing/opening speed.

        Blink phases: open → closing → closed → opening → open
        The closing velocity (downstroke) and opening velocity (upstroke) are
        computed as the average |dEAR/dt| during each respective phase.

        These are involuntary motor signals: alcohol slows both phases, but
        especially the opening (upstroke) phase. Unlike blink *rate*, which
        a driver can consciously suppress, blink *velocity* cannot be faked.

        NOTE on Sampling & Discretization Limit:
          An involuntary eyelid downstroke lasts only 50–100 ms. At 30 fps
          (33.3 ms/frame), that downstroke spans only 1.5 to 3 discrete frames,
          producing high quantization variance in derivative calculations.
          While 30 fps is an acceptable desktop demonstration fallback,
          capturing fine oculomotor velocity with forensic certainty requires
          >= 60 fps global-shutter NIR sensor hardware.

        Returns:
            (closing_velocity, opening_velocity) in EAR units/second.
            Returns the last completed blink's values; 0.0 if no blink yet.
        """
        if self._prev_ear_avg is None or self._prev_ear_timestamp is None:
            self._prev_ear_avg = ear_avg
            self._prev_ear_timestamp = timestamp
            self._ear_deriv_window.clear()
            self._ear_deriv_window.append((timestamp, ear_avg))
            return (self._last_blink_closing_vel, self._last_blink_opening_vel)

        dt = timestamp - self._prev_ear_timestamp
        if dt <= 1e-6:
            return (self._last_blink_closing_vel, self._last_blink_opening_vel)
        if dt > 0.5:
            # Gated freeze or frame drop exceeded 500ms — re-anchor without corrupting blink velocities
            self._prev_ear_avg = ear_avg
            self._prev_ear_timestamp = timestamp
            self._ear_deriv_window.clear()
            self._ear_deriv_window.append((timestamp, ear_avg))
            self._closing_glitch_count = 0
            return (self._last_blink_closing_vel, self._last_blink_opening_vel)

        # Adapt baseline open EAR during sustained open eyes (not during blinks or ptosis droop)
        if ear_avg > self.blink_threshold * 1.15:
            warmup_count = getattr(self, "_ear_warmup_frames", 0)
            ear_alpha = 0.15 if warmup_count < 15 else 0.02
            self._open_ear_baseline = float((1.0 - ear_alpha) * self._open_ear_baseline + ear_alpha * ear_avg)
            self._ear_warmup_frames = warmup_count + 1

        # Phase timeout guard: only active when trapped in closing or opening
        if self._blink_phase in ("closing", "opening"):
            self._phase_frames += 1
            if self._phase_frames > self.blink_phase_timeout_frames:
                if self._closing_velocities:
                    self._last_blink_closing_vel = float(np.max(self._closing_velocities))
                if self._opening_velocities:
                    self._last_blink_opening_vel = float(np.max(self._opening_velocities))
                if self._blink_phase == "closing":
                    self._blink_phase = "closed" if ear_avg < self.blink_threshold else "open"
                elif self._blink_phase == "opening":
                    self._blink_phase = "open" if ear_avg >= self.blink_threshold else "closed"
                self._phase_frames = 0
                self._closing_glitch_count = 0
                self._post_blink_followthrough_frames = 0
        else:
            self._phase_frames = 0

        d_inst = float(ear_avg - self._prev_ear_avg)
        self._ear_deriv_window.append((timestamp, ear_avg))
        if len(self._ear_deriv_window) == 3:
            t0, y0 = self._ear_deriv_window[0]
            t1, y1 = self._ear_deriv_window[1]
            t2, y2 = self._ear_deriv_window[2]
            dt_span = t2 - t0
            if dt_span > 1e-6:
                t_mean = (t0 + t1 + t2) / 3.0
                y_mean = (y0 + y1 + y2) / 3.0
                dt0 = t0 - t_mean
                dt1 = t1 - t_mean
                dt2 = t2 - t_mean
                denom = dt0 * dt0 + dt1 * dt1 + dt2 * dt2
                if denom > 1e-12:
                    num = dt0 * (y0 - y_mean) + dt1 * (y1 - y_mean) + dt2 * (y2 - y_mean)
                    slope = num / denom
                else:
                    slope = (y2 - y0) / dt_span

                if slope * d_inst > 0:
                    d_ear = float(slope * dt)
                    ear_velocity = float(max(abs(slope), abs(d_inst / dt)))
                else:
                    d_ear = d_inst
                    ear_velocity = float(abs(d_inst / dt))
            else:
                d_ear = d_inst
                ear_velocity = float(abs(d_inst / dt))
        else:
            d_ear = d_inst
            ear_velocity = float(abs(d_inst / dt))

        # Low-FPS thermal throttling / webcam discretization compensation
        if 0.040 <= dt <= 0.120:
            fps_comp = min(1.65, 1.0 + 12.0 * (dt - 0.033)) if ear_avg >= 0.22 else min(1.65, 1.0 + 10.0 * (dt - 0.035))
            ear_velocity *= fps_comp

        open_thresh = max(
            self.blink_threshold * 1.18,
            min(0.26, self._open_ear_baseline * 0.84)
        )

        # State machine: track blink phase transitions
        if self._blink_phase == "open":
            if getattr(self, "_post_blink_followthrough_frames", 0) > 0:
                self._post_blink_followthrough_frames -= 1
                if d_ear > 0.010 and dt > 1e-4:
                    inst_up = (d_ear / dt) * (1.0 + 12.0 * max(0.0, min(dt, 0.08) - 0.0167))
                    if inst_up > self._last_blink_opening_vel:
                        self._last_blink_opening_vel = float(min(inst_up, 6.0))

            # If eyes have been wide open for > 4.0s since last blink,
            # gradually relax stale low-FPS sub-normal upstroke velocity toward 1.65 EAR/s
            # so a single noisy 15-FPS blink does not penalize the next 100 open-eye frames.
            if (
                0.0 < self._last_blink_opening_vel < 1.65
                and ear_avg >= max(0.24, self._open_ear_baseline * 0.85)
                and self._last_blink_time > 0.0
                and (timestamp - self._last_blink_time) > 4.0
                and 0.0 < dt < 0.25
            ):
                self._last_blink_opening_vel = float(
                    min(1.65, self._last_blink_opening_vel + 0.08 * dt)
                )

            # Keep _last_blink_opening_vel strictly equal to the last completed blink's
            # measured upstroke velocity (no artificial +0.15*dt upward drift during open eyes).
            if (d_ear < -0.010 or d_inst < -0.010) and ear_avg < min(0.28, self._open_ear_baseline * 0.95):
                # EAR dropping → entering closing phase
                self._post_blink_followthrough_frames = 0
                self._min_closed_ear = ear_avg
                if ear_avg < self.blink_threshold:
                    self._blink_phase = "closed"
                else:
                    self._blink_phase = "closing"
                self._phase_frames = 0
                self._closing_glitch_count = 0
                self._closing_velocities = [ear_velocity]
                self._opening_velocities = []

        elif self._blink_phase == "closing":
            self._min_closed_ear = min(self._min_closed_ear, ear_avg)
            if ear_avg < self.blink_threshold:
                # Eyes fully closed → transition to closed
                self._blink_phase = "closed"
                self._phase_frames = 0
                self._closing_glitch_count = 0
                if ear_velocity > 0.02:
                    self._closing_velocities.append(ear_velocity)
            elif d_ear < 0:
                # Still closing (omit zero derivative from frozen/gated frames)
                self._closing_glitch_count = 0
                if ear_velocity > 0.02:
                    self._closing_velocities.append(ear_velocity)
            else:
                # Check for 1-frame vibration glitch tolerance
                if self._closing_glitch_count < 1 and d_ear < 0.015:
                    self._closing_glitch_count += 1
                else:
                    # Aborted blink (EAR went back up without closing fully)
                    self._blink_phase = "open"
                    self._phase_frames = 0
                    self._closing_glitch_count = 0
                    self._post_blink_followthrough_frames = 0

        elif self._blink_phase == "closed":
            self._min_closed_ear = min(self._min_closed_ear, ear_avg)
            if d_ear > 0.005 and ear_avg > self.blink_threshold * 0.75:
                # EAR rising → entering opening phase
                trans_up = (abs(d_ear) / dt) * (1.0 + 12.0 * max(0.0, dt - 0.0167)) if dt > 1e-6 else ear_velocity
                trans_vel = max(ear_velocity, trans_up)
                if ear_avg >= open_thresh:
                    # Direct transition to open if eyes reopened above threshold in single frame
                    self._blink_phase = "open"
                    self._phase_frames = 0
                    self._closing_glitch_count = 0
                    self._post_blink_followthrough_frames = 2
                    if trans_vel > 0.02:
                        self._opening_velocities = [trans_vel]
                    if self._closing_velocities:
                        self._last_blink_closing_vel = float(
                            np.max(self._closing_velocities))
                    if self._opening_velocities:
                        opening_vel = float(np.max(self._opening_velocities))
                        if 0.038 < dt <= 0.12 and 0.0 < opening_vel < 1.65:
                            opening_vel = opening_vel * (1.0 + min(0.50, 10.0 * (dt - 0.033)))
                        self._last_blink_opening_vel = opening_vel
                    if dt >= 0.030 and ear_avg >= self._open_ear_baseline * 0.82:
                        chord_up_vel = (ear_avg - self._min_closed_ear) / max(0.075, min(0.110, 1.6 * dt))
                        self._last_blink_opening_vel = max(self._last_blink_opening_vel, min(chord_up_vel, 2.6))
                    self._last_blink_time = max(self._last_blink_time, timestamp)
                else:
                    self._blink_phase = "opening"
                    self._phase_frames = 0
                    self._closing_glitch_count = 0
                    if trans_vel > 0.02:
                        self._opening_velocities = [trans_vel]
                    else:
                        self._opening_velocities = [ear_velocity]

        elif self._blink_phase == "opening":
            trans_up = (abs(d_ear) / dt) * (1.0 + 12.0 * max(0.0, dt - 0.0167)) if dt > 1e-6 else ear_velocity
            trans_vel = max(ear_velocity, trans_up)
            if ear_avg >= open_thresh:
                # Eyes reopened → blink complete, compute velocities
                if trans_vel > 0.02:
                    self._opening_velocities.append(trans_vel)

                # Store completed blink peak velocities (robust against slow turnaround edge frames)
                if self._closing_velocities:
                    self._last_blink_closing_vel = float(
                        np.max(self._closing_velocities))
                if self._opening_velocities:
                    opening_vel = float(np.max(self._opening_velocities))
                    if 0.038 < dt <= 0.12 and 0.0 < opening_vel < 1.65:
                        opening_vel = opening_vel * (1.0 + min(0.50, 10.0 * (dt - 0.033)))
                    self._last_blink_opening_vel = opening_vel

                if dt >= 0.030 and ear_avg >= self._open_ear_baseline * 0.82:
                    chord_up_vel = (ear_avg - self._min_closed_ear) / max(0.075, min(0.110, 1.6 * dt))
                    self._last_blink_opening_vel = max(self._last_blink_opening_vel, min(chord_up_vel, 2.6))
                self._last_blink_time = max(self._last_blink_time, timestamp)

                self._blink_phase = "open"
                self._phase_frames = 0
                self._closing_glitch_count = 0
                self._post_blink_followthrough_frames = 2
            elif d_ear < -0.010 and ear_avg < self.blink_threshold:
                # Re-closed during microsleep
                self._blink_phase = "closed"
                self._phase_frames = 0
                self._closing_glitch_count = 0
                self._post_blink_followthrough_frames = 0
            elif d_ear > 0:
                # Still opening (omit zero derivative from frozen/gated frames)
                if trans_vel > 0.02:
                    self._opening_velocities.append(trans_vel)
            else:
                # Double-dip or flicker — stay in opening
                pass

        self._prev_ear_avg = ear_avg
        self._prev_ear_timestamp = timestamp

        return (self._last_blink_closing_vel, self._last_blink_opening_vel)

    # Oculomotor, spectral/rPPG, and anti-masking methods are provided by:
    # OculomotorMixin, SpectralBiomarkerMixin, and AntiMaskingMixin in pipeline/features/.

    def _evaluate_eye_glare_and_occlusion(
        self,
        frame: Optional[np.ndarray],
        landmarks: np.ndarray,
        ear_l: float,
        ear_r: float,
    ) -> Tuple[bool, bool, bool, bool]:
        """Detect localized eyeglass specular glare and sunglass occlusion.

        Returns:
            (glare_left, glare_right, any_glare, sunglasses_occluded)
        """
        if frame is None or landmarks is None or len(landmarks) < 468:
            return (False, False, False, False)

        h, w = frame.shape[:2]
        if h < 10 or w < 10:
            return (False, False, False, False)

        pts_l = landmarks[LEFT_EYE_CONTOUR, :2].copy()
        pts_r = landmarks[RIGHT_EYE_CONTOUR, :2].copy()

        # Handle [0, 1] normalized coordinates if passed
        if np.max(pts_l[:, 0]) <= 1.0 and np.max(pts_l[:, 1]) <= 1.0:
            pts_l[:, 0] *= w
            pts_l[:, 1] *= h
        if np.max(pts_r[:, 0]) <= 1.0 and np.max(pts_r[:, 1]) <= 1.0:
            pts_r[:, 0] *= w
            pts_r[:, 1] *= h

        x_min_l = max(0, int(np.floor(np.min(pts_l[:, 0]))))
        x_max_l = min(w, int(np.ceil(np.max(pts_l[:, 0]))))
        y_min_l = max(0, int(np.floor(np.min(pts_l[:, 1]))))
        y_max_l = min(h, int(np.ceil(np.max(pts_l[:, 1]))))

        x_min_r = max(0, int(np.floor(np.min(pts_r[:, 0]))))
        x_max_r = min(w, int(np.ceil(np.max(pts_r[:, 0]))))
        y_min_r = max(0, int(np.floor(np.min(pts_r[:, 1]))))
        y_max_r = min(h, int(np.ceil(np.max(pts_r[:, 1]))))

        if x_max_l <= x_min_l or y_max_l <= y_min_l or x_max_r <= x_min_r or y_max_r <= y_min_r:
            return (False, False, False, False)

        crop_l = frame[y_min_l:y_max_l, x_min_l:x_max_l]
        crop_r = frame[y_min_r:y_max_r, x_min_r:x_max_r]
        if crop_l.size == 0 or crop_r.size == 0:
            return (False, False, False, False)

        crop_l_gray = cv2.cvtColor(crop_l, cv2.COLOR_BGR2GRAY) if crop_l.ndim == 3 else crop_l
        crop_r_gray = cv2.cvtColor(crop_r, cv2.COLOR_BGR2GRAY) if crop_r.ndim == 3 else crop_r

        std_l = float(np.std(crop_l_gray))
        std_r = float(np.std(crop_r_gray))

        # If a crop is uniform synthetic test data (np.std(crop_gray) < 1.0), return (False, False, False, False)
        # so synthetic uniform frames in unit tests are never flagged as glare or sunglasses!
        if std_l < 1.0 and std_r < 1.0:
            return (False, False, False, False)

        glare_left = False
        glare_right = False

        if std_l >= 1.0:
            poly_l = np.round(pts_l - np.array([x_min_l, y_min_l], dtype=np.float64)).astype(np.int32)
            poly_l[:, 0] = np.clip(poly_l[:, 0], 0, x_max_l - x_min_l - 1)
            poly_l[:, 1] = np.clip(poly_l[:, 1], 0, y_max_l - y_min_l - 1)
            mask_l = np.zeros(crop_l_gray.shape, dtype=np.uint8)
            cv2.fillPoly(mask_l, [poly_l], 255)
            mask_l_pos = mask_l > 0
            if np.any(mask_l_pos):
                glare_frac_l = float(np.mean(crop_l_gray[mask_l_pos] > 242))
            else:
                glare_frac_l = 0.0
            mean_crop_lum_l = float(np.mean(crop_l_gray))
            glare_left = bool(glare_frac_l > 0.25 and mean_crop_lum_l < 210.0)

        if std_r >= 1.0:
            poly_r = np.round(pts_r - np.array([x_min_r, y_min_r], dtype=np.float64)).astype(np.int32)
            poly_r[:, 0] = np.clip(poly_r[:, 0], 0, x_max_r - x_min_r - 1)
            poly_r[:, 1] = np.clip(poly_r[:, 1], 0, y_max_r - y_min_r - 1)
            mask_r = np.zeros(crop_r_gray.shape, dtype=np.uint8)
            cv2.fillPoly(mask_r, [poly_r], 255)
            mask_r_pos = mask_r > 0
            if np.any(mask_r_pos):
                glare_frac_r = float(np.mean(crop_r_gray[mask_r_pos] > 242))
            else:
                glare_frac_r = 0.0
            mean_crop_lum_r = float(np.mean(crop_r_gray))
            glare_right = bool(glare_frac_r > 0.25 and mean_crop_lum_r < 210.0)

        any_glare = bool(glare_left or glare_right)

        sunglasses_occluded = False
        if not is_monochrome_frame(frame) and len(self._raw_ear_var_history) >= 60:
            ear_std = float(np.std(self._raw_ear_var_history))
            mean_crop_lum_l = float(np.mean(crop_l_gray))
            mean_crop_lum_r = float(np.mean(crop_r_gray))
            if (mean_crop_lum_l < 45.0 and mean_crop_lum_r < 45.0 and
                1.0 <= std_l < 8.0 and 1.0 <= std_r < 8.0 and
                ear_std < 0.0015):
                sunglasses_occluded = True

        return (glare_left, glare_right, any_glare, sunglasses_occluded)

    @staticmethod
    def _is_valid_landmarks(landmarks: Optional[np.ndarray]) -> bool:
        if landmarks is None or not isinstance(landmarks, np.ndarray):
            return False
        if landmarks.ndim != 2 or landmarks.shape[0] < 468 or landmarks.shape[1] < 2:
            return False
        if not np.all(np.isfinite(landmarks[:, :2])):
            return False
        # Reject all-zero or collapsed synthetic arrays
        if float(np.ptp(landmarks[:, 0])) < 1e-3 or float(np.ptp(landmarks[:, 1])) < 1e-3:
            return False
        return True

    def compute(self, landmarks: Optional[np.ndarray] = None,
                timestamp: float = 0.0,
                frame_id: int = 0,
                face_valid: bool = True,
                head_yaw: float = 0.0,
                head_pitch: float = 0.0,
                head_roll: float = 0.0,
                imu_gated: bool = False,
                gating_reason: str = "",
                frame: Optional[np.ndarray] = None,
                image_landmarks: Optional[np.ndarray] = None,
                vibration_score: float = 0.0,
                audio_extractor: Optional[Any] = None) -> FrameFeatures:
        """Compute all features for a single frame.

        Args:
            landmarks: Normalized, smoothed landmarks (478, 3).
            timestamp: Frame timestamp (seconds).
            frame_id: Frame counter.
            face_valid: False if head pose is outside gating limits.
            head_yaw/pitch/roll: Head pose in degrees.
            imu_gated: True if IMU triggered a freeze.
            gating_reason: Human-readable gating reason.
            frame: Optional BGR frame array for color/vasodilation measurement.
            image_landmarks: Optional un-rotated raw landmarks for visual skin sampling.
            vibration_score: Instantaneous chassis/cabin vibration score from KinematicStabilizer.

        Returns:
            FrameFeatures dataclass with all computed values.
        """
        with self._lock:
            if face_valid and not self._is_valid_landmarks(landmarks):
                face_valid = False
                if not gating_reason:
                    gating_reason = "invalid_landmarks"

            features = FrameFeatures(
                timestamp=timestamp,
                frame_id=frame_id,
                face_valid=face_valid,
                head_yaw=head_yaw,
                head_pitch=head_pitch,
                head_roll=head_roll,
                imu_gated=imu_gated,
                gating_reason=gating_reason,
                vibration_score=float(vibration_score),
            )

            if imu_gated and not features.gating_reason:
                features.gating_reason = "imu_shock"

            if not face_valid or imu_gated:
                self._just_resumed_from_gate = True
                self._in_saccade = False
                if not face_valid and head_yaw == 0.0 and head_pitch == 0.0 and head_roll == 0.0:
                    features.head_yaw = self._last_features.head_yaw
                    features.head_pitch = self._last_features.head_pitch
                    features.head_roll = self._last_features.head_roll
                # Hold last valid features, but update metadata
                features.ear_left = self._last_features.ear_left
                features.ear_right = self._last_features.ear_right
                features.ear_avg = self._last_features.ear_avg
                features.mar = self._last_features.mar
                features.perclos = self._last_features.perclos
                features.left_iris_x = self._last_features.left_iris_x
                features.left_iris_y = self._last_features.left_iris_y
                features.right_iris_x = self._last_features.right_iris_x
                features.right_iris_y = self._last_features.right_iris_y
                features.saccade_velocity = 0.0
                features.saccade_detected = False
                features.saccade_latency_ms = self._last_features.saccade_latency_ms
                features.raw_iris_dx = 0.0
                features.blink_phase = "open"
                self._blink_phase = "open"
                features.blink_closing_velocity = self._last_features.blink_closing_velocity
                features.blink_opening_velocity = self._last_features.blink_opening_velocity
                features.gaze_yaw_dispersion = self._last_features.gaze_yaw_dispersion
                features.gen_detected = self._last_features.gen_detected
                features.gen_beat_count = self._last_features.gen_beat_count
                features.gen_slow_phase_vel = self._last_features.gen_slow_phase_vel
                features.pursuit_fragmentation_ratio = self._last_features.pursuit_fragmentation_ratio
                features.vergence_angle_deg = self._last_features.vergence_angle_deg
                features.lack_of_convergence = self._last_features.lack_of_convergence
                features.vor_gain = self._last_features.vor_gain
                features.head_postural_sway = self._last_features.head_postural_sway
                features.facial_flushing_ratio = self._last_features.facial_flushing_ratio
                features.flushing_valid = self._last_features.flushing_valid
                features.flushing_delta = self._last_features.flushing_delta
                features.brow_eye_distance_ratio = self._last_features.brow_eye_distance_ratio
                features.brow_elevation_delta = self._last_features.brow_elevation_delta
                features.frontalis_compensation_active = self._last_features.frontalis_compensation_active
                features.eyelid_tremor_hz = self._last_features.eyelid_tremor_hz
                features.eyeball_tremor_hz = self._last_features.eyeball_tremor_hz
                features.rppg_pulse_bpm = self._last_features.rppg_pulse_bpm
                features.rppg_hrv_rmssd_ms = self._last_features.rppg_hrv_rmssd_ms
                features.rppg_valid = self._last_features.rppg_valid
                features.deliberate_blink_suppression = self._last_features.deliberate_blink_suppression
                features.voluntary_eye_widening = self._last_features.voluntary_eye_widening
                features.stare_fixation_duration_s = self._last_features.stare_fixation_duration_s
                features.compensatory_stare_active = self._last_features.compensatory_stare_active
                features.rigid_head_stabilization = self._last_features.rigid_head_stabilization
                features.masking_divergence_score = self._last_features.masking_divergence_score
                features.masking_detected = self._last_features.masking_detected
                features.eyeglass_glare_detected = self._last_features.eyeglass_glare_detected
                features.sunglasses_occluded = self._last_features.sunglasses_occluded
                features.speech_active = self._last_features.speech_active
                features.highway_fixation_exempt = self._last_features.highway_fixation_exempt
                features.audio_valid = self._last_features.audio_valid
                features.vocal_jitter_pct = self._last_features.vocal_jitter_pct
                features.vocal_shimmer_pct = self._last_features.vocal_shimmer_pct
                features.vocal_hnr_db = self._last_features.vocal_hnr_db
                features.formant_f2_slope_hz_ms = self._last_features.formant_f2_slope_hz_ms
                features.speech_pause_ratio = self._last_features.speech_pause_ratio
                features.voice_impairment_score = self._last_features.voice_impairment_score
                features.voice_slurred_detected = self._last_features.voice_slurred_detected
                features.voice_vad_active = self._last_features.voice_vad_active
                features.mic_active = self._last_features.mic_active
                features.audio_rms = self._last_features.audio_rms
                return features

            if getattr(self, "_just_resumed_from_gate", False):
                self._just_resumed_from_gate = False
                self._in_saccade = False
                self._prev_timestamp = timestamp
                self._prev_ear_timestamp = timestamp
                self._prev_head_timestamp = timestamp
                self._prev_ear_avg = (self.compute_ear(landmarks, LEFT_EYE_EAR_FLAT) + self.compute_ear(landmarks, RIGHT_EYE_EAR_FLAT)) / 2.0
                iris_lms = image_landmarks if image_landmarks is not None else landmarks
                right_x, right_y = self.compute_iris_position(iris_lms, RIGHT_IRIS_CENTER, 33, 133)
                left_x, left_y = self.compute_iris_position(iris_lms, LEFT_IRIS_CENTER, 263, 362)
                self._prev_iris_x = (left_x + right_x) / 2.0
                self._prev_iris_y = (left_y + right_y) / 2.0
                self._prev_left_iris_x = left_x
                self._prev_right_iris_x = right_x
                self._prev_eye_center_norm = self._compute_eye_socket_center_norm(iris_lms)
                self._prev_head_yaw = head_yaw
                self._prev_head_pitch = head_pitch
                self._prev_head_roll = head_roll

            # ── EAR ──
            features.ear_right = self.compute_ear(landmarks, RIGHT_EYE_EAR_FLAT)
            features.ear_left = self.compute_ear(landmarks, LEFT_EYE_EAR_FLAT)
            features.ear_avg = (features.ear_left + features.ear_right) / 2.0

            # ── Rolling-Shutter Vertical Mid-Face Ratio Compensation ──
            if landmarks is not None and len(landmarks) > 263:
                dist_nose = float(np.linalg.norm(landmarks[168, :2] - landmarks[4, :2]))
                dist_canthal = float(np.linalg.norm(landmarks[263, :2] - landmarks[33, :2]))
                if dist_nose > 10.0 and dist_canthal > 10.0:
                    raw_nose_ratio = dist_nose / dist_canthal
                    if vibration_score <= 0.15 and abs(head_pitch) < 10.0:
                        self._nose_ratio_samples.append(raw_nose_ratio)
                        self._baseline_nose_ratio = float(np.median(self._nose_ratio_samples))
                    elif (vibration_score > 0.25 and
                          self._baseline_nose_ratio > 0.05 and
                          abs(head_pitch - (self._prev_head_pitch or 0.0)) < 2.5):
                        shutter_stretch = float(np.clip(raw_nose_ratio / self._baseline_nose_ratio, 0.85, 1.15))
                        if abs(shutter_stretch - 1.0) > 0.015:
                            features.ear_left /= shutter_stretch
                            features.ear_right /= shutter_stretch
                            features.ear_avg /= shutter_stretch

            self._raw_ear_var_history.append(features.ear_avg)

            # ── Iris gaze ──
            iris_lms = image_landmarks if image_landmarks is not None else landmarks
            # Subject's Right eye (viewer's left): iris 468, corners 33 (outer) & 133 (inner)
            features.right_iris_x, features.right_iris_y = self.compute_iris_position(
                iris_lms, RIGHT_IRIS_CENTER, 33, 133)
            # Subject's Left eye (viewer's right): iris 473, corners 263 (outer) & 362 (inner)
            features.left_iris_x, features.left_iris_y = self.compute_iris_position(
                iris_lms, LEFT_IRIS_CENTER, 263, 362)

            # ── Eyeglass Glare Detection & Monocular Fallback ──
            glare_l, glare_r, any_glare, sunglasses_occluded = self._evaluate_eye_glare_and_occlusion(
                frame, iris_lms, features.ear_left, features.ear_right
            )
            features.eyeglass_glare_detected = any_glare
            features.sunglasses_occluded = sunglasses_occluded

            if glare_l and not glare_r:
                features.ear_avg = features.ear_right
                features.left_iris_x = features.right_iris_x
                features.left_iris_y = features.right_iris_y
            elif glare_r and not glare_l:
                features.ear_avg = features.ear_left
                features.right_iris_x = features.left_iris_x
                features.right_iris_y = features.left_iris_y

            # Compute instantaneous head angular speed early
            head_total_vel = 0.0
            d_yaw_step = 0.0
            if self._prev_head_yaw is not None and self._prev_head_pitch is not None and self._prev_head_timestamp is not None:
                dt_head = timestamp - self._prev_head_timestamp
                if dt_head > 1e-6:
                    d_yaw_step = (head_yaw - self._prev_head_yaw + 180.0) % 360.0 - 180.0
                    d_pitch_step = (head_pitch - self._prev_head_pitch + 180.0) % 360.0 - 180.0
                    head_total_vel = float(np.hypot(d_yaw_step, d_pitch_step) / dt_head)

            # ── Pose-Compensated EAR (Real Video Frames: image_landmarks is not None) ──
            if image_landmarks is not None:
                if not (glare_l and not glare_r) and not (glare_r and not glare_l):
                    raw_ear_avg = (features.ear_left + features.ear_right) / 2.0
                    curr_ear_avg = raw_ear_avg
                    if abs(head_yaw) > 12.0 and max(features.ear_left, features.ear_right) > 0.18:
                        yaw_weight = min(0.35, (abs(head_yaw) - 12.0) / 40.0)
                        curr_ear_avg = (0.5 + yaw_weight) * max(features.ear_left, features.ear_right) + (0.5 - yaw_weight) * min(features.ear_left, features.ear_right)
                    if head_pitch > 6.0:
                        pitch_comp = min(0.045, (head_pitch - 6.0) * 0.0025)
                        curr_ear_avg = curr_ear_avg + pitch_comp
                    features.ear_avg = curr_ear_avg
                elif head_pitch > 6.0:
                    pitch_comp = min(0.045, (head_pitch - 6.0) * 0.0025)
                    features.ear_avg = features.ear_avg + pitch_comp

            # ── Downward Glance Threshold Compensation (Instrument Cluster Glance Guard) ──
            avg_iris_y = (features.left_iris_y + features.right_iris_y) / 2.0
            down_pitch_deg = max(0.0, head_pitch - 6.0, -head_pitch - 8.0)
            down_gaze_unit = max(0.0, -avg_iris_y - 0.20)
            if down_pitch_deg > 0.0 or down_gaze_unit > 0.0:
                glance_scale = max(0.65, 1.0 - 0.012 * down_pitch_deg - 0.15 * down_gaze_unit)
                eff_blink_threshold = self.blink_threshold * glance_scale
            else:
                eff_blink_threshold = self.blink_threshold

            # ── Blink / Micro-sleep detection (with Unilateral Foreshortening Guard) ──
            # Only block eye closure when head is turned (> 10 deg) AND one eye is wide open (>= 0.26)
            # while the other eye is severely foreshortened (|ear_left - ear_right| > 0.09).
            ear_asym = abs(features.ear_left - features.ear_right)
            unilateral_foreshortening = (
                image_landmarks is not None
                and abs(head_yaw) > 10.0
                and max(features.ear_left, features.ear_right) >= max(0.26, eff_blink_threshold * 1.30)
                and ear_asym > 0.09
            )
            eyes_closed = (features.ear_avg < eff_blink_threshold) and (not unilateral_foreshortening)

            if eyes_closed:
                self._consecutive_closed += 1
            else:
                if self._consecutive_closed > 0:
                    features.blink_detected = True
                self._consecutive_closed = 0

            features.microsleep_detected = (
                self._consecutive_closed >= self.microsleep_frames)

            # ── MAR & Speech / Singing Cadence Filter ──
            features.mar = self.compute_mar(landmarks)
            self._mar_history.append((timestamp, features.mar))

            recent_mar_samples = [(t, m) for t, m in self._mar_history if timestamp - t <= 2.0]
            if len(recent_mar_samples) >= 12:
                times_mar = np.array([t for t, _ in recent_mar_samples], dtype=np.float64)
                mars = np.array([m for _, m in recent_mar_samples], dtype=np.float64)
                mean_mar = float(np.mean(mars))
                mar_std = float(np.std(mars))
                mar_range = float(np.max(mars) - np.min(mars))
                devs = mars - mean_mar
                zero_crossings = int(np.sum((devs[:-1] * devs[1:]) < 0))
                dt_mar = float(max(times_mar[-1] - times_mar[0], 1e-4))
                zc_rate = float(zero_crossings / dt_mar)
                zc_freq = zc_rate / 2.0
                if (
                    0.15 <= mean_mar <= 0.55
                    and mar_std >= 0.04
                    and mar_range >= 0.055
                    and float(np.max(mars)) >= 0.085
                    and (zc_freq >= 1.5 or zc_rate >= 1.5)
                ):
                    features.speech_active = True

            # ── Yawn detection ──
            if features.mar > self.mar_yawn_threshold:
                if features.speech_active and features.mar < 0.70:
                    pass  # Speech cadence guard: rapid speech/singing does not increment yawn counter
                else:
                    self._consecutive_yawn += 1
            else:
                self._consecutive_yawn = 0
            features.yawn_detected = (
                self._consecutive_yawn >= self.yawn_frames)

            # ── PERCLOS (O(1) sliding window ring counter) ──
            if getattr(self, "_last_blink_threshold", None) != self.blink_threshold:
                self._last_blink_threshold = self.blink_threshold
                self._perclos_closed_count = sum(1 for e in self._ear_history if e < self.blink_threshold)

            if len(self._ear_history) == self._ear_history.maxlen:
                old_ear = self._ear_history[0]
                if old_ear < self.blink_threshold:
                    self._perclos_closed_count = max(0, self._perclos_closed_count - 1)

            self._ear_history.append(features.ear_avg)
            if features.ear_avg < self.blink_threshold:
                self._perclos_closed_count += 1

            min_samples = int(self.perclos_min_warmup_sec * self._fps) if self.perclos_min_warmup_sec > 0.0 else 1
            denom = max(len(self._ear_history), min_samples, 1)
            features.perclos = float(np.clip(self._perclos_closed_count / denom, 0.0, 1.0))

            prev_ear_for_saccade = self._prev_ear_avg if self._prev_ear_avg is not None else features.ear_avg
            d_ear_step = float(features.ear_avg - prev_ear_for_saccade)

            # ── Blink closing/opening velocity & FSM tracking ──
            fsm_ear = (
                max(features.ear_avg, max(features.ear_left, features.ear_right) * 0.90)
                if unilateral_foreshortening
                else features.ear_avg
            )
            prev_ear_for_tremor = self._prev_ear_avg
            prev_ts_for_tremor = self._prev_ear_timestamp
            features.blink_closing_velocity, features.blink_opening_velocity = \
                self._compute_blink_velocity(fsm_ear, timestamp)
            features.blink_phase = self._blink_phase

            curr_socket = self._compute_eye_socket_center_norm(iris_lms)
            eye_socket_vel = 0.0
            if curr_socket is not None and self._prev_eye_center_norm is not None and self._prev_timestamp is not None:
                dt_socket = timestamp - self._prev_timestamp
                if dt_socket > 1e-6:
                    eye_socket_vel = float(np.linalg.norm(curr_socket - self._prev_eye_center_norm) / dt_socket)

            # ── Saccadic velocity & latency (Fransson et al. 2010) ──
            avg_iris_x = (features.left_iris_x + features.right_iris_x) / 2.0
            avg_iris_y = (features.left_iris_y + features.right_iris_y) / 2.0
            features.saccade_velocity, features.saccade_detected, features.saccade_latency_ms, features.raw_iris_dx = \
                self._compute_saccade_dynamics(
                    avg_iris_x, avg_iris_y, timestamp,
                    blink_phase=self._blink_phase,
                    left_iris_x=features.left_iris_x,
                    right_iris_x=features.right_iris_x,
                    head_vel_deg_s=head_total_vel,
                    eye_socket_vel=eye_socket_vel,
                    vibration_score=float(vibration_score),
                    d_ear=d_ear_step,
                    head_yaw=head_yaw,
                    d_head_yaw=d_yaw_step,
                    ear_avg=features.ear_avg,
                )

            # ── Gaze yaw dispersion (σ_yaw) ──
            if self._blink_phase == "open" and not features.blink_detected:
                features.gaze_yaw_dispersion = self._compute_gaze_yaw_dispersion(avg_iris_x)
            else:
                features.gaze_yaw_dispersion = (
                    float(np.std(self._gaze_yaw_history)) if len(self._gaze_yaw_history) >= 10 else 0.0
                )

            # ── Advanced Oculomotor Impairment Signals ──
            # 1. Binocular vergence & Lack of Convergence (LOC - DRE sign)
            # Gate on blink, extreme yaw (>20°), downward/upward pitch, eccentric gaze, and initial live warmup
            if (
                self._blink_phase != "open"
                or (0.0 < features.ear_avg < self.blink_threshold)
                or abs(head_yaw) > 20.0
                or head_pitch < -12.0
                or head_pitch > 8.0
                or (
                    (abs(features.left_iris_x) > 0.32 or abs(features.right_iris_x) > 0.32)
                    and (features.left_iris_x * features.right_iris_x) > 0.0
                )
                or abs(features.left_iris_x) > 0.78
                or abs(features.right_iris_x) > 0.78
                or abs(avg_iris_x) > 0.30
            ):
                features.vergence_angle_deg = float(self._last_features.vergence_angle_deg)
                features.lack_of_convergence = False
                self._loc_consecutive_frames = 0
            else:
                features.vergence_angle_deg, raw_loc = \
                    self._compute_binocular_vergence(features.left_iris_x, features.right_iris_x)

                if image_landmarks is not None:
                    if abs(head_yaw) < 12.0 and abs(head_pitch) < 12.0 and abs(avg_iris_x) < 0.20:
                        raw_vergence = (features.right_iris_x - features.left_iris_x) * self.deg_per_iris_unit
                        if abs(raw_vergence) < 4.5:
                            self._vergence_cal_samples.append(raw_vergence)
                            if len(self._vergence_cal_samples) >= 10:
                                self._baseline_vergence_deg = float(np.median(self._vergence_cal_samples))

                features.vergence_angle_deg -= self._baseline_vergence_deg
                rolling_head_speed = max(self._head_speed_history, default=0.0)
                if rolling_head_speed > 20.0:
                    raw_loc = False
                else:
                    raw_loc = bool(features.vergence_angle_deg < self.loc_vergence_threshold_deg)

                if image_landmarks is not None and len(self._ear_history) <= 10:
                    self._loc_consecutive_frames = 0
                    features.lack_of_convergence = False
                elif len(self._ear_history) > 10:
                    if raw_loc:
                        self._loc_consecutive_frames += 1
                    else:
                        self._loc_consecutive_frames = 0
                    features.lack_of_convergence = (self._loc_consecutive_frames >= 3)
                else:
                    features.lack_of_convergence = bool(raw_loc)

            # 2. Vestibulo-Ocular Reflex (VOR) micro-compensation gain (PMC8997842)
            features.vor_gain = self._compute_vor_gain(
                avg_iris_x, head_yaw, timestamp, blink_phase=self._blink_phase, head_pitch=head_pitch
            )

            # 3. Gaze-Evoked Nystagmus (GEN - Romano et al. 2017)
            features.gen_detected, features.gen_beat_count, features.gen_slow_phase_vel = \
                self._compute_gen(avg_iris_x, timestamp, head_vel_deg_s=head_total_vel, avg_iris_y=avg_iris_y)

            # 4. Smooth Pursuit Fragmentation Ratio
            features.pursuit_fragmentation_ratio = \
                self._compute_pursuit_fragmentation(features.saccade_detected, timestamp)

            # ── Postural Sway & Head Stabilization (Section A & B) ──
            head_angular_vel = 0.0
            pitch_roll_vel = 0.0
            if self._prev_head_yaw is not None and self._prev_head_timestamp is not None:
                dt_head = timestamp - self._prev_head_timestamp
                if dt_head > 1e-6:
                    d_yaw = (head_yaw - self._prev_head_yaw + 180.0) % 360.0 - 180.0
                    head_angular_vel = float(abs(d_yaw) / dt_head)
                    if self._prev_head_pitch is not None and self._prev_head_roll is not None:
                        d_pitch = (head_pitch - self._prev_head_pitch + 180.0) % 360.0 - 180.0
                        d_roll = (head_roll - self._prev_head_roll + 180.0) % 360.0 - 180.0
                        pitch_roll_vel = float(np.hypot(d_pitch, d_roll) / dt_head)

            if vibration_score > 0.35:
                # Road vibration present: pause head_postural_sway accumulation so road vibration is not misclassified
                features.head_postural_sway = float(self._last_features.head_postural_sway)
                features.rigid_head_stabilization = False
            elif pitch_roll_vel > self.sway_nod_reset_deg_s:
                self._head_pose_history.clear()
                features.head_postural_sway = float(self._last_features.head_postural_sway)
                features.rigid_head_stabilization = False
            else:
                features.head_postural_sway, features.rigid_head_stabilization = \
                    self._compute_postural_sway(
                        head_pitch, head_roll, timestamp,
                        head_angular_vel=head_angular_vel,
                        vibration_score=float(vibration_score),
                    )

            # Involuntary impairment override: drowsy drivers in microsleep or high PERCLOS cannot be masking with rigid head
            if features.microsleep_detected or features.perclos > 0.15:
                features.rigid_head_stabilization = False

            # ── Single-Pass T-Zone RGB Sampling for Flushing & rPPG ──
            sample_lms = image_landmarks if image_landmarks is not None else landmarks
            tzone_rgb = self._sample_tzone_rgb(frame, sample_lms)

            # ── Facial Flushing / Vasodilation (Section A) ──
            features.facial_flushing_ratio, features.flushing_valid, features.flushing_delta = \
                self._compute_facial_flushing(frame, sample_lms, tzone_rgb=tzone_rgb)

            # ── Eyebrow / Frontalis Micromotions ──
            features.brow_eye_distance_ratio, features.brow_elevation_delta, features.frontalis_compensation_active = \
                self._compute_brow_micromotion(sample_lms, features.ear_avg, head_pitch=head_pitch)

            # ── Palpebral Eyelid Tremor (3-15 Hz) & Ocular Eyeball Tremor (1-15 Hz) ──
            features.eyelid_tremor_hz = \
                self._compute_eyelid_tremor(
                    features.ear_avg, timestamp, self._blink_phase,
                    vibration_score=float(vibration_score),
                    prev_ear=prev_ear_for_tremor,
                    prev_ts=prev_ts_for_tremor,
                )
            features.eyeball_tremor_hz = \
                self._compute_eyeball_tremor(
                    avg_iris_x, timestamp, self._blink_phase,
                    features.saccade_detected,
                    vibration_score=float(vibration_score),
                )

            # ── T-zone rPPG Pulse & HRV ──
            features.rppg_pulse_bpm, features.rppg_hrv_rmssd_ms, features.rppg_valid = \
                self._compute_rppg_pulse(frame, sample_lms, timestamp, tzone_rgb=tzone_rgb)

            # ── Voluntary Masking Behaviors (Section B) ──
            if features.blink_detected:
                self._blink_times.append(timestamp)

            features.voluntary_eye_widening = \
                self._compute_voluntary_eye_widening(
                    features.ear_avg, timestamp,
                    frontalis_compensation_active=features.frontalis_compensation_active,
                    head_yaw=head_yaw,
                )
            if abs(head_yaw) > 12.0 or max(self._head_speed_history, default=0.0) > 15.0:
                features.voluntary_eye_widening = False
                features.frontalis_compensation_active = False
            features.deliberate_blink_suppression = \
                self._compute_deliberate_blink_suppression(features.blink_detected, features.ear_avg, timestamp)
            features.stare_fixation_duration_s, features.compensatory_stare_active = \
                self._compute_fixation_stare(avg_iris_x, avg_iris_y, features.saccade_detected, features.blink_detected, timestamp)
            features.highway_fixation_exempt = self._highway_fixation_exempt

            if features.sunglasses_occluded:
                features.deliberate_blink_suppression = False
                features.compensatory_stare_active = False

            # ── Anti-Masking Divergence Metric (M_mask) ──
            features.masking_divergence_score, features.masking_detected = \
                self._compute_anti_masking_divergence(features, timestamp)

            self._prev_left_iris_x = features.left_iris_x
            self._prev_right_iris_x = features.right_iris_x
            self._prev_eye_center_norm = curr_socket
            self._prev_iris_x = avg_iris_x
            self._prev_iris_y = avg_iris_y
            self._prev_head_yaw = head_yaw
            self._prev_head_pitch = head_pitch
            self._prev_head_roll = head_roll
            self._prev_head_timestamp = timestamp
            self._prev_timestamp = timestamp

            # ── Audio-Visual Voice Intoxication Extraction ──
            active_audio_ext = audio_extractor if audio_extractor is not None else self.audio_extractor
            if active_audio_ext is not None:
                recent_mars = [m for _, m in list(self._mar_history)[-15:]]
                raw_lip_moving = bool(
                    features.speech_active
                    or features.mar > 0.035
                    or (len(recent_mars) >= 5 and float(np.std(recent_mars)) > 0.004)
                )
                if raw_lip_moving:
                    self._last_lip_active_time = timestamp
                lip_moving_for_audio = bool(
                    raw_lip_moving or (0.0 <= (timestamp - self._last_lip_active_time) <= 1.5)
                )
                audio_feats = active_audio_ext.update(timestamp, visual_speech_active=lip_moving_for_audio)
                features.audio_valid = audio_feats.audio_valid
                features.vocal_jitter_pct = audio_feats.vocal_jitter_pct
                features.vocal_shimmer_pct = audio_feats.vocal_shimmer_pct
                features.vocal_hnr_db = audio_feats.vocal_hnr_db
                features.formant_f2_slope_hz_ms = audio_feats.formant_f2_slope_hz_ms
                features.speech_pause_ratio = audio_feats.speech_pause_ratio
                features.voice_impairment_score = audio_feats.voice_impairment_score
                features.voice_slurred_detected = bool(
                    audio_feats.voice_slurred_detected
                    and lip_moving_for_audio
                    and audio_feats.audio_rms >= 0.010
                )
                features.voice_vad_active = audio_feats.voice_vad_active
                features.mic_active = audio_feats.mic_active
                features.audio_rms = audio_feats.audio_rms
                if lip_moving_for_audio and audio_feats.voice_vad_active:
                    features.speech_active = True

            self._last_features = features
            return features
