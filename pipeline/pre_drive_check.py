"""Active Pre-Drive Intoxication Micro-Challenge (Closed-Loop Oculomotor + Voice Screening).

Runs an optional ~6-7 second parked ignition-on screening protocol using the
laptop/cockpit display, camera, and microphone:
  1. Smooth Pursuit Tracking (3.0s): Driver follows a smoothly oscillating horizontal
     target dot with eyes only (head still). Measures closed-loop pursuit correlation,
     amplitude/velocity gain, and catch-up saccade intrusion ratio against the known
     stimulus trajectory.
  2. Eccentric Gaze Hold / HGN Check (2.0s): Driver holds lateral gaze left (1.0s)
     and right (1.0s) to screen for Horizontal Gaze Nystagmus (HGN) beats / rebound
     oscillations.
  3. Fixed-Phrase Voice Check (2.0s, optional): Driver reads a short fixed phrase
     ("Ready to drive safely") while AudioIntoxicationExtractor scores vocal dysarthria.

Why this exists:
  Passive free-viewing intoxication detection cannot know where the driver intended to
  look. Providing a known visual stimulus while parked eliminates road vibration,
  head-turn VOR confusion, and free-gaze ambiguity, making smooth pursuit breakdown
  and HGN far more specific to alcohol intoxication than drowsiness markers (PERCLOS).
"""
from dataclasses import dataclass, field
from typing import Any, List, Optional, Tuple
import math
import cv2
import numpy as np

from pipeline.feature_extractor import FrameFeatures


@dataclass(frozen=True)
class PreDriveCheckConfig:
    """Configuration for the active pre-drive intoxication micro-challenge."""
    pursuit_duration_s: float = 3.0
    pursuit_freq_hz: float = 0.35
    pursuit_amplitude: float = 0.65       # Normalized horizontal screen/iris stimulus amplitude
    hgn_left_duration_s: float = 1.0
    hgn_right_duration_s: float = 1.0
    hgn_eccentricity: float = 0.72
    voice_duration_s: float = 2.0
    enable_voice_phase: bool = True
    voice_prompt_phrase: str = "Ready to drive safely"

    # Pass/fail physiological criteria (research targets pending clinical calibration)
    min_pursuit_samples: int = 20
    min_pursuit_correlation: float = 0.55
    min_pursuit_gain: float = 0.45
    max_pursuit_catchup_ratio: float = 0.35
    max_head_cheat_yaw_std_deg: float = 10.0
    max_hgn_beats: int = 2
    max_voice_score: float = 45.0
    fail_risk_threshold: float = 50.0

    @property
    def total_duration_s(self) -> float:
        base = self.pursuit_duration_s + self.hgn_left_duration_s + self.hgn_right_duration_s
        return base + (self.voice_duration_s if self.enable_voice_phase else 0.0)


@dataclass
class StimulusState:
    """Current visual/audio stimulus target to render for the driver."""
    phase: str = "PURSUIT"          # "PURSUIT", "HGN_LEFT", "HGN_RIGHT", "VOICE", "DONE"
    elapsed_s: float = 0.0
    progress: float = 0.0           # 0.0 to 1.0
    target_x: float = 0.0           # Normalized [-1.0, 1.0] (left to right)
    target_y: float = 0.0           # Normalized [-1.0, 1.0]
    instruction: str = ""
    head_cheat_warning: bool = False


@dataclass
class PreDriveCheckResult:
    """Structured outcome of the active pre-drive intoxication micro-challenge."""
    passed: bool = True
    status: str = "PASS"            # "PASS", "FAIL_INTOXICATION_SUSPECTED", "INCOMPLETE"
    intoxication_risk_score: float = 0.0
    pursuit_correlation: float = 0.0
    pursuit_gain: float = 0.0
    pursuit_catchup_ratio: float = 0.0
    head_cheat_detected: bool = False
    hgn_beat_count: int = 0
    hgn_detected: bool = False
    voice_score: float = 0.0
    voice_slurred: bool = False
    valid_frames: int = 0
    indicators: List[str] = field(default_factory=list)
    summary: str = ""


class PreDriveMicroCheck:
    """Closed-loop active intoxication screening protocol."""

    def __init__(self, config: Optional[PreDriveCheckConfig] = None):
        self.config = config or PreDriveCheckConfig()
        self._start_time: Optional[float] = None
        self._completed: bool = False

        # Recorded phase telemetry
        self._pursuit_samples: List[Tuple[float, float, float, bool, float]] = []
        # (t_rel, target_x, avg_iris_x, saccade_detected, head_yaw)
        self._hgn_left_samples: List[Tuple[float, float, bool, int]] = []
        self._hgn_right_samples: List[Tuple[float, float, bool, int]] = []
        # (t_rel, avg_iris_x, gen_detected, gen_beat_count)
        self._voice_scores: List[float] = []
        self._voice_slurred_hits: int = 0
        self._valid_frames: int = 0

    def reset(self, start_time: Optional[float] = None) -> None:
        """Reset micro-check state for a new screening session."""
        self._start_time = start_time
        self._completed = False
        self._pursuit_samples.clear()
        self._hgn_left_samples.clear()
        self._hgn_right_samples.clear()
        self._voice_scores.clear()
        self._voice_slurred_hits = 0
        self._valid_frames = 0

    @property
    def is_complete(self) -> bool:
        return self._completed

    def get_stimulus(self, timestamp: float) -> StimulusState:
        """Compute deterministic visual/voice stimulus state at ``timestamp``."""
        if self._start_time is None:
            self._start_time = float(timestamp)
        t_rel = max(0.0, float(timestamp) - self._start_time)
        cfg = self.config
        total_s = max(1e-3, cfg.total_duration_s)
        progress = float(np.clip(t_rel / total_s, 0.0, 1.0))

        t1 = cfg.pursuit_duration_s
        t2 = t1 + cfg.hgn_left_duration_s
        t3 = t2 + cfg.hgn_right_duration_s
        t4 = t3 + (cfg.voice_duration_s if cfg.enable_voice_phase else 0.0)

        if t_rel < t1:
            target_x = float(cfg.pursuit_amplitude * math.sin(2.0 * math.pi * cfg.pursuit_freq_hz * t_rel))
            return StimulusState(
                phase="PURSUIT",
                elapsed_s=t_rel,
                progress=progress,
                target_x=target_x,
                target_y=0.0,
                instruction="PRE-DRIVE CHECK (1/3): Keep head STILL & follow the moving dot with your eyes",
            )
        if t_rel < t2:
            return StimulusState(
                phase="HGN_LEFT",
                elapsed_s=t_rel,
                progress=progress,
                target_x=-cfg.hgn_eccentricity,
                target_y=0.0,
                instruction="PRE-DRIVE CHECK (2/3): Hold gaze steady on the LEFT target (head still)",
            )
        if t_rel < t3:
            return StimulusState(
                phase="HGN_RIGHT",
                elapsed_s=t_rel,
                progress=progress,
                target_x=cfg.hgn_eccentricity,
                target_y=0.0,
                instruction="PRE-DRIVE CHECK (2/3): Hold gaze steady on the RIGHT target (head still)",
            )
        if cfg.enable_voice_phase and t_rel < t4:
            return StimulusState(
                phase="VOICE",
                elapsed_s=t_rel,
                progress=progress,
                target_x=0.0,
                target_y=0.0,
                instruction=f'PRE-DRIVE CHECK (3/3): Say clearly: "{cfg.voice_prompt_phrase}"',
            )

        self._completed = True
        return StimulusState(
            phase="DONE",
            elapsed_s=t_rel,
            progress=1.0,
            target_x=0.0,
            target_y=0.0,
            instruction="PRE-DRIVE CHECK COMPLETE",
        )

    def update(self, timestamp: float, features: FrameFeatures) -> StimulusState:
        """Ingest one frame of extracted features against the active stimulus."""
        stim = self.get_stimulus(timestamp)
        if stim.phase == "DONE":
            return stim

        if not getattr(features, "face_valid", True) or getattr(features, "imu_gated", False):
            return stim

        self._valid_frames += 1
        avg_iris_x = 0.5 * (float(features.left_iris_x) + float(features.right_iris_x))
        head_yaw = float(getattr(features, "head_yaw", 0.0))
        blink_phase = str(getattr(features, "blink_phase", "open"))
        is_blinking = bool(getattr(features, "blink_detected", False)) or (blink_phase != "open")

        if stim.phase == "PURSUIT" and not is_blinking:
            self._pursuit_samples.append((
                stim.elapsed_s,
                stim.target_x,
                avg_iris_x,
                bool(getattr(features, "saccade_detected", False)),
                head_yaw,
            ))
            if len(self._pursuit_samples) >= 10:
                recent_yaws = [s[4] for s in self._pursuit_samples[-15:]]
                if float(np.std(recent_yaws)) > self.config.max_head_cheat_yaw_std_deg:
                    stim.head_cheat_warning = True

        elif stim.phase == "HGN_LEFT" and not is_blinking:
            self._hgn_left_samples.append((
                stim.elapsed_s,
                avg_iris_x,
                bool(getattr(features, "gen_detected", False)),
                int(getattr(features, "gen_beat_count", 0)),
            ))

        elif stim.phase == "HGN_RIGHT" and not is_blinking:
            self._hgn_right_samples.append((
                stim.elapsed_s,
                avg_iris_x,
                bool(getattr(features, "gen_detected", False)),
                int(getattr(features, "gen_beat_count", 0)),
            ))

        elif stim.phase == "VOICE":
            if bool(getattr(features, "audio_valid", False)):
                v_score = float(getattr(features, "voice_impairment_score", 0.0))
                self._voice_scores.append(v_score)
                if bool(getattr(features, "voice_slurred_detected", False)):
                    self._voice_slurred_hits += 1

        return stim

    @staticmethod
    def _count_eccentric_beats(samples: List[Tuple[float, float, bool, int]]) -> Tuple[int, bool]:
        """Count nystagmus rebound beats during eccentric gaze hold.

        Combines FeatureExtractor's GEN detector with direct zero-crossing oscillation
        analysis on detrended iris_x during the sustained eccentric hold window.
        """
        if not samples:
            return 0, False

        max_ext_beats = max((s[3] for s in samples), default=0)
        any_gen = any(s[2] for s in samples)

        # Direct rebound beat count on the settled portion of the hold (skip first 20% saccade-to-target)
        start_idx = max(1, len(samples) // 5)
        settled = samples[start_idx:]
        if len(settled) < 6:
            return max_ext_beats, any_gen

        xs = np.array([s[1] for s in settled], dtype=np.float64)
        diffs = np.diff(xs)
        # Count rapid alternating drift/rebound reversals exceeding subpixel jitter (> 0.045 norm units)
        sig_steps = [float(d) for d in diffs if abs(d) >= 0.045]
        reversals = 0
        for i in range(1, len(sig_steps)):
            if sig_steps[i] * sig_steps[i - 1] < 0.0:
                reversals += 1
        direct_beats = reversals // 2
        total_beats = max(max_ext_beats, direct_beats)
        return total_beats, bool(any_gen or total_beats >= 2)

    def evaluate(self) -> PreDriveCheckResult:
        """Evaluate all recorded screening phases and return a Pass/Fail result."""
        cfg = self.config
        indicators: List[str] = []

        if len(self._pursuit_samples) < cfg.min_pursuit_samples:
            return PreDriveCheckResult(
                passed=False,
                status="INCOMPLETE",
                intoxication_risk_score=0.0,
                valid_frames=self._valid_frames,
                indicators=[f"Insufficient pursuit samples ({len(self._pursuit_samples)}/{cfg.min_pursuit_samples})"],
                summary="PRE-DRIVE CHECK INCOMPLETE: Keep face visible during screening.",
            )

        targets = np.array([s[1] for s in self._pursuit_samples], dtype=np.float64)
        irises = np.array([s[2] for s in self._pursuit_samples], dtype=np.float64)
        saccades = np.array([s[3] for s in self._pursuit_samples], dtype=bool)
        yaws = np.array([s[4] for s in self._pursuit_samples], dtype=np.float64)

        head_cheat = bool(float(np.std(yaws)) > cfg.max_head_cheat_yaw_std_deg)

        # Use abs correlation so mirrored/unmirrored webcams both evaluate cleanly
        t_std = float(np.std(targets))
        i_std = float(np.std(irises))
        if t_std > 1e-6 and i_std > 1e-6:
            corr = float(abs(np.corrcoef(targets, irises)[0, 1]))
            if not np.isfinite(corr):
                corr = 0.0
            # Regression slope magnitude = closed-loop pursuit gain
            gain = float(abs(np.cov(targets, irises)[0, 1]) / (t_std * t_std))
        else:
            corr = 0.0
            gain = 0.0

        catchup_ratio = float(np.mean(saccades)) if len(saccades) > 0 else 0.0

        # Score smooth pursuit impairment (0..100)
        pursuit_risk = 0.0
        if corr < cfg.min_pursuit_correlation:
            deficit = (cfg.min_pursuit_correlation - corr) / max(cfg.min_pursuit_correlation, 1e-3)
            pursuit_risk += min(65.0, 35.0 + 45.0 * deficit)
            indicators.append(f"Poor smooth pursuit tracking (r={corr:.2f} < {cfg.min_pursuit_correlation:.2f})")
        if gain < cfg.min_pursuit_gain:
            deficit = (cfg.min_pursuit_gain - gain) / max(cfg.min_pursuit_gain, 1e-3)
            pursuit_risk += min(35.0, 20.0 + 30.0 * deficit)
            indicators.append(f"Depressed smooth pursuit gain ({gain:.2f} < {cfg.min_pursuit_gain:.2f})")
        if catchup_ratio > cfg.max_pursuit_catchup_ratio:
            pursuit_risk += min(40.0, 20.0 + (catchup_ratio - cfg.max_pursuit_catchup_ratio) * 80.0)
            indicators.append(f"Saccadic pursuit fragmentation ({catchup_ratio * 100:.0f}% catch-up frames)")
        if head_cheat:
            indicators.append(f"Head movement during pursuit (yaw_std={float(np.std(yaws)):.1f} deg)")
        pursuit_risk = float(np.clip(pursuit_risk, 0.0, 100.0))

        # Score eccentric HGN hold (0..100)
        beats_l, gen_l = self._count_eccentric_beats(self._hgn_left_samples)
        beats_r, gen_r = self._count_eccentric_beats(self._hgn_right_samples)
        total_hgn_beats = beats_l + beats_r
        hgn_detected = bool(gen_l or gen_r or total_hgn_beats > cfg.max_hgn_beats)
        hgn_risk = 0.0
        if hgn_detected:
            hgn_risk = float(np.clip(55.0 + 12.0 * total_hgn_beats, 0.0, 100.0))
            indicators.append(f"Eccentric gaze nystagmus / HGN detected ({total_hgn_beats} beats)")

        # Score fixed-phrase vocal dysarthria (optional corroboration)
        voice_score = float(np.median(self._voice_scores)) if self._voice_scores else 0.0
        voice_slurred = bool(self._voice_slurred_hits >= 2 or voice_score >= cfg.max_voice_score)
        voice_risk = float(np.clip(voice_score, 0.0, 100.0)) if voice_slurred else 0.0
        if voice_slurred:
            indicators.append(f"Fixed-phrase vocal dysarthria detected (score={voice_score:.1f}%)")

        # Weighted fusion anchored strictly on intoxication-specific tests
        if self._voice_scores:
            total_risk = 0.48 * pursuit_risk + 0.34 * hgn_risk + 0.18 * voice_risk
        else:
            total_risk = 0.58 * pursuit_risk + 0.42 * hgn_risk

        # Hard single-test escalation for pronounced HGN or severe pursuit collapse
        if hgn_detected and total_hgn_beats >= 3:
            total_risk = max(total_risk, 68.0)
        if corr < 0.30 and gain < 0.30:
            total_risk = max(total_risk, 62.0)

        total_risk = float(np.clip(total_risk, 0.0, 100.0))
        passed = bool(total_risk < cfg.fail_risk_threshold and not head_cheat)

        if head_cheat and total_risk < cfg.fail_risk_threshold:
            status = "INCOMPLETE"
            summary = "PRE-DRIVE CHECK INVALID: Keep your head still and move only your eyes."
        elif passed:
            status = "PASS"
            summary = (
                f"PRE-DRIVE CHECK PASSED (Risk={total_risk:.1f}%, "
                f"Pursuit r={corr:.2f}, Gain={gain:.2f}, HGN beats={total_hgn_beats})"
            )
        else:
            status = "FAIL_INTOXICATION_SUSPECTED"
            summary = (
                f"PRE-DRIVE CHECK FAILED — INTOXICATION SUSPECTED (Risk={total_risk:.1f}%, "
                f"Pursuit r={corr:.2f}, Gain={gain:.2f}, HGN beats={total_hgn_beats})"
            )

        return PreDriveCheckResult(
            passed=passed,
            status=status,
            intoxication_risk_score=round(total_risk, 2),
            pursuit_correlation=round(corr, 3),
            pursuit_gain=round(gain, 3),
            pursuit_catchup_ratio=round(catchup_ratio, 3),
            head_cheat_detected=head_cheat,
            hgn_beat_count=int(total_hgn_beats),
            hgn_detected=hgn_detected,
            voice_score=round(voice_score, 2),
            voice_slurred=voice_slurred,
            valid_frames=self._valid_frames,
            indicators=indicators,
            summary=summary,
        )

    @staticmethod
    def apply_to_bayesian_filter(bayesian_filter: Any, result: PreDriveCheckResult) -> None:
        """Seed BayesianEvidenceAccumulator prior conservatively if pre-drive screening failed.

        Never auto-arms lockout on its own; elevates log-odds toward advisory level
        so subsequent passive driving confirmation converges faster.
        """
        if result.status == "FAIL_INTOXICATION_SUSPECTED" and hasattr(bayesian_filter, "log_odds"):
            # Map 50..100 risk to seeded posterior ~0.40..0.80 (log-odds -0.4 to +1.4)
            frac = float(np.clip((result.intoxication_risk_score - 50.0) / 50.0, 0.0, 1.0))
            seed_lo = -0.4 + 1.8 * frac
            bayesian_filter.log_odds = max(float(bayesian_filter.log_odds), seed_lo)

    @staticmethod
    def render_stimulus_overlay(frame: np.ndarray, stimulus: StimulusState) -> np.ndarray:
        """Draw the active pre-drive stimulus target and progress bar onto a BGR frame."""
        canvas = frame.copy() if frame.ndim == 3 else cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        h, w = canvas.shape[:2]

        # Dim top instruction banner
        overlay = canvas.copy()
        cv2.rectangle(overlay, (0, 0), (w, 72), (18, 22, 30), -1)
        cv2.addWeighted(overlay, 0.78, canvas, 0.22, 0, canvas)

        # Instruction text
        cv2.putText(
            canvas,
            stimulus.instruction,
            (20, 34),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (240, 248, 255),
            2,
            cv2.LINE_AA,
        )

        # Progress bar
        bar_x0, bar_y0, bar_w, bar_h = 20, 48, max(100, w - 40), 12
        cv2.rectangle(canvas, (bar_x0, bar_y0), (bar_x0 + bar_w, bar_y0 + bar_h), (60, 70, 85), -1)
        fill_w = int(bar_w * float(np.clip(stimulus.progress, 0.0, 1.0)))
        cv2.rectangle(canvas, (bar_x0, bar_y0), (bar_x0 + fill_w, bar_y0 + bar_h), (0, 220, 180), -1)

        # Moving or eccentric target dot (during pursuit / HGN phases)
        if stimulus.phase in ("PURSUIT", "HGN_LEFT", "HGN_RIGHT"):
            # Horizontal track guide line
            cy = int(h * 0.50)
            margin_x = int(w * 0.12)
            cv2.line(canvas, (margin_x, cy), (w - margin_x, cy), (90, 110, 130), 2, cv2.LINE_AA)
            tx = int(w * 0.50 + stimulus.target_x * (w * 0.38))
            ty = int(h * 0.50 + stimulus.target_y * (h * 0.25))
            dot_color = (0, 255, 255) if stimulus.phase == "PURSUIT" else (0, 140, 255)
            cv2.circle(canvas, (tx, ty), 22, dot_color, -1, cv2.LINE_AA)
            cv2.circle(canvas, (tx, ty), 26, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.circle(canvas, (tx, ty), 5, (20, 20, 20), -1, cv2.LINE_AA)

        if stimulus.head_cheat_warning:
            cv2.putText(
                canvas,
                "KEEP HEAD STILL - MOVE EYES ONLY!",
                (max(20, w // 2 - 220), h - 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (40, 60, 255),
                2,
                cv2.LINE_AA,
            )

        return canvas
