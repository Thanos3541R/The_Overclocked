"""SPRT-inspired heuristic temporal evidence accumulator (unvalidated research prototype; not ISO 26262 certified).

Produces a temporal confidence index in [0, 1] rather than a clinically calibrated probability.
Prevents false-positive lockouts caused by transient noise (bumps, yawns, sunlight glare)
by requiring sequential accumulation of involuntary physiological evidence over time.

Key Functional Principles:
  1. Baseline Index: Starts at a configurable baseline prior index (default 0.01, log-odds ≈ -4.60).
  2. Evidence Updates: Updates log-odds sequentially using heuristic likelihood ratios derived from
     Section A involuntary physiological signals (GEN, pursuit fragmentation,
     sluggish eyelid upstroke, lack of convergence).
  3. Evidence Decay / Forgetting: When normal physiology is observed, accumulated log-odds decay toward baseline.
  4. Confirmation Horizon: Lockout interlock is only armed when the temporal confidence index >= 0.999
     is sustained continuously for >= 15.0 seconds.
"""
from dataclasses import dataclass
from typing import Any, Optional
import numpy as np

from pipeline.classifier import ImpairmentAssessment


@dataclass
class BayesianState:
    """Diagnostic state of the SPRT-inspired heuristic temporal evidence accumulator."""
    posterior_probability: float = 0.01      # Temporal confidence index (heuristic, uncalibrated), range [0, 1]
    log_odds: float = -4.60                  # Current accumulated log-odds
    sustained_high_confidence_s: float = 0.0 # Consecutive seconds index >= 0.999
    lockout_confirmed: bool = False          # True ONLY when index >= 0.999 for >= 15.0s
    advisory_warning: bool = False           # True when index >= 0.85 (pre-lockout alert)
    status_summary: str = ""                 # Human-readable status summary


BayesianFilterState = BayesianState


class BayesianEvidenceAccumulator:
    """SPRT-inspired heuristic temporal evidence accumulator (unvalidated research prototype; not ISO 26262 certified)."""

    def __init__(self,
                 prior_prob: float = 0.01,
                 lockout_threshold_prob: float = 0.999,
                 lockout_sustained_sec: float = 15.0,
                 warning_threshold_prob: float = 0.85,
                 decay_rate_per_sec: float = 0.40,
                 min_update_interval_sec: float = 0.0):
        """
        Args:
            prior_prob: Initial baseline temporal confidence index (default 0.01).
            lockout_threshold_prob: Temporal confidence index required for lockout (default 0.999).
            lockout_sustained_sec: Sustained duration at/above threshold required to confirm lockout.
            warning_threshold_prob: Advisory threshold for visual/auditory chime.
            decay_rate_per_sec: Log-odds decay toward baseline when normal physiology is observed.
            min_update_interval_sec: Minimum elapsed seconds between evidence updates to guard against correlated frames.
        """
        self.prior_prob = np.clip(prior_prob, 1e-4, 0.50)
        self.initial_log_odds = float(np.log(self.prior_prob / (1.0 - self.prior_prob)))
        self.log_odds = self.initial_log_odds
        self.lockout_threshold_prob = lockout_threshold_prob
        self.lockout_sustained_sec = lockout_sustained_sec
        self.warning_threshold_prob = warning_threshold_prob
        self.decay_rate_per_sec = decay_rate_per_sec
        self.min_update_interval_sec = max(0.0, float(min_update_interval_sec))

        # High-water / sustained timing tracking
        self._sustained_time_s: float = 0.0
        self._sober_recovery_time_s: float = 0.0
        self._last_timestamp: Optional[float] = None
        self._last_evidence_timestamp: Optional[float] = None
        self._last_decision: Optional[BayesianState] = None
        self._lockout_armed: bool = False

    def reset(self) -> None:
        """Reset filter back to baseline prior."""
        self.log_odds = self.initial_log_odds
        self._sustained_time_s = 0.0
        self._sober_recovery_time_s = 0.0
        self._last_timestamp = None
        self._last_evidence_timestamp = None
        self._last_decision = None
        self._lockout_armed = False

    @property
    def posterior(self) -> float:
        """Current heuristic temporal confidence index in [0, 1] (not a clinically calibrated probability)."""
        # index = 1 / (1 + exp(-log_odds))
        return float(1.0 / (1.0 + np.exp(-np.clip(self.log_odds, -20.0, 20.0))))

    @property
    def _sustained_high_time(self) -> float:
        return self._sustained_time_s

    @_sustained_high_time.setter
    def _sustained_high_time(self, val: float):
        self._sustained_time_s = val

    @property
    def _log_odds(self) -> float:
        return self.log_odds

    @_log_odds.setter
    def _log_odds(self, val: float):
        self.log_odds = val

    def skip_unobserved(self, timestamp: float) -> BayesianState:
        """Skip unobserved/gated frame without accumulating evidence or decaying the posterior."""
        if self._last_timestamp is None:
            self._last_timestamp = timestamp
            dt = 0.033
        else:
            dt = max(1e-4, min(1.0, timestamp - self._last_timestamp))
            self._last_timestamp = timestamp

        if not self._lockout_armed:
            self._sustained_time_s = max(0.0, self._sustained_time_s - dt * 0.5)

        if self._last_evidence_timestamp is not None:
            self._last_evidence_timestamp = max(self._last_evidence_timestamp, float(timestamp))
        self._last_decision = None

        current_p = self.posterior
        advisory = bool(current_p >= self.warning_threshold_prob)
        status = "SOBER"
        if self._lockout_armed:
            status = f"CRITICAL LOCKOUT ARMED (P={current_p*100:.2f}%, {self._sustained_time_s:.1f}s sustained [LATCHED])"
        elif advisory:
            status = f"IMPAIRMENT WARNING (P={current_p*100:.1f}%, confirming... {self._sustained_time_s:.1f}/{self.lockout_sustained_sec:.0f}s)"

        return BayesianState(
            posterior_probability=current_p,
            log_odds=self.log_odds,
            sustained_high_confidence_s=float(self._sustained_time_s),
            lockout_confirmed=self._lockout_armed,
            advisory_warning=advisory,
            status_summary=status
        )

    def _compute_frame_llr(
        self,
        assessment: ImpairmentAssessment,
        dt: float = 0.033,
        features: Optional[Any] = None,
    ) -> float:
        """Compute instantaneous log-likelihood ratio update based on involuntary evidence.

        Args:
            assessment: ImpairmentAssessment from classifier.
            dt: Time delta in seconds.
            features: Optional FrameFeatures dataclass.

        Returns:
            delta_l: Change in accumulated log-odds.
        """
        inv_risk = getattr(assessment, "involuntary_risk_score", 0.0)
        marker_scores = getattr(assessment, "marker_scores", {})

        # Scale log-likelihood delta per second:
        # Strong impairment (inv_risk >= 50%): positive log-odds increment (+0.8 to +2.5 / sec)
        # Ambiguous / mild (30% <= inv_risk < 50%): small positive (+0.2 to +0.8 / sec)
        # Sober / healthy (inv_risk < 30%): negative decay toward prior (-decay_rate / sec)
        if inv_risk >= 50.0:
            evidence_rate = 1.0 + (inv_risk - 50.0) / 50.0 * 1.5  # up to +2.5 / s
            # Extra weight if hard physiological reflex breakdown is confirmed (GEN or severe ptosis)
            if marker_scores.get("gen", 0.0) >= 80.0:
                evidence_rate += 1.0
            if marker_scores.get("lack_of_convergence", 0.0) >= 70.0:
                evidence_rate += 0.5
            delta_l = evidence_rate * dt
        elif inv_risk >= 30.0:
            evidence_rate = 0.2 + (inv_risk - 30.0) / 20.0 * 0.6  # +0.2 to +0.8 / s
            delta_l = evidence_rate * dt
        elif inv_risk < 12.0 and getattr(assessment, "classification", "SOBER") == "SOBER":
            # Crisp alert sober physiology: faster recovery decay so transient spikes clear promptly
            delta_l = -max(self.decay_rate_per_sec, 1.25) * dt
        else:
            # Sober observation: evidence decays toward initial log odds
            delta_l = -self.decay_rate_per_sec * dt

        # Secondary Voice Intoxication Corroboration
        feat_obj = features if features is not None else assessment
        audio_valid = getattr(feat_obj, "audio_valid", False)
        voice_slurred = getattr(feat_obj, "voice_slurred_detected", False)
        voice_score = float(getattr(feat_obj, "voice_impairment_score", marker_scores.get("voice_intoxication", 0.0)))

        # Acoustic log-odds boost: accelerates evidence accumulation alongside visual signs
        # without ever being able to lock out a visually sober driver on its own (inv_risk < 25.0)
        if audio_valid and voice_slurred and inv_risk >= 25.0:
            delta_l += 0.35 * (voice_score / 100.0) * dt

        active_markers = set(getattr(assessment, "active_markers", []) or [])
        hard_flags = bool(
            getattr(feat_obj, "microsleep_detected", False)
            or getattr(feat_obj, "gen_detected", False)
            or getattr(feat_obj, "lack_of_convergence", False)
            or getattr(feat_obj, "masking_detected", False)
            or voice_slurred
            or marker_scores.get("microsleep", 0.0) > 0.0
            or marker_scores.get("gen", 0.0) > 0.0
            or marker_scores.get("lack_of_convergence", 0.0) > 0.0
            or marker_scores.get("masking_divergence", 0.0) >= 50.0
            or bool(active_markers & {
                "microsleep",
                "gen",
                "lack_of_convergence",
                "masking_detected",
                "slurred_voice_dysarthria",
            })
        )
        eff_risk = max(float(getattr(assessment, "risk_score", 0.0)), float(inv_risk))
        if eff_risk < 48.0 and not hard_flags and self.posterior > 0.20:
            delta_l = min(delta_l, 0.0)

        return delta_l

    def update(
        self,
        assessment: ImpairmentAssessment,
        timestamp: float,
        features: Optional[Any] = None,
    ) -> BayesianState:
        """Update heuristic temporal evidence with assessment from the current frame/window.

        Args:
            assessment: Diagnostic output from ImpairmentClassifier.
            timestamp: Current timestamp in seconds.
            features: Optional FrameFeatures from FeatureExtractor.

        Returns:
            BayesianState dataclass.
        """
        if getattr(assessment, "classification", None) == "INSUFFICIENT_DATA":
            return self.skip_unobserved(timestamp)

        if (
            self.min_update_interval_sec > 0.0
            and self._last_evidence_timestamp is not None
            and self._last_decision is not None
            and (timestamp - self._last_evidence_timestamp) < self.min_update_interval_sec
        ):
            return self._last_decision

        if self._last_evidence_timestamp is None:
            self._last_timestamp = timestamp
            dt = 0.033
        else:
            ref_ts = (
                self._last_evidence_timestamp
                if self._last_timestamp is None
                else max(self._last_evidence_timestamp, self._last_timestamp)
            )
            raw_dt = float(timestamp - ref_ts)
            self._last_timestamp = timestamp
            if raw_dt <= 0.0:
                dt = 1e-4
            else:
                max_dt = max(0.25, self.min_update_interval_sec * 2.0)
                dt = min(raw_dt, max_dt)

        delta_l = self._compute_frame_llr(assessment, dt=dt, features=features)

        # Update log-odds (bounded to avoid numerical issues and enable recovery)
        self.log_odds = float(np.clip(self.log_odds + delta_l, self.initial_log_odds - 1.0, 12.0))

        current_p = self.posterior

        # Check sustained duration for lockout confirmation
        if self._lockout_armed:
            # Latched state: Once confirmed, lockout remains latched across subsequent frames
            # to prevent a driver from clearing an armed interlock by briefly opening eyes or glancing.
            # Can only be unlatched via unlatch(park_gear_confirmed=True).
            self._sustained_time_s = max(self.lockout_sustained_sec, self._sustained_time_s)
        elif current_p >= self.lockout_threshold_prob:
            self._sustained_time_s += dt
            if self._sustained_time_s >= self.lockout_sustained_sec:
                self._lockout_armed = True
        else:
            # Drop sustained timer with leaky integrator decay (-2.0 * dt) rather than instant zeroing,
            # preventing single-frame chattering/blips at e.g. 14.2s from wiping accumulated evidence.
            self._sustained_time_s = max(0.0, self._sustained_time_s - 2.0 * dt)

        advisory = bool(current_p >= self.warning_threshold_prob)

        status = "SOBER"
        if self._lockout_armed:
            status = f"CRITICAL LOCKOUT ARMED (P={current_p*100:.2f}%, {self._sustained_time_s:.1f}s sustained [LATCHED])"
        elif advisory:
            status = f"IMPAIRMENT WARNING (P={current_p*100:.1f}%, confirming... {self._sustained_time_s:.1f}/{self.lockout_sustained_sec:.0f}s)"

        result = BayesianState(
            posterior_probability=current_p,
            log_odds=self.log_odds,
            sustained_high_confidence_s=float(self._sustained_time_s),
            lockout_confirmed=self._lockout_armed,
            advisory_warning=advisory,
            status_summary=status
        )
        self._last_evidence_timestamp = timestamp
        self._last_decision = result
        return result

    def unlatch(self, park_gear_confirmed: bool = False) -> bool:
        """Unlatch an armed lockout state.

        Unlatching an armed lockout requires explicit confirmation that the vehicle
        is in PARK gear or the engine is cycled off.

        Args:
            park_gear_confirmed: Must be True (e.g. from vehicle CAN bus) to release latch.

        Returns:
            True if successfully unlatched, False if rejected.
        """
        if park_gear_confirmed:
            self.reset()
            return True
        return False
