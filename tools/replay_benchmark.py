"""Deterministic Sober-FPR & Intoxication Replay Regression Harness.

Replays recorded telemetry streams (CSV from `main.py --save-csv`, `.npz` window
archives from `training_data/`, or built-in adversarial sober/intoxicated scenarios)
through `ImpairmentClassifier` + `BayesianEvidenceAccumulator` to measure:
  - False Positive Rate (FPR) for `HIGH_RISK_INTOXICATED` and `MILD_IMPAIRMENT`
  - Drowsiness vs. Intoxication separation (`DROWSY_FATIGUED` never arms lockout)
  - Peak Bayesian posterior & lockout confirmation latency
  - Pass/fail CI gates so threshold edits never silently regress sober drivers.

Usage:
    python tools/replay_benchmark.py
    python tools/replay_benchmark.py --csv output_features.csv --expect-sober
    python tools/replay_benchmark.py --npz-dir training_data --max-sober-files 40
"""
import argparse
import csv
import glob
import os
import sys
from dataclasses import dataclass, field, fields
from typing import Any, Dict, List, Optional, Sequence

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import numpy as np

from pipeline.bayesian_filter import BayesianEvidenceAccumulator
from pipeline.classifier import ImpairmentClassifier
from pipeline.feature_extractor import FrameFeatures


@dataclass
class ReplayScenarioResult:
    """Summary metrics for one replayed driving scenario."""
    name: str
    expected_sober: bool
    total_frames: int
    valid_frames: int
    high_risk_frames: int
    mild_frames: int
    drowsy_frames: int
    sober_frames: int
    intoxication_fpr: float          # Fraction of valid frames classified HIGH_RISK_INTOXICATED
    any_warning_rate: float          # Fraction of valid frames classified MILD_IMPAIRMENT or HIGH_RISK_INTOXICATED
    max_risk_score: float
    max_intoxication_score: float
    max_drowsiness_score: float
    max_bayesian_posterior: float
    lockout_armed: bool
    passed: bool
    failure_reason: str = ""


def _coerce_value(val: str, target_type: Any) -> Any:
    if val is None or val == "":
        return None
    low = str(val).strip().lower()
    if target_type is bool:
        return low in ("true", "1", "yes")
    if target_type is int:
        return int(float(val))
    if target_type is float:
        return float(val)
    return str(val)


def load_features_from_csv(csv_path: str) -> List[FrameFeatures]:
    """Load a FrameFeatures sequence from a `main.py` output CSV log."""
    ff_fields = {f.name: f.type for f in fields(FrameFeatures)}
    frames: List[FrameFeatures] = []
    with open(csv_path, "r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for idx, row in enumerate(reader):
            kwargs: Dict[str, Any] = {}
            for name, ftype in ff_fields.items():
                if name in row and row[name] != "":
                    try:
                        coerced = _coerce_value(row[name], ftype)
                        if coerced is not None:
                            kwargs[name] = coerced
                    except (ValueError, TypeError):
                        pass
            if "timestamp" not in kwargs:
                kwargs["timestamp"] = idx / 30.0
            if "frame_id" not in kwargs:
                kwargs["frame_id"] = idx + 1
            frames.append(FrameFeatures(**kwargs))
    return frames


def load_features_from_npz(npz_path: str) -> List[FrameFeatures]:
    """Flatten a `.npz` training archive into a chronological FrameFeatures list."""
    data = np.load(npz_path, allow_pickle=True)
    feats = data["features"]  # (n_win, n_frames, n_ch)
    fnames = [str(n) for n in data["feature_names"]] if "feature_names" in data else []
    valid_masks = data["valid_masks"] if "valid_masks" in data else None
    ff_fields = {f.name: f.type for f in fields(FrameFeatures)}

    frames: List[FrameFeatures] = []
    frame_idx = 0
    # Use first half of each window to avoid double-counting 50%-overlapped strides
    step_frames = max(1, feats.shape[1] // 2) if feats.shape[0] > 1 else feats.shape[1]
    for w_i in range(feats.shape[0]):
        n_take = feats.shape[1] if w_i == feats.shape[0] - 1 else step_frames
        for f_i in range(n_take):
            kwargs: Dict[str, Any] = {
                "timestamp": frame_idx / 30.0,
                "frame_id": frame_idx + 1,
                "face_valid": bool(valid_masks[w_i, f_i]) if valid_masks is not None else True,
            }
            for c_i, name in enumerate(fnames):
                if name in ff_fields:
                    v = float(feats[w_i, f_i, c_i])
                    if not np.isfinite(v):
                        continue
                    ftype = ff_fields[name]
                    kwargs[name] = bool(v >= 0.5) if ftype is bool else (int(round(v)) if ftype is int else v)
            frames.append(FrameFeatures(**kwargs))
            frame_idx += 1
    return frames


def replay_frames(
    name: str,
    frames: Sequence[FrameFeatures],
    expected_sober: bool = True,
    model_path: Optional[str] = None,
    max_intoxication_fpr: float = 0.02,
    min_intoxication_tpr: float = 0.50,
    evidence_interval_sec: float = 0.5,
) -> ReplayScenarioResult:
    """Replay a FrameFeatures sequence through classifier + Bayesian accumulator."""
    clf = ImpairmentClassifier(
        model_path=model_path,
        enable_ml_model=(model_path is not None),
    )
    bf = BayesianEvidenceAccumulator(
        lockout_sustained_sec=15.0,
        min_update_interval_sec=evidence_interval_sec,
    )

    valid_frames = 0
    high_risk_frames = 0
    mild_frames = 0
    drowsy_frames = 0
    sober_frames = 0
    max_risk = 0.0
    max_intox = 0.0
    max_drowsy = 0.0
    max_post = 0.0
    lockout_armed = False

    for f in frames:
        assessment = clf.evaluate_temporal_stream(f)
        bstate = bf.update(assessment, f.timestamp, features=f)

        if assessment.classification != "INSUFFICIENT_DATA":
            valid_frames += 1
            if assessment.classification == "HIGH_RISK_INTOXICATED":
                high_risk_frames += 1
            elif assessment.classification == "MILD_IMPAIRMENT":
                mild_frames += 1
            elif assessment.classification == "DROWSY_FATIGUED":
                drowsy_frames += 1
            else:
                sober_frames += 1

        max_risk = max(max_risk, float(assessment.risk_score))
        max_intox = max(max_intox, float(getattr(assessment, "intoxication_risk_score", 0.0)))
        max_drowsy = max(max_drowsy, float(getattr(assessment, "drowsiness_risk_score", 0.0)))
        max_post = max(max_post, float(bstate.posterior_probability))
        lockout_armed = lockout_armed or bool(bstate.lockout_confirmed)

    denom = max(1, valid_frames)
    intox_fpr = high_risk_frames / denom
    any_warn = (high_risk_frames + mild_frames) / denom

    passed = True
    reasons: List[str] = []
    if expected_sober:
        if lockout_armed:
            passed = False
            reasons.append("false lockout armed on sober scenario")
        if intox_fpr > max_intoxication_fpr:
            passed = False
            reasons.append(f"intoxication FPR {intox_fpr:.1%} > {max_intoxication_fpr:.1%}")
    else:
        if intox_fpr < min_intoxication_tpr:
            passed = False
            reasons.append(f"intoxication TPR {intox_fpr:.1%} < {min_intoxication_tpr:.1%}")

    return ReplayScenarioResult(
        name=name,
        expected_sober=expected_sober,
        total_frames=len(frames),
        valid_frames=valid_frames,
        high_risk_frames=high_risk_frames,
        mild_frames=mild_frames,
        drowsy_frames=drowsy_frames,
        sober_frames=sober_frames,
        intoxication_fpr=round(intox_fpr, 4),
        any_warning_rate=round(any_warn, 4),
        max_risk_score=round(max_risk, 2),
        max_intoxication_score=round(max_intox, 2),
        max_drowsiness_score=round(max_drowsy, 2),
        max_bayesian_posterior=round(max_post, 4),
        lockout_armed=lockout_armed,
        passed=passed,
        failure_reason="; ".join(reasons),
    )


def build_builtin_scenarios(duration_sec: float = 10.0, fps: float = 30.0) -> Dict[str, Dict[str, Any]]:
    """Construct deterministic adversarial sober + true intoxication replay suites."""
    n = int(duration_sec * fps)
    scenarios: Dict[str, Dict[str, Any]] = {}

    # 1. Sober alert highway / desktop viewing
    scenarios["sober_alert_baseline"] = {
        "expected_sober": True,
        "frames": [
            FrameFeatures(
                timestamp=i / fps,
                frame_id=i + 1,
                face_valid=True,
                ear_avg=0.30,
                ear_left=0.30,
                ear_right=0.30,
                perclos=0.04,
                blink_opening_velocity=2.6,
                gaze_yaw_dispersion=0.08,
                pursuit_fragmentation_ratio=0.05,
                vor_gain=0.95,
            )
            for i in range(n)
        ],
    }

    # 2. Sober driver with brief downward instrument-cluster glances (1-2 frames low EAR)
    scenarios["sober_downward_glances"] = {
        "expected_sober": True,
        "frames": [
            FrameFeatures(
                timestamp=i / fps,
                frame_id=i + 1,
                face_valid=True,
                ear_avg=0.20 if (i % 45 in (10, 11)) else 0.30,
                perclos=0.06,
                blink_opening_velocity=2.5,
                gaze_yaw_dispersion=0.09,
                head_pitch=-14.0 if (i % 45 in (10, 11)) else 0.0,
            )
            for i in range(n)
        ],
    }

    # 3. Sober tired / drowsy driver (PERCLOS + microsleep + yawning, NO alcohol oculomotor markers)
    scenarios["sober_drowsy_fatigued_only"] = {
        "expected_sober": True,
        "frames": [
            FrameFeatures(
                timestamp=i / fps,
                frame_id=i + 1,
                face_valid=True,
                ear_avg=0.21,
                perclos=0.35,
                microsleep_detected=(i % 60 < 20),
                yawn_detected=(i % 90 < 30),
                blink_opening_velocity=1.15,
                gaze_yaw_dispersion=0.09,
                gen_detected=False,
                lack_of_convergence=False,
                pursuit_fragmentation_ratio=0.05,
            )
            for i in range(n)
        ],
    }

    # 4. Sober active head-shake / mirror checks (large yaw swings, gated / rapid turns)
    scenarios["sober_head_shake_and_mirrors"] = {
        "expected_sober": True,
        "frames": [
            FrameFeatures(
                timestamp=i / fps,
                frame_id=i + 1,
                face_valid=(abs(25.0 * np.sin(2 * np.pi * 0.6 * (i / fps))) < 22.0),
                head_yaw=float(25.0 * np.sin(2 * np.pi * 0.6 * (i / fps))),
                ear_avg=0.31,
                perclos=0.03,
                blink_opening_velocity=2.4,
                gaze_yaw_dispersion=0.14,
            )
            for i in range(n)
        ],
    }

    # 5. Sober driver talking clearly with normal voice (no slurring)
    scenarios["sober_talking_clear_voice"] = {
        "expected_sober": True,
        "frames": [
            FrameFeatures(
                timestamp=i / fps,
                frame_id=i + 1,
                face_valid=True,
                ear_avg=0.29,
                mar=0.35 if (i % 20 < 10) else 0.12,
                speech_active=(i % 20 < 10),
                perclos=0.04,
                blink_opening_velocity=2.5,
                gaze_yaw_dispersion=0.09,
                audio_valid=True,
                voice_impairment_score=14.0,
                voice_slurred_detected=False,
            )
            for i in range(n)
        ],
    }

    # 6. True intoxicated driver (GEN + pursuit fragmentation + LOC + slurred voice)
    scenarios["intoxicated_gen_pursuit_loc"] = {
        "expected_sober": False,
        "frames": [
            FrameFeatures(
                timestamp=i / fps,
                frame_id=i + 1,
                face_valid=True,
                ear_avg=0.24,
                perclos=0.14,
                blink_opening_velocity=0.95,
                gen_detected=True,
                gen_beat_count=3,
                gen_slow_phase_vel=8.5,
                pursuit_fragmentation_ratio=0.38,
                lack_of_convergence=True,
                vergence_angle_deg=-5.2,
                gaze_yaw_dispersion=0.02,
                audio_valid=True,
                voice_impairment_score=68.0,
                voice_slurred_detected=True,
            )
            for i in range(n)
        ],
    }

    return scenarios


def format_report_table(results: Sequence[ReplayScenarioResult]) -> str:
    """Format replay benchmark results as a concise aligned table."""
    lines = [
        f"{'Scenario':<34} {'Exp':<6} {'IntoxFPR':>8} {'Drowsy':>7} {'MaxPost':>8} {'Lockout':>8} {'Status':>6}",
        "-" * 85,
    ]
    for r in results:
        exp = "SOBER" if r.expected_sober else "INTOX"
        drowsy_pct = (r.drowsy_frames / max(1, r.valid_frames)) * 100.0
        status = "PASS" if r.passed else "FAIL"
        lines.append(
            f"{r.name:<34} {exp:<6} {r.intoxication_fpr*100:>7.1f}% {drowsy_pct:>6.1f}% "
            f"{r.max_bayesian_posterior:>8.3f} {str(r.lockout_armed):>8} {status:>6}"
        )
        if not r.passed and r.failure_reason:
            lines.append(f"   -> {r.failure_reason}")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Deterministic DMS Sober-FPR & Intoxication Replay Harness")
    parser.add_argument("--csv", type=str, default=None, help="Optional CSV file from main.py to replay")
    parser.add_argument("--expect-sober", action="store_true", default=True, help="Expect --csv to be sober (default True)")
    parser.add_argument("--expect-intoxicated", dest="expect_sober", action="store_false", help="Expect --csv to be intoxicated")
    parser.add_argument("--npz-dir", type=str, default=None, help="Optional directory of sober_*.npz archives to audit")
    parser.add_argument("--max-sober-files", type=int, default=20, help="Max sober_*.npz files to sample from --npz-dir")
    parser.add_argument("--model-path", type=str, default=None, help="Optional ML .joblib model to evaluate alongside rules")
    parser.add_argument("--max-fpr", type=float, default=0.02, help="Max allowed intoxication FPR on sober scenarios (default 0.02)")
    args = parser.parse_args()

    results: List[ReplayScenarioResult] = []
    if args.csv:
        frames = load_features_from_csv(args.csv)
        results.append(
            replay_frames(
                name=os.path.basename(args.csv),
                frames=frames,
                expected_sober=args.expect_sober,
                model_path=args.model_path,
                max_intoxication_fpr=args.max_fpr,
            )
        )
    elif args.npz_dir:
        paths = sorted(glob.glob(os.path.join(args.npz_dir, "sober_*.npz")))[: args.max_sober_files]
        for p in paths:
            frames = load_features_from_npz(p)
            results.append(
                replay_frames(
                    name=os.path.basename(p)[:34],
                    frames=frames,
                    expected_sober=True,
                    model_path=args.model_path,
                    max_intoxication_fpr=args.max_fpr,
                )
            )
    else:
        for name, spec in build_builtin_scenarios().items():
            results.append(
                replay_frames(
                    name=name,
                    frames=spec["frames"],
                    expected_sober=spec["expected_sober"],
                    model_path=args.model_path,
                    max_intoxication_fpr=args.max_fpr,
                )
            )

    print(format_report_table(results))
    all_passed = all(r.passed for r in results)
    print(f"\nReplay Gate: {'PASS' if all_passed else 'FAIL'} ({sum(r.passed for r in results)}/{len(results)} passed)")
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
