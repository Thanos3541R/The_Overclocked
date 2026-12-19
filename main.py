"""Driver Monitoring System — Main Entry Point.

Orchestrates the full face landmark detection and micromotion extraction
pipeline with real-time visualization:

  Frame Capture → Lighting Normalize → Face Mesh (478 landmarks)
  → PnP Normalization → 1-Euro Smoothing → Head Pose Gating
  → Feature Extraction (EAR/MAR/Gaze/PERCLOS) → Output

Usage:
    python main.py                          # webcam, live display
    python main.py --source video.mp4       # video file
    python main.py --headless --save-csv    # no display, CSV output
    python main.py --source 0 --headless    # camera, no display
"""
import argparse
import collections
import csv
import logging
import os
import sys
import threading
import time

logger = logging.getLogger(__name__)

# Fast pre-flight Python version sanity check
if sys.version_info < (3, 9):
    sys.exit(
        f"[FATAL] The Overclocked DMS requires Python 3.9+ (running {sys.version.split()[0]}).\n"
        "Python 3.10 or 3.11 is strongly recommended for seamless pre-compiled binary wheels."
    )

from dataclasses import asdict, fields
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np

from config import PipelineConfig, DEFAULT_CONFIG
from pipeline.frame_capture import FrameCapture
from pipeline.preprocessing import LightingNormalizer
from pipeline.face_mesh_detector import FaceMeshDetector
from pipeline.pnp_normalizer import PnPNormalizer
from pipeline.one_euro_filter import OneEuroFilterBank
from pipeline.head_pose_estimator import HeadPoseGate
from pipeline.feature_extractor import FeatureExtractor, FrameFeatures
from pipeline.calibration import PersonalBaselineCalibrator
from pipeline.imu_gate import SoftwareIMUGate
from pipeline.stabilizer import KinematicStabilizer
from pipeline.classifier import ImpairmentClassifier
from pipeline.bayesian_filter import BayesianEvidenceAccumulator
from pipeline.hardware_bridge import HardwareBuzzerBridge
from pipeline.pre_drive_check import PreDriveCheckConfig, PreDriveMicroCheck
from utils.visualization import Visualizer


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Driver Monitoring System — Face Landmark & Micromotion Pipeline"
    )
    parser.add_argument(
        "--source", type=str, default="0",
        help="Camera index (int) or video file path. Default: 0 (webcam)")
    parser.add_argument(
        "--width", type=int, default=1280,
        help="Requested frame width (default: 1280)")
    parser.add_argument(
        "--height", type=int, default=720,
        help="Requested frame height (default: 720)")
    parser.add_argument(
        "--headless", action="store_true",
        help="Run without OpenCV display window")
    parser.add_argument(
        "--save-csv", action="store_true", default=True, dest="save_csv",
        help="Save features to CSV file (default: enabled)")
    parser.add_argument(
        "--no-csv", action="store_false", dest="save_csv",
        help="Disable CSV feature logging")
    parser.add_argument(
        "--csv-path", "--output-csv", type=str, default="output_features.csv", dest="csv_path",
        help="CSV output file path (default: output_features.csv)")
    parser.add_argument(
        "--output", "--output-video", type=str, default=None, dest="output_video",
        help="Optional path to save annotated output video (.mp4 or .avi)")
    parser.add_argument(
        "--overlay-mode", type=str, choices=["off", "regions", "full", "solid"], default="regions",
        help="HUD landmark overlay mode: 'regions' (default key regions), 'full' (full mesh), 'solid' (color-filled facial parts), 'off'")
    parser.add_argument(
        "--hud-mode", type=str, choices=["dashboard", "clean", "debug"], default="dashboard",
        help="HUD display layout: 'dashboard' (default split-screen cockpit), 'clean' (minimal camera), or 'debug' (full text overlay)")
    parser.add_argument(
        "--mesh-style", type=str, choices=["regions", "full", "solid", "contours", "dots", "off"], default=None,
        help="Legacy alias for --overlay-mode")
    parser.add_argument(
        "--solid-parts", type=str, default=None,
        help="Comma-separated list of solid facial parts to enable initially (e.g. 'eyes,nose,lips,cheeks'). Default: all")
    parser.add_argument(
        "--no-mesh", action="store_true",
        help="Hide face mesh wireframe in visualization (alias for --overlay-mode off)")
    parser.add_argument(
        "--no-iris", action="store_true",
        help="Hide iris crosshairs in visualization")
    parser.add_argument(
        "--no-axes", action="store_true",
        help="Hide head pose axes in visualization")
    parser.add_argument(
        "--config", type=str, default=None,
        help="Optional JSON configuration file path")
    parser.add_argument(
        "--model-path", type=str, default=None,
        help="Path to trained .joblib impairment model (default auto-discover)")
    parser.add_argument(
        "--stabilize-display", action="store_true",
        help="Enable real-time visual video stabilization on the display window (toggle with 's')")
    parser.add_argument(
        "--fast-capture", action="store_true",
        help="Fast camera capture mode (640x480 @ 60 FPS)")
    parser.add_argument(
        "--no-audio", action="store_true",
        help="Disable audio extraction / microphone capture")
    parser.add_argument(
        "--audio-device", type=int, default=None,
        help="Optional sounddevice microphone device index (default: auto-detect)")
    parser.add_argument(
        "--hil-mode",
        type=str,
        choices=["auto", "pi-only", "off"],
        default="auto",
        help="ESP32 hardware buzzer bridge mode: 'auto' (default, activates when ESP32 USB-UART is detected), 'pi-only', or 'off'",
    )
    parser.add_argument(
        "--hil-port",
        type=str,
        default=None,
        help="Optional explicit ESP32 serial port (e.g. /dev/ttyUSB0 or COM3)",
    )
    parser.add_argument(
        "--hil-debounce",
        type=float,
        default=1.5,
        help="Seconds of sustained warning before ESP32 warning beep activates (default: 1.5)",
    )
    parser.add_argument(
        "--evidence-interval",
        type=float,
        default=0.5,
        help="Minimum interval in seconds between Bayesian evidence updates (default: 0.5)",
    )
    parser.add_argument(
        "--profile-path",
        type=str,
        default=None,
        help="Optional JSON path to load/save verified sober personal calibration baselines across sessions",
    )
    parser.add_argument(
        "--driver-id",
        type=str,
        default="default",
        help="Driver identifier stored inside the persistent calibration profile (default: 'default')",
    )
    parser.add_argument(
        "--hud-fps",
        type=float,
        default=15.0,
        help="Target HUD dashboard render FPS for decoupled background rendering (<=0 renders every frame; default: 15.0)",
    )
    parser.add_argument(
        "--pre-drive-check",
        action="store_true",
        help="Run the 6-7s active closed-loop intoxication micro-challenge (smooth pursuit + HGN + voice) before monitoring",
    )
    return parser.parse_args()


class CSVLogger:
    """Thread-safe, streaming CSV logger for FrameFeatures and pipeline diagnostics.

    Writes rows incrementally to disk with line buffering so memory consumption
    remains strictly O(1) constant regardless of run duration.
    """

    def __init__(self, filepath: str):
        self.filepath = filepath
        self._file = open(filepath, "w", newline="", buffering=1, encoding="utf-8")
        self._feature_fields = [f.name for f in fields(FrameFeatures)]
        self._assessment_fields = [
            "risk_score",
            "involuntary_risk_score",
            "voluntary_masking_score",
            "intoxication_risk_score",
            "drowsiness_risk_score",
            "impairment_category",
            "classification",
            "lockout_recommended",
            "ml_probability",
            "bayesian_posterior",
            "bayesian_sustained_s",
            "bayesian_lockout_confirmed",
        ]
        self._field_names = self._feature_fields + self._assessment_fields
        self._writer = csv.DictWriter(self._file, fieldnames=self._field_names)
        self._writer.writeheader()

    def log(
        self,
        features: FrameFeatures,
        assessment: Optional[Any] = None,
        bayesian_state: Optional[Any] = None,
    ):
        """Write a single frame's features and diagnostics to disk immediately (O(1) memory)."""
        row = {f: getattr(features, f) for f in self._feature_fields}
        if assessment is not None:
            row["risk_score"] = round(getattr(assessment, "risk_score", 0.0), 2)
            row["involuntary_risk_score"] = round(getattr(assessment, "involuntary_risk_score", 0.0), 2)
            row["voluntary_masking_score"] = round(getattr(assessment, "voluntary_masking_score", 0.0), 2)
            row["intoxication_risk_score"] = round(getattr(assessment, "intoxication_risk_score", 0.0), 2)
            row["drowsiness_risk_score"] = round(getattr(assessment, "drowsiness_risk_score", 0.0), 2)
            row["impairment_category"] = getattr(assessment, "impairment_category", "ALERT")
            row["classification"] = getattr(assessment, "classification", "")
            row["lockout_recommended"] = getattr(assessment, "lockout_recommended", False)
            ml_prob = getattr(assessment, "ml_probability", None)
            row["ml_probability"] = round(ml_prob, 4) if ml_prob is not None else ""
        else:
            row["risk_score"] = 0.0
            row["involuntary_risk_score"] = 0.0
            row["voluntary_masking_score"] = 0.0
            row["intoxication_risk_score"] = 0.0
            row["drowsiness_risk_score"] = 0.0
            row["impairment_category"] = "ALERT"
            row["classification"] = ""
            row["lockout_recommended"] = False
            row["ml_probability"] = ""

        if bayesian_state is not None:
            row["bayesian_posterior"] = round(getattr(bayesian_state, "posterior_probability", 0.0), 4)
            row["bayesian_sustained_s"] = round(getattr(bayesian_state, "sustained_high_confidence_s", 0.0), 2)
            row["bayesian_lockout_confirmed"] = getattr(bayesian_state, "lockout_confirmed", False)
        else:
            row["bayesian_posterior"] = 0.0
            row["bayesian_sustained_s"] = 0.0
            row["bayesian_lockout_confirmed"] = False

        self._writer.writerow(row)

    def close(self):
        """Flush and close the file."""
        if not self._file.closed:
            self._file.flush()
            self._file.close()


class AsyncFrameRenderer:
    """Decoupled background HUD renderer with a single latest-frame overwrite slot.

    Offloads CPU-heavy OpenCV dashboard compositing from the real-time perception loop
    so frame processing never stalls on UI rendering. OpenCV ``cv2.imshow`` and
    ``cv2.waitKey`` remain on the main thread for cross-platform GUI safety.
    """

    def __init__(self, visualizer: Any, target_fps: float = 15.0):
        self._visualizer = visualizer
        self._min_interval_s = (1.0 / float(target_fps)) if (target_fps and target_fps > 0.0) else 0.0
        self._last_submit_t: float = 0.0
        self._lock = threading.Lock()
        self._work_event = threading.Event()
        self._stop_event = threading.Event()
        self._pending_kwargs: Optional[Dict[str, Any]] = None
        self._latest_frame: Optional[np.ndarray] = None
        self._latest_seq: int = 0
        self._consumed_seq: int = 0
        self.last_error: Optional[Exception] = None
        self._thread = threading.Thread(target=self._worker_loop, name="dms-hud-renderer", daemon=True)
        self._thread.start()

    def submit(self, frame: np.ndarray, **render_kwargs: Any) -> bool:
        """Submit latest frame/telemetry for background rendering (non-blocking, drops stale slot)."""
        now = time.perf_counter()
        if self._min_interval_s > 0.0 and (now - self._last_submit_t) < self._min_interval_s:
            return False
        self._last_submit_t = now
        frame_copy = frame.copy() if frame.ndim == 3 else cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        payload = dict(render_kwargs)
        payload["frame"] = frame_copy
        with self._lock:
            self._pending_kwargs = payload
        self._work_event.set()
        return True

    def get_latest_frame(self) -> Optional[np.ndarray]:
        """Return newest rendered dashboard frame if updated since last call, else None."""
        with self._lock:
            if self._latest_frame is None or self._latest_seq == self._consumed_seq:
                return None
            self._consumed_seq = self._latest_seq
            return self._latest_frame

    def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            if not self._work_event.wait(timeout=0.1):
                continue
            self._work_event.clear()
            with self._lock:
                payload = self._pending_kwargs
                self._pending_kwargs = None
            if payload is None:
                continue
            try:
                viz_frame = payload.pop("frame")
                rendered = self._visualizer.render_dashboard(viz_frame, **payload)
                with self._lock:
                    self._latest_frame = rendered
                    self._latest_seq += 1
            except Exception as exc:
                self.last_error = exc
                logger.warning("[AsyncFrameRenderer] Render error: %s", exc, exc_info=True)

    def stop(self) -> None:
        """Signal worker thread to exit and wait briefly for clean teardown."""
        self._stop_event.set()
        self._work_event.set()
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)


class StageLatencyProfiler:
    """Lightweight rolling-window per-stage latency profiler (in milliseconds)."""

    STAGES = ("capture", "mediapipe", "features", "audio", "ml_classify", "end_to_end")

    def __init__(self, maxlen: int = 300):
        """Initialize rolling latency deques (default 300 frames) and drop counter."""
        self.maxlen = int(maxlen)
        self.samples: Dict[str, collections.deque] = {
            stage: collections.deque(maxlen=self.maxlen) for stage in self.STAGES
        }
        self.dropped_frames: int = 0

    def record(self, stage: str, elapsed_sec: float) -> None:
        """Record a stage duration in seconds (stored internally as milliseconds)."""
        if stage not in self.samples:
            self.samples[stage] = collections.deque(maxlen=self.maxlen)
        self.samples[stage].append(max(0.0, float(elapsed_sec)) * 1000.0)

    def summary(self) -> Dict[str, Dict[str, float]]:
        """Compute p50 (median), p95, and p99 latency in ms per stage via np.percentile."""
        stats: Dict[str, Dict[str, float]] = {}
        for stage, buf in self.samples.items():
            if not buf:
                stats[stage] = {"p50": 0.0, "p95": 0.0, "p99": 0.0, "count": 0}
            else:
                arr = np.asarray(buf, dtype=np.float64)
                p50, p95, p99 = np.percentile(arr, [50, 95, 99])
                stats[stage] = {
                    "p50": float(p50),
                    "p95": float(p95),
                    "p99": float(p99),
                    "count": int(len(arr)),
                }
        return stats

    def format_table(self) -> str:
        """Render a human-readable per-stage p50/p95/p99 latency table (ms)."""
        stats = self.summary()
        lines = [
            f"[DMS] Per-Stage Latency Summary (ms, window <= {self.maxlen}, dropped={self.dropped_frames}):",
            "  Stage         |     p50 |     p95 |     p99 | Samples",
            "  --------------+---------+---------+---------+--------",
        ]
        for stage, vals in stats.items():
            lines.append(
                f"  {stage:<13} | {vals['p50']:7.2f} | {vals['p95']:7.2f} | "
                f"{vals['p99']:7.2f} | {int(vals['count']):7d}"
            )
        return "\n".join(lines)


def _get_capture_frame_id(capture_obj: Any) -> Optional[int]:
    """Return the monotonic capture frame ID for live dropped-frame detection."""
    for attr in ("frame_id", "last_frame_id", "_consumed_frame_seq", "_raw_frame_seq"):
        val = getattr(capture_obj, attr, None)
        if isinstance(val, int) and not isinstance(val, bool):
            return val
    return None


def _log_periodic_telemetry(
    profiler: StageLatencyProfiler,
    telemetry_frames: int,
    telemetry_proc_s: float,
    cam_fps: Optional[float],
    visualizer: Any,
) -> None:
    """Print periodic capture FPS, processing FPS, dropped frames, and E2E p50/p95."""
    if telemetry_frames > 0 and telemetry_proc_s > 0.0:
        cpu_ms = (telemetry_proc_s / telemetry_frames) * 1000.0
        processing_fps = 1000.0 / max(cpu_ms, 1e-3)
    else:
        processing_fps = getattr(visualizer, "fps", getattr(visualizer, "_fps", 0.0))
    e2e = profiler.summary().get("end_to_end", {"p50": 0.0, "p95": 0.0})
    cam_label = f"Capture: {cam_fps:.1f} FPS | " if cam_fps is not None else ""
    print(
        f"[DMS Telemetry] {cam_label}"
        f"Processing: {processing_fps:.1f} FPS | "
        f"Dropped: {profiler.dropped_frames} | "
        f"E2E p50={e2e['p50']:.1f}ms p95={e2e['p95']:.1f}ms"
    )


def run_pipeline(config: PipelineConfig, args: argparse.Namespace):
    """Run the full driver monitoring pipeline."""

    # ── Parse source ──
    try:
        source = int(args.source)
    except ValueError:
        source = args.source  # video file path

    # ── Initialize all components ──
    req_width = 640 if getattr(args, "fast_capture", False) else args.width
    req_height = 480 if getattr(args, "fast_capture", False) else args.height
    req_fps = 60.0 if getattr(args, "fast_capture", False) else config.target_fps
    capture = FrameCapture(
        source=source,
        width=req_width,
        height=req_height,
        target_fps=req_fps,
        anti_motion_blur=config.anti_motion_blur,
    )
    preprocessor = LightingNormalizer(
        clip_limit=config.clahe_clip_limit,
        tile_grid_size=config.clahe_tile_grid,
        low_light_threshold=config.low_light_threshold,
        gamma_dark=config.gamma_dark,
        gamma_dim=config.gamma_dim,
    )
    detector = FaceMeshDetector(
        max_faces=config.max_faces,
        refine_landmarks=config.refine_landmarks,
        min_detection_confidence=config.min_detection_confidence,
        min_tracking_confidence=config.min_tracking_confidence,
        enable_adaptive_roi=config.enable_adaptive_roi,
        roi_margin=config.roi_margin,
        roi_alpha=config.roi_alpha,
    )
    normalizer = PnPNormalizer(
        frame_width=capture.frame_width,
        frame_height=capture.frame_height,
        focal_length=config.focal_length_px,
        calibration_path=config.camera_calibration_path,
    )
    pose_gate = HeadPoseGate(
        yaw_limit=config.yaw_limit,
        pitch_down_limit=config.pitch_down_limit,
        pitch_up_limit=config.pitch_up_limit,
    )
    # Scale temporal frame counts dynamically to actual FPS (e.g. 500ms microsleep, 1.0s yawn)
    scaled_microsleep_frames = max(5, int(round(0.50 * capture.fps)))
    scaled_yawn_frames = max(10, int(round(1.0 * capture.fps)))

    extractor = FeatureExtractor(
        blink_threshold=config.ear_blink_threshold,
        mar_yawn_threshold=config.mar_yawn_threshold,
        perclos_window_sec=config.perclos_window_sec,
        perclos_alert_threshold=config.perclos_alert_threshold,
        microsleep_frames=scaled_microsleep_frames,
        yawn_frames=scaled_yawn_frames,
        gaze_dispersion_window_sec=config.gaze_dispersion_window_sec,
        saccade_onset_velocity=config.saccade_onset_velocity,
        saccade_offset_velocity=config.saccade_offset_velocity,
        eccentric_gaze_threshold=config.eccentric_gaze_threshold,
        gen_drift_min_vel=config.gen_drift_min_vel,
        gen_drift_max_vel=config.gen_drift_max_vel,
        gen_reset_min_vel=config.gen_reset_min_vel,
        loc_vergence_threshold_deg=config.loc_vergence_threshold_deg,
        vor_min_head_speed=config.vor_min_head_speed,
        vor_max_head_speed=config.vor_max_head_speed,
        pursuit_window_sec=config.pursuit_window_sec,
        perclos_min_warmup_sec=5.0,
        fps=capture.fps,
        deg_per_iris_unit=config.deg_per_iris_unit,
        saccade_deg_per_unit=config.saccade_deg_per_unit,
        saccade_subpixel_deadzone_dx=config.saccade_subpixel_deadzone_dx,
        saccade_subpixel_deadzone_hypot=config.saccade_subpixel_deadzone_hypot,
        saccade_head_motion_dx=config.saccade_head_motion_dx,
        eye_socket_vel_threshold=config.eye_socket_vel_threshold,
        blink_phase_timeout_frames=config.blink_phase_timeout_frames,
        sway_window_sec=config.sway_window_sec,
        sway_yaw_gate_deg_s=config.sway_yaw_gate_deg_s,
        sway_nod_reset_deg_s=config.sway_nod_reset_deg_s,
        rigid_head_sway_threshold=config.rigid_head_sway_threshold,
    )
    calibrator = PersonalBaselineCalibrator(calibration_duration_sec=30.0, fps=capture.fps)
    imu_gate = SoftwareIMUGate(
        accel_threshold=config.head_accel_threshold,
        freeze_duration_ms=config.imu_freeze_ms,
        window_size=config.imu_accel_window,
        continuous_accel_min=config.continuous_vibration_accel_min,
        continuous_duration_sec=config.continuous_vibration_duration_s,
        max_freeze_duty_cycle=config.max_freeze_duty_cycle,
    )
    stabilizer = KinematicStabilizer()
    audio_extractor = None
    if getattr(config, "enable_voice_detection", True) and not getattr(args, "no_audio", False):
        try:
            from pipeline.audio_extractor import AudioIntoxicationExtractor
            is_video_file = isinstance(source, str) and os.path.isfile(source)
            audio_extractor = AudioIntoxicationExtractor(
                sample_rate=getattr(config, "audio_sample_rate", 16000),
                window_sec=getattr(config, "audio_window_sec", 2.0),
                source_path=source if is_video_file else None,
                enable_live_mic=(not is_video_file and not getattr(args, "no_audio", False)),
                device=getattr(args, "audio_device", None),
            )
        except Exception as exc:
            logger.warning("Failed to initialize AudioIntoxicationExtractor: %s", exc)
            audio_extractor = None
    model_path = getattr(args, "model_path", None)
    if model_path is None:
        candidates = [
            "models/involuntary_model.joblib",
            "models/baseline_impairment_model.joblib",
            "models/all_features_model.joblib",
        ]
        for c in candidates:
            if os.path.exists(c):
                model_path = c
                break

    if model_path and os.path.exists(model_path):
        print(f"[DMS] Loaded trained ML model: {model_path}")
        classifier = ImpairmentClassifier(
            model_path=model_path,
            fps=capture.fps,
            max_occlusion_hold_frames=config.max_occlusion_hold_frames,
            enable_ml_model=True,
        )
    else:
        classifier = ImpairmentClassifier(
            fps=capture.fps,
            max_occlusion_hold_frames=config.max_occlusion_hold_frames,
            enable_ml_model=True,
        )
    bayesian_filter = BayesianEvidenceAccumulator(
        lockout_sustained_sec=15.0,
        min_update_interval_sec=args.evidence_interval,
    )

    # Load persistent sober calibration profile across sessions if provided
    profile_path = getattr(args, "profile_path", None)
    driver_id = getattr(args, "driver_id", "default")
    calibration_applied = False
    if profile_path and os.path.exists(profile_path):
        loaded_profile = calibrator.load_profile(profile_path)
        if loaded_profile is not None:
            calibrator.apply_to(extractor, classifier, pose_gate=pose_gate)
            calibration_applied = True
            print(
                f"[DMS] Loaded persistent sober baseline profile: {profile_path} "
                f"(EAR={loaded_profile.ear_baseline:.3f}, blink_up={loaded_profile.blink_upstroke_baseline:.2f})"
            )

    # Optional active 6-7s pre-drive closed-loop intoxication micro-challenge
    pre_drive_check: Optional[PreDriveMicroCheck] = None
    pre_drive_evaluated = False
    if getattr(args, "pre_drive_check", False):
        pre_drive_check = PreDriveMicroCheck(
            PreDriveCheckConfig(enable_voice_phase=(audio_extractor is not None))
        )
        print("[DMS] Active pre-drive intoxication micro-challenge armed (smooth pursuit + HGN + voice).")

    profiler = StageLatencyProfiler(maxlen=300)
    last_audio_s = 0.0
    active_audio_ext = audio_extractor if audio_extractor is not None else getattr(extractor, "audio_extractor", None)
    if active_audio_ext is not None and hasattr(active_audio_ext, "update"):
        _orig_audio_update = active_audio_ext.update

        def _timed_audio_update(*call_args, **call_kwargs):
            nonlocal last_audio_s
            t_audio_0 = time.perf_counter()
            try:
                return _orig_audio_update(*call_args, **call_kwargs)
            finally:
                last_audio_s += max(0.0, time.perf_counter() - t_audio_0)

        active_audio_ext.update = _timed_audio_update

    # Filter bank (lazy-initialized on first valid frame)
    filter_bank: Optional[OneEuroFilterBank] = None

    # Visualization
    if args.no_mesh:
        overlay_mode = "off"
    elif getattr(args, "mesh_style", None) is not None:
        overlay_mode = "regions" if args.mesh_style in ("contours", "dots") else args.mesh_style
    else:
        overlay_mode = getattr(args, "overlay_mode", "regions")
    enabled_parts = (
        [p.strip() for p in args.solid_parts.split(",") if p.strip()]
        if getattr(args, "solid_parts", None)
        else None
    )
    visualizer = Visualizer(
        overlay_mode=overlay_mode,
        show_iris=not args.no_iris,
        show_pose_axes=not args.no_axes,
        enabled_solid_parts=enabled_parts,
        stabilize_display=getattr(args, "stabilize_display", False),
        hud_mode=getattr(args, "hud_mode", "dashboard"),
    )

    if not args.headless:
        try:
            cv2.namedWindow("Driver Monitor", cv2.WINDOW_NORMAL)
            cv2.setMouseCallback("Driver Monitor", visualizer.handle_mouse_click)
        except cv2.error:
            pass

    # Decouple CPU-heavy HUD rendering from the live camera perception loop
    async_renderer: Optional[AsyncFrameRenderer] = None
    hud_fps = float(getattr(args, "hud_fps", 15.0))
    if not args.headless and not args.output_video and capture.is_camera and hud_fps > 0.0:
        async_renderer = AsyncFrameRenderer(visualizer, target_fps=hud_fps)

    # CSV logger
    csv_logger: Optional[CSVLogger] = None
    save_csv = getattr(args, "save_csv", None)
    if save_csv is None:
        save_csv = getattr(config, "save_csv", True)
    if save_csv:
        csv_path = getattr(args, "csv_path", None) or getattr(config, "csv_output_path", "output_features.csv")
        csv_logger = CSVLogger(csv_path)
        print(f"[DMS] CSV logging active -> {csv_path}")

    print(f"[DMS] Pipeline ready — {capture.frame_width}x{capture.frame_height} "
          f"@ nominal {capture.fps:.1f} fps")
    print(f"[DMS] Input type: {'Grayscale (NIR)' if capture.is_grayscale else 'BGR (RGB camera)'}")
    if not args.headless:
        print("[DMS] Controls: 'q' quit | 'p' pause | 'd' HUD view | 'v' overlay | 'r' ROI box | 's' video stabilizer | 'u' unlatch/reset")
        print("[DMS] Solid mode: [1] Forehead [2] Cheeks [3] Chin [4] Lips [5] Eyes [6] Nose [7] Brows [8] Face | [0] Toggle all")

    # ── Main loop ──
    paused = False
    frame_id = 0
    prev_capture_frame_id: Optional[int] = None
    t0 = time.perf_counter()
    camera_t0: Optional[float] = None
    last_telemetry_time = t0
    telemetry_frames = 0
    telemetry_proc_s = 0.0
    video_writer: Optional[cv2.VideoWriter] = None
    video_writer_size: Optional[Tuple[int, int]] = None

    last_raw_frame = None
    last_smooth_landmarks = None
    last_features = None
    last_normalizer = None
    last_pnp_success = None
    last_assessment = None
    last_bayesian_state = None
    last_roi_bounds = None
    last_shift_vector = None
    missing_face_frames = 0

    def _poll_gui_events(wait_ms: int = 1) -> str:
        """Pump OpenCV GUI message queue and return 'quit', 'pause_toggle', or 'continue'."""
        if args.headless:
            return "continue"
        try:
            key = cv2.waitKey(wait_ms) & 0xFF
            if key in (ord('q'), ord('Q'), 27):  # 'q', 'Q', or ESC
                return "quit"
            elif key in (ord('p'), ord('P')):
                return "pause_toggle"
            elif key in (ord('u'), ord('U')):
                nonlocal last_lockout_confirmed
                bayesian_filter.unlatch(park_gear_confirmed=True)
                classifier.reset()
                last_lockout_confirmed = False
                hil_bridge.reset_debounce()
                hil_bridge.send_state("SOBER", lockout_confirmed=False)
                print("[DMS] Simulating PARK gear: Bayesian lockout unlatched & classifier reset.")
            elif key != 255:
                visualizer.handle_key(key)
            # Also detect if user clicked the window title-bar [X] close button
            if cv2.getWindowProperty("Driver Monitor", cv2.WND_PROP_VISIBLE) < 1:
                return "quit"
        except cv2.error as exc:
            print(f"[DMS] OpenCV GUI error: {exc}. Switching to headless mode.")
            args.headless = True
        return "continue"

    hil_bridge = HardwareBuzzerBridge(
        mode=getattr(args, "hil_mode", "auto"),
        port=getattr(args, "hil_port", None),
        warning_debounce_sec=float(getattr(args, "hil_debounce", 1.5)),
    )
    hil_bridge.connect()
    last_lockout_confirmed = False

    try:
        while capture.is_open():
            if paused:
                if not args.headless:
                    action = _poll_gui_events(wait_ms=50)
                    if action == "quit":
                        break
                    elif action == "pause_toggle":
                        paused = False
                        prev_capture_frame_id = None
                    elif getattr(visualizer, "_mouse_clicked", False):
                        visualizer._mouse_clicked = False
                        if last_raw_frame is not None:
                            viz_frame = last_raw_frame.copy() if len(last_raw_frame.shape) == 3 else cv2.cvtColor(last_raw_frame, cv2.COLOR_GRAY2BGR)
                            display_frame = visualizer.render_dashboard(
                                viz_frame,
                                last_smooth_landmarks,
                                last_features,
                                last_normalizer,
                                pnp_success=last_pnp_success,
                                assessment=last_assessment,
                                bayesian_state=last_bayesian_state,
                                calibration_progress=calibrator.progress,
                                roi_bounds=last_roi_bounds,
                                shift_vector=last_shift_vector,
                                hil_connected=hil_bridge.connected,
                            )
                            cv2.imshow("Driver Monitor", display_frame)
                else:
                    time.sleep(0.05)
                continue

            t_cap_start = time.perf_counter()
            frame = capture.read()
            t_cap_end = time.perf_counter()
            if frame is None:
                break

            if capture.is_camera and not getattr(capture, "last_frame_is_new", True):
                if not args.headless:
                    action = _poll_gui_events(wait_ms=1)
                    if action == "quit":
                        break
                    elif action == "pause_toggle":
                        paused = True
                        prev_capture_frame_id = None
                else:
                    time.sleep(0.001)
                continue

            profiler.record("capture", t_cap_end - t_cap_start)
            if capture.is_camera:
                cap_fid = _get_capture_frame_id(capture)
                if cap_fid is not None:
                    if prev_capture_frame_id is not None and cap_fid > prev_capture_frame_id + 1:
                        profiler.dropped_frames += cap_fid - prev_capture_frame_id - 1
                    prev_capture_frame_id = cap_fid

            frame_id += 1
            frame_proc_t0 = time.perf_counter()
            if capture.is_camera:
                if camera_t0 is None:
                    camera_t0 = capture.last_frame_timestamp
                timestamp = max(0.0, capture.last_frame_timestamp - camera_t0)
            else:
                timestamp = max(0.0, capture.last_frame_timestamp)

            # ── Stage 1: Preprocessing ──
            face_bbox = (
                detector.roi_tracker.get_crop_bounds(frame.shape)
                if detector.roi_tracker.is_tracking
                else None
            )
            processed = preprocessor.process(frame, face_bbox=face_bbox)

            # ── Stage 2: Face Mesh Detection ──
            face_center = (detector.roi_tracker.cx, detector.roi_tracker.cy) if (detector.roi_tracker.is_tracking and detector.roi_tracker.cx is not None and detector.roi_tracker.cy is not None) else None
            face_scale = detector.roi_tracker.scale if detector.roi_tracker.is_tracking else None
            dx_cam, dy_cam, is_bumpy = stabilizer.estimate_frame_shift(
                frame,
                face_center=face_center,
                face_scale=face_scale,
            )
            t_mp_start = time.perf_counter()
            landmarks = detector.detect(
                processed,
                shift_hint=(dx_cam, dy_cam),
                timestamp_s=timestamp,
            )
            profiler.record("mediapipe", time.perf_counter() - t_mp_start)

            if landmarks is None:
                missing_face_frames += 1
                if missing_face_frames > config.max_occlusion_hold_frames:
                    normalizer.reset()
                    imu_gate.reset()
                    stabilizer.reset()
                    filter_bank = None
                last_audio_s = 0.0
                t_feat_start = time.perf_counter()
                features = extractor.compute(
                    landmarks=None,
                    timestamp=timestamp,
                    frame_id=frame_id,
                    face_valid=False,
                    imu_gated=False,
                    gating_reason="no_face",
                    frame=frame,
                    vibration_score=stabilizer.vibration_score,
                    audio_extractor=audio_extractor,
                )
                feat_elapsed = max(0.0, time.perf_counter() - t_feat_start)
                profiler.record("audio", last_audio_s)
                profiler.record("features", max(0.0, feat_elapsed - last_audio_s))

                t_ml_start = time.perf_counter()
                assessment = classifier.evaluate_temporal_stream(features)
                profiler.record("ml_classify", time.perf_counter() - t_ml_start)

                bayesian_state = bayesian_filter.update(assessment, timestamp, features=features)
                last_lockout_confirmed = bool(bayesian_state.lockout_confirmed)
                if csv_logger is not None:
                    csv_logger.log(features, assessment=assessment, bayesian_state=bayesian_state)

                last_raw_frame = frame
                last_smooth_landmarks = None
                last_features = features
                last_normalizer = None
                last_pnp_success = False
                last_assessment = assessment
                last_bayesian_state = bayesian_state
                last_roi_bounds = face_bbox
                last_shift_vector = (dx_cam, dy_cam)

                now_t = time.perf_counter()
                frame_elapsed_s = max(0.0, now_t - frame_proc_t0)
                profiler.record("end_to_end", frame_elapsed_s)
                telemetry_frames += 1
                telemetry_proc_s += frame_elapsed_s
                cam_fps = getattr(capture, "actual_capture_fps", capture.fps) if capture.is_camera else None
                if now_t - last_telemetry_time >= 3.0:
                    _log_periodic_telemetry(
                        profiler=profiler,
                        telemetry_frames=telemetry_frames,
                        telemetry_proc_s=telemetry_proc_s,
                        cam_fps=cam_fps,
                        visualizer=visualizer,
                    )
                    last_telemetry_time = now_t
                    telemetry_frames = 0
                    telemetry_proc_s = 0.0

                if not args.headless or args.output_video:
                    try:
                        viz_frame = frame.copy() if len(frame.shape) == 3 else cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
                        display_frame = visualizer.render_dashboard(
                            viz_frame,
                            None,
                            features,
                            None,
                            pnp_success=False,
                            assessment=assessment,
                            bayesian_state=bayesian_state,
                            calibration_progress=calibrator.progress,
                            roi_bounds=face_bbox,
                            shift_vector=(dx_cam, dy_cam),
                            hil_connected=hil_bridge.connected,
                        )
                        if args.output_video:
                            if video_writer is None:
                                h_out, w_out = display_frame.shape[:2]
                                video_writer_size = (w_out, h_out)
                                fps_out = capture.fps if (capture.fps and capture.fps > 0) else 30.0
                                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                                video_writer = cv2.VideoWriter(args.output_video, fourcc, fps_out, video_writer_size)
                            out_frame = (
                                cv2.resize(display_frame, video_writer_size)
                                if (display_frame.shape[1], display_frame.shape[0]) != video_writer_size
                                else display_frame
                            )
                            video_writer.write(out_frame)

                        if not args.headless:
                            cv2.imshow("Driver Monitor", display_frame)
                            action = _poll_gui_events(wait_ms=1)
                            if action == "quit":
                                break
                            elif action == "pause_toggle":
                                paused = True
                                prev_capture_frame_id = None
                    except cv2.error as exc:
                        print(f"[DMS] OpenCV GUI error: {exc}. Switching to headless mode.")
                        args.headless = True
                hil_bridge.send_state("SOBER", lockout_confirmed=last_lockout_confirmed)
                continue

            missing_face_frames = 0

            # ── Stage 3: Split-Bandwidth 1-Euro Temporal Filtering ──
            # Filter raw 2D/3D landmarks FIRST to eliminate detector sub-pixel jitter
            # before non-linear PnP optimization, preventing pose chatter.
            eff_vibration = max(stabilizer.vibration_score, 1.0 if imu_gate.continuous_vibration_active else 0.0)
            if filter_bank is None:
                filter_bank = OneEuroFilterBank(
                    t0=timestamp,
                    x0=landmarks,
                    landmark_min_cutoff=config.landmark_min_cutoff,
                    landmark_beta=config.landmark_beta,
                    landmark_d_cutoff=config.landmark_d_cutoff,
                    eyelid_min_cutoff=config.eyelid_min_cutoff,
                    eyelid_beta=config.eyelid_beta,
                    eyelid_d_cutoff=config.eyelid_d_cutoff,
                    iris_min_cutoff=config.iris_min_cutoff,
                    iris_beta=config.iris_beta,
                    iris_d_cutoff=config.iris_d_cutoff,
                    corner_min_cutoff=config.corner_min_cutoff,
                    corner_beta=config.corner_beta,
                    ear_min_cutoff=config.ear_min_cutoff,
                    ear_beta=config.ear_beta,
                )
                smooth_landmarks = landmarks
            else:
                smooth_landmarks = filter_bank.filter_landmarks(
                    timestamp, landmarks, vibration_score=eff_vibration
                )

            # ── Stage 4: PnP Pose Estimation on Smoothed Landmarks ──
            pnp_success = normalizer.solve_pose(smooth_landmarks)

            # ── Stage 5: Face Normalization ──
            norm_landmarks = normalizer.normalize_landmarks(smooth_landmarks)

            # ── Stage 6: Head Pose Gating ──
            euler = normalizer.get_euler_angles()
            pose_state = pose_gate.check(euler)

            # ── Stage 7: IMU (Software) Gating with Rotational Decoupling ──
            imu_frozen = imu_gate.update(
                timestamp=timestamp,
                tvec=normalizer.tvec if pnp_success else None,
                euler_angles=euler if pnp_success else None,
            )

            # Recompute eff_vibration in case imu_gate updated continuous_vibration_active
            eff_vibration = max(stabilizer.vibration_score, 1.0 if imu_gate.continuous_vibration_active else 0.0)

            # ── Stage 8: Feature Extraction (Pass raw frame + un-rotated image_landmarks) ──
            last_audio_s = 0.0
            t_feat_start = time.perf_counter()
            features = extractor.compute(
                landmarks=norm_landmarks,
                timestamp=timestamp,
                frame_id=frame_id,
                face_valid=pose_state.face_valid,
                head_yaw=pose_state.yaw,
                head_pitch=pose_state.pitch,
                head_roll=pose_state.roll,
                imu_gated=imu_frozen,
                gating_reason=pose_state.gating_reason,
                frame=frame,
                image_landmarks=smooth_landmarks,
                vibration_score=eff_vibration,
                audio_extractor=audio_extractor,
            )
            feat_elapsed = max(0.0, time.perf_counter() - t_feat_start)
            profiler.record("audio", last_audio_s)
            profiler.record("features", max(0.0, feat_elapsed - last_audio_s))

            # ── Online Personal Baseline Auto-Calibration (one-shot apply + optional profile save) ──
            if features.face_valid and not features.imu_gated:
                if not calibrator.is_calibrated:
                    calibrator.update(features)
                if calibrator.is_calibrated and not calibration_applied:
                    calibrator.apply_to(extractor, classifier, pose_gate=pose_gate)
                    calibration_applied = True
                    if profile_path:
                        calibrator.save_profile(profile_path, driver_id=driver_id)

            # ── Active Pre-Drive Intoxication Micro-Challenge (if enabled) ──
            if pre_drive_check is not None and not pre_drive_evaluated:
                stimulus = pre_drive_check.update(timestamp, features)
                if pre_drive_check.is_complete:
                    pre_result = pre_drive_check.evaluate()
                    pre_drive_check.apply_to_bayesian_filter(bayesian_filter, pre_result)
                    pre_drive_evaluated = True
                    print(f"[DMS] {pre_result.summary}")
                elif not args.headless:
                    try:
                        stim_canvas = pre_drive_check.render_stimulus_overlay(frame, stimulus)
                        cv2.imshow("Driver Monitor", stim_canvas)
                        action = _poll_gui_events(wait_ms=1)
                        if action == "quit":
                            break
                    except cv2.error as exc:
                        print(f"[DMS] OpenCV GUI error: {exc}. Switching to headless mode.")
                        args.headless = True
                    continue

            t_ml_start = time.perf_counter()
            assessment = classifier.evaluate_temporal_stream(features)
            profiler.record("ml_classify", time.perf_counter() - t_ml_start)

            bayesian_state = bayesian_filter.update(assessment, timestamp, features=features)

            last_lockout_confirmed = bool(bayesian_state.lockout_confirmed)
            hil_bridge.send_state(
                classification=assessment.classification,
                lockout_confirmed=last_lockout_confirmed,
                microsleep_detected=bool(getattr(features, "microsleep_detected", False)),
                voice_slurred_detected=bool(getattr(features, "voice_slurred_detected", False)),
                risk_score=float(getattr(assessment, "risk_score", 0.0)),
            )

            # ── Output ──
            if csv_logger is not None:
                csv_logger.log(features, assessment=assessment, bayesian_state=bayesian_state)

            # ── Visualization ──
            current_roi_bounds = (
                detector.roi_tracker.get_crop_bounds(frame.shape)
                if detector.roi_tracker.is_tracking
                else face_bbox
            )
            last_raw_frame = frame
            last_smooth_landmarks = smooth_landmarks
            last_features = features
            last_normalizer = normalizer
            last_pnp_success = pnp_success
            last_assessment = assessment
            last_bayesian_state = bayesian_state
            last_roi_bounds = current_roi_bounds
            last_shift_vector = (dx_cam, dy_cam)

            # ── Periodic Telemetry Log (every 3.0 seconds) ──
            now_t = time.perf_counter()
            frame_elapsed_s = max(0.0, now_t - frame_proc_t0)
            profiler.record("end_to_end", frame_elapsed_s)
            telemetry_frames += 1
            telemetry_proc_s += frame_elapsed_s
            cam_fps = getattr(capture, "actual_capture_fps", capture.fps) if capture.is_camera else None
            if now_t - last_telemetry_time >= 3.0:
                _log_periodic_telemetry(
                    profiler=profiler,
                    telemetry_frames=telemetry_frames,
                    telemetry_proc_s=telemetry_proc_s,
                    cam_fps=cam_fps,
                    visualizer=visualizer,
                )
                last_telemetry_time = now_t
                telemetry_frames = 0
                telemetry_proc_s = 0.0

            if not args.headless or args.output_video:
                try:
                    if async_renderer is not None and not args.output_video:
                        async_renderer.submit(
                            frame,
                            landmarks=smooth_landmarks,
                            features=features,
                            pnp_normalizer=normalizer,
                            pnp_success=pnp_success,
                            assessment=assessment,
                            bayesian_state=bayesian_state,
                            calibration_progress=calibrator.progress,
                            roi_bounds=current_roi_bounds,
                            shift_vector=(dx_cam, dy_cam),
                            cam_fps=cam_fps,
                            hil_connected=hil_bridge.connected,
                        )
                        latest_display = async_renderer.get_latest_frame()
                        if latest_display is not None:
                            cv2.imshow("Driver Monitor", latest_display)
                        action = _poll_gui_events(wait_ms=1)
                        if action == "quit":
                            break
                        elif action == "pause_toggle":
                            paused = True
                            prev_capture_frame_id = None
                    else:
                        viz_frame = frame.copy() if len(frame.shape) == 3 else cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
                        display_frame = visualizer.render_dashboard(
                            viz_frame,
                            smooth_landmarks,
                            features,
                            normalizer,
                            pnp_success=pnp_success,
                            assessment=assessment,
                            bayesian_state=bayesian_state,
                            calibration_progress=calibrator.progress,
                            roi_bounds=current_roi_bounds,
                            shift_vector=(dx_cam, dy_cam),
                            cam_fps=cam_fps,
                            hil_connected=hil_bridge.connected,
                        )
                        if args.output_video:
                            if video_writer is None:
                                h_out, w_out = display_frame.shape[:2]
                                video_writer_size = (w_out, h_out)
                                fps_out = capture.fps if (capture.fps and capture.fps > 0) else 30.0
                                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                                video_writer = cv2.VideoWriter(args.output_video, fourcc, fps_out, video_writer_size)
                            out_frame = (
                                cv2.resize(display_frame, video_writer_size)
                                if (display_frame.shape[1], display_frame.shape[0]) != video_writer_size
                                else display_frame
                            )
                            video_writer.write(out_frame)

                        if not args.headless:
                            cv2.imshow("Driver Monitor", display_frame)
                            action = _poll_gui_events(wait_ms=1)
                            if action == "quit":
                                break
                            elif action == "pause_toggle":
                                paused = True
                                prev_capture_frame_id = None
                except cv2.error as exc:
                    print(f"[DMS] OpenCV GUI error: {exc}. Switching to headless mode.")
                    args.headless = True

    except KeyboardInterrupt:
        print("\n[DMS] Interrupted by user")
    except Exception as exc:
        logger.exception("[DMS] Unexpected error in pipeline loop: %s", exc)
        raise
    finally:
        if async_renderer is not None:
            async_renderer.stop()
        # 1. Close GUI window FIRST and pump waitKey(1) so OS window disappears immediately
        if not args.headless:
            try:
                cv2.destroyAllWindows()
                for _ in range(4):
                    cv2.waitKey(1)
            except cv2.error:
                pass
        print(f"[DMS] Processed {frame_id} frames (dropped: {profiler.dropped_frames})")
        print(profiler.format_table())
        # 2. Flush & close output files before hardware/C++ teardown
        if video_writer is not None:
            try:
                video_writer.release()
                print(f"[DMS] Annotated video saved to: {args.output_video}")
            except Exception:
                pass
        if csv_logger is not None:
            try:
                csv_logger.close()
                print(f"[DMS] CSV saved to: {csv_logger.filepath}")
            except Exception:
                pass
        # 3. Release camera & MediaPipe C++ graphs & audio extractor
        hil_bridge.close()
        if audio_extractor is not None:
            audio_extractor.close()
        capture.release()
        detector.close()


def main():
    """Entry point."""
    args = parse_args()

    # Load configuration from file or use defaults
    if args.config:
        config = PipelineConfig.from_json(args.config)
    else:
        config = DEFAULT_CONFIG

    run_pipeline(config, args)


if __name__ == "__main__":
    main()
