"""
ProctorSession — per-candidate state container.

Wraps every stateful component that was previously scattered as local
variables inside main(). One instance per connected candidate.

Responsibilities:
  - Hold all per-user detectors and state machines
  - Expose run_mediapipe(frame) for the coordinator thread pool
  - Expose update(detections, mp_result, frame, now, fps) for the main tick
  - Expose latest_frame / observed_fps slots written by VideoAnalyzerTrack
  - Save session report + flush proof on close()

What is NOT here (lives in ProctorCoordinator):
  - ObjectDetector (YOLO) — single shared instance, batch inference
  - Thread pool for parallel MediaPipe calls

Import note:
  The detector/core components are imported from the ai-proctor-vision-poc
  package. Copy (or symlink) the following into this project before use:
    detectors/  → HeadPoseDetector, LipDetector
    core/       → AlertEngine, HeadTracker, LivenessDetector,
                  RiskEngine, SpeakerAudioDetector, ExamState
    utils/      → AlertManager, ProofWriter
    settings/   → scoring.py, alerts.py
"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import cv2

# ── Component imports (from ai-proctor-vision-poc, to be moved into project) ──
from detectors import FaceMeshProvider, HeadPoseDetector, LipDetector, merge_by_class
from core.alert_engine import AlertEngine
from core.head_tracker import HeadTracker
from core.liveness import LivenessDetector
from core.risk_engine import RiskEngine, ExamState
from core.audio_monitor import AudioMonitor, SpeakerAudioDetector
from core.object_tracker import ObjectTemporalTracker   # time-based version
from utils import AlertManager, ProofWriter
from utils.draw import draw_alerts, draw_audio_status, draw_detections

# ── Default config values (mirrors config.py from ai-proctor-vision-poc) ──────
# Override by passing a config dict to ProctorSession.__init__
_DEFAULTS = {
    # Detection toggles
    "DETECT_LOOKING_AWAY"    : True,
    "DETECT_LOOKING_DOWN"    : True,
    "DETECT_LOOKING_UP"      : True,
    "DETECT_LOOKING_SIDE"    : True,
    "DETECT_FACE_HIDDEN"     : True,
    "DETECT_PARTIAL_FACE"    : True,
    "DETECT_FAKE_PRESENCE"   : True,
    "DETECT_SPEAKER_AUDIO"   : True,
    "DETECT_PHONE"           : True,
    "DETECT_BOOK"            : True,
    "DETECT_HEADPHONE"       : True,
    "DETECT_EARBUD"          : True,
    "DETECT_MULTIPLE_PEOPLE" : True,

    # Duration thresholds (seconds)
    "LOOKING_AWAY_THRESHOLD" : 2.0,
    "GAZE_THRESHOLD"         : 1.5,

    # Liveness
    "SAMPLE_INTERVAL"        : 0.2,
    "FAKE_WINDOW"            : 15.0,
    "MIN_VARIANCE"           : 0.001,
    "NO_BLINK_TIMEOUT"       : 10,
    "LIVENESS_WEIGHTS"       : {"yaw": 0.45, "gaze": 0.45, "pitch": 0.10},

    # Audio
    "AUDIO_SAMPLE_RATE"      : 16_000,
    "AUDIO_CHANNELS"         : 1,
    "AUDIO_CHUNK_SAMPLES"    : 512,
    "AUDIO_SPEECH_THRESH"    : 0.5,
    "SPEAKER_HOLD_S"         : 0.3,

    # Object tracker (time-based)    "OBJECT_WINDOW"         : 15,   # frames (for backward compatibility)    "OBJECT_WINDOW_S"        : 1.5,
    "VOTE_RATIOS"            : {
        "book":       0.65,
        "phone":      0.55,
        "headphones": 0.55,
        "earbud":     0.50,
        "default":    0.55,
    },

    # Risk engine
    "RISK_SESSION_DURATION_S" : 3600,
    "TIMER_FLICKER_GRACE_S"   : 1.5,

    # Proof / report
    "SAVE_PROOF"       : True,
    "SAVE_REPORT"      : True,
    "PROOF_PRE_S"      : 2.5,
    "PROOF_POST_S"     : 2.5,
    "PROOF_VIDEO_FPS"  : 20.0,
}


class ProctorSession:
    """
    One instance per connected candidate.

    Usage (by ProctorCoordinator):
        session = ProctorSession("cand_1", Path("reports/cand_1"))
        session.start_audio()                        # when WebRTC audio is ready

        # Each coordinator tick:
        mp_result = await loop.run_in_executor(pool, session.run_mediapipe, frame)
        session.update(yolo_detections, mp_result, frame, now, observed_fps)

        # On disconnect:
        session.close()
    """

    def __init__(
        self,
        session_id: str,
        session_dir: Path,
        config: dict | None = None,
        use_webrtc_audio: bool = True,
    ):
        self.session_id    = session_id
        self.session_dir   = Path(session_dir)
        self.proof_dir     = self.session_dir / "proof"
        self.session_dir.mkdir(parents=True, exist_ok=True)

        cfg = {**_DEFAULTS, **(config or {})}

        self.session_start = time.time()
        self.session_clock = time.monotonic()

        # ── Latest frame slot (written by VideoAnalyzerTrack.recv()) ──────────
        # The coordinator reads this each tick. Protected by a simple assignment
        # (GIL-safe for numpy array reference replacement in CPython).
        self.latest_frame:   np.ndarray | None = None
        self.observed_fps:   float             = 15.0   # updated by video track

        # ── Debug overlay snapshot (JPEG bytes, written after each tick) ───────
        # Served by /snapshot/{pc_id}. None until the first coordinator tick.
        self.latest_annotated_frame: bytes | None = None

        # ── Logs ──────────────────────────────────────────────────────────────
        self.alert_log:   list[dict] = []
        self.warning_log: list[dict] = []

        # ── Head-tracker state dict ───────────────────────────────────────────
        self._states: dict = {
            "phone"          : {"active": False, "last_alert": 0},
            "multiple_people": {"active": False, "last_alert": 0},
            "no_person"      : {"active": False, "last_alert": 0},
            "book"           : {"active": False, "last_alert": 0},
            "headphone"      : {"active": False, "last_alert": 0},
            "earbud"         : {"active": False, "last_alert": 0},
            "speaker_audio"  : {"active": False, "last_alert": 0},
            "looking_away"   : {"active": False, "last_alert": 0, "start_time": None},
            "looking_down"   : {"active": False, "last_alert": 0, "start_time": None},
            "looking_up"     : {"active": False, "last_alert": 0, "start_time": None},
            "looking_side"   : {"active": False, "last_alert": 0, "start_time": None},
            "face_hidden"    : {"active": False, "last_alert": 0, "start_time": None},
            "partial_face"   : {"active": False, "last_alert": 0, "start_time": None},
            "fake_presence"  : {"active": False, "last_alert": 0, "start_time": None},
        }

        # ── Alert manager ─────────────────────────────────────────────────────
        self._alert_manager = AlertManager()
        self._alert_manager.on_alert = self._on_api_alert
        self._alert_manager.on_warn  = self._on_warn_notice

        # ── Detectors (per-session, no shared state) ──────────────────────────
        # One shared FaceMesh runs once per frame; both detectors reuse its landmarks.
        # This halves MediaPipe inference time and saves ~150 MB RAM per session.
        self._face_mesh    = FaceMeshProvider()
        self.head_detector = HeadPoseDetector(debug=True, own_mesh=False)
        self.lip_detector  = LipDetector(own_mesh=False)

        # ── State machines ────────────────────────────────────────────────────
        # Calculate vote ratios dynamically from config's hardcoded frame counts
        # (Assuming the original frame window was based on ~15fps)
        window_frames = float(cfg["OBJECT_WINDOW"])
        window_s = window_frames / 15.0  

        vote_ratios = {
            "phone":     float(cfg["PHONE_MIN_VOTES"]) / window_frames,
            "book":      float(cfg["BOOK_MIN_VOTES"]) / window_frames,
            "headphone": float(cfg["EARBUD_MIN_VOTES"]) / window_frames, # Headphones share earbud ratio here
            "earbud":    float(cfg["EARBUD_MIN_VOTES"]) / window_frames,
            "default":   float(cfg["OBJECT_MIN_VOTES"]) / window_frames,
        }

        self.obj_tracker = ObjectTemporalTracker(
            window_s    = window_s,
            vote_ratios = vote_ratios,
        )
        self.alert_engine = AlertEngine()
        self.head_tracker = HeadTracker(
            self._states,
            cfg["LOOKING_AWAY_THRESHOLD"],
            debug=False,
        )
        self.liveness = LivenessDetector(
            cfg["FAKE_WINDOW"],
            cfg["SAMPLE_INTERVAL"],
            cfg["MIN_VARIANCE"],
            cfg["NO_BLINK_TIMEOUT"],
            cfg["LIVENESS_WEIGHTS"],
        )
        self.speaker_audio = SpeakerAudioDetector(hold_s=cfg["SPEAKER_HOLD_S"])
        self.risk = RiskEngine(
            session_duration_s = cfg["RISK_SESSION_DURATION_S"],
            flicker_grace_s    = cfg["TIMER_FLICKER_GRACE_S"],
        )

        # ── Audio monitor ─────────────────────────────────────────────────────────────
        # If use_webrtc_audio=True: Uses push-based VAD (audio chunks pushed from WebRTC)
        # If use_webrtc_audio=False: Uses pyaudio to capture directly from local mic
        self.audio_monitor = AudioMonitor(
            sample_rate      = cfg["AUDIO_SAMPLE_RATE"],
            channels         = cfg["AUDIO_CHANNELS"],
            chunk_samples    = cfg["AUDIO_CHUNK_SAMPLES"],
            speech_threshold = cfg["AUDIO_SPEECH_THRESH"],
        )
        if use_webrtc_audio:
            self.audio_monitor.start_webrtc_mode()
        else:
            self.audio_monitor.start()
        self._cfg = cfg

        # ── Proof writer ──────────────────────────────────────────────────────
        self.proof_writer = ProofWriter(
            str(self.proof_dir),
            fps   = cfg["PROOF_VIDEO_FPS"],
            pre_s = cfg["PROOF_PRE_S"],
            post_s= cfg["PROOF_POST_S"],
        ) if cfg["SAVE_PROOF"] else None

        self._termination_proved = False

        # ── Tick-rate tracking (for object tracker fps calibration) ───────────
        # The object tracker's min_votes threshold must be scaled by the rate at
        # which it is actually called (coordinator tick rate, ~15 Hz), NOT by the
        # video stream fps.  Using video stream fps (e.g. 30) can make min_votes
        # exceed the number of observations collected in the window, making stable
        # detection impossible.
        self._last_tick_mono: float = 0.0
        self._tick_fps:       float = 15.0   # EMA of actual update() call rate

    # ── Audio ─────────────────────────────────────────────────────────────────

    def push_audio_chunk(self, pcm_bytes: bytes, timestamp: float) -> None:
        """
        Called by AudioAnalyzerTrack.recv() to feed raw PCM into the VAD ring.
        Replaces the pyaudio callback used in the single-user version.
        """
        if self.audio_monitor is not None:
            with self.audio_monitor._lock:
                self.audio_monitor._audio_ring.append((timestamp, pcm_bytes))

    # ── MediaPipe (called from thread pool — GIL released during C++ compute) ─

    def run_mediapipe(self, frame: np.ndarray) -> tuple:
        """
        Run FaceMesh once, then HeadPoseDetector + LipDetector from shared landmarks.
        Called from ThreadPoolExecutor so it runs in parallel across sessions.
        Returns (head_result, lip_result).
        """
        ts = time.monotonic() - self.session_clock
        landmarks   = self._face_mesh.process(frame)          # one FaceMesh call
        head_result = self.head_detector.detect(frame, draw=False, landmarks=landmarks)
        lip_result  = self.lip_detector.process(frame, ts, draw=False, landmarks=landmarks)
        return head_result, lip_result

    # ── Main update (called sequentially after MediaPipe results are ready) ───

    def update(
        self,
        detections: list[dict],
        mp_result:  tuple,
        frame:      np.ndarray,
        now:        float,
        fps:        float,
    ) -> None:
        """
        Full per-user state-machine update for one tick.

        Args:
            detections: YOLO output list for this candidate (from batch call).
            mp_result:  (head_result, lip_result) from run_mediapipe().
            frame:      The BGR numpy frame for this tick.
            now:        time.time() at the start of this tick.
            fps:        Current observed fps for this session (from stream_stats).
        """
        cfg = self._cfg

        # Store fps for obj_tracker dynamic min_votes
        self.observed_fps = fps

        # ── Track actual coordinator tick rate for object tracker ─────────────
        # The object tracker's min_votes is scaled by fps.  We must pass the rate
        # at which update() is actually called (coordinator tick rate, ~15 Hz),
        # NOT the video stream fps — otherwise min_votes can exceed the number of
        # observations that accumulate in the time window.
        now_mono = time.monotonic()
        if self._last_tick_mono > 0:
            dt = now_mono - self._last_tick_mono
            if 0 < dt < 1.0:   # ignore gaps > 1s (startup / pauses)
                self._tick_fps = 0.9 * self._tick_fps + 0.1 * (1.0 / dt)
        self._last_tick_mono = now_mono

        # ── Frame quality guard ───────────────────────────────────────────────
        # Subsample 1-in-4 pixels (every 4th row, every 4th column) — 1/16th of
        # the array but fully representative for detecting black/near-black frames.
        # Avoids two full 921 K-element scans (mean + std) on every tick.
        _sample = frame[::4, ::4]
        if _sample.mean() < 5 or _sample.std() < 8:
            return

        # ── Feed proof frame buffer ───────────────────────────────────────────
        if self.proof_writer is not None:
            self.proof_writer.push_frame(frame, now)

        # ── Unpack MediaPipe results ──────────────────────────────────────────
        head_result, lip_result = mp_result
        (
            looking_away, looking_down, looking_up,
            looking_left, looking_right,
            partial_face,
            yaw, pitch, gaze,
            _, blinked, _,
        ) = head_result

        # ── Liveness ──────────────────────────────────────────────────────────
        self.liveness.update(yaw, pitch, gaze, blinked)
        fake = self.liveness.is_fake()

        # ── Audio / lip detection ─────────────────────────────────────────────
        speech_active = (
            self.audio_monitor.speech_active()
            if self.audio_monitor and cfg["DETECT_SPEAKER_AUDIO"]
            else False
        )
        speaker_flagged = (
            self.speaker_audio.update(
                speech_active  = speech_active,
                lip_speaking   = lip_result.is_speaking,
                face_detected  = lip_result.face_detected,
                timestamp      = time.monotonic() - self.session_clock,
            )
            if cfg["DETECT_SPEAKER_AUDIO"] else False
        )

        # ── Parse YOLO detections ─────────────────────────────────────────────
        phone = book = headphone = earbud = False
        phone_conf = book_conf = hp_conf = eb_conf = 1.0
        people_count = 0
        for d in detections:
            cls  = d["class"]
            conf = d.get("confidence", 1.0)
            if   cls == "person"    : people_count += 1
            elif cls == "cell_phone": phone     = True; phone_conf = conf
            elif cls == "book"      : book      = True; book_conf  = conf
            elif cls == "headphone" : headphone = True; hp_conf    = conf
            elif cls == "earbud"    : earbud    = True; eb_conf    = conf

        # ── Head / gaze: duration-gate → risk → alert ─────────────────────────
        face_hidden_cond = people_count > 0 and not (yaw or pitch or gaze)
        no_person_cond   = people_count == 0 and not (yaw or pitch or gaze)

        head_conditions: dict[str, tuple[bool, bool]] = {
            "looking_away" : (looking_away,                  cfg["DETECT_LOOKING_AWAY"]),
            "looking_down" : (looking_down,                  cfg["DETECT_LOOKING_DOWN"]),
            "looking_up"   : (looking_up,                    cfg["DETECT_LOOKING_UP"]),
            "looking_side" : (looking_left or looking_right, cfg["DETECT_LOOKING_SIDE"]),
            "face_hidden"  : (face_hidden_cond,              cfg["DETECT_FACE_HIDDEN"]),
            "partial_face" : (partial_face,                  cfg["DETECT_PARTIAL_FACE"]),
            "fake_presence": (fake and not no_person_cond,   cfg["DETECT_FAKE_PRESENCE"]),
        }

        for key, (cond, enabled) in head_conditions.items():
            if not enabled:
                continue
            threshold = cfg["GAZE_THRESHOLD"] if key == "looking_side" else None
            triggered, dur = self.head_tracker.process(frame, key, cond, threshold=threshold)
            rev = self.risk.process_event(key, triggered, confidence=1.0, duration=dur, now=now)
            self._handle_event(rev, frame, now)

        # ── Object stability: fps-aware tracker → risk → alert ────────────────
        object_flags: dict[str, tuple[bool, bool, float]] = {
            "phone"     : (phone,     cfg["DETECT_PHONE"],     phone_conf),
            "book"      : (book,      cfg["DETECT_BOOK"],      book_conf),
            "headphone" : (headphone, cfg["DETECT_HEADPHONE"], hp_conf),
            "earbud"    : (earbud,    cfg["DETECT_EARBUD"],    eb_conf),
        }
        for key, (present, enabled, conf) in object_flags.items():
            if not enabled:
                continue
            stable = self.obj_tracker.update(key, present, fps=self._tick_fps)
            rev    = self.risk.process_event(key, stable, confidence=conf, now=now)
            self._handle_event(rev, frame, now)

        # ── Multiple people ───────────────────────────────────────────────────
        if cfg["DETECT_MULTIPLE_PEOPLE"]:
            rev = self.risk.process_event("multiple_people", people_count > 1, now=now)
            self._handle_event(rev, frame, now)

        # ── No person ─────────────────────────────────────────────────────────
        rev = self.risk.process_event("no_person", no_person_cond, now=now)
        self._handle_event(rev, frame, now)

        # ── Speaker audio ─────────────────────────────────────────────────────
        if cfg["DETECT_SPEAKER_AUDIO"]:
            rev = self.risk.process_event("speaker_audio", speaker_flagged, now=now)
            self._handle_event(rev, frame, now)

        # ── Debug overlay ─────────────────────────────────────────────────────
        # Draw all debug info on a frame copy and store as JPEG for the monitor.
        partial_face_triggered = bool(
            self._states.get("partial_face", {}).get("active", False)
        )
        self._draw_debug_overlay(
            frame, detections, mp_result, speech_active,
            partial_face_triggered=partial_face_triggered,
        )

    # ── Debug drawing ─────────────────────────────────────────────────────────

    # State overlay colours (BGR) — mirrors main.py
    _STATE_COLORS = {
        "NORMAL"      : (0, 200, 0),
        "WARNING"     : (0, 200, 255),
        "HIGH_RISK"   : (0, 100, 255),
        "ADMIN_REVIEW": (0, 0, 255),
        "TERMINATED"  : (0, 0, 180),
    }

    def _draw_risk_overlay(self, frame: np.ndarray) -> None:
        """Semi-transparent risk score panel (top-right), ported from POC main.py."""
        h, w  = frame.shape[:2]
        info  = self.risk.get_display()
        score = info["score"]
        state_name = info["state"]
        color = self._STATE_COLORS.get(state_name, (200, 200, 200))

        multi_dur = self.risk.continuous_duration("multiple_people")
        no_dur    = self.risk.continuous_duration("no_person")
        extra_lines = (1 if multi_dur > 0 else 0) + (1 if no_dur > 0 else 0)

        panel_w, panel_h = 220, 82 + extra_lines * 18
        x1 = w - panel_w - 10;  y1 = 10
        x2 = w - 10;             y2 = y1 + panel_h

        # ROI-based blend: copy only the panel region (~220×92 px) instead of
        # the full frame (~640×480 px) — ~15× less memory and arithmetic.
        roi     = frame[y1:y2, x1:x2]
        panel   = roi.copy()
        panel[:] = (30, 30, 30)
        cv2.addWeighted(panel, 0.55, roi, 0.45, 0, roi)

        cv2.putText(frame, f"Risk: {score:.0f}  (F:{info['fixed']:.0f} D:{info['decaying']:.0f})",
                    (x1 + 6, y1 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1)
        cv2.putText(frame, state_name,
                    (x1 + 6, y1 + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.58, color, 2)

        bx1 = x1 + 6;  bx2 = x2 - 6;  by = y1 + 58
        bw  = bx2 - bx1
        filled = int(bw * min(score, 100) / 100)
        cv2.rectangle(frame, (bx1, by - 6), (bx2, by + 3), (55, 55, 55), -1)
        if filled > 0:
            cv2.rectangle(frame, (bx1, by - 6), (bx1 + filled, by + 3), color, -1)

        cv2.putText(frame, "F=fixed  D=decaying",
                    (x1 + 6, y1 + 76), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (150, 150, 150), 1)

        debug_y = y1 + 76 + 18
        for dur, label in [(multi_dur, "MultiPpl"), (no_dur, "NoPerson")]:
            if dur > 0:
                bar_frac   = min(dur / 20.0, 1.0)
                timer_color = (0, 0, 255) if dur >= 15 else (0, 165, 255)
                cv2.putText(frame, f"{label}: {dur:.1f}s / 20s",
                            (x1 + 6, debug_y), cv2.FONT_HERSHEY_SIMPLEX, 0.40, timer_color, 1)
                bar_x2 = bx1 + int(bw * bar_frac)
                cv2.rectangle(frame, (bx1, debug_y + 3), (bx2, debug_y + 7), (55, 55, 55), -1)
                if bar_x2 > bx1:
                    cv2.rectangle(frame, (bx1, debug_y + 3), (bar_x2, debug_y + 7), timer_color, -1)
                debug_y += 18

        if info["terminated"]:
            cv2.rectangle(frame, (0, h // 2 - 32), (w, h // 2 + 32), (0, 0, 180), -1)
            cv2.putText(frame, "EXAM TERMINATED",
                        (w // 2 - 165, h // 2 + 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3)

    def _draw_partial_face_banner(self, frame: np.ndarray) -> None:
        """Orange bottom banner when candidate is too far from camera."""
        h, w = frame.shape[:2]
        banner_h = 70
        y1 = h - banner_h
        # ROI-based blend: copy only the banner strip (~640×70 px) instead of
        # the full frame.
        roi     = frame[y1:h, 0:w]
        banner  = roi.copy()
        banner[:] = (0, 120, 255)
        cv2.addWeighted(banner, 0.82, roi, 0.18, 0, roi)
        msg = "MOVE CLOSER TO CAMERA"
        sz  = cv2.getTextSize(msg, cv2.FONT_HERSHEY_SIMPLEX, 0.95, 3)[0]
        cv2.putText(frame, msg, ((w - sz[0]) // 2, y1 + 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.95, (255, 255, 255), 3, cv2.LINE_AA)
        sub = "Face too small — earphone detection may be impaired"
        sz2 = cv2.getTextSize(sub, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)[0]
        cv2.putText(frame, sub, ((w - sz2[0]) // 2, y1 + 56),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1, cv2.LINE_AA)

    def _draw_debug_overlay(
        self,
        frame: np.ndarray,
        detections: list[dict],
        mp_result: tuple,
        speech_active: bool,
        partial_face_triggered: bool = False,
    ) -> None:
        """
        Draw all debug overlays on a copy of *frame*, JPEG-encode it, and
        store the bytes in self.latest_annotated_frame for the /snapshot endpoint.
        """
        canvas = frame.copy()

        head_result, lip_result = mp_result

        # YOLO bounding boxes
        draw_detections(canvas, detections)

        # MediaPipe: iris dots, nose, H/V lines, yaw/pitch/gaze, EAR/blink
        self.head_detector.draw_debug(
            canvas, head_result,
            show_gaze=True, show_pose=True, show_liveness=True,
        )

        # Lip contour + MAR label
        self.lip_detector._draw_overlay(canvas, lip_result)

        # Alert / warning banners (left side)
        draw_alerts(
            canvas,
            self._alert_manager.get_active_warnings(),
            self._alert_manager.get_active_alerts(),
        )

        # MIC dot (bottom-right)
        draw_audio_status(canvas, speech_active)

        # Risk score panel (top-right)
        self._draw_risk_overlay(canvas)

        # Partial face banner (bottom)
        if partial_face_triggered:
            self._draw_partial_face_banner(canvas)

        # JPEG-encode and store
        ok, buf = cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 75])
        if ok:
            self.latest_annotated_frame = buf.tobytes()

    # ── Shutdown ──────────────────────────────────────────────────────────────

    def close(self) -> None:
        """
        Stop audio, flush proof, write session report.
        Called by the coordinator when the candidate disconnects.
        """
        self._face_mesh.close()
        self.lip_detector.close()

        if self.audio_monitor:
            self.audio_monitor.stop()

        if self.proof_writer:
            self.proof_writer.flush()

        if self._cfg["SAVE_REPORT"]:
            self._save_report()

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _on_api_alert(self, message: str) -> None:
        elapsed = time.time() - self.session_start
        m, s    = divmod(int(elapsed), 60)
        self.alert_log.append({
            "time"     : f"{m:02d}:{s:02d}",
            "elapsed_s": round(elapsed, 1),
            "message"  : message,
        })

    def _on_warn_notice(self, message: str) -> None:
        elapsed = time.time() - self.session_start
        m, s    = divmod(int(elapsed), 60)
        self.warning_log.append({
            "time"     : f"{m:02d}:{s:02d}",
            "elapsed_s": round(elapsed, 1),
            "message"  : message,
        })

    def _handle_event(self, rev, frame: np.ndarray, now: float) -> None:
        self.alert_engine.handle(rev, self._alert_manager)

        if rev.risk_added > 0 and self.alert_log:
            self.alert_log[-1]["score_added"] = round(rev.risk_added, 2)

        if self.proof_writer is None:
            return

        if rev.terminated:
            if not self._termination_proved:
                self._termination_proved = True
                path = self.proof_writer.save_proof(
                    rev.key, frame, now, is_termination=True,
                )
                if path and self.alert_log:
                    self.alert_log[-1]["proof"] = path
            return

        if rev.risk_added <= 0:
            return

        needs_audio = rev.key in ProofWriter._PROOF_AV
        path = self.proof_writer.save_proof(
            rev.key, frame, now,
            audio_monitor=self.audio_monitor if needs_audio else None,
        )
        if path and self.alert_log:
            self.alert_log[-1]["proof"] = path
            if needs_audio and not self.proof_writer.has_ffmpeg:
                self.alert_log[-1]["proof_audio"] = path.rsplit(".", 1)[0] + ".wav"

    def _save_report(self) -> None:
        end_time = time.time()

        alert_summary: dict[str, int] = {}
        for entry in self.alert_log:
            k = entry["message"].split("(")[0].strip()
            alert_summary[k] = alert_summary.get(k, 0) + 1

        warn_summary: dict[str, int] = {}
        for entry in self.warning_log:
            k = entry["message"]
            warn_summary[k] = warn_summary.get(k, 0) + 1

        report = {
            "session_id"      : self.session_id,
            "session_start"   : datetime.fromtimestamp(self.session_start).strftime("%Y-%m-%d %H:%M:%S"),
            "session_end"     : datetime.fromtimestamp(end_time).strftime("%Y-%m-%d %H:%M:%S"),
            "duration_s"      : round(end_time - self.session_start, 1),
            "total_api_alerts": len(self.alert_log),
            "total_warnings"  : len(self.warning_log),
            "alert_summary"   : alert_summary,
            "warning_summary" : warn_summary,
            "alert_log"       : self.alert_log,
            "warning_log"     : self.warning_log,
            "risk"            : self.risk.get_summary(),
        }

        path = self.session_dir / "report.json"
        with open(path, "w") as f:
            json.dump(report, f, indent=2)
        print(f"[{self.session_id}] Report saved → {path}")
