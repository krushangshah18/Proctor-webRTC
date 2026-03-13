"""
ProctorCoordinator — multi-user inference orchestrator.

Owns the single shared YOLO model and drives the per-tick pipeline:

  Every tick:
  1. Snapshot latest frames from all active ProctorSessions
  2. Single YOLO batch call  → one forward pass for N candidates
  3. Parallel MediaPipe       → ThreadPoolExecutor, GIL released in C++
  4. Per-user state update    → sequential (fast CPU work)

The coordinator runs as a background asyncio task. server.py calls
add_session / remove_session as WebRTC connections come and go.
"""

from __future__ import annotations

import asyncio
import time
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from detectors.object_detector import ObjectDetector, merge_by_class
from core.proctor_session import ProctorSession

logger = logging.getLogger("coordinator")

# Target processing rate (ticks per second).
# Actual rate is bounded by YOLO batch latency — if inference takes longer
# than 1/TICK_RATE the loop simply runs as fast as it can.
TICK_RATE = 15   # hz


class ProctorCoordinator:
    """
    Single instance, shared across all WebRTC sessions.

    Lifecycle (called from server.py):
        coordinator = ProctorCoordinator("finalBestV5.pt", max_sessions=5)
        await coordinator.start()           # begin tick loop

        coordinator.add_session(pc_id, session)    # on new WebRTC connection
        coordinator.remove_session(pc_id)          # on disconnect

        await coordinator.stop()            # on server shutdown
    """

    def __init__(
        self,
        model_path:   str = "finalBestV5.pt",
        max_sessions: int = 5,
        tick_rate:    int = TICK_RATE,
        default_conf: float = 0.50,
        person_conf:  float = 0.30,
        phone_conf:   float = 0.65,
        book_conf:    float = 0.70,
        audio_conf:   float = 0.41,
    ):
        self.detector     = ObjectDetector(
            model_path=model_path,
            default_conf=default_conf,
            person_conf=person_conf,
            phone_conf=phone_conf,
            book_conf=book_conf,
            audio_conf=audio_conf,
        )
        self.max_sessions = max_sessions
        self.tick_rate    = tick_rate

        # pc_id → ProctorSession
        self.sessions: dict[str, ProctorSession] = {}

        # Dedicated thread pool for parallel MediaPipe calls.
        # max_workers = max_sessions so every session can run concurrently.
        self._mp_pool = ThreadPoolExecutor(
            max_workers=max_sessions,
            thread_name_prefix="mediapipe",
        )

        self._running  = False
        self._task: asyncio.Task | None = None

        # Diagnostics — visible via /stats or logs
        self._last_tick_ms: float  = 0.0
        self._tick_count:   int    = 0

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    async def start(self) -> None:
        """Start the background tick loop."""
        self._running = True
        self._task    = asyncio.create_task(self._tick_loop(), name="coordinator")
        logger.info("ProctorCoordinator started (tick_rate=%d hz)", self.tick_rate)

    async def stop(self) -> None:
        """Stop the tick loop and shut down the thread pool."""
        self._running = False
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        self._mp_pool.shutdown(wait=False)
        logger.info("ProctorCoordinator stopped")

    # ── Session management ────────────────────────────────────────────────────

    def add_session(self, pc_id: str, session: ProctorSession) -> None:
        self.sessions[pc_id] = session
        logger.info("Session added: %s  (%d/%d active)",
                    pc_id, len(self.sessions), self.max_sessions)

    def remove_session(self, pc_id: str) -> None:
        session = self.sessions.pop(pc_id, None)
        if session:
            session.close()
            logger.info("Session removed: %s  (%d/%d active)",
                        pc_id, len(self.sessions), self.max_sessions)

    # ── Tick loop ─────────────────────────────────────────────────────────────

    async def _tick_loop(self) -> None:
        loop     = asyncio.get_running_loop()
        interval = 1.0 / self.tick_rate

        while self._running:
            tick_start = time.perf_counter()

            if self.sessions:
                try:
                    await self._tick(loop)
                except Exception:
                    logger.exception("Error in coordinator tick")

            elapsed = time.perf_counter() - tick_start
            self._last_tick_ms = elapsed * 1000
            self._tick_count  += 1

            # Sleep for the remainder of the tick interval (or 0 if overrun)
            sleep = max(0.0, interval - elapsed)
            await asyncio.sleep(sleep)

    async def _tick(self, loop: asyncio.AbstractEventLoop) -> None:
        # ── 1. Snapshot sessions + latest frames ──────────────────────────────
        # Take a stable snapshot so add/remove mid-tick doesn't cause issues.
        snapshot = {
            pc_id: session
            for pc_id, session in list(self.sessions.items())
            if session.latest_frame is not None
        }
        if not snapshot:
            return

        pc_ids   = list(snapshot.keys())
        sessions = [snapshot[k] for k in pc_ids]
        frames   = [s.latest_frame for s in sessions]
        fps_vals = [s.observed_fps  for s in sessions]
        now      = time.time()

        # ── 2. Batch YOLO — one forward pass for all N frames ─────────────────
        # Run in the default executor (thread) so we don't block the event loop.
        batch_detections: list[list[dict]] = await loop.run_in_executor(
            None,
            self.detector.detect_batch,
            frames,
        )

        # ── 3. Parallel MediaPipe — GIL released during C++ compute ──────────
        mp_futures = [
            loop.run_in_executor(self._mp_pool, session.run_mediapipe, frame)
            for session, frame in zip(sessions, frames)
        ]
        mp_results = await asyncio.gather(*mp_futures)

        # ── 4. Per-user state update — sequential (fast CPU work) ─────────────
        for session, raw_dets, mp_result, frame, fps in zip(
            sessions, batch_detections, mp_results, frames, fps_vals
        ):
            # Apply IoU merge (person + earbud overlap) same as original main.py
            detections = (
                merge_by_class(raw_dets, ["person", "earbud"], iou_threshold=0.5)
                if len(raw_dets) > 1
                else raw_dets
            )
            session.update(detections, mp_result, frame, now, fps)

    # ── Diagnostics ───────────────────────────────────────────────────────────

    def diagnostics(self) -> dict:
        """Snapshot of coordinator health — can be added to /stats response."""
        return {
            "active_sessions" : len(self.sessions),
            "max_sessions"    : self.max_sessions,
            "tick_rate_target": self.tick_rate,
            "last_tick_ms"    : round(self._last_tick_ms, 2),
            "total_ticks"     : self._tick_count,
        }
