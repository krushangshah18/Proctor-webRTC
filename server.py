import asyncio
import os
import wave
import time
import collections
import logging
from contextlib import asynccontextmanager
from pathlib import Path

# Ensure the working directory is the project root so relative paths
# ("finalBestV5.pt", "client.html", etc.) resolve correctly.
os.chdir(os.path.dirname(os.path.abspath(__file__)))

import cv2
import numpy as np
import av
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import FileResponse, JSONResponse, Response
from aiortc import RTCPeerConnection, RTCSessionDescription, MediaStreamTrack

# ── Model integration flag ─────────────────────────────────────────────────────
# Set to True once the detector/core components have been moved into this project.
# When False: WebRTC + recording works, inference pipeline is skipped.
MODEL_ENABLED = True

if MODEL_ENABLED:
    from core.proctor_coordinator import ProctorCoordinator
    from core.proctor_session import ProctorSession

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("server")

# ── Coordinator — created inside lifespan ─────────────────────────────────────
coordinator:     "ProctorCoordinator | None" = None
_session_config: dict                        = {}    # populated in lifespan


def _build_config() -> dict:
    """Build a full config dict from config.py (same pattern as local_runner.py)."""
    import config as _cfg_module
    return {k: getattr(_cfg_module, k) for k in dir(_cfg_module) if k.isupper()}


@asynccontextmanager
async def lifespan(app: FastAPI):
    global coordinator, _session_config
    if MODEL_ENABLED:
        _session_config = _build_config()
        coordinator = ProctorCoordinator(
            model_path   = _session_config["YOLO_MODEL_PATH"],
            max_sessions = 5,
            default_conf = _session_config.get("YOLO_DEFAULT_CONF", 0.50),
            person_conf  = _session_config.get("YOLO_PERSON_CONF",  0.30),
            phone_conf   = _session_config.get("YOLO_PHONE_CONF",   0.65),
            book_conf    = _session_config.get("YOLO_BOOK_CONF",    0.70),
            audio_conf   = _session_config.get("YOLO_AUDIO_CONF",   0.41),
        )
        await coordinator.start()
        logger.info("ProctorCoordinator started")
    else:
        logger.info("MODEL_ENABLED=False — running in transport-only mode")
    yield
    if coordinator is not None:
        await coordinator.stop()


# ── App + globals ──────────────────────────────────────────────────────────────
app = FastAPI(lifespan=lifespan)
pcs: set = set()

MAX_CONNECTIONS = 5

RECORDINGS_DIR = Path("recordings")
RECORDINGS_DIR.mkdir(exist_ok=True)

stream_stats: dict[str, dict] = {}
snapshots:    dict[str, bytes] = {}
fps_log:      list[dict]       = []   # global analysis log, persists across sessions

_device_counter = 0


# ── Tracks ────────────────────────────────────────────────────────────────────

class VideoAnalyzerTrack(MediaStreamTrack):
    kind = "video"

    def __init__(
        self,
        track,
        pc_id:    str,
        stats:    dict,
        label:    str,
        mp4_path: Path,
        session:  "ProctorSession | None" = None,
    ):
        super().__init__()
        self.track    = track
        self.pc_id    = pc_id
        self.stats    = stats
        self.label    = label
        self.session  = session       # None until MODEL_ENABLED
        self._mp4_path = mp4_path

        self._frame_times: collections.deque = collections.deque(maxlen=60)
        self._last_log    = time.time()
        self._last_sample = time.time()
        self._frame_count = 0
        self._writer: cv2.VideoWriter | None = None

    async def recv(self):
        frame = await self.track.recv()
        now   = time.time()
        self._frame_times.append(now)
        self._frame_count += 1

        # ── FPS / jitter stats ────────────────────────────────────────────────
        fps = 0.0
        if len(self._frame_times) >= 2:
            span = self._frame_times[-1] - self._frame_times[0]
            fps  = (len(self._frame_times) - 1) / span if span > 0 else 0.0
            intervals = [
                (self._frame_times[i] - self._frame_times[i - 1]) * 1000
                for i in range(1, len(self._frame_times))
            ]
            mean_iv = sum(intervals) / len(intervals)
            jitter  = (sum((x - mean_iv) ** 2 for x in intervals) / len(intervals)) ** 0.5
            self.stats.update({
                "fps"             : round(fps, 2),
                "jitter_ms"       : round(jitter, 2),
                "mean_interval_ms": round(mean_iv, 2),
                "total_frames"    : self.stats.get("total_frames", 0) + 1,
                "resolution"      : f"{frame.width}x{frame.height}",
            })
        else:
            self.stats["total_frames"] = self.stats.get("total_frames", 0) + 1

        # ── Decode to BGR numpy ───────────────────────────────────────────────
        img = frame.to_ndarray(format="bgr24")
        h, w = img.shape[:2]

        # ── Recording ─────────────────────────────────────────────────────────
        if self._writer is None:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self._writer = cv2.VideoWriter(str(self._mp4_path), fourcc, 30.0, (w, h))
        if self._writer.isOpened():
            self._writer.write(img)

        # ── Monitor snapshot ─────────────────────────────────────────────────────
        # Prefer the debug-annotated JPEG produced by ProctorSession after each
        # coordinator tick. Fall back to encoding the raw frame when no session
        # is attached (MODEL_ENABLED=False) or the session has not yet ticked.
        if self.session is not None and self.session.latest_annotated_frame is not None:
            snapshots[self.pc_id] = self.session.latest_annotated_frame
        elif self._frame_count % 30 == 0:
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 70])
            if ok:
                snapshots[self.pc_id] = buf.tobytes()

        # ── Analysis FPS log (every 2s) ───────────────────────────────────────
        if fps > 0 and now - self._last_sample >= 2.0:
            self._last_sample = now
            fps_log.append({
                "t"          : round(now, 3),
                "fps"        : round(fps, 2),
                "concurrent" : len(pcs),
                "label"      : self.label,
            })

        # ── Feed ProctorSession (when model is enabled) ───────────────────────
        # The coordinator's tick loop reads session.latest_frame each cycle.
        # session.observed_fps feeds the fps-aware ObjectTemporalTracker.
        if self.session is not None:
            self.session.latest_frame  = img
            self.session.observed_fps  = fps if fps > 0 else self.session.observed_fps

        if now - self._last_log >= 5.0:
            self._last_log = now
            logger.info(
                "[%s] fps=%6.2f  jitter=%6s ms  res=%s  concurrent=%d",
                self.label, fps,
                self.stats.get("jitter_ms", "?"),
                self.stats.get("resolution", "?"),
                len(pcs),
            )

        return frame

    def stop_recording(self):
        if self._writer is not None:
            self._writer.release()
            self._writer = None
            logger.info("[%s] Video saved → %s", self.label, self._mp4_path)


class AudioAnalyzerTrack(MediaStreamTrack):
    kind = "audio"

    def __init__(
        self,
        track,
        stats:    dict,
        wav_path: Path,
        session:  "ProctorSession | None" = None,
    ):
        super().__init__()
        self.track    = track
        self.stats    = stats
        self.session  = session
        self._wav_path = wav_path

        self._packet_times: collections.deque = collections.deque(maxlen=100)
        self._wav_file: wave.Wave_write | None = None
        self._resampler = av.AudioResampler(format='s16', layout='mono', rate=16000)

    async def recv(self):
        frame = await self.track.recv()
        now   = time.time()
        self._packet_times.append(now)

        # ── Packet rate stats ─────────────────────────────────────────────────
        if len(self._packet_times) >= 2:
            span = self._packet_times[-1] - self._packet_times[0]
            rate = (len(self._packet_times) - 1) / span if span > 0 else 0.0
            self.stats.update({
                "audio_packet_rate"  : round(rate, 2),
                "audio_total_packets": self.stats.get("audio_total_packets", 0) + 1,
                "audio_sample_rate"  : frame.sample_rate,
                "audio_channels"     : len(frame.layout.channels),
            })
        else:
            self.stats["audio_total_packets"] = self.stats.get("audio_total_packets", 0) + 1

        # ── Resample and Decode PCM ───────────────────────────────────────────
        # WebRTC audio is often 48kHz. Silero-VAD explicitly requires 16000Hz or 8000Hz.
        # We use PyAV's AudioResampler to convert it to 16kHz mono PCM (16-bit).
        resampled_frames = self._resampler.resample(frame)
        
        for r_frame in resampled_frames:
            pcm      = r_frame.to_ndarray()
            channels = len(r_frame.layout.channels)
            sr       = r_frame.sample_rate

            # ── Recording (WAV) ───────────────────────────────────────────────────
            if self._wav_file is None and sr:
                self._wav_file = wave.open(str(self._wav_path), "wb")
                self._wav_file.setnchannels(channels)
                self._wav_file.setsampwidth(2)
                self._wav_file.setframerate(sr)

            if self._wav_file is not None:
                # The resampler already gives us 's16' (np.int16) since we asked for format='s16'
                pcm_int16 = pcm.astype(np.int16)
                self._wav_file.writeframes(pcm_int16.T.flatten().tobytes())

            # ── Feed ProctorSession AudioMonitor ring buffer ───────────────────────
            if self.session is not None:
                raw_bytes = pcm_int16.T.flatten().tobytes()
                self.session.push_audio_chunk(raw_bytes, now)

        return frame

    def stop_recording(self):
        if self._wav_file is not None:
            self._wav_file.close()
            self._wav_file = None
            logger.info("Audio saved → %s", self._wav_path)


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/")
async def index():
    return FileResponse("client.html")

@app.get("/client.js")
async def client_js():
    return FileResponse("client.js")

@app.get("/monitor")
async def monitor():
    return FileResponse("monitor.html")

@app.get("/analysis/view")
async def analysis_view():
    return FileResponse("analysis.html")

@app.get("/stats")
async def get_stats():
    safe = {
        pc_id: {k: v for k, v in s.items() if k != "_snapshot"}
        for pc_id, s in stream_stats.items()
    }
    return JSONResponse(safe)

@app.get("/snapshot/{pc_id}")
async def get_snapshot(pc_id: str):
    data = snapshots.get(pc_id)
    if not data:
        raise HTTPException(status_code=404, detail="No snapshot yet")
    return Response(content=data, media_type="image/jpeg")

@app.get("/capacity")
async def capacity():
    active = len(pcs)
    return JSONResponse({
        "active"   : active,
        "max"      : MAX_CONNECTIONS,
        "available": active < MAX_CONNECTIONS,
    })

@app.get("/analysis")
async def analysis():
    buckets: dict[int, list[float]] = {}
    for entry in fps_log:
        buckets.setdefault(entry["concurrent"], []).append(entry["fps"])

    by_concurrent = {
        c: {
            "avg_fps": round(sum(v) / len(v), 2),
            "min_fps": round(min(v), 2),
            "max_fps": round(max(v), 2),
            "samples": len(v),
        }
        for c, v in sorted(buckets.items())
    }
    return JSONResponse({"raw_log": fps_log, "by_concurrent": by_concurrent})

@app.post("/analysis/clear")
async def analysis_clear():
    fps_log.clear()
    return JSONResponse({"cleared": True})

@app.get("/recordings")
async def list_recordings():
    files = sorted(RECORDINGS_DIR.iterdir(), key=lambda f: f.stat().st_mtime, reverse=True)
    return JSONResponse([f.name for f in files if f.suffix in (".mp4", ".wav")])

@app.get("/coordinator/stats")
async def coordinator_stats():
    if coordinator is None:
        return JSONResponse({"enabled": False})
    return JSONResponse({"enabled": True, **coordinator.diagnostics()})

@app.get("/alerts/{pc_id}")
async def get_alerts(pc_id: str):
    if coordinator is None or pc_id not in coordinator.sessions:
        return JSONResponse({"warnings": [], "alerts": []})
    session = coordinator.sessions[pc_id]
    return JSONResponse({
        "warnings": session._alert_manager.get_active_warnings(),
        "alerts":   session._alert_manager.get_active_alerts(),
    })


# ── WebRTC offer ──────────────────────────────────────────────────────────────

@app.post("/offer")
async def offer(request: Request):
    if len(pcs) >= MAX_CONNECTIONS:
        return JSONResponse(
            {"error": f"Server is at capacity ({MAX_CONNECTIONS} active sessions). Try again later."},
            status_code=503,
        )

    global _device_counter
    _device_counter += 1
    device_label = f"Candidate_{_device_counter}"

    params    = await request.json()
    offer_sdp = RTCSessionDescription(sdp=params["sdp"], type=params["type"])

    pc    = RTCPeerConnection()
    pc_id = str(id(pc))
    pcs.add(pc)
    stream_stats[pc_id] = {"label": device_label, "connection_state": "new"}

    ts       = time.strftime("%Y%m%d_%H%M%S")
    file_prefix = f"{ts}_{device_label}"
    mp4_path = RECORDINGS_DIR / f"{file_prefix}.mp4"
    wav_path = RECORDINGS_DIR / f"{file_prefix}.wav"

    # ── Create ProctorSession (when model is enabled) ─────────────────────────
    session: "ProctorSession | None" = None
    if MODEL_ENABLED and coordinator is not None:
        reports_dir = Path("reports") / file_prefix
        session = ProctorSession(
            session_id  = device_label,
            session_dir = reports_dir,
            config      = _session_config,
        )
        coordinator.add_session(pc_id, session)
        logger.info("[%s] ProctorSession created", device_label)

    video_track: VideoAnalyzerTrack | None = None
    audio_track: AudioAnalyzerTrack | None = None

    logger.info("[%s] New connection — %d/%d slots used", device_label, len(pcs), MAX_CONNECTIONS)

    @pc.on("track")
    async def on_track(track):
        nonlocal video_track, audio_track
        logger.info("[%s] Track received: %s", device_label, track.kind)

        if track.kind == "video":
            video_track = VideoAnalyzerTrack(
                track, pc_id, stream_stats[pc_id], device_label, mp4_path,
                session=session,
            )
            async def _video_loop():
                while True:
                    try:
                        await video_track.recv()
                    except Exception:
                        break
            asyncio.ensure_future(_video_loop())

        elif track.kind == "audio":
            audio_track = AudioAnalyzerTrack(
                track, stream_stats[pc_id], wav_path,
                session=session,
            )
            async def _audio_loop():
                while True:
                    try:
                        await audio_track.recv()
                    except Exception:
                        break
            asyncio.ensure_future(_audio_loop())

    @pc.on("connectionstatechange")
    async def on_connectionstatechange():
        state = pc.connectionState
        logger.info("[%s] Connection state: %s", device_label, state)
        if pc_id in stream_stats:
            stream_stats[pc_id]["connection_state"] = state

        if state in ("failed", "closed", "disconnected"):
            # Stop recordings
            if video_track:
                video_track.stop_recording()
            if audio_track:
                audio_track.stop_recording()

            # Coordinator handles session.close() (report + proof flush)
            if MODEL_ENABLED and coordinator is not None:
                coordinator.remove_session(pc_id)

            stream_stats.pop(pc_id, None)
            snapshots.pop(pc_id, None)
            pcs.discard(pc)
            logger.info("[%s] Session ended — %d/%d slots used",
                        device_label, len(pcs), MAX_CONNECTIONS)

    await pc.setRemoteDescription(offer_sdp)
    answer = await pc.createAnswer()
    await pc.setLocalDescription(answer)

    return JSONResponse({
        "sdp"          : pc.localDescription.sdp,
        "type"         : pc.localDescription.type,
        "device_id"    : pc_id,
        "device_label" : device_label,
    })
