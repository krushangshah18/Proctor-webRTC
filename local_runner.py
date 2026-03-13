import asyncio
import logging
import os
import time
from pathlib import Path

import cv2
import numpy as np

# Ensure the working directory is the project root so relative paths (e.g.
# "finalBestV5.pt") resolve correctly regardless of where the script is invoked from.
os.chdir(os.path.dirname(os.path.abspath(__file__)))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

import config
from core.proctor_coordinator import ProctorCoordinator
from core.proctor_session import ProctorSession

def get_config() -> dict:
    """Build a config dict from the config.py module variables."""
    return {k: getattr(config, k) for k in dir(config) if k.isupper()}

async def main():
    cfg = get_config()
    
    # We need to add internal defaults not in config.py
    cfg.setdefault("YOLO_MODEL_PATH", "finalBestV5.pt")
    cfg.setdefault("DEVICE", "cpu")

    
    # Force debug flags on for local viewing
    cfg["DEBUG"] = True
    cfg["DEBUG_BBOX"] = True
    cfg["DEBUG_MEDIAPIPE"] = True
    cfg["DEBUG_AUDIO"] = True

    logger.info("Starting ProctorCoordinator...")
    coordinator = ProctorCoordinator(
        model_path=cfg["YOLO_MODEL_PATH"],
        default_conf=cfg.get("YOLO_DEFAULT_CONF", 0.50),
        person_conf=cfg.get("YOLO_PERSON_CONF", 0.30),
        phone_conf=cfg.get("YOLO_PHONE_CONF", 0.65),
        book_conf=cfg.get("YOLO_BOOK_CONF", 0.70),
        audio_conf=cfg.get("YOLO_AUDIO_CONF", 0.41),
    )
    await coordinator.start()

    session_id = "Candidate_1"
    logger.info("Creating local ProctorSession (ID: %s)...", session_id)
    
    ts = time.strftime("%Y%m%d_%H%M%S")
    file_prefix = f"{ts}_{session_id}"
    
    session_dir = Path("records") / file_prefix
    
    # Initialize session with use_webrtc_audio=False so it handles its own pyaudio mic
    session = ProctorSession(
        session_id=session_id, 
        session_dir=session_dir, 
        config=cfg, 
        use_webrtc_audio=False
    )
    coordinator.add_session(session_id, session)

    logger.info("Opening local webcam...")
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        logger.error("Could not open webcam.")
        await coordinator.stop()
        return

    # Warmup
    for _ in range(5):
        cap.read()
        time.sleep(0.1)

    logger.info("Local AI Proctor Pipeline Started. Press 'q' to quit in the video window.")

    last_frame_time = time.time()
    cv2.namedWindow("Local AI Proctor", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Local AI Proctor", 800, 600)

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                logger.error("Failed to grab frame. Exiting.")
                break

            now = time.time()
            fps = 1.0 / (now - last_frame_time) if now > last_frame_time else 15.0
            last_frame_time = now

            # 1. Provide frame to session
            # (In WebRTC, this is done by VideoAnalyzerTrack.recv())
            session.latest_frame = frame
            session.observed_fps = fps
            
            # small sleep to allow async logic to tick
            await asyncio.sleep(0)

            # 2. Render debug frame
            # (In WebRTC, this is served by /snapshot/{pc_id})
            annotated_bytes = session.latest_annotated_frame
            
            if annotated_bytes is not None:
                img_np = np.frombuffer(annotated_bytes, dtype=np.uint8)
                annotated_img = cv2.imdecode(img_np, cv2.IMREAD_COLOR)
                
                if annotated_img is not None:
                    # Risk score text gets cut off sometimes, pad slightly
                    cv2.imshow("Local AI Proctor", annotated_img)
            else:
                # Fallback if coordinator hasn't ticked yet
                cv2.imshow("Local AI Proctor", frame)

            # 3. Handle keypresses
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break

    except KeyboardInterrupt:
        logger.info("Interrupted by user.")
    except Exception as e:
        logger.error("Error in main loop: %s", e, exc_info=True)
    finally:
        logger.info("Shutting down pipeline...")
        # Clean up in correct order: session removal saves the report/recordings
        coordinator.remove_session(session_id)
        await coordinator.stop()
        cap.release()
        cv2.destroyAllWindows()
        logger.info("Done. Check recordings in records/ folder.")


if __name__ == "__main__":
    asyncio.run(main())
