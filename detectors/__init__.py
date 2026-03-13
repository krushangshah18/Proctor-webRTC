"""
detectors — vision detection components.

    ObjectDetector      — YOLO-based object detection (phone, book, headphone, earbud, person)
    HeadPoseDetector    — MediaPipe head pose + gaze + blink detection
    LipDetector         — MediaPipe lip / MAR speaking / yawn detection
    merge_by_class      — IoU-based duplicate suppression helper
    LipState            — dataclass returned by LipDetector.process()
"""
from .object_detector    import ObjectDetector, merge_by_class
from .head_pose_detector import HeadPoseDetector
from .lip_detector       import LipDetector, LipState

__all__ = [
    "ObjectDetector",
    "merge_by_class",
    "HeadPoseDetector",
    "LipDetector",
    "LipState",
]
