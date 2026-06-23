"""
Hawk Vision — SCRFD Face Detector
===================================
Thin wrapper around InsightFace's SCRFD model.

SCRFD (Sample and Computation Redistribution Face Detector)
- Extremely fast and accurate, designed for surveillance / edge use
- Detects face bounding boxes + 5-point landmarks in one pass
- Model used: SCRFD-10GF (via buffalo_l pack) or SCRFD-500M (buffalo_s)

This module is kept separate so you can swap the detector independently
of the recogniser if needed.
"""

import logging

import cv2
import numpy as np

import config

log = logging.getLogger("HawkVision.Detector")


class SCRFDDetector:
    """
    SCRFD face detector loaded through the InsightFace FaceAnalysis app.

    The FaceAnalysis object is shared with the ArcFace recogniser to avoid
    loading two separate ONNX sessions.  This class exposes a clean
    detect() interface for the rest of the pipeline.

    Parameters
    ----------
    face_app : insightface.app.FaceAnalysis
        Already-prepared InsightFace app instance (created by ModelLoader).
    min_det_score : float
        Discard detections below this confidence.  Default 0.5.
    """

    def __init__(self, face_app, min_det_score: float = 0.5):
        self._app = face_app
        self.min_det_score = min_det_score
        log.info("SCRFDDetector ready (min_det_score=%.2f).", min_det_score)

    def detect(self, frame: np.ndarray) -> list:
        """
        Detect all faces in a BGR frame.

        Parameters
        ----------
        frame : np.ndarray
            BGR image (from cv2.VideoCapture or any source).

        Returns
        -------
        list of insightface Face objects, each with:
            .bbox          — np.ndarray [x1, y1, x2, y2]
            .kps           — np.ndarray  5 × (x, y) landmarks
            .det_score     — float confidence
            .normed_embedding — 512-d ArcFace vector (populated by FaceAnalysis)
        """
        faces = self._app.get(frame)
        # Filter by detection confidence
        filtered = [f for f in faces if f.det_score >= self.min_det_score]
        log.debug("SCRFD: %d face(s) detected (%d after filtering).",
                  len(faces), len(filtered))
        return filtered

    def draw_detections(self, frame: np.ndarray, faces: list) -> np.ndarray:
        """
        Draw raw SCRFD bounding boxes and landmarks (no identity labels).
        Useful for debugging the detector in isolation.
        """
        out = frame.copy()
        for face in faces:
            x1, y1, x2, y2 = face.bbox.astype(int)
            cv2.rectangle(out, (x1, y1), (x2, y2), (255, 165, 0), 2)
            cv2.putText(
                out,
                f"{face.det_score:.2f}",
                (x1, max(y1 - 6, 10)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 165, 0), 2, cv2.LINE_AA,
            )
            for (lx, ly) in face.kps.astype(int):
                cv2.circle(out, (lx, ly), 3, (0, 215, 255), -1)
        return out
