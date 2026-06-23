"""
Hawk Vision — Visualiser
=========================
Draws bounding boxes, identity labels, landmarks, and a HUD overlay
on video frames.  Used for the live monitoring dashboard preview and
for saving annotated debug frames.

Colour scheme
-------------
Known person   → green  (0, 200, 0)
Unknown person → red    (0, 0, 220)
Landmarks      → cyan   (255, 200, 0)
HUD text       → white  (255, 255, 255)
"""

import cv2
import numpy as np

from models import FrameResult


# ---------------------------------------------------------------------------
# Colours (BGR)
# ---------------------------------------------------------------------------
COLOR_KNOWN    = (0, 200, 0)
COLOR_UNKNOWN  = (0, 0, 220)
COLOR_LANDMARK = (255, 200, 0)
COLOR_HUD      = (255, 255, 255)
COLOR_BG_HUD   = (30, 30, 30)


class Visualiser:
    """
    Draws FrameResult annotations onto BGR frames.

    Parameters
    ----------
    font_scale : float
        OpenCV font scale for identity labels.
    thickness : int
        Line thickness for bounding boxes.
    show_landmarks : bool
        Whether to draw the 5 ArcFace alignment landmarks.
    show_hud : bool
        Whether to draw the top-left heads-up display (frame count, tallies).
    """

    def __init__(
        self,
        font_scale: float = 0.65,
        thickness: int    = 2,
        show_landmarks: bool = True,
        show_hud: bool       = True,
    ):
        self.font_scale     = font_scale
        self.thickness      = thickness
        self.show_landmarks = show_landmarks
        self.show_hud       = show_hud
        self._font          = cv2.FONT_HERSHEY_SIMPLEX

    def draw(self, frame: np.ndarray, result: FrameResult) -> np.ndarray:
        """
        Return an annotated copy of frame (original is NOT modified).

        Parameters
        ----------
        frame  : np.ndarray   BGR image
        result : FrameResult  output of the recognition pipeline

        Returns
        -------
        np.ndarray — annotated BGR image
        """
        out = frame.copy()

        for face in result.faces:
            color = COLOR_KNOWN if face.is_known else COLOR_UNKNOWN
            x1, y1, x2, y2 = face.bbox

            # Bounding box
            cv2.rectangle(out, (x1, y1), (x2, y2), color, self.thickness)

            # Identity label + similarity score
            label = (
                f"{face.identity}  {face.similarity:.2f}"
                if face.is_known
                else f"Unknown  {face.similarity:.2f}"
            )
            label_y = max(y1 - 8, 14)
            cv2.putText(
                out, label, (x1, label_y),
                self._font, self.font_scale, color,
                self.thickness, cv2.LINE_AA,
            )

            # Detection score (small, bottom-right of box)
            det_label = f"det:{face.det_score:.2f}"
            cv2.putText(
                out, det_label, (x1, y2 + 16),
                self._font, 0.45, color, 1, cv2.LINE_AA,
            )

            # 5-point landmarks
            if self.show_landmarks:
                for (lx, ly) in face.landmarks:
                    cv2.circle(out, (lx, ly), 3, COLOR_LANDMARK, -1)

        # HUD overlay
        if self.show_hud:
            out = self._draw_hud(out, result)

        return out

    def _draw_hud(self, frame: np.ndarray, result: FrameResult) -> np.ndarray:
        """Top-left HUD: frame id, face count, known/unknown tally."""
        lines = [
            f"Frame  : {result.frame_id}",
            f"Faces  : {len(result.faces)}",
            f"Known  : {len(result.known_names)}",
            f"Unknown: {result.unknown_count}",
        ]
        x, y0, dy = 10, 20, 22
        pad = 6
        h_box = dy * len(lines) + pad * 2
        w_box = 200

        # Semi-transparent dark background
        overlay = frame.copy()
        cv2.rectangle(overlay, (x - pad, y0 - 16), (x + w_box, y0 + h_box),
                      COLOR_BG_HUD, -1)
        cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

        for i, line in enumerate(lines):
            cv2.putText(
                frame, line, (x, y0 + i * dy),
                self._font, 0.5, COLOR_HUD, 1, cv2.LINE_AA,
            )
        return frame
