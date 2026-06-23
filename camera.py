"""
Hawk Vision — Camera Stream Runner
=====================================
Opens a camera (or RTSP stream) and runs the face recognition pipeline
continuously, feeding results to the Danger Scoring Engine via callback.

Can also emit results as JSON to stdout for the Dashboard RESTful API.
"""

import json
import logging
import time

import cv2

import config
from pipeline   import FaceRecognitionPipeline
from visualiser import Visualiser
from models     import FrameResult

log = logging.getLogger("HawkVision.Camera")


class CameraRunner:
    """
    Manages a live camera loop for Hawk Vision face recognition.

    Parameters
    ----------
    pipeline       : FaceRecognitionPipeline
    camera_id      : cv2.VideoCapture source (int index or RTSP URL)
    frame_skip     : process every N-th frame (1 = every frame)
    show_window    : display an annotated preview window
    result_callback: optional callable(FrameResult) — hook for Danger Scoring
    emit_json      : print JSON results to stdout (for API integration)
    """

    def __init__(
        self,
        pipeline: FaceRecognitionPipeline,
        camera_id               = config.CAMERA_ID,
        frame_skip: int         = config.FRAME_SKIP,
        show_window: bool       = config.SHOW_WINDOW,
        result_callback         = None,
        emit_json: bool         = False,
    ):
        self.pipeline        = pipeline
        self.camera_id       = camera_id
        self.frame_skip      = max(1, frame_skip)
        self.show_window     = show_window
        self.result_callback = result_callback
        self.emit_json       = emit_json
        self.visualiser      = Visualiser()

    def run(self):
        """
        Start the camera loop.  Press 'q' to quit (if show_window is True).
        """
        cap = cv2.VideoCapture(self.camera_id)
        if not cap.isOpened():
            raise RuntimeError(
                f"Cannot open camera / stream: {self.camera_id}"
            )

        log.info(
            "Camera stream started (source=%s, frame_skip=%d).",
            self.camera_id, self.frame_skip,
        )

        frame_id  = 0
        read_count = 0
        fps_start  = time.time()

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    log.warning("Frame read failed — retrying…")
                    time.sleep(0.05)
                    continue

                read_count += 1

                # Skip frames to reduce CPU load
                if read_count % self.frame_skip != 0:
                    continue

                # ---- recognition ----
                result: FrameResult = self.pipeline.process_frame(frame, frame_id)
                frame_id += 1

                # ---- downstream hooks ----
                if self.result_callback:
                    self.result_callback(result)

                if self.emit_json and result.faces:
                    print(json.dumps(result.to_dict()), flush=True)

                # ---- display ----
                if self.show_window:
                    annotated = self.visualiser.draw(frame, result)
                    # FPS counter
                    elapsed = time.time() - fps_start
                    fps = frame_id / elapsed if elapsed > 0 else 0
                    cv2.putText(
                        annotated,
                        f"FPS: {fps:.1f}",
                        (annotated.shape[1] - 110, 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (255, 255, 255), 1, cv2.LINE_AA,
                    )
                    cv2.imshow("Hawk Vision — Face Recognition", annotated)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        log.info("User pressed 'q' — stopping.")
                        break

        except KeyboardInterrupt:
            log.info("Interrupted by user.")
        finally:
            cap.release()
            if self.show_window:
                cv2.destroyAllWindows()
            log.info(
                "Stream closed. Processed %d frames in %.1fs.",
                frame_id, time.time() - fps_start,
            )
