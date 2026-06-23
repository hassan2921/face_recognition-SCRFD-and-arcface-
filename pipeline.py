"""
Hawk Vision — Face Recognition Pipeline
=========================================
Orchestrates the full SCRFD + ArcFace pipeline:

    VideoFrame
        │
        ▼
    SCRFDDetector.detect()         ← face bounding boxes + landmarks
        │
        ▼
    ArcFaceRecogniser.recognise()  ← 512-d embedding → cosine match → identity
        │
        ▼
    FrameResult                    ← structured output for API / Danger Scoring

Usage
-----
    from pipeline import FaceRecognitionPipeline
    pipe = FaceRecognitionPipeline()
    pipe.build_database()
    result = pipe.process_frame(bgr_frame, frame_id=42)
"""

import logging

import numpy as np

import config
from model_loader  import load_face_app
from database      import FaceDatabase
from detector      import SCRFDDetector
from recogniser    import ArcFaceRecogniser
from models        import FrameResult

log = logging.getLogger("HawkVision.Pipeline")


class FaceRecognitionPipeline:
    """
    End-to-end face recognition pipeline for Hawk Vision.

    Parameters
    ----------
    db_path              : path to the pickled embedding database
    registered_faces_dir : root folder of registered face images
    similarity_threshold : cosine similarity cutoff
    det_size             : SCRFD input resolution
    gpu_id               : -1 = CPU, 0 = CUDA GPU
    min_det_score        : discard SCRFD detections below this score
    """

    def __init__(
        self,
        db_path: str              = config.DB_PATH,
        registered_faces_dir: str = config.REGISTERED_FACES_DIR,
        similarity_threshold: float = config.SIMILARITY_THRESHOLD,
        det_size: tuple           = config.DET_SIZE,
        gpu_id: int               = config.GPU_ID,
        min_det_score: float      = 0.5,
    ):
        log.info("Initialising Hawk Vision Face Recognition Pipeline…")

        # 1. Load SCRFD + ArcFace models
        self._face_app = load_face_app(
            model_pack=config.MODEL_PACK,
            det_size=det_size,
            gpu_id=gpu_id,
        )

        # 2. Embedding database
        self.db = FaceDatabase(db_path=db_path, threshold=similarity_threshold)
        self.db.load()

        # 3. Detector (SCRFD)
        self.detector = SCRFDDetector(self._face_app, min_det_score=min_det_score)

        # 4. Recogniser (ArcFace)
        self.recogniser = ArcFaceRecogniser(self.db)

        self._registered_faces_dir = registered_faces_dir
        log.info("Pipeline ready.")

    # ------------------------------------------------------------------
    # Database management (convenience pass-throughs)
    # ------------------------------------------------------------------

    def build_database(self, force: bool = False):
        """
        Scan registered_faces_dir and build the embedding database.
        Call once after adding / updating face images.
        """
        self.db.build(self._face_app, self._registered_faces_dir, force=force)

    def register_person(self, name: str, image_or_path):
        """
        Register a single person at runtime.

        Parameters
        ----------
        name           : identity label
        image_or_path  : file path string or BGR numpy array
        """
        import cv2 as _cv2
        if isinstance(image_or_path, str):
            img = _cv2.imread(image_or_path)
            if img is None:
                raise ValueError(f"Cannot read image: {image_or_path}")
        else:
            img = image_or_path

        faces = self._face_app.get(img)
        if not faces:
            raise ValueError(f"No face detected in the provided image for '{name}'.")

        best = max(faces, key=lambda f: f.det_score)
        self.db.add_person(name, best.normed_embedding)
        log.info("Registered '%s' at runtime.", name)

    # ------------------------------------------------------------------
    # Core processing
    # ------------------------------------------------------------------

    def process_frame(self, frame: np.ndarray, frame_id: int = 0) -> FrameResult:
        """
        Run SCRFD detection + ArcFace recognition on one BGR frame.

        Parameters
        ----------
        frame    : BGR numpy array (e.g. from cv2.VideoCapture.read())
        frame_id : sequential index for logging and API output

        Returns
        -------
        FrameResult — structured result ready for Danger Scoring Engine / API
        """
        detected_faces = self.detector.detect(frame)
        face_results   = self.recogniser.recognise_many(detected_faces)

        result = FrameResult(frame_id=frame_id, faces=face_results)

        if face_results:
            known   = [f.identity for f in face_results if f.is_known]
            unknown = sum(1 for f in face_results if not f.is_known)
            log.info(
                "[Frame %d] %d face(s) — known: %s | unknown: %d",
                frame_id, len(face_results), known or "none", unknown,
            )

        return result
