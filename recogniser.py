"""
Hawk Vision — ArcFace Recogniser
==================================
Thin wrapper around InsightFace's ArcFace model.

ArcFace (Additive Angular Margin Loss)
- State-of-the-art face recognition backbone
- Produces 512-d L2-normalised embeddings
- Model used: ArcFace-R100 (via buffalo_l) or ArcFace-R34 (buffalo_s)

Alignment is handled internally by InsightFace using the 5-point
landmarks produced by SCRFD, so no manual crop/warp is needed here.
"""

import logging

import numpy as np

from database import FaceDatabase
from models import FaceResult

log = logging.getLogger("HawkVision.Recogniser")


class ArcFaceRecogniser:
    """
    Wraps ArcFace embedding + database lookup into one clean interface.

    Parameters
    ----------
    database : FaceDatabase
        Loaded (or built) embedding database.
    """

    def __init__(self, database: FaceDatabase):
        self._db = database
        log.info("ArcFaceRecogniser ready — %r", self._db)

    def recognise(self, face) -> FaceResult:
        """
        Identify a single InsightFace Face object.

        Parameters
        ----------
        face : insightface Face
            Must have .normed_embedding, .bbox, .kps, .det_score populated
            (all filled by FaceAnalysis.get()).

        Returns
        -------
        FaceResult
        """
        embedding = face.normed_embedding          # 512-d unit-norm vector
        identity, similarity = self._db.identify(embedding)

        result = FaceResult(
            bbox       = face.bbox.astype(int).tolist(),
            landmarks  = face.kps.astype(int).tolist(),
            det_score  = round(float(face.det_score), 4),
            identity   = identity,
            similarity = round(similarity, 4),
            is_known   = (identity != "Unknown"),
        )

        log.debug(
            "ArcFace: %s  sim=%.3f  det=%.3f",
            identity, similarity, face.det_score,
        )
        return result

    def recognise_many(self, faces: list) -> list[FaceResult]:
        """
        Identify a list of InsightFace Face objects.

        Parameters
        ----------
        faces : list
            Output of SCRFDDetector.detect() — already filtered by det_score.

        Returns
        -------
        list of FaceResult
        """
        return [self.recognise(f) for f in faces]
