"""
Hawk Vision — Data Models
==========================
Shared dataclasses used across the face recognition pipeline.
"""

from dataclasses import dataclass, field


@dataclass
class FaceResult:
    """
    Represents one detected face and its recognition outcome.

    Attributes
    ----------
    bbox        : [x1, y1, x2, y2] bounding box in pixel coords
    landmarks   : list of 5 (x, y) keypoints (eyes, nose, mouth corners)
    det_score   : SCRFD detection confidence in [0, 1]
    identity    : recognised person name, or "Unknown"
    similarity  : cosine similarity to best database match in [0, 1]
    is_known    : True when similarity >= configured threshold
    """
    bbox:       list
    landmarks:  list
    det_score:  float
    identity:   str
    similarity: float
    is_known:   bool


@dataclass
class FrameResult:
    """
    Aggregated results for a single video frame.

    Attributes
    ----------
    frame_id : sequential frame index
    faces    : list of FaceResult objects detected in this frame
    """
    frame_id: int
    faces: list[FaceResult] = field(default_factory=list)

    @property
    def has_unknown(self) -> bool:
        """True if at least one unrecognised face is present."""
        return any(not f.is_known for f in self.faces)

    @property
    def known_names(self) -> list[str]:
        """Names of all recognised individuals in this frame."""
        return [f.identity for f in self.faces if f.is_known]

    @property
    def unknown_count(self) -> int:
        """Number of unrecognised faces in this frame."""
        return sum(1 for f in self.faces if not f.is_known)

    def to_dict(self) -> dict:
        """
        Convert to a JSON-serialisable dict for the RESTful Alert API.

        Example
        -------
        {
            "frame_id": 42,
            "face_count": 2,
            "has_unknown": true,
            "unknown_count": 1,
            "known_names": ["Ali_Fayyaz"],
            "faces": [ { "identity": ..., "bbox": ..., ... }, ... ]
        }
        """
        return {
            "frame_id":     self.frame_id,
            "face_count":   len(self.faces),
            "has_unknown":  self.has_unknown,
            "unknown_count": self.unknown_count,
            "known_names":  self.known_names,
            "faces": [
                {
                    "identity":   f.identity,
                    "is_known":   f.is_known,
                    "similarity": f.similarity,
                    "det_score":  f.det_score,
                    "bbox":       f.bbox,
                    "landmarks":  f.landmarks,
                }
                for f in self.faces
            ],
        }
