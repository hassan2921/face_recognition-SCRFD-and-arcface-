"""
Hawk Vision — Model Loader
===========================
Loads the InsightFace FaceAnalysis pipeline (SCRFD + ArcFace) once
and provides it to both the detector and recogniser.

Keeping model loading in one place ensures:
- ONNX sessions are created only once (expensive)
- GPU/CPU provider config is centralised
- Easy to swap model packs (buffalo_l ↔ buffalo_s)
"""

import logging

from insightface.app import FaceAnalysis

import config

log = logging.getLogger("HawkVision.ModelLoader")


def load_face_app(
    model_pack: str = config.MODEL_PACK,
    det_size: tuple  = config.DET_SIZE,
    gpu_id: int      = config.GPU_ID,
) -> FaceAnalysis:
    """
    Initialise and return a prepared InsightFace FaceAnalysis object.

    This object internally holds:
      - SCRFD face detector  (ONNX)
      - ArcFace recogniser   (ONNX)

    Parameters
    ----------
    model_pack : str
        InsightFace model pack name.
        "buffalo_l" — SCRFD-10GF + ArcFace-R100  (high accuracy, ~300 MB)
        "buffalo_s" — SCRFD-500M + ArcFace-R34   (lightweight, ~30 MB)
    det_size : tuple
        (width, height) input resolution for SCRFD.  (640, 640) recommended.
    gpu_id : int
        -1 for CPU inference; 0 for first CUDA GPU.

    Returns
    -------
    insightface.app.FaceAnalysis (prepared, ready to call .get())
    """
    providers = (
        ["CUDAExecutionProvider", "CPUExecutionProvider"]
        if gpu_id >= 0
        else ["CPUExecutionProvider"]
    )

    log.info(
        "Loading InsightFace pack='%s'  det_size=%s  providers=%s",
        model_pack, det_size, providers,
    )

    app = FaceAnalysis(name=model_pack, providers=providers)
    app.prepare(ctx_id=gpu_id, det_size=det_size)

    log.info("InsightFace models loaded successfully.")
    return app
