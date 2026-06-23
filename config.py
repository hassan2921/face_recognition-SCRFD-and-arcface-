"""
Hawk Vision — Configuration
============================
Central place for all tuneable settings.
"""

# ---------------------------------------------------------------------------
# Model settings
# ---------------------------------------------------------------------------
MODEL_PACK      = "buffalo_l"   # "buffalo_l" = SCRFD-10GF + ArcFace-R100
                                # "buffalo_s" = SCRFD-500M  + ArcFace-R34 (edge)
DET_SIZE        = (640, 640)    # SCRFD input resolution
GPU_ID          = -1            # -1 = CPU | 0 = first NVIDIA GPU

# ---------------------------------------------------------------------------
# Recognition settings
# ---------------------------------------------------------------------------
SIMILARITY_THRESHOLD = 0.55    # Cosine similarity cutoff (0-1). Raise to be stricter.

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
REGISTERED_FACES_DIR = "registered_faces"   # root dir: one sub-folder per person
DB_PATH              = "face_db.pkl"        # persisted embedding database

# ---------------------------------------------------------------------------
# Camera / stream
# ---------------------------------------------------------------------------
CAMERA_ID    = 0       # cv2.VideoCapture index  (or RTSP URL string)
FRAME_SKIP   = 1       # process every N-th frame (1 = every frame)
SHOW_WINDOW  = True    # show annotated preview window

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s  [%(levelname)s]  %(name)s — %(message)s"
