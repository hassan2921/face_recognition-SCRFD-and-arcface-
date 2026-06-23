"""
Hawk Vision — Face Embedding Database
=======================================
Handles building, loading, saving, and querying the ArcFace embedding database.

Each registered person is stored as one or more 512-d unit-norm vectors.
Matching uses cosine similarity (dot product of L2-normalised vectors).
"""

import os
import pickle
import logging
from pathlib import Path

import cv2
import numpy as np

import config

log = logging.getLogger("HawkVision.Database")


class FaceDatabase:
    """
    Manages the registered-face embedding store.

    Parameters
    ----------
    db_path : str
        File path for the pickled database (created automatically).
    threshold : float
        Cosine similarity threshold for positive identification.
    """

    SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    def __init__(
        self,
        db_path: str = config.DB_PATH,
        threshold: float = config.SIMILARITY_THRESHOLD,
    ):
        self.db_path  = db_path
        self.threshold = threshold
        # { person_name: [embedding_array, ...] }
        self._store: dict[str, list[np.ndarray]] = {}

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def load(self) -> bool:
        """
        Load an existing database from disk.

        Returns True on success, False if the file does not exist.
        """
        if not os.path.exists(self.db_path):
            log.info("No database found at '%s'.", self.db_path)
            return False

        with open(self.db_path, "rb") as f:
            self._store = pickle.load(f)

        total = sum(len(v) for v in self._store.values())
        log.info(
            "Loaded database: %d identities, %d embeddings ← '%s'",
            len(self._store), total, self.db_path,
        )
        return True

    def save(self):
        """Persist the current database to disk."""
        with open(self.db_path, "wb") as f:
            pickle.dump(self._store, f)
        log.info("Database saved → '%s'.", self.db_path)

    # ------------------------------------------------------------------
    # Building
    # ------------------------------------------------------------------

    def build(self, face_app, registered_dir: str = config.REGISTERED_FACES_DIR,
              force: bool = False):
        """
        Scan registered_dir, embed every image with face_app (InsightFace),
        and persist the result.

        Parameters
        ----------
        face_app : insightface.app.FaceAnalysis
            Already-prepared InsightFace pipeline (SCRFD + ArcFace).
        registered_dir : str
            Root folder — one sub-folder per person, images inside.
        force : bool
            If False and the database is already loaded, skip re-building.
        """
        if self._store and not force:
            log.info(
                "Database already in memory (%d identities). "
                "Pass force=True to rebuild.",
                len(self._store),
            )
            return

        root = Path(registered_dir)
        if not root.exists():
            raise FileNotFoundError(
                f"Registered faces directory not found: {root.resolve()}"
            )

        self._store = {}
        for person_dir in sorted(root.iterdir()):
            if not person_dir.is_dir():
                continue

            name = person_dir.name
            embeddings = []

            for img_path in sorted(person_dir.iterdir()):
                if img_path.suffix.lower() not in self.SUPPORTED_EXTENSIONS:
                    continue

                img = cv2.imread(str(img_path))
                if img is None:
                    log.warning("Cannot read image: %s — skipped.", img_path)
                    continue

                faces = face_app.get(img)
                if not faces:
                    log.warning("No face detected in %s — skipped.", img_path.name)
                    continue

                # Keep the highest-confidence detection
                best = max(faces, key=lambda f: f.det_score)
                embeddings.append(best.normed_embedding)

            if embeddings:
                self._store[name] = embeddings
                log.info("  ✓  %-20s — %d image(s) embedded.", name, len(embeddings))
            else:
                log.warning("  ✗  %-20s — no usable images found.", name)

        self.save()
        log.info("Build complete: %d identities registered.", len(self._store))

    # ------------------------------------------------------------------
    # Runtime registration
    # ------------------------------------------------------------------

    def add_person(self, name: str, embedding: np.ndarray):
        """
        Add a single ArcFace embedding to the database at runtime.

        Parameters
        ----------
        name : str
            Identity label.
        embedding : np.ndarray
            512-d unit-norm ArcFace embedding.
        """
        self._store.setdefault(name, []).append(embedding)
        self.save()
        log.info(
            "Added embedding for '%s'. Total embeddings: %d",
            name, len(self._store[name]),
        )

    def remove_person(self, name: str) -> bool:
        """
        Remove all embeddings for a person from the database.

        Returns True if the person was found and removed, False otherwise.
        """
        if name not in self._store:
            log.warning("'%s' not found in database.", name)
            return False
        del self._store[name]
        self.save()
        log.info("Removed '%s' from database.", name)
        return True

    def list_identities(self) -> list[str]:
        """Return a sorted list of all registered identity names."""
        return sorted(self._store.keys())

    # ------------------------------------------------------------------
    # Matching
    # ------------------------------------------------------------------

    def identify(self, embedding: np.ndarray) -> tuple[str, float]:
        """
        Find the best-matching identity for a given ArcFace embedding.

        Uses cosine similarity (dot product of L2-normalised vectors).

        Parameters
        ----------
        embedding : np.ndarray
            512-d unit-norm vector from ArcFace.

        Returns
        -------
        (identity, similarity)
            identity  — name string, or "Unknown" if below threshold.
            similarity — best cosine similarity score in [-1, 1].
        """
        if not self._store:
            return "Unknown", 0.0

        best_name = "Unknown"
        best_sim  = -1.0

        for name, db_embeddings in self._store.items():
            for db_emb in db_embeddings:
                sim = float(np.dot(embedding, db_emb))   # cosine sim (unit vectors)
                if sim > best_sim:
                    best_sim = sim
                    best_name = name

        if best_sim < self.threshold:
            return "Unknown", best_sim

        return best_name, best_sim

    # ------------------------------------------------------------------
    # Info
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self._store)

    def __repr__(self) -> str:
        total = sum(len(v) for v in self._store.values())
        return (
            f"FaceDatabase(identities={len(self._store)}, "
            f"embeddings={total}, threshold={self.threshold})"
        )
