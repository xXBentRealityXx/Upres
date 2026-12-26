"""Finds faces and rebuilds them with a network trained on nothing else."""

from __future__ import annotations

import threading

import cv2
import numpy as np

from . import faster, models, networks
from .engine import first_working, open_session, reuse

SIDE = 512
# Where the network expects the eyes, nose and corners of the mouth.
_TEMPLATE = np.array([[192.98138, 239.94708], [318.90277, 240.1936], [256.63416, 314.01935],
                      [201.26117, 371.41043], [313.08905, 371.15118]], np.float32)


class FaceNetwork:
    def __init__(self, *, device: str = "auto", progress=None):
        self.finder = models.fetch(models.FACE_FINDER, progress).read_bytes()
        graph = networks.faces(models.read_checkpoint(models.fetch(models.FACES, progress)))
        self.device, self._session = first_working(device, lambda d: (d, self._start(graph, d)))
        self._restart = lambda: self._start(graph, self.device)
        self._lock = threading.Lock()

    @staticmethod
    def _start(graph: bytes, device: str):
        session = open_session(graph, device, name="faces", pixels=SIDE * SIDE)
        session.run(None, {"face": np.zeros((1, SIDE, SIDE, 3), np.float32)})
        return session

    def __call__(self, face: np.ndarray) -> np.ndarray:
        with self._lock:
            try:
                return self._session.run(None, {"face": face[None]})[0][0]
            except Exception as e:  # ONNX Runtime raises many unrelated exception types
                if not faster.distrust(e):
                    raise
                self._session = self._restart()
                return self._session.run(None, {"face": face[None]})[0][0]


def get_network(device: str, progress=None) -> FaceNetwork:
    return reuse(("faces", device), lambda: FaceNetwork(device=device, progress=progress), keep=1)


class FaceFinder:
    """Locates faces and follows them, so that they do not tremble or blink on and off."""

    START, KEEP = 0.8, 0.5   # confidence needed for a new face, and for one already followed

    def __init__(self, network: bytes):
        self._data = np.frombuffer(network, np.uint8)
        self._detector = self._size = None
        self.faces: list[dict] = []

    def _detect(self, frame: np.ndarray) -> list[tuple[np.ndarray, float]]:
        height, width = frame.shape[:2]
        factor = float(np.clip(max(height, width), 640, 1024)) / max(height, width)
        size = (max(32, round(width * factor)), max(32, round(height * factor)))
        image = cv2.resize(frame, size, interpolation=cv2.INTER_AREA if factor < 1 else cv2.INTER_LINEAR)
        if image.dtype != np.uint8:
            image = cv2.convertScaleAbs(image, alpha=1 / 257)
        if size != self._size:
            level = cv2.utils.logging.getLogLevel()
            cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
            self._detector = cv2.FaceDetectorYN.create("onnx", self._data, np.empty(0, np.uint8), size, self.KEEP)
            cv2.utils.logging.setLogLevel(level)
            self._size = size
        _, found = self._detector.detect(cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        scale = np.array([width / size[0], height / size[1]], np.float32)
        return [] if found is None else [(row[4:14].reshape(5, 2) * scale, float(row[14])) for row in found]

    def __call__(self, frame: np.ndarray, cut: bool = False) -> list[dict]:
        """Faces as ``points`` (eyes, nose, mouth) and ``strength`` (0 to 1, rising as one appears)."""
        old, self.faces = ([] if cut else self.faces), []
        for points, score in self._detect(frame):
            center, size = points.mean(axis=0), float(np.ptp(points, axis=0).max())
            match = min(old, key=lambda f: np.linalg.norm(f["points"].mean(axis=0) - center), default=None)
            if match is not None and np.linalg.norm(match["points"].mean(axis=0) - center) > 0.7 * size:
                match = None
            if match is None:
                if score >= self.START:
                    self.faces.append({"points": points, "strength": 1.0 if cut or not old else 0.25})
                continue
            old = [f for f in old if f is not match]
            before = match["points"].mean(axis=0)
            # Still faces are smoothed firmly. Moving ones are followed closely.
            follow = float(np.clip(np.linalg.norm(center - before) / (0.06 * size), 0.35, 1))
            shape = (match["points"] - before) * 0.6 + (points - center) * 0.4
            self.faces.append({"points": before + (center - before) * follow + shape,
                               "strength": min(1.0, match["strength"] + 0.25)})
        return self.faces


def alignment(points: np.ndarray) -> np.ndarray:
    """The 2 x 3 shift, turn and scale that best moves ``points`` onto the template."""
    p, t = (v @ np.array([1, 1j]) for v in (points.astype(np.float64), _TEMPLATE.astype(np.float64)))
    turn = np.vdot(p - p.mean(), t - t.mean()) / np.vdot(p - p.mean(), p - p.mean()).real
    move = t.mean() - turn * p.mean()
    return np.array([[turn.real, -turn.imag, move.real], [turn.imag, turn.real, move.imag]])


def _mask() -> np.ndarray:
    mask = np.zeros((SIDE, SIDE), np.float32)
    cv2.ellipse(mask, (256, 290), (150, 180), 0, 0, 360, 1.0, -1)
    return cv2.GaussianBlur(mask, (0, 0), 20)


class FaceRestorer:
    """Replaces the faces in an enhanced picture with rebuilt ones."""

    def __init__(self, strength: float, network: FaceNetwork | None):
        self.strength = strength if network else 0.0
        self._network = network
        self._finder = FaceFinder(network.finder) if network else None
        self._oval = _mask()

    def __call__(self, source: np.ndarray, picture: np.ndarray, cut: bool = False) -> np.ndarray:
        """``source`` is what the network sees. The result is blended into a copy of ``picture``."""
        if self.strength <= 0:
            return picture
        out = picture
        for face in self._finder(source, cut):
            matrix = alignment(face["points"])
            width = SIDE / np.hypot(matrix[0, 0], matrix[1, 0])   # of the area used, in source pixels
            # Tiny faces hold too little to go on. Large ones already have more detail than
            # the network can give.
            weight = self.strength * face["strength"] * np.interp(width, (40, 64, 450, 900), (0, 1, 1, 0))
            if weight < 0.02:
                continue
            if out is picture:
                out = picture.copy()
            self._replace(source, out, matrix, float(weight))
        return out

    def _replace(self, source, out, matrix, weight):
        peak = 255.0 if source.dtype == np.uint8 else 65535.0
        shrink = float(np.hypot(matrix[0, 0], matrix[1, 0]))
        view = cv2.warpAffine(source, matrix, (SIDE, SIDE), flags=cv2.INTER_AREA if shrink < 0.7 else cv2.INTER_CUBIC,
                              borderMode=cv2.BORDER_REFLECT_101).astype(np.float32) / peak
        face = self._network(view)
        # Keep the lighting and skin tone of the original.
        face += cv2.GaussianBlur(view, (0, 0), 20) - cv2.GaussianBlur(face, (0, 0), 20)

        height, width = out.shape[:2]
        scale = np.diag([source.shape[1] / width, source.shape[0] / height, 1.0])
        to_face = matrix @ scale                       # output pixels to face pixels
        inverse = cv2.invertAffineTransform(to_face)
        corners = np.array([[0, 0], [SIDE, 0], [0, SIDE], [SIDE, SIDE]], np.float64) @ inverse[:, :2].T + inverse[:, 2]
        x0, y0 = np.maximum(np.floor(corners.min(axis=0)), 0).astype(int)
        x1, y1 = np.minimum(np.ceil(corners.max(axis=0)), (width, height)).astype(int)
        if x1 <= x0 or y1 <= y0:
            return
        local = to_face.copy()
        local[:, 2] += to_face[:, :2] @ (x0, y0)
        reduction = np.hypot(local[0, 0], local[1, 0])
        if reduction > 1.3:                            # avoid aliasing when the face gets smaller
            face = cv2.GaussianBlur(face, (0, 0), 0.4 * reduction)
        size, flags = (int(x1 - x0), int(y1 - y0)), cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP
        face = cv2.warpAffine(face, local, size, flags=flags, borderMode=cv2.BORDER_REPLICATE)
        mask = cv2.warpAffine(self._oval, local, size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP) * weight
        region = out[y0:y1, x0:x1]
        mixed = region + (face * peak - region) * mask[..., None]
        region[:] = np.clip(mixed + 0.5, 0, peak).astype(out.dtype)
