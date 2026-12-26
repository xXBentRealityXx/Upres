"""Runs the multi-frame upscaling network over a video of any length.

BasicVSR passes a memory of what it has seen from frame to frame, once forwards in time and
once backwards. Forwards is easy to do on an endless stream. Backwards needs the future, so
frames are handled in groups, each looking a few frames past its own end.

Everything passed between steps stays in GPU memory. Only finished pictures come back.
"""

from __future__ import annotations

import math
import threading

import cv2
import numpy as np

from . import faster, models, networks
from .color import is_cut, layout
from .engine import first_working, open_session, ort, out_of_memory
from .temporal import blend

GROUP = 10          # frames finished at a time
AHEAD = 5           # frames beyond them that the backward pass starts from
TILE_OVERLAP = 64   # motion crosses tile borders, so tiles share a wide strip
STRIP_PIXELS = 240_000


def split(length: int, count: int, overlap: int) -> tuple[list[int], int]:
    """Cover ``length`` with equal tiles whose size divides by 32; returns (starts, size)."""
    size = math.ceil((length + (count - 1) * overlap) / count / 32) * 32
    if count == 1:
        return [0], max(64, size)
    return [round(i * (length - size) / (count - 1)) for i in range(count)], size


def arrange(height: int, width: int, budget: int, overlap: int) -> tuple[tuple[list[int], int], tuple[list[int], int]]:
    """The rows and columns of tiles that process the fewest pixels with no tile above ``budget``."""
    def options(length):
        whole = [split(length, 1, overlap)]
        return whole + [s for n in range(2, length // overlap + 1)
                        if 2 * overlap <= (s := split(length, n, overlap))[1] < length]

    choices = [(rows, columns) for rows in options(height) for columns in options(width)]
    area = lambda c: c[0][1] * c[1][1]  # noqa: E731
    fitting = [c for c in choices if area(c) <= budget] or [min(choices, key=area)]
    return min(fitting, key=lambda c: (len(c[0][0]) * len(c[1][0]) * area(c), len(c[0][0]) * len(c[1][0])))


class VideoUpscaler:
    """The network's graphs on one device. ``stream`` starts work on a new video."""

    def __init__(self, model: models.Model, *, scale: int, bits: int = 8, device: str = "auto", tile: int = 0,
                 progress=None):
        if model.scale % scale:
            raise ValueError(f"{model.name} cannot produce {scale}x output")
        self.model, self.scale, self.bits = model, scale, bits
        self.lock = threading.RLock()
        self._progress = progress
        path = models.fetch(model.weights, progress)
        if progress:
            progress("Preparing model")
        self._state = networks.video_state(models.read_checkpoint(path))
        self.features = self._state["fusion.weight"].shape[0]
        self._sessions: dict[str, object] = {}
        self._shape = None
        first_working(device, lambda candidate: self._open(candidate, tile))

    def _open(self, device: str, tile: int):
        self.device, self.half = device, device != "cpu"
        # CUDA is the only backend whose memory Python can hold results in directly.
        self.place = "cuda" if device == "cuda" else "cpu"
        # Pixels per tile. Every frame of a group keeps 128 bytes per pixel in video memory, on top of
        # what five networks need. Windows does not fail when that runs out. It moves the excess
        # to main memory, which is many times slower, so stay well below what a card has.
        self.budget = tile ** 2 if tile else 1_200_000
        self.strip_pixels = STRIP_PIXELS
        stream = self.stream()
        stream.push(np.zeros((64, 64, 3), np.uint8 if self.bits == 8 else np.uint16))
        stream.flush()

    def stream(self) -> "VideoStream":
        return VideoStream(self)

    def prepare(self, height: int, width: int):
        """Load the graphs for one tile size."""
        if self._shape == (height, width):
            return
        self.release()
        size, state = (height, width), self._state
        self.rows = min(height, max(32, self.strip_pixels // width))
        graphs = {
            "clean": networks.video_clean(state, *size, half=self.half, bits=self.bits, passes=1),
            "flow": networks.video_flow(state, *size, half=self.half),
            "backward": networks.video_step(state, *size, half=self.half, direction="backward"),
            "forward": networks.video_step(state, *size, half=self.half, direction="forward"),
            "rebuild": networks.video_rebuild(state, *size, half=self.half, bits=self.bits, rows=self.rows,
                                              shrink=self.model.scale // self.scale),
        }
        self._sessions = {name: open_session(graph, self.device, save_memory=True, pixels=height * width, progress=self._progress,
                                             name=f"{self.model.id} {name} {self.scale}x {self.bits}-bit")
                          for name, graph in graphs.items()}
        kind = np.float16 if self.half else np.float32
        zeros = lambda channels, dtype: ort.OrtValue.ortvalue_from_numpy(  # noqa: E731
            np.zeros((1, channels, *size), dtype), self.place, 0)
        self.no_memory, self.no_motion = zeros(self.features, kind), zeros(2, np.float32)
        self._shape = size

    def release(self):
        self._sessions, self._shape, self.no_memory, self.no_motion = {}, None, None, None

    def run(self, graph: str, output: str, *, fetch: bool = False, **inputs):
        session = self._sessions[graph]
        binding = session.io_binding()
        for name, value in inputs.items():
            if isinstance(value, np.ndarray):
                binding.bind_cpu_input(name, models.as_bytes(value) if value.dtype == np.uint16 else value)
            else:
                binding.bind_ortvalue_input(name, value)
        binding.bind_output(output, "cpu" if fetch else self.place)
        session.run_with_iobinding(binding)
        result = binding.get_outputs()[0]
        return models.from_bytes(result.numpy()) if fetch else result

    def rebuild(self, small, backward, forward, height: int, width: int) -> np.ndarray:
        """The finished picture, made in strips because this step needs the most memory."""
        s, step = self.scale, self.rows - 2 * networks.STRIP_OVERLAP
        full = self._shape[0]
        out = np.empty((height * s, width * s, 3), np.uint8 if self.bits == 8 else np.uint16)
        done = 0
        while done < height:
            top = 0 if self.rows == full else min(max(0, done - networks.STRIP_OVERLAP), full - self.rows)
            last = full if top + self.rows == full else done + step if top else self.rows - networks.STRIP_OVERLAP
            end = min(last, height)
            strip = self.run("rebuild", "strip", fetch=True, small=small, backward=backward, forward=forward,
                             top=np.array([top], np.int64))[0]
            out[done * s:end * s] = strip[(done - top) * s:(end - top) * s, :width * s]
            done = end
        return out

    def shrink(self) -> bool:
        """Use less memory from now on. False when there is nothing left to give up."""
        if self.budget <= 256 ** 2:
            return False
        self.release()
        self.budget, self.strip_pixels = self.budget // 2, self.strip_pixels // 2
        if self._progress:
            self._progress("Low on video memory, using smaller tiles")
        return True


class _Tile:
    """What one region of the picture remembers from the frames before."""

    def __init__(self):
        self.memory = self.previous = None
        self.ready: list[dict] = []        # network inputs already made for frames still to come


class VideoStream:
    context = AHEAD

    def __init__(self, network: VideoUpscaler):
        self._network = network
        self._frames: list[tuple[np.ndarray, bool]] = []   # frame, and whether it starts a new scene
        self._layout = None
        self._tiles: dict[tuple[int, int], _Tile] = {}

    def push(self, frame: np.ndarray) -> list[np.ndarray]:
        now = layout(frame)
        self._frames.append((frame, self._layout is None or is_cut(self._layout, now)))
        self._layout = now
        return self._group(GROUP) if len(self._frames) == GROUP + AHEAD else []

    def flush(self) -> list[np.ndarray]:
        out = []
        while self._frames:
            out += self._group(min(GROUP, len(self._frames)))
        return out

    def _group(self, count: int) -> list[np.ndarray]:
        net = self._network
        with net.lock:
            while True:
                try:
                    out = self._process(count)
                    break
                except Exception as e:  # ONNX Runtime raises many unrelated exception types
                    if not out_of_memory(e) and faster.distrust(e):
                        net.release()
                    elif not out_of_memory(e) or not net.shrink():
                        raise
                    # The regions are about to change size, so what they remember no longer fits.
                    self._tiles = {}
        self._frames = self._frames[count:]
        return out

    def _process(self, count: int) -> list[np.ndarray]:
        net = self._network
        height, width = self._frames[0][0].shape[:2]
        (tops, tile_h), (lefts, tile_w) = arrange(height, width, net.budget, TILE_OVERLAP)
        net.prepare(tile_h, tile_w)
        single = len(tops) == len(lefts) == 1
        results = None
        for top in tops:
            for left in lefts:
                tile = self._tiles.setdefault((top, left), _Tile())
                pictures = self._run_tile(tile, count, top, left, min(tile_h, height), min(tile_w, width))
                if single:
                    return pictures
                results = results or [np.empty((height * net.scale, width * net.scale, 3), p.dtype) for p in pictures]
                for whole_picture, picture in zip(results, pictures):
                    _lay(whole_picture, picture, top * net.scale, left * net.scale, TILE_OVERLAP * net.scale)
        return results

    def _run_tile(self, tile: _Tile, count: int, top: int, left: int, height: int, width: int):
        net = self._network
        full_h, full_w = net._shape
        # The backward pass can start at the next cut, because nothing crosses it.
        end = next((i for i in range(count, len(self._frames)) if self._frames[i][1]), len(self._frames))
        items = tile.ready[:end]
        for frame, cut in self._frames[len(items):end]:
            part = frame[top:top + height, left:left + width]
            if part.shape[:2] != net._shape:
                part = cv2.copyMakeBorder(part, 0, full_h - part.shape[0], 0, full_w - part.shape[1],
                                          cv2.BORDER_REFLECT_101)
            small = net.run("clean", "small", frame=np.ascontiguousarray(part)[None])
            items.append({"small": small, "cut": cut})

        memory = None
        for i in reversed(range(end)):
            item = items[i]
            following = items[i + 1] if i + 1 < end and not items[i + 1]["cut"] else None
            if following and "motion" not in item:
                item["motion"] = net.run("flow", "flow", to=item["small"], source=following["small"])
            memory = net.run("backward", "features", small=item["small"],
                             memory=memory if following else net.no_memory,
                             flow=item["motion"] if following else net.no_motion)
            if i < count:
                item["backward"] = memory

        out = []
        for item in items[:count]:
            fresh = item["cut"] or tile.memory is None
            motion = net.no_motion if fresh else net.run("flow", "flow", to=item["small"], source=tile.previous)
            tile.memory = net.run("forward", "features", small=item["small"],
                                  memory=net.no_memory if fresh else tile.memory, flow=motion)
            tile.previous = item["small"]
            out.append(net.rebuild(item["small"], item.pop("backward"), tile.memory, height, width))
        tile.ready = items[count:]
        return out


def _lay(canvas: np.ndarray, tile: np.ndarray, top: int, left: int, overlap: int):
    """Place a tile, fading it in over the ones above and to its left."""
    height, width = tile.shape[:2]
    region = canvas[top:top + height, left:left + width]
    if not top and not left:
        region[:] = tile
        return
    weight = np.ones((height, width), np.float32)
    ramp = (np.arange(overlap, dtype=np.float32) + 0.5) / overlap
    if top:
        weight[:overlap] *= ramp[:, None]
    if left:
        weight[:, :overlap] *= ramp
    region[:] = np.where((weight == 1)[..., None], tile, blend(np.ascontiguousarray(region), tile, weight))
