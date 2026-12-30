"""Steps that the graphics card can take over, checked with the same graphs on the processor."""

import time

import cv2
import numpy as np
import pytest

from upres import engine, oncard, strips
from upres.color import ColorGrade
from upres.pipeline import Stopwatch
from upres.temporal import FlickerReducer, TemporalDenoiser

rng = np.random.default_rng(0)


def moving(count, dtype, height=120, width=200):
    base = cv2.GaussianBlur(rng.integers(0, 256, (height + 40, width + 60, 3), np.uint8), (0, 0), 3)
    base = cv2.normalize(base, None, 20, 235, cv2.NORM_MINMAX).astype(np.float32)
    frames = [base[20:20 + height, 20 + i:20 + i + width] + rng.normal(0, 5, (height, width, 3)) for i in range(count)]
    scale = 257 if dtype == np.uint16 else 1
    return [(np.clip(f, 0, 255) * scale).astype(dtype) for f in frames]


class Both:
    """Keeps what the processor and the graph made of the same input."""

    def __init__(self, step):
        self.step, self.pairs = step, []
        step.run = self._run

    def _run(self, shape, on_processor, on_card):
        self.pairs.append((on_processor(), on_card(self.step.card)))
        return self.pairs[-1][0]

    def __call__(self, *args):
        return self.step(*args)

    def gap(self):
        peak = np.iinfo(self.pairs[0][0].dtype).max
        return max(np.abs(a.astype(float) - b).max() for a, b in self.pairs) / peak


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_flicker_is_the_same(dtype):
    both = Both(oncard.Flicker(place="cpu"))
    reducer = FlickerReducer(0.8, both)
    frames = moving(5, dtype)
    for frame, other in zip(frames, moving(5, dtype)):
        reducer(frame, cv2.resize(frame, (400, 240)))
    assert len(both.pairs) == 4 and both.gap() < 1.5 / 255


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
@pytest.mark.parametrize("strength", [0.2, 0.9])
def test_noise_reduction_is_the_same(dtype, strength):
    both = Both(oncard.Denoise(place="cpu"))
    denoiser = TemporalDenoiser(strength, both)
    frames = moving(11, dtype)
    out = [o for f in frames for o in denoiser.push(f)] + denoiser.flush()
    denoiser.close()
    assert len(out) == 11 and len(both.pairs) >= 5 and both.gap() < 1.5 / 255
    assert not np.array_equal(both.pairs[0][1], frames[len(frames) // 2])


@pytest.mark.parametrize("options", [{"saturation": 0.5}, {"saturation": -0.4, "reds": 0.6}, {"auto": 0.8, "blacks": 0.5, "reds": 0.3}])
def test_color_is_the_same(options):
    both = Both(oncard.Color(place="cpu"))
    grade = ColorGrade(**options, card=both)
    colors = rng.integers(0, 65536, (90, 160, 3), np.uint16)
    grade(colors), grade(colors // 3)
    assert both.pairs and both.gap() < 2 / 65535


def step(at_once=1.0):
    made = oncard.Color(place="cpu")
    made.at_once = at_once
    return made


def test_the_card_takes_over_when_it_is_faster():
    made, picture, calls = step(), np.zeros((8, 8, 3), np.uint8), []

    def slow():
        calls.append(1)
        time.sleep(0.02)
        return picture

    for _ in range(10):
        assert made.run(picture.shape, slow, lambda card: picture) is picture
    assert made.decided and made.card and len(calls) == oncard._TRIES


@pytest.mark.parametrize("why", ["slow", "different", "fails", "busy processor"])
def test_the_processor_keeps_the_work(why):
    made, picture = step(10 if why == "busy processor" else 1), np.zeros((8, 8, 3), np.uint8)
    tried = []

    def on_card(card):
        tried.append(1)
        time.sleep(0.02)
        if why == "fails":
            raise RuntimeError("out of memory")
        return picture + 90 if why == "different" else picture

    def on_processor():
        time.sleep(0.03 if why == "busy processor" else 0)
        return picture

    for _ in range(8):
        assert np.array_equal(made.run(picture.shape, on_processor, on_card), picture)
    assert made.card is None and len(tried) == (1 if why in ("different", "fails") else oncard._TRIES)


def test_a_failure_later_on_loses_no_frame():
    made, picture = step(), np.zeros((8, 8, 3), np.uint8)
    made.decided = True

    def fails(card):
        raise RuntimeError("device removed")

    assert made.run(picture.shape, lambda: picture, fails) is picture and made.card is None


def test_only_nvidia_cards_with_free_memory(monkeypatch):
    assert not oncard.available("cpu") and not oncard.available("directml")
    monkeypatch.setattr(engine, "available_devices", lambda: [{"id": "cuda"}])
    assert oncard.available() and oncard.available("cuda")
    monkeypatch.setattr(engine, "graphics_memory", lambda: (15.0, 16.0))
    made, picture = oncard.Color(), np.zeros((8, 8, 3), np.uint8)
    assert made.run((2160, 3840, 3), lambda: picture, lambda card: 1 / 0) is picture and made.card is None
    monkeypatch.setenv("UPRES_CARD_STEPS", "0")
    assert not oncard.available()


@pytest.mark.parametrize("shape", [(1, 1, 3), (37, 91, 3), (900, 1300, 3)])
def test_strips_cover_everything_once(shape):
    seen = np.zeros(shape[0], int)

    def work(top, bottom):
        seen[top:bottom] += 1

    strips.each(shape, 2, work)
    assert (seen == 1).all()
    small = rng.random((9, 16, 2), np.float32)
    whole = cv2.resize(small, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)
    parts = np.concatenate([strips.Enlarged(small, shape[1], shape[0]).rows(a, b) for a, b in strips.cut(shape, 2)])
    assert np.abs(whole - parts).max() < 1e-4


def test_stopwatch_leaves_waiting_out_and_puts_the_slowest_first():
    import threading
    watch = Stopwatch()

    def slow():
        with watch.step("slow"):
            time.sleep(0.1)
            with watch.step("inner"):
                time.sleep(0.02)

    def quick():
        with watch.step("quick"):
            time.sleep(0.05)
            with watch.step(None):
                time.sleep(0.3)

    threads = [threading.Thread(target=t) for t in (quick, slow)]
    [t.start() for t in threads], [t.join() for t in threads]
    steps = watch.steps(1)
    assert [name for name, _ in steps] == ["slow", "inner", "quick"]
    assert 0.04 < dict(steps)["quick"] < 0.2
