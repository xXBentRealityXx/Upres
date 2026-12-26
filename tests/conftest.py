import subprocess

import numpy as np
import pytest

from upres import ffmpeg, models


@pytest.fixture(scope="session")
def make(tmp_path_factory):
    """Create a test video from FFmpeg arguments."""
    folders = {}

    def build(name, *args):
        # Tests may give different clips the same name.
        if (name, args) not in folders:
            folders[name, args] = tmp_path_factory.mktemp("clips")
        path = folders[name, args] / name
        # Newer FFmpeg takes these from the frames only.
        labels = {o: args[args.index(o) + 1] for o in ("-colorspace", "-color_primaries", "-color_trc") if o in args}
        if labels:
            label = "setparams=" + ":".join(f"{o[1:]}={v}" for o, v in labels.items())
            args = list(args)
            if "-vf" in args:
                args[args.index("-vf") + 1] += "," + label
            else:
                args += ["-vf", label]
        if not path.exists():
            subprocess.run([ffmpeg.tool("ffmpeg"), "-v", "error", "-y", *args, str(path)], check=True)
        return str(path)

    return build


def layer(state, key, out, into, size=3, values=None):
    state[f"{key}.weight"] = np.zeros((out, into, size, size), np.float32) if values is None else values
    state[f"{key}.bias"] = np.zeros(out, np.float32)


def blending_state():
    """An interpolation network that sees no motion, so it averages the two frames."""
    state, c = {}, 4
    layer(state, "encode.cnn0", 2, 3)
    layer(state, "encode.cnn1", 2, 2)
    layer(state, "encode.cnn2", 2, 2)
    state["encode.cnn3.weight"], state["encode.cnn3.bias"] = np.zeros((2, 4, 4, 4), np.float32), np.zeros(4, np.float32)
    for block in range(5):
        name = f"block{block}"
        layer(state, f"{name}.conv0.0.0", 2, 15 if block == 0 else 28)
        layer(state, f"{name}.conv0.1.0", c, 2)
        for i in range(8):
            layer(state, f"{name}.convblock.{i}.conv", c, c)
            state[f"{name}.convblock.{i}.beta"] = np.ones((1, c, 1, 1), np.float32)
        state[f"{name}.lastconv.0.weight"] = np.zeros((c, 52, 4, 4), np.float32)
        state[f"{name}.lastconv.0.bias"] = np.zeros(52, np.float32)
    return state


def video_state(random=0.0):
    """A small multi-frame network. Without ``random`` it only enlarges the picture smoothly."""
    state, c, rng = {}, 8, np.random.default_rng(3)

    def add(key, out, into, size=3):
        layer(state, "generator_ema." + key, out, into, size, rng.normal(0, random, (out, into, size, size)).astype(np.float32))

    def trunk(key, into):
        add(f"{key}.main.0", c, into)
        for i in range(2):
            add(f"{key}.main.2.{i}.conv1", c, c)
            add(f"{key}.main.2.{i}.conv2", c, c)

    trunk("image_cleaning.0", 3)
    add("image_cleaning.1", 3, c)
    trunk("basicvsr.backward_resblocks", c + 3)
    trunk("basicvsr.forward_resblocks", c + 3)
    add("basicvsr.fusion", c, 2 * c, 1)
    add("basicvsr.upsample1.upsample_conv", 4 * c, c)
    add("basicvsr.upsample2.upsample_conv", 4 * c, c)
    add("basicvsr.conv_hr", c, c)
    add("basicvsr.conv_last", 3, c)
    for level in range(6):
        for i, (out, into) in enumerate(((4, 8), (4, 4), (4, 4), (4, 4), (2, 4))):
            layer(state, f"generator_ema.basicvsr.spynet.basic_module.{level}.basic_module.{i}.conv", out, into, 7)
    return state


@pytest.fixture(autouse=True)
def tiny_network(monkeypatch, tmp_path_factory):
    """Replace the downloads with a small network that behaves like nearest-neighbour upscaling."""
    monkeypatch.setenv("UPRES_HOME", str(tmp_path_factory.mktemp("home")))   # never touch the user's own
    channels = 3 * 16
    state = {
        "body.0.weight": np.zeros((8, 3, 3, 3), np.float32), "body.0.bias": np.zeros(8, np.float32),
        "body.1.weight": np.full(8, 0.1, np.float32),
        "body.2.weight": np.zeros((channels, 8, 3, 3), np.float32), "body.2.bias": np.zeros(channels, np.float32),
    }
    special = {models.INTERPOLATION: blending_state(), models.MODELS["video"].weights: video_state()}
    monkeypatch.setattr(models, "fetch", lambda weights, progress=None: weights)
    monkeypatch.setattr(models, "read_checkpoint", lambda path: special.get(path, state))


def decode(path, **kwargs):
    return list(ffmpeg.Decoder(ffmpeg.probe(str(path)), ffmpeg.Cleanup(), **kwargs))


@pytest.fixture(name="decode")
def _decode():
    return decode
