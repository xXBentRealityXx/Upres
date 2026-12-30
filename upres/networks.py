"""ONNX versions of the networks that need more than one picture, or a face, as input.

Every graph is built for one fixed picture size, which keeps them simple and lets each
backend plan its memory once. Anything that measures motion stays in 32-bit precision:
half precision cannot place a pixel accurately on the far side of a wide picture.
"""

from __future__ import annotations

import numpy as np
from onnx import TensorProto, checker, helper

from .models import _Graph



def _finish(g: _Graph, inputs: list[tuple], outputs: list[tuple]) -> bytes:
    describe = lambda items: [helper.make_tensor_value_info(n, t, s) for n, t, s in items]  # noqa: E731
    graph = helper.make_graph(g.nodes, "upres", describe(inputs), describe(outputs), g.initializers)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], producer_name="upres")
    model.ir_version = 8
    checker.check_model(model)
    return model.SerializeToString()


class _MotionGraph(_Graph):
    """Adds the operations that motion networks are made of."""

    @property
    def onnx_float(self) -> int:
        return TensorProto.FLOAT16 if self.float == np.float16 else TensorProto.FLOAT

    def op_named(self, kind: str, out: str, *inputs: str, **attributes):
        self.nodes.append(helper.make_node(kind, list(inputs), [out], **attributes))

    def full(self, x: str) -> str:
        """To 32-bit."""
        return self.op("Cast", x, to=TensorProto.FLOAT) if self.float == np.float16 else x

    def native(self, x: str) -> str:
        """From 32-bit to the precision the convolutions run in."""
        return self.op("Cast", x, to=TensorProto.FLOAT16) if self.float == np.float16 else x

    def f32(self, value) -> str:
        return self.constant(np.asarray(value, np.float32))

    def ints(self, *values: int) -> str:
        return self.constant(np.array(values, np.int64))

    def cut(self, x: str, axis: int, start: int, end: int) -> str:
        return self.op("Slice", x, self.ints(start), self.ints(end), self.ints(axis))

    def picture(self, name: str, bits: int) -> str:
        """A frame, see ``as_bytes``, as 32-bit ``[1, 3, H, W]`` from 0 to 1."""
        x = self.op("Mul", self.frame(name, bits), self.f32(1.0 / ((1 << bits) - 1)))
        return self.op("Transpose", x, perm=[0, 3, 1, 2])

    def to_picture(self, x: str, name: str, bits: int):
        """The reverse of ``picture``. ``x`` must be 32-bit."""
        peak = float((1 << bits) - 1)
        x = self.op("Mul", self.op("Transpose", x, perm=[0, 2, 3, 1]), self.f32(peak))
        x = self.op("Round", self.op("Clip", x, self.f32(0), self.f32(peak)))
        self.to_frame(x, name, bits)

    def scale(self, x: str, factor: float, mode: str = "half_pixel") -> str:
        return self.op("Resize", x, "", self.f32([1, 1, factor, factor]), mode="linear",
                       coordinate_transformation_mode=mode)

    def warp(self, x: str, flow: str, height: int, width: int, padding: str, mode: str = "bilinear") -> str:
        """Pull ``x`` into place along a 32-bit flow, given in pixels."""
        across = np.linspace(-1, 1, width, dtype=np.float32).reshape(1, 1, 1, width)
        down = np.linspace(-1, 1, height, dtype=np.float32).reshape(1, 1, height, 1)
        gx = self.op("Add", self.op("Mul", self.cut(flow, 1, 0, 1), self.f32(2 / (width - 1))), self.f32(across))
        gy = self.op("Add", self.op("Mul", self.cut(flow, 1, 1, 2), self.f32(2 / (height - 1))), self.f32(down))
        grid = self.op("Transpose", self.op("Concat", gx, gy, axis=1), perm=[0, 2, 3, 1])
        # GridSample exists only in 32-bit on NVIDIA cards.
        return self.op("GridSample", x, grid, mode=mode, padding_mode=padding, align_corners=1)


# --- Multi-frame upscaling (BasicVSR and RealBasicVSR) ----------------------------

def video_state(state: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Rename weights so that both published variants of BasicVSR look the same."""
    for prefix in ("generator_ema.", "generator."):
        if any(k.startswith(prefix) for k in state):
            state = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
            break
    out = {}
    for key, value in state.items():
        key = key.removeprefix("basicvsr.")
        for old, new in (("backward_resblocks.", "backward_trunk."), ("forward_resblocks.", "forward_trunk."),
                         ("upsample1.upsample_conv.", "upconv1."), ("upsample2.upsample_conv.", "upconv2.")):
            key = key.replace(old, new)
        parts = key.split(".")
        if parts[0] == "spynet" and parts[-2] == "conv":  # "basic_module.2.conv" is layer 4 elsewhere
            key = ".".join([*parts[:4], str(int(parts[4]) * 2), parts[-1]])
        out[key] = value
    return out


def _trunk(g: _Graph, state: dict, prefix: str, x: str) -> str:
    x = g.op("LeakyRelu", g.conv(x, state, f"{prefix}.main.0"), alpha=0.1)
    count = 1 + max(int(k[len(prefix):].split(".")[3]) for k in state if k.startswith(f"{prefix}.main.2."))
    for i in range(count):
        y = g.op("Relu", g.conv(x, state, f"{prefix}.main.2.{i}.conv1"))
        x = g.op("Add", x, g.conv(y, state, f"{prefix}.main.2.{i}.conv2"))
    return x


def video_clean(state: dict, height: int, width: int, *, half: bool, bits: int, passes: int) -> bytes:
    """Frame to network input, removing noise and compression damage ``passes`` times."""
    g = _MotionGraph(half)
    x = g.native(g.picture("frame", bits))
    if "image_cleaning.1.weight" in state:
        for _ in range(passes):
            x = g.op("Add", x, g.conv(_trunk(g, state, "image_cleaning.0", x), state, "image_cleaning.1"))
    g.op_named("Identity", "small", x)
    return _finish(g, [("frame", TensorProto.UINT8, [1, height, width, 3 * bits // 8])],
                   [("small", g.onnx_float, [1, 3, height, width])])


def video_flow(state: dict, height: int, width: int, *, half: bool) -> bytes:
    """SPyNet: where each pixel of ``to`` is found in ``source``. Sides must divide by 32."""
    g = _MotionGraph(half)
    mean, deviation = (np.array(v, np.float32).reshape(1, 3, 1, 1)
                       for v in ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)))
    pyramids = []
    for name in ("to", "source"):
        levels = [g.op("Div", g.op("Sub", g.full(name), g.f32(mean)), g.f32(deviation))]
        for _ in range(5):
            levels.append(g.op("AveragePool", levels[-1], kernel_shape=[2, 2], strides=[2, 2]))
        pyramids.append(levels[::-1])
    flow = g.f32(np.zeros((1, 2, height // 32, width // 32)))
    for level, (to, source) in enumerate(zip(*pyramids)):
        h, w = height >> (5 - level), width >> (5 - level)
        if level:
            flow = g.op("Mul", g.scale(flow, 2, "align_corners"), g.f32(2))
        y = g.native(g.op("Concat", to, g.warp(source, flow, h, w, "border"), flow, axis=1))
        for layer in (0, 2, 4, 6, 8):
            y = g.conv(y, state, f"spynet.basic_module.{level}.basic_module.{layer}")
            if layer < 8:
                y = g.op("Relu", y)
        flow = g.op("Add", flow, g.full(y))
    g.op_named("Identity", "flow", flow)
    shape = [1, 3, height, width]
    return _finish(g, [("to", g.onnx_float, shape), ("source", g.onnx_float, shape)],
                   [("flow", TensorProto.FLOAT, [1, 2, height, width])])


def video_step(state: dict, height: int, width: int, *, half: bool, direction: str) -> bytes:
    """Carry features one frame ``forward`` or ``backward`` in time."""
    g = _MotionGraph(half)
    channels = state["fusion.weight"].shape[0]
    moved = g.native(g.warp(g.full("memory"), "flow", height, width, "zeros"))
    out = _trunk(g, state, f"{direction}_trunk", g.op("Concat", "small", moved, axis=1))
    g.op_named("Identity", "features", out)
    shape = [1, channels, height, width]
    return _finish(g, [("small", g.onnx_float, [1, 3, height, width]), ("memory", g.onnx_float, shape),
                       ("flow", TensorProto.FLOAT, [1, 2, height, width])],
                   [("features", g.onnx_float, shape)])


# Rows of the small picture that affect a row of the result, rounded up.
STRIP_OVERLAP = 4


def video_rebuild(state: dict, height: int, width: int, *, half: bool, bits: int, rows: int, shrink: int) -> bytes:
    """Turn the features of both directions into ``rows`` rows of the finished frame."""
    g = _MotionGraph(half)
    channels = state["fusion.weight"].shape[0]
    # Picking rows by number keeps every shape fixed, which TensorRT needs. Slice would not.
    wanted = g.op("Add", "top", g.ints(*range(rows)))
    small, back, ahead = (g.op("Gather", n, wanted, axis=2) for n in ("small", "backward", "forward"))

    def act(v):
        return g.op("LeakyRelu", v, alpha=0.1)

    x = act(g.conv(g.op("Concat", back, ahead, axis=1), state, "fusion"))
    for name in ("upconv1", "upconv2"):
        x = act(g.op("DepthToSpace", g.conv(x, state, name), blocksize=2, mode="CRD"))
    x = g.conv(act(g.conv(x, state, "conv_hr")), state, "conv_last")
    x = g.op("Add", x, g.scale(small, 4))
    if shrink > 1:
        x = g.op("AveragePool", x, kernel_shape=[shrink, shrink], strides=[shrink, shrink])
    g.to_picture(g.full(x), "strip", bits)
    s, shape = 4 // shrink, [1, channels, height, width]
    return _finish(g, [("small", g.onnx_float, [1, 3, height, width]), ("backward", g.onnx_float, shape),
                       ("forward", g.onnx_float, shape), ("top", TensorProto.INT64, [1])],
                   [("strip", TensorProto.UINT8, [1, rows * s, width * s, 3 * bits // 8])])


# --- Frame interpolation (RIFE 4.26) -----------------------------------------------

def interpolation(state: dict, small: tuple[int, int], large: tuple[int, int], *, bits: int) -> bytes:
    """The picture at ``time`` (0 to 1) between two frames.

    Motion is measured on small copies of the frames, then applied to the full-size ones.
    """
    state = {k.removeprefix("module."): v for k, v in state.items()}
    g = _MotionGraph(False)
    h, w = (-(-v // 64) * 64 for v in small)

    def conv(x, key, stride=1):
        return g.conv(x, state, key, stride)

    def deconv(x, key):
        return g.op("ConvTranspose", x, g.constant(state[f"{key}.weight"]), g.constant(state[f"{key}.bias"]),
                    kernel_shape=[4, 4], strides=[2, 2], pads=[1, 1, 1, 1])

    def act(x):
        return g.op("LeakyRelu", x, alpha=0.2)

    def head(x):
        x = act(conv(x, "encode.cnn0", 2))
        x = act(conv(x, "encode.cnn1"))
        return deconv(act(conv(x, "encode.cnn2")), "encode.cnn3")

    def block(number, x, flow, scale):
        if scale > 1:
            x = g.scale(x, 1 / scale)
        if flow is not None:
            small_flow = g.op("Mul", g.scale(flow, 1 / scale), g.f32(1 / scale)) if scale > 1 else flow
            x = g.op("Concat", x, small_flow, axis=1)
        name = f"block{number}"
        x = act(conv(act(conv(x, f"{name}.conv0.0.0", 2)), f"{name}.conv0.1.0", 2))
        for i in range(8):
            y = g.op("Mul", conv(x, f"{name}.convblock.{i}.conv"), g.constant(state[f"{name}.convblock.{i}.beta"]))
            x = act(g.op("Add", y, x))
        x = g.op("DepthToSpace", deconv(x, f"{name}.lastconv.0"), blocksize=2, mode="CRD")
        if scale > 1:
            x = g.scale(x, scale)
        change = g.cut(x, 1, 0, 4)
        return (g.op("Mul", change, g.f32(scale)) if scale > 1 else change), g.cut(x, 1, 4, 5), g.cut(x, 1, 5, 13)

    pads = g.ints(0, 0, 0, 0, 0, 0, h - small[0], w - small[1])
    a, b = (g.op("Pad", g.picture(n, 8), pads) for n in ("small_a", "small_b"))
    fa, fb = head(a), head(b)
    time = g.op("Expand", g.op("Reshape", "time", g.ints(1, 1, 1, 1)), g.ints(1, 1, h, w))
    flow = mask = extra = None
    for number, scale in enumerate((16, 8, 4, 2, 1)):
        if flow is None:
            flow, mask, extra = block(number, g.op("Concat", a, b, fa, fb, time, axis=1), None, scale)
            continue
        to_a, to_b = g.cut(flow, 1, 0, 2), g.cut(flow, 1, 2, 4)
        moved = [g.warp(x, f, h, w, "border") for x, f in ((a, to_a), (b, to_b), (fa, to_a), (fb, to_b))]
        change, mask, extra = block(number, g.op("Concat", *moved, time, mask, extra, axis=1), flow, scale)
        flow = g.op("Add", flow, change)

    flow, mask = (g.cut(g.cut(x, 2, 0, small[0]), 3, 0, small[1]) for x in (flow, mask))
    if small != large:
        ratio = np.array([large[1] / small[1], large[0] / small[0]] * 2, np.float32).reshape(1, 4, 1, 1)
        flow, mask = (g.op("Resize", x, "", "", g.ints(1, channels, *large), mode="linear",
                           coordinate_transformation_mode="half_pixel") for x, channels in ((flow, 4), (mask, 1)))
        flow = g.op("Mul", flow, g.f32(ratio))
    mask = g.op("Sigmoid", mask)
    a = g.warp(g.picture("large_a", bits), g.cut(flow, 1, 0, 2), *large, "border")
    b = g.warp(g.picture("large_b", bits), g.cut(flow, 1, 2, 4), *large, "border")
    g.to_picture(g.op("Add", b, g.op("Mul", g.op("Sub", a, b), mask)), "between", bits)
    return _finish(g, [("small_a", TensorProto.UINT8, [1, *small, 3]), ("small_b", TensorProto.UINT8, [1, *small, 3]),
                       ("large_a", TensorProto.UINT8, [1, *large, 3 * bits // 8]), ("large_b", TensorProto.UINT8, [1, *large, 3 * bits // 8]),
                       ("time", TensorProto.FLOAT, [1])], [("between", TensorProto.UINT8, [1, *large, 3 * bits // 8])])


# --- Face restoration (RestoreFormer) ------------------------------------------------

def faces(state: dict) -> bytes:
    """Rebuild one aligned 512 x 512 face, as 32-bit RGB from 0 to 1."""
    g = _MotionGraph(False)

    def norm(x, key):
        channels = state[f"{key}.weight"].size
        size = g.op("Shape", x)
        y = g.op("Reshape", x, g.ints(1, 32, -1))
        y = g.op("InstanceNormalization", y, g.f32(np.ones(32)), g.f32(np.zeros(32)), epsilon=1e-6)
        y = g.op("Mul", g.op("Reshape", y, size), g.f32(state[f"{key}.weight"].reshape(1, channels, 1, 1)))
        return g.op("Add", y, g.f32(state[f"{key}.bias"].reshape(1, channels, 1, 1)))

    def swish(x):
        return g.op("Mul", x, g.op("Sigmoid", x))

    def residual(x, key):
        y = g.conv(swish(norm(x, f"{key}.norm1")), state, f"{key}.conv1")
        y = g.conv(swish(norm(y, f"{key}.norm2")), state, f"{key}.conv2")
        if f"{key}.nin_shortcut.weight" in state:
            x = g.conv(x, state, f"{key}.nin_shortcut")
        return g.op("Add", x, y)

    def attention(x, key, guide=None):
        channels, heads = state[f"{key}.norm1.weight"].size, 8
        own = norm(x, f"{key}.norm1")
        query = own if guide is None else norm(guide, f"{key}.norm2")
        size = g.op("Shape", x)
        q, k, v = (g.op("Reshape", g.conv(y, state, f"{key}.{n}"), g.ints(1, heads, channels // heads, -1))
                   for y, n in ((query, "q"), (own, "k"), (own, "v")))
        q, v = (g.op("Transpose", y, perm=[0, 1, 3, 2]) for y in (q, v))
        weight = g.op("Mul", g.op("MatMul", q, k), g.f32((channels // heads) ** -0.5))
        y = g.op("MatMul", g.op("Softmax", weight, axis=3), v)
        y = g.op("Reshape", g.op("Transpose", y, perm=[0, 1, 3, 2]), size)
        return g.op("Add", x, g.conv(y, state, f"{key}.proj_out"))

    levels = 1 + max(int(k.split(".")[2]) for k in state if k.startswith("encoder.down."))
    x = g.op("Transpose", g.op("Sub", g.op("Mul", "face", g.f32(2)), g.f32(1)), perm=[0, 3, 1, 2])
    x = g.conv(x, state, "encoder.conv_in")
    for level in range(levels):
        for i in range(2):
            x = residual(x, f"encoder.down.{level}.block.{i}")
            if f"encoder.down.{level}.attn.{i}.q.weight" in state:
                x = attention(x, f"encoder.down.{level}.attn.{i}")
        if level < levels - 1:
            x = g.conv(x, state, f"encoder.down.{level}.downsample.conv", 2, [0, 0, 1, 1])
    x = level_guide = residual(x, "encoder.mid.block_1")
    x = middle_guide = residual(attention(x, "encoder.mid.attn_1"), "encoder.mid.block_2")
    x = g.conv(swish(norm(x, "encoder.norm_out")), state, "encoder.conv_out")
    x = g.conv(x, state, "quant_conv")

    # Replace every feature with the nearest entry from a dictionary of real faces.
    book = state["quantize.embedding.weight"]
    size = g.op("Shape", x)
    flat = g.op("Reshape", x, g.ints(book.shape[1], -1))
    distance = g.op("Sub", g.f32((book ** 2).sum(1)[:, None]), g.op("Mul", g.op("MatMul", g.f32(book), flat), g.f32(2)))
    nearest = g.op("ArgMin", distance, axis=0, keepdims=0)
    x = g.op("Reshape", g.op("Transpose", g.op("Gather", g.f32(book), nearest, axis=0), perm=[1, 0]), size)

    x = g.conv(g.conv(x, state, "post_quant_conv"), state, "decoder.conv_in")
    x = attention(residual(x, "decoder.mid.block_1"), "decoder.mid.attn_1", middle_guide)
    x = residual(x, "decoder.mid.block_2")
    for level in reversed(range(levels)):
        for i in range(3):
            x = residual(x, f"decoder.up.{level}.block.{i}")
            if f"decoder.up.{level}.attn.{i}.q.weight" in state:
                x = attention(x, f"decoder.up.{level}.attn.{i}", level_guide)
        if level:
            x = g.conv(g.nearest(x, 2), state, f"decoder.up.{level}.upsample.conv")
    x = g.conv(swish(norm(x, "decoder.norm_out")), state, "decoder.conv_out")
    x = g.op("Clip", g.op("Mul", g.op("Add", x, g.f32(1)), g.f32(0.5)), g.f32(0), g.f32(1))
    g.op_named("Transpose", "restored", x, perm=[0, 2, 3, 1])
    shape = [1, 512, 512, 3]
    return _finish(g, [("face", TensorProto.FLOAT, shape)], [("restored", TensorProto.FLOAT, shape)])
