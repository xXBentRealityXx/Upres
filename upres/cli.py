"""Command line entry point."""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

from . import __version__


def _strength(text: str) -> float:
    value = float(text)
    if not 0 <= value <= 1:
        raise argparse.ArgumentTypeError("must be between 0 and 1")
    return value


def _offset(text: str) -> float:
    value = float(text)
    if not -1 <= value <= 1:
        raise argparse.ArgumentTypeError("must be between -1 and 1")
    return value


def _seconds(text: str) -> float:
    total = 0.0
    for part in text.split(":"):
        total = total * 60 + float(part)
    return total


def build_parser(only_given: bool = False) -> argparse.ArgumentParser:
    """With ``only_given`` the result has no defaults, which tells apart what the user typed."""
    parser = argparse.ArgumentParser(prog="upres", description="AI video upscaling and restoration.")
    parser.add_argument("--version", action="version", version=f"Upres {__version__}")
    commands = parser.add_subparsers(dest="command", metavar="command")

    ui = commands.add_parser("ui", help="open the app (the default)")
    ui.add_argument("--port", type=int, default=7860)
    ui.add_argument("--no-browser", action="store_true", help="do not open a browser window")

    run = commands.add_parser("run", help="process videos from the command line",
                              formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    run.add_argument("input", nargs="+", help="video files, or folders of them")
    run.add_argument("--preset", default="", help="start from saved settings; other options change them")
    run.add_argument("-o", "--output", help="output file, or a folder when there are several inputs")
    run.add_argument("--auto", action="store_true", help="measure each video and choose cleanup settings")
    run.add_argument("--model", default="general", help="see 'upres info' for the list; 'none' skips AI")
    run.add_argument("--size", default="2x", help="1x (clean only), 2x, 4x, 1080p, 1440p, 2160p, ...")
    run.add_argument("--ai-denoise", type=_strength, default=0.5, help="noise removal by the General model")
    run.add_argument("--original", type=_strength, default=0.0, help="amount of original picture mixed back in")
    run.add_argument("--deinterlace", default="auto", choices=["auto", "off", "on", "double", "telecine"])
    run.add_argument("--ai-deinterlace", action="store_true", help="rebuild the missing lines of interlaced video with AI")
    run.add_argument("--deblock", type=_strength, default=0.0, help="remove compression blocks")
    run.add_argument("--ghosting", action="store_true", help="remove trails and double images")
    run.add_argument("--dust", type=_strength, default=0.0, help="remove dust, hairs and dropouts from film and tape")
    run.add_argument("--scratches", type=_strength, default=0.0, help="remove upright scratches from film")
    run.add_argument("--denoise", type=_strength, default=0.0, help="motion-compensated noise reduction")
    run.add_argument("--flicker", type=_strength, default=0.4, help="steady AI texture between frames")
    run.add_argument("--auto-color", type=_strength, default=0.0, help="fix greyed blacks, faded reds and tints")
    run.add_argument("--blacks", type=_strength, default=0.0, help="deepen grey blacks to true black")
    run.add_argument("--reds", type=_strength, default=0.0, help="restore faded reds")
    run.add_argument("--brightness", type=_offset, default=0.0, help="-1 to 1, like the next three")
    run.add_argument("--contrast", type=_offset, default=0.0)
    run.add_argument("--saturation", type=_offset, default=0.0)
    run.add_argument("--warmth", type=_offset, default=0.0)
    run.add_argument("--faces", type=_strength, default=0.0, help="rebuild small or blurry faces")
    run.add_argument("--stabilize", type=_strength, default=0.0, help="steady a shaky camera; crops the edges")
    run.add_argument("--fps", default="source", choices=["source", "2x", "4x", "24", "25", "30", "50", "60", "120"],
                     help="output frame rate; new frames are drawn by AI")
    run.add_argument("--slow", type=int, default=1, choices=[1, 2, 4, 8], help="slow motion factor")
    run.add_argument("--hiss", type=_strength, default=0.0, help="reduce background noise in the sound")
    run.add_argument("--hum", action="store_true", help="remove mains hum from the sound")
    run.add_argument("--level", type=_strength, default=0.0, help="even out quiet and loud passages")
    run.add_argument("--echo", type=_strength, default=0.0, help="reduce the sound of the room")
    run.add_argument("--sound", metavar="FILE", default="", help="use the sound of this file instead: a better recording of the same sound, "
                     "or the film itself. It is lined up by itself")
    run.add_argument("--corners", default="", help="straighten a filmed screen: 'auto', or x,y of its four corners "
                     "clockwise from the top left, as fractions of the picture")
    run.add_argument("--shape", default="auto", help="proportions of that screen: auto, 4:3, 16:9, 1.85:1, 2:1, 2.39:1")
    run.add_argument("--no-follow", dest="follow", action="store_false", help="the camera stood still, do not track it")
    run.add_argument("--match", metavar="PICTURE@TIME", default="", help="take the colors from a good picture of one moment, "
                     "and say about when that is, such as frame.png@1:23")
    run.add_argument("--match-trailer", metavar="VIDEO", default="", help="take the colors from the scenes that a trailer or clip in good quality "
                     "shares with the video")
    run.add_argument("--match-strength", type=_strength, default=1.0, help="how far to go towards that picture")
    run.add_argument("--room-light", type=_offset, default=0.0, help="with --screen-color: from -1 to 1, take less or more light away than was measured")
    run.add_argument("--edges", type=_offset, default=0.0, help="brighter or darker edges, from -1 to 1")
    run.add_argument("--banding", type=_strength, default=0.0, help="even out flicker and rolling bands")
    run.add_argument("--screen-color", type=_strength, default=0.0, help="give a filmed screen its blacks and colors back")
    run.add_argument("--sharpen", type=_strength, default=0.0)
    run.add_argument("--grain", type=_strength, default=0.0)
    run.add_argument("--codec", default="h265", choices=["h265", "h264", "av1", "prores", "ffv1"])
    run.add_argument("--quality", default="high", choices=["best", "high", "smaller"])
    run.add_argument("--depth", default="auto", choices=["auto", "8", "10"])
    run.add_argument("--hdr", default="off", choices=["off", "standard", "400", "600", "1000"],
                     help="turn standard video into HDR10 with highlights up to this many nits, or HDR video into standard")
    run.add_argument("--software", action="store_true", help="do not use the GPU's video encoder")
    run.add_argument("--device", default="auto", help="auto, cuda, directml, coreml or cpu")
    run.add_argument("--tile", type=int, default=0, help="tile size in pixels, 0 for automatic")
    run.add_argument("--turn", type=int, default=0, choices=[0, 90, 180, 270], help="turn the picture clockwise")
    run.add_argument("--crop", default="", help="what to keep: 'auto' removes black bars, or left,top,right,bottom as parts of 1")
    run.add_argument("--keep", action="append", metavar="FROM-TO", help="keep only this stretch, such as 0:10-1:25; repeat it for more")
    run.add_argument("--join", action="store_true", help="put all inputs into one video, in the order given")
    run.add_argument("--start", type=_seconds, default=0.0, help="start time, as seconds or h:mm:ss")
    run.add_argument("--end", type=_seconds, default=0.0, help="end time")
    run.add_argument("--overwrite", action="store_true", help="replace the output if it exists")

    if only_given:
        for action in run._actions:
            action.default = argparse.SUPPRESS

    commands.add_parser("info", help="show devices, encoders and models")
    bench = commands.add_parser("bench", help="measure how fast each AI model runs on this computer")
    bench.add_argument("--size", default="1920x1080", help="source frame size")
    bench.add_argument("--seconds", type=float, default=4.0, help="time to spend on each model")
    bench.add_argument("--retest", action="store_true", help="find the fastest way to run each model again")
    bench.add_argument("--only", nargs="+", metavar="NAME", help="measure only these, such as: video fps faces")
    return parser


def _show_info() -> int:
    from . import engine, ffmpeg, models

    print("Devices:")
    for device in engine.available_devices():
        print(f"  {device['id']:10} {device['name']}")
    if engine.device_problem():
        print(f"  Warning: {engine.device_problem()}")
    print("Encoders:")
    for codec in ffmpeg.CODECS.values():
        print(f"  {codec.id:10} {ffmpeg.choose_encoder(codec, True)}")
    print("Models:")
    for model in models.available().values():
        state = "installed" if models.weights_ready(model) else f"{model.megabytes} MB download"
        print(f"  {model.id:17} {model.summary} ({state})")
    for name, files in (("ai-deinterlace", (models.LINES,)), ("faces", (models.FACES, models.FACE_FINDER)), ("fps", (models.INTERPOLATION,))):
        state = "installed" if models.downloaded(*files) else f"{sum(f.megabytes for f in files)} MB download"
        print(f"  --{name:15} Used by that option ({state})")
    return 0


def _bench(args) -> int:
    import time

    import cv2
    import numpy as np

    from . import deinterlace, engine, faces, faster, models, motion, video_model

    width, height = map(int, args.size.lower().split("x"))
    noise = np.random.default_rng(0).integers(0, 256, (height, width, 3), np.uint8)
    frame = cv2.GaussianBlur(noise, (0, 0), 2)
    print(f"Device: {engine.available_devices()[0]['name']}")
    if engine.device_problem():
        print(f"Warning: {engine.device_problem()}")
    print(f"Source: {width} x {height}, 2x output. AI step only, encoding not included.")
    full = False
    if args.retest:
        faster.forget()

    def measure(name: str, start):
        nonlocal full
        if args.only and name not in args.only:
            return
        engine.forget_networks()
        faster.used.clear()
        try:
            work, device = start()
            work()  # the first run includes one-time setup
            began, count = time.perf_counter(), 0
            while (elapsed := time.perf_counter() - began) < args.seconds:
                count += work()
            rate, memory = count / elapsed, engine.graphics_memory() if device == "cuda" else None
            note = f"{device}, {memory[0]:.1f} of {memory[1]:.0f} GB in use" if memory else device
            full |= bool(memory) and memory[0] > 0.93 * memory[1]
            print(f"  {name:17} {rate:7.2f} fps   1 minute of 24 fps video takes {1440 / rate / 60:.1f} min"
                  f"   ({note})", flush=True)
            for part in faster.used:
                if found := faster.describe(part):
                    print(f"  {'':17} {part + ': ' if len(faster.used) > 1 else ''}{found}", flush=True)
        except Exception as e:
            print(f"  {name:17} failed: {e}")

    def upscale(model):
        network = engine.get_upscaler(model.id, scale=2, denoise=1.0, bits=8, device="auto", tile=0)
        stream, group = network.stream(), video_model.GROUP if model.temporal else 1
        # A slowly moving picture, because the Video model works out motion too.
        frames = [np.roll(frame, 2 * i, axis=1) for i in range(group)]
        for f in frames[:video_model.AHEAD if model.temporal else 0]:
            stream.push(f)
        return (lambda: len([out for f in frames for out in stream.push(f)])), network.device

    def interpolate():
        network, moved = motion.get_interpolator(8, "auto"), np.roll(frame, 6, axis=1)
        large = [cv2.resize(f, (2 * width, 2 * height)) for f in (frame, moved)]
        return (lambda: network(frame, moved, *large, 0.5) is not None), network.device

    def restore():
        network, face = faces.get_network("auto"), np.full((faces.SIDE, faces.SIDE, 3), 0.5, np.float32)
        return (lambda: network(face) is not None), network.device

    def rebuild_lines():
        network = deinterlace.get_network("auto")
        fields = [deinterlace.draw(cv2.resize(np.roll(frame, 3 * i, axis=1), (720, 576)), i % 2 == 0, network) for i in range(5)]

        def work():
            deinterlace.draw(np.uint8(fields[2][..., :3] * 255), True, network)
            deinterlace.combine(fields, True, network)
            return 1
        return work, network.device

    for model in models.available().values():
        measure(model.id, lambda: upscale(model))
    measure("fps", interpolate)
    measure("faces", restore)
    measure("lines", rebuild_lines)
    if not args.only or "reading" in args.only:
        _bench_reading()
    print("fps draws new frames, faces is per face, and lines rebuilds interlaced 720 x 576 video.")
    if full:
        print("Video memory is nearly full, which makes everything slower. Close other programs that use the GPU.")
    return 0


def _bench_reading():
    """How fast 4K video is read, by the processor and by the graphics card."""
    import tempfile

    from . import ffmpeg

    with tempfile.TemporaryDirectory(prefix="upres-") as folder:
        clip = Path(folder) / "4k.mp4"
        try:
            encoder = ffmpeg.choose_encoder(ffmpeg.CODECS["h265"], True)
            ffmpeg.run(["-v", "error", "-f", "lavfi", "-i", "testsrc2=s=3840x2160:r=30:d=6,noise=alls=10:allf=t,format=yuv420p10le", "-c:v", encoder,
                        "-b:v", "50M", *(["-preset", "ultrafast", "-pix_fmt", "yuv420p10le"] if encoder == "libx265" else ["-pix_fmt", "p010le"]), str(clip)])
            rates = ffmpeg.compare_reading(ffmpeg.probe(str(clip)), 90)
        except (ffmpeg.FFmpegError, ValueError) as e:
            return print(f"  reading 4K        failed: {e}")
    print("  reading 4K        " + ", ".join(f"{card or 'processor'} {rate:.0f} fps" for card, rate in rates.items())
          + ("" if len(rates) > 1 else ", no graphics card could do it"), flush=True)


def _run(args, argv: list[str] | None) -> int:
    from . import batch, edit, ffmpeg, match, pipeline, presets, screen, soundtrack
    from .analyze import analyze

    output = Path(args.output) if args.output else None
    try:
        sources, skipped = batch.find_videos(args.input)
        preset = presets.find(args.preset) if args.preset else None
    except ValueError as e:
        print(e, file=sys.stderr)
        return 1
    many = len(sources) > 1
    if skipped:
        print(f"Leaving out {skipped} videos that Upres made")
    names = ("model size ai_denoise original deinterlace ai_deinterlace deblock ghosting dust scratches denoise flicker sharpen grain codec quality "
             "auto_color blacks reds brightness contrast saturation warmth "
             "faces stabilize fps slow hiss hum level echo corners shape follow banding screen_color room_light edges match_strength "
             "depth hdr device tile start end turn crop").split()
    options = {name: getattr(args, name) for name in names} | {"hardware": not args.software}
    if preset:
        given = vars(build_parser(only_given=True).parse_args(argv))
        options |= {k: v for k, v in preset["settings"].items() if k not in given and not (k == "hardware" and args.software)
                    and not (args.sound and k in ("hiss", "hum", "echo", "level"))}     # they are meant for the old sound
        if preset["screen"] and not args.corners:
            args.corners = "auto"
    try:
        kept = [[_seconds(end) for end in part.split("-")] + [{}] for part in args.keep or []]
        if any(len(part) != 3 for part in kept):
            raise ValueError
    except ValueError:
        print("Write --keep as two times with a dash between them, such as 0:10-1:25", file=sys.stderr)
        return 1
    if kept:
        options["parts"] = json.dumps(kept)
    failures, clips, latest = 0, [], []

    def show(p):
        if p.message == "Processing":
            eta = f"{int(p.eta // 60)}:{int(p.eta % 60):02d}" if p.eta is not None else "?"
            text = f"{p.done}/{p.total} frames  {p.done * 100 // p.total}%  {p.fps:.1f} fps  {eta} left"
        else:
            text = p.message
        print(f"\r{text:<70}", end="", file=sys.stderr, flush=True)
        latest[:] = p.steps or latest

    def export(source: str, made_from, settings):
        """``made_from`` is one video or a list of clips."""
        joined = isinstance(made_from, list)
        if output is None:
            target = pipeline.default_target(source, settings, joined=joined)
        elif (many and not joined) or output.is_dir():
            target = pipeline.default_target(source, settings, output, joined)
        else:
            target = output
        if target.suffix.lower() not in (".mp4", ".mkv", ".mov"):
            raise pipeline.SettingsError("The output name must end in .mp4, .mkv or .mov")
        if target.exists() and not args.overwrite:
            raise pipeline.SettingsError(f"{target} already exists. Use --overwrite to replace it.")
        pipeline.process(made_from, target, settings, on_progress=show)
        print(file=sys.stderr)
        if latest:
            print(pipeline.describe(latest), file=sys.stderr)
        print(target)

    for source in map(str, sources):
        try:
            original = ffmpeg.probe(source)
            chosen = dict(options)
            if original.hdr and (args.screen_color or args.match or args.match_trailer or preset and preset["settings"].get("screen_color")):
                chosen["hdr"] = "standard"      # not possible otherwise
            if chosen["crop"] == "auto":
                chosen["crop"] = edit.find_bars(ffmpeg.framed(original, chosen["turn"], standard=chosen["hdr"] == "standard"))
            info = ffmpeg.framed(original, chosen["turn"], chosen["crop"], chosen["hdr"] == "standard")
            if args.corners == "auto":
                marks = screen.find(info, args.start or info.duration / 3)
                if not marks:
                    raise pipeline.SettingsError("No screen was found. Give its corners with --corners.")
                chosen["corners"] = str(marks)
                print(f"{Path(source).name}: screen at {marks}")
            if args.auto:
                result = analyze(info, chosen["corners"], args.shape)
                print(f"{Path(source).name}: {', '.join(result['findings'])}")
                chosen |= {k: v for k, v in result["settings"].items() if k != "size"}
            settings = pipeline.Settings.parse(chosen)
            if args.sound:
                track = soundtrack.find(original, str(Path(args.sound).resolve()))
                print(f"{Path(source).name}: the other sound fits {sum(p.end - p.start for p in track.pieces):.0f} of {original.duration:.0f} s")
                settings = pipeline.Settings.parse(dataclasses.asdict(settings) | {"sound": str(track)})
            if args.match and args.match_trailer:
                raise pipeline.SettingsError("Use either --match or --match-trailer")
            if args.match:
                picture, _, moment = args.match.rpartition("@")
                try:
                    time_ = _seconds(moment)
                except ValueError:
                    raise pipeline.SettingsError("Write --match as a picture and a time, such as frame.png@1:23") from None
                pairs, time_ = pipeline.match_picture(original, settings, match.read(picture), time_)
                print(f"{Path(source).name}: found that picture at {time_:.2f} s")
                settings = pipeline.Settings.parse(dataclasses.asdict(settings) | {"match": str(match.fit(pairs))})
            if args.match_trailer:
                pairs, times = pipeline.match_video(original, settings, args.match_trailer)
                print(f"{Path(source).name}: found {len(times)} scene{'s' * (len(times) != 1)} of the trailer, at {', '.join(f'{t:.1f}' for t in sorted(times))} s")
                settings = pipeline.Settings.parse(dataclasses.asdict(settings) | {"match": str(match.fit(pairs))})
            if args.join:
                clips.append(edit.Clip(original, settings))
                if len(clips) == len(sources):
                    export(str(sources[0]), clips, clips[0].settings)
            else:
                export(source, original, settings)
        except KeyboardInterrupt:
            print("\nStopped. Run the same command again to carry on, or delete the .part folder next to the output.", file=sys.stderr)
            return 130
        except Exception as e:
            failures += 1
            print(f"\n{source}: {e}", file=sys.stderr)
            if args.join:
                break
    return 1 if failures else 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "info":
        return _show_info()
    if args.command == "bench":
        return _bench(args)
    if args.command == "run":
        return _run(args, argv)
    from .server import serve

    return serve(port=getattr(args, "port", 7860), open_browser=not getattr(args, "no_browser", False))
