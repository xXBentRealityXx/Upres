"""Installs what Upres needs into the current virtual environment.

Run by start.sh on Linux and macOS. Does nothing when everything is already in place. On Windows, the
installer and upres/components.py do this instead.
"""

import json
import subprocess
import sys
from pathlib import Path

from upres.components import MIN_DRIVER, nvidia_driver, runtime

ROOT = Path(__file__).resolve().parent
MARKER = Path(sys.prefix) / "upres-install.json"
RUNTIMES = {"cuda": "onnxruntime-gpu", "cpu": "onnxruntime"}


def pip(*args: str) -> None:
    subprocess.run([sys.executable, "-m", "pip", "--disable-pip-version-check", *args], check=True)


def check_ffmpeg() -> None:
    from upres import ffmpeg  # needs the components

    try:
        ffmpeg.tool("ffmpeg"), ffmpeg.tool("ffprobe")
    except ffmpeg.FFmpegError as e:
        sys.exit(str(e))


def main() -> None:
    if sys.version_info < (3, 11) or sys.maxsize < 2**32:
        sys.exit("Upres needs 64-bit Python 3.11 or newer.")
    if sys.platform == "win32":
        sys.exit("On Windows, use the installer (see README.md).")
    driver = nvidia_driver()
    kind = runtime(sys.platform, driver)
    if 0 < driver < MIN_DRIVER:
        print(f"Your NVIDIA driver is version {driver}. Update it to {MIN_DRIVER} or newer for full speed, "
              "then start Upres again.")
    wanted = {"kind": kind, "requirements": (ROOT / "pyproject.toml").read_text(encoding="utf-8")}
    try:
        current = json.loads(MARKER.read_text(encoding="utf-8")) == wanted
    except (OSError, ValueError):
        current = False
    if not current:
        size = " This downloads about 1.6 GB, once." if kind == "cuda" else ""
        print(f"Installing components for {kind}.{size}")
        # These packages overwrite each other's files, so only one may be present.
        others = [name for key, name in RUNTIMES.items() if key != kind]
        subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", *others], stderr=subprocess.DEVNULL)
        pip("install", "-e", f"{ROOT}[{kind}]")
        MARKER.write_text(json.dumps(wanted), encoding="utf-8")
    check_ffmpeg()


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError:
        sys.exit("Installation failed. The messages above say why. Check your internet connection and try again.")
