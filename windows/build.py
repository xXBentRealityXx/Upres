"""Builds the Windows installer. Runs on Linux with: apt install nsis g++-mingw-w64-x86-64 librsvg2-bin

    python3 windows/build.py        writes windows/build/Upres-Setup-<version>.exe
"""

import hashlib
import json
import re
import shutil
import struct
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BUILD = HERE / "build"
CACHE = BUILD / "downloads"
FILES = BUILD / "files"
VERSION = re.search(r'"(.+)"', (ROOT / "upres/__init__.py").read_text().split("__version__")[1])[1]
PYTHON = "3.13"
RUNTIMES = {"cuda": "onnxruntime-gpu[cuda,cudnn]==1.32.0", "directml": "onnxruntime-directml>=1.24",
            "tensorrt": "onnxruntime-ep-nv-tensorrt-rtx-cu13==0.5.1"}
FFMPEG = "https://github.com/GyanD/codexffmpeg/releases/download/8.1/ffmpeg-8.1-essentials_build.zip"
UNUSED = {"sympy", "mpmath"}  # listed by ONNX Runtime for its developer tools only
NUGET = "https://api.nuget.org/v3-flatcontainer"


def download(url: str, sha256: str = "") -> Path:
    target = CACHE / url.rsplit("/", 1)[1]
    if not target.exists():
        print("Downloading", target.name)
        with urllib.request.urlopen(url, timeout=60) as response, target.with_suffix(".part").open("wb") as out:
            shutil.copyfileobj(response, out, 1 << 20)
        target.with_suffix(".part").rename(target)
    if sha256 and digest(target) != sha256:
        target.unlink()
        sys.exit(f"{target.name} does not match its checksum")
    return target


def digest(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def nuget(name: str, prefix: str = "") -> Path:
    """The newest release of a NuGet package."""
    versions = json.load(urllib.request.urlopen(f"{NUGET}/{name}/index.json", timeout=60))["versions"]
    newest = max((v for v in versions if v.startswith(prefix) and v.replace(".", "").isdigit()),
                 key=lambda v: [int(n) for n in v.split(".")])
    return download(f"{NUGET}/{name}/{newest}/{name}.{newest}.nupkg")


def resolve(*requirements: str) -> list[dict]:
    """Exact Windows packages that satisfy the requirements, with checksums."""
    report = BUILD / "report.json"
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--dry-run", "--ignore-installed", "--report", str(report),
                    "--only-binary=:all:", "--platform", "win_amd64", "--python-version", PYTHON, "--target", str(BUILD / "unused"),
                    *requirements], check=True)
    found = []
    for item in json.loads(report.read_text())["install"]:
        source = item["download_info"]
        found.append({"name": item["metadata"]["name"].lower(), "url": source["url"],
                      "sha256": source["archive_info"]["hashes"]["sha256"]})
    return [f for f in found if f["name"] not in UNUSED]


def size(url: str) -> int:
    with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60) as response:
        return int(response.headers["Content-Length"])


def add_python() -> dict:
    """Python, the small packages and Upres itself. Returns what is left for the first start to download."""
    # Newer versions of NumPy wait until somebody has tried them on Windows.
    base = resolve("numpy>=2.0,<2.6", "opencv-python-headless>=5.1", "onnx>=1.17", "flatbuffers", "packaging", "certifi")
    pins = [Path(b["url"]).name.split("-")[0].replace("_", "-") + "==" + Path(b["url"]).name.split("-")[1] for b in base]
    bundled = {b["name"] for b in base}
    components = {}
    for kind, requirement in RUNTIMES.items():
        components[kind] = [{k: f[k] for k in ("url", "sha256")} | {"size": size(f["url"])}
                            for f in resolve(requirement, *pins) if f["name"] not in bundled]
    archive = download(FFMPEG)
    with zipfile.ZipFile(archive) as zipped:
        only = [n for n in zipped.namelist() if n.endswith(("/ffmpeg.exe", "/ffprobe.exe", "/LICENSE"))]
    components["ffmpeg"] = [{"url": FFMPEG, "sha256": digest(archive), "size": archive.stat().st_size, "only": only}]

    python = FILES / "python"
    with zipfile.ZipFile(nuget("python", PYTHON + ".")) as zipped:
        for name in zipped.namelist():
            if name.startswith("tools/") and not name.startswith(("tools/include/", "tools/libs/", "tools/pythonw.exe")):
                target = python / name.removeprefix("tools/")
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(zipped.read(name))
    packages = python / "Lib/site-packages"
    for path in packages.glob("pip*"):
        shutil.rmtree(path)
    for item in base:
        with zipfile.ZipFile(download(item["url"], item["sha256"])) as zipped:
            if any(".data/" in name for name in zipped.namelist() if "/scripts/" not in name):
                sys.exit(f"{item['name']} needs a real installation")
            zipped.extractall(packages)
    for unused in ["Lib/ensurepip", "Lib/idlelib", "Lib/tkinter", "Lib/turtledemo", "Lib/pydoc_data", "Lib/test",
                   "Lib/site-packages/onnx/backend/test/data", "Lib/site-packages/cv2/opencv_videoio_ffmpeg*",
                   "Lib/site-packages/numpy/**/tests"]:
        for path in list(python.glob(unused)):
            shutil.rmtree(path) if path.is_dir() else path.unlink()
    shutil.copytree(ROOT / "upres", packages / "upres", ignore=shutil.ignore_patterns("__pycache__"))
    (packages / "upres/components.json").write_text(json.dumps(components, indent=1))
    return components


def icon() -> None:
    images = []
    for width in (16, 20, 24, 32, 40, 48, 64, 256):
        images.append((width, subprocess.run(["rsvg-convert", "-w", str(width), "-h", str(width), str(ROOT / "upres/static/icon.svg")],
                                             check=True, capture_output=True).stdout))
    offset = 6 + 16 * len(images)
    header, body = struct.pack("<HHH", 0, 1, len(images)), b""
    for width, png in images:
        header += struct.pack("<BBBBHHII", width % 256, width % 256, 0, 0, 1, 32, len(png), offset + len(body))
        body += png
    (BUILD / "upres.ico").write_bytes(header + body)


def program() -> None:
    sdk = BUILD / "webview2"
    with zipfile.ZipFile(nuget("microsoft.web.webview2")) as zipped:
        for name in ("build/native/include/WebView2.h", "build/native/x64/WebView2Loader.dll", "LICENSE.txt"):
            zipped.extract(name, sdk)
    include = sdk / "build/native/include"
    (include / "EventToken.h").write_text("#include <eventtoken.h>\n")  # MinGW spells it in lower case
    sys.path.insert(0, str(ROOT))
    source = (ROOT / "upres/batch.py").read_text()
    extensions = sorted(re.findall(r'"(\.\w+)"', source[source.index("VIDEO_EXTENSIONS"):source.index("LIMIT")]))
    sounds = [".m4a", ".mp3", ".wav", ".flac", ".aac", ".ogg", ".opus", ".wma", ".ac3", ".eac3", ".dts", ".mka"]
    (include / "patterns.h").write_text("".join(f'#define {name}_PATTERNS L"{";".join("*" + e for e in chosen)}"\n'
                                                for name, chosen in (("VIDEO", extensions), ("SOUND", sounds + extensions))))
    (BUILD / "types.nsh").write_text("".join(f'WriteRegStr HKCU "${{OPENWITH}}\\SupportedTypes" "{e}" ""\n' for e in extensions))
    loader = sdk / "build/native/x64/WebView2Loader.dll"
    for name in ("upres.rc", "upres.manifest"):
        shutil.copy(HERE / name, BUILD)
    subprocess.run(["x86_64-w64-mingw32-windres", f"-DVERSION_COMMAS={VERSION.replace('.', ',')},0",
                    f'-DVERSION_TEXT=\\"{VERSION}\\"', "upres.rc", "resources.o"], check=True, cwd=BUILD)
    subprocess.run(["x86_64-w64-mingw32-g++", "-std=c++17", "-O2", "-s", "-municode", "-mwindows", "-static", "-Wall", "-Wno-unknown-pragmas",
                    "-D_WIN32_WINNT=0x0A00", "-DWINVER=0x0A00", "-DNOMINMAX", "-isystem", str(include), "-include", str(include / "patterns.h"),
                    str(HERE / "upres.cpp"), str(BUILD / "resources.o"), str(loader),
                    "-lole32", "-lpowrprof", "-luuid", "-lshell32", "-lshlwapi", "-ladvapi32", "-ldwmapi", "-lgdi32",
                    "-o", str(FILES / "Upres.exe")], check=True)
    shutil.copy(loader, FILES)
    shutil.copy(sdk / "LICENSE.txt", FILES / "WebView2-license.txt")
    (FILES / "upres-cli.cmd").write_bytes(b'@"%~dp0python\\python.exe" -I -X utf8 -m upres %*\r\n')


def main() -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(FILES, ignore_errors=True)
    FILES.mkdir()
    icon()
    program()
    components = add_python()
    total = sum(f["size"] for kind in ("cuda", "tensorrt", "ffmpeg") for f in components[kind])
    output = BUILD / f"Upres-Setup-{VERSION}.exe"
    subprocess.run(["makensis", "-V2", f"-DVERSION={VERSION}", f"-DFILES={FILES}", f"-DOUTPUT={output}",
                    f"-DDOWNLOAD={total / 1e9:.1f} GB", str(HERE / "installer.nsi")], check=True)
    print(f"{output}  {output.stat().st_size / 1e6:.0f} MB, then {total / 1e9:.2f} GB on first start")


if __name__ == "__main__":
    main()
