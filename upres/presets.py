"""Settings saved under a name."""

from __future__ import annotations

import json

from . import components
from .pipeline import Settings, SettingsError

# These belong to one video, not to a kind of video.
_PER_VIDEO = {"corners", "start", "end", "device", "tile", "turn", "crop", "parts", "sound"}

# Starting points. Whatever they leave out has its default value, except the file format.
READY_MADE = {
    "DVD or old TV recording": {"model": "general", "size": "1080p", "deblock": 0.3, "ai_deinterlace": True},
    "Old film": {"model": "general", "size": "1080p", "ai_denoise": 0.6, "dust": 0.6, "scratches": 0.5, "denoise": 0.3, "auto_color": 0.6, "stabilize": 0.3},
    "Video tape": {"model": "general", "size": "1080p", "ai_deinterlace": True, "ai_denoise": 0.7, "dust": 0.3, "denoise": 0.4, "auto_color": 0.6, "hiss": 0.5, "hum": True},
    "Phone video": {"model": "general", "size": "2160p", "original": 0.2, "stabilize": 0.4, "hiss": 0.3, "level": 0.3},
    "Cartoon or anime": {"model": "animation", "size": "2160p", "deblock": 0.3},
    "Filmed off a screen": {"model": "general", "size": "1080p", "ghosting": True, "banding": 0.6, "screen_color": 1.0, "echo": 0.3, "hiss": 0.3, "screen": True},
}


def _file():
    return components.data_dir() / "presets.json"


def _own() -> dict[str, dict]:
    try:
        found = json.loads(_file().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return {str(k): v for k, v in found.items() if isinstance(v, dict)} if isinstance(found, dict) else {}


def _write(presets: dict) -> None:
    components.write_safely(_file(), json.dumps(presets, indent=1, ensure_ascii=False))


def everything() -> list[dict]:
    """All presets. ``screen`` says that the video was filmed off a screen."""
    return [{"name": name, "own": own, "screen": bool(settings.get("screen")),
             "settings": {k: v for k, v in settings.items() if k != "screen"}}
            for own, group in ((False, READY_MADE), (True, dict(sorted(_own().items(), key=lambda p: p[0].lower()))))
            for name, settings in group.items()]


def find(name: str) -> dict:
    for preset in reversed(everything()):
        if preset["name"].lower() == name.strip().lower():
            return preset
    raise SettingsError(f"There is no preset named {name}. The presets are: {', '.join(p['name'] for p in everything())}")


def save(name: str, settings: dict, screen: bool = False) -> None:
    name = " ".join(name.split())
    if not 0 < len(name) <= 60:
        raise SettingsError("Give the preset a name of up to 60 letters")
    if name.lower() in (n.lower() for n in READY_MADE):
        raise SettingsError(f"{name} is a ready-made preset. Choose another name.")
    kept = {k: v for k, v in settings.items() if k not in _PER_VIDEO}
    Settings.parse(kept)
    own = {k: v for k, v in _own().items() if k.lower() != name.lower()}
    _write({**own, name: {**kept, **({"screen": True} if screen else {})}})


def delete(name: str) -> None:
    _write({k: v for k, v in _own().items() if k != name})
