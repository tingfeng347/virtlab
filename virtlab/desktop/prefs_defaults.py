"""Settings schema shared with the desktop. Neither secrets nor project data live here."""

from virtlab.access import default_grants
from virtlab.project import DEFAULT_SIM


def defaults() -> dict:
    return {
        "theme": "dark",
        "accent": "#F78721",
        "lang": "zh",
        "scale": 100,
        "density": "normal",
        "tips": True,
        "startup": "recent",
        "project_dir": "~/VirtLab",
        "autosave": True,
        "save_minutes": 5,
        "backups": 10,
        "restore_layout": True,
        "confirm_exit": True,
        "background_training": True,
        "shortcuts": {
            "play": "Space",
            "step": ".",
            "focus": "F",
            "move": "G",
            "rotate": "R",
            "scale": "S",
            "agent": "Ctrl+J",
        },
        "simulation": DEFAULT_SIM.copy(),
        "speed": 1.0,
        "checkpoints": True,
        "interval": 1.0,
        "collisions": False,
        "device": "auto",
        "quality": "high",
        "resolution": 100,
        "msaa": 4,
        "vsync": True,
        "shadows": True,
        "ao": False,
        "grid": True,
        "provider": "cloud",
        "endpoint": "",
        "models": {"modeler": "general", "robot": "vision", "researcher": "reasoning"},
        "confirm_tools": True,
        "plugins": default_grants(),
        "extensions": {},
    }
