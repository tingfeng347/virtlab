"""Bounded replay cache, independent from the controller and sensor sampler."""

from collections import OrderedDict
from functools import lru_cache

import numpy as np
from PySide6.QtGui import QImage, QPixmap

from ..dependencies import model_source
from ..robots import RobotSession
from ..runs import make_world, nearest
from ..sensors import Camera, colorize
from ..storage import digest


def pixmap(rgb):
    a = np.ascontiguousarray(rgb, dtype=np.uint8)
    return QPixmap.fromImage(
        QImage(a.data, a.shape[1], a.shape[0], a.strides[0], QImage.Format_RGB888).copy()
    )


class Media:
    def __init__(self, project):
        self.project = project
        self.cameras = OrderedDict()
        self.worlds = OrderedDict()
        self.run = lru_cache(maxsize=8)(project.run)
        self.cache = OrderedDict()

    @staticmethod
    def _world_key(state, seed=0, standalone=False):
        return digest(
            [state["scene"], state["robot"], state["simulation"], state["protocol"], seed, standalone]
        )

    def reposition(self, world, previous, current, key):
        """Reuse the editor's native session only for resettable translations."""
        old = self._world_key(previous)
        if self.worlds.get(old) is not world or key not in ("cube", "bin"):
            return False
        scene = dict(previous["scene"])
        scene[key] = {**scene[key], "position": current["scene"][key]["position"]}
        new = self._world_key(current)
        if self._world_key({**previous, "scene": scene}) != new:
            return False
        # A replay requesting the old state must never see the edited model.
        del self.worlds[old]
        world.reset(scene=scene, seed=0)
        self.worlds[new] = world
        self.worlds.move_to_end(new)
        return True

    def world(self, state, seed=0, *, standalone=False):
        key = self._world_key(state, seed, standalone)
        if key not in self.worlds:
            robot = state["robot"]
            if robot and (standalone or robot["kind"] != "panda" or not robot["verified"]):
                w = RobotSession(model_source(self.project, robot).path, **robot["options"])
                if robot["kind"] == "go2" and robot["verified"]:
                    w.step(2.5)
            else:
                w = make_world(self.project, state, seed)
            if len(self.worlds) >= 4:
                self.worlds.popitem(last=False)
            self.worlds[key] = w
        self.worlds.move_to_end(key)
        return self.worlds[key]

    def render(self, model, frame, channel, width, height):
        try:
            return self._render(model, frame, channel, width, height)
        except (ValueError, RuntimeError, KeyError, OSError):
            raise
        except Exception as exc:
            # MuJoCo FatalError and driver-specific GL errors do not inherit
            # RuntimeError. Give every preview the same recoverable failure.
            raise RuntimeError(f"Camera: {exc}") from exc

    def _render(self, model, frame, channel, width, height):
        w, h = (
            min(int(model.vis.global_.offwidth), max(32, int(width))),
            min(int(model.vis.global_.offheight), max(32, int(height))),
        )
        key = id(model), w, h
        if key not in self.cameras:
            if len(self.cameras) >= 4:
                self.cameras.popitem(last=False)[1].close()
            self.cameras[key] = Camera(model, w, h)
        self.cameras.move_to_end(key)
        sensor = self.cameras[key]
        raw_view, _, raw_mode = channel.partition("_")
        view = raw_view if raw_view in ("viewport", "wrist", "overhead") else "camera"
        if view not in [model.camera(i).name for i in range(model.ncam)]:
            view = (
                "viewport" if any(model.camera(i).name == "viewport" for i in range(model.ncam)) else -1
            )
        mode = raw_mode or (channel if channel in ("depth", "segmentation") else "rgb")
        return pixmap(colorize(model, sensor.capture(frame, camera=view, channels=[mode]))[mode])

    def picture(self, rid, t, channel="viewport", width=480, height=320):
        if not rid:
            return QPixmap()
        data = self.run(rid)
        i = nearest(data["frames"], t)
        key = rid, i, channel, width, height
        if key not in self.cache:
            d = data["definition"]
            world = self.world(d["state"], d.get("seed", 0), standalone=data["kind"] == "robot")
            if len(self.cache) >= 50:
                self.cache.popitem(last=False)
            self.cache[key] = self.render(world.model, data["frames"][i], channel, width, height)
        self.cache.move_to_end(key)
        return self.cache[key]

    def close(self):
        for sensor in self.cameras.values():
            sensor.close()
        self.cameras.clear()
        self.worlds.clear()
        self.cache.clear()
        self.run.cache_clear()
