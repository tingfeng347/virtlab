"""Qt viewport's independent MuJoCo render pass. Never changes simulation state."""

from __future__ import annotations

import copy
import math

import mujoco as mj
import numpy as np
from PIL import Image, ImageFilter
from PySide6.QtCore import QPointF

from ..sensors import replay


class Projection:
    """Bidirectional projection shared by picking, labels and transform handles."""

    def __init__(self, camera, width, height):
        self.position = camera.pos.astype(float)
        self.forward = camera.forward.astype(float)
        self.up = camera.up.astype(float)
        self.right = np.cross(self.forward, self.up)
        self.half = QPointF(width / 2, height / 2)
        self.ortho = bool(camera.orthographic)
        self.scale = (height / (2 * camera.frustum_top)) * (1 if self.ortho else camera.frustum_near)

    def point(self, world):
        v = np.subtract(world, self.position)
        depth = v @ self.forward
        if depth <= 1e-6:
            return None
        scale = self.scale if self.ortho else self.scale / depth
        return self.half + QPointF(float(v @ self.right), -float(v @ self.up)) * scale

    def ray(self, pixel):
        p = (QPointF(pixel) - self.half) / self.scale
        offset = self.right * p.x() - self.up * p.y()
        if self.ortho:
            return self.position + offset, self.forward
        return self.position, self.forward + offset

    def on_plane(self, pixel, z):
        start, direction = self.ray(pixel)
        if abs(direction[2]) < 1e-5:
            return None
        depth = (z - start[2]) / direction[2]
        return start + depth * direction if depth > 0 else None


def default_view(model, data):
    """Start on the studio camera, with a freely orbitable orbit target."""
    cam = mj.MjvCamera()
    mj.mjv_defaultFreeCamera(model, cam)
    index = mj.mj_name2id(model, mj.mjtObj.mjOBJ_CAMERA, "viewport")
    if index >= 0:
        origin = data.cam_xpos[index]
        forward = -data.cam_xmat[index].reshape(3, 3)[:, 2]
        cam.distance = max(0.01, float((model.stat.center - origin) @ forward))
        cam.lookat[:] = origin + forward * cam.distance
        cam.azimuth = math.degrees(math.atan2(forward[1], forward[0]))
        cam.elevation = math.degrees(math.asin(np.clip(forward[2], -1, 1)))
    return {
        "target": cam.lookat.tolist(),
        "distance": cam.distance,
        "azimuth": cam.azimuth,
        "elevation": cam.elevation,
        "ortho": False,
        "style": "solid",
    }


def view_camera(view):
    camera = mj.MjvCamera()
    camera.lookat[:] = view["target"]
    camera.distance = view["distance"]
    camera.elevation = view["elevation"]
    camera.azimuth = view["azimuth"]
    camera.orthographic = bool(view["ortho"])
    return camera


def _occlusion(image, depth):
    """Low resolution screen-space shading from symmetric depth differences.

    Pairs on flat surfaces cancel. A range gate rejects silhouettes against
    distant geometry. This pass only affects the observer window.
    """
    h, w = image.shape[:2]
    z = depth[::3, ::3]
    occlusion = np.zeros_like(z)
    for dx, dy in ((0, 1), (1, 0), (2, 2), (2, -2), (0, 5), (5, 0)):
        left = z - np.roll(z, (dy, dx), axis=(0, 1))
        right = z - np.roll(z, (-dy, -dx), axis=(0, 1))
        contrast = (left + right) / (0.009 * max(abs(dx), abs(dy)))
        occlusion += np.clip(contrast, 0, 1) * np.clip(1 - np.maximum(abs(left), abs(right)) * 6, 0, 1)
    occlusion[z > 4.0] = 0
    occlusion[:2, :] = occlusion[-2:, :] = 0
    occlusion[:, :2] = occlusion[:, -2:] = 0
    alpha = Image.fromarray((255 - 19 * occlusion).astype(np.uint8))
    smooth = alpha.filter(ImageFilter.GaussianBlur(1.3)).resize((w, h), Image.Resampling.BILINEAR)
    return ((image.astype(np.uint16) * np.asarray(smooth)[:, :, None] + 127) // 255).astype(np.uint8)


def _rotation(angles):
    q, matrix = np.empty(4), np.empty(9)
    mj.mju_euler2Quat(q, np.radians(angles), "xyz")
    mj.mju_quat2Mat(matrix, q)
    return matrix.reshape(3, 3)


def _transform(geom, pivot, patch, item):
    if "position" in patch:
        geom.pos[:] += np.subtract(patch["position"], item["position"])
    elif "size" in patch:
        ratio = np.divide(patch["size"], item["size"])
        axes = _rotation(item["rotation"])
        geom.pos[:] = pivot + axes @ (ratio * (axes.T @ (geom.pos - pivot)))
        geom.size[:] *= ratio
    elif "rotation" in patch:
        matrix = _rotation(patch["rotation"]) @ _rotation(item["rotation"]).T
        geom.pos[:] = pivot + matrix @ (geom.pos - pivot)
        geom.mat[:] = matrix @ geom.mat


class ViewRenderer:
    """Keep one offscreen context while the widget is resized or scrubbed."""

    def __init__(self, model, prefs):
        self.source = model
        self.model = model
        self.data = mj.MjData(model)
        self.scene = mj.MjvScene(model, maxgeom=max(512, model.ngeom * 2 + 128))
        self.options = mj.MjvOption()
        self.options.geomgroup[3:] = 0
        self.context = self.gl = None
        self.ids = self.depth = self.projection = None
        self.panda = (
            all(
                mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, key) >= 0
                for key in ("cube", "bin", "link0", "hand")
            )
            and mj.mj_name2id(model, mj.mjtObj.mjOBJ_SITE, "tcp") >= 0
        )
        self.keys = [self._key(int(i)) for i in model.geom_bodyid]
        samples = int(prefs.get("msaa", 4))
        if model.vis.quality.offsamples != samples:
            self.model = copy.copy(model)
            self.model.vis.quality.offsamples = samples
        self.gl = mj.GLContext(model.vis.global_.offwidth, model.vis.global_.offheight)
        try:
            with self.gl.as_current():
                self.context = mj.MjrContext(self.model, mj.mjtFontScale.mjFONTSCALE_100)
                mj.mjr_setBuffer(mj.mjtFramebuffer.mjFB_OFFSCREEN, self.context)
                self.context.readDepthMap = mj.mjtDepthMap.mjDEPTH_ZERONEAR
        except Exception:
            self.close()
            raise

    def close(self):
        if self.gl:
            if self.context:
                with self.gl.as_current():
                    self.context.free()
                self.context = None
            self.gl.free()
            self.gl = None

    def _key(self, index):
        body = self.model.body(index).name
        if not index:
            return None
        if not self.panda:
            if self.model.body_jntnum[index]:
                joint = self.model.joint(self.model.body_jntadr[index])
                if joint.name and joint.type[0] != mj.mjtJoint.mjJNT_FREE:
                    return joint.name
            return "robot"
        if body in ("left_finger", "right_finger", "hand"):
            return "gripper"
        if body == "link0":
            return "base"
        if body in ("link1", "link2", "link3", "link4", "link5", "link6", "link7"):
            return "arm"
        return body

    def member(self, key, group):
        return (
            key == group
            or (group == "panda" and self.panda and key in ("base", "arm", "gripper"))
            or (group == "robot" and not self.panda and key is not None)
        )

    def update(self, frame):
        replay(self.model, self.data, frame)

    def _decorate(self, view, hidden, prefs, transform):
        scene = self.scene
        scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = prefs.get("shadows", True)
        scene.flags[mj.mjtRndFlag.mjRND_WIREFRAME] = view["style"] == "wire"
        scene.flags[mj.mjtRndFlag.mjRND_REFLECTION] = prefs.get("quality", "high") == "high"
        self.segment_keys = {}
        for g in scene.geoms[: scene.ngeom]:
            if g.objtype != mj.mjtObj.mjOBJ_GEOM:
                continue
            key = self.keys[g.objid]
            if any(self.member(key, item) for item in hidden):
                # Change render geometry only. Keep segment IDs stable.
                g.pos[:] = (0, 0, -10000)
                g.castshadow = 0
                continue
            if not prefs.get("grid", True) and g.type == mj.mjtGeom.mjGEOM_PLANE:
                g.texid = g.matid = -1
                g.rgba[:] = (0.52, 0.54, 0.58, 1)
            if transform and self.member(key, transform[0]):
                _transform(g, *transform[1:])
            if self.model.geom_group[g.objid] == 3:
                g.matid = -1
                g.rgba[:] = (0.95, 0.57, 0.10, 0.46)
            if g.segid >= 0:
                self.segment_keys[g.segid + 1] = key

    def draw(self, size, view, prefs, hidden, transform=None):
        width, height = size
        opt = self.options
        collision = view["style"] == "collision" or prefs.get("collisions", False)
        opt.geomgroup[3] = collision
        opt.geomgroup[2] = view["style"] != "collision"
        opt.flags[mj.mjtVisFlag.mjVIS_CONTACTPOINT] = collision
        opt.flags[mj.mjtVisFlag.mjVIS_JOINT] = view["style"] == "joint"
        camera = view_camera(view)
        if view.get("camera"):
            index = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_CAMERA, view["camera"])
            if index >= 0:
                camera.type = mj.mjtCamera.mjCAMERA_FIXED
                camera.fixedcamid = index
        mj.mjv_updateScene(self.model, self.data, opt, None, camera, mj.mjtCatBit.mjCAT_ALL, self.scene)
        self._decorate(view, hidden, prefs, transform)
        self.cam = mj.mjv_averageCamera(*self.scene.camera)
        self.projection = Projection(self.cam, width, height)
        quality = {"low": 0.56, "medium": 0.78, "high": 1}.get(prefs.get("quality"), 1)
        factor = min(
            self.context.offWidth / width,
            self.context.offHeight / height,
            max(0.2, float(prefs.get("resolution", 100)) / 100) * quality,
        )
        self.w, self.h = max(1, round(width * factor)), max(1, round(height * factor))
        self.rect = mj.MjrRect(0, 0, self.w, self.h)
        rgb = np.empty((self.h, self.w, 3), dtype=np.uint8)
        depth = np.empty((self.h, self.w), dtype=np.float32)
        self.ids = None
        with self.gl.as_current():
            mj.mjr_render(self.rect, self.scene, self.context)
            mj.mjr_readPixels(rgb, depth, self.rect, self.context)
        near, far = self.cam.frustum_near, self.cam.frustum_far
        self.depth = (
            near + depth[::-1] * (far - near)
            if self.cam.orthographic
            else near * far / (near + (1.0 - depth[::-1]) * (far - near))
        )
        result = np.ascontiguousarray(rgb[::-1])
        if prefs.get("ao", False):
            result = _occlusion(result, self.depth)
        return result

    def segments(self):
        if self.ids is None:
            pixels = np.empty((self.h, self.w, 3), dtype=np.uint8)
            previous = self.scene.flags.copy()
            try:
                self.scene.flags[mj.mjtRndFlag.mjRND_SEGMENT] = True
                self.scene.flags[mj.mjtRndFlag.mjRND_IDCOLOR] = True
                self.scene.flags[mj.mjtRndFlag.mjRND_WIREFRAME] = False
                with self.gl.as_current():
                    mj.mjr_render(self.rect, self.scene, self.context)
                    mj.mjr_readPixels(pixels, None, self.rect, self.context)
            finally:
                self.scene.flags[:] = previous
            packed = pixels[::-1].astype(np.uint32)
            self.ids = packed[:, :, 0] + (packed[:, :, 1] << 8) + (packed[:, :, 2] << 16)
        return self.ids

    def _pixel(self, pos):
        p = self.projection
        x = min(self.w - 1, max(0, int(pos.x() * self.w / (2 * p.half.x()))))
        y = min(self.h - 1, max(0, int(pos.y() * self.h / (2 * p.half.y()))))
        return x, y

    def occluded(self, pos, world):
        x, y = self._pixel(pos)
        projected = (world - self.projection.position) @ self.projection.forward
        return self.depth[y, x] < projected - 0.005

    def pick(self, pos):
        x, y = self._pixel(pos)
        hit = self.segment_keys.get(int(self.segments()[y, x]))
        origin, direction = self.projection.ray(pos)
        distance = float(self.depth[y, x])
        return hit, origin + direction * distance if distance < self.cam.frustum_far * 0.999 else None

    def outline(self, pixels, key, color):
        chosen = [i for i, obj in self.segment_keys.items() if self.member(obj, key)]
        if not chosen:
            return
        mask = np.isin(self.segments(), chosen)
        # A narrow two-sided outline follows the actual visible silhouette.
        dilated = mask.copy()
        eroded = mask.copy()
        for axis in (0, 1):
            for delta in (-1, 1):
                neighbor = np.roll(mask, delta, axis=axis)
                dilated |= neighbor
                eroded &= neighbor
        pixels[dilated ^ eroded] = color
