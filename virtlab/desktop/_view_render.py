"""Qt viewport's independent MuJoCo render pass. Never changes simulation state."""

from __future__ import annotations

import copy
import math

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from PySide6.QtCore import QPointF

from .. import graphics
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


def default_view(model, data, *, tabletop=False):
    """Start on the studio camera, with a freely orbitable orbit target."""
    if tabletop:
        return dict(
            target=[0.295, 0, 0.26],
            distance=1.04,
            azimuth=93.0,
            elevation=-9.0,
            fovy=54.5,
            ortho=False,
            style="solid",
        )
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
        if geom.type in (mj.mjtGeom.mjGEOM_CAPSULE, mj.mjtGeom.mjGEOM_CYLINDER):
            axial = abs(axes.T @ geom.mat[:, 2])
            geom.size[1] *= ratio @ axial
        else:
            geom.size[:] *= ratio
    elif "rotation" in patch:
        matrix = _rotation(patch["rotation"]) @ _rotation(item["rotation"]).T
        geom.pos[:] = pivot + matrix @ (geom.pos - pivot)
        geom.mat[:] = matrix @ geom.mat


def _bench_lighting(scene, *, tabletop):
    """Soften hard key shadows and keep the white arm legible in the studio."""
    for light in scene.lights[: scene.nlight]:
        if light.headlight:
            light.ambient[:] = (0.39, 0.375, 0.38) if tabletop else (0.345, 0.339, 0.34)
            light.diffuse[:] = (0.235, 0.229, 0.228)
        elif light.castshadow:
            light.diffuse[:] *= 0.42
        elif light.dir[1] < 0:
            light.diffuse[:] *= 1.24
            light.dir[:] = (0.09, -0.79, -0.61)
        elif light.dir[0] > 0:
            light.specular[:] *= 1.34


def _contact_shadows(rgb, depth, camera, table, boxes):
    """Approximate soft contact shadows with each box's actual base footprint.

    Only pixels on the receiver plane are shaded. The depth test keeps shadows
    off the moving arm, the bin walls, and any other foreground objects.
    """
    normal = table.mat[:, 2]
    origin = table.pos + normal * table.size[2]
    offset = (camera.position - origin) @ normal
    if offset <= 0:
        return
    height, width = depth.shape
    sx = width / (2 * camera.half.x())
    sy = height / (2 * camera.half.y())
    dx = float(camera.right @ normal) / (camera.scale * sx)
    dy = -float(camera.up @ normal) / (camera.scale * sy)
    dz = float(camera.forward @ normal)
    for box in boxes:
        if box.mat[:, 2] @ normal < 0.98:
            continue
        base = box.pos - box.mat[:, 2] * box.size[2]
        lift = float((base - origin) @ normal)
        if not -0.002 < lift < 0.035:
            continue
        base -= lift * normal
        ax, ay = (box.mat * box.size).T[:2]
        corners = [camera.point(base + delta) for delta in (-ax - ay, ax - ay, ax + ay, ay - ax)]
        if None in corners:
            continue
        points = np.array([(pt.x() * sx, pt.y() * sy) for pt in corners])
        distance = 1.0 if camera.ortho else max(0.01, float((base - camera.position) @ camera.forward))
        scale = camera.scale * sx / distance
        radius = min(36.0, max(1.7, scale * (0.009 + 0.3 * max(0, lift))))
        # Blur only the affected rectangle to keep the editor responsive.
        x0, y0 = np.maximum(0, np.floor(points.min(0) - 3 * radius)).astype(int)
        x1, y1 = np.minimum([width, height], np.ceil(points.max(0) + 3 * radius)).astype(int)
        if x1 <= x0 or y1 <= y0:
            continue
        mask = Image.new("L", (x1 - x0, y1 - y0))
        shade = round(179 * (1 - max(0, lift) / 0.035))
        ImageDraw.Draw(mask).polygon([(x - x0, y - y0) for x, y in points], fill=shade)
        alpha = np.asarray(mask.filter(ImageFilter.GaussianBlur(radius)))
        x = (np.arange(x0, x1, dtype=np.float32) + 0.5 - width * 0.5) * dx
        y = (np.arange(y0, y1, dtype=np.float32) + 0.5 - height * 0.5) * dy
        plane = x[None, :] + y[:, None]
        z = depth[y0:y1, x0:x1]
        gap = offset + (plane + z * dz if camera.ortho else z * (plane + dz))
        light = np.where(abs(gap) < 0.001, 255 - alpha, 255)
        region = rgb[y0:y1, x0:x1]
        region[:] = (region.astype(np.uint16) * light[..., None] + 127) // 255


class ViewRenderer:
    """Keep one offscreen context while the widget is resized or scrubbed."""

    def __init__(self, model, prefs, *, tabletop=False):
        self.source = model
        self.model = model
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
        self.tabletop = self.panda and tabletop
        self.keys = [self._key(int(i)) for i in model.geom_bodyid]
        self.names = [model.geom(i).name for i in range(model.ngeom)]
        requested = max(0, int(prefs.get("msaa", 4)))
        self.gl = graphics.create_context(model.vis.global_.offwidth, model.vis.global_.offheight)
        try:
            with self.gl.as_current():
                info = graphics.describe(self.gl)
                # MuJoCo bakes the horizon into the GL context on creation.
                # Configure a temporary copy so a sensor never sees this palette.
                display = model
                if self.tabletop:
                    display = copy.copy(model)
                    display.vis.rgba.fog[:3] = (0.555, 0.565, 0.61)
                    display.vis.map.fogstart = 3.2
                    display.vis.map.fogend = 13.0
                # A driver may advertise more samples than the framebuffer supports.
                for samples in (8, 4, 2, 0):
                    if samples > min(requested, info["max_samples"]):
                        continue
                    if display.vis.quality.offsamples != samples:
                        if display is model:
                            display = copy.copy(model)
                        display.vis.quality.offsamples = samples
                    try:
                        self.context = graphics.offscreen(display, mj.mjtFontScale.mjFONTSCALE_100)
                        break
                    except (RuntimeError, mj.FatalError):
                        if not samples:
                            raise
                # Retain a model copy only when MSAA actually changed.
                if display.vis.quality.offsamples != model.vis.quality.offsamples:
                    self.model = display
                self.data = mj.MjData(self.model)
                self.context.readDepthMap = mj.mjtDepthMap.mjDEPTH_ZERONEAR
                graphics.remember_viewport(info, requested, self.context)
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
        self.table, self.boxes = None, []
        studio = self.panda and not view.get("camera") and view["style"] == "solid"
        if studio:
            _bench_lighting(scene, tabletop=self.tabletop)
        if self.tabletop:
            # Keep haze behind every workpiece. Zooming out, switching to a
            # sensor or changing display style must never obscure the subject.
            eye = scene.camera[0]
            far_edges = (self.data.geom_xpos - eye.pos) @ eye.forward + self.model.geom_rbound
            scene.flags[mj.mjtRndFlag.mjRND_FOG] = studio and far_edges.max() < self.context.fogStart
        for g in scene.geoms[: scene.ngeom]:
            if g.objtype != mj.mjtObj.mjOBJ_GEOM:
                continue
            key = self.keys[g.objid]
            if any(self.member(key, item) for item in hidden):
                # Change render geometry only. Keep segment IDs stable.
                g.pos[:] = (0, 0, -10000)
                g.castshadow = 0
                continue
            # The editor's fill and finish are applied to transient MjvGeom
            # records. Never change MJCF, a user material or a sensor pass.
            if studio:
                name = self.names[g.objid]
                if g.type == mj.mjtGeom.mjGEOM_BOX:
                    if name == "table":
                        self.table = g
                    elif name in ("plate", "bin_floor") or name == key:
                        self.boxes.append(g)
                if name == "table":
                    g.emission += 0.35 if self.tabletop else 0.188
                    g.specular *= 0.22
                elif key == "bin" and "rim" not in name:
                    g.rgba[:3] *= 0.97
                    g.specular *= 0.28
                elif self.tabletop and key in ("base", "arm") and min(g.rgba[:3]) > 0.8:
                    # Lift the shaded white shell while preserving bright rim detail.
                    g.rgba[:3] *= 0.84
                    g.emission += 0.21
                    g.specular *= 0.5
                elif key == "arm":
                    g.specular *= 1.28
                elif key == "gripper":
                    if self.model.geom_bodyid[g.objid] != self.model.body("hand").id and g.rgba[0] > 0.8:
                        g.emission += 0.26
                    g.specular *= 1.7
                    g.shininess *= 0.65
                elif name == "floor":
                    g.emission += 0.225 if self.tabletop else 0.065
                elif key == name:
                    g.emission += 0.309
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
        if "fovy" in view and camera.type != mj.mjtCamera.mjCAMERA_FIXED:
            # Keep framing local to this observer. Never adjust the shared
            # model's field of view, the linked experiment or a sensor.
            ratio = math.tan(math.radians(view["fovy"] / 2)) / math.tan(
                math.radians(self.model.vis.global_.fovy / 2)
            )
            # In a narrow comparison pane, widen the vertical field just
            # enough to keep the same horizontal scene, without changing zoom.
            ratio *= max(1.0, view.get("min_aspect", 0) * height / width)
            for eye in self.scene.camera:
                eye.frustum_top *= ratio
                eye.frustum_bottom *= ratio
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
        if self.table is not None and prefs.get("shadows", True) and quality == 1:
            _contact_shadows(result, self.depth, self.projection, self.table, self.boxes)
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
                self.scene.flags[mj.mjtRndFlag.mjRND_FOG] = False
                with self.gl.as_current():
                    mj.mjr_render(self.rect, self.scene, self.context)
                    mj.mjr_readPixels(pixels, None, self.rect, self.context)
            finally:
                self.scene.flags[:] = previous
            # The built-in scenes fit in the low byte. Keep full 24-bit
            # segment IDs for larger imported models.
            if self.scene.ngeom < 256 and max(self.segment_keys, default=0) < 256:
                self.ids = np.ascontiguousarray(pixels[::-1, :, 0])
            else:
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
        ids = self.segments()
        low, high = min(chosen), max(chosen)
        if high - low + 1 == len(chosen):
            mask = (ids >= low) & (ids <= high)
        else:
            mask = np.isin(ids, chosen)
        # Mark both sides of a silhouette without wrapping across the
        # opposite viewport edge when the object is partially onscreen.
        edges = np.zeros_like(mask)
        vertical = mask[1:] ^ mask[:-1]
        horizontal = mask[:, 1:] ^ mask[:, :-1]
        edges[1:] |= vertical
        edges[:-1] |= vertical
        edges[:, 1:] |= horizontal
        edges[:, :-1] |= horizontal
        pixels[edges] = color
