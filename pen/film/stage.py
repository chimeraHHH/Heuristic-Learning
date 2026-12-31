"""MuJoCo's Filament renderer as a dark studio: hands, free objects, lights, and cameras that can also project.

One process can have only one OpenGL window, so every shot is rendered in a process of its own.
"""

import mujoco
import numpy as np

import studio
from record import CACHE

GEOM = mujoco.mjtGeom
SETTINGS = {
    "filament.bloom.enabled": 1,
    "filament.bloom.strength": 0.25,
    "filament.bloom.levels": 7,
    "filament.ao.enabled": 1,
    "filament.msaa.enabled": 1,
    "filament.fallback.head_light_intensity": 0,
    "filament.fallback.environment_light_intensity": 0,
    "filament.fallback.scene_light_intensity": 0,
}
WINDOW = []
EYE = np.eye(3, dtype=np.float32).ravel()


def linear(*color):
    """A screen colour (0-255) in the linear units that the renderer works with."""
    c = np.array(color) / 255
    return tuple(np.where(c > 0.04, ((c + 0.055) / 1.055) ** 2.4, c / 12.92))


def axis(quat):
    """The pen's own x axis in the world, for one or many quaternions."""
    w, x, y, z = np.moveaxis(np.asarray(quat), -1, 0)
    return np.stack((1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)), -1)


def turn_z_to(v):
    """A rotation (9 numbers, row by row) whose z axis is v."""
    v = np.asarray(v, float) / np.linalg.norm(v)
    x = np.cross((1.0, 0, 0) if abs(v[0]) < 0.9 else (0, 1.0, 0), v)
    x /= np.linalg.norm(x)
    return np.stack((x, np.cross(v, x), v), 1).astype(np.float32).ravel()


class Camera:
    """Like MuJoCo's free camera. shift moves the picture, in units of half its height; part is the share of the
    picture's width that the view fills: where it begins and how wide it is."""

    def __init__(self, size, look, azimuth, elevation, distance, shift=(0, 0), part=(0.0, 1.0), fov=28.0):
        self.size, self.part, self.shift, self.slope = size, part, shift, np.tan(np.radians(fov) / 2)
        a, e = np.radians([azimuth, elevation])
        self.forward = np.array((np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)))
        self.up = np.array((-np.sin(e) * np.cos(a), -np.sin(e) * np.sin(a), np.cos(e)))
        self.right = np.cross(self.forward, self.up)
        self.position = np.asarray(look, float) - distance * self.forward

    def project(self, points):
        """Pixels (x to the right, y down), distance along the view, and pixels per metre at that distance."""
        width, height = self.size
        v = np.asarray(points, float) - self.position
        depth = v @ self.forward
        scale = height / 2 / self.slope / np.maximum(depth, 1e-6)
        x = (self.part[0] + self.part[1] / 2) * width + self.shift[0] * height / 2 + v @ self.right * scale
        y = height / 2 - self.shift[1] * height / 2 - v @ self.up * scale
        return np.stack((x, y), -1), depth, scale


class Stage:
    def __init__(self, width, height):
        # These modules open a window, so the parts of the film that need no renderer never import them.
        import mujoco._render_filament as filament
        from mujoco.experimental.studio import window
        from mujoco.rendering.filament import renderer

        if not WINDOW:
            config = filament.ContextConfig(graphics_api=filament.GraphicsApi.GRAPHICS_API_OPENGL)
            WINDOW.extend((window.Window("film", 64, 64, "opengl_headless"), filament.Context(config)))
        self.size, self.api, self.context = (width, height), filament, WINDOW[1]
        self.renderer = renderer.Renderer(self.context)
        self.context.set_clear_color(np.zeros(3, np.float32))
        self.scene, self.pixels = self.renderer.scene("film"), np.empty((height, width, 3), np.uint8)
        self.renderer.target("picture", self.pixels)
        self.cameras, self.kept = {}, []
        numbers = "".join(f'<numeric name="{name}" data="{value}"/>' for name, value in SETTINGS.items())
        xml = f'<mujoco><custom>{numbers}</custom><worldbody><geom size=".1"/></worldbody></mujoco>'
        self.keep(mujoco.MjModel.from_xml_string(xml))
        self.scene.configure_from_model(self.kept[-1])
        self.surround()

    def keep(self, *things):
        """The renderer does not own what it is given, so keep a reference."""
        self.kept.extend(things)
        return things[0]

    def texture(self, data, width, height, kind, shape, space):
        config = self.api.TextureConfig(width=width, height=height)
        config.format, config.sampler_type, config.color_space = kind, shape, space
        texture, content = self.context.create_texture(config), self.api.TextureData()
        content.set_image(data)
        texture.set_data(content)
        return self.keep(texture, content)

    def surround(self):
        """The studio's environment light. MuJoCo's XML cannot load such a file, the renderer itself can."""
        path = CACHE / "studio.ktx"
        if not path.exists():
            path.write_bytes(studio.ktx())
        data, api = path.read_bytes(), self.api
        kind = api.PixelFormat.PIXEL_FORMAT_KTX, api.SamplerType.TEXTURE_CUBE, api.ColorSpace.COLORSPACE_LINEAR
        light = api.LightParams()
        light.type, light.intensity = api.LightType.LIGHT_IMAGE, 30000
        light.texture = self.texture(data, len(data), 0, *kind)
        self.scene.add_light(self.keep(self.context.create_light(light)))

    def picture_texture(self, rgb):
        api = self.api
        kind = api.PixelFormat.PIXEL_FORMAT_RGB8, api.SamplerType.TEXTURE_2D, api.ColorSpace.COLORSPACE_SRGB
        return self.texture(np.ascontiguousarray(rgb).tobytes(), rgb.shape[1], rgb.shape[0], *kind)

    def add(self, model):
        """Put a MuJoCo model on the stage. Its positions are shown after a call of update()."""
        self.model, self.data = model, mujoco.MjData(model)
        objects = self.keep(self.api.ModelObjects(self.context, model))
        self.shown = self.api.ModelRenderables(self.scene, objects)
        mujoco.mj_forward(model, self.data)
        self.shown.update(self.data)

    def update(self):
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        self.shown.update(self.data)

    def spot(self, offset=(0, 0, 0), intensity=12000, cone=24):
        """The main light, above and to the side of a hand."""
        light, offset = self.api.LightParams(), np.array(offset, float)
        light.type, light.intensity = self.api.LightType.LIGHT_SPOT, intensity
        light.color, light.range = np.array((1, 0.95, 0.88), np.float32), 10
        light.spot_cone_angle, light.spot_softness, light.bulb_radius = cone, 0.6, 0.03
        light.cast_shadows, light.shadow_map_size = True, 2048
        light = self.keep(self.context.create_light(light))
        start, end = np.array((0.35, -0.5, 1.0)), np.array((-0.1, 0, 0.12))
        way = (end - start) / np.linalg.norm(end - start)
        light.set_transform((start + offset).astype(np.float32), way.astype(np.float32))
        self.scene.add_light(light)

    def lamp(self, color):
        """A small lamp without shadows; move it with set_transform."""
        light = self.api.LightParams()
        light.type, light.color = self.api.LightType.LIGHT_POINT, np.array(color, np.float32)
        light.intensity, light.range, light.cast_shadows = 60.0, 0.5, False
        light = self.keep(self.context.create_light(light))
        self.scene.add_light(light)
        return light

    def thing(self, kind, size, order=0):
        """A free object that casts no shadow."""
        config = self.api.RenderableParams()
        config.cast_shadows, config.receive_shadows, config.blend_order = False, True, order
        thing = self.keep(self.context.create_renderable(config))
        thing.set_geom_mesh(kind, 8, 24, 8)
        thing.set_size(np.array(size, np.float32))
        thing.set_transform(np.zeros(3, np.float32), EYE)
        self.scene.add_renderable(thing)
        return thing

    def paint(self, thing, color, roughness=0.3, emissive=0.0, metallic=0.0, texture=None):
        look = self.api.Material()
        look.color = np.array(color if len(color) == 4 else (*color, 1), np.float32)
        look.metallic, look.roughness, look.emissive = metallic, roughness, float(emissive)
        if texture is not None:
            look.emissive_texture = texture
        thing.set_material(look)

    def look(self, camera, name="film"):
        near = 0.02
        half = near * camera.slope
        view = self.api.Camera()
        view.pos, view.forward, view.up = (v.astype(np.float32) for v in (camera.position, camera.forward, camera.up))
        view.frustum_near, view.frustum_far = near, 60
        view.frustum_width = half * camera.part[1] * self.size[0] / self.size[1]
        view.frustum_center = -camera.shift[0] * half
        view.frustum_bottom, view.frustum_top = -half - camera.shift[1] * half, half - camera.shift[1] * half
        if name in self.cameras:
            self.renderer.update_camera(name, view)
        else:
            window = (camera.part[0], 0.0, camera.part[1], 1.0)
            self.renderer.view(name, scene="film", target="picture", camera=view, viewport=window)
        self.cameras[name] = camera

    def hidden(self, points, name="film", skip=-1, slack=0.004):
        """Which points lie behind a hand, seen from the camera."""
        start = self.cameras[name].position
        rays = np.asarray(points, float) - start
        length = np.linalg.norm(rays, axis=1)
        count, hit, distance = len(rays), np.zeros(len(rays), np.int32), np.zeros(len(rays))
        way = (rays / length[:, None]).ravel()
        mujoco.mj_multiRay(self.model, self.data, start, way, None, 1, skip, hit, distance, None, count, 50.0)
        return (hit >= 0) & (distance < length - slack)

    def shot(self):
        self.renderer.render()
        return self.pixels.copy()


class Pens:
    """Pens of light that can be seen through."""

    def __init__(self, stage, count, radius=0.008, half=0.115):
        self.stage = stage
        self.bodies = [stage.thing(GEOM.mjGEOM_CYLINDER, (radius, radius, half), order=2) for _ in range(count)]

    def show(self, i, position, way, color, alpha, emissive):
        self.bodies[i].set_transform(np.asarray(position, np.float32), turn_z_to(way))
        self.stage.paint(self.bodies[i], (*color, alpha), emissive=emissive)
