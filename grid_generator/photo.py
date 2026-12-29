"""Simulation of the shot: camera geometry, scenery, light and sensor."""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .scenario import Shot

# World length unit: the height of the page (about 28 cm). z points up, towards the camera.


@dataclass
class Relief:
    """Height of the sheet above the table."""

    spine: float | None
    bulge: float
    bulge_width: float
    wave: float
    phase: float
    direction: float

    def height(self, x, y):
        k = np.cos(self.direction) * x + np.sin(self.direction) * y
        z = self.wave * (1 + np.sin(5 * k + self.phase))
        if self.spine is not None:  # the page rises near the central fold
            d = np.abs(x - self.spine) / self.bulge_width
            z = z + self.bulge * d * np.exp(1 - d)
        return z

    def slopes(self, x, y, step: float = 1e-3):
        return (
            (self.height(x + step, y) - self.height(x - step, y)) / (2 * step),
            (self.height(x, y + step) - self.height(x, y - step)) / (2 * step),
        )


@dataclass
class Camera:
    """Exact mapping from page to photo (annotations) and from photo to page (image)."""

    scale: float  # page pixels per unit
    relief: Relief
    position: np.ndarray
    right: np.ndarray
    down: np.ndarray
    forward: np.ndarray
    distortion: float
    focal: float = 1.0
    center: np.ndarray = field(default_factory=lambda: np.zeros(2))

    def project(self, points: np.ndarray) -> np.ndarray:
        """Page pixels → photo pixels."""
        p = np.asarray(points, np.float64) / self.scale
        world = np.stack([p[..., 0], p[..., 1], self.relief.height(p[..., 0], p[..., 1])], -1)
        return self.project_world(world)

    def project_world(self, world: np.ndarray) -> np.ndarray:
        v = world - self.position
        plane = np.stack([v @ self.right, v @ self.down], -1) / (v @ self.forward)[..., None]
        r2 = (plane**2).sum(-1, keepdims=True)
        return plane * (1 + self.distortion * r2) * self.focal + self.center

    def rays(self, u: np.ndarray, v: np.ndarray) -> list[np.ndarray]:
        dx, dy = (u - self.center[0]) / self.focal, (v - self.center[1]) / self.focal
        x, y = dx, dy
        for _ in range(8):
            factor = 1 + self.distortion * (x * x + y * y)
            x, y = dx / factor, dy / factor
        return [x * self.right[i] + y * self.down[i] + self.forward[i] for i in range(3)]

    def unproject(self, u: np.ndarray, v: np.ndarray, on_page: bool = True):
        """Photo pixels → position (x, y) and depth, on the page or on the table."""
        rx, ry, rz = self.rays(u, v)
        px, py, pz = self.position
        t = -pz / rz
        if on_page:
            for _ in range(14):
                t = (self.relief.height(px + t * rx, py + t * ry) - pz) / rz
        return px + t * rx, py + t * ry, t


def place_camera(
    page_size, spine, area: np.ndarray, output_size: tuple[int, int], rng: np.random.Generator, shot: Shot = Shot()
) -> Camera:
    """Choose the viewpoint of a casual photographer who keeps the whole `area` in the frame."""
    _, page_height = page_size
    scale = float(page_height)
    relief = Relief(
        None if spine is None else spine / scale,
        rng.uniform(0.015, 0.05),
        rng.uniform(0.09, 0.2),
        rng.uniform(0.0, 0.007),
        rng.uniform(0, 2 * np.pi),
        rng.uniform(0, np.pi),
    )
    target = np.append(area.mean(0) / scale, 0.0)
    tilt = np.deg2rad(min(abs(rng.normal(0, 14)), 32))
    # The photographer usually stands at the bottom of the page.
    azimuth = np.deg2rad(rng.normal(90, 50))
    # Every usual value is drawn even if the scenario replaces it, so that a seed keeps giving the same photos.
    tilt = tilt if shot.tilt is None else np.deg2rad(shot.tilt)
    azimuth = azimuth if shot.azimuth is None else np.deg2rad(shot.azimuth)
    distance = rng.uniform(1.25, 2.2)
    position = target + distance * np.array([np.sin(tilt) * np.cos(azimuth), np.sin(tilt) * np.sin(azimuth), np.cos(tilt)])
    forward = (target - position) / distance
    down = np.array([0.0, 1.0, 0.0]) - forward[1] * forward
    down /= np.linalg.norm(down)
    right = np.array([1.0, 0.0, 0.0]) - forward[0] * forward
    right -= (right @ down) * down
    right /= np.linalg.norm(right)
    roll = np.deg2rad(rng.normal(0, 3.5) if rng.random() < 0.8 else rng.uniform(-18, 18))
    roll = roll if shot.roll is None else np.deg2rad(shot.roll)
    right, down = np.cos(roll) * right + np.sin(roll) * down, np.cos(roll) * down - np.sin(roll) * right

    camera = Camera(scale, relief, position, right, down, forward, rng.uniform(-0.05, 0.03))
    outline = camera.project(densify(area, 40))
    minimum, maximum = outline.min(0), outline.max(0)
    dimensions = np.array(output_size, float)
    coverage = rng.uniform(0.74, 0.96)
    coverage = coverage if shot.coverage is None else shot.coverage
    camera.focal = float((coverage * dimensions / (maximum - minimum)).min())
    slack = dimensions - camera.focal * (maximum - minimum)
    camera.center = slack * rng.uniform(0.3, 0.7, 2) - camera.focal * minimum
    return camera


def densify(polygon: np.ndarray, steps: int = 8) -> np.ndarray:
    """Add points along the sides: once warped, they are no longer straight."""
    t = np.linspace(0, 1, steps, endpoint=False)[:, None]
    return np.vstack([a + (b - a) * t for a, b in zip(polygon, np.roll(polygon, -1, 0))])


# --------------------------------------------------------------------------- scenery


def _noise(rng, shape, cells) -> np.ndarray:
    coarse = rng.standard_normal((max(2, int(cells[0])), max(2, int(cells[1]))), dtype=np.float32)
    return cv2.resize(coarse, shape[::-1], interpolation=cv2.INTER_CUBIC)


def table_texture(rng: np.random.Generator, n: int = 2000) -> np.ndarray:
    """Square texture (approximately linear RGB, 0 to 1) covering two page heights."""
    kind = rng.choice(["wood", "wood", "fabric", "plain", "stone"])
    if kind == "wood":
        light, dark = [((0.72, 0.53, 0.34), (0.50, 0.33, 0.19)), ((0.45, 0.29, 0.18), (0.24, 0.14, 0.09)), ((0.80, 0.70, 0.56), (0.63, 0.51, 0.38))][rng.integers(3)]
        width = int(rng.integers(260, 620))
        y, x = np.mgrid[0:n, 0:n].astype(np.float32)
        image = np.empty((n, n, 3), np.float32)
        for start in range(0, n, width):
            end = min(start + width, n)
            shape = (n, end - start)
            vein = _noise(rng, shape, (5, 4)) * 1.5
            pattern = np.sin(x[:, start:end] * rng.uniform(0.03, 0.07) + vein * 4 + y[:, start:end] * 0.002)
            fibers = _noise(rng, shape, (18, shape[1] / 3)) * 0.22 + _noise(rng, shape, (70, shape[1] / 2)) * 0.12
            blend = np.clip(0.5 + 0.2 * pattern + fibers + rng.normal(0, 0.1), 0, 1)[..., None]
            image[:, start:end] = np.array(dark) * (1 - blend) + np.array(light) * blend
            image[:, start : start + 3] *= 0.45
        if rng.random() < 0.5:
            image = image.transpose(1, 0, 2).copy()
    elif kind == "fabric":
        base = np.array([(0.80, 0.78, 0.72), (0.32, 0.38, 0.48), (0.62, 0.30, 0.28), (0.45, 0.50, 0.42)][rng.integers(4)])
        i = np.arange(n, dtype=np.float32)
        period = rng.uniform(6, 10)
        weave = 0.5 + 0.25 * np.sin(2 * np.pi * i / period)[None] * np.sign(np.sin(np.pi * i / period))[:, None] + 0.25 * np.sin(2 * np.pi * i / period)[:, None]
        relief = 0.84 + 0.24 * weave + 0.05 * _noise(rng, (n, n), (n / 3, n / 3)) + 0.05 * _noise(rng, (n, n), (6, 6))
        image = (base * relief[..., None]).astype(np.float32)
    elif kind == "plain":
        base = np.array([(0.90, 0.89, 0.87), (0.24, 0.24, 0.26), (0.58, 0.57, 0.55)][rng.integers(3)])
        relief = 1 + 0.015 * _noise(rng, (n, n), (n / 2, n / 2)) + 0.03 * _noise(rng, (n, n), (5, 5))
        image = (base * relief[..., None]).astype(np.float32)
    else:
        base = np.array([(0.80, 0.79, 0.77), (0.36, 0.35, 0.35), (0.70, 0.62, 0.54)][rng.integers(3)])
        grain = sum(_noise(rng, (n, n), (k, k)) * w for k, w in ((8, 0.05), (60, 0.03), (500, 0.025), (1000, 0.025)))
        image = (base * (1 + grain)[..., None]).astype(np.float32)
    return np.clip(image, 0, 1) ** 2.2


def _rectangle_distance(x, y, x0, y0, x1, y1):
    """Signed distance to a rectangle (negative inside)."""
    dx = np.maximum(x0 - x, x - x1)
    dy = np.maximum(y0 - y, y - y1)
    return np.hypot(np.maximum(dx, 0), np.maximum(dy, 0)) + np.minimum(np.maximum(dx, dy), 0)


def _smoothstep(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def _place_pen(image, x, y, camera: Camera, area, output_size, light, rng) -> None:
    """Lay a pen on the page or on the table, never covering the grid."""
    length, radius = 0.5, rng.uniform(0.0125, 0.0165)
    gx0, gy0 = area.min(0) / camera.scale
    gx1, gy1 = area.max(0) / camera.scale
    width, height = output_size
    for _ in range(80):
        middle = np.array([rng.uniform(gx0 - 0.35, gx1 + 0.35), rng.uniform(gy0 - 0.35, gy1 + 0.35)])
        angle = rng.uniform(0, 2 * np.pi)
        axis = np.array([np.cos(angle), np.sin(angle)])
        points = middle + np.linspace(-0.5, 0.5, 40)[:, None] * length * axis
        gap = _rectangle_distance(points[:, 0], points[:, 1], gx0, gy0, gx1, gy1).min()
        seen = camera.project_world(np.column_stack([points, np.zeros(40)]))
        inside = ((seen > 0) & (seen < [width, height])).all(1).mean()
        if gap > radius * 3.5 and inside > 0.45:
            break
    else:
        return
    tip = middle - axis * length / 2
    normal = np.array([-axis[1], axis[0]])
    pixel = np.linalg.norm(camera.position) / camera.focal

    def silhouette(dx, dy, blur):
        s = ((x - tip[0] - dx) * axis[0] + (y - tip[1] - dy) * axis[1]) / length
        t = (x - tip[0] - dx) * normal[0] + (y - tip[1] - dy) * normal[1]
        r = radius * np.interp(s, [0, 0.015, 0.075, 0.11, 0.97, 1], [0.12, 0.2, 0.8, 1, 1, 0.75])
        edge = np.minimum(r - np.abs(t), np.minimum(s, 1 - s) * length)
        return s, t / r, _smoothstep(edge / blur + 0.5)

    shadow = silhouette(-light[0] * radius * 1.2, -light[1] * radius * 1.2, radius * 1.6)[2]
    image *= (1 - 0.55 * shadow)[..., None]
    s, t, opacity = silhouette(0, 0, pixel * 1.5)
    body = np.array([(0.03, 0.08, 0.35), (0.02, 0.02, 0.025), (0.55, 0.03, 0.04), (0.75, 0.75, 0.76), (0.8, 0.45, 0.03)][rng.integers(5)])
    metal = np.array([0.55, 0.55, 0.57])
    color = np.where((s < 0.075)[..., None], metal, body)
    color = np.where(((s > 0.62) & (s < 0.635))[..., None], metal, color)
    volume = 0.3 + 0.7 * np.sqrt(np.clip(1 - t * t, 0, 1))
    highlight = np.exp(-(((t + 0.35) / 0.13) ** 2)) * 0.45
    color = color * volume[..., None] + highlight[..., None]
    image[:] = image * (1 - opacity[..., None]) + color * opacity[..., None]


# --------------------------------------------------------------------------- shot


GEOMETRY_STEP = 4  # geometry varies slowly: it is computed for one pixel out of four


def _upscale(coarse: np.ndarray, output_size: tuple[int, int]) -> np.ndarray:
    """Interpolate a map computed every GEOMETRY_STEP pixels."""
    v, u = np.mgrid[0 : output_size[1], 0 : output_size[0]].astype(np.float32) / GEOMETRY_STEP
    return cv2.remap(coarse.astype(np.float32), u, v, cv2.INTER_LINEAR)


def take_photo(
    page: np.ndarray,
    spine,
    glossy: bool,
    area: np.ndarray,
    output_size: tuple[int, int],
    rng: np.random.Generator,
    shot: Shot = Shot(),
):
    """Photograph the page. Return the encoded JPEG and the camera, also used for the annotations."""
    page_height, page_width = page.shape[:2]
    camera = place_camera((page_width, page_height), spine, area, output_size, rng, shot)
    width, height = output_size
    v, u = np.mgrid[0 : height + GEOMETRY_STEP : GEOMETRY_STEP, 0 : width + GEOMETRY_STEP : GEOMETRY_STEP].astype(np.float64)
    scale = camera.scale
    lx, ly = page_width / scale, page_height / scale

    # Light source (direction towards the lamp or the window)
    angle, elevation = rng.uniform(0, 2 * np.pi), np.deg2rad(rng.uniform(35, 70))
    light = np.array([np.cos(angle) * np.cos(elevation), np.sin(angle) * np.cos(elevation), np.sin(elevation)])

    # Table, thickness of the magazine and shadow cast by the page
    tx, ty, _ = (_upscale(a, output_size) for a in camera.unproject(u, v, on_page=False))
    texture = table_texture(rng)
    density = texture.shape[0] / 2.0
    ox, oy = map(float, rng.uniform(0, 2, 2))
    image = cv2.remap(texture.astype(np.float32), (tx + ox) * density, (ty + oy) * density, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    edge = _rectangle_distance(tx + light[0] * 0.02, ty + light[1] * 0.02, 0, 0, lx, ly)
    image *= (1 - 0.65 * np.exp(-np.maximum(edge, 0) / 0.022))[..., None]
    if spine is not None:  # thickness of the other pages of the magazine
        thickness = rng.uniform(0.004, 0.013)
        side = _rectangle_distance(tx, ty, 0, 0, lx, ly)
        visible = _smoothstep((thickness - side) * camera.focal / 3)
        stripes = 0.5 + 0.12 * np.sin(side * 2600)
        image = image * (1 - visible[..., None]) + stripes[..., None] * visible[..., None]

    # Page, with an anti-aliased outline
    gx, gy, gz = camera.unproject(u, v)
    px, py, depth = (_upscale(a, output_size) for a in (gx, gy, gz))
    linear = (page.astype(np.float32) / 255) ** 2.2
    # OpenCV puts the center of pixel i at i, whereas our coordinates measure pixel edges.
    sheet = cv2.remap(linear, px * scale - 0.5, py * scale - 0.5, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    slope_x, slope_y = camera.relief.slopes(gx, gy)
    norm = np.sqrt(1 + slope_x**2 + slope_y**2)
    shading = (-slope_x * light[0] - slope_y * light[1] + light[2]) / norm / light[2]
    shading = _upscale(np.clip(1 + 0.75 * (shading - 1), 0.25, 1.5), output_size)
    if spine is not None:
        shading *= 1 - 0.5 * np.exp(-np.abs(px - spine / scale) / 0.018)
    sheet *= shading[..., None].astype(np.float32)
    coverage = _smoothstep(0.5 - _rectangle_distance(px, py, 0, 0, lx, ly) * camera.focal / 2.5)[..., None]
    image = image * (1 - coverage) + sheet * coverage

    if rng.random() < 0.4:
        _place_pen(image, tx, ty, camera, area, output_size, light, rng)

    image = _apply_lighting(image, tx, ty, area / scale, glossy, light, rng)
    image = _apply_harsh_light(image, tx, ty, area / scale, shot, light)
    image = _apply_optics(image, depth, rng, shot)
    return _apply_sensor(image, rng, shot), camera


def _apply_harsh_light(image, x, y, area, shot: Shot, light):
    """Hard shadow over a part of the grid, and strong reflection on another part."""
    if not shot.shadow and not shot.glare:
        return image
    center, size = area.mean(0), np.ptp(area, axis=0).max()
    across = ((x - center[0]) * light[0] + (y - center[1]) * light[1]) / np.hypot(*light[:2]) / size
    image = image * (1 - shot.shadow * _smoothstep(across / 0.02 + 0.5))[..., None]
    spot = center - 0.25 * size * light[:2] / np.hypot(*light[:2])
    distance = np.hypot(x - spot[0], y - spot[1]) / size
    return (image + shot.glare * np.exp(-((distance / 0.18) ** 2))[..., None]).astype(np.float32)


def _apply_lighting(image, x, y, area, glossy, light, rng):
    """Uneven lighting, photographer's shadow, sunbeam and glare on glossy paper."""
    center = area.mean(0)
    gradient = rng.uniform(0.05, 0.45)
    level = np.exp(gradient * ((x - center[0]) * light[0] + (y - center[1]) * light[1]) / np.hypot(*light[:2]))
    if rng.random() < 0.5:  # shadow of the phone, hand or head
        a = rng.uniform(0, 2 * np.pi)
        side = np.array([np.cos(a), np.sin(a)])
        middle = center + side * rng.uniform(0.35, 0.75)
        b = rng.normal(0, 0.5) + a
        rx = (x - middle[0]) * np.cos(b) + (y - middle[1]) * np.sin(b)
        ry = -(x - middle[0]) * np.sin(b) + (y - middle[1]) * np.cos(b)
        ex, ey, corner = rng.uniform(0.15, 0.4), rng.uniform(0.2, 0.5), 0.1
        distance = _rectangle_distance(rx, ry, -ex, -ey, ex, ey) - corner
        penumbra = rng.uniform(0.04, 0.25)
        level = level * (1 - rng.uniform(0.2, 0.55) * _smoothstep(0.5 - distance / penumbra))
    if rng.random() < 0.15:  # sunlight through a window
        a = rng.uniform(0, np.pi)
        r = (x - center[0]) * np.cos(a) + (y - center[1]) * np.sin(a) + rng.uniform(-0.3, 0.3)
        band = _smoothstep((rng.uniform(0.12, 0.3) - np.abs(r)) / 0.05 + 0.5)
        level = level * (0.72 + 0.5 * band)
    image = image * level[..., None]
    if glossy and rng.random() < 0.55:
        p = center + rng.uniform(-0.45, 0.45, 2)
        a, l1, l2 = rng.uniform(0, np.pi), rng.uniform(0.12, 0.35), rng.uniform(0.05, 0.14)
        rx = (x - p[0]) * np.cos(a) + (y - p[1]) * np.sin(a)
        ry = -(x - p[0]) * np.sin(a) + (y - p[1]) * np.cos(a)
        image = image + (rng.uniform(0.08, 0.3) * np.exp(-((rx / l1) ** 2) - (ry / l2) ** 2))[..., None]
    return image.astype(np.float32)


def _apply_optics(image, depth, rng, shot: Shot):
    """Depth of field, slight motion blur and vignetting."""
    h, w = image.shape[:2]
    unit = max(h, w) / 2000
    focus = float(np.quantile(depth, rng.uniform(0.35, 0.65)))
    blur = np.abs(depth - focus) * rng.uniform(1.0, 5.0) * unit + rng.uniform(0.45, 1.0) * unit
    if rng.random() < 0.12:  # slightly missed focus
        blur = blur + rng.uniform(0.4, 0.8) * unit
    blur = blur + shot.defocus * unit
    levels = [0.45 * unit, 1.2 * unit, 2.6 * unit, 5.0 * unit]
    versions = [cv2.GaussianBlur(image, (0, 0), max(s, 0.3)) for s in levels]
    blur = np.clip(blur, levels[0], levels[-1]).astype(np.float32)
    result = np.zeros_like(image)
    for k in range(len(levels)):
        weight = np.interp(blur, levels, np.eye(len(levels))[k]).astype(np.float32)
        result += versions[k] * weight[..., None]
    if rng.random() < 0.25:
        length = rng.uniform(2, 4) * unit
        result = _shake(result, length, rng.uniform(0, np.pi))
    if shot.motion:
        result = _shake(result, shot.motion * unit, rng.uniform(0, np.pi))
    v, u = np.mgrid[0:h, 0:w].astype(np.float32)
    r2 = ((u - w / 2) ** 2 + (v - h / 2) ** 2) / (w * w + h * h) * 4
    return result * (1 - rng.uniform(0.05, 0.3) * r2)[..., None]


def _shake(image, length: float, angle: float):
    """Blur along a straight line."""
    n = max(int(np.ceil(length)) | 1, 3)
    kernel = np.zeros((n, n), np.float32)
    c = (n - 1) / 2
    for t in np.linspace(-length / 2, length / 2, max(40, 4 * n)):
        x, y = c + t * np.cos(angle), c + t * np.sin(angle)
        kernel[int(round(np.clip(y, 0, n - 1))), int(round(np.clip(x, 0, n - 1)))] += 1
    return cv2.filter2D(image, -1, kernel / kernel.sum(), borderType=cv2.BORDER_REFLECT_101)


def _apply_sensor(image, rng, shot: Shot) -> bytes:
    """White balance, exposure, noise, phone processing and JPEG compression."""
    h, w = image.shape[:2]
    warmth = rng.uniform(-1, 1)
    gains = np.array([1 + 0.09 * warmth, 1.0, 1 - 0.17 * warmth], np.float32)
    # Auto exposure: the phone aims for an average brightness.
    white = float(np.quantile(image[::8, ::8].mean(-1), 0.9))
    image = image * gains * (shot.exposure * rng.uniform(0.55, 0.88) / max(white, 0.05))
    strength = shot.noise * 10 ** rng.uniform(-4.0, -2.7)
    noise = rng.standard_normal((h, w, 3), dtype=np.float32)
    noise = 0.6 * noise + 0.9 * cv2.GaussianBlur(noise, (0, 0), 0.8)
    chroma = cv2.resize(rng.standard_normal((h // 4 + 1, w // 4 + 1, 3), dtype=np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    image = image + (noise + 0.35 * chroma) * np.sqrt(np.maximum(image, 0) * strength + strength * 0.02)
    image = np.clip(image, 0, None)
    image = np.where(image > 0.8, 0.8 + 0.2 * np.tanh((image - 0.8) / 0.2), image)  # soft highlights
    image = np.clip(image, 0, 1) ** (1 / 2.2)
    contrast = rng.uniform(0, 0.35)
    image = image * (1 - contrast) + _smoothstep(image) * contrast
    image = image + rng.uniform(0.2, 0.8) * (image - cv2.GaussianBlur(image, (0, 0), 1.6))
    eight_bits = np.round(np.clip(image, 0, 1) * 255).astype(np.uint8)
    if shot.detail < 1:
        small = cv2.resize(eight_bits, None, fx=shot.detail, fy=shot.detail, interpolation=cv2.INTER_AREA)
        eight_bits = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    quality = int(rng.integers(62, 96))
    quality = quality if shot.quality is None else shot.quality
    success, data = cv2.imencode(".jpg", eight_bits[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not success:
        raise RuntimeError("JPEG encoding failed.")
    return data.tobytes()
