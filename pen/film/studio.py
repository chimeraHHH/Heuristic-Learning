"""The light around the hand: soft boxes and coloured strips in the dark, as a cube map that Filament can read."""

import struct

import numpy as np

SIZES = (128, 64, 32, 16, 8)  # one map per roughness, from mirror to matt


def cube(n):
    """Directions of all texels, faces in the order +x -x +y -y +z -z, and their solid angles."""
    c = (np.arange(n) + 0.5) / n * 2 - 1
    v, u = np.meshgrid(c, c, indexing="ij")
    one = np.ones_like(u)
    faces = (one, -v, -u), (-one, -v, u), (u, one, v), (u, -one, -v), (u, -v, one), (-u, -v, -one)
    d = np.stack([np.stack(face, -1) for face in faces])
    length = np.linalg.norm(d, axis=-1, keepdims=True)
    return d / length, 4 / n**2 / length[..., 0] ** 3


def box(d, center, up, width, height, soft):
    """A soft-edged rectangle seen in this direction; width and height in units of tan(angle)."""
    center = np.array(center, float) / np.linalg.norm(center)
    right = np.cross(up, center)
    right /= np.linalg.norm(right)
    z = d @ center
    front = np.maximum(z, 0.05)

    def edge(axis, size):
        x = np.where(z > 0.05, d @ axis / front, 9)
        return 1 / (1 + np.exp(np.clip((abs(x) - size) / (soft * 0.5), -40, 40)))

    return (edge(right, width) * edge(np.cross(center, right), height) * (z > 0.05))[..., None]


def radiance(d):
    """Colour and brightness of the studio in directions d; Filament's y axis points up, MuJoCo's z axis does."""
    x, y, z = np.moveaxis(d, -1, 0)
    d = np.stack((x, -z, y), -1)
    sky = np.array((0.10, 0.125, 0.17)) * (0.35 + 1.1 * np.clip(y * 0.5 + 0.5, 0, 1)[..., None] ** 1.5)
    return (
        sky
        + box(d, (-0.10, -0.75, 1), (1, 0, 0), 0.42, 0.95, 0.10) * (7.5, 7.3, 7.0)  # above the wrist
        + box(d, (-0.35, 1.0, 0.75), (1, 0, 0), 0.22, 0.9, 0.10) * (3.6, 4.4, 5.4)  # above the fingers
        + box(d, (-1, 0.15, 0.42), (0, 0, 1), 0.16, 0.75, 0.08) * (0.9, 6.0, 9.5)  # a cyan strip
        + box(d, (1, -0.1, 0.40), (0, 0, 1), 0.14, 0.70, 0.08) * (9.5, 3.9, 1.2)  # an amber strip
    )


def blurred(n, roughness, samples):
    """The map that a surface of this roughness reflects (GGX)."""
    d = cube(n)[0]
    if roughness < 1e-3:
        return radiance(d)
    source, weight, light = samples
    flat, a2, out = d.reshape(-1, 3), roughness**4, []
    for part in np.array_split(flat, max(1, len(flat) // 512)):
        facing = part @ source.T
        k = np.where(facing > 0, a2 / (np.clip((1 + facing) / 2, 0, 1) * (a2 - 1) + 1) ** 2 * facing, 0) * weight
        out.append(k @ light / k.sum(1, keepdims=True))
    return np.concatenate(out).reshape(d.shape)


def harmonics(samples):
    """Nine colours that describe the light on a matt surface."""
    d = cube(8)[0].reshape(-1, 3)
    source, weight, light = samples
    light = np.clip(d @ source.T, 0, 1) * weight @ light / np.pi
    x, y, z = d.T
    basis = np.stack((np.ones_like(x), y, z, x, x * y, y * z, 3 * z * z - 1, z * x, x * x - y * y), 1)
    return np.linalg.lstsq(basis, light, rcond=None)[0]


def small_float(value, bits):
    """The unsigned floats with 6 or 5 bits after the point that are packed into R11F_G11F_B10F."""
    value = np.clip(value, 0, 60000).astype(float)
    power = np.clip(np.floor(np.log2(np.maximum(value, 1e-9))), -14, 15)
    rest = np.round((value / 2.0**power - 1) * 2**bits)
    full = rest >= 2**bits
    normal = (power + full + 15) * 2**bits + np.where(full, 0, rest)
    return np.where(value < 2.0**-14, np.round(value * 2.0**14 * 2**bits), normal).astype(np.uint32)


def ktx():
    """The whole environment as the bytes of a KTX file, with the harmonics as Filament's "sh" entry."""
    directions, weight = cube(48)
    samples = directions.reshape(-1, 3), weight.reshape(-1), radiance(directions).reshape(-1, 3)
    levels = np.arange(len(SIZES)) / (len(SIZES) - 1)
    text = "".join("%g %g %g\n" % tuple(color) for color in harmonics(samples)).encode()
    entry = b"sh\0" + text + b"\0"
    entry = struct.pack("<I", len(entry)) + entry
    entry += b"\0" * (-len(entry) % 4)
    kind, rgb = 0x8C3A, 0x1907  # GL_R11F_G11F_B10F, GL_RGB
    head = (0x04030201, kind, 1, rgb, kind, kind, SIZES[0], SIZES[0], 0, 0, 6, len(SIZES), len(entry))
    out = b"\xabKTX 11\xbb\r\n\x1a\n" + struct.pack("<13I", *head) + entry
    for n, level in zip(SIZES, levels):
        r, g, b = np.moveaxis(blurred(n, 1 - np.sqrt(1 - level), samples), -1, 0)
        pixels = small_float(r, 6) | small_float(g, 6) << 11 | small_float(b, 5) << 22
        out += struct.pack("<I", pixels[0].size * 4) + pixels.astype("<u4").tobytes()
    return out
