"""The flat side of the film: light that adds up, glow, and words in two languages."""

from functools import cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONTS = "/usr/share/fonts/"
LATIN = {
    "bold": FONTS + "opentype/inter/InterDisplay-Bold.otf",
    "semi": FONTS + "opentype/inter/InterDisplay-SemiBold.otf",
    "medium": FONTS + "opentype/inter/InterDisplay-Medium.otf",
    "mono": FONTS + "truetype/jetbrains-mono/JetBrainsMono-Medium.ttf",
    "code": FONTS + "truetype/jetbrains-mono/JetBrainsMono-Bold.ttf",
    "spare": FONTS + "truetype/dejavu/DejaVuSansMono-Bold.ttf",
}
CHINESE = {
    "bold": FONTS + "opentype/noto/NotoSansCJK-Bold.ttc",
    "semi": FONTS + "opentype/noto/NotoSansCJK-Bold.ttc",
    "medium": FONTS + "opentype/noto/NotoSansCJK-Regular.ttc",
}
WHITE, SOFT, DIM = (255, 255, 255), (215, 224, 234), (150, 165, 185)
HALO = ((3, 0.9), (11, 0.75), (35, 0.5), (90, 0.28))  # width in pixels at 1080p and strength of each blur


def smooth(x, a=0.0, b=1.0):
    x = np.clip((x - a) / (b - a), 0, 1)
    return x * x * (3 - 2 * x)


def settle(x, a=0.0, b=1.0):
    """Fast at first, then slower and slower."""
    return 1 - (1 - np.clip((x - a) / (b - a), 0, 1)) ** 3


def window(t, a, b, fade=0.3):
    return float(smooth(t, a, a + fade) * (1 - smooth(t, b - fade, b)))


# Light -----------------------------------------------------------------------------------------------------------


def clip_box(shape, low, high):
    """Whole pixels of a box that lie in the picture: x0, y0, x1, y1, or None."""
    x0, y0 = np.maximum(np.floor(low).astype(int), 0)
    x1, y1 = np.minimum(np.ceil(high).astype(int), (shape[1], shape[0]))
    return (x0, y0, x1, y1) if x1 > x0 and y1 > y0 else None


def stroke(light, points, width, color, strength=None, hidden=None):
    """Add a line of light. Width and strength may differ from point to point; hidden points are left out.

    The pieces are merged by maximum first, so the joints between them are not brighter than the rest.
    """
    points = np.asarray(points, float)
    width = np.broadcast_to(width, len(points)).astype(float)
    strength = np.ones(len(points)) if strength is None else np.asarray(strength, float)
    seen = np.isfinite(points).all(1) if hidden is None else np.isfinite(points).all(1) & ~hidden
    margin = 2 * width.max() + 3
    if seen.sum() < 2:
        return
    box = clip_box(light.shape, points[seen].min(0) - margin, points[seen].max(0) + margin)
    if box is None:
        return
    x0, y0, x1, y1 = box
    tile = np.zeros((y1 - y0, x1 - x0), np.uint8)
    at = np.round((np.nan_to_num(points) - (x0, y0)) * 16).clip(-2e6, 2e6).astype(int)
    middle = (strength[:-1] + strength[1:]) / 2
    for i in np.argsort(middle, kind="stable"):
        if middle[i] > 0.004 and seen[i] and seen[i + 1]:
            w = (width[i] + width[i + 1]) / 2
            ends = tuple(map(int, at[i])), tuple(map(int, at[i + 1]))
            cv2.line(tile, *ends, int(255 * middle[i] * min(1.0, w)), max(1, int(round(w))), cv2.LINE_AA, 4)
    light[y0:y1, x0:x1] += tile[..., None].astype(np.float32) / 255 * np.asarray(color, np.float32)


def fill(light, corners, color):
    corners = np.asarray(corners, float)
    box = clip_box(light.shape, corners.min(0) - 2, corners.max(0) + 2) if np.isfinite(corners).all() else None
    if box is None:
        return
    x0, y0, x1, y1 = box
    tile = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillPoly(tile, [np.round((corners - (x0, y0)) * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
    light[y0:y1, x0:x1] += tile[..., None].astype(np.float32) / 255 * np.asarray(color, np.float32)


def glow(image, light, halo=HALO):
    """The picture with the light and its halo on top. Light never clips, it only gets closer to white."""
    height, width = light.shape[:2]
    total = light.copy()
    small = cv2.resize(light, (width // 4, height // 4), interpolation=cv2.INTER_AREA)
    for size, strength in halo:
        size = size * height / 1080
        if size < 6:
            blurred = cv2.GaussianBlur(light, (0, 0), size)
        else:
            blurred = cv2.GaussianBlur(small, (0, 0), size / 4)
            blurred = cv2.resize(blurred, (width, height), interpolation=cv2.INTER_LINEAR)
        total += strength * blurred
    rest = 1 - image.astype(np.float32) / 255
    return (255 * (1 - rest * np.exp(-np.maximum(total, 0)))).clip(0, 255).astype(np.uint8)


# Words -----------------------------------------------------------------------------------------------------------


def is_chinese(text):
    return any("\u2e80" <= c <= "\uffef" for c in text)


@cache
def font(kind, size, chinese=False):
    if chinese:
        return ImageFont.truetype(CHINESE[kind], size, index=2)
    return ImageFont.truetype(LATIN[kind], size)


@cache
def code_font(char, size):
    """JetBrains Mono, or DejaVu for the few letters of the program that it does not have."""
    first = font("code", size)
    shape, missing = first.getmask(char), first.getmask("\uffff")
    same = shape.size == missing.size and bytes(shape) == bytes(missing)
    return font("spare", int(size * 0.97)) if same else first


@cache
def text_mask(text, kind, size):
    """Coverage of a line of text and where it lies relative to the start of its baseline."""
    face, pad = font(kind, size, is_chinese(text)), 2
    x0, y0, x1, y1 = face.getbbox(text, anchor="ls")
    image = Image.new("L", (x1 - x0 + 2 * pad, y1 - y0 + 2 * pad))
    ImageDraw.Draw(image).text((pad - x0, pad - y0), text, font=face, fill=255, anchor="ls")
    return np.array(image), x0 - pad, y0 - pad


def blend(image, mask, x, y, color, alpha):
    height, width = image.shape[:2]
    top, bottom = max(0, -y), min(mask.shape[0], height - y)
    left, right = max(0, -x), min(mask.shape[1], width - x)
    if bottom <= top or right <= left:
        return
    cover = np.clip(mask[top:bottom, left:right, None].astype(np.float32) / 255 * alpha, 0, 1)
    part = image[y + top : y + bottom, x + left : x + right]
    part[:] = (part * (1 - cover) + np.array(color, np.float32) * cover + 0.5).astype(np.uint8)


class Writer:
    """Writes on a picture. Places and sizes are pixels of a 1920x1080 picture, a text is (English, Chinese)."""

    def __init__(self, image, chinese):
        self.image, self.chinese, self.scale = image, chinese, image.shape[0] / 1080

    def pick(self, text):
        return text if isinstance(text, str) else text[self.chinese]

    def length(self, text, kind, size):
        text = self.pick(text)
        return font(kind, round(size * self.scale), is_chinese(text)).getlength(text) / self.scale

    def put(self, text, x, y, kind, size, color=WHITE, alpha=1.0, anchor="left"):
        """One line of text; x, y is the left end, the middle or the right end of its baseline."""
        text, scale = self.pick(text), self.scale
        if alpha <= 0.003:
            return
        x -= {"left": 0, "middle": 0.5, "right": 1}[anchor] * self.length(text, kind, size)
        pixels = round(size * scale)
        mask, dx, dy = text_mask(text, kind, pixels)
        x, y, blur = round(x * scale + dx), round(y * scale + dy), max(2, pixels // 7)
        shadow = cv2.GaussianBlur(np.pad(mask, 3 * blur), (0, 0), blur)
        blend(self.image, shadow, x - 3 * blur, y - 3 * blur + max(1, pixels // 24), (0, 0, 0), alpha * 0.8)
        blend(self.image, mask, x, y, color, alpha)

    def shade(self, x0, y0, x1, y1, strength):
        """Darken an area with soft edges, so that words on it are easy to read."""
        height, width = self.image.shape[:2]
        mask, k = np.zeros((height // 8, width // 8), np.float32), self.scale / 8
        cv2.rectangle(mask, (int(x0 * k), int(y0 * k)), (int(x1 * k), int(y1 * k)), 1.0, -1)
        mask = cv2.resize(cv2.GaussianBlur(mask, (0, 0), height / 144), (width, height))
        self.image[:] = (self.image * (1 - strength * mask[..., None])).astype(np.uint8)
