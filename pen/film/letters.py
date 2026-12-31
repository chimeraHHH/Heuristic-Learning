"""The program's characters: on the floor, in a table, and flying from one to the other."""

from functools import cache

import cv2
import numpy as np
from PIL import Image, ImageDraw

from draw import blend, clip_box, code_font, font, smooth, stroke
from table import CHARS, SOURCE, STRING

ON_FLOOR, IN_TABLE, CYAN = (10, 62, 92), (74, 122, 158), np.array((0.05, 0.72, 1.0))
LEAVING = np.array((14, 96, 142))  # what ON_FLOOR looks like after the renderer's tone curve
BASELINE = 0.36  # how far below the middle of a cell the letters stand, in units of their size


class Page:
    """The whole program as it lies on the floor, seen the right way up from a camera with this azimuth."""

    WIDTH, HEIGHT, SIZE, LINE = 4096, 2048, 92, 72  # pixels, size of the letters, letters per line
    METRES = 1.36

    def __init__(self, azimuth=128, middle=(-0.10, 0.02)):
        self.text = SOURCE.rstrip("\n")
        self.first = self.text.index(STRING)
        self.advance = font("code", self.SIZE).getlength("M")
        self.left = (self.WIDTH - self.advance * self.LINE) / 2
        self.pitch = self.HEIGHT / (-(-len(self.text) // self.LINE) + 0.35)
        a = np.radians(azimuth)
        self.turn = np.array(((np.sin(a), np.cos(a), 0), (-np.cos(a), np.sin(a), 0), (0, 0, 1)))
        self.middle = np.array((*middle, 0.001))
        self.half = self.METRES / 2, self.METRES * self.HEIGHT / self.WIDTH / 2

    def start(self, i):
        """Left end of the baseline of character i, in pixels of the page."""
        line, place = np.divmod(i, self.LINE)
        return self.left + place * self.advance, (line + 0.82) * self.pitch

    def world(self, x, y):
        """Pixels of the page as points on the floor."""
        across, down = 2 * x / self.WIDTH - 1, 2 * y / self.HEIGHT - 1
        return np.stack((across * self.half[0], -down * self.half[1], 0 * x), -1) @ self.turn.T + self.middle

    def image(self, bright=()):
        page = Image.new("RGB", (self.WIDTH, self.HEIGHT))
        ink = ImageDraw.Draw(page)
        for i, char in enumerate(self.text):
            color = (190, 250, 255) if i in bright else ON_FLOOR
            ink.text(self.start(i), char, font=code_font(char, self.SIZE), fill=color, anchor="ls")
        return np.array(page)

    def column(self, c):
        """The places of the 22 characters of a column of the table."""
        return {self.first + c + 32 * row for row in range(22)}


class Table:
    """The string as 22 rows and 32 columns on the right side of the picture."""

    X, Y, WIDE, HIGH, GAP, SIZE = 978, 268, 25.4, 31.5, 26, 25

    def __init__(self, scale):
        self.scale, size = scale, round(self.SIZE * scale)
        self.pad = round(6 * scale)
        width, height = round(self.WIDE * scale) + 2 * self.pad, round(22 * self.HIGH * scale) + 2 * self.pad
        self.columns = []
        for c in range(32):
            mask = Image.new("L", (width, height))
            ink = ImageDraw.Draw(mask)
            for r in range(22):
                place = width / 2, self.pad + ((r + 0.5) * self.HIGH + BASELINE * self.SIZE) * scale
                ink.text(place, CHARS[r, c], font=code_font(CHARS[r, c], size), fill=255, anchor="ms")
            self.columns.append(np.array(mask))

    def left(self, c):
        return self.X + c * self.WIDE + c // 8 * self.GAP

    def middle(self, r):
        return self.Y + (r + 0.5) * self.HIGH

    def frame(self, c, dx, dy):
        x0, x1 = self.left(c) - dx, self.left(c) + self.WIDE + dx
        y0, y1 = self.Y - dy, self.Y + 22 * self.HIGH + dy
        return np.array(((x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0))) * self.scale

    def draw(self, image, light, shown, active, chosen):
        """shown: opacity of each column. active, chosen: {column: strength} for lit and for outlined columns."""
        for c, mask in enumerate(self.columns):
            lit = active.get(c, 0.0)
            x, y = round(self.left(c) * self.scale) - self.pad, round(self.Y * self.scale) - self.pad
            color = np.array(IN_TABLE) * (1 - lit) + 255.0 * lit
            blend(image, mask, x, y, color, shown[c] * (0.72 + 0.28 * lit))
            if lit:
                (x0, y0), (x1, y1) = self.frame(c, 1, 4)[[0, 2]].astype(int)
                light[y0:y1, x0:x1] += np.array((0.02, 0.20, 0.32), np.float32) * lit
                part = light[y : y + mask.shape[0], x : x + mask.shape[1]]
                part += mask[..., None].astype(np.float32) / 255 * np.array((0.04, 0.4, 0.64), np.float32) * lit
            if chosen.get(c, 0.0) > 0:
                stroke(light, self.frame(c, 2, 8), 2.2 * self.scale, CYAN * 0.9 * chosen[c])


@cache
def glyph(char, size):
    """Coverage of one character and the place in it that lies in the middle of its baseline."""
    face = code_font(char, size)
    wide, up, down = int(size * 1.1), int(size * 1.25), int(size * 0.45)
    mask = Image.new("L", (wide, up + down))
    ImageDraw.Draw(mask).text((wide / 2, up), char, font=face, fill=255, anchor="ms")
    return np.array(mask), np.array((wide / 2, up))


class Flight:
    """The table's characters leave the floor and fly to their places, one column after the other."""

    LENGTH, LANDED = 0.8, 1.5  # seconds of one flight, and when the last one is over
    SIZES = 92, 60, 40, 25

    def __init__(self, page, table):
        self.page, self.table = page, table
        row, col = np.divmod(np.arange(len(STRING)), 32)
        chance = np.random.default_rng(0).random((2, len(STRING)))
        self.leave = 0.05 + 0.53 * col / 31 + 0.12 * chance[0]
        self.arch = 40 + 70 * chance[1]
        x, y = page.start(page.first + np.arange(len(STRING)))
        x = x + page.advance / 2
        self.corners = [page.world(x + dx, y + dy) for dx, dy in ((0, 0), (0.3 * page.SIZE, 0), (0, -0.3 * page.SIZE))]
        baseline = table.middle(row) + BASELINE * table.SIZE
        self.goal = np.stack((table.left(col) + table.WIDE / 2, baseline), 1) * table.scale

    def draw(self, image, light, t, camera, alpha=1.0):
        """camera is the one of the shot before, which looks at the floor."""
        scale, em = self.table.scale, self.table.SIZE * self.table.scale
        place, right, up = (camera.project(corner)[0] for corner in self.corners)
        done = np.clip((t - self.leave) / self.LENGTH, 0, 1)
        k = smooth(done)[:, None]
        spot = place * (1 - k) + self.goal * k
        flying = np.sin(np.pi * done)
        spot[:, 1] -= flying * self.arch * scale
        shape = np.stack(((right - place) / 0.3, (place - up) / 0.3), 2) * (1 - k[..., None])
        shape += np.eye(2) * em * k[..., None]
        landed = np.exp(-np.maximum(t - self.leave - self.LENGTH, 0) / 0.09) * (done == 1)
        heat = 0.35 * flying + 0.8 * landed
        for i, char in enumerate(STRING):
            size = next((s for s in reversed(self.SIZES) if s * scale >= 0.8 * abs(shape[i]).max()), self.SIZES[0])
            mask, foot = glyph(char, max(8, round(size * scale)))
            turn = shape[i] / max(8, round(size * scale))
            h, w = mask.shape
            ends = (np.array(((0, 0), (w, 0), (0, h), (w, h))) - foot) @ turn.T + spot[i]
            box = clip_box(image.shape, ends.min(0) - 1, ends.max(0) + 1)
            if box is None:
                continue
            x0, y0, x1, y1 = box
            move = np.column_stack((turn, spot[i] - turn @ foot - (x0, y0)))
            tile = cv2.warpAffine(mask, move, (int(x1 - x0), int(y1 - y0)), flags=cv2.INTER_LINEAR)[..., None] / 255.0
            color = LEAVING * (1 - k[i]) + 0.72 * np.array(IN_TABLE) * k[i]
            part = image[y0:y1, x0:x1]
            np.maximum(part, (tile * color * alpha).astype(np.uint8), out=part)
            if heat[i] > 0.01:
                light[y0:y1, x0:x1] += (tile * CYAN * heat[i] * alpha).astype(np.float32)
