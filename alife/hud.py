"""Live HUD: population and trait graphs plus the loop-count histogram, and the
day/night clock.

draw_hud is a pure function of the census history and draw_clock of t, so both
can be tested headlessly.
It is imported only after config overrides, like the other sim modules."""

import math

import pygame

from .config import CLOCK_SIZE, DAY_PERIOD, HUD_H, HUD_W, K_MAX, TAU
from .world import light_at

BG = (0, 0, 0, 170)
GRID = (90, 90, 90)
WHITE = (235, 235, 235)
BLUE = (90, 150, 255)
RED = (255, 90, 90)
DAY = (120, 185, 255)
NIGHT = (20, 25, 60)
SUN = (255, 210, 80)
MOON = (215, 220, 240)
PAD = 6


def _line(surf, rect, ys, hi, color, lo=0.0):
    """Polyline of ys scaled from [lo, hi] into rect, oldest sample at the left."""
    n = len(ys)
    if n < 2 or hi <= lo:
        return
    pts = [
        (
            rect.x + rect.w * i / (n - 1),
            rect.bottom - rect.h * min(max((y - lo) / (hi - lo), 0.0), 1.0),
        )
        for i, y in enumerate(ys)
    ]
    pygame.draw.lines(surf, color, False, pts)


def _label(surf, font, text, pos, color=WHITE):
    if font is not None:
        surf.blit(font.render(text, True, color), pos)


def draw_hud(surf, rows, font=None):
    """Draw graphs from `rows` (a list of census() dicts, oldest first) onto `surf`.

    Panels: population (+ carnivores), mean loop count (+ mean diet, both scaled
    to their own ranges), and the latest loop-count histogram. Padding and label
    room scale with the surface height, so a bigger surface (make_hud) is just
    a bigger HUD."""
    surf.fill(BG)
    w, h = surf.get_size()
    k = h / HUD_H
    pad, lab = round(PAD * k), round(8 * k)  # lab: half the label strip
    panel_h = (h - 4 * pad) // 3
    area = [
        pygame.Rect(pad, pad + i * (panel_h + pad), w - 2 * pad, panel_h)
        for i in range(3)
    ]
    for r in area:
        pygame.draw.rect(surf, GRID, r, 1)
    if not rows:
        return
    last = rows[-1]
    top = area[0].inflate(-2, -2 * lab).move(0, lab)

    pop = [r["pop"] for r in rows]
    hi = max(max(pop), 1)
    _line(surf, top, pop, hi, WHITE)
    text = f"pop {last['pop']} (max {hi})"
    if "carnivores" in last:
        _line(surf, top, [r["carnivores"] for r in rows], hi, RED)
        text += f"  carn {last['carnivores']}"
    _label(surf, font, text, (area[0].x + 3, area[0].y + 1))

    mid = area[1].inflate(-2, -2 * lab).move(0, lab)
    _line(surf, mid, [r["mean_loops"] for r in rows], K_MAX, BLUE, lo=1.0)
    text = f"loops {last['mean_loops']:.2f}"
    if "mean_diet" in last:
        _line(surf, mid, [r["mean_diet"] for r in rows], 1.0, RED)
        text += f"  diet {last['mean_diet']:.2f}"
    if "mean_give" in last:
        text += f"  give {last['mean_give']:.3f}"
    _label(surf, font, text, (area[1].x + 3, area[1].y + 1), BLUE)

    bars = [last.get(f"loops_{k}", 0) for k in range(1, K_MAX + 1)]
    box = area[2].inflate(-2, -2 * lab).move(0, lab)
    top_bar = max(max(bars), 1)
    bw = box.w / K_MAX
    for k, n in enumerate(bars):
        bh = round(box.h * n / top_bar)
        pygame.draw.rect(
            surf, BLUE, (box.x + k * bw + 1, box.bottom - bh, max(bw - 2, 1), bh)
        )
    _label(surf, font, "loop-count histogram", (area[2].x + 3, area[2].y + 1))


def make_hud(scale=1.0):
    """(surface, font) for draw_hud, `scale` times the HUD_W x HUD_H size; the
    font is None if pygame.font is unavailable."""
    try:
        pygame.font.init()
        font = pygame.font.Font(None, round(16 * scale))
    except (pygame.error, NotImplementedError):
        font = None
    size = (round(HUD_W * scale), round(HUD_H * scale))
    return pygame.Surface(size, pygame.SRCALPHA), font


def _dial(phase, cx, cy, r):
    """Point at radius r for a phase of the day in [0, 1): noon (light peak, phase
    0.25) at the top, running clockwise through dusk and midnight to dawn."""
    a = TAU * (phase - 0.25)
    return cx + r * math.sin(a), cy - r * math.cos(a)


def draw_clock(surf, t, font=None):
    """Draw the day/night clock for step t onto `surf` (from make_clock): a dial
    shaded by light_at over one DAY_PERIOD, a hand with a sun or moon at the
    current time of day, and a "day N  light%" label underneath."""
    surf.fill((0, 0, 0, 0))
    w, h = surf.get_size()
    d = h * CLOCK_SIZE // (CLOCK_SIZE + 16)  # dial diameter; the label goes below
    cx, cy, r = w / 2, d / 2, d / 2 - 2
    pygame.draw.circle(surf, BG, (cx, cy), d / 2)
    segs = 96
    for i in range(segs):  # wedges coloured by the light at their time of day
        p0, p1 = i / segs, (i + 1) / segs
        f = light_at((p0 + p1) / 2 * DAY_PERIOD)
        col = tuple(round(n + (b - n) * f) for n, b in zip(NIGHT, DAY))
        pts = [(cx, cy), _dial(p0, cx, cy, r), _dial(p1, cx, cy, r)]
        pygame.draw.polygon(surf, col, pts)
    pygame.draw.circle(surf, GRID, (cx, cy), r, 1)
    phase = (t % DAY_PERIOD) / DAY_PERIOD
    light = light_at(t)
    pygame.draw.line(
        surf, WHITE, (cx, cy), _dial(phase, cx, cy, r * 0.62), max(round(d / 36), 1)
    )
    pygame.draw.circle(surf, WHITE, (cx, cy), max(d / 30, 1))
    body = _dial(phase, cx, cy, r * 0.72)
    pygame.draw.circle(surf, SUN if light >= 0.5 else MOON, body, max(d / 10, 2))
    if font is not None:
        text = font.render(f"day {t // DAY_PERIOD + 1}  {light:.0%}", True, WHITE)
        tw = text.get_width()
        pygame.draw.rect(surf, BG, ((w - tw) / 2 - 3, d + 1, tw + 6, h - d - 1))
        surf.blit(text, ((w - tw) / 2, d + 2))


def make_clock(scale=1.0):
    """Surface for draw_clock, scaled like make_hud: a CLOCK_SIZE dial with room
    for the label below it (and beside it, as the label can be wider)."""
    d = round(CLOCK_SIZE * scale)
    return pygame.Surface((round(1.5 * d), d + round(16 * scale)), pygame.SRCALPHA)
