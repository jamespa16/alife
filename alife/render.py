"""Turn a World into an RGB frame for display."""

import math
import random

import torch

from .colors import species_rgb
from .config import (
    BIG_SIZE,
    BIG_SIZE2,
    BLOOM,
    BLOOM_RADIUS,
    BODY,
    DAYNIGHT,
    DEV,
    FLASH_MIN,
    PHERO_CH,
    PHERO_GLOW,
    PREDATION,
    STORMS,
    STRIKE_R,
    TERRAIN,
    TICK_MAX,
    TRAIL_DECAY,
    VOLCANO,
    VOLCANO_H,
    VOLCANO_R,
    VOLCANO_ROUGH,
    H,
    W,
)
from .world import blur, bucket, compiled, first_slots, light_at, torus_delta

# Glow colour per pheromone channel (cycled if there are more channels).
PHERO_COLORS = torch.tensor(
    [[1.0, 0.2, 0.8], [0.2, 0.9, 1.0], [1.0, 0.9, 0.2]], device=DEV
)[torch.arange(PHERO_CH) % 3]


PURPLE = torch.tensor([0.35, 0.0, 0.5], device=DEV)
FLASH = torch.tensor([1.0, 0.1, 0.1], device=DEV)
NIGHT_TINT = torch.tensor([0.2, 0.35, 1.0], device=DEV)
WALL_COLOR = torch.tensor([0.45, 0.45, 0.5], device=DEV)
CLOUD = torch.tensor([0.8, 0.83, 0.9], device=DEV)
BOLT = torch.tensor([0.75, 0.85, 1.0], device=DEV)
ROCK = torch.tensor([0.5, 0.4, 0.32], device=DEV)
ASH = torch.tensor([0.32, 0.3, 0.3], device=DEV)
SMOKE = torch.tensor([0.22, 0.2, 0.2], device=DEV)
EMBER = torch.tensor([1.0, 0.35, 0.05], device=DEV)
PLUME_PUFFS = 8  # smoke puffs per erupting vent, growing as they drift off
CLOUD_ARMS = 3  # spiral bands per storm
CLOUD_TWIST = 4.0  # how tightly the bands wind in
# Rain streaks: sparse speckles smeared along a diagonal, slid every frame. Made
# with their own generator so drawing never touches the sim's RNG stream.
_g = torch.Generator().manual_seed(7)
_n = (torch.rand(H, W, generator=_g) > 0.985).float()
STREAKS = torch.stack([_n.roll((k, k // 2), (0, 1)) for k in range(6)]).amax(0).to(DEV)


def storm_inputs(world):
    """The small per-storm tensors storm_layer needs (strength, profiles, size, spin)."""
    k = world.storm_strength()
    return (k, *world._profiles(), world.storm_r, world.storm_spin)


def storm_layer(storm, t):
    """Cloud cover [H, W] in [0, 1]: each storm's footprint (drawn sqrt(2) wider than
    its rain) broken into rotating spiral bands, with a clear eye. Render only.
    storm is storm_inputs(world), t the step as a 0-d tensor."""
    k, dx, dy, ex, ey, storm_r, storm_spin = storm
    gx, gy = dx[:, None, :], dy[:, :, None]  # broadcast to [S, H, W]
    # sqrt by hand: norm(dim=0) of a stacked [2, S, H, W] took ~33 ms on MPS.
    r = (gx**2 + gy**2).sqrt() / storm_r[:, None, None]  # in storm radii
    theta = torch.atan2(gy, gx)
    spin = storm_spin[:, None, None]
    phase = CLOUD_ARMS * theta - spin * (CLOUD_TWIST * r + 0.02 * t)
    bands = 0.55 + 0.45 * phase.sin()
    eye = 1 - torch.exp(-((r / 0.15) ** 2))
    foot = (
        k[:, None, None] * (ey[:, :, None] * ex[:, None, :]).sqrt()
    )  # sqrt(2) x wider
    return (foot * bands * eye).sum(0).clamp(max=1)


def lava_rgb(lava, elev, t):
    """Molten lava [H, W, 3] from a (smoothed) thickness grid: deep red where thin,
    orange to yellow-white where thick, with a slow crawl of darker crust."""
    heat = (lava * 3).tanh()
    crust = 0.8 + 0.2 * (0.7 * elev + 0.05 * t).sin()
    rgb = torch.stack([heat**0.5, 0.8 * heat**1.5, 0.45 * heat**4], -1)
    return rgb * crust[..., None]


def vent_spots(vent_pos, r):
    """A Gaussian spot of radius r on each vent [VOLCANO_N, H, W]."""
    gx = torus_delta(torch.arange(W, device=DEV) + 0.5, vent_pos[:, 0:1], W)
    gy = torus_delta(torch.arange(H, device=DEV) + 0.5, vent_pos[:, 1:2], H)
    return (
        torch.exp(-((gy / r) ** 2))[:, :, None]
        * torch.exp(-((gx / r) ** 2))[:, None, :]
    )


def hillshade(e):
    """Relief [H, W] around 0: slopes facing the top left are lit, the rest shaded."""
    return ((e.roll(1, 1) - e.roll(-1, 1)) + (e.roll(1, 0) - e.roll(-1, 0))).clamp(
        -1, 1
    )


def plume(world):
    """Smoke over the erupting vents [H, W] in [0, 1]: puffs that grow and thin as
    they drift off, the column swaying slowly. Separable Gaussians, so it is cheap."""
    on = (world.vent_left / 20).clamp(max=1)  # fades in and out
    k = torch.arange(PLUME_PUFFS, device=DEV, dtype=torch.float)
    sway = 0.6 + 0.4 * math.sin(world.t * 0.004)
    step = torch.tensor([math.cos(sway), -math.sin(sway)], device=DEV) * 0.35
    c = world.vent_pos[:, None] + step * VOLCANO_R * k[None, :, None]  # [V, P, 2]
    r = VOLCANO_R * (0.25 + 0.12 * k)  # [P]
    gx = torus_delta(torch.arange(W, device=DEV) + 0.5, c[..., 0:1], W) / r[:, None]
    gy = torus_delta(torch.arange(H, device=DEV) + 0.5, c[..., 1:2], H) / r[:, None]
    wgt = on[:, None] * 0.9**k  # [V, P]
    return torch.einsum(
        "vp,vph,vpw->hw", wgt, (-(gy**2)).exp(), (-(gx**2)).exp()
    ).clamp(max=1)


# The grid compositing is two long chains of elementwise ops over [H, W, 3], which
# eager mode runs as dozens of full-frame passes (about 25 ms a frame); compiled,
# they fuse into a few kernels. Their inputs are tensors only (scalars like t as 0-d
# tensors), so the compiled graphs never see a changing Python number and never
# recompile. The creature layer, all scatters, stays eager in render().


@compiled
def ground(food, phero, meat, poison, wall, ash, elev, vent_pos):
    """The land [H, W, 3]: food, scent, carrion, terrain, and the volcanoes' ash,
    rock, craters and relief."""
    img = torch.zeros(H, W, 3, device=DEV)
    img[..., 1] = food * 0.35
    if PHERO_CH:  # each scent channel as a coloured glow, [C, H, W] -> [H, W, 3]
        glow = (phero * PHERO_GLOW).tanh()
        img += torch.einsum("chw,cr->hwr", glow, PHERO_COLORS) * 0.6
    if PREDATION:  # carrion as a dull red glow
        img[..., 0] += (meat * 0.5).tanh() * 0.5
    if TERRAIN:  # poison as a purple stain, walls as solid grey
        img += poison[..., None] * PURPLE
        img = torch.where(wall[..., None], WALL_COLOR, img)
    if VOLCANO:  # ash darkens the soil (green shows through it), bare rock up
        # the cones, a dark crater on each vent, and relief shading: gentle on the
        # plains, strong on the mountains
        a = ash.clamp(0, 1)[..., None] * 0.6
        img = img * (1 - a) + ASH * a
        up = ((elev - VOLCANO_ROUGH) / VOLCANO_H).clamp(0, 1)[..., None] ** 0.6
        img = img * (1 - 0.8 * up) + ROCK * (0.8 * up)
        img = img * (
            1 - 0.85 * vent_spots(vent_pos, 4.0).sum(0).clamp(max=1)[..., None]
        )
        img = img * (1 + (0.15 + 2 * up) * hillshade(elev)[..., None])
    return img


@compiled
def lava_glow(lava, elev, vent_pos, vent_left, t):
    """Light given off by molten lava (lava: smoothed thickness) and by erupting
    craters, [H, W, 3]."""
    hot = lava_rgb(lava, elev, t)
    on = (vent_left / 20).clamp(max=1)  # erupting craters glow
    return (
        hot
        + EMBER * torch.einsum("v,vhw->hw", on, vent_spots(vent_pos, 4.0))[..., None]
    )


@compiled
def finish(img, trail, clock, storm, streaks, bloom, volc, bolt):
    """Light, weather and volcano glow over the land and the creature layer, as the
    [W, H, 3] uint8 frame. clock is [t, darkness]; bloom is the blurred creature
    layer; volc is (lava, lava_glow, its blur, heat, plume); streaks, bloom, the
    glow blur and bolt are None with effects off."""
    t, dark = clock[0], clock[1]
    if DAYNIGHT:  # night dims and blues the world, but creatures stay visible
        img = img * (1 - 0.7 * dark) + NIGHT_TINT * dark * 0.12
    if STORMS:  # the land darkens under a storm
        cloud = storm_layer(storm, t)[..., None]
        img = img * (1 - 0.6 * cloud)
    img = img + trail
    if bloom is not None:  # soft glow round the creatures
        img += BLOOM * bloom
    if STORMS:  # a cloud deck over everything, creatures showing through, and rain
        if streaks is not None:
            cloud = cloud * (0.8 + 0.4 * streaks[..., None])
        img = img * (1 - 0.6 * cloud) + CLOUD * (0.75 * cloud)
    if VOLCANO:  # lava glows through night and cloud; smoke lit orange from below
        lava, hot, hot_bloom, heat, smoke = volc
        img = img * (1 - (lava * 6).clamp(max=1)[..., None]) + hot
        if hot_bloom is not None:
            img += 0.7 * hot_bloom
        smoke = smoke[..., None]
        glow = heat[..., None].clamp(max=0.6)
        img = img * (1 - 0.75 * smoke) + smoke * (SMOKE + EMBER * glow)
    if bolt is not None:  # lightning: a hot glow at each fresh strike, and a sky flash
        b = bolt[:, 2]
        gx = torus_delta(torch.arange(W, device=DEV) + 0.5, bolt[:, 0:1], W)
        gy = torus_delta(torch.arange(H, device=DEV) + 0.5, bolt[:, 1:2], H)
        s2 = (3 * STRIKE_R) ** 2
        glow = torch.einsum(
            "s,sh,sw->hw", b, torch.exp(-(gy**2) / s2), torch.exp(-(gx**2) / s2)
        )
        img += BOLT * (glow[..., None] + 0.12 * b.max())
    img = img.clamp(max=1)
    return (img * 255).byte().permute(1, 0, 2).contiguous()


@torch.no_grad()
def render(world, mode, fx=True, highlight=None):
    """mode 0: lineage colour, mode 1: loop count, mode 2: diet (blue herbivore, red carnivore), mode 3: species. fx adds attack flashes and bloom. `highlight` (a species id) dims every other creature.
    Returns a [W, H, 3] uint8 array."""
    w = world
    img = ground(w.food, w.phero, w.meat, w.poison, w.wall, w.ash, w.elev, w.vent_pos)
    # Creatures leave glowing trails: the creature layer fades instead of clearing.
    if world.trail is None:
        world.trail = torch.zeros(H, W, 3, device=DEV)
    trail = world.trail.mul_(TRAIL_DECAY)
    # The living, padded with dead slots to a bucket size so MPS reuses its graphs
    # (see world.bucket). Padding is drawn to a spare pixel past the end, dropped.
    idx = first_slots(world.alive, bucket(int(world.alive.sum())))
    live = world.alive[idx]
    spots = []  # pixel per creature per draw() call, all scattered at once below

    def draw(x, y, on):
        spots.append(torch.where(on, (y % H) * W + x % W, H * W))

    cx = world.pos[idx, 0].long() % W
    cy = world.pos[idx, 1].long() % H
    if mode == 0:
        col = world.color[idx]
    elif mode == 1:
        col = world.palette[world.loops[idx]]
    elif mode == 3:  # species id -> hue by golden-ratio steps (-1 = unassigned: grey)
        col = species_rgb(world.species[idx])
    else:
        d = world.diet[idx]
        col = torch.stack([d, torch.full_like(d, 0.25), 1 - d], 1)
    if fx and PREDATION and world.atk_vis is not None:  # attackers flash red
        a = world.atk_vis[idx]
        a = ((a - FLASH_MIN) / (1 - FLASH_MIN)).clamp(0, 1)[:, None]
        col = col + (FLASH - col) * a
    if highlight is not None:  # render-only: the chosen species bright, the rest dim
        mine = (world.species[idx] == highlight)[:, None]
        col = torch.where(mine, col * 0.5 + 0.5, col * 0.2)
    draw(cx, cy, live)
    if BODY:  # big bodies cover more pixels: 2x2 above BIG_SIZE, 3x3 above BIG_SIZE2
        size = world.body[idx, 0]
        for lo, hi, thr in ((0, 2, BIG_SIZE), (-1, 2, BIG_SIZE2)):
            big = live & (size > thr)  # a mask, not a gather: shapes stay fixed
            for dy in range(lo, hi):
                for dx in range(lo, hi):
                    draw(cx + dx, cy + dy, big)
    # One scatter of [r, g, b, 1] rows; the 4th channel marks the pixels drawn.
    # Where creatures overlap, one of them wins, as with separate scatters.
    lay = torch.zeros(H * W + 1, 4, device=DEV)
    rgba = torch.cat([col, torch.ones_like(col[:, :1])], 1)
    lay[torch.cat(spots)] = rgba.repeat(len(spots), 1)
    lay = lay[:-1].view(H, W, 4)
    trail.copy_(torch.where(lay[..., 3:] > 0, lay[..., :3], trail))

    t = world.t
    clock = torch.tensor([float(t), 1 - light_at(t)], device=DEV)
    storm = storm_inputs(world) if STORMS else None
    streaks = STREAKS.roll((3 * t % H, t % W), (0, 1)) if STORMS and fx else None
    # The blurs run here, eagerly, between the compiled parts: compiled, the box
    # blurs were about 3x slower than MPS's own pooling.
    bloom = hot_bloom = None
    if fx and BLOOM:  # a narrow and a wide blur of the creature layer
        lay = trail.permute(2, 0, 1)
        bloom = (blur(lay, BLOOM_RADIUS) + blur(lay, 3 * BLOOM_RADIUS)).permute(1, 2, 0)
    volc = None
    if VOLCANO:
        lava = blur(w.lava, 1)  # the flow is speckled cell to cell
        hot = lava_glow(lava, w.elev, w.vent_pos, w.vent_left, clock[0])
        if fx and BLOOM:
            hot_bloom = blur(hot.permute(2, 0, 1), 2 * BLOOM_RADIUS).permute(1, 2, 0)
        heat = blur(w.lava.clamp(max=2), 8)  # smoke is lit by the lava below
        volc = (lava, hot, hot_bloom, heat, plume(world))
    bolt = w.bolt if fx and STORMS else None
    frame = finish(img, trail, clock, storm, streaks, bloom, volc, bolt)
    return frame.cpu().numpy()


@torch.no_grad()
def heading_ticks(world, rect):
    """Creatures inside rect (x, y, w, h in frame pixels) as a list of (x, y, heading)
    Python floats (pygame.draw rejects numpy float32), at most TICK_MAX of them: the
    only host copy of the zoomed view."""
    x, y, w, h = rect
    p = world.pos
    m = world.alive & (p[:, 0] >= x) & (p[:, 0] < x + w) & (p[:, 1] >= y)
    idx = (m & (p[:, 1] < y + h)).nonzero().squeeze(1)[:TICK_MAX]
    return torch.cat([p[idx], world.heading[idx, None]], 1).tolist()


@torch.no_grad()
def bolts(world, fade=0.05):
    """Lightning flashes still bright enough to draw, as host (x, y, brightness)
    floats. One tiny copy per frame."""
    return [b for b in world.bolt.tolist() if b[2] > fade]


@torch.no_grad()
def vents(world):
    """Each vent as host (x, y, erupting) values: one tiny copy per frame."""
    on = (world.vent_left > 0).float()[:, None]
    return [(x, y, bool(e)) for x, y, e in torch.cat([world.vent_pos, on], 1).tolist()]


def bolt_lines(x, y, length, seed, forks=4, segs=6):
    """A forked lightning bolt from (x, y) as polylines [[(x, y), ...], ...]: forks
    jagged arms of `length`, splitting once more partway. Pure Python with its own
    random.Random(seed), so a strike keeps its shape across frames and the sim's
    RNG is never touched."""
    rnd = random.Random(seed)
    out = []

    def arm(px, py, a, n, step):
        pts = [(px, py)]
        for i in range(n):
            a += rnd.uniform(-0.7, 0.7)
            px, py = px + step * math.cos(a), py + step * math.sin(a)
            pts.append((px, py))
            if n >= 2 and i == n // 2 and rnd.random() < 0.6:  # a side branch
                arm(
                    px,
                    py,
                    a + rnd.choice((-1, 1)) * rnd.uniform(0.4, 1.0),
                    n // 2,
                    step * 0.7,
                )
        out.append(pts)

    a0 = rnd.uniform(0, math.tau)
    for i in range(forks):
        arm(
            x,
            y,
            a0 + math.tau * i / forks + rnd.uniform(-0.4, 0.4),
            segs,
            length / segs,
        )
    return out
