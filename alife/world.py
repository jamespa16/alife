"""Simulation state and the eat / sense / act / reproduce step."""

import math
import warnings

import torch
import torch.nn.functional as F

from . import brain, config
from .config import (
    ASH_DECAY,
    ASH_FERT,
    ATTACK_BIAS,
    ATTACK_COST,
    ATTACK_RATE,
    BASE_COST,
    BODY,
    BODY_INIT,
    BODY_MAX,
    BODY_MIN,
    BODY_MUT_STD,
    BOLT_FADE,
    BOMB_DIST,
    BOMB_LAVA,
    BOMB_P,
    BOMB_R,
    COMPILE,
    CONTRAST_GAIN,
    DAY_PERIOD,
    DAYNIGHT,
    DEV,
    DIET_INIT,
    DIET_MUT_STD,
    DILUTE,
    EAT_RATE,
    ERUPT_STEPS,
    FERT_DRIFT,
    FLOCK,
    FOOD_EPS,
    FOOD_GAIN,
    FOOD_GROWTH,
    GIVE_BIAS,
    GIVE_COST,
    GIVE_FLOOR,
    GIVE_RATE,
    INIT_FANIN,
    K_MAX,
    LAVA_COOL,
    LAVA_FLOW,
    LAVA_KILL,
    LAVA_MIN,
    LAVA_RATE,
    LAVA_SPREAD,
    LOOP_MUT_P,
    MAX_AGE,
    MAX_SPEED,
    MAX_TURN,
    MEAT_DECAY,
    MEAT_DROP,
    MEAT_EAT_RATE,
    METEOR_R,
    MOVE_COST,
    MUT_STD,
    N_HID,
    N_INIT,
    N_MAX,
    NIGHT_GROWTH,
    NIGHT_SENSE,
    PHERO_CH,
    PHERO_COST,
    PHERO_DECAY,
    PHERO_DEPOSIT,
    PHERO_DIFFUSE,
    PHERO_RADIUS,
    PICK_INIT,
    PICK_MUT_STD,
    PLAGUE_DRAIN,
    PLAGUE_RECOVER,
    PLAGUE_SPREAD,
    PLAGUE_START,
    PLAGUE_STEPS,
    POISON_DRAIN,
    POISON_FRAC,
    PREDATION,
    REPRO_E,
    RING_FRAMES,
    SEASON_AMP,
    SEASON_PERIOD,
    SENSE_ANGLES,
    SENSE_COST,
    SENSE_DIST,
    SENSE_GAIN,
    SENSE_NORM,
    SEX,
    SEX_COST,
    SHARE,
    SIZE_COST,
    SPECIES,
    SPECIES_DIST,
    SPECIES_EVERY,
    SPECIES_NEW_MAX,
    SPEED_COST,
    STORM_GAP,
    STORM_GROWTH,
    STORM_LIFE,
    STORM_N,
    STORM_R,
    STORM_SPEED,
    STORM_WANDER,
    STORM_WIND,
    STORMS,
    STRIKE_P,
    STRIKE_R,
    TAU,
    TERRAIN,
    TERRAIN_SCALE,
    THINK_COST,
    TURN_COST,
    VOLCANO,
    VOLCANO_GAP,
    VOLCANO_H,
    VOLCANO_N,
    VOLCANO_R,
    VOLCANO_ROUGH,
    WALL_FRAC,
    G,
    H,
    W,
)


def blur(g, r=4):
    """Box blur with wrap-around, so sensors see a neighbourhood, not one cell.

    Works on [H, W] or on a stack [C, H, W] (each channel blurred separately)."""
    flat = g.reshape(-1, 1, *g.shape[-2:])
    out = F.avg_pool2d(F.pad(flat, (r,) * 4, mode="circular"), 2 * r + 1, 1)
    return out.reshape(g.shape)


NBRS4 = ((1, 0), (-1, 0), (0, 1), (0, -1))  # (dy, dx); 8 looked no better, cost 2x


def light_at(t):
    """Light level in [0, 1] at step t: a sine squashed so days have a flat noon and
    a flat midnight (clamp(0.5 + 0.75 sin)), roughly 60% light. A function of t only."""
    return min(max(0.5 + 0.75 * math.sin(TAU * t / DAY_PERIOD), 0.0), 1.0)


def bucket(n):
    """Round a count up to one of a few fixed sizes (4 per octave, multiples of at
    least 1024, at most N_MAX). MPS compiles a graph per tensor shape, so ops on a
    count that changes every step (the living, the eligible) recompiled every step
    and left the GPU idle; padded to buckets, they reuse a cached graph."""
    q = max(1024, 1 << max(n.bit_length() - 3, 0))
    return min(-(-n // q) * q, N_MAX)


def first_slots(mask, k):
    """k distinct slot indices: the set slots of mask in ascending order, then
    unset ones as padding. One sort, a fixed shape per k, no host sync."""
    return (~mask).byte().argsort(stable=True)[:k]


def torus_delta(p, c, size):
    """Shortest wrapped offset p - c on the torus (any shapes that broadcast to [..., 2])."""
    half = size / 2
    return (p - c + half) % size - half


def compiled(fn):
    """fn under torch.compile, which fuses a chain of elementwise grid ops into a
    few kernels (the lava flow: 3 ms to 0.3 on MPS). Runs stay reproducible per
    seed, but differ from COMPILE=0 runs in the last bits (x ** 4 compiles to
    multiplies, say), and so drift apart. Falls back to eager, with a warning, if
    this backend can't compile. Pass tensors, not changing Python numbers: shapes
    are static, so a new number means a recompile."""
    if not COMPILE:
        return fn
    fast = torch.compile(fn, dynamic=False)

    def run(*args):
        nonlocal fast
        try:
            return fast(*args)
        except Exception as e:  # noqa: BLE001 (no toolchain, unsupported backend...)
            warnings.warn(f"torch.compile failed, {fn.__name__} runs eagerly: {e}")
            fast = fn
            return fn(*args)

    return run


@compiled
def flow_and_cool(lava, elev, wall):
    """One step of lava physics on the grid; returns (lava, rock set this step).

    Flow: a cell with lower 4-neighbours (ground plus lava) passes LAVA_FLOW of
    its lava on, split among them by slope ** LAVA_SPREAD, so streams pick out
    the valleys and pits fill until they spill. Rolls only: deterministic.
    Cool: each covered cell loses LAVA_COOL to rock per step (a crust, so thick
    flows run on while thin films set), and anything thinner than LAVA_MIN sets
    at once."""
    surf = elev + lava
    if TERRAIN:
        surf = surf + 1e3 * wall  # walls are cliffs lava never climbs
    # Drops are scaled by the steepest before the power, so tiny slopes can't
    # underflow: tot is at least 1 wherever anything flows, and mass is kept.
    d = [(surf - surf.roll((-dy, -dx), (0, 1))).clamp(min=0) for dy, dx in NBRS4]
    top = torch.maximum(torch.maximum(d[0], d[1]), torch.maximum(d[2], d[3]))
    w = [(g / top.clamp(min=1e-30)) ** LAVA_SPREAD for g in d]
    tot = sum(w[1:], w[0])
    go = LAVA_FLOW * lava * (top > 0)
    per = go / tot.clamp(min=1)
    lava = sum(((g * per).roll(d, (0, 1)) for g, d in zip(w, NBRS4)), lava - go)
    set_ = lava < LAVA_MIN + LAVA_COOL
    rock = torch.where(set_, lava, LAVA_COOL)
    return lava - rock, rock


def _device_module():
    """torch.cuda / torch.mps when the sim runs there (they own a separate RNG), else None."""
    mod = {"cuda": torch.cuda, "mps": torch.mps}.get(DEV)
    return mod if mod is not None and hasattr(mod, "get_rng_state") else None


class World:
    def __init__(s):
        # Smooth fertility map: rich and poor regions.
        noise = torch.rand(1, 1, 8, 8, device=DEV)
        s.fert0 = F.interpolate(noise, size=(H, W), mode="bicubic")[0, 0].clamp(0.05, 1)
        s.sense_a = torch.tensor(SENSE_ANGLES, device=DEV)
        s.size = torch.tensor([W, H], device=DEV)
        t = torch.linspace(0, 1, K_MAX + 1, device=DEV)
        s.palette = torch.stack(
            [t, torch.full_like(t, 0.25), 1 - t], 1
        )  # blue=few loops, red=many
        s.reset()

    def update_fert(s):
        """Current fertility: the base map slid sideways, scaled by the season.

        Depends only on t, so it is deterministic and needs no host sync."""
        base = s.fert0
        shift = int(s.t * FERT_DRIFT)
        if shift:
            base = base.roll(shift, 1)
        season = 1 + SEASON_AMP * math.sin(TAU * s.t / SEASON_PERIOD)
        s.fert = (base * season).clamp(min=0.01)
        if TERRAIN:  # nothing grows in walls
            s.fert = s.fert * s.open
        if VOLCANO:  # ash enriches the soil; nothing grows under molten lava
            s.fert = s.fert * (1 + ASH_FERT * s.ash.clamp(max=1))
            s.fert = s.fert * (s.lava < LAVA_KILL)

    def make_terrain(s):
        """Walls and poison from blurred noise: blobs, so most of the map stays open.

        Draws RNG only when TERRAIN is on."""
        s.wall = torch.zeros(H, W, dtype=torch.bool, device=DEV)
        s.poison = torch.zeros(H, W, dtype=torch.bool, device=DEV)
        if TERRAIN:

            def blobs(frac):
                n = torch.rand(1, 1, TERRAIN_SCALE, TERRAIN_SCALE, device=DEV)
                n = F.interpolate(n, size=(H, W), mode="bicubic")[0, 0]
                return n > torch.quantile(n.flatten(), 1 - frac)

            s.wall = blobs(WALL_FRAC)
            s.poison = blobs(POISON_FRAC) & ~s.wall
        s.terrain_maps()

    def terrain_maps(s):
        """Grids derived from wall and poison; rerun after changing either."""
        s.open = (~s.wall).float()
        s.poison_flat = s.poison.float().view(-1)
        # Sensors read these, blurred a little so a wall is felt before it is hit.
        s.terr_s = blur(torch.stack([s.wall.float(), s.poison.float()]), 2)

    def make_volcanoes(s):
        """Vents on cones of their own, over bumpy ground the lava runs down, plus
        empty lava and ash grids. Walls are cleared off the cones. Draws RNG only
        when VOLCANO is on."""
        s.lava = torch.zeros(H, W, device=DEV)  # molten rock, thickness
        s.ash = torch.zeros(H, W, device=DEV)  # cooled lava: fertile soil, fades
        s.elev = torch.zeros(H, W, device=DEV)  # ground height; cooled lava adds
        s.burned = torch.zeros((), dtype=torch.long, device=DEV)  # lava deaths
        s.vent_pos = torch.zeros(VOLCANO_N, 2, device=DEV)
        s.vent_wait = torch.zeros(VOLCANO_N, device=DEV)  # steps to the next eruption
        s.vent_left = torch.zeros(VOLCANO_N, device=DEV)  # steps of eruption left
        s.lava_busy = bool(VOLCANO)  # host flag: run the lava physics this step
        s.busy_next = torch.ones((), dtype=torch.bool, device=DEV)
        if not VOLCANO:
            return
        s.vent_pos = torch.rand(VOLCANO_N, 2, device=DEV) * s.size
        s.vent_wait = VOLCANO_GAP * torch.rand(VOLCANO_N, device=DEV)
        s.vent_wait[0] = 150  # the first one rumbles into life soon
        n = torch.rand(1, 1, 4 * TERRAIN_SCALE, 4 * TERRAIN_SCALE, device=DEV)
        rough = F.interpolate(n, size=(H, W), mode="bicubic")[0, 0]
        d = s.vent_dist()
        s.elev = VOLCANO_H * (-d / VOLCANO_R).exp().amax(0) + VOLCANO_ROUGH * rough
        if TERRAIN:  # a volcano is its own mountain: no walls on the cone
            cone = (d < 0.6 * VOLCANO_R).any(0)
            s.wall &= ~cone
            s.poison &= ~cone
            s.terrain_maps()

    def vent_dist(s):
        """Wrapped distance from each vent to every cell centre, [VOLCANO_N, H, W]."""
        dx = torus_delta(torch.arange(W, device=DEV) + 0.5, s.vent_pos[:, 0:1], W)
        dy = torus_delta(torch.arange(H, device=DEV) + 0.5, s.vent_pos[:, 1:2], H)
        return (dx[:, None, :] ** 2 + dy[:, :, None] ** 2).sqrt()

    def reset(s):
        s.t = 0
        s.make_terrain()
        s.make_volcanoes()
        s.update_fert()
        s.food = s.fert.clone()
        s.phero = torch.zeros(PHERO_CH, H, W, device=DEV)  # scent, [channel, y, x]
        s.meat = torch.zeros(H, W, device=DEV)  # carrion, decays; eaten by diet
        s.aggr = torch.zeros(
            H, W, device=DEV
        )  # attack output summed per cell, last step
        s.sick = torch.zeros(N_MAX, dtype=torch.bool, device=DEV)
        s.gave = torch.zeros(N_MAX, device=DEV)  # energy given away last step
        s.plague_left = 0  # steps of outbreak remaining
        s.trail = None  # render's fading creature layer, allocated on first frame
        s.atk_vis = None  # last step's attack per creature, for the red flash
        s.rings = []  # meteor shockwaves [x, y, age in frames], drawn by the window
        s.pos = torch.rand(N_MAX, 2, device=DEV) * s.size
        if TERRAIN:  # don't start inside a wall: redraw those a few times
            for _ in range(4):
                bad = s.wall[s.pos[:, 1].long() % H, s.pos[:, 0].long() % W]
                s.pos = torch.where(
                    bad[:, None], torch.rand(N_MAX, 2, device=DEV) * s.size, s.pos
                )
        s.heading = torch.rand(N_MAX, device=DEV) * TAU
        s.energy = torch.ones(N_MAX, device=DEV)
        s.age = torch.zeros(N_MAX, dtype=torch.long, device=DEV)
        s.alive = torch.zeros(N_MAX, dtype=torch.bool, device=DEV)
        s.alive[:N_INIT] = True
        s.genome = torch.randn(N_MAX, G, device=DEV) * brain.init_scale(DEV)
        s.loops = torch.randint(1, 5, (N_MAX,), device=DEV)
        s.h = torch.zeros(N_MAX, N_HID, device=DEV)  # brain memory, kept across steps
        # Diet gene: 0 = herbivore, 1 = carnivore. No RNG is drawn when predation is off.
        s.diet = (
            torch.rand(N_MAX, device=DEV) ** DIET_INIT
            if PREDATION
            else torch.zeros(N_MAX, device=DEV)
        )
        # Body genes (size, top speed, sensing range) as multipliers; all 1 and no
        # RNG drawn when BODY is off.
        s.body = (
            1 + (torch.rand(N_MAX, 3, device=DEV) - 0.5) * BODY_INIT
            if BODY
            else torch.ones(N_MAX, 3, device=DEV)
        )
        # Mate preference gene: partners must be closer in colour than both picks.
        # No RNG is drawn when sex is off.
        s.pick = (
            torch.rand(N_MAX, device=DEV) * PICK_INIT
            if SEX
            else torch.zeros(N_MAX, device=DEV)
        )
        s.color = (
            torch.rand(N_MAX, 3, device=DEV) * 0.7 + 0.3
        )  # lineage colour, drifts on mutation
        # Family: unique id per birth (counter lives on the device), parent's id,
        # generation depth, and species id (-1 until the first clustering pass).
        s.uid = torch.where(
            s.alive, torch.arange(N_MAX, device=DEV), -1
        )  # founders are 0..N_INIT-1
        s.next_uid = torch.full((1,), N_INIT, device=DEV)
        s.parent_id = torch.full((N_MAX,), -1, device=DEV)
        s.gen = torch.zeros(N_MAX, dtype=torch.long, device=DEV)
        s.species = torch.full((N_MAX,), -1, device=DEV)
        # Known species: ids, representative (mean) genomes and sizes at the last pass.
        s.sp_ids = torch.zeros(0, dtype=torch.long, device=DEV)
        s.sp_rep = torch.zeros(0, G, device=DEV)
        s.sp_size = torch.zeros(0, dtype=torch.long, device=DEV)
        s.next_species = 0
        s.events = []  # species births and extinctions, drained by take_events()
        # Storms: eye position, drift velocity, radius, lifetime, spin (+1/-1) and age
        # (negative while the slot is calm). No RNG is drawn when STORMS is off.
        s.storm_pos = torch.zeros(STORM_N, 2, device=DEV)
        s.storm_vel = torch.zeros(STORM_N, 2, device=DEV)
        s.storm_r = torch.full((STORM_N,), STORM_R, device=DEV)
        s.storm_life = torch.ones(STORM_N, device=DEV)
        s.storm_spin = torch.ones(STORM_N, device=DEV)
        s.storm_age = torch.full((STORM_N,), -1.0, device=DEV)
        s.rain = torch.zeros(H, W, device=DEV)  # this step's rain, summed over storms
        s.struck = torch.zeros((), dtype=torch.long, device=DEV)  # lightning deaths
        s.bolt = torch.zeros(STORM_N, 3, device=DEV)  # render-only: x, y, brightness
        if STORMS:
            s.spawn_storms(torch.ones(STORM_N, dtype=torch.bool, device=DEV))
            s.storm_age[0] = 0.2 * s.storm_life[0]  # the first storm is already brewing
            s.rain = s.rain_field()
        if SPECIES:
            s.update_species()

    @torch.no_grad()
    def step(s):
        # Per-creature work runs on a batch of slots, not on all N_MAX (mostly
        # empty): the living first, padded with dead slots to a bucket size (see
        # bucket()). Padding is dead, so alive_f masks it out as before. Results go
        # back by index before reproduce(); slots outside the batch are dead and
        # keep their last values. This is the step's one host sync; the volcano
        # flag rides along with it.
        n_live, busy = torch.stack([s.alive.sum(), s.busy_next.long()]).tolist()
        if VOLCANO:
            s.lava_busy = bool(busy)
        idx = first_slots(s.alive, bucket(n_live))
        n = len(idx)
        alive = s.alive[idx]
        alive_f = alive.float()
        pos = s.pos.index_select(0, idx)
        energy = s.energy[idx]
        body = s.body.index_select(0, idx)
        diet = s.diet[idx]
        loops = s.loops[idx]
        cx = pos[:, 0].long() % W
        cy = pos[:, 1].long() % H
        cell = cy * W + cx
        count = torch.zeros(H * W, device=DEV).scatter_add_(0, cell, alive_f)

        # Plague: sick creatures infect others in their cell, and may recover.
        # (The draws stay N_MAX long, so the RNG stream doesn't depend on the batch.)
        if s.plague_left > 0:
            sick = s.sick[idx]
            sick_n = torch.zeros(H * W, device=DEV).scatter_add_(
                0, cell, (sick & alive).float()
            )
            r = torch.rand(N_MAX, device=DEV)[idx]
            catch = (sick_n[cell] > 0) & (r < PLAGUE_SPREAD)
            keep = torch.rand(N_MAX, device=DEV)[idx] > PLAGUE_RECOVER
            s.sick.index_copy_(0, idx, (sick | catch) & keep)
            s.plague_left -= 1
            if s.plague_left == 0:
                s.sick[:] = False
        sick = s.sick[idx]

        # Weather: storms drift, rain falls, wind swirls, lightning strikes.
        wind = zap = None
        if STORMS:
            wind, zap = s.weather(cell)
            zap &= alive
        if VOLCANO:  # vents erupt, lava runs downhill and cools
            s.volcanoes()

        # Eat: creatures sharing a cell split what is there.
        food = s.food.view(-1)
        bite = (food[cell] / count[cell].clamp(min=1)).clamp(max=EAT_RATE) * alive_f
        if PREDATION:
            # Plants feed herbivores (1 - diet), carrion feeds carnivores (diet); an
            # eater only takes what it can digest. Meat bites are quantised and summed
            # into an empty grid first so the unordered scatter_add_ is reproducible.
            bite = (bite * (1 - diet) * 1024).floor() / 1024
            meat = s.meat.view(-1)
            mbite = (meat[cell] / count[cell].clamp(min=1)).clamp(max=MEAT_EAT_RATE)
            mbite = (mbite * diet * alive_f * 1024).floor() / 1024
            taken = torch.zeros(H * W, device=DEV).scatter_add_(0, cell, mbite)
            meat.sub_(taken).clamp_(min=0)
            eaten = torch.zeros(H * W, device=DEV).scatter_add_(0, cell, bite)
            food.sub_(eaten).clamp_(min=0)
            bite = bite + mbite
        else:
            food.scatter_add_(0, cell, -bite)
            food.clamp_(min=0)

        # Sense: food and crowding at three points ahead, plus own energy. The grids
        # are blurred in one stacked call (a stack costs about the same as one grid).
        grids = [s.food, count.view(H, W)]
        if PREDATION:  # carrion and last step's aggression
            grids += [s.meat, s.aggr]
        heading = s.heading[idx]
        if FLOCK:  # summed heading vectors per cell, quantised so the sum is exact
            hv = torch.stack([heading.cos(), heading.sin()]) * alive_f
            hv = (hv * 1024).round() / 1024
            grids += list(
                torch.zeros(2, H * W, device=DEV)
                .scatter_add_(1, cell.expand(2, -1), hv)
                .view(2, H, W)
            )
        ang = heading[:, None] + s.sense_a[None]
        reach = SENSE_DIST * body[:, 2:3]  # sensing range gene
        if DAYNIGHT:  # night shortens sight
            light = light_at(s.t)
            reach = reach * (1 - NIGHT_SENSE * (1 - light))
        sx = (pos[:, 0:1] + reach * ang.cos()).floor().long() % W
        sy = (pos[:, 1:2] + reach * ang.sin()).floor().long() % H
        near = blur(torch.stack(grids))[:, sy, sx]  # [len(grids), n, 3]
        # To add a sensor group: append [n, k] here and bump N_IN in config.
        if SENSE_NORM:  # counts of creatures, carrion and attacks are small numbers
            k = 2 + 2 * PREDATION
            near[1:k] = (near[1:k] * SENSE_GAIN).tanh()
            # Food is seen like an eye adapts to light: the side points report
            # contrast with the mean of the three points, relative to that mean (a
            # 0.003 food difference is invisible, a 30% one is not), the centre the
            # level.
            f = near[0].clone()
            m = f.mean(1, keepdim=True)
            rel = (f - m) / (m + FOOD_EPS)
            near[0] = (rel * CONTRAST_GAIN).tanh()
            near[0, :, 1] = (f[:, 1] * FOOD_GAIN).tanh()
        sensors = [near[0], near[1], (energy / REPRO_E)[:, None]]
        if PHERO_CH:  # scent per channel at each sense point -> [n, 3 * PHERO_CH]
            smell = s.phero[:, sy, sx].tanh()  # [C, n, 3]
            sensors.append(smell.permute(1, 0, 2).flatten(1))
        if PREDATION:  # carrion and aggression at each sense point
            sensors += (
                [near[2], near[3]] if SENSE_NORM else [near[2].tanh(), near[3].tanh()]
            )
        if TERRAIN:  # wall and poison at each sense point -> [n, 6]
            sensors.append(s.terr_s[:, sy, sx].permute(1, 0, 2).flatten(1))
        if STORMS:  # rain at each sense point -> [n, 3]
            sensors.append(s.rain[sy, sx])
        if VOLCANO:  # glow of nearby lava at each sense point -> [n, 3]
            if s.lava_busy:  # (no lava anywhere otherwise)
                sensors.append(blur(s.lava, 3)[sy, sx].tanh())
            else:
                sensors.append(torch.zeros(n, len(SENSE_ANGLES), device=DEV))
        if FLOCK:  # which way the crowd ahead is going, in my frame -> [n, 2]
            fx, fy = near[-2].sum(1), near[-1].sum(1)  # over the three sense points
            c, sn = heading.cos(), heading.sin()
            rel = torch.stack([fx * c + fy * sn, fy * c - fx * sn], 1)
            sensors.append((rel * SENSE_GAIN).tanh())  # [along, to my +turn side]
        if DAYNIGHT:  # time of day -> [n, 1]
            sensors.append(torch.full((n, 1), light, device=DEV))
        x = torch.cat(sensors, 1)

        # Act. Padding gets 0 loops, so its h is left alone, and its output is masked.
        # The brain sees the batch most loops first, so each pass runs on a shrinking
        # prefix (see brain.think); that order is folded into the genome gather.
        think_loops = torch.where(alive, loops, 0)
        order = think_loops.argsort(descending=True, stable=True)
        slots = idx[order]
        o, h = brain.think(
            s.genome.index_select(0, slots),
            think_loops[order],
            x[order],
            s.h[slots],
            pad=bucket,
        )
        s.h.index_copy_(0, slots, h)
        out = torch.empty_like(o).index_copy_(0, order, o) * alive[:, None]
        turn = out[:, 0].tanh() * MAX_TURN
        speed = out[:, 1].sigmoid() * MAX_SPEED * body[:, 1]
        # To add an output: it is column 2 + PHERO_CH + ...; bump N_OUT in config.
        heading = (heading + turn) % TAU
        ox, oy = pos[:, 0], pos[:, 1]
        dx, dy = speed * heading.cos(), speed * heading.sin()
        if wind is not None:  # storms push creatures around their eye
            dx, dy = dx + wind[:, 0], dy + wind[:, 1]
        nx, ny = (ox + dx) % W, (oy + dy) % H
        if TERRAIN:  # walls block: slide along one axis if that is open, else stay

            def blocked(x, y):
                return s.wall[y.long() % H, x.long() % W]

            hit = blocked(nx, ny)
            x_ok = ~blocked(nx, oy)
            y_ok = ~blocked(ox, ny)
            nx, ny = (
                torch.where(hit, torch.where(x_ok, nx, ox), nx),
                torch.where(hit, torch.where(x_ok, oy, torch.where(y_ok, ny, oy)), ny),
            )
        s.heading.index_copy_(0, idx, heading)
        s.pos.index_copy_(0, idx, torch.stack([nx, ny], 1))

        # Predation: attackers take energy from the other creatures in their cell
        # (the cell they sensed in) and digest it by diet. Amounts are multiples of
        # 1/1024, so the unordered scatter_add_ sums exactly.
        atk = None
        if PREDATION:
            atk = (out[:, 2 + PHERO_CH] - ATTACK_BIAS).sigmoid() * alive_f
            # Size is muscle: attack power is strength x size, and a big victim takes
            # proportionally less of it (sizes are all 1 when BODY is off).
            atk = (atk * body[:, 0] * 1024).round() / 1024
            a_cell = torch.zeros(H * W, device=DEV).scatter_add_(0, cell, atk)
            loss = ATTACK_RATE * (a_cell[cell] - atk) / body[:, 0] * alive_f
            if DILUTE:  # each attack is spread over everyone else in the cell
                loss = loss / (count[cell] - 1).clamp(min=1)
            loss = (loss.minimum(energy.clamp(min=0)) * 1024).floor() / 1024
            stolen = torch.zeros(H * W, device=DEV).scatter_add_(0, cell, loss)
            share = atk / a_cell[cell].clamp(min=1e-6)
            energy = energy + (stolen[cell] * share * diet - loss)
            s.aggr = a_cell.view(H, W)
            # Render-only: no sync, no RNG.
            s.atk_vis = torch.zeros(N_MAX, device=DEV).index_copy_(0, idx, atk)

        # Sharing: a giver splits its gift equally among the other creatures in its
        # cell. Each recipient's share is rounded down to a multiple of 1/1024 and the
        # giver pays only what is delivered (plus overhead), so energy is conserved
        # and the unordered scatter_add_ sums exactly. Alone in a cell: no gift, no cost.
        if SHARE:
            others = (count[cell] - 1).clamp(min=0) * alive_f
            want = (out[:, -1] - GIVE_BIAS).sigmoid() * GIVE_RATE
            want = want.minimum((energy - GIVE_FLOOR).clamp(min=0))
            per = (want / others.clamp(min=1) * 1024).floor() / 1024 * (others > 0)
            sent = torch.zeros(H * W, device=DEV).scatter_add_(0, cell, per * alive_f)
            gift = (sent[cell] - per * alive_f) * (others > 0)  # others' shares, exact
            gave = per * others
            s.gave.index_copy_(0, idx, gave)
            energy = energy + (gift - gave * (1 + GIVE_COST))

        # Pheromones: drop scent where the creature stood when it sensed.
        drop = None
        if PHERO_CH:
            drop = out[:, 2 : 2 + PHERO_CH].sigmoid().T * (PHERO_DEPOSIT * alive_f)
            # Fixed-point amounts add exactly in any order, so the GPU's
            # unordered scatter_add_ stays reproducible for a given seed.
            drop = (drop * 1024).round() / 1024
            # Sum into an empty grid first: adding to the decayed scent directly
            # would round differently depending on the order.
            new = torch.zeros(PHERO_CH, H * W, device=DEV)
            new.scatter_add_(1, cell.expand(PHERO_CH, -1), drop)
            s.phero += new.view(PHERO_CH, H, W)

        # Metabolism and death.
        energy = energy + (bite - (BASE_COST + MOVE_COST * speed + THINK_COST * loops))
        if TURN_COST:
            energy = energy - TURN_COST * turn.abs()
        if drop is not None:
            energy = energy - PHERO_COST * drop.sum(0)
        if atk is not None:
            energy = energy - ATTACK_COST * atk
        energy = energy - PLAGUE_DRAIN * sick
        if BODY:  # bigger, faster, sharper-eyed bodies cost more to run
            b = body
            energy = energy - (
                SIZE_COST * b[:, 0] + SPEED_COST * b[:, 1] + SENSE_COST * b[:, 2]
            )
        new_cell = (ny.long() % H) * W + nx.long() % W
        if TERRAIN:  # poison drains whoever stands in it
            energy = energy - POISON_DRAIN * s.poison_flat[new_cell]
        age = s.age[idx] + 1
        was = alive
        alive = was & (energy > 0) & (age < MAX_AGE)
        if zap is not None:  # lightning kills outright; the body is left as meat
            alive &= ~zap
            s.struck += zap.sum()
        if VOLCANO:  # lava burns whoever ends the step in it
            cooked = was & (s.lava.view(-1)[new_cell] > LAVA_KILL)
            alive &= ~cooked
            s.burned += cooked.sum()
        if PREDATION:  # the dead leave what they had as carrion
            left = (MEAT_DROP * energy.clamp(min=0) * (was & ~alive) * 1024).floor()
            s.meat += (
                torch.zeros(H * W, device=DEV)
                .scatter_add_(0, cell, left / 1024)
                .view(H, W)
            )
        s.energy.index_copy_(0, idx, energy)
        s.age.index_copy_(0, idx, age)
        s.alive.index_copy_(0, idx, alive)

        s.reproduce()
        s.t += 1
        if SPECIES and s.t % SPECIES_EVERY == 0:
            s.update_species()  # rare, so its host syncs are fine
        s.update_fert()
        growth = FOOD_GROWTH
        if DAYNIGHT:  # plants grow by day
            growth *= NIGHT_GROWTH + (1 - NIGHT_GROWTH) * light_at(s.t)
        if STORMS:  # rain makes plants shoot up
            growth = growth * (1 + STORM_GROWTH * s.rain)
        s.food = torch.minimum(s.food + growth * s.fert, s.fert)
        if PREDATION:
            s.meat *= MEAT_DECAY
        if PHERO_CH:  # scent spreads, then fades
            mixed = s.phero + PHERO_DIFFUSE * (blur(s.phero, PHERO_RADIUS) - s.phero)
            s.phero = mixed * PHERO_DECAY

    # Attributes that are render-only state, never saved.
    TRANSIENT = ("trail", "atk_vis", "rings", "bolt")

    @torch.no_grad()
    def save(s, path):
        """Write the whole world to `path`: every tensor and number in vars(s),
        the config used, and the torch RNG state, so a loaded run continues
        exactly like the uninterrupted one. Generic on purpose: a new attribute
        is saved automatically (tensors, bools, ints, floats only)."""
        state = {
            k: v.cpu() if isinstance(v, torch.Tensor) else v
            for k, v in vars(s).items()
            if k not in s.TRANSIENT and isinstance(v, (torch.Tensor, bool, int, float))
        }
        rng = {"cpu": torch.get_rng_state()}
        mod = _device_module()
        if mod is not None:
            rng["dev"] = mod.get_rng_state()
        torch.save(
            {
                "version": 1,
                "state": state,
                "config": config.snapshot(),
                "rng": rng,
            },
            path,
        )

    @classmethod
    def load(cls, path):
        """Rebuild a World from `path` (see save) and restore the RNG state.

        Raises ValueError if the shape constants differ from the saved run; other
        changed constants only produce a warning, so you can fork a run with
        different rules (e.g. a higher THINK_COST)."""
        data = torch.load(path, map_location="cpu", weights_only=True)
        saved = data["config"]
        now = config.snapshot()
        bad = [
            f"{k}: file {saved[k]}, now {now[k]}"
            for k in sorted(config.SHAPE_KEYS)
            if k in saved and saved[k] != now[k]
        ]
        if bad:
            raise ValueError(f"{path} does not fit this config ({'; '.join(bad)})")
        changed = [
            f"{k}: {saved[k]} -> {v}" for k, v in now.items() if saved.get(k, v) != v
        ]
        if changed:
            warnings.warn(
                f"config differs from the saved run: {', '.join(changed)}", stacklevel=2
            )
        s = cls.__new__(cls)  # skip __init__: it would draw RNG and build a fresh map
        for k, v in data["state"].items():
            setattr(s, k, v.to(DEV) if isinstance(v, torch.Tensor) else v)
        s.trail = None
        s.atk_vis = None
        s.rings = []
        s.bolt = torch.zeros(STORM_N, 3, device=DEV)
        s.events = []
        torch.set_rng_state(data["rng"]["cpu"])
        mod = _device_module()
        if mod is not None and "dev" in data["rng"]:
            mod.set_rng_state(data["rng"]["dev"])
        return s

    def pair_up(s, elig, m, k):
        """Pick up to k mating pairs among the m creatures set in the mask `elig`.

        Shuffle, stable-sort by grid cell, then pair 1st+2nd, 3rd+4th... of each
        cell's run; a pair needs colour distance below both partners' `pick`. Pairs
        are taken in random order, so a full world gets a random subset. Returns
        (a, b, ok) of length k: ok marks real pairs, the rest is padding.
        No host syncs: invalid pairs are masked instead of compacted, and the
        candidates are padded to bucket(m) (padding sorts last and never pairs)."""
        M = bucket(m)
        e = first_slots(elig, M)
        real = torch.arange(M, device=DEV) < m
        shuffle = torch.randperm(M, device=DEV)
        e, real = e[shuffle], real[shuffle]
        cell = (s.pos[e, 1].long() % H) * W + s.pos[e, 0].long() % W
        cell = torch.where(real, cell, H * W)
        order = cell.sort(stable=True)[1]
        e, cell, real = e[order], cell[order], real[order]
        i = torch.arange(M, device=DEV)
        new_run = torch.ones(M, dtype=torch.bool, device=DEV)
        new_run[1:] = cell[1:] != cell[:-1]
        rank = i - torch.where(new_run, i, 0).cummax(0)[0]  # place within its cell
        nxt = e.roll(-1)
        same = torch.zeros(M, dtype=torch.bool, device=DEV)
        same[:-1] = cell[1:] == cell[:-1]
        close = (s.color[e] - s.color[nxt]).norm(dim=1)
        ok = real & (rank % 2 == 0) & same & (close < s.pick[e].minimum(s.pick[nxt]))
        pick = torch.where(ok, torch.rand(M, device=DEV), 2.0).argsort()[:k]
        return e[pick], nxt[pick], ok[pick]

    def birth_pos(s, parent_pos):
        """A newborn's position: near its parent, but never inside a wall."""
        p = (parent_pos + torch.randn(len(parent_pos), 2, device=DEV) * 2) % s.size
        if TERRAIN:
            bad = s.wall[p[:, 1].long() % H, p[:, 0].long() % W]
            p = torch.where(bad[:, None], parent_pos, p)
        return p

    def counts(s, elig):
        """(eligible, free) slot counts on the host, in one sync."""
        m, n_free = torch.stack([elig.sum(), (~s.alive).sum()]).tolist()
        return m, n_free

    def reproduce_sex(s):
        elig = s.alive & (s.energy > REPRO_E)
        m, n_free = s.counts(elig)
        if min(m // 2, n_free) == 0:
            return
        a, b, ok = s.pair_up(elig, m, bucket(m // 2))
        # Only a few percent of the candidate pairs pass (same cell, close colours),
        # and pair_up puts those first. Count them (a second small sync) so the
        # per-gene work below is sized to the real births, not to every eligible.
        n = min(int(ok.sum()), n_free)
        if n == 0:
            return
        # Work in a bucketed batch of k (see bucket()); pairs past n are padding.
        k = min(bucket(n), n_free)
        a, b, ok = a[:k], b[:k], ok[:k] & (torch.arange(k, device=DEV) < n)
        kids = first_slots(~s.alive, k)  # the first k free slots
        # Both parents pay; the child gets the payments. Index_add of zeros for
        # padding pairs, since those may repeat a real parent's slot.
        pay_a = SEX_COST * s.energy[a] * ok
        pay_b = SEX_COST * s.energy[b] * ok
        s.energy.index_add_(0, a, -pay_a).index_add_(0, b, -pay_b)
        # Kids are distinct slots, so index_copy_ (much faster than kids-indexed
        # assignment on MPS) and index_select for the rows read.
        s.energy.index_copy_(0, kids, pay_a + pay_b)
        s.pos.index_copy_(0, kids, s.birth_pos(s.pos.index_select(0, a)))
        s.heading.index_copy_(0, kids, torch.rand(k, device=DEV) * TAU)
        s.age.index_fill_(0, kids, 0)
        s.h.index_fill_(0, kids, 0)
        s.sick.index_fill_(0, kids, False)
        # Uniform crossover per gene, then mutation; scalar genes mix or pick one.
        from_a = torch.rand(k, G, device=DEV) < 0.5
        ga, gb = s.genome.index_select(0, a), s.genome.index_select(0, b)
        child = torch.where(from_a, ga, gb)
        s.genome.index_copy_(0, kids, child + torch.randn(k, G, device=DEV) * MUT_STD)
        if PREDATION:
            mix = (s.diet[a] + s.diet[b]) / 2
            diet = (mix + torch.randn(k, device=DEV) * DIET_MUT_STD).clamp(0, 1)
            s.diet.index_copy_(0, kids, diet)
        if BODY:
            mix = (s.body[a] + s.body[b]) / 2
            body = mix + torch.randn(k, 3, device=DEV) * BODY_MUT_STD
            s.body.index_copy_(0, kids, body.clamp(BODY_MIN, BODY_MAX))
        mix = (s.pick[a] + s.pick[b]) / 2
        pick = (mix + torch.randn(k, device=DEV) * PICK_MUT_STD).clamp(min=0)
        s.pick.index_copy_(0, kids, pick)
        flip = (torch.rand(k, device=DEV) < LOOP_MUT_P).long()
        sign = torch.randint(0, 2, (k,), device=DEV) * 2 - 1
        loops = torch.where(torch.rand(k, device=DEV) < 0.5, s.loops[a], s.loops[b])
        s.loops.index_copy_(0, kids, (loops + flip * sign).clamp(1, K_MAX))
        mix = (s.color[a] + s.color[b]) / 2
        color = (mix + torch.randn(k, 3, device=DEV) * 0.02).clamp(0.2, 1)
        s.color.index_copy_(0, kids, color)
        s.birth_ids(kids, a, b, ok)
        s.alive.index_copy_(0, kids, ok)

    def reproduce(s):
        if SEX:
            return s.reproduce_sex()
        elig = s.alive & (s.energy > REPRO_E)
        m, n_free = s.counts(elig)
        n = min(m, n_free)
        if n == 0:
            return
        # Bucketed batches (see bucket()): eligible parents first in random order,
        # then padding slots (distinct, possibly alive), masked by ok.
        k, M = min(bucket(n), n_free), bucket(m)
        cand = first_slots(elig, M)
        real = torch.arange(M, device=DEV) < m
        pick = torch.where(real, torch.rand(M, device=DEV), 2.0).argsort()[:k]
        parents = cand[pick]
        ok = real[pick] & (torch.arange(k, device=DEV) < n)
        kids = first_slots(~s.alive, k)  # the first k free slots

        s.energy[parents] *= torch.where(ok, 0.5, 1.0)
        s.energy[kids] = s.energy[parents] * ok
        s.pos[kids] = s.birth_pos(s.pos[parents])
        s.heading[kids] = torch.rand(k, device=DEV) * TAU
        s.age[kids] = 0
        s.h[kids] = 0  # newborns start with a blank memory
        s.sick[kids] = False
        if PREDATION:
            s.diet[kids] = (
                s.diet[parents] + torch.randn(k, device=DEV) * DIET_MUT_STD
            ).clamp(0, 1)

        child = s.genome.index_select(0, parents)
        s.genome.index_copy_(0, kids, child + torch.randn(k, G, device=DEV) * MUT_STD)
        if BODY:
            s.body[kids] = (
                s.body[parents] + torch.randn(k, 3, device=DEV) * BODY_MUT_STD
            ).clamp(BODY_MIN, BODY_MAX)
        flip = (torch.rand(k, device=DEV) < LOOP_MUT_P).long()
        sign = torch.randint(0, 2, (k,), device=DEV) * 2 - 1
        s.loops[kids] = (s.loops[parents] + flip * sign).clamp(1, K_MAX)
        s.color[kids] = (s.color[parents] + torch.randn(k, 3, device=DEV) * 0.02).clamp(
            0.2, 1
        )
        s.birth_ids(kids, parents, parents, ok)
        s.alive.index_copy_(0, kids, ok)

    def birth_ids(s, kids, a, b, ok):
        """Give newborns a fresh uid and record family: parent_id is the first
        parent, gen is one more than the older parent's, species is inherited from
        the first parent until the next clustering pass. Only the kids set in ok
        are born; they get consecutive uids. No host sync."""
        n = ok.long().cumsum(0)
        s.parent_id[kids] = s.uid[a]
        s.uid[kids] = s.next_uid + n - 1
        s.next_uid += n[-1]
        s.gen[kids] = torch.maximum(s.gen[a], s.gen[b]) + 1
        s.species[kids] = s.species[a]
        s.gave[kids] = 0

    def _nearest(s, g, reps):
        """(RMS distance, index) of the closest row of reps for each row of g."""
        best = [(torch.cdist(c, reps) / G**0.5).min(1) for c in g.split(16384)]
        return torch.cat([b[0] for b in best]), torch.cat([b[1] for b in best])

    @torch.no_grad()
    def update_species(s):
        """Cluster living genomes into species whose ids persist across passes.

        Creatures within SPECIES_DIST (RMS per gene, in units where founder genes have
        std 0.5) of a known species' mean genome join it; the rest form new species
        by greedy leader clustering (at most SPECIES_NEW_MAX per pass, stragglers
        join the nearest). A new species' parent
        is the most common previous species among its members. Species left without
        members go extinct. Both kinds of event are appended to s.events. Syncs the
        host, so only call it rarely."""
        idx = s.alive.nonzero().squeeze(1)
        old_ids, old_size = s.sp_ids.tolist(), s.sp_size.tolist()
        if len(idx) == 0:
            for i, n in zip(old_ids, old_size):
                s.events.append({"t": s.t, "event": "extinct", "species": i, "size": n})
            s.sp_ids, s.sp_size = s.sp_ids[:0], s.sp_size[:0]
            s.sp_rep = s.sp_rep[:0]
            return
        g = s.genome[idx]
        if (
            INIT_FANIN
        ):  # measure in founder-sized units: blocks start at different scales
            g = g * (0.5 / brain.init_scale(DEV))
        prev = s.species[idx]
        k_old = len(old_ids)
        assigned = torch.full((len(idx),), -1, device=DEV)
        if k_old:
            d, a = s._nearest(g, s.sp_rep)
            assigned = torch.where(d < SPECIES_DIST, a, assigned)
        leaders = []
        for _ in range(SPECIES_NEW_MAX):
            free = assigned < 0
            if not bool(free.any()):
                break
            lead = g[free.int().argmax()]
            near = (g - lead).norm(dim=1) / G**0.5 < SPECIES_DIST
            assigned = torch.where(free & near, k_old + len(leaders), assigned)
            leaders.append(lead)
        reps = torch.cat([s.sp_rep, torch.stack(leaders)]) if leaders else s.sp_rep
        left = assigned < 0
        if bool(left.any()):
            assigned = torch.where(left, s._nearest(g, reps)[1], assigned)

        k = len(reps)
        counts = torch.bincount(assigned, minlength=k)
        mean = torch.zeros(k, G, device=DEV).index_add_(0, assigned, g)
        mean /= counts.clamp(min=1)[:, None]
        counts_l = counts.tolist()
        ids = old_ids + [s.next_species + j for j in range(len(leaders))]
        a_cpu, prev_cpu = assigned.cpu(), prev.cpu()
        for j in range(len(leaders)):
            before = prev_cpu[a_cpu == k_old + j]
            parent = int(torch.bincount(before + 1).argmax()) - 1
            s.events.append(
                {
                    "t": s.t,
                    "event": "new",
                    "species": ids[k_old + j],
                    "parent_species": parent,
                    "size": counts_l[k_old + j],
                }
            )
        for j in range(k_old):
            if counts_l[j] == 0:
                s.events.append(
                    {
                        "t": s.t,
                        "event": "extinct",
                        "species": ids[j],
                        "size": old_size[j],
                    }
                )
        s.next_species += len(leaders)
        ids_t = torch.tensor(ids, device=DEV)
        s.species[idx] = ids_t[assigned]
        keep = counts > 0
        s.sp_ids, s.sp_rep, s.sp_size = ids_t[keep], mean[keep], counts[keep]

    def take_events(s):
        """Return and clear the species events logged since the last call."""
        ev, s.events = s.events, []
        return ev

    def meteor(s, x=None, y=None, r=METEOR_R):
        """Wipe creatures and food in a disc (wrapping) at (x, y); random spot if omitted."""
        c = (
            torch.tensor([x, y], device=DEV)
            if x is not None
            else s.size * torch.rand(2, device=DEV)
        )
        half = s.size / 2
        d = (s.pos - c + half) % s.size - half
        s.alive &= (d**2).sum(1) > r * r
        gy = torch.arange(H, device=DEV)[:, None]
        gx = torch.arange(W, device=DEV)[None]
        dy = (gy - c[1] + H / 2) % H - H / 2
        dx = (gx - c[0] + W / 2) % W - W / 2
        s.food[dx**2 + dy**2 <= r * r] = 0
        s.rings.append([*c.tolist(), 0, r])  # render-only shockwave

    def tick_rings(s):
        """Age the shockwaves by one frame and drop the expired ones (render only)."""
        for ring in s.rings:
            ring[2] += 1
        s.rings = [r for r in s.rings if r[2] < RING_FRAMES]

    def storm_strength(s):
        """Each storm's strength in [0, 1]: sin over its life, 0 while calm. [STORM_N]"""
        a = s.storm_age / s.storm_life
        return ((math.pi * a).sin() * ((a >= 0) & (a <= 1))).clamp(min=0)

    def spawn_storms(s, mask):
        """Re-roll the storm slots in `mask` [STORM_N]: a random spot, course, size,
        spin and lifetime, after a random calm spell (negative age). Draws the same
        RNG whatever the mask, so the stream never depends on the weather."""
        n = STORM_N
        pos = torch.rand(n, 2, device=DEV) * s.size
        ang = torch.rand(n, device=DEV) * TAU
        vel = torch.stack([ang.cos(), ang.sin()], 1) * STORM_SPEED
        r = STORM_R * (0.7 + 0.6 * torch.rand(n, device=DEV))
        life = STORM_LIFE * (0.5 + torch.rand(n, device=DEV))
        spin = torch.randint(0, 2, (n,), device=DEV) * 2.0 - 1
        age = -torch.rand(n, device=DEV) * STORM_GAP
        m = mask[:, None]
        s.storm_pos = torch.where(m, pos, s.storm_pos)
        s.storm_vel = torch.where(m, vel, s.storm_vel)
        s.storm_r = torch.where(mask, r, s.storm_r)
        s.storm_life = torch.where(mask, life, s.storm_life)
        s.storm_spin = torch.where(mask, spin, s.storm_spin)
        s.storm_age = torch.where(mask, age, s.storm_age)

    def _profiles(s):
        """Per storm, wrapped offsets of every column and row from its eye (dx [S, W],
        dy [S, H]) and the Gaussian falloff along each (ex, ey). A storm's footprint
        exp(-d^2/R^2) is ey (x) ex, so whole-grid fields are cheap einsums."""
        dx = torus_delta(torch.arange(W, device=DEV) + 0.5, s.storm_pos[:, 0:1], W)
        dy = torus_delta(torch.arange(H, device=DEV) + 0.5, s.storm_pos[:, 1:2], H)
        r = s.storm_r[:, None]
        return dx, dy, torch.exp(-((dx / r) ** 2)), torch.exp(-((dy / r) ** 2))

    def rain_field(s):
        """Rain [H, W]: a Gaussian of each storm's strength around its eye, summed."""
        _, _, ex, ey = s._profiles()
        return torch.einsum("s,sh,sw->hw", s.storm_strength(), ey, ex)

    def weather(s, cell=None):
        """Advance the storms one step and work out what they do: sets s.rain and
        returns (wind [n, 2], zap [n] bool, creatures hit by lightning) for the
        creatures in the flat grid cells `cell` [n] (default: every slot, n = N_MAX).
        Draws a fixed amount of RNG per step and never syncs the host."""
        s.storm_age += 1
        s.spawn_storms(s.storm_age >= s.storm_life)
        turn = torch.randn(STORM_N, device=DEV) * STORM_WANDER
        c, sn = turn.cos(), turn.sin()
        vx, vy = s.storm_vel.unbind(1)
        s.storm_vel = torch.stack([vx * c - vy * sn, vx * sn + vy * c], 1)
        s.storm_pos = (s.storm_pos + s.storm_vel) % s.size
        k = s.storm_strength()
        dx, dy, ex, ey = s._profiles()
        s.rain = torch.einsum("s,sh,sw->hw", k, ey, ex)

        # Wind on the grid: a vortex around each eye, (-dy, dx) x spin / R x the
        # footprint, scaled so its peak (at R / sqrt(2), where r exp(-r^2/R^2) tops
        # out at R / sqrt(2e)) is STORM_WIND; plus the storm's drift. Creatures read
        # it at their cell.
        v = k * s.storm_spin / s.storm_r * STORM_WIND * math.sqrt(2 * math.e)
        wx = -torch.einsum("s,sh,sw->hw", v, ey * dy, ex)
        wy = torch.einsum("s,sh,sw->hw", v, ey, ex * dx)
        wx += torch.einsum("s,sh,sw->hw", k * s.storm_vel[:, 0], ey, ex)
        wy += torch.einsum("s,sh,sw->hw", k * s.storm_vel[:, 1], ey, ex)
        if cell is None:
            cell = (s.pos[:, 1].long() % H) * W + s.pos[:, 0].long() % W
        wind = torch.stack([wx.view(-1)[cell], wy.view(-1)[cell]], 1)

        # Lightning: each storm may strike somewhere near its eye.
        fire = torch.rand(STORM_N, device=DEV) < STRIKE_P * k
        jitter = torch.randn(STORM_N, 2, device=DEV) * s.storm_r[:, None] * 0.4
        return wind, s.strike((s.storm_pos + jitter) % s.size, fire)[cell]

    @staticmethod
    def discs(pt, r, on):
        """Flat cell indices [S * (2R+1)^2] of the square patches round the points
        pt [S, 2] (R = ceil(r)), and a matching float mask: 1 inside the disc of
        radius r for the points where on [S] is set. index_add_ the mask into a
        zero grid to paint the discs; no host sync, only the small patches."""
        k = math.ceil(r)
        o = torch.arange(-k, k + 1, device=DEV, dtype=torch.float)
        ox, oy = o[None, :], o[:, None]
        disc = (ox**2 + oy**2 <= r**2).view(-1)
        c = pt.floor().long()
        cx = (c[:, None, 0:1] + ox.long()) % W  # [S, 1, 2k+1]
        cy = (c[:, None, 1:2] + oy.long()) % H  # [S, 2k+1, 1]
        idx = (cy * W + cx).view(-1)  # [S * (2k+1)^2]
        return idx, (disc[None] & on[:, None]).float().view(-1)

    def strike(s, pt, fire):
        """Lightning at the points pt [S, 2] where fire [S] is set: burns the food in
        the cells within STRIKE_R and returns that burnt mask [H * W] (whoever stands
        there dies this step). Touches only a small patch around each point."""
        idx, hit = s.discs(pt, STRIKE_R, fire)
        burn = torch.zeros(H * W, device=DEV).index_add_(0, idx, hit) > 0
        s.food.view(-1).masked_fill_(burn, 0)
        s.bolt[:, :2] = torch.where(fire[:, None], pt, s.bolt[:, :2])
        s.bolt[:, 2] = torch.where(fire, 1.0, s.bolt[:, 2])  # render-only flash
        return burn

    def summon_storm(s, x, y):
        """Key W: the calmest storm slot re-forms at (x, y), already near full strength."""
        if not STORMS:
            return
        i = int(s.storm_strength().argmin())
        s.storm_pos[i] = torch.tensor([x, y], device=DEV)
        s.storm_age[i] = 0.3 * s.storm_life[i]
        s.rain = s.rain_field()

    def volcanoes(s):
        """Advance the vents and the lava by one step. Dormant vents count down and
        erupt; erupting ones pour LAVA_RATE out at the vent and may hurl a bomb that
        splashes lava further off. Lava runs to lower neighbours (ground plus lava
        height, walls stop it), cools a little into ash and new ground, and burns
        the food it covers. Draws a fixed amount of RNG per step, never syncs, and
        is order-independent (rolls, and lava amounts that are multiples of 1/1024).

        The lava work costs a few ms, so it is skipped while s.lava_busy is False:
        no lava anywhere and no vent erupting or due to. step() sets it from the
        device flag s.busy_next at its one host sync, so after writing lava by hand
        set s.busy_next (or call volcanoes() directly with s.lava_busy set)."""
        r = torch.rand(VOLCANO_N, 3, device=DEV)
        throw = torch.randn(VOLCANO_N, 2, device=DEV) * BOMB_DIST * VOLCANO_R
        s.vent_wait -= 1
        s.vent_left = (s.vent_left - 1).clamp(min=0)
        start = (s.vent_wait <= 0) & (s.vent_left <= 0)
        length = ERUPT_STEPS * (0.5 + r[:, 0])
        s.vent_left = torch.where(start, length, s.vent_left)
        gap = length + VOLCANO_GAP * (0.5 + r[:, 1])
        s.vent_wait = torch.where(start, gap, s.vent_wait)
        on = s.vent_left > 0
        s.ash *= ASH_DECAY
        if s.lava_busy:
            s.lava_step(r, throw, on)
        # For the next step: is there lava, or a vent erupting or erupting next?
        s.busy_next = (s.lava.amax() > 0) | on.any() | (s.vent_wait <= 1).any()

    def lava_step(s, r, throw, on):
        """Pour, flow, cool and burn: the grid-wide part of volcanoes()."""
        # Pour at the vents, splash where bombs land (not on walls).
        q = 1 / 1024
        idx, disc = s.discs(s.vent_pos, 1.5, on)
        new = torch.zeros(H * W, device=DEV).index_add_(
            0,
            idx,
            disc * (round(LAVA_RATE / 9 / q) * q),  # spread over 9 cells
        )
        bomb = on & (r[:, 2] < BOMB_P)
        idx, disc = s.discs((s.vent_pos + throw) % s.size, BOMB_R, bomb)
        new.index_add_(0, idx, disc * (round(BOMB_LAVA / q) * q))
        if TERRAIN:
            new = new * s.open.view(-1)
        s.lava, rock = flow_and_cool(s.lava + new.view(H, W), s.elev, s.wall)
        s.elev += rock
        s.ash += rock
        s.food *= s.lava < LAVA_KILL

    def erupt(s, x, y):
        """Key E: the vent nearest (x, y) erupts now (it keeps erupting if it was)."""
        if not VOLCANO:
            return
        d = torus_delta(torch.tensor([x, y], device=DEV), s.vent_pos, s.size)
        i = int(d.norm(dim=1).argmin())
        s.vent_left[i] = max(float(s.vent_left[i]), ERUPT_STEPS)
        s.vent_wait[i] = max(float(s.vent_wait[i]), ERUPT_STEPS + VOLCANO_GAP / 2)
        s.lava_busy = True
        s.busy_next = torch.ones((), dtype=torch.bool, device=DEV)

    def tick_bolts(s):
        """Fade the lightning flashes by one frame (render only)."""
        s.bolt[:, 2] *= BOLT_FADE

    def flood(s):
        """Refill all food to the current fertility."""
        s.food.copy_(s.fert)

    def plague(s):
        """Infect a random fraction of creatures; it spreads for PLAGUE_STEPS steps."""
        s.sick |= s.alive & (torch.rand(N_MAX, device=DEV) < PLAGUE_START)
        s.plague_left = PLAGUE_STEPS

    def stats(s):
        pop = int(s.alive.sum())
        loops = float(s.loops[s.alive].float().mean()) if pop else 0.0
        return pop, loops

    def census(s):
        """Population summary for logging: means plus a loop-count histogram."""
        a = s.alive
        hist = torch.bincount(s.loops[a], minlength=K_MAX + 1)[1:]
        means = torch.stack(
            [
                s.loops[a].float().mean(),
                s.energy[a].mean(),
                s.age[a].float().mean(),
                s.food.mean(),
            ]
        ).nan_to_num()  # empty population -> 0
        row = {"t": s.t, "pop": int(hist.sum())}
        row.update(
            zip(("mean_loops", "mean_energy", "mean_age", "food"), means.tolist())
        )
        if PREDATION:
            row["mean_diet"] = float(s.diet[a].mean().nan_to_num())
            row["carnivores"] = int((s.diet[a] > 0.5).sum())
            row["meat"] = float(s.meat.sum())
        if SEX:
            row["mean_pick"] = float(s.pick[a].mean().nan_to_num())
        if BODY:
            for i, name in enumerate(("size", "speed", "sense")):
                row[f"mean_{name}"] = float(s.body[a, i].mean().nan_to_num())
        if SHARE:
            row["mean_give"] = float(s.gave[a].mean().nan_to_num())
        if SPECIES:
            row["n_species"] = int(torch.unique(s.species[a]).numel())
        if STORMS:
            row["rain"] = float(s.rain.mean())
            row["struck"] = int(s.struck)
        if VOLCANO:
            row["erupting"] = int((s.vent_left > 0).sum())
            row["lava"] = float(s.lava.sum())
            row["burned"] = int(s.burned)
        if DAYNIGHT:
            row["light"] = light_at(s.t)
        row.update({f"loops_{k}": n for k, n in enumerate(hist.tolist(), 1)})
        return row
