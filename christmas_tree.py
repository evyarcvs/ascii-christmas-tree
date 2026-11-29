"""
christmas_tree.py - 3D rotating ASCII Christmas tree on a pure black canvas.

Builds itself from trunk to star in real time:
  1. Falling snow & rotating perspective ground
  2. Drooping evergreen branches growing upward with a bright scan wave
  3. Golden garland spiraling up in drooping swags
  4. Glossy ornaments popping onto the boughs
  5. 170 branch-tip fairy lights twinkling on one by one
  6. Wrapped 3D presents popping in around the base
  7. Flashing Star of Bethlehem topper
  8. Typewriter Christmas greeting & cycling Christmas Bible verses

    python christmas_tree.py              # interactive window
    python christmas_tree.py --record     # export christmas_tree.mp4 (ffmpeg)

Keys: Space pause | R restart | V next verse | S screenshot | Esc quit
"""
import math
import shutil
import subprocess
import sys

import numpy as np
import pygame

__author__ = "ryo-builds"

TAU = 2.0 * math.pi
COLS, ROWS = 88, 72
CW, CH = 9, 14
FPS = 30
ASP = CW / CH

# 3D layout
GROUND = -1.25
Y0 = -0.92
Y1 = 1.48
CAM_D = 4.95
PITCH = 0.145
FOV = 98.0
TARGET = np.array([0.0, 0.05, 0.0], np.float32)

# animation timeline (seconds)
T_GROW = (0.9, 5.6)
T_GARLAND = (5.7, 8.1)
T_BALLS = (7.2, 9.5)
T_LIGHTS = (8.0, 11.4)
T_GIFTS = (10.2, 12.1)
T_STAR = 12.3
T_MSG = 13.5
T_VERSE = 17.5

# terminal palette on pure black
BG = (0, 0, 0)
DIM, ACCENT, SIGN = (96, 106, 126), (255, 198, 92), (178, 170, 202)
SIGNATURE = "christmas.ascii // ryo-builds"

WHITE = np.array([1.00, 1.00, 1.00], np.float32)
SNOW_COL = np.array([0.92, 0.96, 1.00], np.float32)
GOLD = np.array([1.00, 0.84, 0.28], np.float32)
BAUBLE_GOLD = np.array([1.00, 0.78, 0.22], np.float32)
WARM = np.array([1.00, 0.80, 0.36], np.float32)
RED = np.array([0.98, 0.22, 0.22], np.float32)
GREEN_BOX = np.array([0.18, 0.76, 0.34], np.float32)
BLUE_BOX = np.array([0.24, 0.48, 0.98], np.float32)
SILVER = np.array([0.86, 0.90, 0.98], np.float32)
TRUNK_COL = np.array([0.48, 0.29, 0.16], np.float32)
FLOOR_COL = np.array([0.46, 0.50, 0.62], np.float32)

# material ASCII ramps (ordered dark -> bright)
RAMPS = {
    "needle":  " .,:;^vx%&W#",
    "snow":    " .:+*#",
    "trunk":   " .:|#H",
    "garland": " .~-=#@",
    "ball":    " .:oO0@",
    "light":   " .+*o@",
    "gift":    " .:-+=X%#",
    "floor":   " ..--==",
}
MAT = {k: i for i, k in enumerate(RAMPS)}
LEVELS = 12
RAMP_LUT = np.array(
    [[ord(s[round(i * (len(s) - 1) / (LEVELS - 1))]) for i in range(LEVELS)]
     for s in RAMPS.values()],
    np.uint8,
)

MESSAGE = "M E R R Y   C H R I S T M A S   2 0 2 6"
VERSES = [
    ("For unto you is born this day a Saviour, Christ the Lord.", "Luke 2:11"),
    ("Glory to God in the highest, and on earth peace.", "Luke 2:14"),
    ("For unto us a child is born, The Prince of Peace.", "Isaiah 9:6"),
    ("They shall call his name Emmanuel, God with us.", "Matthew 1:23"),
]
V_CPS, V_HOLD, V_FADE = 26.0, 5.2, 0.9
VERSE_LINES = [f'"{v}"  - {r}' for v, r in VERSES]
VERSE_DURS = [len(line) / V_CPS + V_HOLD + V_FADE for line in VERSE_LINES]
VERSE_TOTAL_DUR = sum(VERSE_DURS)


def smooth(u):
    u = np.clip(u, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def unit(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)


def fib_sphere(n):
    i = np.arange(n, dtype=np.float32) + 0.5
    y = 1.0 - 2.0 * i / n
    r = np.sqrt(np.maximum(0.0, 1.0 - y * y))
    phi = i * 2.3999632
    return np.stack([np.cos(phi) * r, y, np.sin(phi) * r], 1).astype(np.float32)


def envelope(y):
    u = np.clip((y - Y0) / (Y1 - Y0), 0.0, 1.0)
    return 1.04 * ((1.0 - u) ** 0.88) * (0.93 + 0.07 * np.sin(u * 14.0 * math.pi))


def grow_time(y):
    u = np.clip((y - GROUND) / (Y1 - GROUND), 0.0, 1.0)
    return T_GROW[0] + (T_GROW[1] - T_GROW[0]) * u


# ---------------------------------------------------------------- 3D tree builder

class Parts:
    def __init__(self):
        self.items = []

    def add(self, p, nrm, col, mat, t0, *, base=0.85, centre=None, pop=False,
            phase=None, glow=0.0, is_light=False, flash=0.28):
        p = np.asarray(p, np.float32)
        n = len(p)
        if n == 0:
            return
        nrm = np.broadcast_to(np.asarray(nrm, np.float32), (n, 3)).copy()
        col = np.broadcast_to(np.asarray(col, np.float32), (n, 3)).copy()
        mat_a = np.broadcast_to(np.asarray(mat, np.uint8), (n,)).copy()
        t0_a = np.broadcast_to(np.asarray(t0, np.float32), (n,)).copy()
        base_a = np.broadcast_to(np.asarray(base, np.float32), (n,)).copy()
        ctr = np.zeros((n, 3), np.float32) if centre is None else np.broadcast_to(np.asarray(centre, np.float32), (n, 3)).copy()
        ph = np.zeros(n, np.float32) if phase is None else np.broadcast_to(np.asarray(phase, np.float32), (n,)).copy()
        self.items.append(dict(
            p=p, n=nrm, c=col, m=mat_a, t0=t0_a, base=base_a,
            ctr=ctr, pop=np.full(n, pop, bool), ph=ph,
            glow=np.full(n, glow, np.float32),
            light=np.full(n, is_light, bool),
            flash=np.full(n, flash, np.float32),
        ))

    def pack(self):
        out = {k: np.concatenate([it[k] for it in self.items]) for k in self.items[0]}
        order = np.argsort(out["t0"])
        return {k: v[order] for k, v in out.items()}


def build():
    rng = np.random.default_rng(7)
    q = Parts()
    tips = []

    # 1. crisp rotating perspective floor plane on y = GROUND
    gx = np.linspace(-6.4, 6.4, 62)
    gz = np.linspace(-6.4, 6.4, 62)
    XX, ZZ = np.meshgrid(gx, gz)
    fp = np.stack([XX.ravel(), np.full(XX.size, GROUND), ZZ.ravel()], 1)
    fd = np.hypot(fp[:, 0], fp[:, 2])
    keep_f = (fd > 0.25) & (fd < 6.5)
    fp, fd = fp[keep_f], fd[keep_f]
    fade = np.clip(1.08 - fd / 6.7, 0.18, 0.95).astype(np.float32)
    q.add(fp, [0, 1, 0], FLOOR_COL * fade[:, None], MAT["floor"], -1.0,
          base=fade * 0.78, flash=0.0)

    # 2. trunk with vertical bark streaks
    m_tr = 900
    ty = GROUND + rng.random(m_tr) * (Y0 + 0.14 - GROUND)
    tphi = rng.random(m_tr) * TAU
    tn = np.stack([np.cos(tphi), np.zeros(m_tr), np.sin(tphi)], 1)
    bark = 0.76 + 0.24 * np.sign(np.sin(tphi * 28.0 + ty * 6.0))
    tp = tn * 0.085 + np.stack([np.zeros(m_tr), ty, np.zeros(m_tr)], 1)
    q.add(tp, tn, TRUNK_COL * bark[:, None], MAT["trunk"], grow_time(ty), base=0.85)

    # 3. dark inner core cone so snow & floor dots don't poke through the tree
    m_in = 4200
    iy = Y0 + (Y1 - 0.08 - Y0) * rng.random(m_in)
    iphi = rng.random(m_in) * TAU
    inrm = unit(np.stack([np.cos(iphi), np.full(m_in, 0.35), np.sin(iphi)], 1))
    ir = 0.62 * envelope(iy)
    ip = np.stack([np.cos(iphi) * ir, iy, np.sin(iphi) * ir], 1)
    q.add(ip, inrm, [0.06, 0.30, 0.11], MAT["needle"], grow_time(iy), base=0.55)

    # 4. needles: 24 whorls of drooping spruce branches, denser & wider at bottom
    for i, y in enumerate(np.linspace(Y0 + 0.02, Y1 - 0.05, 24)):
        u = (y - Y0) / (Y1 - Y0)
        R = float(envelope(y)) + 0.05
        nb = int(6 + 12 * (1.0 - u))
        for b in range(nb):
            a = TAU * (b + 0.48 * rng.random()) / nb + i * 0.77
            L = R * rng.uniform(0.86, 1.08)
            n = int(18 + 165 * L)
            s = rng.random(n) ** 0.64                              # 0 trunk .. 1 tip
            d = np.array([math.cos(a), 0.0, math.sin(a)])
            side = np.array([-math.sin(a), 0.0, math.cos(a)])
            spread = (0.025 + 0.090 * s) * rng.normal(0.0, 1.0, n)
            sl = s * L
            p = d * sl[:, None] + side * spread[:, None]
            p[:, 1] = y + 0.06 * sl - 0.21 * (sl ** 2) + 0.014 * rng.normal(0.0, 1.0, n)
            nrm = unit(d * 0.75 + np.array([0.0, 0.55, 0.0]) + 0.30 * rng.normal(0.0, 1.0, (n, 3)))
            # light frost/snow on upward-facing outer branch tips
            is_snow = (s > 0.52) & (rng.random(n) < 0.065 * s) & (nrm[:, 1] > 0.48)
            g_var = rng.random((n, 1))
            green = np.array([0.08, 0.46, 0.16]) + np.array([0.12, 0.40, 0.14]) * g_var
            col = np.where(is_snow[:, None], SNOW_COL, green)
            mat = np.where(is_snow, MAT["snow"], MAT["needle"])
            ao = 0.42 + 0.58 * s
            t0 = grow_time(p[:, 1]) + 0.36 * s
            q.add(p, nrm, col, mat, t0, base=np.where(is_snow, 1.0, ao))
            tl = 0.94 * L
            tips.append(d * tl + np.array([0.0, y + 0.06 * tl - 0.21 * (tl ** 2), 0.0]))

    # 5. golden tinsel garland spiraling up in graceful drooping swags
    ug = np.linspace(0.0, 1.0, 2000)
    turns = 3.6
    yg = Y0 + 0.14 + (Y1 - Y0 - 0.42) * ug
    ag = TAU * turns * ug + 0.9
    swag = -0.072 * np.abs(np.sin(ag * 2.5))
    rg = envelope(yg) + 0.072
    line = np.stack([np.cos(ag) * rg, yg + swag, np.sin(ag) * rg], 1)
    gar_t0 = T_GARLAND[0] + (T_GARLAND[1] - T_GARLAND[0]) * ug
    gar_n = unit(np.stack([np.cos(ag), np.full_like(ag, 0.35), np.sin(ag)], 1))
    for _ in range(3):
        jit = rng.normal(0.0, 0.008, line.shape)
        q.add(line + jit, gar_n, GOLD, MAT["garland"], gar_t0, base=0.92, glow=0.20, flash=0.22)

    # 6. glossy 3D baubles popping onto the branches
    sphere = fib_sphere(90)
    for k in range(36):
        uk = (k + rng.random()) / 36.0
        yk = Y0 + 0.08 + uk * (Y1 - Y0 - 0.36)
        ak = k * 2.39996 + rng.random() * 0.35
        ck = np.array([math.cos(ak), 0.0, math.sin(ak)]) * (float(envelope(yk)) + 0.03) + np.array([0.0, yk - 0.03, 0.0])
        rad = 0.056 + 0.028 * (1.0 - uk)
        col = RED if k % 2 == 0 else BAUBLE_GOLD
        t0 = T_BALLS[0] + rng.random() * (T_BALLS[1] - T_BALLS[0])
        q.add(ck + sphere * rad, sphere, col, MAT["ball"], t0,
              base=1.12, centre=ck, pop=True, glow=0.22, flash=0.18)

    # 7. 170 warm fairy lights perched on branch tips, turning on one by one
    tips = np.asarray(tips, np.float32)
    pick = rng.choice(len(tips), min(170, len(tips)), replace=False)
    bulb = fib_sphere(14)
    light_t0 = np.sort(T_LIGHTS[0] + rng.random(len(pick)) * (T_LIGHTS[1] - T_LIGHTS[0]))
    rng.shuffle(light_t0)
    for c_tip, t0 in zip(tips[pick], light_t0):
        col = WARM if rng.random() < 0.80 else np.array([1.0, 0.96, 0.86], np.float32)
        ph = float(rng.random() * TAU)
        q.add(c_tip + bulb * 0.032, bulb, col, MAT["light"], float(t0),
              base=1.30, centre=c_tip, pop=True, phase=ph, glow=0.55,
              is_light=True, flash=0.18)

    # 8. 6 wrapped 3D gifts with crossed ribbons & bows popping in around the base
    gifts = [
        (0.30, 1.08, 0.30, 0.24, 0.28, 0.40, RED, GOLD),
        (1.42, 1.14, 0.26, 0.28, 0.26, 0.90, BLUE_BOX, SILVER),
        (2.55, 1.06, 0.33, 0.19, 0.25, 1.05, GOLD, RED),
        (3.68, 1.14, 0.24, 0.26, 0.25, 0.25, RED, WHITE),
        (4.72, 1.08, 0.29, 0.22, 0.29, 0.15, GREEN_BOX, RED),
        (5.62, 1.15, 0.23, 0.24, 0.23, 0.65, RED, GOLD),
    ]
    loop = fib_sphere(55)
    for gi, (ang, dist, w, h, d, rot, body_col, rib_col) in enumerate(gifts):
        areas = np.array([w * d, h * d, h * d, h * w, h * w])
        mg = int(3200 * areas.sum())
        face = rng.choice(5, mg, p=areas / areas.sum())
        fa, fb = rng.random(mg) - 0.5, rng.random(mg) - 0.5
        lx = np.select([face == 0, face == 1, face == 2], [fa * w, np.full(mg, w / 2), np.full(mg, -w / 2)], default=fa * w)
        ly = np.where(face == 0, h, (fb + 0.5) * h)
        lz = np.select([face == 0, face <= 2, face == 3], [fb * d, fa * d, np.full(mg, d / 2)], default=np.full(mg, -d / 2))
        ln = np.array([[0, 1, 0], [1, 0, 0], [-1, 0, 0], [0, 0, 1], [0, 0, -1]], np.float32)[face]
        on_x, on_z = np.abs(lx) < 0.025, np.abs(lz) < 0.025
        rib = np.select([face == 0, face <= 2], [on_x | on_z, on_z], default=on_x)

        bow_p = np.concatenate([
            loop * [0.055, 0.032, 0.026] + [sx * 0.048, h + 0.028, 0.0]
            for sx in (-1.0, 1.0)
        ])
        bow_n = np.concatenate([loop, loop])

        lp = np.concatenate([np.stack([lx, ly, lz], 1), bow_p])
        ln = np.concatenate([ln, bow_n])
        is_rib = np.concatenate([rib, np.ones(len(bow_p), bool)])
        cr, sr = math.cos(rot), math.sin(rot)
        R = np.array([[cr, 0, sr], [0, 1, 0], [-sr, 0, cr]], np.float32)
        base_c = np.array([math.cos(ang) * dist, GROUND, math.sin(ang) * dist], np.float32)
        wp = lp @ R.T + base_c
        wn = ln @ R.T
        col = np.where(is_rib[:, None], rib_col, body_col)
        t0 = T_GIFTS[0] + (T_GIFTS[1] - T_GIFTS[0]) * (gi / max(1, len(gifts) - 1))
        q.add(wp, wn, col, MAT["gift"], t0, base=1.02, centre=base_c, pop=True,
              glow=0.14, flash=0.20)

    scene = q.pack()

    # 9. snow & sky stars (drifting downward smoothly + gentle sway)
    n_snow = 360
    snow = dict(
        x=rng.uniform(-4.8, 4.8, n_snow).astype(np.float32),
        y=rng.uniform(-1.5, 3.2, n_snow).astype(np.float32),
        z=rng.uniform(-4.0, 4.0, n_snow).astype(np.float32),
        vy=rng.uniform(0.16, 0.36, n_snow).astype(np.float32),
        ph=(rng.random(n_snow) * TAU).astype(np.float32),
        ch=rng.choice(np.frombuffer(b".+++*", np.uint8), n_snow),
    )
    n_sky = 170
    sky = dict(
        c=(rng.random(n_sky) * COLS).astype(np.int32),
        r=(rng.random(n_sky) * 34).astype(np.int32),
        b=rng.uniform(0.32, 0.92, n_sky).astype(np.float32),
        f=rng.uniform(0.7, 2.6, n_sky).astype(np.float32),
        ph=(rng.random(n_sky) * TAU).astype(np.float32),
        ch=rng.choice(np.frombuffer(b"..++*", np.uint8), n_sky),
    )

    scene["light_times"] = np.sort(light_t0).astype(np.float32)
    scene["snow"] = snow
    scene["sky"] = sky
    return scene


# ---------------------------------------------------------------- projection & star

def project(P, yaw):
    q = P - TARGET
    c, s = math.cos(yaw), math.sin(yaw)
    x = q[:, 0] * c + q[:, 2] * s
    z = -q[:, 0] * s + q[:, 2] * c
    cp, sp = math.cos(PITCH), math.sin(PITCH)
    y2 = q[:, 1] * cp - z * sp
    z2 = q[:, 1] * sp + z * cp
    depth = CAM_D - z2
    inv = FOV / np.maximum(depth, 0.3)
    sx = COLS * 0.5 + x * inv
    sy = ROWS * 0.455 - y2 * inv * ASP
    return sx, sy, depth


def in_star_poly(px, py, r_outer, r_inner):
    """Exact 5-pointed star polygon containment test (vectorized)."""
    angs = np.linspace(math.pi / 2.0, math.pi / 2.0 + TAU, 11)[:-1]
    radii = np.where(np.arange(10) % 2 == 0, r_outer, r_inner)
    vx = np.cos(angs) * radii
    vy = np.sin(angs) * radii
    res = np.zeros(np.broadcast_shapes(px.shape, py.shape), bool)
    for i in range(10):
        x1, y1 = vx[i], vy[i]
        x2, y2 = vx[(i + 1) % 10], vy[(i + 1) % 10]
        res ^= ((y1 > py) != (y2 > py)) & (px < (x2 - x1) * (py - y1) / (y2 - y1 + 1e-12) + x1)
    return res


def draw_star(char, col, glow, cx, cy, size, t, power, flash=0.0):
    """Crisp five-pointed golden star with shooting flash rays on ignition."""
    tint = GOLD + (WHITE - GOLD) * flash
    pwr = power * (1.0 + 1.55 * flash)

    # thin rays first (skip rays pointing straight down into the tree)
    for k in range(8):
        ang = k * TAU / 8.0 + 0.08 * math.sin(t * 0.7)
        if math.sin(ang) < -0.35:
            continue
        reach = size * (2.6 + 0.75 * math.sin(t * 3.0 + k * 1.3)) * (1.0 if k % 2 == 0 else 0.72) * (1.0 + 1.3 * flash)
        ch = ord("-/|\\"[int(round((math.degrees(ang) % 180.0) / 45.0)) % 4])
        s = size * 1.05
        while s < reach:
            rx = int(round(cx + math.cos(ang) * s / ASP))
            ry = int(round(cy - math.sin(ang) * s))
            if 0 <= ry < ROWS and 0 <= rx < COLS:
                fall = pwr * 0.70 * (1.0 - s / reach)
                if fall > 0.14:
                    rgb = np.clip(tint * fall, 0.0, 1.0)
                    if rgb.max() > col[ry, rx].max():
                        char[ry, rx] = ch
                        col[ry, rx] = rgb
                        glow[ry, rx] = np.maximum(glow[ry, rx], rgb * 0.55)
            s += 0.5

    # filled 5-pointed star body (classic golden-ratio inner radius)
    r_out = size * 1.18
    r_in = r_out * 0.37
    r0 = max(0, int(cy - r_out) - 2)
    r1 = min(ROWS, int(cy + r_out) + 3)
    c0 = max(0, int(cx - r_out / ASP) - 2)
    c1 = min(COLS, int(cx + r_out / ASP) + 3)
    if r1 <= r0 or c1 <= c0:
        return
    yy = (cy - np.arange(r0, r1, dtype=np.float32))[:, None]
    xx = ((np.arange(c0, c1, dtype=np.float32) - cx) * ASP)[None, :]
    inside = in_star_poly(xx, yy, r_out, r_in)
    if not inside.any():
        return
    rr, cc = np.nonzero(inside)
    d = np.hypot(xx[0, cc], yy[rr, 0]) / (r_out + 1e-6)
    shade = np.clip((1.15 - 0.55 * d) * pwr, 0.0, 1.3)
    chs = np.where(d < 0.34, ord("@"), np.where(d < 0.68, ord("#"), ord("*"))).astype(np.uint8)
    rgb = np.clip(tint[None, :] * np.minimum(1.15, shade)[:, None], 0.0, 1.0)
    gr, gc = rr + r0, cc + c0
    char[gr, gc] = chs
    col[gr, gc] = rgb
    glow[gr, gc] = np.maximum(glow[gr, gc], rgb * (0.62 + 0.30 * flash))


# ---------------------------------------------------------------- frame renderer

def render(sc, t, verse_offset=0):
    char = np.full((ROWS, COLS), 32, np.uint8)
    col = np.zeros((ROWS, COLS, 3), np.float32)
    glow = np.zeros((ROWS, COLS, 3), np.float32)
    yaw = 0.31 * t                                                 # smooth 360° spin

    # 1. crisp subtle stars in the upper pitch-black sky
    sk = sc["sky"]
    stw = sk["b"] * (0.58 + 0.42 * np.sin(t * sk["f"] + sk["ph"]))
    char[sk["r"], sk["c"]] = sk["ch"]
    col[sk["r"], sk["c"]] = stw[:, None] * SNOW_COL

    # 2. falling 3D snowfield with parallax
    sn = sc["snow"]
    sy_3d = 3.0 - ((3.0 - sn["y"] + t * sn["vy"]) % 4.4)
    sx_3d = sn["x"] + 0.12 * np.sin(t * 0.9 + sn["ph"])
    SP = np.stack([sx_3d, sy_3d, sn["z"]], 1).astype(np.float32)
    scx, scy, sd = project(SP, yaw * 0.35)
    sc_i = np.rint(scx).astype(np.int32)
    sr_i = np.rint(scy).astype(np.int32)
    sok = (sc_i >= 0) & (sc_i < COLS) & (sr_i >= 0) & (sr_i < ROWS) & (sd > 0.6)
    if sok.any():
        sb = np.clip(1.45 - sd[sok] / 6.8, 0.22, 1.0)
        sr_o, sc_o = sr_i[sok], sc_i[sok]
        char[sr_o, sc_o] = sn["ch"][sok]
        col[sr_o, sc_o] = sb[:, None] * SNOW_COL

    # 3. 3D scene — visible prefix slice, pop-in transform, and 64-bit z-buffer cull
    n_vis = int(np.searchsorted(sc["t0"], t, side="right"))
    if n_vis > 0:
        P = sc["p"][:n_vis]
        age = t - sc["t0"][:n_vis]
        # elastic pop-in on newly appearing baubles, lights, and gifts
        pop_mask = sc["pop"][:n_vis] & (age < 0.28)
        if pop_mask.any():
            P = P.copy()
            u = age[pop_mask] / 0.28
            # slight overshoot spring: 0 -> 1.15 -> 1.0
            scale = np.sin(u * math.pi * 0.5) * (1.0 + 0.16 * np.sin(u * math.pi))
            ctr = sc["ctr"][:n_vis][pop_mask]
            P[pop_mask] = ctr + (P[pop_mask] - ctr) * scale[:, None]

        cx, cy, depth = project(P, yaw)
        ci = np.rint(cx).astype(np.int32)
        ri = np.rint(cy).astype(np.int32)
        ok = np.nonzero((ci >= 0) & (ci < COLS) & (ri >= 0) & (ri < ROWS) & (depth > 0.4))[0]
        if len(ok):
            idx = ri[ok] * COLS + ci[ok]
            d_q = np.clip(depth[ok] * 65536.0, 0.0, 4294967295.0).astype(np.uint64)
            packed = (d_q << np.uint64(32)) | ok.astype(np.uint64)
            zb = np.full(ROWS * COLS, np.uint64(0xFFFFFFFFFFFFFFFF), np.uint64)
            np.minimum.at(zb, idx, packed)
            win = np.nonzero(zb != np.uint64(0xFFFFFFFFFFFFFFFF))[0]
            sel = (zb[win] & np.uint64(0xFFFFFFFF)).astype(np.intp)

            # deferred shading on winning frontmost cells only
            nrm = sc["n"][sel]
            # rotate normals into camera-space light direction
            cyaw, syaw = math.cos(yaw), math.sin(yaw)
            nx = nrm[:, 0] * cyaw + nrm[:, 2] * syaw
            ny = nrm[:, 1]
            nz = -nrm[:, 0] * syaw + nrm[:, 2] * cyaw
            ndotl = np.clip(nx * 0.42 + ny * 0.62 + nz * 0.66, 0.0, 1.0)
            spec = np.clip(nx * 0.25 + ny * 0.45 + nz * 0.86, 0.0, 1.0) ** 14

            mat_s = sc["m"][sel]
            base_s = sc["base"][sel]
            age_s = age[sel]
            is_l = sc["light"][sel]
            ph_s = sc["ph"][sel]

            shade = (0.30 + 0.78 * ndotl) * base_s
            # baubles get a bright specular pinpoint
            is_ball = mat_s == MAT["ball"]
            shade = np.where(is_ball, shade + 0.55 * spec, shade)
            # fairy lights breathe softly
            tw = 0.62 + 0.38 * np.sin(t * 4.2 + ph_s)
            shade = np.where(is_l, 0.75 + 0.45 * tw, shade)

            lvl = np.clip(np.rint(shade * (LEVELS - 1)).astype(np.int32), 1, LEVELS - 1)
            codes = RAMP_LUT[mat_s, lvl]

            C = sc["c"][sel]
            rgb = C * np.clip(shade, 0.18, 1.25)[:, None]
            rgb = np.where(is_ball[:, None], rgb + WHITE * (0.45 * spec)[:, None], rgb)
            rgb = np.where(is_l[:, None], C * (0.70 + 0.55 * tw)[:, None], rgb)

            # rising white scan-wave flash on newly materialized points
            fl = sc["flash"][sel]
            fresh = (fl > 0.0) & (age_s < fl)
            if fresh.any():
                u_f = np.clip(1.0 - age_s[fresh] / fl[fresh], 0.0, 1.0)
                w_mix = u_f * u_f
                rgb[fresh] = rgb[fresh] * (1.0 - w_mix[:, None]) + WHITE * w_mix[:, None]
                hi = u_f > 0.42
                f_codes = codes[fresh]
                f_codes = np.where(hi, np.where(mat_s[fresh] == MAT["garland"], ord("@"), ord("#")), f_codes)
                codes[fresh] = f_codes

            g_s = sc["glow"][sel]
            g_s = np.where(fresh, np.maximum(g_s, 0.35), g_s)
            rgb = np.clip(rgb, 0.0, 1.0)

            char.reshape(-1)[win] = codes
            col.reshape(-1, 3)[win] = rgb
            glow.reshape(-1, 3)[win] = np.maximum(glow.reshape(-1, 3)[win], rgb * g_s[:, None])

    # 4. Star of Bethlehem topper (bursts white on ignition, settles to gold)
    if t >= T_STAR - 0.15:
        on = float(smooth((t - T_STAR) / 0.32))
        flash = float(np.clip(1.0 - max(0.0, t - T_STAR) / 0.95, 0.0, 1.0) ** 2)
        tx, ty, _ = project(np.array([[0.0, Y1 + 0.11, 0.0]], np.float32), yaw)
        sz = (1.6 + 1.8 * on) * (1.0 + 0.05 * math.sin(t * 3.2))
        draw_star(char, col, glow, float(tx[0]), float(ty[0]), sz, t, 0.45 + 0.65 * on, flash=flash)

    # 5. festive greeting typing out cleanly below the tree
    if t > T_MSG:
        row_m = ROWS - 9
        x0 = (COLS - len(MESSAGE)) // 2
        shown = min(len(MESSAGE), int((t - T_MSG) * 10.5))
        char[row_m - 1:row_m + 2, max(0, x0 - 3):min(COLS, x0 + shown + 3)] = 32
        col[row_m - 1:row_m + 2, max(0, x0 - 3):min(COLS, x0 + shown + 3)] = 0.0
        tints = (RED, GOLD, GREEN_BOX)
        for i, ch in enumerate(MESSAGE[:shown]):
            if ch != " ":
                tint = tints[(i // 2 + int(t * 1.5)) % 3]
                br = 0.86 + 0.18 * math.sin(t * 5.0 + i)
                rgb = np.clip(tint * br, 0.0, 1.0)
                char[row_m, x0 + i] = ord(ch)
                col[row_m, x0 + i] = rgb
                glow[row_m, x0 + i] = rgb * 0.25

    # 6. single-line Christmas Bible verse typing below the greeting
    vt = t - T_VERSE
    if vt > 0.0:
        e = vt % VERSE_TOTAL_DUR
        vi = 0
        while e > VERSE_DURS[vi]:
            e -= VERSE_DURS[vi]
            vi += 1
        vi = (vi + verse_offset) % len(VERSES)
        v_text, _ = VERSES[vi]
        full_line = VERSE_LINES[vi]
        dur = VERSE_DURS[vi]
        ev = e % dur if verse_offset else e
        alpha = min(1.0, max(0.0, (dur - ev) / V_FADE))
        shown_v = min(len(full_line), int(ev * V_CPS))
        row_v = ROWS - 6
        x0_v = max(2, (COLS - len(full_line)) // 2)
        char[row_v, max(0, x0_v - 2):min(COLS, x0_v + len(full_line) + 2)] = 32
        col[row_v, max(0, x0_v - 2):min(COLS, x0_v + len(full_line) + 2)] = 0.0
        ref_start = len(v_text) + 3
        for j, ch in enumerate(full_line[:shown_v]):
            if ch != " " and x0_v + j < COLS:
                base_c = GOLD if j >= ref_start else SNOW_COL * 0.88
                fresh_v = min(1.0, (shown_v - j) / 5.0)
                rgb = np.clip((base_c * fresh_v + WHITE * (1.0 - fresh_v)) * alpha, 0.0, 1.0)
                char[row_v, x0_v + j] = ord(ch)
                col[row_v, x0_v + j] = rgb
        if shown_v < len(full_line) and x0_v + shown_v < COLS and int(t * 3.5) % 2:
            char[row_v, x0_v + shown_v] = ord("_")
            col[row_v, x0_v + shown_v] = GOLD * alpha

    n_lights = int(np.searchsorted(sc["light_times"], t, side="right"))
    info = dict(
        rot=(math.degrees(yaw) % 360.0),
        lights=n_lights,
        letters=int((char != 32).sum()),
    )
    return char, col, glow, info


# ---------------------------------------------------------------- window

class Renderer:
    def __init__(self, ch=CH):
        self.ch = ch
        self.cw = max(6, round(ch * ASP))
        self.w, self.h = COLS * self.cw, ROWS * self.ch
        mono = "consolas,menlo,dejavusansmono,couriernew,monospace"
        size = ch
        font = pygame.font.SysFont(mono, size)
        while size > 6 and (font.get_height() > ch or font.size("M")[0] > self.cw + 1):
            size -= 1
            font = pygame.font.SysFont(mono, size)
        y_off = (self.ch - font.get_height()) // 2
        self.glyphs = {}
        for code in range(33, 127):
            s = pygame.Surface((self.cw, self.ch))
            g = font.render(chr(code), True, (255, 255, 255))
            s.blit(g, ((self.cw - g.get_width()) // 2, y_off))
            self.glyphs[code] = s
        self.tinted = {}
        self.hud = pygame.font.SysFont(mono, max(12, ch))
        self.surf = pygame.Surface((self.w, self.h))

    def draw(self, char, col, glow, info, t, paused):
        Q = 23
        r, c = np.nonzero(char != 32)
        q = np.clip(np.rint(col[r, c] * Q), 0, Q).astype(np.int64)
        keys = ((char[r, c].astype(np.int64) * 32 + q[:, 0]) * 32 + q[:, 1]) * 32 + q[:, 2]
        xs, ys = (c * self.cw).tolist(), (r * self.ch).tolist()
        tinted, glyphs, todo = self.tinted, self.glyphs, []
        for k, x, y in zip(keys.tolist(), xs, ys):
            s = tinted.get(k)
            if s is None:
                code, rest = divmod(k, 32768)
                rgb = (rest >> 10, (rest >> 5) & 31, rest & 31)
                s = glyphs[code].copy()
                s.fill(tuple(min(255, v * 255 // Q) for v in rgb), special_flags=pygame.BLEND_MULT)
                tinted[k] = s
            todo.append((s, (x, y)))

        self.surf.fill(BG)
        self.surf.fblits(todo)

        # whisper-tight bloom ONLY on star & lights so the black screen stays pure #000000
        if glow.max() > 0.05:
            gs = pygame.surfarray.make_surface(
                (np.clip(glow, 0.0, 1.0) * 255).astype(np.uint8).transpose(1, 0, 2)
            )
            b = pygame.transform.smoothscale(gs, (max(1, COLS // 2), max(1, ROWS // 2)))
            b = pygame.transform.smoothscale(b, (self.w, self.h))
            b.fill((75, 75, 75), special_flags=pygame.BLEND_MULT)
            self.surf.blit(b, (0, 0), special_flags=pygame.BLEND_ADD)

        # minimal telemetry HUD
        lh = self.hud.get_linesize()
        top_s = self.hud.render(("paused  " if paused else "") + f"\u2022 t {t:05.2f}s", True, ACCENT)
        self.surf.blit(top_s, (self.w - top_s.get_width() - 12, 8))

        by = self.h - lh * 3 - 8
        self.surf.blit(self.hud.render(SIGNATURE, True, SIGN), (12, by))
        self.surf.blit(
            self.hud.render(f"rotation {info['rot']:06.2f}\u00b0     lights  {info['lights']}", True, DIM),
            (12, by + lh),
        )
        self.surf.blit(self.hud.render(f"letters  {info['letters']:,}", True, DIM), (12, by + lh * 2))
        return self.surf


def main():
    record = "--record" in sys.argv
    if record and shutil.which("ffmpeg") is None:
        sys.exit("error: ffmpeg not found on PATH (required for --record)")

    pygame.init()
    if record:
        ch = CH
    else:
        avail = pygame.display.Info().current_h - 100
        ch = int(min(CH, max(9, avail // ROWS)))
    rend = Renderer(ch)
    screen = pygame.display.set_mode((rend.w, rend.h))
    pygame.display.set_caption(
        "christmas.ascii // ryo-builds  -  Space pause | R restart | V next verse | S screenshot | Esc quit"
    )
    scene = build()

    if record:
        secs = 36.0
        w, h = rend.w + rend.w % 2, rend.h + rend.h % 2
        ff = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo",
             "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(FPS), "-i", "-",
             "-pix_fmt", "yuv420p", "-c:v", "libx264", "-crf", "18",
             "christmas_tree.mp4"],
            stdin=subprocess.PIPE,
        )
        canvas = pygame.Surface((w, h))
        stopped = False
        for i in range(int(secs * FPS)):
            for e in pygame.event.get():
                if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                    stopped = True
            if stopped:
                break
            t = i / FPS
            surf = rend.draw(*render(scene, t), t, False)
            canvas.fill(BG)
            canvas.blit(surf, (0, 0))
            ff.stdin.write(pygame.image.tobytes(canvas, "RGB"))
            screen.blit(surf, (0, 0))
            pygame.display.flip()
            if i % FPS == 0:
                print(f"\rrecording {t:4.0f}/{secs:.0f}s", end="", flush=True)
        ff.stdin.close()
        ff.wait()
        pygame.quit()
        print("\nsaved christmas_tree.mp4")
        return

    clock = pygame.time.Clock()
    t, paused, shots, verse_off = 0.0, False, 0, 0
    while True:
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                pygame.quit()
                return
            if e.type == pygame.KEYDOWN:
                if e.key == pygame.K_SPACE:
                    paused = not paused
                elif e.key == pygame.K_r:
                    t = 0.0
                    verse_off = 0
                elif e.key == pygame.K_v:
                    verse_off = (verse_off + 1) % len(VERSES)
                elif e.key == pygame.K_s:
                    shots += 1
                    pygame.image.save(screen, f"christmas_tree_{shots:02d}.png")
        dt = clock.tick(FPS) / 1000.0
        if not paused:
            t += min(dt, 0.1)
        screen.blit(rend.draw(*render(scene, t, verse_off), t, paused), (0, 0))
        pygame.display.flip()


if __name__ == "__main__":
    main()
