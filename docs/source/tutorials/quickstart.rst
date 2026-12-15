import sys, math, subprocess, time
import numpy as np
from functools import lru_cache
from PIL import Image, ImageDraw, ImageFont, ImageFilter

W, H, S, FPS = 1280, 720, 2, 24
BRAND = "CELLERIKT"
CREAM = (241, 232, 216); BEIGE = (214, 196, 168); WHITE = (251, 248, 242)
BROWN = (104, 72, 50); DBROWN = (52, 36, 27); BLACK = (22, 17, 14)
AMBER = (200, 150, 92); SAND = (228, 212, 186)
FD = '/usr/share/fonts/truetype/liberation/'

@lru_cache(None)
def font(sz, style='Regular'):
    return ImageFont.truetype(FD + 'LiberationSerif-%s.ttf' % style, int(sz * S))

def lerp(a, b, t): return a + (b - a) * t
def clamp(x, a=0.0, b=1.0): return max(a, min(b, x))
def ease(x):
    x = clamp(x); return x * x * (3 - 2 * x)
def mix(c1, c2, t): return tuple(int(lerp(a, b, t)) for a, b in zip(c1, c2))

@lru_cache(None)
def grad_col(top, bot):
    t = np.linspace(0, 1, H * S, dtype=np.float32)[:, None, None]
    a = np.array(top, np.float32)[None, None, :]; b = np.array(bot, np.float32)[None, None, :]
    return (a + (b - a) * t).astype(np.uint8)

def bg(top, bot):
    return Image.fromarray(np.ascontiguousarray(np.broadcast_to(grad_col(top, bot), (H * S, W * S, 3))))

def lut(alpha): return [int(v * alpha) for v in range(256)]

def shape(im, kind, pts, color, alpha=1.0, blur=0, r=0, width=0):
    if alpha <= 0.005: return
    if kind in ('poly', 'line'):
        xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
    elif kind == 'segs':
        xs = [p[0] for s in pts for p in s]; ys = [p[1] for s in pts for p in s]
    else:
        xs = [pts[0], pts[2]]; ys = [pts[1], pts[3]]
    pad = blur * 3 + max(width, 2) + 1
    ax0, ay0, ax1, ay1 = min(xs) - pad, min(ys) - pad, max(xs) + pad, max(ys) + pad
    f = 1 if blur == 0 else (4 if blur >= 8 else 2)
    sc = S / f
    mw = max(1, int((ax1 - ax0) * sc) + 1); mh = max(1, int((ay1 - ay0) * sc) + 1)
    m = Image.new('L', (mw, mh), 0); d = ImageDraw.Draw(m)
    Lp = lambda x, y: ((x - ax0) * sc, (y - ay0) * sc)
    w = max(1, int((width or 2) * sc))
    if kind == 'poly':
        d.polygon([Lp(*p) for p in pts], fill=255)
    elif kind == 'line':
        d.line([Lp(*p) for p in pts], fill=255, width=w, joint='curve')
    elif kind == 'segs':
        for a, b in pts: d.line([Lp(*a), Lp(*b)], fill=255, width=w)
    elif kind == 'ell':
        box = [*Lp(pts[0], pts[1]), *Lp(pts[2], pts[3])]
        if width: d.ellipse(box, outline=255, width=w)
        else: d.ellipse(box, fill=255)
    elif kind == 'rrect':
        box = [*Lp(pts[0], pts[1]), *Lp(pts[2], pts[3])]
        if width: d.rounded_rectangle(box, radius=r * sc, outline=255, width=w)
        else: d.rounded_rectangle(box, radius=r * sc, fill=255)
    if blur:
        m = m.filter(ImageFilter.GaussianBlur(blur * sc))
        m = m.resize((int((ax1 - ax0) * S) + 1, int((ay1 - ay0) * S) + 1), Image.BILINEAR)
    X0 = int(round(ax0 * S)); Y0 = int(round(ay0 * S))
    cx0 = max(X0, 0); cy0 = max(Y0, 0); cx1 = min(X0 + m.width, W * S); cy1 = min(Y0 + m.height, H * S)
    if cx1 <= cx0 or cy1 <= cy0: return
    if (cx0, cy0, cx1, cy1) != (X0, Y0, X0 + m.width, Y0 + m.height):
        m = m.crop((cx0 - X0, cy0 - Y0, cx1 - X0, cy1 - Y0))
    if alpha < 1: m = m.point(lut(alpha))
    im.paste(color, (cx0, cy0, cx1, cy1), m)

def text(im, s, cx, cy, size, color, tracking=0, alpha=1.0, style='Regular', alphas=None):
    if alpha <= 0.01: return
    f = font(size, style); ws = [f.getlength(c) for c in s]; trk = tracking * S
    total = sum(ws) + trk * (len(s) - 1)
    mh = int(size * S * 1.6); mw = int(total) + int(size * S)
    m = Image.new('L', (mw, mh), 0); d = ImageDraw.Draw(m)
    x = size * S / 2; base = int(size * S * 1.15)
    for i, c in enumerate(s):
        a = 255 if alphas is None else int(255 * clamp(alphas[i]))
        if a > 0: d.text((x, base), c, font=f, fill=a, anchor='ls')
        x += ws[i] + trk
    if alpha < 1: m = m.point(lut(alpha))
    px = int(cx * S - total / 2 - size * S / 2); py = int(cy * S + 0.33 * size * S - base)
    im.paste(color, (px, py, px + mw, py + mh), m)

def bez(p0, p1, p2, n=24):
    out = []
    for k in range(n + 1):
        u = k / n
        out.append(((1 - u) ** 2 * p0[0] + 2 * (1 - u) * u * p1[0] + u * u * p2[0],
                    (1 - u) ** 2 * p0[1] + 2 * (1 - u) * u * p1[1] + u * u * p2[1]))
    return out

def particles(im, t, n, seed, color, alpha, box, vx, vy, rmax=2.2):
    rs = np.random.RandomState(seed); x0, y0, x1, y1 = box; w = x1 - x0; h = y1 - y0
    px = rs.rand(n) * w; py = rs.rand(n) * h; ph = rs.rand(n) * 6.28; rr = 0.8 + rs.rand(n) * rmax
    for i in range(n):
        x = x0 + (px[i] + t * vx * (0.6 + 0.8 * (i % 3) / 2)) % w
        y = y0 + (py[i] + t * vy * (0.6 + 0.8 * (i % 3) / 2)) % h
        a = alpha * (0.5 + 0.5 * math.sin(t * 1.3 + ph[i]))
        shape(im, 'ell', (x - rr[i], y - rr[i], x + rr[i], y + rr[i]), color, a)

# ---------- bottle ----------
def body_grad(color, bwp, bhp, shine=-1, hl=14):
    t = np.linspace(0, 1, bwp, dtype=np.float32)[None, :, None]
    base = np.array(color, np.float32)[None, None, :]
    arr = base * (1.0 - 0.20 * t ** 1.5) + hl * np.exp(-((t - 0.2) / 0.07) ** 2)
    if shine >= 0: arr = arr + 28 * np.exp(-((t - shine) / 0.06) ** 2)
    arr = np.broadcast_to(arr, (bhp, bwp, 3))
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))

def bottle(im, cx, base, h, body, ink, name, p, outline, shine=-1, hl=14, keep=0.35):
    bw = 0.40 * h; bh = 0.70 * h; neck_h = 0.045 * h; col_h = 0.04 * h; head_h = 0.055 * h
    shape(im, 'ell', (cx - bw * 0.62, base - 7, cx + bw * 0.62, base + 15), BLACK, 0.22 * ease(p * 2), blur=6)
    x0 = cx - bw * 0.9; x1 = cx + bw * 0.9
    top = base - (bh + neck_h + col_h + head_h) - 6; bot = base + 6
    Wp = int((x1 - x0) * S); Hp = int((bot - top) * S)
    Lc = lambda x, y: ((x - x0) * S, (y - top) * S)
    fill = Image.new('RGBA', (Wp, Hp), (0, 0, 0, 0)); fd = ImageDraw.Draw(fill)
    line = Image.new('RGBA', (Wp, Hp), (0, 0, 0, 0)); ld = ImageDraw.Draw(line)
    body_box = (cx - bw / 2, base - bh, cx + bw / 2, base)
    neck_box = (cx - 0.13 * bw, base - bh - neck_h, cx + 0.13 * bw, base - bh + 4)
    col_box = (cx - 0.18 * bw, base - bh - neck_h - col_h, cx + 0.18 * bw, base - bh - neck_h)
    hy = base - bh - neck_h - col_h - head_h
    head_box = (cx - 0.24 * bw, hy, cx + 0.24 * bw, hy + head_h)
    noz_box = (cx + 0.1 * bw, hy + head_h * 0.2, cx + 0.52 * bw, hy + head_h * 0.2 + 0.022 * h)
    rr = bw * 0.16
    # body fill with cylinder shading
    bx0, by0 = Lc(body_box[0], body_box[1]); bx1, by1 = Lc(body_box[2], body_box[3])
    g = body_grad(body, int(bx1 - bx0), int(by1 - by0), shine, hl)
    bm = Image.new('L', g.size, 0)
    ImageDraw.Draw(bm).rounded_rectangle([0, 0, g.width - 1, g.height - 1], radius=rr * S, fill=255)
    fill.paste(g, (int(bx0), int(by0)), bm)
    dark = mix(body, BLACK, 0.3); mid = mix(body, DBROWN, 0.45)
    parts = [(neck_box, 2, dark), (col_box, 3, mid), (head_box, 5, dark), (noz_box, 3, dark)]
    for box, rad, col in parts:
        fd.rounded_rectangle([*Lc(box[0], box[1]), *Lc(box[2], box[3])], radius=rad * S, fill=col + (255,))
    for box, rad in [(body_box, rr)] + [(b, r_) for b, r_, _ in parts]:
        ld.rounded_rectangle([*Lc(box[0], box[1]), *Lc(box[2], box[3])], radius=rad * S, outline=outline + (255,), width=int(2 * S))
    fa = ease((p - 0.45) / 0.55)
    if p < 0.6:
        ry = int(Hp - (p / 0.6) * Hp)
        line.paste((0, 0, 0, 0), (0, 0, Wp, ry))
    fill.putalpha(fill.getchannel('A').point(lut(fa)))
    line.putalpha(line.getchannel('A').point(lut(1.0 - (1 - keep) * fa)))
    X0 = int(round(x0 * S)); Y0 = int(round(top * S))
    im.paste(fill, (X0, Y0), fill); im.paste(line, (X0, Y0), line)
    if fa > 0.02:
        yb = base - bh * 0.5
        shape(im, 'line', [(cx - bw * 0.26, yb - bw * 0.12), (cx + bw * 0.26, yb - bw * 0.12)], ink, 0.6 * fa, width=1)
        text(im, BRAND, cx, yb, bw * 0.088, ink, tracking=bw * 0.018, alpha=fa)
        text(im, name, cx, yb + bw * 0.125, bw * 0.058, ink, tracking=bw * 0.02, alpha=0.9 * fa)
        shape(im, 'line', [(cx - bw * 0.26, yb + bw * 0.2), (cx + bw * 0.26, yb + bw * 0.2)], ink, 0.6 * fa, width=1)

# ---------- botanicals ----------
def flower(im, x, y, r, rot, bloom, fillc=WHITE, edge=BROWN, center=AMBER):
    if bloom <= 0.03: return
    n = 6
    for i in range(n):
        a = rot + i * 2 * math.pi / n; L = r * bloom; wd = 0.30 * L
        dx, dy = math.cos(a), math.sin(a); nx, ny = -dy, dx
        top = []; bt = []
        for k in range(13):
            s = k / 12; al = s * L; hw = wd * math.sin(math.pi * s) ** 0.85
            top.append((x + dx * al + nx * hw, y + dy * al + ny * hw))
            bt.append((x + dx * al - nx * hw, y + dy * al - ny * hw))
        poly = top + bt[::-1]
        shape(im, 'poly', poly, fillc, 0.96)
        shape(im, 'line', poly + [poly[0]], edge, 0.75, width=1.2)
    cr = r * 0.12 * bloom
    shape(im, 'ell', (x - cr, y - cr, x + cr, y + cr), center)
    shape(im, 'ell', (x - cr * 0.5, y - cr * 0.5, x + cr * 0.5, y + cr * 0.5), BROWN, 0.8)

def star_anise(im, x, y, r, rot, alpha=1.0):
    pts = []
    for i in range(16):
        a = rot + i * math.pi / 8; rr = r if i % 2 == 0 else r * 0.45
        pts.append((x + math.cos(a) * rr, y + math.sin(a) * rr))
    shape(im, 'poly', pts, (112, 74, 48), alpha)
    shape(im, 'line', pts + [pts[0]], AMBER, 0.7 * alpha, width=1.2)
    shape(im, 'ell', (x - r * .18, y - r * .18, x + r * .18, y + r * .18), (60, 38, 26), alpha)

def lavender(im, x0, y0, x1, y1, alpha, col=(205, 188, 160)):
    shape(im, 'line', bez((x0, y0), ((x0 + x1) / 2 + 12, (y0 + y1) / 2), (x1, y1), 16), col, 0.8 * alpha, width=1.6)
    for k in range(9):
        s = 0.52 + k * 0.055
        px = lerp(x0, x1, s) + 6 * math.sin(s * 3); py = lerp(y0, y1, s)
        for sd in (-1, 1):
            shape(im, 'ell', (px + sd * 4 - 3, py - 5, px + sd * 4 + 3, py + 5), col, 0.9 * alpha)
    shape(im, 'ell', (x1 - 3, y1 - 6, x1 + 3, y1 + 4), col, 0.9 * alpha)

def cedar(im, x, y, ang, length, color, alpha, sway):
    pts = []; segs = []
    for k in range(21):
        s = k / 20
        px = x + math.cos(ang) * length * s + math.sin(s * 2.4 + sway) * length * 0.05
        py = y + math.sin(ang) * length * s + math.cos(s * 2.0 + sway) * length * 0.04
        pts.append((px, py))
        if k > 1:
            nl = length * 0.2 * (1 - s * 0.6)
            for sd in (-1, 1):
                na = ang + sd * 0.95 + 0.25
                segs.append(((px, py), (px + math.cos(na) * nl, py + math.sin(na) * nl)))
    shape(im, 'line', pts, color, alpha, width=2.2)
    shape(im, 'segs', segs, color, alpha * 0.9, width=1.4)

def bergamot(im, x, y, r, alpha):
    shape(im, 'ell', (x - r, y - r, x + r, y + r), AMBER, 0.28 * alpha)
    shape(im, 'ell', (x - r, y - r, x + r, y + r), AMBER, alpha, width=3)
    shape(im, 'ell', (x - r * .82, y - r * .82, x + r * .82, y + r * .82), (235, 205, 150), 0.8 * alpha, width=1.3)
    segs = [((x + math.cos(i * math.pi / 4) * r * 0.12, y + math.sin(i * math.pi / 4) * r * 0.12),
             (x + math.cos(i * math.pi / 4) * r * 0.82, y + math.sin(i * math.pi / 4) * r * 0.82)) for i in range(8)]
    shape(im, 'segs', segs, (235, 205, 150), 0.8 * alpha, width=1.3)

# ---------- scenes ----------
_rs = np.random.RandomState(3)
VEINS = []
for _i in range(9):
    sx = _rs.rand() * 1800 - 100; sy = 540 + _rs.rand() * 160
    pts = [(sx, sy)]
    for _k in range(4):
        pts.append((pts[-1][0] + 90 + _rs.rand() * 80, pts[-1][1] + (_rs.rand() - 0.4) * 30))
    VEINS.append(pts)

def scene1(t):
    im = bg((237, 227, 210), (223, 208, 186))
    cam = ease(t / 12.8) * 240; dy = math.sin(t * 0.6) * 2.5
    X = lambda x, k: x - cam * k
    wx = X(420, .6); wy = 70 + dy
    shape(im, 'ell', (wx - 70, wy - 40, wx + 270, wy + 380), (255, 248, 235), 0.40, blur=40)
    shape(im, 'rrect', (wx, wy, wx + 200, wy + 330), (255, 252, 244), 1, r=3)
    shape(im, 'rrect', (wx, wy, wx + 200, wy + 330), DBROWN, 1, r=3, width=5)
    shape(im, 'segs', [((wx + 100, wy), (wx + 100, wy + 330)), ((wx, wy + 110), (wx + 200, wy + 110))], DBROWN, 1, width=3)
    shape(im, 'rrect', (wx - 12, wy + 330, wx + 212, wy + 344), BROWN, 1, r=2)
    mx = X(800, .6)
    shape(im, 'ell', (mx - 78, 150 + dy, mx + 78, 306 + dy), (240, 233, 222), 1)
    shape(im, 'ell', (mx - 78, 150 + dy, mx + 78, 306 + dy), BROWN, 1, width=4)
    shape(im, 'line', bez((mx - 50, 200 + dy), (mx - 40, 175 + dy), (mx - 8, 168 + dy), 10), WHITE, 0.8, width=3)
    for i in range(8):
        shape(im, 'poly', [(0, 520 + dy + i * 25), (W, 520 + dy + i * 25), (W, 546 + dy + i * 25), (0, 546 + dy + i * 25)],
              mix((208, 190, 162), (186, 164, 134), i / 7))
    shape(im, 'line', [(0, 520 + dy), (W, 520 + dy)], (180, 160, 132), 1, width=2)
    sx0 = X(1000, .85)
    shape(im, 'poly', [(sx0, 130 + dy), (sx0 + 250, 130 + dy), (sx0 + 250, 522 + dy), (sx0, 522 + dy)], (228, 214, 192))
    shape(im, 'line', [(sx0 + 240, 160 + dy), (sx0 + 170, 160 + dy)], BROWN, 1, width=4)
    shape(im, 'ell', (sx0 + 130, 156 + dy, sx0 + 185, 172 + dy), BROWN, 1)
    shape(im, 'poly', [(sx0, 130 + dy), (sx0 + 250, 130 + dy), (sx0 + 250, 525 + dy), (sx0, 525 + dy)], WHITE, 0.22)
    shape(im, 'poly', [(sx0 + 30, 130 + dy), (sx0 + 70, 130 + dy), (sx0 + 20, 525 + dy), (sx0 - 20, 525 + dy)], WHITE, 0.2)
    shape(im, 'rrect', (sx0, 130 + dy, sx0 + 250, 525 + dy), DBROWN, 1, r=2, width=3.5)
    shape(im, 'line', [(sx0 + 125, 130 + dy), (sx0 + 125, 525 + dy)], DBROWN, 1, width=2.5)
    shape(im, 'line', [(sx0 + 112, 300 + dy), (sx0 + 112, 365 + dy)], DBROWN, 1, width=3)
    bk = .6
    shape(im, 'poly', [(X(440, bk), 90 + dy), (X(620, bk), 90 + dy), (X(1040, 1), 600 + dy), (X(760, 1), 600 + dy)], (255, 250, 238), 0.10, blur=10)
    shape(im, 'poly', [(X(560, 1), 540 + dy), (X(740, 1), 540 + dy), (X(1010, 1), 700), (X(770, 1), 700)], (255, 250, 238), 0.42, blur=7)
    for v in VEINS:
        shape(im, 'line', [(X(a, 1), b) for a, b in v], BROWN, 0.10, width=1.6)
    bx = X(240, 1)
    shape(im, 'ell', (bx - 10, 520, bx + 340, 540), DBROWN, 0.16, blur=6)
    shape(im, 'segs', [((bx + 20, 494 + dy), (bx + 20, 528)), ((bx + 290, 494 + dy), (bx + 290, 528))], DBROWN, 1, width=5)
    shape(im, 'rrect', (bx, 474 + dy, bx + 310, 496 + dy), BROWN, 1, r=4)
    for k, c in enumerate([(250, 246, 238), (244, 238, 226), (250, 246, 238)]):
        shape(im, 'rrect', (bx + 28, 458 + dy - k * 0 - (2 - k) * 0 + k * 0 - 0, bx + 118, 474 + dy), c, 1, r=3) if k == 0 else None
    shape(im, 'rrect', (bx + 28, 440 + dy, bx + 118, 458 + dy), (244, 238, 226), 1, r=3)
    shape(im, 'rrect', (bx + 28, 424 + dy, bx + 118, 442 + dy), (250, 246, 238), 1, r=3)
    shape(im, 'rrect', (bx + 220, 430 + dy, bx + 250, 474 + dy), BEIGE, 1, r=10)
    for a, l in [(-1.9, 70), (-1.4, 84), (-0.95, 66), (-1.65, 96)]:
        shape(im, 'line', bez((bx + 235, 432 + dy), (bx + 235 + math.cos(a) * l * .5, 432 + dy + math.sin(a) * l * .9),
                              (bx + 235 + math.cos(a) * l, 432 + dy + math.sin(a) * l), 10), (118, 100, 72), 0.9, width=2)
        ex = bx + 235 + math.cos(a) * l; ey = 432 + dy + math.sin(a) * l
        shape(im, 'ell', (ex - 6, ey - 4, ex + 6, ey + 4), (130, 112, 82), 0.9)
    # person
    u = ease((t - 1.0) / 9.5); px = lerp(-90, 780, u) - cam * 1.0 + cam * 0
    px = X(lerp(-90, 780, u), 1.0); walking = 0.05 < u < 0.995
    ph = t * 4.2 if walking else 0; sw = math.sin(ph)
    bob = abs(math.cos(ph)) * 3 if walking else 0; fy = 640
    shape(im, 'ell', (px - 55, fy - 8, px + 55, fy + 10), DBROWN, 0.22, blur=5)
    col = (96, 68, 50)
    for sd in (-1, 1):
        shape(im, 'line', [(px + sd * 12, 560 - bob), (px + sd * 12 + sw * sd * 16, fy - 6)], col, 1, width=13)
        shape(im, 'ell', (px + sd * 12 + sw * sd * 16 - 4, fy - 10, px + sd * 12 + sw * sd * 16 + 14, fy + 2), (70, 48, 36), 1)
    shape(im, 'poly', [(px - 32, 392 - bob), (px + 32, 392 - bob), (px + 46, 568 - bob), (px - 46, 568 - bob)], col)
    shape(im, 'ell', (px - 32, 376 - bob, px + 32, 410 - bob), col)
    shape(im, 'poly', [(px - 5, 392 - bob), (px + 5, 392 - bob), (px + 3, 568 - bob), (px - 3, 568 - bob)], (70, 48, 36), 0.5)
    for sd in (-1, 1):
        shape(im, 'line', [(px + sd * 30, 398 - bob), (px + sd * 34 - sd * sw * 10, 500 - bob)], col, 1, width=12)
    shape(im, 'rrect', (px - 6, 360 - bob, px + 6, 384 - bob), (150, 112, 86), 1, r=5)
    shape(im, 'ell', (px - 22, 318 - bob, px + 22, 366 - bob), (150, 112, 86), 1)
    shape(im, 'ell', (px - 24, 312 - bob, px + 20, 348 - bob), DBROWN, 1)
    shape(im, 'ell', (px - 12, 296 - bob, px + 12, 318 - bob), DBROWN, 1)
    particles(im, t, 26, 7, WHITE, 0.7, (X(450, .8), 100, X(1000, .8), 620), 7, -4)
    return im.reduce(S)

def scene2(t):
    im = bg((248, 241, 229), (228, 211, 184))
    fl = lambda ph, a=3.5: math.sin(t * 0.9 + ph) * a
    shape(im, 'ell', (370, 80, 910, 620), (238, 224, 200), 0.9)
    shape(im, 'ell', (310, 20, 970, 680), BROWN, 0.20, width=1.5)
    shape(im, 'ell', (440, 130, 840, 530), AMBER, 0.30 * ease(t / 1.5), blur=40)
    appear = ease((t - 0.3) / 1.2)
    for (x0, x1, y1, c, wd) in [(300, 262, 280, (74, 50, 36), 6), (336, 312, 330, (92, 64, 46), 5), (985, 1018, 270, (74, 50, 36), 6), (950, 975, 320, (92, 64, 46), 5)]:
        yy = lerp(740, y1, appear)
        shape(im, 'line', bez((x0, 740), ((x0 + x1) / 2 + 40, 520), (x1, yy), 28), c, 1, width=wd)
        shape(im, 'line', bez((x0 + 2, 740), ((x0 + x1) / 2 + 42, 520), (x1 + 2, yy), 28), (130, 96, 70), 0.5, width=1.5)
    fl_defs = [(400, 330, 100, 0.3, 0.8, 0.0), (880, 290, 86, 0.0, 1.0, 1.0), (470, 560, 66, 0.5, 1.3, 2.0), (830, 548, 72, 0.2, 1.5, 3.0), (310, 500, 46, 0.1, 1.7, 4.0)]
    for (x, y, r, rot, t0, ph) in fl_defs:
        yy = y + fl(ph)
        shape(im, 'line', bez((x, yy), (x + (640 - x) * 0.15, yy + 150), (640, 730), 20), BROWN, 0.45, width=1.6)
    bp = ease((t - 0.2) / 1.7)
    bottle(im, 640, 610 + fl(0.5, 2.5), 470, (238, 226, 202), BROWN, "VANILLA NOIR", bp, (120, 90, 66))
    for (x, y, r, rot, t0, ph) in fl_defs:
        flower(im, x, y + fl(ph), r, rot + 0.04 * math.sin(t * 0.6 + ph), ease((t - t0 + 0.4) / 1.4))
    particles(im, t, 22, 11, AMBER, 0.6, (330, 150, 960, 640), 3, -9)
    text(im, "VANILLA NOIR", 640, 664, 22, BROWN, tracking=8, alpha=ease((t - 1.3) / 0.9))
    text(im, "Varm vanilje  ·  Amber  ·  Musk", 640, 694, 15, BROWN, tracking=1.5, alpha=0.9 * ease((t - 1.7) / 0.9), style='Italic')
    return im.reduce(S)

def scene3(t):
    im = bg((44, 33, 26), (13, 10, 8))
    fl = lambda ph, a=3.5: math.sin(t * 0.8 + ph) * a
    shape(im, 'ell', (340, 20, 940, 560), AMBER, 0.20 * ease(t / 1.2), blur=60)
    shape(im, 'poly', [(560, 0), (720, 0), (880, 640), (400, 640)], (255, 220, 170), 0.05, blur=12)
    shape(im, 'ell', (330, 70, 950, 650), CREAM, 0.12, width=1.2)
    a1 = ease((t - 0.5) / 1.2); a2 = ease((t - 0.9) / 1.2); a3 = ease((t - 1.3) / 1.2)
    cedar(im, 40, 700, -0.95, 400, (150, 128, 96), a1, t * 0.6)
    cedar(im, 1240, 700, -math.pi + 0.95, 380, (150, 128, 96), a1, t * 0.6 + 2)
    lavender(im, 250, 700, 300, 420 + fl(1) * 1.5, a2); lavender(im, 285, 700, 365, 450 + fl(2) * 1.5, a2)
    lavender(im, 1010, 700, 960, 430, a2); lavender(im, 1050, 700, 1015, 470, a2)
    star_anise(im, 360 + fl(0), 560 + fl(3), 40, 0.2 + t * 0.05, a3)
    star_anise(im, 920 + fl(1), 590 + fl(2), 34, 0.5 - t * 0.04, a3)
    star_anise(im, 890, 280 + fl(4), 26, 0.1 + t * 0.06, a3)
    bergamot(im, 985, 470 + fl(2), 50, a3); bergamot(im, 318, 400 + fl(3), 38, a3)
    bp = ease((t - 0.1) / 1.5)
    bottle(im, 640, 604 + fl(0.5, 2.5), 470, (30, 25, 22), (236, 224, 204), "NOIR WOOD", bp, (176, 146, 112),
           shine=clamp((t - 1.2) / 2.2) * 1.3 - 0.15 if t > 1.2 else -1, hl=20, keep=0.55)
    particles(im, t, 26, 21, (230, 205, 160), 0.7, (330, 100, 960, 640), 4, -10)
    text(im, "NOIR WOOD", 640, 664, 22, CREAM, tracking=8, alpha=ease((t - 1.1) / 0.9))
    text(im, "Bergamott  ·  Lavendel  ·  Krydder  ·  Sandeltre", 640, 694, 15, (214, 196, 168), tracking=1.5, alpha=0.9 * ease((t - 1.5) / 0.9), style='Italic')
    return im.reduce(S)

def scene4(t):
    z = lerp(1.0, 1.42, ease(t / 8.0))
    T = lambda x, y: (640 + (x - 640) * z, 410 + (y - 410) * z)
    def ell(b, **k):
        a = T(b[0], b[1]); c = T(b[2], b[3]); shape(im, 'ell', (a[0], a[1], c[0], c[1]), **k)
    im = bg((240, 230, 212), (212, 194, 166))
    shape(im, 'poly', [T(150, 0), T(430, 0), T(330, 720), T(0, 720)], WHITE, 0.14, blur=10)
    ell((340, 30, 940, 630), color=BROWN, alpha=0.22, width=1.5)
    ell((300, 580, 980, 700), color=DBROWN, alpha=0.20, blur=14)
    a, b = T(330, 520), T(950, 650)
    shape(im, 'rrect', (a[0], a[1], b[0], b[1]), (240, 232, 218), 1)
    ell((330, 620, 950, 680), color=(240, 232, 218))
    ell((330, 480, 950, 560), color=(236, 226, 208))
    ell((338, 484, 942, 556), color=(250, 246, 238))
    shape(im, 'line', [T(331, 535), T(331, 650)], BROWN, 0.10, width=1.5)
    bx1, by = T(540, 522); bx2, _ = T(740, 522)
    shine = clamp((t - 0.5) / 5) * 1.4 - 0.2
    bottle(im, bx1, by, 380 * z, (238, 226, 202), BROWN, "VANILLA NOIR", 1.0, (120, 90, 66), shine=shine if shine > 0 else -1)
    bottle(im, bx2, by, 380 * z, (30, 25, 22), (236, 224, 204), "NOIR WOOD", 1.0, (176, 146, 112), hl=20, shine=shine - 0.12 if shine > 0.12 else -1)
    c1 = T(540, 596); c2 = T(740, 596); ca = ease((t - 2.0) / 1.2)
    text(im, "VANILLA NOIR", c1[0], c1[1], 13 * z, BROWN, tracking=4 * z, alpha=ca)
    text(im, "NOIR WOOD", c2[0], c2[1], 13 * z, BROWN, tracking=4 * z, alpha=ca)
    particles(im, t, 16, 31, WHITE, 0.7, (200, 80, 1080, 560), 3, -6)
    return im.reduce(S)

def scene5(t):
    im = bg((252, 249, 243), (240, 231, 215))
    shape(im, 'ell', (340, -40, 940, 560), WHITE, 0.5, blur=50)
    n = len(BRAND); trk = lerp(30, 20, ease(t / 4.0))
    alphas = [ease((t - 0.4 - i * 0.16) / 0.9) for i in range(n)]
    text(im, BRAND, 640, 330, 92, BLACK, tracking=trk, alphas=alphas)
    wl = 300 * ease((t - 2.2) / 1.4)
    shape(im, 'line', [(640 - wl / 2, 392), (640 + wl / 2, 392)], BROWN, 0.8, width=1.5)
    text(im, "Gjer kvardagen litt meir luksuriøs.", 640, 438, 26, BROWN, tracking=1.2, alpha=ease((t - 3.0) / 1.3), style='Italic')
    return im.reduce(S)

B = [0, 12.8, 16.6, 20.0, 28.0, 38.0]
SC = [scene1, scene2, scene3, scene4, scene5]; XF = 0.6
_yy, _xx = np.mgrid[0:H, 0:W].astype(np.float32)
VIG = (1 - 0.20 * (((_xx - W / 2) / (W / 2)) ** 2 + ((_yy - H / 2) / (H / 2)) ** 2) ** 1.0 / 2)[:, :, None]

def raw(t):
    for i in range(1, 5):
        if abs(t - B[i]) < XF / 2:
            a = SC[i - 1](t - B[i - 1]); b = SC[i](max(0, t - B[i]))
            return Image.blend(a, b, ease((t - B[i]) / XF + 0.5))
    idx = max(i for i in range(5) if t >= B[i])
    return SC[idx](t - B[idx])

def frame(n):
    t = n / FPS
    img = raw(t)
    arr = np.asarray(img, np.float32) * VIG
    arr += np.random.default_rng(n).standard_normal((H, W, 1), dtype=np.float32) * 1.5
    if t < 0.8:
        w = ease(t / 0.8); arr = arr * w + np.array(CREAM, np.float32) * (1 - w)
    return np.clip(arr, 0, 255).astype(np.uint8)

if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'still':
        ts = [float(x) for x in sys.argv[3:]]
        ims = [Image.fromarray(frame(int(t * FPS))).resize((640, 360)) for t in ts]
        cols = 2; rows = (len(ims) + 1) // 2
        sheet = Image.new('RGB', (640 * cols, 360 * rows), (255, 255, 255))
        for i, im_ in enumerate(ims): sheet.paste(im_, ((i % cols) * 640, (i // cols) * 360))
        sheet.save(sys.argv[2])
    elif mode == 'render':
        a, b, out = int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
        p = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '%dx%d' % (W, H),
                              '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-preset', 'fast', '-crf', '17', '-pix_fmt', 'yuv420p', out],
                             stdin=subprocess.PIPE)
        t0 = time.time()
        for n in range(a, b):
            p.stdin.write(frame(n).tobytes())
        p.stdin.close(); p.wait(); print('done', b - a, 'frames', round(time.time() - t0, 1), 's')
