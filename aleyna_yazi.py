"""
aleyna_yazi.py  -  "Aleyna Seni Seviyorum" yazisi, buketle ayni ASCII karakter diliyle

Dongu:
  1. Parcaciklar sarmal cizerek gelir ve harflere toplanir (soldan saga)
  2. Yazi kabartmali (3D) isikla parlar, renkler gul kurusu / pembe / mor arasinda yavasca kayar
  3. Harfler cicek gibi parcalanip yukari suzulerek kaybolur, sonra bastan

Kurulum:   pip install pygame numpy
Calistir:  python aleyna_yazi.py
Font:      ayni klasorde Cinzel-Black.ttf varsa onu kullanir (Google Fonts), yoksa sistemdeki kalin serif yazi tipi

Tuslar:  SPACE durdur / devam   R bastan   S ekran goruntusu   ESC cikis
"""

import math
import os
import sys

import numpy as np
import pygame

WIDTH, HEIGHT = 1100, 620
FONT_SIZE = 8
FPS = 30
CHARS = " .:-=+*xoX#%&@"
CELL_FILL = 0.18
LINES = ["Aleyna", "Seni Seviyorum"]
# siyah zeminde cicekle uyumlu karisik palet: gul kurusu, pembe lilyum, mor lilyum
COLS = np.array([[214, 92, 132], [238, 160, 192], [168, 118, 222]], dtype=np.float32)
T_IN, T_HOLD, T_OUT, PERIOD = 0.0, 3.6, 3.6, 9.0   # toplanma, bekleme, dagilma basi, dongu
SEED = 7


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def find_font(size):
    here = os.path.dirname(os.path.abspath(__file__))
    for name in ("Cinzel-Black.ttf", "Cinzel-Bold.ttf", "Cinzel.ttf"):
        p = os.path.join(here, name)
        if os.path.exists(p):
            return pygame.font.Font(p, size)
    path = pygame.font.match_font("cinzel,trajanpro,georgia,timesnewroman,dejavuserif,liberationserif", bold=True)
    f = pygame.font.Font(path, size)
    f.set_bold(path is None)
    return f


def build(cols, rows, cw, ch):
    """Yaziyi izgaraya isler: her dolu hucre bir parcacik (hedef konum, parlaklik, renk sirasi)."""
    S = 4
    surf = pygame.Surface((cols * S, rows * S))
    surf.fill((0, 0, 0))
    W, H = cols * cw, rows * ch
    plan = [(LINES[0], 0.30, 0.30), (LINES[1], 0.20, 0.70)]   # (metin, yazi boyu / ekran yuksekligi, merkez)
    for li, (txt, fh, yc) in enumerate(plan):
        f = find_font(int(H * fh * S / ch))
        img = f.render(txt, True, (255, 255, 255))
        w = int(img.get_width() * (ch / cw))   # hucreler dikdortgen: yatayda genislet
        if w > cols * S * 0.92:
            k = cols * S * 0.92 / w
            img = pygame.transform.smoothscale(img, (int(img.get_width() * k), int(img.get_height() * k)))
            w = int(img.get_width() * (ch / cw))
        img = pygame.transform.smoothscale(img, (w, img.get_height()))
        surf.blit(img, ((cols * S - w) // 2, int(rows * S * yc - img.get_height() / 2)))
    a = pygame.surfarray.array3d(surf)[:, :, 0].T.astype(np.float32) / 255.0
    cov = a.reshape(rows, S, cols, S).mean(axis=(1, 3))
    # kabartma isigi: bulanik kapsama alanindan egim -> sol ustten isik
    h = cov.copy()
    for _ in range(2):
        h = (h + np.roll(h, 1, 0) + np.roll(h, -1, 0) + np.roll(h, 1, 1) + np.roll(h, -1, 1)) / 5
    gy, gx = np.gradient(h)
    lit = np.clip(0.55 + 2.2 * (gx * 0.55 + gy * 0.75), 0, 1.2)
    g = np.clip((0.2 + 0.75 * lit) * (0.55 + 0.45 * np.clip(h * 1.4, 0, 1)), 0, 1)
    ys, xs = np.nonzero(cov >= 0.16)
    line = (ys > rows * 0.5).astype(np.int32)
    u = np.zeros(len(xs), np.float32)
    for li in (0, 1):
        m = line == li
        if m.any():
            u[m] = (xs[m] - xs[m].min()) / max(1, xs[m].max() - xs[m].min())
    rng = np.random.default_rng(SEED)
    return dict(x=xs.astype(np.float32), y=ys.astype(np.float32), g=g[ys, xs], cov=cov[ys, xs], u=u, line=line,
                r=rng.random(len(xs)).astype(np.float32), a=rng.random(len(xs)).astype(np.float32) * 2 * np.pi,
                v=rng.random(len(xs)).astype(np.float32) * 2 - 1)


def frame(P, T, cols, rows, asp):
    """T anindaki parcaciklari hucrelere yerlestirir: karakter indeksi + renk."""
    ci = np.zeros(cols * rows, np.int32)
    col = np.zeros((cols * rows, 3), np.float32)
    u, r, li = P["u"], P["r"], P["line"]
    p = smooth((T - T_IN - 0.15 - 0.55 * li - 0.75 * u - 0.45 * r) / 1.5)
    s = np.clip((T - T_OUT - 0.5 * li - 1.0 * u - 0.7 * r) / 2.4, 0, 1)
    q = 1 - p
    ang = P["a"] + 3.2 * q
    rad = rows * 0.45 * (0.35 + 0.65 * r) * q * q
    se = s * s
    sw = np.sin(T * 2.1 + r * 17) * 2.2 * se
    x = P["x"] + (np.cos(ang) * rad + P["v"] * 9 * se + sw) * asp
    y = P["y"] + np.sin(ang) * rad * 0.8 - (7 + 14 * r) * se * (1 + 0.6 * se)
    h = (u * 1.35 + li * 0.4 + T * 0.12 + 0.08 * np.sin(T * 0.8 + P["y"] * 0.2)) % 1 * 3
    k3 = h.astype(np.int32)
    f = (h - k3)[:, None]
    c = COLS[k3 % 3] * (1 - f) + COLS[(k3 + 1) % 3] * f
    gv = P["g"]
    hi = (np.clip(gv - 0.72, 0, 1) / 0.28)[:, None]
    c = c * (0.35 + 0.85 * gv)[:, None] * (1 - hi) + np.array([252, 228, 214], np.float32) * hi
    fly = np.maximum(q, s)
    c = c + (np.array([255, 215, 225], np.float32) - c) * (0.35 * fly)[:, None]
    tw = np.where(fly > 0.02, 0.75 + 0.25 * np.sin(T * 9 + r * 40), 1.0)
    nch = len(CHARS) - 1
    kfull = np.maximum(2, np.round((0.25 + 0.75 * gv) * nch * (0.45 + 0.55 * np.minimum(1, P["cov"] * 1.3))))
    kk = np.maximum(1, np.round(kfull * (1 - fly) + (2 + 4 * r) * fly)).astype(np.int32)
    a = np.minimum(1, p * 1.6) * (1 - s) ** 1.3 * tw * (1 + 0.3 * fly)
    X, Y = np.round(x).astype(np.int32), np.round(y).astype(np.int32)
    ok = (p > 0) & (s < 1) & (a > 0.04) & (X >= 0) & (X < cols) & (Y >= 0) & (Y < rows)
    idx = (Y * cols + X)[ok]
    order = np.argsort(kk[ok])          # yuksek karakter ustte kalsin
    idx, kk2, cc = idx[order], kk[ok][order], np.minimum(255, c[ok][order] * a[ok][order][:, None])
    ci[idx] = kk2
    col[idx] = cc
    return ci, col


def main():
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("Aleyna Seni Seviyorum")
    mono = pygame.font.SysFont("consolas,dejavusansmono,menlo,couriernew,monospace", FONT_SIZE, bold=True)
    cw, ch = mono.size("@")[0], FONT_SIZE + 1
    cols, rows = WIDTH // cw, HEIGHT // ch
    glyphs = [mono.render(c, True, (255, 255, 255)) for c in CHARS]
    P = build(cols, rows, cw, ch)
    clock = pygame.time.Clock()
    T, paused, shot = 0.0, False, 0
    while True:
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                pygame.quit()
                sys.exit()
            if e.type == pygame.KEYDOWN:
                if e.key == pygame.K_SPACE:
                    paused = not paused
                elif e.key == pygame.K_r:
                    T = 0.0
                elif e.key == pygame.K_s:
                    pygame.image.save(screen, f"aleyna_{shot:04d}.png")
                    shot += 1
        dt = clock.tick(FPS) / 1000.0
        if not paused:
            T = (T + dt) % PERIOD
        ci, col = frame(P, T, cols, rows, ch / cw)
        screen.fill((4, 3, 4))
        for c in np.nonzero(ci)[0]:
            k = ci[c]
            r, g, b = col[c]
            y, x = divmod(int(c), cols)
            # hucre dolgusu + karakter (buketteki gibi)
            screen.fill((int(r * CELL_FILL), int(g * CELL_FILL), int(b * CELL_FILL)), (x * cw, y * ch, cw, ch))
            gl = glyphs[k].copy()
            gl.fill((int(r), int(g), int(b)), special_flags=pygame.BLEND_RGB_MULT)
            screen.blit(gl, (x * cw, y * ch), special_flags=pygame.BLEND_RGB_MAX)
        pygame.display.flip()


if __name__ == "__main__":
    main()
