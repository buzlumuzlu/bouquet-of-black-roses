"""
siyah_gul_buketi.py  -  ASCII karakterlerle 3D siyah gul + lilyum buketi (izometrik)

Dongu (GIF gibi kesintisiz):
  0. Yari saydam ambalaj kagidi alttan yukari belirir
  1. Kor gibi parlayan parcaciklar suzulerek gelir ve tomurcuklara donusur
  2. Guller tek tek, golgeleriyle birlikte acar
  3. Acik buket doner
  4. Buket parcaciklara ayrilip suzulerek kaybolur
  5. Son parcaciklar sonerken yeni tomurcuklar toplanmaya baslar -> 1

Kurulum:   pip install pygame numpy
Calistir:  python siyah_gul_buketi.py

Tuslar:
  SPACE  durdur / devam
  R      animasyonu bastan baslat
  S      ekran goruntusu kaydet (buket_XXXX.png)
  ESC    cikis
"""

import math
import sys

import numpy as np
import pygame

# ----------------------------------------------------------------- ayarlar
WIDTH, HEIGHT = 900, 900          # pencere boyutu
FONT_SIZE = 7                     # karakter boyutu (kucuk = daha detayli)
FPS = 30
CHARS = " .:-=+*xoX#%&@"          # karanliktan aydinliga
CELL_FILL = 0.18                  # hucre arka plan dolgusu (0 = sadece karakter)
EXPOSURE = 1.75                   # genel parlaklik
RING1 = 6                         # ortadaki cicegin cevresindeki halka
RING2 = 11                        # dis halka (toplam cicek = 1 + RING1 + RING2)
ROSE_SIZE = 0.58                  # gul boyutu
LILY_SIZE = 0.62                  # lilyum boyutu
# hangi konumlar lilyum olsun: (halka, sira) -> "siyah" / "pembe"
LILIES = {(1, 1): "pembe", (1, 4): "siyah", (2, 0): "siyah", (2, 4): "pembe", (2, 7): "siyah"}
PAPER_ALPHA = 0.28                # ambalaj kagidinin saydamligi (onundeki ciceklerde)
ZOOM = 0.27                       # kamera yakinligi
PITCH = 0.62                      # izometrik bakis acisi (radyan, ~35 derece)
SHADOW = 0.55                     # golge koyulugu (0 = golge yok)
SEED = 11

# zaman cizelgesi (saniye) - bir dongu
PERIOD = 15.0         # dongu uzunlugu; kamera bu surede tam bir tur doner
FIRST_BUD = 2.4       # ilk (orta) tomurcugun olusma ani
SPREAD = 2.4          # ortadaki gulden kenardakine gecikme
T_HOLD_END = 11.5     # buketin parcalanmaya basladigi an
LIFE_IN = 1.6         # parcacigin tomurcuga ucus suresi
LIFE_OUT = 2.2        # parcacigin sonme suresi

# siyah gul paleti: koyu siyah, hafif bordo-mor parlama, gumusumsu isik
PAL_BLACK = np.array([
    [0.00, 4, 2, 4],
    [0.25, 26, 16, 21],
    [0.45, 55, 34, 44],
    [0.65, 95, 64, 78],
    [0.82, 132, 104, 116],
    [1.00, 196, 186, 192],
], dtype=np.float32)
# siyah lilyum: hafif morumsu siyah
PAL_LILY_BLACK = np.array([
    [0.00, 4, 2, 5],
    [0.25, 22, 12, 27],
    [0.45, 46, 26, 56],
    [0.65, 80, 52, 94],
    [0.82, 126, 100, 140],
    [1.00, 186, 176, 198],
], dtype=np.float32)
# pembe lilyum: karanlik temaya uygun, soluk/tozlu pembe
PAL_LILY_PINK = np.array([
    [0.00, 6, 2, 4],
    [0.25, 42, 16, 27],
    [0.45, 88, 38, 58],
    [0.65, 142, 72, 98],
    [0.82, 190, 120, 146],
    [1.00, 232, 196, 210],
], dtype=np.float32)
# ambalaj kagidi: yari saydam, beyazimsi
PAL_PAPER = np.array([
    [0.00, 6, 6, 7],
    [0.30, 40, 38, 43],
    [0.55, 92, 89, 96],
    [0.80, 160, 156, 165],
    [1.00, 222, 218, 226],
], dtype=np.float32)
# saplar: cok koyu yesil-siyah
PAL_STEM = np.array([
    [0.00, 2, 4, 3],
    [0.40, 14, 24, 18],
    [0.70, 34, 52, 40],
    [1.00, 100, 122, 106],
], dtype=np.float32)
# parcaciklar: kor gibi koyu kirmizi
PAL_EMBER = np.array([
    [0.00, 8, 1, 3],
    [0.25, 60, 4, 12],
    [0.45, 125, 8, 24],
    [0.65, 185, 20, 38],
    [0.82, 235, 70, 85],
    [1.00, 255, 205, 210],
], dtype=np.float32)


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def organic(x):
    """Acilma egrisi: yavas baslar, ortada hizlanir, uzun ve yumusak biter."""
    s = smooth(x)
    return 1 - (1 - s) ** 2.2


# ----------------------------------------------------------------- tek gul geometrisi
class Rose:
    """Spiral yaprakli parametrik gul yuzeyi (yerel z ekseni = gulun yonu)."""

    def __init__(self, nx=16, nt=720):
        x = np.linspace(0.0, 1.0, nx, dtype=np.float32)
        t = np.linspace(0.0, 1.0, nt, dtype=np.float32) * 20 * np.pi + 4 * np.pi
        self.X, self.T = np.meshgrid(x, t, indexing="xy")
        T = self.T
        m = np.mod(3.6 * T, 2 * np.pi) / np.pi
        self.wave = np.sin(15 * T) / 150
        self.shape = 1 - (1 - m) ** 4 / 2
        self.edge = np.abs(1 - m) ** 4
        self.inner = (T - T.min()) / (T.max() - T.min())      # 0 dis .. 1 ic
        self.base_open = np.exp(-T / (8 * np.pi))
        self.pid = np.floor(3.6 * T / (2 * np.pi)).astype(np.int32).reshape(-1)
        self.tone = (0.88 + 0.24 * ((self.pid.reshape(T.shape) * 0.618) % 1.0)).astype(np.float32)

    def build(self, bloom):
        X, T = self.X, self.T
        b = float(np.clip(bloom, 0, 1))
        lag = smooth(b * 1.35 - 0.35 * self.inner)            # dis yapraklar once acar
        p = (np.pi / 2) * self.base_open * (0.20 + 0.70 * lag)
        u = self.shape + self.wave * (0.3 + 0.7 * b)
        y = (1.6 + 0.4 * b) * (X * X - X) ** 2 * np.sin(p)
        r = u * (X * np.sin(p) + y * np.cos(p))
        P = np.stack([r * np.cos(T), r * np.sin(T),
                      u * (X * np.cos(p) - y * np.sin(p))], axis=-1)
        N = np.cross(np.gradient(P, axis=1), np.gradient(P, axis=0))
        N /= np.linalg.norm(N, axis=-1, keepdims=True) + 1e-9
        # ic kisimlar ve yaprak diplerinde ortam kararmasi
        ao = (0.30 + 0.70 * X ** 0.8) * (1.0 - 0.70 * self.inner ** 1.2)
        ao = ao * (1.0 - 0.75 * self.edge * (X < 0.97))
        ao = ao * np.where(X > 0.94, 1.15, 1.0) * self.tone
        return (P.reshape(-1, 3).astype(np.float32), N.reshape(-1, 3).astype(np.float32),
                ao.reshape(-1).astype(np.float32))


class Lily:
    """Alti tac yaprakli zambak/lilyum: dis yapraklar once acar, uclari geriye kivrilir.
    Ortada 6 ercik (uclarinda bas) ve bir disicik var."""

    def __init__(self, ns=64, nw=14, seed=3):
        rng = np.random.default_rng(seed)
        self.s = np.linspace(0, 1, ns, dtype=np.float32)
        self.w = np.linspace(-1, 1, nw, dtype=np.float32)
        self.S, self.W = np.meshgrid(self.s, self.w, indexing="ij")
        self.spots = ((rng.random(self.S.shape) < 0.07) & (self.S > 0.12) & (self.S < 0.55)
                      & (np.abs(self.W) < 0.7)).astype(np.float32)

    def build(self, bloom):
        b = float(np.clip(bloom, 0, 1))
        S, W, s = self.S, self.W, self.s
        ds = s[1] - s[0]
        Ps, Ns, aos = [], [], []
        for k in range(6):
            outer = k % 2 == 0
            phi = k * np.pi / 3
            bk = smooth(b * 1.25 - (0.0 if outer else 0.25))
            th0 = 0.10 + 0.45 * bk
            curl = 0.15 + (1.60 if outer else 1.45) * bk
            th = th0 + curl * s ** 2
            L = 1.0 if outer else 0.95
            r = 0.035 + np.concatenate([[0], np.cumsum(np.sin(th[:-1]) * ds * L)])
            z = np.concatenate([[0], np.cumsum(np.cos(th[:-1]) * ds * L)])
            wmax = 0.30 if outer else 0.25
            width = wmax * 2.6 * S ** 0.55 * (1 - S) ** 0.9
            ri, zi = r[:, None] + 0 * W, z[:, None] + 0 * W
            span = np.minimum(width / (ri + 0.02), np.pi / 3 * 1.05)
            ang = phi + W * span
            # orta damar boyunca hafif V katlanma, kenarlar dalgali
            fold = 0.10 * width * np.abs(W) * (0.3 + 0.7 * bk)
            ruff = 0.012 * np.sin(W * 7 + S * 18) * S * bk
            rr = ri + (-fold * np.cos(th)[:, None]) + ruff
            zz = zi + fold * np.sin(th)[:, None] + ruff
            P = np.stack([rr * np.cos(ang), rr * np.sin(ang), zz], -1)
            N = np.cross(np.gradient(P, axis=0), np.gradient(P, axis=1))
            N /= np.linalg.norm(N, axis=-1, keepdims=True) + 1e-9
            ao = (0.30 + 0.70 * S ** 0.6) * (1 - 0.25 * np.abs(W) ** 4)
            ao = ao * (1 - 0.55 * self.spots) * (1.0 if outer else 0.92)
            Ps.append(P.reshape(-1, 3)); Ns.append(N.reshape(-1, 3)); aos.append(ao.reshape(-1))
        # ercikler (6) ve disicik
        t = np.linspace(0, 1, 40, dtype=np.float32)
        for k in range(7):
            if k < 6:
                phi = k * np.pi / 3 + np.pi / 6
                el = 0.10 + 0.32 * smooth(b * 1.3 - 0.3)
                L = 0.72
            else:
                phi, el, L = 0.0, 0.0, 0.66
            d = np.array([np.sin(el) * np.cos(phi), np.sin(el) * np.sin(phi), np.cos(el)])
            line = (t[:, None] * L) * d[None, :] + np.array([0, 0, 0.02])
            tip = line[-1]
            g = np.linspace(-1, 1, 5)
            blob = tip + 0.03 * np.stack(np.meshgrid(g, g, [0.0], indexing="ij"), -1).reshape(-1, 3)
            pts = np.concatenate([line, blob]).astype(np.float32)
            Ps.append(pts); Ns.append(np.tile(np.array([[0.3, 0.3, 0.9]], np.float32), (len(pts), 1)))
            aos.append(np.concatenate([np.full(len(line), 0.55), np.full(len(blob), 1.1)]).astype(np.float32))
        return np.concatenate(Ps), np.concatenate(Ns), np.concatenate(aos).astype(np.float32)


def build_wrap():
    """Ambalaj kagidi (iki kat, kirisik ve dalgali kenarli), kurdele ve saplar.
    Doner: P, N, ao, malzeme, yukseklik (0 alt .. 1 ust)."""
    parts = []
    nth, nv = 300, 56
    th = np.linspace(0, 2 * np.pi, nth, endpoint=False, dtype=np.float32)
    v = np.linspace(0, 1, nv, dtype=np.float32)
    V, TH = np.meshgrid(v, th, indexing="ij")
    for layer, (off, rs, lift) in enumerate(((0.0, 1.0, 0.0), (0.33, 0.93, 0.10))):
        T = TH + off
        r = (0.16 + 1.25 * V ** 1.5) * rs
        r = r * (1 + 0.10 * V * np.sin(9 * T + 0.3) + 0.035 * V * np.sin(23 * T + 1.1))
        z = -1.55 + 1.40 * V + lift * V ** 3
        z = z + (0.13 * np.sin(5 * T + layer) + 0.05 * np.sin(13 * T)) * V ** 5   # dalgali ust kenar
        P = np.stack([r * np.cos(T), r * np.sin(T), z], -1)
        N = np.cross(np.gradient(P, axis=0), np.gradient(P, axis=1))
        N /= np.linalg.norm(N, axis=-1, keepdims=True) + 1e-9
        ao = (0.55 + 0.45 * V) * (1 + 0.25 * (V > 0.96))
        parts.append((P.reshape(-1, 3), N.reshape(-1, 3), ao.reshape(-1), 3, V.reshape(-1)))
    # kurdele: boyunda siyah saten bant
    vb = np.linspace(-1, 1, 8, dtype=np.float32)
    VB, TB = np.meshgrid(vb, th, indexing="ij")
    zb = -1.22 + 0.07 * VB
    rb = 0.16 + 1.25 * ((zb + 1.55) / 1.40) ** 1.5 + 0.025
    P = np.stack([rb * np.cos(TB), rb * np.sin(TB), zb], -1).reshape(-1, 3)
    N = np.stack([np.cos(TB), np.sin(TB), 0 * TB], -1).reshape(-1, 3)
    parts.append((P, N, np.full(len(P), 0.9), 0, np.full(len(P), 0.2)))
    # saplar
    rng = np.random.default_rng(5)
    a = np.linspace(0, 2 * np.pi, 8, endpoint=False)
    zz = np.linspace(-2.15, -1.45, 30)
    A, Z = np.meshgrid(a, zz, indexing="ij")
    for k in range(9):
        x0, y0 = rng.normal(0, 0.05, 2)
        dx, dy = rng.normal(0, 0.12, 2)
        cx, cy = x0 + dx * (Z + 1.45), y0 + dy * (Z + 1.45)
        P = np.stack([cx + 0.024 * np.cos(A), cy + 0.024 * np.sin(A), Z], -1).reshape(-1, 3)
        N = np.stack([np.cos(A), np.sin(A), 0 * A], -1).reshape(-1, 3)
        parts.append((P, N, np.full(len(P), 0.8), 4, np.zeros(len(P))))
    P = np.concatenate([p[0] for p in parts]).astype(np.float32)
    N = np.concatenate([p[1] for p in parts]).astype(np.float32)
    ao = np.concatenate([p[2] for p in parts]).astype(np.float32)
    mat = np.concatenate([np.full(len(p[0]), p[3], np.int8) for p in parts])
    hgt = np.concatenate([p[4] for p in parts]).astype(np.float32)
    return P, N, ao, mat, hgt


def frame_from_z(n, spin):
    """Yerel z eksenini n yonune ceviren 3x3 donusum (spin: kendi ekseninde donme)."""
    n = n / np.linalg.norm(n)
    e1 = np.cross(n, np.array([0.0, 1.0, 0.0]))
    if np.linalg.norm(e1) < 1e-3:
        e1 = np.cross(n, np.array([1.0, 0.0, 0.0]))
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    c, s = math.cos(spin), math.sin(spin)
    e1, e2 = c * e1 + s * e2, -s * e1 + c * e2
    return np.stack([e1, e2, n], axis=1).astype(np.float32)


def particle_drift(P, a, vel):
    """Parcacik hareketi: a saniye sonra (disari + yukari + savrulma + girdap)."""
    aa = a[:, None]
    radial = P * np.array([1, 1, 0], np.float32)
    Q = P + vel * 0.12 * aa + radial * 0.30 * aa + np.array([0, 0, 0.22], np.float32) * aa ** 1.3
    ang = 0.55 * a
    c, s = np.cos(ang), np.sin(ang)
    x, y = Q[:, 0].copy(), Q[:, 1].copy()
    Q[:, 0], Q[:, 1] = c * x - s * y, s * x + c * y
    return Q


# ----------------------------------------------------------------- buket
class Bouquet:
    LEVELS = 48   # acilma seviyesi onbellegi

    # malzeme kodlari
    ROSE, LILY_BLACK, LILY_PINK, PAPER, STEM = 0, 1, 2, 3, 4

    def __init__(self, seed=SEED):
        rng = np.random.default_rng(seed)
        kinds = {"rose": Rose(), "lily": Lily()}
        self.levels = {k: [f.build(i / (self.LEVELS - 1)) for i in range(self.LEVELS)]
                       for k, f in kinds.items()}

        # kubbe yerlesimi: ortada bir cicek, cevresinde iki halka
        layout = [(0, 0, 0.0, 0.0)]
        layout += [(1, j, math.radians(34), j * 2 * math.pi / RING1) for j in range(RING1)]
        layout += [(2, j, math.radians(62), (j + 0.5) * 2 * math.pi / RING2) for j in range(RING2)]
        self.flowers = []
        for ring, j, polar, az in layout:
            kind = "lily" if (ring, j) in LILIES else "rose"
            polar += rng.normal(0, 0.03)
            az += rng.normal(0, 0.06)
            n = np.array([math.sin(polar) * math.cos(az),
                          math.sin(polar) * math.sin(az), math.cos(polar)])
            lily = kind == "lily"
            self.flowers.append(dict(
                kind=kind,
                mat=(self.LILY_PINK if LILIES.get((ring, j)) == "pembe" else self.LILY_BLACK)
                if lily else self.ROSE,
                n=n,
                spin=rng.uniform(0, 2 * math.pi),
                # lilyumlar biraz disari/yukari cikar ki guller arasinda gorunsun
                C=(n * (1.03 if lily else 0.95) - np.array([0, 0, 0.70])).astype(np.float32),
                S=(LILY_SIZE if lily else ROSE_SIZE) * rng.uniform(0.92, 1.06) * (1 - 0.15 * polar),
                delay=FIRST_BUD + SPREAD * polar / math.radians(62) + rng.uniform(0, 0.3)
                + (0.4 if lily else 0.0),
                dur=rng.uniform(3.8, 4.6),
                npts=len(self.levels[kind][0][0]),
            ))

        # ambalaj kagidi, kurdele, saplar (sabit geometri)
        self.wrap_P, self.wrap_N, self.wrap_ao, wrap_mat, wrap_h = build_wrap()

        nfl = sum(f["npts"] for f in self.flowers)
        self.mat = np.concatenate([np.full(f["npts"], f["mat"], np.int8) for f in self.flowers]
                                  + [wrap_mat])
        total = len(self.mat)
        self.rand = rng.random(total).astype(np.float32)
        self.vel = rng.normal(0, 1, (total, 3)).astype(np.float32)
        self.is_particle = rng.random(total) < 0.045
        # her noktanin belirme ani: kagit alttan yukari cicekler acarken sarar
        arrive_fl = np.concatenate([np.full(f["npts"], f["delay"], np.float32) for f in self.flowers])
        arrive_fl = arrive_fl - 0.6 * self.rand[:nfl]
        arrive_wr = LIFE_IN + 0.1 + 3.0 * wrap_h + 0.3 * self.rand[nfl:]
        self.arrive = np.concatenate([arrive_fl, arrive_wr]).astype(np.float32)

        # dagilma icin tam acmis geometri
        self.full_P, self.full_N, self.full_ao = self._assemble([1.0] * len(self.flowers))
        sweep = np.array([0.55, 0.45, 0.70], dtype=np.float32)
        sv = self.full_P @ (sweep / np.linalg.norm(sweep))
        sv = (sv - sv.min()) / (sv.max() - sv.min() + 1e-6)
        self.release = (1 - sv) * 2.0 + self.rand * 0.5
        self.dissolve_len = float(self.release.max() + LIFE_OUT)

    def _assemble(self, blooms):
        Ps, Ns, aos = [], [], []
        for f, b in zip(self.flowers, blooms):
            b = float(np.clip(b, 0, 1))
            P, N, ao = self.levels[f["kind"]][int(round(b * (self.LEVELS - 1)))]
            # tomurcuk dik durur, acildikca cicek basi kubbeye dogru egilir
            R = frame_from_z(f["n"] + np.array([0, 0, 1.2 - 0.6 * b]), f["spin"])
            size = f["S"] * (0.55 + 0.45 * smooth(b * 1.2))
            Ps.append((P * size) @ R.T + f["C"])
            Ns.append(N @ R.T)
            aos.append(ao)
        P = np.concatenate(Ps)
        # kubbenin alt kisimlari (cicekler arasi derinlik) daha karanlik
        height = smooth((P[:, 2] + 0.80) / 1.5)
        ao = np.concatenate(aos) * (0.45 + 0.55 * height)
        return (np.concatenate([P, self.wrap_P]), np.concatenate(Ns + [self.wrap_N]),
                np.concatenate([ao, self.wrap_ao]).astype(np.float32))

    def bloom_state(self, t):
        blooms = [organic((t - f["delay"]) / f["dur"]) for f in self.flowers]
        P, N, ao = self._assemble(blooms)
        # yerine ucan parcaciklar (dagilmanin tersi)
        a = self.arrive - t
        incoming = self.is_particle & (a > 0)
        surf_alpha = np.clip(-a / 0.35, 0, 1)
        part_alpha = np.clip(1 - a / LIFE_IN, 0, 1) ** 1.2
        alpha = np.where(incoming, part_alpha, surf_alpha).astype(np.float32)
        if incoming.any():
            P = P.copy()
            P[incoming] = particle_drift(P[incoming], a[incoming], self.vel[incoming])
        glow = np.where(incoming, 1.6 + 1.2 * np.exp(-np.abs(a) * 1.5), 1.0)
        return P, N, (ao * glow).astype(np.float32), alpha, incoming, self.mat

    def dissolve_state(self, td):
        a = td - self.release
        free = a > 0
        outgoing = free & self.is_particle
        P = self.full_P.copy()
        if outgoing.any():
            P[outgoing] = particle_drift(P[outgoing], a[outgoing], self.vel[outgoing])
        fade_surface = np.clip(1 - a / 0.35, 0, 1)
        fade_particle = np.clip(1 - a / LIFE_OUT, 0, 1) ** 1.2
        alpha = np.where(free, np.where(self.is_particle, fade_particle, fade_surface), 1.0)
        glow = np.where(outgoing, 1.6 + 1.2 * np.exp(-a * 1.5), 1.0)
        return (P, self.full_N, (self.full_ao * glow).astype(np.float32),
                alpha.astype(np.float32), outgoing, self.mat)


# ----------------------------------------------------------------- ASCII renderer
class AsciiRenderer:
    def __init__(self, width, height, font_size):
        self.font = pygame.font.SysFont("consolas,dejavusansmono,couriernew,monospace",
                                        font_size, bold=True)
        cw, ch = self.font.size("@")
        self.cw, self.ch = cw, ch
        self.cols, self.rows = width // cw, height // ch
        self.width, self.height = self.cols * cw, self.rows * ch
        glyphs = []
        for c in CHARS:
            s = pygame.Surface((cw, ch))
            s.fill((0, 0, 0))
            s.blit(self.font.render(c, True, (255, 255, 255)), (0, 0))
            glyphs.append(pygame.surfarray.array3d(s)[:, :, 0].astype(np.float32) / 255)
        g = np.stack(glyphs)
        g8 = (1 - CELL_FILL) * g + CELL_FILL
        g8[0] = 0
        self.glyphs8 = (g8 * 255).astype(np.uint16)
        # cok hafif arka plan isigi: siyah guller siyah zeminde kaybolmasin
        xx, yy = np.meshgrid(np.linspace(-1, 1, self.width), np.linspace(-1, 1, self.height),
                             indexing="ij")
        v = np.clip(1 - (xx ** 2 + (yy + 0.1) ** 2) / 1.3, 0, 1) ** 2
        self.bg = (v[..., None] * np.array([11, 8, 10])).astype(np.uint8)

    @staticmethod
    def _nearest(keys_cell, depth):
        """Her hucre icin en yakin (en kucuk derinlik) noktanin indeksi."""
        qd = np.clip((depth + 4.0) * 12000, 0, (1 << 20) - 1).astype(np.int64)
        order = np.argsort((keys_cell.astype(np.int64) << 20) | qd)
        ks = keys_cell[order]
        head = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1]])
        return ks[head], order[head]

    def _shadow(self, P, light, caster):
        """Isik yonunden derinlik haritasi -> her nokta icin golge (0..1)."""
        G, ext = 170, 1.9
        e1 = np.cross(light, [0.0, 0.0, 1.0])
        if np.linalg.norm(e1) < 1e-3:
            e1 = np.array([1.0, 0.0, 0.0])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(light, e1)
        u = ((P @ e1 + ext) / (2 * ext) * G).astype(np.int32).clip(0, G - 1)
        v = ((P @ e2 + ext) / (2 * ext) * G).astype(np.int32).clip(0, G - 1)
        d = -(P @ light)                                       # isiga uzaklik
        cell = u * G + v
        ci = np.flatnonzero(caster)[::2]
        cells, sel = self._nearest(cell[ci], d[ci])
        zmin = np.full(G * G, np.inf, np.float32)
        zmin[cells] = d[ci][sel]
        # kenarlari yumusatmak icin komsu en kucukle ortala
        zm = zmin.reshape(G, G)
        zs = zm.copy()
        for a_, b_ in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            zs = np.minimum(zs, np.roll(np.roll(zm, a_, 0), b_, 1))
        zsoft = np.where(np.isfinite(zm), 0.5 * (zm + zs), zs)
        occ = d - zsoft.reshape(-1)[cell]
        return np.clip((occ - 0.05) / 0.10, 0, 1)

    def _layer(self, cell, depth, values):
        """Bir katman icin z-buffer: (zbuf, mask, [degerler]) hucre izgarasinda (cols, rows)."""
        n = self.cols * self.rows
        shp = (self.rows, self.cols)
        zbuf = np.full(n, np.inf, np.float32)
        outs = [np.zeros(n, v.dtype) for v in values]
        if len(cell):
            cells, sel = self._nearest(cell, depth)
            zbuf[cells] = depth[sel]
            for o, v in zip(outs, values):
                o[cells] = v[sel]
        zbuf = zbuf.reshape(shp).T.copy()
        return zbuf, [o.reshape(shp).T.copy() for o in outs]

    def _colorize(self, g, mat, particle):
        """Parlaklik + malzeme -> renk."""
        def pal(P):
            return np.stack([np.interp(g, P[:, 0], P[:, i]) for i in (1, 2, 3)], -1)
        col = pal(PAL_BLACK)
        for code, P in ((1, PAL_LILY_BLACK), (2, PAL_LILY_PINK), (3, PAL_PAPER), (4, PAL_STEM)):
            sel = mat == code
            if sel.any():
                col[sel] = pal(P)[sel]
        if particle.any():
            ember = pal(PAL_EMBER)
            paper = pal(PAL_PAPER)
            col[particle] = np.where((mat == 3)[particle][:, None], paper[particle], ember[particle])
        return col

    def render(self, P, N, ao, alpha, particle, mat, yaw, pitch):
        vis = alpha > 0.01
        P, N, ao, alpha, particle, mat = P[vis], N[vis], ao[vis], alpha[vis], particle[vis], mat[vis]
        if len(P) == 0:
            return self.bg.copy()

        cy, sy = math.cos(yaw), math.sin(yaw)
        cp, sp = math.cos(pitch), math.sin(pitch)

        # isik kameraya gore sabit (sol-ust-on): dunya koordinatina cevir
        lc = np.array([-0.55, -0.35, 0.75])
        ly, lz = cp * lc[1] + sp * lc[2], -sp * lc[1] + cp * lc[2]
        lx, ly = cy * lc[0] + sy * ly, -sy * lc[0] + cy * ly
        light = np.array([lx, ly, lz]) / np.linalg.norm([lx, ly, lz])

        x, y, z = P[:, 0], P[:, 1], P[:, 2] + 0.62
        x1, y1 = cy * x - sy * y, sy * x + cy * y
        y2, z2 = cp * y1 - sp * z, sp * y1 + cp * z
        K = ZOOM * self.rows
        px = (self.cols / 2 + x1 * K * (self.ch / self.cw)).astype(np.int32)
        py = (self.rows / 2 - z2 * K).astype(np.int32)
        ok = (px >= 0) & (px < self.cols) & (py >= 0) & (py < self.rows)
        if not ok.any():
            return self.bg.copy()

        # aydinlatma: iki tarafli Lambert + hafif parlama + golge haritasi
        is_paper = mat == 3
        ndl = np.abs(N @ light).astype(np.float32)
        s2 = ndl * ndl; s4 = s2 * s2; s8 = s4 * s4; s16 = s8 * s8
        bright = (0.22 + 0.78 * ndl) * ao + s16 * s16 * 0.10 * ao
        # kagit isigi yumusak gecirir (yari saydam)
        # kagidin ic yuzu (arka duvarin icinden gorunen) daha golgeli
        ny2 = cp * (sy * N[:, 0] + cy * N[:, 1]) - sp * N[:, 2]
        inner_side = np.where(ny2 < 0, 0.55, 1.0)
        bright = np.where(is_paper, (0.48 + 0.40 * ndl) * ao * inner_side, bright)
        if SHADOW > 0:
            caster = ~particle & (alpha > 0.5) & ~is_paper
            if caster.any():
                bright = bright * (1 - SHADOW * self._shadow(P, light, caster))
        bright = np.clip(bright * EXPOSURE, 0, 1).astype(np.float32)

        cell = (py * self.cols + px)
        # 1) cicek katmani (+ tum parcaciklar)  2) kagit katmani
        fl = ok & (~is_paper | particle)
        pa = ok & is_paper & ~particle
        zbuf, (grid, agrid, fgrid, mgrid) = self._layer(
            cell[fl], y2[fl], [bright[fl], alpha[fl], particle[fl], mat[fl]])
        pz, (pgrid, palpha) = self._layer(cell[pa], y2[pa], [bright[pa], alpha[pa]])

        # delik doldurma: seyrek noktalar arasindan arkadaki yaprak gorunuyorsa kapat
        for axis in (0, 1, 0):
            zs = np.where(fgrid, np.inf, zbuf)
            za, zb = np.roll(zs, 1, axis), np.roll(zs, -1, axis)
            hole = np.maximum(za, zb) < zbuf - 0.04
            take_a = hole & (za <= zb)
            take_b = hole & ~take_a
            for arr in (grid, agrid, fgrid, mgrid, zbuf):
                arr[take_a] = np.roll(arr, 1, axis)[take_a]
                arr[take_b] = np.roll(arr, -1, axis)[take_b]
        fmask = np.isfinite(zbuf)
        pmask = np.isfinite(pz)

        def outlines(zb, m, thr):
            zf = np.where(m, zb, 99.0)
            dz = np.zeros_like(zf)
            for a_, b_ in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                dz = np.maximum(dz, np.roll(np.roll(zf, a_, 0), b_, 1) - zf)
            return np.clip((dz - thr) / 0.10, 0, 1)

        # derinlik kirilmalarinda koyu kenar cizgisi (yapraklar ve cicekler ayrisir)
        g = np.clip(grid * (1 - 0.85 * outlines(zbuf, fmask, 0.06) * ~fgrid), 0.02, 1.0)
        # kagit kivrimlari icin hafif cizgiler
        pg = np.clip(pgrid * (1 - 0.5 * outlines(pz, pmask, 0.05)), 0.02, 1.0)

        fcol = self._colorize(g, mgrid, fgrid) * agrid[..., None]
        pcol = self._colorize(pg, np.full(pg.shape, 3, np.int8), np.zeros(pg.shape, bool))
        pcol = pcol * palpha[..., None]

        # birlestirme: kagit ondeyse cicegin uzerine yari saydam biner
        front = pmask & (~fmask | (pz < zbuf))
        both = front & fmask
        only_paper = front & ~fmask
        col = fcol.copy()
        col[both] = fcol[both] * (1 - PAPER_ALPHA) + pcol[both] * PAPER_ALPHA
        col[only_paper] = pcol[only_paper] * 0.85

        nchar = len(CHARS) - 4
        ci = np.where(fmask, 3 + (g * nchar).round().astype(np.int32), 0)
        ci = np.where(only_paper, 2 + (pg * (nchar - 2)).round().astype(np.int32), ci)

        m = self.glyphs8[ci].transpose(0, 2, 1, 3).reshape(self.width, self.height)
        colup = np.repeat(np.repeat(col.astype(np.uint16), self.cw, 0), self.ch, 1)
        img = ((m[..., None] * colup) >> 8).astype(np.uint8)
        return np.maximum(img, self.bg)


# ----------------------------------------------------------------- sahne
def scene(bq, t):
    """Zaman t icin cizilecek noktalar. t ve t + PERIOD ayni kareyi verir (kesintisiz dongu)."""
    ct = t % PERIOD
    parts = [bq.bloom_state(ct) if ct < T_HOLD_END else bq.dissolve_state(ct - T_HOLD_END)]
    # onceki dongunun son parcaciklari yeni tomurcuklarla ust uste biner
    prev = ct + PERIOD - T_HOLD_END
    if prev < bq.dissolve_len:
        parts.append(bq.dissolve_state(prev))
    if len(parts) == 1:
        return parts[0]
    return tuple(np.concatenate(z) for z in zip(*parts))


def camera(t):
    """Kamera her dongude tam bir tur atar -> dongu dikissiz."""
    ph = 2 * math.pi * (t % PERIOD) / PERIOD
    return ph + 0.6, PITCH + 0.04 * math.sin(ph)


def main():
    pygame.init()
    pygame.display.set_caption("siyah_gul_buketi.py  -  ASCII Black Rose Bouquet")
    renderer = AsciiRenderer(WIDTH, HEIGHT, FONT_SIZE)
    screen = pygame.display.set_mode((renderer.width, renderer.height))
    clock = pygame.time.Clock()
    bq = Bouquet()

    t, paused, shot = 0.0, False, 0
    while True:
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                pygame.quit()
                sys.exit()
            if e.type == pygame.KEYDOWN:
                if e.key == pygame.K_SPACE:
                    paused = not paused
                elif e.key == pygame.K_r:
                    t = 0.0
                elif e.key == pygame.K_s:
                    pygame.image.save(screen, f"buket_{shot:04d}.png")
                    shot += 1

        P, N, ao, alpha, particle, mat = scene(bq, t)
        yaw, pitch = camera(t)
        img = renderer.render(P, N, ao, alpha, particle, mat, yaw, pitch)
        pygame.surfarray.blit_array(screen, img)
        pygame.display.flip()

        dt = clock.tick(FPS) / 1000.0
        if not paused:
            t += dt


if __name__ == "__main__":
    main()
