"""
siyah_gul.py  -  ASCII karakterlerle 3D acan siyah gul (black rose)

Kurulum:   pip install pygame numpy
Calistir:  python siyah_gul.py

Tuslar:
  SPACE  durdur / devam
  R      animasyonu bastan baslat
  S      ekran goruntusu kaydet (siyah_gul_XXXX.png)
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
CONTRAST = 1.1                    # >1: daha siyah gul, daha keskin yaprak kenarlari
CELL_FILL = 0.18                  # hucre arka plan dolgusu (0 = sadece karakter)

# zaman cizelgesi (saniye)
T_GROW = 1.6      # noktadan tomurcuga buyume
T_BLOOM = 5.5     # tomurcuktan acmis gule
T_HOLD = 5.0      # acik halde donme
T_FADE = 1.5      # kararma
T_TOTAL = T_GROW + T_BLOOM + T_HOLD + T_FADE

# siyah gul renk paleti (parlaklik -> renk)
PALETTE = np.array([
    [0.00, 10, 4, 6],       # siyah
    [0.15, 60, 18, 28],     # siyah-bordo
    [0.35, 130, 32, 55],    # bordo
    [0.55, 195, 50, 80],    # kan kirmizisi
    [0.78, 240, 110, 135],  # parlak kenar
    [1.00, 255, 232, 236],  # parlama
], dtype=np.float32)


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


# ----------------------------------------------------------------- geometri
class Rose:
    """Spiral yaprakli parametrik gul yuzeyi.

    t : spiral acisi (yapraklar merkez etrafinda sarilir; buyuk t = ic yapraklar)
    x : yaprak tabanindan (0) ucuna (1)
    """

    def __init__(self, nx=44, nt=2600):
        x = np.linspace(0.0, 1.0, nx, dtype=np.float32)
        t = np.linspace(0.0, 1.0, nt, dtype=np.float32) * 20 * np.pi + 4 * np.pi
        self.X, self.T = np.meshgrid(x, t.astype(np.float32), indexing="xy")
        T = self.T
        # her yaprak 1 / 3.6 tur; m: yaprak icindeki konum (0..2)
        m = np.mod(3.6 * T, 2 * np.pi) / np.pi
        self.wave = np.sin(15 * T) / 150                     # hafif dalgali kenar
        self.shape = 1 - (1 - m) ** 4 / 2                     # yaprak boyu profili
        self.edge = np.abs(1 - m) ** 4                        # 1'e yakin = yaprak kenari
        self.inner = (T - T.min()) / (T.max() - T.min())      # 0 dis .. 1 ic
        self.base_open = np.exp(-T / (8 * np.pi))
        # her yapragin kimligi (kenar cizgileri ve ton farki icin)
        self.pid = np.floor(3.6 * T / (2 * np.pi)).astype(np.int32)
        self.tone = (0.85 + 0.3 * ((self.pid * 0.618) % 1.0)).astype(np.float32)

    def build(self, bloom):
        """bloom: 0 (kapali tomurcuk) .. 1 (tamamen acik).
        Doner: noktalar (N,3), normaller (N,3), golge carpani (N,), yaprak no (N,)"""
        X, T = self.X, self.T
        b = float(np.clip(bloom, 0, 1))
        # dis yapraklar once acar, ic yapraklar sonra
        lag = smooth((b * 1.35 - 0.35 * self.inner) / 1.0)
        open_amt = 0.22 + 0.68 * lag
        p = (np.pi / 2) * self.base_open * open_amt
        u = self.shape + self.wave * (0.3 + 0.7 * b)
        y = (1.6 + 0.4 * b) * (X * X - X) ** 2 * np.sin(p)   # yaprak kivrimi
        r = u * (X * np.sin(p) + y * np.cos(p))
        P = np.stack([r * np.cos(T), r * np.sin(T),
                      u * (X * np.cos(p) - y * np.sin(p))], axis=-1)

        dPx = np.gradient(P, axis=1)
        dPt = np.gradient(P, axis=0)
        N = np.cross(dPx, dPt)
        N /= np.linalg.norm(N, axis=-1, keepdims=True) + 1e-9

        # golgelendirme: ic ve taban koyu, yaprak kenarlari belirgin
        ao = (0.45 + 0.55 * X ** 0.7) * (1.0 - 0.45 * self.inner ** 1.5)
        ao = ao * (1.0 - 0.80 * self.edge * (X < 0.97))
        ao = ao * np.where(X > 0.94, 1.3, 1.0)               # uclarda ince parlak cizgi
        ao = ao * self.tone
        return (P.reshape(-1, 3), N.reshape(-1, 3), ao.reshape(-1).astype(np.float32),
                self.pid.reshape(-1))


# ----------------------------------------------------------------- ASCII renderer
class AsciiRenderer:
    def __init__(self, width, height, font_size):
        self.font = pygame.font.SysFont("consolas,dejavusansmono,couriernew,monospace",
                                        font_size, bold=True)
        cw, ch = self.font.size("@")
        self.cw, self.ch = cw, ch
        self.cols, self.rows = width // cw, height // ch
        self.width, self.height = self.cols * cw, self.rows * ch

        # karakter atlasi: (karakter, cw, ch) seklinde 0..1 maskeler
        glyphs = []
        for c in CHARS:
            s = pygame.Surface((cw, ch))
            s.fill((0, 0, 0))
            s.blit(self.font.render(c, True, (255, 255, 255)), (0, 0))
            glyphs.append(pygame.surfarray.array3d(s)[:, :, 0].astype(np.float32) / 255)
        self.glyphs = np.stack(glyphs)
        # karakter + arkasinda hafif renkli hucre (yogun, okunakli ASCII); bosluk = 0
        g8 = (1 - CELL_FILL) * self.glyphs + CELL_FILL
        g8[0] = 0
        self.glyphs8 = (g8 * 255).astype(np.uint16)
        self.rng = np.random.default_rng(7)

    def render(self, pts, nrm, ao, pid, yaw, pitch, scale, fade, zc=0.3):
        # kamera donusumu
        cy, sy = math.cos(yaw), math.sin(yaw)
        cp, sp = math.cos(pitch), math.sin(pitch)
        x, y, z = pts[:, 0], pts[:, 1], pts[:, 2] - zc
        x1, y1 = cy * x - sy * y, sy * x + cy * y
        y2, z2 = cp * y1 - sp * z, sp * y1 + cp * z
        nx, ny, nz = nrm[:, 0], nrm[:, 1], nrm[:, 2]
        nx1, ny1 = cy * nx - sy * ny, sy * nx + cy * ny
        ny2, nz2 = cp * ny1 - sp * nz, sp * ny1 + cp * nz

        # perspektif
        dist = 3.2
        depth = dist + y2                       # kameraya uzaklik
        f = scale * 2.2 / depth
        sx = x1 * f
        sz = z2 * f
        px = (self.cols / 2 + sx * self.rows * 0.5 * (self.ch / self.cw)).astype(np.int32)
        py = (self.rows / 2 - sz * self.rows * 0.5 ).astype(np.int32)
        ok = (px >= 0) & (px < self.cols) & (py >= 0) & (py < self.rows)

        # isik: iki tarafli Lambert + parlama
        light = np.array([-0.35, -0.75, 0.55], dtype=np.float32)
        light /= np.linalg.norm(light)
        ndl = nx1 * light[0] + ny2 * light[1] + nz2 * light[2]
        ndl = np.abs(ndl)
        facing = np.abs(ny2)
        s2 = ndl * ndl; s4 = s2 * s2; s8 = s4 * s4; s16 = s8 * s8
        spec = s16 * s16 * 0.15
        bright = (0.40 + 0.60 * ndl) * ao + spec * ao
        bright = np.clip(bright * (0.85 + 0.15 * facing), 0, 1)

        # z-buffer: her hucre icin en yakin nokta
        idx = (py[ok] * self.cols + px[ok]).astype(np.int64)
        d = depth[ok]
        br = bright[ok]
        pi_ = pid[ok]
        # tek siralama: (hucre, derinlik) anahtari -> her hucrenin en yakin noktasi
        qd = np.clip((d - dist + 2.0) * 16000, 0, (1 << 20) - 1).astype(np.int64)
        order = np.argsort((idx << 20) | qd)
        ks = idx[order]
        head = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1]])
        sel = order[head]
        uniq = ks[head]
        br, d, pi_ = br[sel], d[sel], pi_[sel]
        n = self.cols * self.rows
        grid = np.zeros(n, dtype=np.float32)
        grid[uniq] = br
        zbuf = np.full(n, np.inf, dtype=np.float32)
        zbuf[uniq] = d
        pbuf = np.full(n, -1, dtype=np.int32)
        pbuf[uniq] = pi_
        pbuf = pbuf.reshape(self.rows, self.cols).T
        grid = grid.reshape(self.rows, self.cols).T
        zbuf = zbuf.reshape(self.rows, self.cols).T
        mask = np.isfinite(zbuf)

        # derinlik farkindan yaprak kenar cizgileri (yapraklari birbirinden ayirir)
        zf = np.where(mask, zbuf, dist + 5.0)
        dz = np.zeros_like(zf)
        for sx_, sy_ in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            dz = np.maximum(dz, np.roll(np.roll(zf, sx_, 0), sy_, 1) - zf)
        outline = np.clip((dz - 0.06 * scale) / (0.10 * scale + 1e-6), 0, 1)
        # komsu hucre baska yapraga aitse ve o yaprak onde ise ince kenar cizgisi
        for sx_, sy_ in ((1, 0), (0, 1)):
            pn = np.roll(np.roll(pbuf, sx_, 0), sy_, 1)
            zn = np.roll(np.roll(zf, sx_, 0), sy_, 1)
            outline = np.maximum(outline, ((pn != pbuf) & (pn >= 0) & mask & (zn < zf)) * 0.6)
        # otomatik pozlama: gulun en parlak %3'u beyaza yakin olsun
        if mask.any():
            grid = grid / (np.percentile(grid[mask], 92) + 1e-6)
        grid = grid * (1 - 0.9 * outline)
        grid = np.clip(grid, 0.02, 1.0)

        # kucuk titreme (videodaki gibi canli ASCII hissi)
        jitter = self.rng.normal(0, 0.012, grid.shape).astype(np.float32)
        g = np.clip(grid + jitter * mask, 0, 1) ** CONTRAST

        ci = np.where(mask, 3 + (g * (len(CHARS) - 4)).round().astype(np.int32), 0)
        col = np.stack([np.interp(g, PALETTE[:, 0], PALETTE[:, i]) for i in (1, 2, 3)],
                       axis=-1) * fade

        # atlasla goruntu: her hucreye karakterini yerlestir -> (W,H) maske
        m = self.glyphs8[ci].transpose(0, 2, 1, 3).reshape(self.width, self.height)
        colup = np.repeat(np.repeat(col.astype(np.uint16), self.cw, 0), self.ch, 1)
        img = (m[..., None] * colup) >> 8
        return img.astype(np.uint8)


# ----------------------------------------------------------------- ana dongu
def state_at(t):
    """Zaman -> (olcek, acilma, solma)"""
    if t < T_GROW:
        g = smooth(t / T_GROW)
        return 0.03 + 0.62 * g, 0.0, 1.0
    t -= T_GROW
    if t < T_BLOOM:
        b = smooth(t / T_BLOOM)
        return 0.65 + 0.35 * b, b, 1.0
    t -= T_BLOOM
    if t < T_HOLD:
        return 1.0, 1.0, 1.0
    t -= T_HOLD
    return 1.0, 1.0, float(1 - smooth(t / T_FADE))


def main():
    pygame.init()
    pygame.display.set_caption("siyah_gul.py  -  ASCII Black Rose")
    renderer = AsciiRenderer(WIDTH, HEIGHT, FONT_SIZE)
    screen = pygame.display.set_mode((renderer.width, renderer.height))
    clock = pygame.time.Clock()
    rose = Rose()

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
                    pygame.image.save(screen, f"siyah_gul_{shot:04d}.png")
                    shot += 1

        scale, bloom, fade = state_at(t % T_TOTAL)
        pts, nrm, ao, pid = rose.build(bloom)
        zc = 0.5 * (pts[:, 2].min() + pts[:, 2].max())
        yaw = t * 0.55
        pitch = 0.80 + 0.12 * math.sin(t * 0.4)
        img = renderer.render(pts, nrm, ao, pid, yaw, pitch, scale, fade, zc)
        pygame.surfarray.blit_array(screen, img)
        pygame.display.flip()

        dt = clock.tick(FPS) / 1000.0
        if not paused:
            t += dt


if __name__ == "__main__":
    main()
