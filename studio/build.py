"""Draws every image on this profile. No template, no image editor.

    pip install numpy pillow fonttools brotli
    npm pack @fontsource-variable/archivo @fontsource/jetbrains-mono   # unpack both into fonts/
    python build.py --fonts fonts --out ../assets

Text is converted to outlines, because an SVG inside a GitHub README cannot load web fonts.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen
from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont
from PIL import Image, ImageDraw, ImageFont

BLUE, WHITE = "#1f35d6", "#ffffff"
LIGHT = dict(ink="#14181d", soft="#57606a", off="#dde2e7", hot="#d93f0b")
DARK = dict(ink="#f0f3f6", soft="#a3adb8", off="#2c343d", hot="#ff6a3d")
SOIL, SOIL_BG = ["#a6611a", "#c69a52", "#dfc27d", "#ece3c6", "#b9ddd3", "#80cdc1", "#35a79b", "#018571", "#0b5f86", "#084594"], "#0c2a2b"


class Face:
    def __init__(self, font):
        self.gs, self.cmap, self.upm = font.getGlyphSet(), font.getBestCmap(), font["head"].unitsPerEm

    def width(self, s, size, track=0):
        return sum(self.gs[self.cmap[ord(c)]].width * size / self.upm + track for c in s) - track

    def draw(self, s, x, y, size, fill, cls="", anchor="start", track=0):
        x -= {"start": 0, "middle": .5, "end": 1}[anchor] * self.width(s, size, track)
        k, pen = size / self.upm, SVGPathPen(self.gs, ntos=lambda v: f"{v:.1f}".rstrip("0").rstrip("."))
        for c in s:
            g = self.gs[self.cmap[ord(c)]]
            g.draw(TransformPen(pen, (k, 0, 0, -k, x, y)))
            x += g.width * k + track
        return f'<path class="{cls}" fill="{fill}" d="{pen.getCommands()}"/>'.replace(' class=""', "")


def svg(w, h, title, css, body):
    # one authored moment per image; reduced motion shows the final state at once
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" role="img" aria-label="{title}"><title>{title}</title>'
            f"<style>{css}@media(prefers-reduced-motion:reduce){{*{{animation:none!important}}}}</style>{body}</svg>")


def hsic_pvalue(x, e, m=999, seed=0):
    """HSIC independence test: Gaussian kernels, median bandwidth, permutation null."""
    def gram(v):
        d = (v[:, None] - v[None]) ** 2
        return np.exp(-d / np.median(d[d > 0])).astype(np.float32)
    K, L = gram(x), gram(e)
    K = K - K.mean(0) - K.mean(1)[:, None] + K.mean()
    rng, obs, hits = np.random.default_rng(seed), np.vdot(K, L), 0
    for _ in range(m):
        p = rng.permutation(len(e))
        hits += np.vdot(K, L[p][:, p]) >= obs
    return (1 + hits) / (m + 1)


def dots(ttf, rng, w, h, lines, R, x0):
    """Poisson-disc sample of the letterforms."""
    im = Image.new("L", (w, h), 0)
    for s, size, y in lines:
        ImageDraw.Draw(im).text((x0, y), s, fill=255, font=ImageFont.truetype(ttf, size), anchor="ls")
    free, pts = np.asarray(im) > 128, []
    ys, xs = np.nonzero(free)
    free = free.copy()
    disc = np.add.outer(np.arange(-R, R + 1) ** 2, np.arange(-R, R + 1) ** 2) >= R * R
    for i in rng.permutation(len(xs)):
        x, y = xs[i], ys[i]
        if free[y, x]:
            pts.append((x + rng.random() - .5, y + rng.random() - .5))
            free[y - R:y + R + 1, x - R:x + R + 1] &= disc
    return pts


def residuals(F, mobile):
    """x is the input, y is the error. Shuffling y across points destroys the dependence, and the name."""
    rng = np.random.default_rng(7)
    if mobile:
        w, h, x0, R, r, lines, axis = 440, 400, 24, 5, 1.9, [("Bastian", 80, 98), ("Dupré", 80, 172)], 214
    else:
        w, h, x0, R, r, lines, axis = 880, 440, 48, 8, 3, [("Bastian", 164, 160), ("Dupré", 164, 304)], 352
    pts = dots(F["ttf"], rng, w, h, lines, R, x0)
    n = 60 if mobile else 90
    P = np.r_[pts, np.c_[rng.uniform(x0, w - x0, n), rng.uniform(30, axis - 20, n)]]
    perm = rng.permutation(len(P))
    real, null = hsic_pvalue(P[:, 0], P[:, 1]), hsic_pvalue(P[:, 0], P[perm, 1])
    print(f"residuals: n={len(P)} p={real:.3f} shuffled p={null:.2f}")
    # 12 s loop: errors shuffled, name appears, long hold, errors shuffled again
    css = (".p{animation:s 12s cubic-bezier(.77,0,.175,1) var(--t) infinite backwards}"
           "@keyframes s{0%,13%,100%{transform:translateY(var(--d))}25.5%,88%{transform:none}}"
           ".b{animation:i 12s linear infinite}@keyframes i{0%,25%,91%,100%{opacity:0}28%,88%{opacity:1}}"
           ".a{opacity:0;animation:o 12s linear infinite}@keyframes o{0%,13%,100%{opacity:1}15%,97%{opacity:0}}")
    c = "".join(f'<circle class="p" cx="{x:.1f}" cy="{y:.1f}" r="{r}" style="--d:{P[perm[i], 1] - y:.0f}px;--t:{x / w * .5:.2f}s"'
                f'{"" if i < len(pts) else chr(32) + "opacity=" + chr(34) + ".55" + chr(34)}/>' for i, (x, y) in enumerate(P))
    b = (f'<rect width="{w}" height="{h}" fill="{BLUE}"/><path d="M{x0} {axis}H{w - x0}" stroke="{WHITE}" stroke-opacity=".45"/><g fill="{WHITE}">{c}</g>')
    B, M = F["bold"].draw, F["mono"].draw
    if mobile:
        b += B("There is still signal in", x0, 256, 28, WHITE) + B("what the model got wrong.", x0, 290, 28, WHITE)
        b += M(f"{len(P)} residuals, HSIC permutation test", x0, 338, 16, WHITE)
        b += M(f"errors shuffled: p = {null:.2f}", x0, 366, 18, WHITE, "a") + M(f"errors in place: p = {real:.3f}", x0, 366, 18, WHITE, "b")
    else:
        b += B("There is still signal in what the model got wrong.", x0, 389, 22, WHITE)
        s = f"{len(P)} residuals, HSIC permutation test, "
        b += M(s + f"errors shuffled: p = {null:.2f}", x0, 417, 14.5, WHITE, "a") + M(s + f"errors in place: p = {real:.3f}", x0, 417, 14.5, WHITE, "b")
    return svg(w, h, "Bastian Dupré. A residual plot whose points spell the name once the errors are put back in place.", css, b)


ROWS = [("Vector search only", "rag"), ("LLM writes the query", "none"), ("+ schema and entity links", "schema"),
        ("+ modelling guide", "full_no_repair"), ("+ repair loop", "full")]


def ablation(F, mobile, c, bg=None):
    data = json.loads((Path(__file__).parent / "ablation.json").read_text())["correct"]
    M = np.array([data[k] for _, k in ROWS], bool)
    M = M[:, np.lexsort((~M[1], -M.sum(0)))]
    B, S = F["bold"].draw, F["sans"].draw
    if mobile:
        w, h, x0, step, a, y0, dy = 440, 560, 0, 13.8, 11, 166, 72
        b = B("Grounding took my agent", 0, 32, 32, c["ink"], track=-.5) + B("from 19 % to 78 % correct.", 0, 68, 32, c["ink"], track=-.5)
    else:
        w, h, x0, step, a, y0, dy = 880, 400, 252, 17, 13, 152, 46
        b = B("Grounding the agent in its data", 0, 40, 42, c["ink"], track=-1) + B("took it from 19 % to 78 % correct.", 0, 86, 42, c["ink"], track=-1)
    # 14 s loop: rows fill up, long hold, then clear in the same order
    css = (".d{animation:i 14s cubic-bezier(.23,1,.32,1) infinite backwards;transform-box:fill-box;transform-origin:center}"
           "@keyframes i{0%,100%{opacity:0;transform:scale(.9)}2.5%,96%{opacity:1;transform:none}}")
    for i, (label, _) in enumerate(ROWS):
        y, col = y0 + i * dy, c["hot"] if i == 2 else c["ink"]
        if mobile:
            b += S(label, 0, y - 20, 20, c["ink"]) + B(f"{100 * M[i].mean():.0f} %", w, y - 20, 24, col, anchor="end")
        else:
            b += S(label, 0, y + 6, 18, c["ink"]) + B(f"{100 * M[i].mean():.0f} %", w, y + 7, 23, col, anchor="end")
        for j in range(32):
            box = f'x="{x0 + j * step:.1f}" y="{y - 7}" width="{a}" height="{a}" rx="2"'
            b += f'<rect {box} fill="{c["off"]}"/>'
            if M[i, j]:
                b += f'<rect class="d" style="animation-delay:{.3 + i * .32 + j * .012:.2f}s" {box} fill="{col}"/>'
    if mobile:
        b += S("One square is one question about real EU", 0, 510, 18, c["soft"]) + S("tenders, checked against a verified answer.", 0, 534, 18, c["soft"])
    else:
        b += S("One square is one question about real EU tenders, checked against a verified answer.", 0, 384, 15.5, c["soft"])
    if bg:  # opaque, padded variant for the social preview (PNG)
        b = f'<rect width="960" height="480" fill="{bg}"/><g transform="translate(40 44)">{b}</g>'
        w, h = 960, 480
    return svg(w, h, "Ablation of a knowledge-graph agent on 32 questions: 3, 19, 78, 81 and 88 percent correct.", css, b)


def field(F, mobile):
    rng = np.random.default_rng(12)
    w, h, c, ny = (440, 400, 11, 23) if mobile else (880, 440, 11, 28)
    nx = w // c
    yy, xx = np.mgrid[0:30, 0:80]
    f = sum(rng.normal() * np.sin(xx * rng.normal(0, .13) + yy * rng.normal(0, .2) + rng.uniform(0, 6.3)) for _ in range(14))
    sx, sy = rng.uniform(0, 80, 17), rng.uniform(0, 30, 17)
    u, v, su, sv = xx + .35 * yy, yy - .2 * xx, sx + .35 * sy, sy - .2 * sx
    pid = np.argmin((u[..., None] - su) ** 2 * .5 + (v[..., None] - sv) ** 2 * 1.6, -1)
    m = f / f.std() * .8 + rng.normal(0, .85, 17)[pid] + rng.normal(0, .16, f.shape)
    q = np.clip((m - m.min()) / np.ptp(m) * 1.25 - .12, 0, .999)
    ox = 8 if mobile else 0
    q, pid = q[:ny, ox:ox + nx], pid[:ny, ox:ox + nx]
    # 14 s loop: the scan line passes, the map stays, then fades just ahead of the next pass
    css = (".c{animation:w 14s cubic-bezier(.23,1,.32,1) infinite backwards}@keyframes w{0%,100%{opacity:.22}8%,92%{opacity:1}}"
           f".s{{opacity:0;animation:m 14s linear .5s infinite backwards}}@keyframes m{{0%{{transform:translateX(-{w}px);opacity:1}}18.6%{{transform:none;opacity:1}}19%,100%{{transform:none;opacity:0}}}}")
    b = f'<rect width="{w}" height="{h}" fill="{SOIL_BG}"/>'
    for i in range(nx):
        g = "".join(f'<path fill="{SOIL[int(q[j, i] * 10)]}" d="M{i * c} {j * c}h{c - 1}v{c - 1}h-{c - 1}z"/>' for j in range(ny))
        b += f'<g class="c" style="animation-delay:{.5 + i / nx * 2.6:.2f}s">{g}</g>'
    e = "".join(f"M{(i + 1) * c - .5} {j * c}v{c}" for j in range(ny) for i in range(nx - 1) if pid[j, i] != pid[j, i + 1])
    e += "".join(f"M{i * c} {(j + 1) * c - .5}h{c}" for j in range(ny - 1) for i in range(nx) if pid[j, i] != pid[j + 1, i])
    b += f'<path d="{e}" stroke="{SOIL_BG}" stroke-width="3" fill="none"/><path class="s" d="M{w - 2} 0V{ny * c}" stroke="{WHITE}" stroke-width="3"/>'
    B, S, pale = F["bold"].draw, F["sans"].draw, "#b9ddd3"
    if mobile:
        b += B("See where a field needs", 20, 300, 28, WHITE) + B("water, with no sensors in it.", 20, 334, 28, WHITE)
        b += S("Soil moisture per 10 m pixel. Synthetic field.", 20, 374, 18, pale)
    else:
        b += B("See where a field needs water, with no sensors in it.", 32, 366, 30, WHITE, track=-.4)
        b += S("Soil moisture per 10 m pixel, from satellite, weather and terrain. Synthetic field.", 32, 404, 17, pale)
    return svg(w, h, "Soil moisture map of farm fields made of 10 metre pixels, drawn from synthetic data.", css, b)


def cover(F, title, lines, art):
    B, S = F["bold"].draw, F["sans"].draw
    b = f'<rect width="880" height="440" fill="{BLUE}"/>' + B(title, 48, 96, 50, WHITE, track=-1)
    for i, l in enumerate(lines):
        b += S(l, 48, 138 + i * 30, 22, WHITE)
    return svg(880, 440, title, "", b + art(B, S))


def apples(B, S):
    rows, b = [("ConvNeXt", 87.5), ("Swin", 83.0), ("EfficientNet", 74.2)], ""
    for i, (n, v) in enumerate(rows):
        y = 246 + i * 54
        b += S(n, 48, y + 24, 21, WHITE) + f'<rect x="200" y="{y}" width="520" height="34" fill="{WHITE}" fill-opacity=".18"/>'
        b += f'<rect x="200" y="{y}" width="{5.2 * v:.0f}" height="34" fill="{WHITE}"{"" if i == 0 else " fill-opacity=" + chr(34) + ".6" + chr(34)}/>' + B(f"{v} %", 832, y + 26, 24, WHITE, anchor="end")
    return b


def companies(B, S):
    b = "".join(f'<rect x="{48 + i % 14 * 56}" y="{232 + i // 14 * 56}" width="44" height="44" rx="4" fill="{WHITE}" fill-opacity="{1 if i < 25 else .2}"/>' for i in range(28))
    return b + S("25 of 28 companies classified correctly, 95.8 % on single texts", 48, 388, 21, WHITE)


def pipeline(B, S):
    n = ["Camera", "IoT Hub", "ResNet", "Cosmos DB", "Power BI"]
    b = f'<path d="M118 290H762" stroke="{WHITE}" stroke-width="4"/>'
    for i, s in enumerate(n):
        x = 118 + i * 161
        b += f'<circle cx="{x}" cy="290" r="{26 if i == 2 else 17}" fill="{WHITE}"/>' + S(s, x, 356, 21, WHITE, anchor="middle")
    return b


def avatar(F):
    rng = np.random.default_rng(3)
    p = dots(F["ttf"], rng, 500, 500, [("bd", 250, 340)], 13, 74)
    return svg(500, 500, "bd", "", f'<rect width="500" height="500" fill="{BLUE}"/><g fill="{WHITE}">' + "".join(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="6"/>' for x, y in p) + "</g>")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--fonts", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    out = Path(a.out)
    vf = next(Path(a.fonts).glob("**/archivo-latin-standard-normal.woff2"))
    cut = lambda **k: instantiateVariableFont(TTFont(vf), k)
    black, ttf = cut(wght=800, wdth=125), out / "_name.ttf"
    black.flavor = None
    black.save(ttf)
    F = dict(sans=Face(cut(wght=480, wdth=100)), bold=Face(cut(wght=720, wdth=105)), ttf=str(ttf),
             mono=Face(TTFont(next(Path(a.fonts).glob("**/jetbrains-mono-latin-500-normal.woff")))))
    files = {}
    for m, s in ((False, ""), (True, "-mobile")):
        files[f"residuals{s}"] = residuals(F, m)
        files[f"field{s}"] = field(F, m)
        files[f"ablation-light{s}"] = ablation(F, m, LIGHT)
        files[f"ablation-dark{s}"] = ablation(F, m, DARK)
    files["ablation-card"] = ablation(F, False, LIGHT, "#ffffff")
    files["cover-apple"] = cover(F, "Apple quality grading", ["Three backbones grade apples from photos.", "The best one also looks at the background."], apples)
    files["cover-industry"] = cover(F, "Industry classification", ["Reads a company website, decides its sector,", "8x faster than research by hand."], companies)
    files["cover-screws"] = cover(F, "Scrap detection on Azure", ["Simulated screws, scored one by one", "on the way to a dashboard."], pipeline)
    files["avatar"] = avatar(F)
    ttf.unlink()
    for n, s in files.items():
        (out / f"{n}.svg").write_text(s)
        print(f"{n}.svg {len(s) // 1024} KB")


if __name__ == "__main__":
    main()
