"""A small vector-plotting layer for the submission figures (no matplotlib in this environment).

Draws on a reportlab canvas, so every figure is a vector PDF with embedded DejaVu Sans text, and renders the PNG twin at 300 dpi from that
PDF with pypdfium2. Coordinates are points measured from the top-left of the page. An Axes maps data to points (linear or log) and clips what
it draws to its frame (plus a small margin for markers). Only the drawing primitives the figures need are provided: lines, markers, error
bars, bands, text, ticks, grids and a manual legend.
"""
import math
import os

from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

FD = "/usr/share/fonts/truetype/dejavu/"
pdfmetrics.registerFont(TTFont("DV", FD + "DejaVuSans.ttf"))
pdfmetrics.registerFont(TTFont("DVB", FD + "DejaVuSans-Bold.ttf"))

INK, INK2, MUTED, GRID, AXIS, WHITE = "#111111", "#444444", "#777777", "#e3e3e0", "#9a9a95", "#ffffff"
BLUE, ORANGE, GREEN, PURPLE, RED, GREY = "#1f6fd1", "#e8590c", "#1b9e77", "#7b3fb5", "#c92a2a", "#8c8c88"


def hexrgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4))


def sw(s, size, font="DV"):
    return pdfmetrics.stringWidth(s, font, size)


class Fig:
    def __init__(self, path, w_in, h_in):
        self.path, self.W, self.H = path, w_in * 72.0, h_in * 72.0
        self.c = canvas.Canvas(path, pagesize=(self.W, self.H), pageCompression=1)
        self.c.setCreator("sub_plotlib (reportlab)")
        self.c.setTitle(os.path.basename(path))

    def _col(self, col, alpha=1.0, stroke=False):
        r, g, b = hexrgb(col)
        if stroke:
            self.c.setStrokeColorRGB(r, g, b); self.c.setStrokeAlpha(alpha)
        else:
            self.c.setFillColorRGB(r, g, b); self.c.setFillAlpha(alpha)

    def text(self, x, y, s, size=7, color=INK, font="DV", ha="l", va="b", rot=0):
        """(x, y) in points from the top-left; va 'b' baseline, 'm' middle, 't' top."""
        c = self.c
        c.saveState(); self._col(color)
        w = sw(s, size, font)
        dx = {"l": 0, "c": -w / 2, "r": -w}[ha]
        dy = {"b": 0, "m": -0.35 * size, "t": -0.72 * size}[va]
        c.translate(x, self.H - y)
        if rot:
            c.rotate(rot)
        c.setFont(font, size); c.drawString(dx, dy, s)
        c.restoreState()

    def line(self, pts, color=INK, lw=0.8, dash=None, alpha=1.0, cap=0, close=False, fill=None, fill_alpha=1.0):
        c = self.c
        c.saveState(); self._col(color, alpha, True); c.setLineWidth(lw); c.setLineCap(cap); c.setLineJoin(1)
        if dash:
            c.setDash(*dash) if isinstance(dash, tuple) else c.setDash(dash, dash)
        p = c.beginPath(); p.moveTo(pts[0][0], self.H - pts[0][1])
        for x, y in pts[1:]:
            p.lineTo(x, self.H - y)
        if close:
            p.close()
        if fill:
            self._col(fill, fill_alpha)
        c.drawPath(p, stroke=1, fill=1 if fill else 0)
        c.restoreState()

    def rect(self, x, y, w, h, fill=None, stroke=None, lw=0.6, alpha=1.0, dash=None):
        c = self.c
        c.saveState()
        if fill:
            self._col(fill, alpha)
        if stroke:
            self._col(stroke, 1.0, True); c.setLineWidth(lw)
            if dash:
                c.setDash(dash, dash)
        c.rect(x, self.H - y - h, w, h, stroke=1 if stroke else 0, fill=1 if fill else 0)
        c.restoreState()

    def marker(self, x, y, shape="o", size=4.2, face=None, edge=INK, ew=0.9, alpha=1.0):
        """face None draws an open (white-filled) marker; size is the half-width in points."""
        c = self.c
        c.saveState(); yy = self.H - y
        self._col(face if face not in (None, "none") else WHITE, alpha); self._col(edge, alpha, True); c.setLineWidth(ew)
        fillm = 0 if face == "none" else 1
        if shape == "o":
            c.circle(x, yy, size, stroke=1, fill=fillm)
        elif shape in ("s", "D", "^", "v"):
            if shape == "s":
                pts = [(-size, -size), (size, -size), (size, size), (-size, size)]
            elif shape == "D":
                s = size * 1.3; pts = [(0, -s), (s, 0), (0, s), (-s, 0)]
            elif shape == "^":
                pts = [(-size * 1.15, -size * 0.8), (size * 1.15, -size * 0.8), (0, size * 1.2)]
            else:
                pts = [(-size * 1.15, size * 0.8), (size * 1.15, size * 0.8), (0, -size * 1.2)]
            p = c.beginPath(); p.moveTo(x + pts[0][0], yy + pts[0][1])
            for dx, dy in pts[1:]:
                p.lineTo(x + dx, yy + dy)
            p.close(); c.drawPath(p, stroke=1, fill=fillm)
        elif shape in ("x", "+"):
            if shape == "x":
                segs = [((-size, -size), (size, size)), ((-size, size), (size, -size))]
            else:
                segs = [((-size, 0), (size, 0)), ((0, -size), (0, size))]
            for (a, b), (d, e) in segs:
                c.line(x + a, yy + b, x + d, yy + e)
        c.restoreState()

    def save(self, png_dpi=300):
        self.c.showPage(); self.c.save()
        import pypdfium2 as pdfium
        pdf = pdfium.PdfDocument(self.path)
        img = pdf[0].render(scale=png_dpi / 72.0).to_pil().convert("RGB")
        img.save(self.path[:-4] + ".png", dpi=(png_dpi, png_dpi))
        pdf.close()


class Axes:
    def __init__(self, fig, left, top, width, height, xlim, ylim, xscale="lin", yscale="lin"):
        self.f, self.l, self.t, self.w, self.h = fig, left, top, width, height
        self.xlim, self.ylim, self.xs, self.ys = xlim, ylim, xscale, yscale

    def _m(self, v, lim, sc):
        a, b = lim
        if sc == "log":
            return (math.log(v) - math.log(a)) / (math.log(b) - math.log(a))
        return (v - a) / (b - a)

    def X(self, x):
        return self.l + self._m(x, self.xlim, self.xs) * self.w

    def Y(self, y):
        return self.t + (1.0 - self._m(y, self.ylim, self.ys)) * self.h

    def clip_on(self, pad=3.0):
        c = self.f.c; c.saveState()
        p = c.beginPath(); p.rect(self.l - pad, self.f.H - self.t - self.h - pad, self.w + 2 * pad, self.h + 2 * pad)
        c.clipPath(p, stroke=0, fill=0)

    def clip_off(self):
        self.f.c.restoreState()

    def frame(self, xticks=None, xtl=None, yticks=None, ytl=None, xlabel=None, ylabel=None, grid="", spines="lb", size=6.5,
              ylabel_dx=None, tickcolor=INK2, minor_x=None, minor_y=None, label_size=7.0):
        f = self.f
        for t in (xticks or []) if "x" in grid else []:
            f.line([(self.X(t), self.t), (self.X(t), self.t + self.h)], GRID, 0.5)
        for t in (yticks or []) if "y" in grid else []:
            f.line([(self.l, self.Y(t)), (self.l + self.w, self.Y(t))], GRID, 0.5)
        if "b" in spines:
            f.line([(self.l, self.t + self.h), (self.l + self.w, self.t + self.h)], AXIS, 0.8)
        if "l" in spines:
            f.line([(self.l, self.t), (self.l, self.t + self.h)], AXIS, 0.8)
        for k, t in enumerate(xticks or []):
            f.line([(self.X(t), self.t + self.h), (self.X(t), self.t + self.h + 2.5)], AXIS, 0.8)
            if xtl is not None:
                f.text(self.X(t), self.t + self.h + 4 + size * 0.75, xtl[k], size, tickcolor, ha="c")
        for t in minor_x or []:
            f.line([(self.X(t), self.t + self.h), (self.X(t), self.t + self.h + 1.5)], AXIS, 0.6)
        for k, t in enumerate(yticks or []):
            f.line([(self.l - 2.5, self.Y(t)), (self.l, self.Y(t))], AXIS, 0.8)
            if ytl is not None:
                f.text(self.l - 4.5, self.Y(t), ytl[k], size, tickcolor, ha="r", va="m")
        if xlabel:
            f.text(self.l + self.w / 2, self.t + self.h + 4 + size * 0.75 + size + 7.5, xlabel, label_size, INK, ha="c")
        if ylabel:
            wlab = max([sw(s, size) for s in (ytl or [""])]) if ytl else 0
            f.text(self.l - 8 - wlab - (ylabel_dx or 0), self.t + self.h / 2, ylabel, label_size, INK, ha="c", rot=90)

    # --- data-space drawing (clipped)
    def hline(self, y, color=INK2, lw=0.8, dash=None, alpha=1.0, clip=True):
        self.clip_on(); self.f.line([(self.l, self.Y(y)), (self.l + self.w, self.Y(y))], color, lw, dash, alpha); self.clip_off()

    def vline(self, x, color=INK2, lw=0.8, dash=None, alpha=1.0):
        self.clip_on(); self.f.line([(self.X(x), self.t), (self.X(x), self.t + self.h)], color, lw, dash, alpha); self.clip_off()

    def vband(self, x0, x1, color=BLUE, alpha=0.15, edge=None, dash=None):
        x0c, x1c = self.X(x0), self.X(x1)
        self.clip_on(); self.f.rect(x0c, self.t, x1c - x0c, self.h, fill=color, alpha=alpha); self.clip_off()
        if edge:
            for x in (x0c, x1c):
                self.clip_on(); self.f.line([(x, self.t), (x, self.t + self.h)], edge, 0.6, dash); self.clip_off()

    def hband(self, y0, y1, color=GREY, alpha=0.2):
        ya, yb = self.Y(y1), self.Y(y0)
        self.clip_on(); self.f.rect(self.l, ya, self.w, yb - ya, fill=color, alpha=alpha); self.clip_off()

    def poly(self, xs, ys, **kw):
        self.clip_on(); self.f.line([(self.X(x), self.Y(y)) for x, y in zip(xs, ys)], **kw); self.clip_off()

    def mark(self, x, y, **kw):
        self.clip_on(); self.f.marker(self.X(x), self.Y(y), **kw); self.clip_off()

    def hspan(self, y, x0, x1, color=INK, lw=1.0, caps=None, cap_h=3.0, dash=None, alpha=1.0):
        """Horizontal interval at data y; caps None, 'bar' (vertical ticks) or 'sq' (square ends)."""
        self.clip_on()
        yy = self.Y(y); a, b = self.X(x0), self.X(x1)
        self.f.line([(a, yy), (b, yy)], color, lw, dash, alpha)
        if caps == "bar":
            for x in (a, b):
                self.f.line([(x, yy - cap_h), (x, yy + cap_h)], color, lw, None, alpha)
        elif caps == "sq":
            for x in (a, b):
                self.f.rect(x - 1.8, yy - 1.8, 3.6, 3.6, fill=color, alpha=alpha)
        self.clip_off()

    def vspan(self, x, y0, y1, color=INK, lw=1.0, caps=None, cap_h=3.0, dash=None, alpha=1.0):
        self.clip_on()
        xx = self.X(x); a, b = self.Y(y0), self.Y(y1)
        self.f.line([(xx, a), (xx, b)], color, lw, dash, alpha)
        if caps == "bar":
            for y in (a, b):
                self.f.line([(xx - cap_h, y), (xx + cap_h, y)], color, lw, None, alpha)
        self.clip_off()

    def label(self, x, y, s, size=6.5, color=INK2, ha="l", va="m", dx=0, dy=0, font="DV", rot=0):
        self.f.text(self.X(x) + dx, self.Y(y) + dy, s, size, color, font, ha, va, rot)


def legend(fig, x, y, items, size=6.5, gap=9.5, handle_w=18, color=INK):
    """items: (kind, style, text); kind 'marker' (style dict for Fig.marker), 'line' (dict: color, lw, dash) or 'span' (dict, with caps)."""
    for k, (kind, st, txt) in enumerate(items):
        yy = y + k * gap
        if kind == "marker":
            fig.marker(x + handle_w / 2, yy, **st)
        elif kind == "line":
            fig.line([(x, yy), (x + handle_w, yy)], st.get("color", INK), st.get("lw", 1.0), st.get("dash"))
        elif kind == "span":
            fig.line([(x, yy), (x + handle_w, yy)], st.get("color", INK), st.get("lw", 1.0), st.get("dash"))
            if st.get("caps") == "sq":
                for xx in (x, x + handle_w):
                    fig.rect(xx - 1.8, yy - 1.8, 3.6, 3.6, fill=st.get("color", INK))
            elif st.get("caps") == "bar":
                for xx in (x, x + handle_w):
                    fig.line([(xx, yy - 3), (xx, yy + 3)], st.get("color", INK), st.get("lw", 1.0))
            if "marker" in st:
                fig.marker(x + handle_w / 2, yy, **st["marker"])
        elif kind == "box":
            fig.rect(x, yy - 3.5, handle_w, 7, fill=st.get("fill"), stroke=st.get("stroke"), alpha=st.get("alpha", 1.0), lw=st.get("lw", 0.6))
        fig.text(x + handle_w + 4, yy, txt, size, color, va="m")
    return len(items) * gap
