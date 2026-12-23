#!/usr/bin/env python3
"""Draw the two-level GeMSLR figure of the README. Usage: make_figure.py <output directory>"""
import sys

THEMES = {
    "light": dict(text="#1f2328", muted="#59636e", b="#2f6fdb", b_text="#ffffff", bzone="#eaf1fd",
                  ef="#cfe0fa", ef_text="#1d3f7c", c="#d9efe3", c_text="#12603b", c_line="#2c9463",
                  lr="#d9572b", arrow="#59636e"),
    "dark": dict(text="#e6edf3", muted="#9198a1", b="#4a86e8", b_text="#ffffff", bzone="#172338",
                 ef="#24406b", ef_text="#c7dcff", c="#17402c", c_text="#9fe3bf", c_line="#3fb27c",
                 lr="#f0784a", arrow="#9198a1"),
}
FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', 'Noto Sans', Helvetica, Arial, sans-serif"


def rect(x, y, w, h, fill, r=3, extra=""):
    return f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" rx="{r:g}" fill="{fill}"{extra}/>'


def text(x, y, s, fill, size=15, weight=400, anchor="middle"):
    return (f'<text x="{x:g}" y="{y:g}" fill="{fill}" font-size="{size}" font-weight="{weight}" '
            f'text-anchor="{anchor}">{s}</text>')


def matrix(x, y, size, nblock, split, t, labels=True, gap=4):
    """2 x 2 block matrix [B F; E C] with nblock diagonal blocks in B"""
    n1 = round((size - gap) * split)
    n2 = size - gap - n1
    out = [rect(x, y, n1, n1, t["bzone"]),
           rect(x + n1 + gap, y, n2, n1, t["ef"]),
           rect(x, y + n1 + gap, n1, n2, t["ef"]),
           rect(x + n1 + gap, y + n1 + gap, n2, n2, t["c"], extra=f' stroke="{t["c_line"]}" stroke-width="1.5"')]
    step = n1 / nblock
    for i in range(nblock):
        out.append(rect(x + i * step, y + i * step, step, step, t["b"]))
    if labels:
        base = 6
        out.append(text(x + step / 2, y + (nblock - .5) * step + base, "B", t["b"], 18, 600))
        out.append(text(x + n1 + gap + n2 / 2, y + n1 / 2 + base, "F", t["ef_text"], 18, 600))
        out.append(text(x + n1 / 2, y + n1 + gap + n2 / 2 + base, "E", t["ef_text"], 18, 600))
        out.append(text(x + n1 + gap + n2 / 2, y + n1 + gap + n2 / 2 + base, "C", t["c_text"], 18, 600))
    return out


def figure(t):
    w, h = 880, 330
    size, top = 208, 40
    left, right = 16, w - 16 - size
    low, lx, ly = 116, 322, 172
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" role="img" '
           f'font-family="{FONT}">',
           '<title>Two levels of GeMSLR</title>',
           '<desc>The upper level matrix has the blocks B, F, E and C, where B is block diagonal. The forward sweep '
           'goes to the lower level, which solves with C and a low-rank correction. The backward sweep goes back to '
           'the upper level.</desc>',
           f'<defs><marker id="a" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" '
           f'orient="auto-start-reverse"><path d="M1 1 9 5 1 9z" fill="{t["arrow"]}"/></marker></defs>']
    for x in (left, right):
        out.append(text(x + size / 2, top - 14, "Upper level", t["text"], 16, 600))
        out += matrix(x, top, size, 3, .62, t)

    # lower level: C, split in the same way, and W H W^H
    out.append(rect(lx - 7, ly - 7, low + 14, low + 14, "none", 7,
                    f' stroke="{t["c_line"]}" stroke-width="1.5"'))
    out += matrix(lx, ly, low, 2, .72, t, labels=False, gap=3)
    out.append(text(lx + low / 2, ly - 16, "C", t["c_text"], 18, 600))
    px = lx + low + 28
    out.append(text(px, ly + low / 2 + 7, "+", t["muted"], 22))
    k, gx = 16, px + 22
    out += [rect(gx, ly, k, low, t["lr"]), rect(gx + k + 5, ly, k, k, t["lr"]),
            rect(gx + 2 * k + 10, ly, low * .7, k, t["lr"])]
    out.append(text(gx + 2 * k + 10, ly + 46, "Low-rank", t["lr"], 15, 600, "start"))
    out.append(text(gx + 2 * k + 10, ly + 65, "correction", t["lr"], 15, 600, "start"))
    out.append(text(w / 2, h - 10, "Lower level", t["text"], 16, 600))

    # sweeps
    line = f'fill="none" stroke="{t["arrow"]}" stroke-width="2" stroke-linecap="round" marker-end="url(#a)"'
    x0, x1, y0, y1 = left + size + 16, lx + low / 2 - 26, 92, ly - 20
    out.append(f'<path d="M{x0} {y0}C{x0 + 70} {y0} {x1} {y0} {x1} {y1}" {line}/>')
    out.append(f'<path d="M{w - x1} {y1}C{w - x1} {y0} {w - x0 - 70} {y0} {w - x0} {y0}" {line}/>')
    out.append(text((x0 + x1) / 2 + 6, y0 - 14, "Forward", t["text"], 15))
    out.append(text(w - (x0 + x1) / 2 - 6, y0 - 14, "Backward", t["text"], 15))
    out.append("</svg>")
    return "\n".join(out) + "\n"


for name, theme in THEMES.items():
    with open(f"{sys.argv[1]}/gemslr-{name}.svg", "w") as f:
        f.write(figure(theme))
