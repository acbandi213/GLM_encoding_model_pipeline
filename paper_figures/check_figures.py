"""Check the panel SVGs of a figure against its .ai layout and the paper style (paper_style.py).

    python check_figures.py figure_4              # report
    python check_figures.py figure_4 --render     # + figures/figure_4/check/figure_4_vs_ai.png (.ai page | assembled page)

Per panel (every SVG part listed in layouts/<figure>.json):
  * placement  the scale figure_layout.assemble uses (should be 1.0; panels drawn with paper_style.panel_fig are 'fixed')
  * size       fixed panels: the SVG is exactly the canvas
  * axes       fixed panels: every .ai plot area has a matplotlib axes within AXES_TOL pt of it on the page
  * fonts      every text at its printed size >= FS_MIN, Arial only (math text that fell back to DejaVu is flagged)
  * lines      tick length / width and spine width as in paper_style
  * overlap    text of this panel that runs into another panel's plot areas or text (estimated from Arial glyph widths)
  * letter     the panel letter overlapping this panel's text
Exit status 1 when anything is flagged.  Only the standard library, lxml and matplotlib are needed; --render uses macOS
Quick Look (qlmanage) for the assembled page and PyMuPDF for the .ai page.
"""
import argparse
import glob
import math
import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import figure_layout as FL                     # noqa: E402
import paper_style as PS                       # noqa: E402

AXES_TOL = 1.0                                 # pt
LINE_TOL = 0.05                                # pt
SVG = '{%s}' % FL.SVG_NS


# ── geometry helpers ───────────────────────────────────────────────────────────────────────────────────────────────
def _parse_transform(s):
    """Affine (a, b, c, d, e, f) of an SVG transform attribute (translate / rotate / scale / matrix)."""
    M = (1, 0, 0, 1, 0, 0)
    for name, args in re.findall(r'(\w+)\s*\(([^)]*)\)', s or ''):
        v = [float(x) for x in re.split(r'[\s,]+', args.strip()) if x]
        if name == 'translate':
            T = (1, 0, 0, 1, v[0], v[1] if len(v) > 1 else 0)
        elif name == 'scale':
            T = (v[0], 0, 0, v[1] if len(v) > 1 else v[0], 0, 0)
        elif name == 'rotate':
            a = math.radians(v[0]); c, s_ = math.cos(a), math.sin(a)
            cx, cy = (v[1], v[2]) if len(v) == 3 else (0, 0)
            T = (c, s_, -s_, c, cx - c * cx + s_ * cy, cy - s_ * cx - c * cy)
        elif name == 'matrix':
            T = tuple(v)
        else:
            continue
        M = _mul(M, T)
    return M


def _mul(A, B):
    a, b, c, d, e, f = A
    g, h, i, j, k, l = B
    return (a * g + c * h, b * g + d * h, a * i + c * j, b * i + d * j, a * k + c * l + e, b * k + d * l + f)


def _apply(M, x, y):
    return M[0] * x + M[2] * y + M[4], M[1] * x + M[3] * y + M[5]


def _ctm(el):
    """Product of the transforms of an element and its ancestors."""
    chain = []
    while el is not None and el.tag != SVG + 'svg':
        chain.append(el.get('transform'))
        el = el.getparent()
    M = (1, 0, 0, 1, 0, 0)
    for t in reversed(chain):
        M = _mul(M, _parse_transform(t))
    return M


_WIDTH_CACHE = {}


def _text_width(s, size):
    """Width in pt of a string in Arial at a font size (matplotlib's text layout)."""
    key = (s, round(size, 2))
    if key not in _WIDTH_CACHE:
        from matplotlib.textpath import TextPath
        from matplotlib.font_manager import FontProperties
        try:
            ext = TextPath((0, 0), s, size=size, prop=FontProperties(family='Arial')).get_extents()
            _WIDTH_CACHE[key] = ext.width if s.strip() else 0.0
        except Exception:
            _WIDTH_CACHE[key] = 0.5 * size * len(s)
    return _WIDTH_CACHE[key]


def _font(style):
    """(size, family, weight) from a matplotlib SVG style string."""
    m = re.search(r'font:\s*([^;]*)', style or '')
    if not m:
        sz = re.search(r'font-size:\s*([\d.]+)', style or '')
        fam = re.search(r'font-family:\s*([^;]+)', style or '')
        return (float(sz.group(1)) if sz else None, fam.group(1).strip() if fam else '', '')
    f = m.group(1)
    sz = re.search(r'([\d.]+)px', f)
    fam = f[sz.end():].strip() if sz else f
    return (float(sz.group(1)) if sz else None, fam.strip(), 'bold' if re.search(r'\b(700|bold)\b', f) else '')


def texts(root):
    """Every text element: string, font size, families, anchor point and estimated bbox, in the SVG's own pt."""
    vb, (W, H) = FL.svg_geometry(root)
    k = W / vb[2]
    out = []
    for t in root.iter(SVG + 'text'):
        s = ' '.join(''.join(t.itertext()).split())
        if not s.strip():
            continue
        size, fam, weight = _font(t.get('style'))
        fams, sizes = {fam} if fam else set(), [size] if size else []
        glyph_x = []                                   # math text: tspans with one x per glyph (no anchor)
        for ts in t.iter(SVG + 'tspan'):
            sz, fm, _ = _font(ts.get('style'))
            if sz:
                sizes.append(sz)
            if fm:
                fams.add(fm)
            xs = [float(v) for v in (ts.get('x') or '').split()]
            txt = ts.text or ''
            if xs and txt:
                glyph_x += [xs[0], xs[-1] + _text_width(txt[len(xs) - 1:] or txt[-1], sz or size)]
        min_size = min(sizes) if sizes else 0
        size = max(sizes) if sizes else 0
        anchor = re.search(r'text-anchor:\s*(\w+)', t.get('style') or '')
        anchor = anchor.group(1) if anchor else 'start'
        x, y = float(t.get('x') or 0), float(t.get('y') or 0)
        if glyph_x:
            x0, w = x + min(glyph_x), max(glyph_x) - min(glyph_x)
        else:
            w = _text_width(s, size)
            x0 = {'start': x, 'middle': x - w / 2, 'end': x - w}.get(anchor, x)
        M = _ctm(t)
        corners = [_apply(M, px, py) for px in (x0, x0 + w) for py in (y - 0.72 * size, y + 0.2 * size)]
        xs, ys = [c[0] * k for c in corners], [c[1] * k for c in corners]
        out.append(dict(text=s.strip(), size=size * k, min_size=min_size * k, families=fams, weight=weight,
                        bbox=[min(xs), min(ys), max(xs), max(ys)]))
    return out


def tick_marks(root):
    """{(length, width)} of matplotlib's tick-marker definitions."""
    out = set()
    for p in root.iter(SVG + 'path'):
        if re.match(r'm[0-9a-f]+$', p.get('id') or '') and re.fullmatch(r'\s*M\s*0\s+0\s*L\s*[-\d.]+\s+[-\d.]+\s*', p.get('d') or ''):
            L = max(abs(float(v)) for v in re.findall(r'[-\d.]+', p.get('d')))
            w = re.search(r'stroke-width:\s*([\d.]+)', p.get('style') or '')
            out.add((round(L, 2), round(float(w.group(1)), 2) if w else None))
    return out


def spine_widths(root):
    out = set()
    for g in root.iter(SVG + 'g'):
        if (g.get('id') or '').startswith('patch_') and g.get('id') != 'patch_1':
            for p in g.iter(SVG + 'path'):
                st = p.get('style') or ''
                if re.search(r'fill:\s*none', st) and 'stroke-linecap: square' in st:
                    w = re.search(r'stroke-width:\s*([\d.]+)', st)
                    if w:
                        out.add(round(float(w.group(1)), 2))
    return out


def _overlap(a, b, pad=0.0):
    return a[0] < b[2] - pad and b[0] < a[2] - pad and a[1] < b[3] - pad and b[1] < a[3] - pad


# ── one figure ─────────────────────────────────────────────────────────────────────────────────────────────────────
def check(figure, verbose=True):
    L = FL.load_layout(figure)
    panel_dir = os.path.join(FL.FIG_DIR, figure)
    issues, rows, placed = [], [], []           # placed: (letter, page text bboxes, page plot areas)
    for letter in sorted(L['panels']):
        P = L['panels'][letter]
        if P.get('kind', 'svg') != 'svg':
            continue
        for part in P.get('parts', []):
            hits = sorted(glob.glob(os.path.join(panel_dir, part['file'])))
            if not hits:
                issues.append((letter, 'missing', part['file']))
                continue
            root = FL.read_svg(hits[0])
            vb, (W, H) = FL.svg_geometry(root)
            box = part['box']
            s = box[2] / W if box[2] else 1.0
            if part.get('fixed') or abs(s - 1) <= FL.SNAP:
                s = 1.0
            name = os.path.basename(hits[0])
            msg = []
            if s != 1.0:
                msg.append('placed at %.3f' % s)
            if part.get('fixed') and (abs(W - box[2]) > 0.5 or abs(H - box[3]) > 0.5):
                msg.append('size %.1f x %.1f, canvas %.1f x %.1f' % (W, H, box[2], box[3]))
            # plot areas
            ax_page = [[box[0] + r[0] * s, box[1] + r[1] * s, box[0] + r[2] * s, box[1] + r[3] * s]
                       for k_, r in FL.white_rects(root) if k_ == 'axes']
            target_axes = part.get('axes', P.get('axes'))
            if part.get('fixed') and target_axes and ax_page:     # (axes drawn without a background cannot be checked)
                for x, y, w, h in target_axes:
                    d = min((max(abs(a[0] - x), abs(a[1] - y), abs(a[2] - x - w), abs(a[3] - y - h)) for a in ax_page), default=None)
                    if d is None or d > AXES_TOL:
                        msg.append('plot area %s off by %s pt' % ([x, y, w, h], 'n/a' if d is None else '%.1f' % d))
            # fonts
            T = texts(root)
            if part.get('drop_labels'):                 # the SVG's own panel letters are removed by assemble
                T = [t for t in T if not (len(t['text']) == 1 and t['text'].islower() and t['weight'] == 'bold')]
            small = sorted({round(t['min_size'] * s, 2) for t in T if t['min_size'] * s < PS.FS_MIN - 1e-6})
            if small:
                ex = [t['text'][:18] for t in T if t['min_size'] * s < PS.FS_MIN - 1e-6][:3]
                msg.append('text < %g pt: %s (e.g. %s)' % (PS.FS_MIN, small, ex))
            fams = {f for t in T for f in t['families']}
            bad = sorted(f for f in fams if 'Arial' not in f)
            if bad:
                msg.append('fonts %s' % bad)
            sizes = sorted({round(v * s, 2) for t in T for v in (t['size'], t['min_size'])})
            # lines
            tk = {(round(l * s, 2), round(w * s, 2) if w else None) for l, w in tick_marks(root)}
            if any(abs(l - PS.TICK_LEN) > LINE_TOL or (w is not None and abs(w - PS.TICK_W) > LINE_TOL) for l, w in tk):
                msg.append('ticks %s (style %g / %g)' % (sorted(tk), PS.TICK_LEN, PS.TICK_W))
            sp = {round(w * s, 2) for w in spine_widths(root)}
            if any(abs(w - PS.SPINE_W) > LINE_TOL for w in sp):
                msg.append('spines %s (style %g)' % (sorted(sp), PS.SPINE_W))
            tb = [[box[0] + t['bbox'][0] * s, box[1] + t['bbox'][1] * s, box[0] + t['bbox'][2] * s, box[1] + t['bbox'][3] * s, t['text']]
                  for t in T]
            if part.get('fixed'):
                cx0, cy0, cx1, cy1 = box[0], box[1], box[0] + box[2], box[1] + box[3]
                out = [b[4][:18] for b in tb if b[0] < cx0 - 0.5 or b[1] < cy0 - 0.5 or b[2] > cx1 + 0.5 or b[3] > cy1 + 0.5]
                if out:
                    msg.append('text outside the canvas: %s' % out[:4])
            placed.append((letter, tb, ax_page))
            rows.append((letter, name, s, sizes, msg))
            issues += [(letter, name, m) for m in msg]
    # overlaps between panels and with the panel letters
    letters = {t: L['panels'][t]['label'] for t in L['panels']}
    for i, (la, tba, axa) in enumerate(placed):
        for lb, tbb, axb in placed[i + 1:]:
            if la == lb:
                continue
            hit = ['%s: %s' % (la, a[4][:18]) for a in tba if any(_overlap(a, b, .3) for b in tbb + [r + [''] for r in axb])]
            hit += ['%s: %s' % (lb, b[4][:18]) for b in tbb if any(_overlap(b, a, .3) for a in [r + [''] for r in axa])]
            if hit:
                issues.append((la + '/' + lb, 'overlap', 'text running into the other panel: %s' % hit[:4]))
        for t, lab in letters.items():
            lb = [lab['x'], lab['y'], lab['x'] + 0.6 * lab['size'], lab['origin'][1] + 0.2 * lab['size']]
            hit = [a[4][:18] for a in tba if _overlap(a, lb, .3)]
            if hit:
                issues.append((la, 'letter %s' % t, 'panel letter overlaps %s' % hit[:3]))
    if verbose:
        print('%s: %d panel SVGs checked' % (figure, len(rows)))
        for letter, name, s, sizes, msg in rows:
            print('   %s  %-44s scale %.3f  text pt %s' % (letter, name[:44], s, sizes))
            for m in msg:
                print('        !! ' + m)
        for a, b, m in issues:
            if b in ('overlap',) or b.startswith('letter') or b == 'missing':
                print('   %s  !! %s %s' % (a, b, m))
        print('   %s' % ('OK' if not issues else '%d issue(s)' % len(issues)))
    return issues


# ── rendering ──────────────────────────────────────────────────────────────────────────────────────────────────────
def render(figure, dpi=110):
    """figures/<figure>/check/<figure>_vs_ai.png: the .ai page (left) next to the assembled page (right)."""
    import fitz
    from PIL import Image, ImageChops
    sys.path.insert(0, os.path.join(HERE, 'layouts'))
    import extract_layouts as EX
    out_dir = os.path.join(FL.FIG_DIR, figure, 'check')
    os.makedirs(out_dir, exist_ok=True)
    full = FL.assemble(figure, out=os.path.join(out_dir, figure + '_full.svg'), verbose=False)
    W, H = 612, 792
    side = int(round(H * dpi / 72))
    with tempfile.TemporaryDirectory() as tmp:
        # Quick Look draws square thumbnails: wrap the page in a square canvas so none of it is cut off
        sq = os.path.join(tmp, 'page.svg')
        with open(full) as f:
            body = f.read().split('?>', 1)[-1]
        body = body.replace('width="%gpt" height="%gpt"' % (W, H), 'width="%g" height="%g"' % (W, H), 1)   # pt -> user units
        with open(sq, 'w') as f:
            f.write('<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" viewBox="0 0 %d %d">'
                    '<rect width="%d" height="%d" fill="white"/>%s</svg>' % (H, H, H, H, H, H, body))
        subprocess.run(['qlmanage', '-t', '-s', str(side), '-o', tmp, sq], capture_output=True)
        B = Image.open(os.path.join(tmp, 'page.svg.png')).convert('RGB').crop((0, 0, int(W * dpi / 72), side))
    ai = []
    if figure in EX.FIGURES:
        pdf, pno, _, _ = EX.FIGURES[figure]
        pm = fitz.open(pdf)[pno].get_pixmap(dpi=dpi)
        ai = [Image.frombytes('RGB', (pm.width, pm.height), pm.samples)]
    ims = ai + [B.resize(ai[0].size) if ai else B]
    bb = [ImageChops.difference(im, Image.new('RGB', im.size, 'white')).getbbox() or (0, 0) + im.size for im in ims]
    crop = (max(min(b[0] for b in bb) - 8, 0), max(min(b[1] for b in bb) - 8, 0),
            max(b[2] for b in bb) + 8, max(b[3] for b in bb) + 8)
    ims = [im.crop(crop) for im in ims]
    C = Image.new('RGB', (sum(im.width for im in ims) + 12 * (len(ims) - 1), ims[0].height), (150, 150, 150))
    x = 0
    for im in ims:
        C.paste(im, (x, 0))
        x += im.width + 12
    path = os.path.join(out_dir, figure + '_vs_ai.png')
    C.save(path)
    print('wrote', path)
    return path


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('figures', nargs='+')
    ap.add_argument('--render', action='store_true')
    a = ap.parse_args()
    n = 0
    for f in a.figures:
        n += len(check(f))
        if a.render:
            render(f)
    sys.exit(1 if n else 0)
