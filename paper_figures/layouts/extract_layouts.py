"""Read the v4 .ai figure pages (exported PDFs) and write one editable layout JSON per figure.

    python layouts/extract_layouts.py            # writes the JSONs that do not exist yet
    python layouts/extract_layouts.py --force    # overwrites them (hand edits are lost, HAND_FIXES below are re-applied)
    python layouts/extract_layouts.py --dry-run  # print the assignment, write nothing
    python layouts/extract_layouts.py --axes figure_4   # add the .ai plot areas + a fixed canvas per panel to the
                                                        # existing JSON (panels then drawn with paper_style.panel_fig)

What it does, per page (612 x 792 pt):
1. panel letters = single lowercase Arial-Bold spans >= 11 pt (their top-left and baseline are stored);
2. figure-wide extras = long horizontal rules (> 150 pt) and the short text sitting on them ('Mouse', 'Monkey');
3. every other drawing / text span / image is given to the nearest letter that sits above-left of it
   (score = dy + 0.5 dx), and the union of a letter's elements is its visible 'content' box (white fills are ignored:
   they are invisible on the page);
4. for each panel SVG the notebook writes (``<prefix>_<letter>_*.svg``) the placement box is found by matching the
   SVG's white figure / axes patches (matplotlib draws them) to the white rectangles that survived the paste into
   Illustrator: an exact figure-patch match first, then the transform that lines up the most axes, and as a last
   resort the visible content box padded by matplotlib's 0.1-inch tight-bbox margin;
5. HAND_FIXES (below) are applied last -- they are the corrections made after comparing the rendered pages by eye.

The JSON is meant to be edited by hand afterwards (see figure_layout.py for the field meanings).
"""
import argparse
import glob
import json
import os
import re
import sys

import fitz

HERE = os.path.dirname(os.path.abspath(__file__))
PF = os.path.dirname(HERE)
sys.path.insert(0, PF)
import figure_layout as FL  # noqa: E402

AI_DIR = '/Users/akhilbandi/Documents/Portfolio/runyan lab/Context Project/Nature/Figures/'
MAIN = AI_DIR + 'Generalization_main_figures_v4.pdf'
SUPP = AI_DIR + 'Generalization_supp_figures_v4.pdf'
TIGHT_PAD = 7.2                                   # matplotlib bbox_inches='tight' default pad (0.1 in)

# figure -> (pdf, page index, file prefix, schematic letters (from paper_figures/README.md))
FIGURES = {
    'figure_1': (MAIN, 0, 'fig1', 'abcd'),
    'figure_2': (MAIN, 1, 'fig2', 'ab'),
    'figure_3': (MAIN, 2, 'fig3', 'ab'),
    'figure_4': (MAIN, 3, 'fig4', 'abcd'),
    'figure_5': (MAIN, 4, 'fig5', 'a'),
    'figure_s1': (SUPP, 0, 'figs1', ''),
    'figure_s2': (SUPP, 1, 'figs2', ''),
    'figure_s3': (SUPP, 2, 'figs3', ''),
    'figure_s4': (SUPP, 3, 'figs4', ''),
    'figure_s5': (SUPP, 4, 'figs5', 'a'),
    'figure_s6': (SUPP, 6, 'figs6', 'a'),                   # conflict task: page 7 of the v4 supplement
    'extra_noise_correlations': (SUPP, 5, 'extra_nc', ''),  # was Figure S6: page 6 of the v4 supplement
    # Figures S7 and S8 (the two RNN supplements) were one page (page 8) in v4: their layouts are written from the
    # notebook's own page SVG by whole_layout(), not extracted -- do not --force them. extra_analysis_windows and
    # extra_pursuit_step have hand layouts (no .ai page).
}

# Assignment overrides after looking at the rendered pages: an element whose centre lies in one of these boxes
# ([x0, y0, x1, y1] in pt, page coordinates) belongs to that letter whatever the nearest-letter rule says.
HAND_REGIONS = {
    # Figure S3: the bottom rows of the GLM schematics a and f ('Outcome', 'Movement direction') sit level with the
    # letters b and g and were given to them.
    'figure_s3': {'a': [85, 95, 345, 208], 'f': [85, 390, 345, 503]},
}

# Corrections after looking at the rendered pages (applied on top of the automatic result).
#   'parts' replaces the automatic part list; 'content' replaces the visible box; 'whole' = one SVG for the whole figure.
HAND_FIXES = {
    # Figure 2 h: the .ai slot is 13 % larger than the notebook SVG; keep the notebook size like its twin panel d.
    'figure_2': {'h': {'scale': 1.0}},
    # Figure S3: the notebook's b, c and h are laid out differently from the .ai (b 359 pt wide vs a 230-pt slot;
    # c and h are 2 x 2 grids 234 pt tall vs 2 x 3 rows of ~95 pt); shrink them into the .ai slot so the page keeps
    # the .ai layout -- the scale is reported, the notebook layout needs changing (a, f, e, g fit automatically).
    'figure_s3': {'b': {'scale': 'fit'}, 'c': {'scale': 'fit'}, 'h': {'scale': 'fit'}},
    # Figure S8: the notebook draws the complete figure (figs8.svg, letters at 8 pt) and the .ai page is that SVG
    # placed 1:1 (its axes patches sit 37.5 / 67.35 pt from the SVG's).  The letters are redrawn at the .ai's 12 pt
    # at the SVG's own letter positions (the current SVG's lower rows sit lower than in the .ai), and the SVG's own
    # letters are dropped.
    # (v4 Figure S8, now S7 + S8, used {'whole': {'file': 'figs8.svg', 'drop_labels': True, 'labels_from_svg': True}}; see whole_layout)
}


# ── page reading ───────────────────────────────────────────────────────────────────────────────────────────────────
def _r(v, nd=2):
    return [round(float(x), nd) for x in v]


def is_label(s):
    t = s['text'].strip()
    return len(t) == 1 and t.islower() and 'Bold' in s['font'] and s['size'] >= 11


def read_page(page):
    spans = [s for b in page.get_text('dict')['blocks'] for l in b.get('lines', []) for s in l['spans'] if s['text'].strip()]
    labels = {}
    for s in spans:
        if is_label(s):
            t = s['text'].strip()
            if t in labels:
                print('   duplicate letter', t, 'ignored at', _r(s['bbox'], 1))
                continue
            labels[t] = dict(text=t, x=round(s['bbox'][0], 2), y=round(s['bbox'][1], 2), origin=_r(s['origin']),
                             size=round(s['size'], 2), font=s['font'])
    texts = [s for s in spans if not is_label(s)]
    whites, rules, draws = [], [], []
    for d in page.get_drawings():
        r = d['rect']
        if r.width > 550 and r.height > 700:
            continue                                                 # artboard background
        if d['type'] == 'f' and d.get('fill') and min(d['fill']) > 0.99:
            if r.width > 5 and r.height > 5:
                whites.append(fitz.Rect(r))
            continue
        if d['type'] == 's' and r.width > 50 and r.height < 2.5 and len(d['items']) == 1:
            rules.append(dict(x0=round(r.x0, 2), x1=round(r.x1, 2), y=round((r.y0 + r.y1) / 2, 2),
                              width=round(d.get('width') or 1.0, 2), color=FL._hex(d.get('color') or (0, 0, 0)), rect=fitz.Rect(r)))
            continue
        draws.append(fitz.Rect(r))
    images = [fitz.Rect(i['bbox']) for i in page.get_image_info()]
    return labels, texts, whites, rules, draws, images


def split_headers(texts, rules, draws):
    """Section dividers: a short word ('Mouse', 'Monkey') between two horizontal rules at its height, one ending
    just before it and one starting just after it, each > 70 pt long.  Returns (extra text, extra rules, other text);
    rules that are not part of a divider go back to the panel drawings."""
    head, used, rest = [], set(), []
    for s in texts:
        b = fitz.Rect(s['bbox'])
        cy = (b.y0 + b.y1) / 2
        words = s['text'].strip()
        if s['size'] > 9 or len(words.split()) > 3 or sum(c.isalpha() for c in words) < 3 or b.width < b.height:
            rest.append(s)
            continue
        near = [(i, r) for i, r in enumerate(rules) if abs(r['y'] - cy) < 6 and r['x1'] - r['x0'] > 70]
        left = [i for i, r in near if b.x0 - 25 <= r['x1'] <= b.x0 + 2]
        right = [i for i, r in near if b.x1 - 2 <= r['x0'] <= b.x1 + 25]
        if left and right:
            used.update(left + right)
            head.append(dict(text=words, origin=_r(s['origin']), size=round(s['size'], 2),
                             bold='Bold' in s['font'], color='#%06x' % s['color'], font=s['font']))
        else:
            rest.append(s)
    extra_rules = [{k: v for k, v in r.items() if k != 'rect'} for i, r in enumerate(rules) if i in used]
    draws.extend(r['rect'] for i, r in enumerate(rules) if i not in used)
    return head, extra_rules, rest


def assign(rect, labels, regions=None, xtol=10.0, ytol=3.0):
    """Letter of the panel an element belongs to: the nearest letter that sits above-left of the element's centre
    (score = dy + 0.5 dx; the centre may lie up to 10 pt left of the letter, so rotated y-axis titles stay with it).
    ``regions`` ({letter: [x0, y0, x1, y1]}, from HAND_REGIONS) override this for elements centred inside them."""
    cx, cy = (rect.x0 + rect.x1) / 2, (rect.y0 + rect.y1) / 2
    for t, R in (regions or {}).items():
        if R[0] <= cx <= R[2] and R[1] <= cy <= R[3]:
            return t
    best, score = None, None
    for t, L in labels.items():
        dx, dy = cx - L['x'], cy - L['y']
        if dx < -xtol or dy < -ytol:
            continue
        sc = max(dy, 0) + 0.5 * max(dx, 0)
        if score is None or sc < score:
            best, score = t, sc
    return best


# ── matching panel SVGs to the page ────────────────────────────────────────────────────────────────────────────────
def _overlap(r, content):
    if not content:
        return 0.0
    i = fitz.Rect(r) & fitz.Rect(content)
    return 0.0 if i.is_empty else i.width * i.height


def match_svg(path, whites, content):
    """Placement box [x, y, w, h] of a panel SVG (its top-left and size on the page) and how it was found."""
    root = FL.read_svg(path)
    vb, (W, H) = FL.svg_geometry(root)
    sx_v, sy_v = W / vb[2], H / vb[3]                                  # viewBox units -> pt (1 for matplotlib)
    rects = [(k, [r[0] * sx_v, r[1] * sy_v, r[2] * sx_v, r[3] * sy_v]) for k, r in FL.white_rects(root)]
    near = [w for w in whites if _overlap(w, content) > 0] if content else whites
    # 1. the SVG's own figure patch (white background) survived the paste at the same size (step 3 takes the same aspect ratio when
    #    the panel was scaled in Illustrator); the frame overlapping this panel's content most wins
    hits = []
    for w in near:
        s1, s2 = w.width / W, w.height / H
        if abs(s1 - 1) * W < 1.0 and abs(s2 - 1) * H < 1.0:
            hits.append((1, _overlap(w, content), w, 1.0))
        elif 0.4 < s1 < 1.6 and abs(s1 - s2) < 0.05 * s1 and min(w.width, w.height) > 30:
            hits.append((0, _overlap(w, content), w, min(s1, s2)))     # aspect within 5 %: fit inside the frame
    exact = [h for h in hits if h[0]]
    if exact:
        w = max(exact, key=lambda h: h[1])[2]
        return [w.x0, w.y0, W, H], 'figure patch'
    # 2. axes patches with the same size as on the page (scale 1 within 3 %): the shift that lines up the most axes
    axes = [r for k, r in rects if k == 'axes']
    best = None
    for a in axes:
        aw, ah = a[2] - a[0], a[3] - a[1]
        for w in near:
            s1, s2 = w.width / aw, w.height / ah
            if abs(s1 - 1) > 0.03 or abs(s2 - 1) > 0.03:
                continue
            ox, oy = w.x0 - a[0], w.y0 - a[1]
            n = sum(any(abs(ox + b[0] - v.x0) < 1.5 and abs(oy + b[1] - v.y0) < 1.5 and
                        abs((b[2] - b[0]) - v.width) < 1.5 for v in near) for b in axes)
            box = [ox, oy, W, H]
            key = (n, _overlap(fitz.Rect(ox, oy, ox + W, oy + H), content))
            if best is None or key > best[0]:
                best = (key, box, n)
    if best:
        return best[1], 'axes (%d of %d matched)' % (best[2], len(axes))
    # 3. (continued) the figure patch scaled in Illustrator
    if hits:
        _, _, w, s = max(hits, key=lambda h: h[1])
        return [w.x0, w.y0, W * s, H * s], '.ai frame with the same aspect ratio, %.3f x this SVG' % s
    # 4. the visible content on the page padded by matplotlib's tight-bbox margin; scale 1 when the width or the
    #    height agrees within the snap tolerance (a notebook panel that only got wider or taller keeps its fonts),
    #    otherwise the scale that fits it into the .ai box
    if content:
        x0, y0, x1, y1 = content
        sw = (x1 - x0) / max(W - 2 * TIGHT_PAD, 1)
        sh = (y1 - y0) / max(H - 2 * TIGHT_PAD, 1)
        s = 1.0 if min(abs(sw - 1), abs(sh - 1)) <= FL.SNAP else min(sw, sh)
        how = 'content + tight pad (width ratio %.2f, height ratio %.2f)' % (sw, sh)
        return [x0 - TIGHT_PAD * s, y0 - TIGHT_PAD * s, W * s, H * s], how
    return None, 'unmatched'


# ── plot areas (for panels drawn at their .ai size) ────────────────────────────────────────────────────────────────
# canvas = union of the panel's plot areas padded by these margins (pt): room for tick labels and axis labels on the left
# and bottom.  Per-panel overrides in CANVAS_MARGINS[figure][letter].
MARGINS = dict(left=34, right=10, top=16, bottom=24)          # Figure 4 was converted with 30 / 8 / 8 / 22
CANVAS_MARGINS = {
    # Figure 4 e, k: the x label is wider than the 85-pt plot area
    'figure_4': {'e': dict(right=16), 'k': dict(right=16)},
}


def spine_segments(page):
    """Solid straight axis-like lines on the page: vertical (x, y0, y1) and horizontal (x0, x1, y), longer than 15 pt."""
    V, H = [], []
    for d in page.get_drawings():
        if d['type'] not in ('s', 'fs') or str(d.get('dashes')) not in ('None', '[] 0'):
            continue
        for it in d['items']:
            if it[0] != 'l':
                continue
            p, q = it[1], it[2]
            if abs(p.x - q.x) < 0.3 and abs(p.y - q.y) > 15:
                V.append((p.x, min(p.y, q.y), max(p.y, q.y)))
            elif abs(p.y - q.y) < 0.3 and abs(p.x - q.x) > 15:
                H.append((min(p.x, q.x), max(p.x, q.x), p.y))
    return V, H


def page_corners(V, H, tol=0.6, gap=6.0):
    """Plot areas of open-spine axes: a left spine and a bottom spine that meet in a corner (or nearly, for offset spines).
    Returns [[x, y, w, h], ...] in page pt."""
    out = set()
    for vx, vy0, vy1 in V:
        for hx0, hx1, hy in H:
            if -tol <= hx0 - vx <= gap and -tol <= hy - vy1 <= gap:
                out.add((round(hx0, 1), round(vy0, 1), round(hx1 - hx0, 1), round(vy1 - vy0, 1)))
    return [list(r) for r in out]


def plot_areas(page, content, tol=0.6):
    """Plot areas whose corner lies inside a panel's content box (± 8 pt), sorted top to bottom, left to right."""
    x, y, w, h = content
    C = fitz.Rect(x - 8, y - 8, x + w + 8, y + h + 8)
    rects = [r for r in page_corners(*spine_segments(page), tol=tol) if C.contains(fitz.Point(r[0], r[1] + r[3]))]
    return sorted(rects, key=lambda r: (round(r[1] / 10), r[0]))


def _iou(a, b):
    ix = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    i = ix * iy
    return i / (a[2] * a[3] + b[2] * b[3] - i) if i else 0.0


def derive_axes(page, P, panel_dir):
    """The panel's plot areas on the .ai page, in the order the notebook SVG draws its axes.

    The notebook's axes (white axes patches of the current panel SVG) are mapped onto the page with the part's current
    placement box (which was matched to the .ai paste).  Then the .ai wins wherever it shows something:
      1. a .ai plot area (spine corner) overlapping a mapped axes replaces it;
      2. axes without a corner on the .ai are shifted by the median offset of the replaced ones, and take the new
         y / height (x / width) of a replaced axes that shared their row (column) in the notebook;
      3. a .ai left spine at an axes' left edge sets its y / height (axes without a bottom spine).
    Returns (rects, how) or (None, reason)."""
    mapped = []
    for part in P.get('parts', []):
        hits = sorted(glob.glob(os.path.join(panel_dir, part['file'])))
        if not hits:
            continue
        root = FL.read_svg(hits[0])
        vb, (W, H) = FL.svg_geometry(root)
        k = W / vb[2]
        box = part['box']
        s = box[2] / W if box[2] else 1.0
        if part.get('fixed') or abs(s - 1) <= FL.SNAP:
            s = 1.0
        mapped += [[box[0] + r[0] * k * s, box[1] + r[1] * k * s, (r[2] - r[0]) * k * s, (r[3] - r[1]) * k * s]
                   for kind, r in FL.white_rects(root) if kind == 'axes']
    if not mapped:
        return None, 'no axes in the notebook SVG'
    Vs, Hs = spine_segments(page)
    ai = page_corners(Vs, Hs)
    new, src = [None] * len(mapped), [''] * len(mapped)
    for i, m in enumerate(mapped):
        best = max(ai, key=lambda r: _iou(r, m), default=None)
        if best is not None and _iou(best, m) > 0.3:
            new[i], src[i] = list(best), 'ai'
    rep = [i for i in range(len(mapped)) if new[i]]
    dx = sorted(new[i][0] - mapped[i][0] for i in rep)[len(rep) // 2] if rep else 0.0
    dy = sorted(new[i][1] - mapped[i][1] for i in rep)[len(rep) // 2] if rep else 0.0
    for i, m in enumerate(mapped):
        if new[i]:
            continue
        r = [m[0] + dx, m[1] + dy, m[2], m[3]]
        row = [j for j in rep if abs(mapped[j][1] - m[1]) < 1.5 and abs(mapped[j][3] - m[3]) < 1.5]
        col = [j for j in rep if abs(mapped[j][0] - m[0]) < 1.5 and abs(mapped[j][2] - m[2]) < 1.5]
        how = 'shifted'
        if row:
            r[1], r[3] = new[row[0]][1], new[row[0]][3]
            how += '+row'
        if col:
            r[0], r[2] = new[col[0]][0], new[col[0]][2]
            how += '+col'
        if not row:
            v = [s_ for s_ in Vs if abs(s_[0] - r[0]) < 4 and min(s_[2], r[1] + r[3]) - max(s_[1], r[1]) > 0.5 * r[3]]
            if v:
                r[1], r[3] = v[0][1], v[0][2] - v[0][1]
                how += '+left spine'
        # an unused .ai plot area in the same row (same top and height), nearest in x: the axes was moved / widened
        used = [new[j] for j in range(len(new)) if new[j] and src[j] == 'ai']
        cand = [a for a in ai if a not in used and abs(a[1] - r[1]) < 1.5 and abs(a[3] - r[3]) < 1.5
                and abs((a[0] + a[2] / 2) - (r[0] + r[2] / 2)) < 1.5 * max(a[2], r[2])]
        if cand:
            r = list(min(cand, key=lambda a: abs((a[0] + a[2] / 2) - (r[0] + r[2] / 2))))
            how = 'ai (same row, nearest)'
        new[i], src[i] = r, how
    return [_r(r, 1) for r in new], src


def _canvas(rects, m):
    """Union of the plot areas padded by margins m (left / right / top / bottom), [x, y, w, h]."""
    x0 = min(r[0] for r in rects) - m['left']
    y0 = min(r[1] for r in rects) - m['top']
    x1 = max(r[0] + r[2] for r in rects) + m['right']
    y1 = max(r[1] + r[3] for r in rects) + m['bottom']
    return _r([x0, y0, x1 - x0, y1 - y0], 1)


def whole_layout(figure, file, origin, title, label_size=12.0, source='notebook layout (no .ai page yet)'):
    """Layout JSON for a figure whose notebook draws the whole page as one SVG (Figures S7, S8): the SVG placed 1:1 with
    its top-left at `origin` (page pt), its own bold panel letters dropped and redrawn at `label_size` where the SVG has
    them. Run it after the notebook has written the SVG."""
    path = os.path.join(FL.FIG_DIR, figure, file)
    root = FL.read_svg(path)
    vb, (W, H) = FL.svg_geometry(root)
    k = W / vb[2]
    panels = {}
    for el in root.iter('{%s}text' % FL.SVG_NS):
        txt = ''.join(el.itertext()).strip()
        if len(txt) == 1 and txt.islower() and re.search(r'\b(700|bold)\b', el.get('style') or ''):
            M = FL_ctm(el)
            ox, oy = origin[0] + (M[4] + float(el.get('x') or 0)) * k, origin[1] + (M[5] + float(el.get('y') or 0)) * k
            panels[txt] = dict(label=dict(text=txt, x=round(ox, 2), y=round(oy - 0.905 * label_size, 2), origin=_r([ox, oy]),
                                          size=label_size), kind='svg', content=None, parts=[])
    first = sorted(panels)[0]
    panels[first]['parts'] = [dict(file=file, box=_r([origin[0], origin[1], W, H]), how='whole figure, 1:1', drop_labels=True, fixed=True)]
    for t in panels:
        if t != first:
            panels[t]['note'] = 'drawn by the whole-figure SVG attached to panel %s' % first
    L = dict(figure=figure, title=title, source=source, page=dict(width=612.0, height=792.0), panels=dict(sorted(panels.items())),
             extras=dict(rules=[], text=[]))
    with open(os.path.join(HERE, figure + '.json'), 'w') as f:
        f.write(dumps(L))
    print('   %s: %s at %s, %d letters' % (figure, file, _r(origin), len(panels)))


def FL_ctm(el):
    """Translation part of the transforms on an SVG text element and its ancestors (matplotlib letters: translate only)."""
    tx = ty = 0.0
    while el is not None and el.tag != '{%s}svg' % FL.SVG_NS:
        for name, args in re.findall(r'(\w+)\s*\(([^)]*)\)', el.get('transform') or ''):
            v = [float(x) for x in re.split(r'[\s,]+', args.strip()) if x]
            if name == 'translate':
                tx += v[0]; ty += v[1] if len(v) > 1 else 0
        el = el.getparent()
    return (1, 0, 0, 1, tx, ty)


def set_axes(figure, letter, rects, part=None, margins=None, how='hand'):
    """Set a panel's (or one part's) plot areas by hand, page pt, in reading order, and make it a fixed canvas."""
    out = os.path.join(HERE, figure + '.json')
    with open(out) as f:
        L = json.load(f)
    P = L['panels'][letter]
    tgt = P if part is None else P['parts'][part]
    if margins:
        tgt['margins'] = dict(tgt.get('margins', {}), **margins)
    m = dict(MARGINS, **CANVAS_MARGINS.get(figure, {}).get(letter, {}), **tgt.get('margins', {}))
    tgt['axes'] = [_r(r, 1) for r in rects]
    tgt['canvas'] = _canvas(rects, m)
    for p in (P['parts'] if part is None else [tgt]):
        p.update(box=tgt['canvas'], how='fixed canvas (%s plot areas + margins)' % how, fixed=True)
    with open(out, 'w') as f:
        f.write(dumps(L))
    print('   %s %s%s: canvas %s' % (figure, letter, '' if part is None else ' part %d' % part, tgt['canvas']))


def add_axes(figure, letters=None, verbose=True, write=True):
    """Add 'axes' (the .ai plot areas, in the notebook SVG's axes order) and 'canvas' to the panels of an existing layout
    JSON and point their parts at the canvas with 'fixed': true (placed 1:1).  Other fields and hand edits are kept;
    a panel's own "margins" ({left, right, top, bottom}) override MARGINS / CANVAS_MARGINS."""
    pdf, pno, _, _ = FIGURES[figure]
    page = fitz.open(pdf)[pno]
    out = os.path.join(HERE, figure + '.json')
    with open(out) as f:
        L = json.load(f)
    panel_dir = os.path.join(FL.FIG_DIR, figure)
    for t, P in sorted(L['panels'].items()):
        if P.get('kind') != 'svg' or (letters and t not in letters) or not P.get('content'):
            continue
        if len(P.get('parts', [])) > 1:                      # several SVGs in one panel: one slot per part
            for k, part in enumerate(P['parts']):
                if part.get('fixed'):
                    print('   %s part %d: already converted, left as it is' % (t, k))
                    continue
                rects, src = derive_axes(page, dict(P, parts=[part]), panel_dir)
                if not rects:
                    print('   %s part %d (%s): %s, left as it is' % (t, k, part['file'], src))
                    continue
                m = dict(MARGINS, **CANVAS_MARGINS.get(figure, {}).get(t, {}), **part.get('margins', {}))
                part.update(axes=rects, canvas=_canvas(rects, m))
                part.update(box=part['canvas'], how='fixed canvas (.ai plot areas + margins)', fixed=True)
                if verbose:
                    print('   %s part %d (%s): canvas %s' % (t, k, part['file'], part['canvas']))
                    for r, s_ in zip(rects, src):
                        print('        %s  %s' % (r, s_))
            continue
        if 'axes' in P and P['parts'][0].get('fixed'):
            print('   %s: already converted, left as it is (delete its "axes" to redo)' % t)
            continue
        rects, src = derive_axes(page, P, panel_dir)
        if not rects and P.get('parts'):                      # axes with a hidden background: the .ai corners in the panel
            rects = plot_areas(page, P['content']) or None
            src = ['ai (content box)'] * len(rects or []) if rects else src
        if not rects:
            print('   %s: %s, left as it is' % (t, src))
            continue
        m = dict(MARGINS, **CANVAS_MARGINS.get(figure, {}).get(t, {}), **P.get('margins', {}))
        P['axes'] = rects
        P['canvas'] = _canvas(rects, m)
        for part in P.get('parts', []):
            part.update(box=P['canvas'], how='fixed canvas (.ai plot areas + margins)', fixed=True)
        if verbose:
            print('   %s: %d plot area(s), canvas %s' % (t, len(rects), P['canvas']))
            for r, s_ in zip(rects, src):
                print('        %s  %s' % (r, s_))
    if write:
        with open(out, 'w') as f:
            f.write(dumps(L))
        print('   wrote', out)


def refit(path, content, scale):
    """Box from the visible .ai content padded by the tight-bbox margin at a given scale ('fit' = largest scale
    that keeps the SVG inside the content box)."""
    vb, (W, H) = FL.svg_geometry(FL.read_svg(path))
    x0, y0, x1, y1 = content
    if scale == 'fit':
        scale = min((x1 - x0) / (W - 2 * TIGHT_PAD), (y1 - y0) / (H - 2 * TIGHT_PAD))
    return _r([x0 - TIGHT_PAD * scale, y0 - TIGHT_PAD * scale, W * scale, H * scale], 2), scale


def extract(figure, verbose=True):
    pdf, pno, prefix, schem = FIGURES[figure]
    page = fitz.open(pdf)[pno]
    labels, texts, whites, rules, draws, images = read_page(page)
    head, rules, texts = split_headers(texts, rules, draws)
    elems = [('text', fitz.Rect(s['bbox'])) for s in texts] + [('draw', r) for r in draws] + [('image', r) for r in images]
    owned = {t: [] for t in labels}
    orphans = []
    for kind, r in elems:
        if r.is_empty and r.width == 0 and r.height == 0:
            continue
        t = assign(r, labels, HAND_REGIONS.get(figure))
        (owned[t] if t else orphans).append(r)
    panel_dir = os.path.join(FL.FIG_DIR, figure)
    panels = {}
    for t in sorted(labels):
        rs = owned[t]
        content = None
        if rs:
            u = fitz.Rect(rs[0])
            for r in rs[1:]:
                u |= r
            content = _r(u, 1)
        P = dict(label={k: labels[t][k] for k in ('text', 'x', 'y', 'origin', 'size')},
                 kind='schematic' if t in schem else 'svg',
                 content=[content[0], content[1], round(content[2] - content[0], 1), round(content[3] - content[1], 1)] if content else None,
                 n_elements=len(rs))
        if P['kind'] == 'svg':
            files = sorted(glob.glob(os.path.join(panel_dir, '%s_%s_*.svg' % (prefix, t))))
            parts = []
            for f in files:
                box, how = match_svg(f, whites, content)
                rest = os.path.basename(f)[len('%s_%s_' % (prefix, t)):]
                pat = '%s_%s_*.svg' % (prefix, t) if len(files) == 1 else '%s_%s_%s' % (prefix, t, rest)
                parts.append(dict(file=pat, box=_r(box, 2) if box else (P['content'] or [0, 0, 50, 50]), how=how))
            parts.sort(key=lambda p: (p['box'][0], p['box'][1]))
            if not files:
                parts = [dict(file='%s_%s_*.svg' % (prefix, t), box=P['content'] or [0, 0, 50, 50], how='no file yet')]
            P['parts'] = parts
        panels[t] = P
    if orphans:
        u = fitz.Rect(orphans[0])
        for r in orphans[1:]:
            u |= r
        print('   %d elements above / left of every letter, bbox %s (not drawn)' % (len(orphans), _r(u, 1)))
    L = dict(figure=figure, source='%s page %d' % (os.path.basename(pdf), pno + 1),
             page=dict(width=round(page.rect.width, 2), height=round(page.rect.height, 2)),
             panels=panels, extras=dict(rules=rules, text=head))
    fix = HAND_FIXES.get(figure, {})
    if 'whole' in fix:
        L = apply_whole(L, fix['whole'], whites, panel_dir)
    for t, f in fix.items():
        if t == 'whole':
            continue
        P = L['panels'][t]
        f = dict(f)
        if 'scale' in f:
            sc = f.pop('scale')
            c = P['content']
            for part in P['parts']:
                hit = sorted(glob.glob(os.path.join(panel_dir, part['file'])))
                if hit:
                    part['box'], s = refit(hit[0], [c[0], c[1], c[0] + c[2], c[1] + c[3]], sc)
                    part['how'] = 'HAND: content + tight pad at scale %.3f (%s)' % (s, 'fit into the .ai slot' if sc == 'fit' else 'set')
        P.update(f)
        P['hand_corrected'] = True
    return L


def apply_whole(L, spec, whites, panel_dir):
    """One SVG for the whole page (Figure S8): matched by its axes, attached to the first letter, the rest empty."""
    f = os.path.join(panel_dir, spec['file'])
    box, how = match_svg(f, whites, None)
    first = sorted(L['panels'])[0]
    for t, P in L['panels'].items():
        P['parts'] = []
        P['note'] = 'drawn by the whole-figure SVG attached to panel %s' % first
    L['panels'][first]['parts'] = [dict(file=spec['file'], box=_r(box, 2), how=how + ' (whole figure)',
                                        drop_labels=spec.get('drop_labels', False))]
    L['panels'][first].pop('note')
    if spec.get('labels_from_svg'):
        root = FL.read_svg(f)
        vb, (W, H) = FL.svg_geometry(root)
        s = box[2] / W
        for el in root.iter('{%s}text' % FL.SVG_NS):
            txt = ''.join(el.itertext()).strip()
            if txt in L['panels'] and re.search(r'\b(700|bold)\b', el.get('style') or ''):
                lab = L['panels'][txt]['label']
                ox, oy = box[0] + float(el.get('x')) * s, box[1] + float(el.get('y')) * s
                lab['ai_origin'] = lab['origin']
                lab['origin'] = _r([ox, oy])
                lab['x'], lab['y'] = round(ox, 2), round(oy - 0.905 * lab['size'], 2)
    return L


# ── writing ────────────────────────────────────────────────────────────────────────────────────────────────────────
def dumps(obj):
    s = json.dumps(obj, indent=2, ensure_ascii=False)
    # keep short number lists and the label dicts on one line so the file is easy to edit
    s = re.sub(r'\[\s+([-\d.,\s]+?)\s+\]', lambda m: '[' + ', '.join(x.strip() for x in m.group(1).split(',')) + ']', s)
    s = re.sub(r'"label": \{\s+([^{}]*?)\s+\}', lambda m: '"label": {' + re.sub(r'\s*\n\s*', ' ', m.group(1)) + '}', s)
    s = re.sub(r'\{\s+("file"[^{}]*?)\s+\}', lambda m: '{' + re.sub(r'\s*\n\s*', ' ', m.group(1)) + '}', s)
    s = re.sub(r'\{\s+("x0"[^{}]*?)\s+\}', lambda m: '{' + re.sub(r'\s*\n\s*', ' ', m.group(1)) + '}', s)
    s = re.sub(r'\{\s+("text"[^{}]*?)\s+\}', lambda m: '{' + re.sub(r'\s*\n\s*', ' ', m.group(1)) + '}', s)
    return s + '\n'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('figures', nargs='*')
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--axes', action='store_true', help='add .ai plot areas + fixed canvases to the existing JSONs')
    a = ap.parse_args()
    if a.axes:
        for fig in a.figures:
            print(fig)
            add_axes(fig, write=not a.dry_run)
        return
    for fig in a.figures or FIGURES:
        print(fig)
        L = extract(fig)
        for t, P in sorted(L['panels'].items()):
            parts = '; '.join('%s %s %s' % (p['file'], p['box'], p['how']) for p in P.get('parts', []))
            print('   %s %-9s content %s  %s' % (t, P['kind'], P['content'], parts))
        out = os.path.join(HERE, fig + '.json')
        if a.dry_run:
            continue
        if os.path.exists(out) and not a.force:
            print('   exists, not overwritten (use --force):', out)
            continue
        with open(out, 'w') as f:
            f.write(dumps(L))
        print('   wrote', out)


if __name__ == '__main__':
    main()
