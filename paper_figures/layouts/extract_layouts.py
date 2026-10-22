"""Read the v4 .ai figure pages (exported PDFs) and write one editable layout JSON per figure.

    python layouts/extract_layouts.py            # writes the JSONs that do not exist yet
    python layouts/extract_layouts.py --force    # overwrites them (hand edits are lost, HAND_FIXES below are re-applied)
    python layouts/extract_layouts.py --dry-run  # print the assignment, write nothing

What it does, per page (612 x 792 pt):
1. panel letters = single lowercase Arial-Bold spans >= 11 pt (their top-left and baseline are stored);
2. figure-wide extras = long horizontal rules (> 150 pt) and the short text sitting on them ('Mouse', 'Macaque');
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
    'figure_s6': (SUPP, 5, 'figs6', ''),
    'figure_s7': (SUPP, 6, 'figs7', 'a'),
    'figure_s8': (SUPP, 7, 'figs8', ''),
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
    'figure_s8': {'whole': {'file': 'figs8.svg', 'drop_labels': True, 'labels_from_svg': True}},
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
    """Section dividers: a short word ('Mouse', 'Macaque') between two horizontal rules at its height, one ending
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
    a = ap.parse_args()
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
