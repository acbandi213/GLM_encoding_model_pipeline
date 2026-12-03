"""Build Methods .docx from Markdown + LaTeX with native Word equations and right-aligned equation numbers.

Markdown conventions
  - Display equation: on its own lines, separated by blank lines, followed by a label:
        $$ ... $$ {#eq:name}
    Every display equation must carry a label; equations are numbered in order of appearance.
  - Reference: @eq:name  ->  the equation number (write "equation (@eq:name)" or "(@eq:name)" in the text).
  - A paragraph that starts with {noindent} is set without first-line indent (use after an equation: "where ...").
  - Section headings: '#' (part), '##' (section), '###' (subsection).

Usage: python3 build.py out.docx in1.md [in2.md ...]
"""
import re, sys, subprocess, copy
from docx import Document
from docx.shared import Inches, Pt
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

OUT, INPUTS = sys.argv[1], sys.argv[2:]
src = '\n\n'.join(open(p, encoding='utf-8').read() for p in INPUTS)

# ── 1. number equations ─────────────────────────────────────────────────────
eq_re = re.compile(r'\$\$(.+?)\$\$\s*\{#eq:([A-Za-z0-9_:-]+)\}', re.S)
labels = {}
for m in eq_re.finditer(src):
    lab = m.group(2)
    if lab in labels:
        raise SystemExit(f'duplicate equation label {lab}')
    labels[lab] = len(labels) + 1
unlabeled = [m.start() for m in re.finditer(r'\$\$', eq_re.sub('', src))]
if unlabeled:
    raise SystemExit(f'{len(unlabeled) // 2} display equation(s) without a label')
src = eq_re.sub(lambda m: f'$${m.group(1)}$$', src)
missing = sorted(set(re.findall(r'@eq:([A-Za-z0-9_:-]+)', src)) - set(labels))
if missing:
    raise SystemExit(f'undefined equation references: {missing}')
src = re.sub(r'@eq:([A-Za-z0-9_:-]+)', lambda m: str(labels[m.group(1)]), src)
open('_build.md', 'w', encoding='utf-8').write(src)

# ── 2. pandoc → docx (math becomes OMML) ───────────────────────────────────
subprocess.run(['pandoc', '_build.md', '-f', 'markdown+tex_math_dollars', '-o', '_pandoc.docx',
                '--reference-doc=reference.docx'], check=True)

# ── 3. post-process ─────────────────────────────────────────────────────────
d = Document('_pandoc.docx')
body = d.element.body
M = 'http://schemas.openxmlformats.org/officeDocument/2006/math'
W_TOTAL, W_SIDE = 9360, 900          # dxa: 6.5 in text width; side columns 0.625 in


def cell(tc_w, align=None):
    tc = OxmlElement('w:tc')
    tcPr = OxmlElement('w:tcPr')
    w = OxmlElement('w:tcW'); w.set(qn('w:w'), str(tc_w)); w.set(qn('w:type'), 'dxa'); tcPr.append(w)
    va = OxmlElement('w:vAlign'); va.set(qn('w:val'), 'center'); tcPr.append(va)
    tc.append(tcPr)
    return tc


def plain_par(text='', align='left'):
    p = OxmlElement('w:p')
    pPr = OxmlElement('w:pPr')
    sp = OxmlElement('w:spacing'); sp.set(qn('w:before'), '0'); sp.set(qn('w:after'), '0'); pPr.append(sp)
    ind = OxmlElement('w:ind'); ind.set(qn('w:firstLine'), '0'); pPr.append(ind)
    jc = OxmlElement('w:jc'); jc.set(qn('w:val'), align); pPr.append(jc)
    p.append(pPr)
    if text:
        r = OxmlElement('w:r')
        rPr = OxmlElement('w:rPr')
        f = OxmlElement('w:rFonts')
        for k in ('w:ascii', 'w:hAnsi', 'w:cs'):
            f.set(qn(k), 'Arial')
        rPr.append(f)
        sz = OxmlElement('w:sz'); sz.set(qn('w:val'), '24'); rPr.append(sz)
        r.append(rPr)
        t = OxmlElement('w:t'); t.text = text; r.append(t)
        p.append(r)
    return p


n_eq = 0
for p in list(body.iter(qn('w:p'))):
    kids = [k for k in p if k.tag != qn('w:pPr')]
    if len(kids) == 1 and kids[0].tag == f'{{{M}}}oMathPara':
        n_eq += 1
        tbl = OxmlElement('w:tbl')
        tblPr = OxmlElement('w:tblPr')
        tw = OxmlElement('w:tblW'); tw.set(qn('w:w'), str(W_TOTAL)); tw.set(qn('w:type'), 'dxa'); tblPr.append(tw)
        lay = OxmlElement('w:tblLayout'); lay.set(qn('w:type'), 'fixed'); tblPr.append(lay)
        bd = OxmlElement('w:tblBorders')
        for side in ('top', 'left', 'bottom', 'right', 'insideH', 'insideV'):
            e = OxmlElement(f'w:{side}'); e.set(qn('w:val'), 'nil'); bd.append(e)
        tblPr.append(bd)
        tbl.append(tblPr)
        grid = OxmlElement('w:tblGrid')
        for wv in (W_SIDE, W_TOTAL - 2 * W_SIDE, W_SIDE):
            gc = OxmlElement('w:gridCol'); gc.set(qn('w:w'), str(wv)); grid.append(gc)
        tbl.append(grid)
        tr = OxmlElement('w:tr')
        c1 = cell(W_SIDE); c1.append(plain_par())
        c2 = cell(W_TOTAL - 2 * W_SIDE)
        eqp = plain_par(align='center'); eqp.append(copy.deepcopy(kids[0])); c2.append(eqp)
        c3 = cell(W_SIDE); c3.append(plain_par(f'({n_eq})', align='right'))
        for c in (c1, c2, c3):
            tr.append(c)
        tbl.append(tr)
        p.addprevious(tbl)
        p.getparent().remove(p)
assert n_eq == len(labels), (n_eq, len(labels))

# {noindent} marker
for p in d.paragraphs:
    if p.text.startswith('{noindent}'):
        for r in p.runs:
            if '{noindent}' in r.text:
                r.text = r.text.replace('{noindent}', '', 1).lstrip()
                break
        p.paragraph_format.first_line_indent = Inches(0)

d.save(OUT)
print(f'{OUT}: {n_eq} numbered equations, {len(d.paragraphs)} paragraphs')
