# Build reference.docx for pandoc: Arial 12, single spacing, justified, first-line indent, no paragraph spacing,
# headings bold Arial 12, continuous line numbering, US Letter, 1-inch margins.
import subprocess
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

raw = subprocess.run(['pandoc', '--print-default-data-file', 'reference.docx'], capture_output=True).stdout
open('ref_base.docx', 'wb').write(raw)
d = Document('ref_base.docx')
STY = {st.name: st for st in d.styles}
def S(n): return STY[n]

def set_font(style, size=12, bold=None, italic=None, color_black=True):
    f = style.font
    f.name = 'Arial'; f.size = Pt(size)
    if bold is not None: f.bold = bold
    if italic is not None: f.italic = italic
    if color_black: f.color.rgb = RGBColor(0, 0, 0)
    rpr = style.element.get_or_add_rPr()
    rf = rpr.find(qn('w:rFonts'))
    if rf is None:
        rf = OxmlElement('w:rFonts'); rpr.append(rf)
    for k in ('w:ascii', 'w:hAnsi', 'w:cs', 'w:eastAsia'):
        rf.set(qn(k), 'Arial')
    for k in ('w:asciiTheme', 'w:hAnsiTheme', 'w:cstheme', 'w:eastAsiaTheme'):
        if rf.get(qn(k)) is not None: del rf.attrib[qn(k)]

def para(style, first=Inches(0.5), align=WD_ALIGN_PARAGRAPH.JUSTIFY, before=0, after=0):
    pf = style.paragraph_format
    pf.first_line_indent = first; pf.alignment = align
    pf.space_before = Pt(before); pf.space_after = Pt(after)
    pf.line_spacing = 1.0

for name in ('Normal', 'Body Text', 'First Paragraph', 'Compact'):
    try:
        s = S(name); set_font(s); para(s)
    except KeyError:
        pass
for name, lvl in (('Heading 1', 1), ('Heading 2', 2), ('Heading 3', 3)):
    s = S(name); set_font(s, 12, bold=True, italic=(lvl == 3)); para(s, first=Inches(0), align=WD_ALIGN_PARAGRAPH.LEFT, before=12 if lvl < 3 else 6, after=0)
    s.paragraph_format.keep_with_next = True
for name in ('Title',):
    s = S(name); set_font(s, 14, bold=True); para(s, first=Inches(0), align=WD_ALIGN_PARAGRAPH.LEFT, after=6)
for name in ('Block Text',):
    try:
        s = S(name); set_font(s); para(s, first=Inches(0))
    except KeyError:
        pass

sec = d.sections[0]
sec.page_width, sec.page_height = Inches(8.5), Inches(11)
for m in ('left_margin', 'right_margin', 'top_margin', 'bottom_margin'):
    setattr(sec, m, Inches(1))
sp = sec._sectPr
ln = OxmlElement('w:lnNumType'); ln.set(qn('w:countBy'), '1'); ln.set(qn('w:restart'), 'continuous'); ln.set(qn('w:distance'), '360')
# lnNumType must precede pgNumType/cols etc.; insert after pgMar if present
pgmar = sp.find(qn('w:pgMar'))
(pgmar.addnext(ln) if pgmar is not None else sp.append(ln))
d.save('reference.docx')
print('reference.docx written')
