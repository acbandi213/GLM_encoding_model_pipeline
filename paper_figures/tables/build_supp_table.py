"""Assemble Supplementary Table 1 from the per-notebook CSVs written by paper_stats.StatsTable.save().

    cd paper_figures && python tables/build_supp_table.py [--legend legend_dumps/Figure_legends_v4_nature.docx]

Writes tables/Supplementary_Table_1.xlsx (one sheet per figure) and prints three checks to the console: panels with no rows,
group rows with n < 3 or no s.e.m. and comparison rows with no P, and every P against the v1 workbook.
"""
import argparse, math, os, re, sys, zipfile
import xml.etree.ElementTree as ET
import pandas as pd
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Border, Font, Side
from openpyxl.utils import get_column_letter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from paper_stats import COLUMNS

SHEETS = [(f'Fig. {k}', f'fig{k}.csv') for k in range(1, 6)] + [(f'ED Fig. {k}', f'ed_fig{k}.csv') for k in range(1, 9)]
# The extra_* notebooks (noise correlations, analysis windows, pursuit step) write their own CSVs and are not in the table.
# v1 numbered the supplement differently (v4 order: 6 coupling, 7 conflict, 8 one RNN figure a-n): sheet -> (v1 sheet, panel map)
V1_SHEET = {'ED Fig. 6': ('ED Fig. 7', {}), 'ED Fig. 7': ('ED Fig. 8', {}),
            'ED Fig. 8': ('ED Fig. 8', dict(a='i', b='j', c='k', d='l', e='m', f='n'))}
V1 = os.path.join(HERE, '..', 'legend_dumps', 'Supplementary_Table_1_statistics_v1.xlsx')
LEGEND = os.path.join(HERE, '..', 'legend_dumps', 'Figure_legends_v4_nature.docx')
DATASET_V1 = {'Mouse': 'Mouse parietal cortex', 'Mouse PPC': 'Mouse parietal cortex', 'Monkey FEF': 'Macaque frontal cortex'}   # v1's own wording (matching only)


def sig(x, k):
    return x if x is None or not math.isfinite(x) or x == 0 else round(x, k - 1 - int(math.floor(math.log10(abs(x)))))


def blank(v):
    return v is None or (isinstance(v, float) and math.isnan(v)) or v is pd.NA


# ---- legend panel letters --------------------------------------------------------------------------------------------
def legend_panels(path):
    """Sheet name -> set of panel letters named in bold in that figure's legend paragraph (.docx read as XML)."""
    W = '{http://schemas.openxmlformats.org/wordprocessingml/2006/main}'
    root = ET.fromstring(zipfile.ZipFile(path).read('word/document.xml'))
    out = {}
    for p in root.iter(W + 'p'):
        text = ''
        for r in p.iter(W + 'r'):
            t = ''.join(x.text or '' for x in r.iter(W + 't'))
            rpr = r.find(W + 'rPr')
            bold = rpr is not None and rpr.find(W + 'b') is not None and rpr.find(W + 'b').get(W + 'val') not in ('0', 'false')
            text += f'**{t}**' if bold and t.strip() else t
        m = re.match(r'\**\s*(Extended Data Fig\.|Fig\.)\s*(\d+)\s*\|', text)
        if not m:
            continue
        sheet = ('ED Fig. ' if m[1].startswith('Extended') else 'Fig. ') + m[2]
        text = text.replace('****', '')
        letters = set()
        for a, b in re.findall(r'\*\*([a-z])\*\*\s*[–-]\s*\*\*([a-z])\*\*', text):
            letters |= {chr(k) for k in range(ord(a), ord(b) + 1)}
        for chunk in re.findall(r'\*\*([a-z](?:\s*[,–-]\s*[a-z])*)\*\*', text):
            for a, b in re.findall(r'([a-z])\s*[–-]\s*([a-z])', chunk):
                letters |= {chr(k) for k in range(ord(a), ord(b) + 1)}
            letters |= set(re.findall(r'[a-z]', chunk))
        out[sheet] = letters
    return out


# ---- v1 cross-check --------------------------------------------------------------------------------------------------
def v1_rows():
    wb = load_workbook(V1, read_only=True); out = {}
    for name in wb.sheetnames:
        if name == 'README':
            continue
        rows = list(wb[name].iter_rows(values_only=True)); hdr = rows[0]
        out[name.replace('Fig ', 'Fig. ')] = [dict(zip(hdr, r)) for r in rows[1:] if r[hdr.index('Comparison')]]
    return out


def family(test):
    t = (test or '').lower()
    return 'wilcoxon' if 'wilcoxon' in t else 't' if 't-test' in t else 'pearson' if 'pearson' in t else \
        'spearman' if 'spearman' in t else t


STOP = {'vs', 'the', 'of', 'a', 'an', 'in', 'and', 'only', 'per', 'to', 'from', 'with'}


def tokens(s):
    s = DATASET_V1.get(s, s) if isinstance(s, str) else ''
    return {t for t in re.split(r'[^a-z0-9%]+', s.lower().replace('−', '-')) if t and t not in STOP}


def jacc(a, b):
    a, b = tokens(a), tokens(b)
    return len(a & b) / len(a | b) if a | b else 0.0


def v1_agrees(p, v):
    """v1 printed P as text: '<0.001' and '0.0000' are bounds, otherwise compare at v1's printed significant digits."""
    s = str(v).strip()
    if s.startswith('<'):
        return p < float(s[1:])
    try:
        x = float(s)
    except ValueError:
        return None
    if x == 0:                                          # printed '0.0000' / '0.0': below half the last printed digit
        return p < 0.5 * 10 ** -max(len(s.split('.')[-1]), 1)
    if 'e' not in s.lower() and '.' in s:              # fixed point: compare at the printed decimals
        return round(p, len(s.split('.')[-1])) == x or math.isclose(p, x, rel_tol=0.051)
    k = len(re.sub(r'^0+', '', re.sub(r'e.*$', '', s.lower()).replace('.', '').replace('-', '')))
    return math.isclose(sig(p, max(k, 1)), x, rel_tol=1e-9) or math.isclose(p, x, rel_tol=0.051)


def cross_check(sheet, df, v1):
    """Match each comparison row to its most similar unused v1 row of the same panel (dataset, measure and comparison
    wording, same test family preferred) and compare P."""
    v1_sheet, pmap = V1_SHEET.get(sheet, (sheet, {}))
    cands, used, lines = v1.get(v1_sheet, []), set(), []
    for _, r in df[df.Test.notna()].iterrows():
        best, best_s = None, 0.0
        for k, c in enumerate(cands):
            if k in used or str(c['Panel']) != pmap.get(r.Panel, r.Panel):
                continue
            ds = max(jacc(r.Dataset, c['Dataset']), float(str(r.Dataset).lower() in str(c['Dataset']).lower()))
            if ds == 0:
                continue
            s = 3 * (family(c['Test']) == family(r.Test)) + 2 * ds + 2 * jacc(r.Measure, c['Quantity']) + \
                2 * jacc(r['Group / comparison'], c['Comparison'])
            if s > best_s:
                best, best_s = k, s
        label = f'  {r.Panel} {r.Dataset} | {r.Measure} | {r["Group / comparison"]}'
        if best is None:
            lines.append(f'{label}: no v1 row'); continue
        used.add(best); c = cands[best]
        ok = None if blank(r.P) else v1_agrees(float(r.P), c['P'])
        note = '' if family(c['Test']) == family(r.Test) else f' (v1 test: {c["Test"]})'
        flag = '' if ok else ('   <-- v1 has no P' if ok is None else '   <-- DIFFERS')
        lines.append(f'{label}: P {r.P:.3g} vs v1 {c["P"]}{note}{flag}')
    return lines


# ---- workbook --------------------------------------------------------------------------------------------------------
def write_sheet(ws, df):
    font, bold = Font(name='Arial', size=10), Font(name='Arial', size=10, bold=True)
    ws.append(COLUMNS)
    for c in ws[1]:
        c.font = bold; c.border = Border(bottom=Side(style='thin'))
    for _, r in df.iterrows():
        vals = []
        for col in COLUMNS:
            v = r[col]
            if blank(v):
                v = None
            elif col in ('Mean', 's.e.m.'):
                v = sig(float(v), 3)
            elif col == 'n':
                v = int(v)
            elif col == 'P':
                v = sig(float(v), 2)
            vals.append(v)
        ws.append(vals)
        for c in ws[ws.max_row]:
            c.font = font
        pc = ws.cell(ws.max_row, COLUMNS.index('P') + 1)
        if pc.value is not None:
            pc.number_format = '0.000' if pc.value >= 0.001 else '0.0E+00'
    ws.freeze_panes = 'A2'
    for j, col in enumerate(COLUMNS, 1):
        width = max([len(col)] + [len(str(c.value)) for c in ws[get_column_letter(j)][1:] if c.value is not None])
        ws.column_dimensions[get_column_letter(j)].width = min(width + 2, 80)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--legend', default=LEGEND); args = ap.parse_args()
    wb = Workbook(); wb.remove(wb.active)
    legend, v1 = legend_panels(args.legend), v1_rows()
    missing, report = [], {'panels': [], 'rows': [], 'v1': []}
    for sheet, fname in SHEETS:
        path = os.path.join(HERE, fname)
        if os.path.exists(path):
            df = pd.read_csv(path, dtype={'Panel': str}, encoding='utf-8')
            df['_o'] = range(len(df)); df = df.sort_values(['Panel', '_o'], kind='stable').drop(columns='_o')
        else:
            df = pd.DataFrame(columns=COLUMNS); missing.append(fname)
        write_sheet(wb.create_sheet(sheet), df)
        if not os.path.exists(path):
            continue
        print(f'{sheet}: {len(df)} rows')
        empty = sorted(legend.get(sheet, set()) - set(df.Panel))
        if empty:
            report['panels'].append(f'  {sheet}: no rows for panel(s) {", ".join(empty)}')
        # group rows carry an s.e.m.; single-value rows (counts, example-neuron numbers) have none by design and are skipped
        grp = df[df.Test.isna() & df['s.e.m.'].notna()]
        for _, r in grp[grp.n < 3].iterrows():
            report['rows'].append(f'  {sheet} {r.Panel} {r.Dataset} {r["Group / comparison"]}: n = {r.n}, s.e.m. {r["s.e.m."]}')
        for _, r in df[df.Test.notna() & df.P.isna()].iterrows():
            report['rows'].append(f'  {sheet} {r.Panel} {r.Dataset} {r["Group / comparison"]}: P blank')
        report['v1'] += [f' {sheet}'] + cross_check(sheet, df, v1)
    out = os.path.join(HERE, 'Supplementary_Table_1.xlsx'); wb.save(out)
    print(f'wrote {out}' + (f'; empty sheets (no CSV): {", ".join(missing)}' if missing else ''))
    print('\n1. Panels named in the legend with no rows:'); print('\n'.join(report['panels']) or '  none')
    print('\n2. Group rows with n < 3 or s.e.m. blank; comparison rows with P blank:'); print('\n'.join(report['rows']) or '  none')
    print('\n3. P against v1:'); print('\n'.join(report['v1']) or '  nothing to compare')


if __name__ == '__main__':
    main()
