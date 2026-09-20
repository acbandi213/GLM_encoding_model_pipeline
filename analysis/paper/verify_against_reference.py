"""Check that the paper figure notebooks reproduce the panels of the working notebooks they were assembled from.

For every SVG / CSV in figures/paper/<Fig>/ the reference is the file the working notebook wrote (same name, or the
old letter-based name). SVGs are compared on their text content (every label, n, slope, r, p printed in the panel)
and on the number of drawn paths; CSVs byte for byte. Writes analysis/paper/VERIFICATION.csv and fills the `status`
column of PANEL_MANIFEST.csv.      python analysis/paper/verify_against_reference.py
"""
import os, re, glob, csv, fnmatch, filecmp

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
PAPER = os.path.join(ROOT, 'figures', 'paper')
REF = {'Fig1': ['figures/figure_1', 'NHP_FEF/FEF_v2/figures/paper_style'], 'Fig2': ['figures/updated_figure_2'], 'FigS1': ['figures/updated_figure_2'],
       'Fig3': ['figures/updated_figure_3', 'figures/ti_td_snccgp_dial'], 'FigS2': ['figures/updated_figure_3'],
       'Fig4': ['figures/ti_td_snccgp_dial'], 'FigS3': ['figures/ti_td_snccgp_dial'], 'Fig5': ['figures/updated_figure_5'], 'FigS4': ['figures/updated_figure_5']}
OLD_NAME = [('cd_method_example_both', 'fig2_a2_method_schematic'), ('projection_hist_pooled_', 'fig2_b_hist_pooled_'), ('decoding_within_across_both', 'fig2_c_within_across_both'),
            ('axis_alignment_both', 'fig2_e_alignment_both'), ('fef_vertical_and_8dir', 'fig2_fef_vertical_and_8dir'), ('schematic_', 'fig2_a_'), ('example_projection_', 'fig2_b_'),
            ('decoding_', 'fig2_c_'), ('gen_index_', 'fig2_d_'), ('alignment_', 'fig2_e_'), ('time_resolved_', 'fig2_f_'), ('supp_', 'figS2_'),
            ('glm_schematic_', 'fig3_a_'), ('responsiveness_', 'fig3_b_'), ('example_fits_', 'fig3_c_'), ('lesion_heatmap_', 'fig3_e_'),
            ('class_decoding_across_', 'fig3_h_across_by_class_'), ('class_decoding_', 'fig3_h_class_decoding_'), ('per_neuron_', 'fig3_per_neuron_')]


def svg_signature(path):
    s = open(path, encoding='utf-8', errors='ignore').read()
    return sorted(re.findall(r'<!-- (.*?) -->', s)), len(re.findall(r'<path ', s))


def reference(fig, name):
    cands = [name] + [name.replace(new, old, 1) for new, old in OLD_NAME if name.startswith(new)]
    for d in REF[fig]:
        for c in cands:
            p = os.path.join(ROOT, d, c)
            if os.path.exists(p): return p
    return None


rows = []
for fig in sorted(REF):
    for p in sorted(glob.glob(os.path.join(PAPER, fig, '*'))):
        name = os.path.basename(p); ref = reference(fig, name)
        if not name.endswith(('.svg', '.csv')): continue
        if ref is None: status, detail = 'no reference', ''
        elif name.endswith('.csv'):
            same = filecmp.cmp(p, ref, shallow=False); status, detail = ('identical' if same else 'differs'), ''
        else:
            (ta, na), (tb, nb_) = svg_signature(p), svg_signature(ref)
            if ta == tb and na == nb_: status, detail = 'identical', f'{len(ta)} text items, {na} paths'
            elif ta == tb: status, detail = 'same text', f'paths {nb_} -> {na}'
            else:
                d = [x for x in ta if x not in tb][:4]; status, detail = 'differs', f'new text: {d}; reference had: {[x for x in tb if x not in ta][:4]}'
        rows.append(dict(figure=fig, file=name, reference=os.path.relpath(ref, ROOT) if ref else '', status=status, detail=detail))

with open(os.path.join(HERE, 'VERIFICATION.csv'), 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=['figure', 'file', 'reference', 'status', 'detail']); w.writeheader(); w.writerows(rows)

man = list(csv.DictReader(open(os.path.join(HERE, 'PANEL_MANIFEST.csv'))))
for m in man:
    if m['source'] == 'Illustrator only': m['status'] = 'schematic (no code)'; continue
    st = []
    for pat in [o.strip() for o in m['outputs'].split(';') if o.strip()]:
        hit = [r for r in rows if r['figure'] == m['figure'] and fnmatch.fnmatch(r['file'], pat)]
        st += [r['status'] for r in hit] or ['NOT PRODUCED']
    m['status'] = 'reproduced' if st and all(s in ('identical', 'same text') for s in st) else '; '.join(sorted(set(st)))
with open(os.path.join(HERE, 'PANEL_MANIFEST.csv'), 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(man[0].keys())); w.writeheader(); w.writerows(man)

from collections import Counter
print(Counter(r['status'] for r in rows))
for r in rows:
    if r['status'] not in ('identical', 'same text'): print(f"  {r['figure']:6s} {r['file']:60s} {r['status']}  {r['detail'][:200]}")
print('\npanel status:')
for m in man: print(f"  {m['figure']:6s} {m['panel']:10s} {m['panel_id']:32s} {m['status']}")
