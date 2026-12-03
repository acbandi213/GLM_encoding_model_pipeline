import json, sys, os
for p in sys.argv[1:]:
    nb = json.load(open(p))
    out = []
    for i, c in enumerate(nb['cells']):
        src = ''.join(c.get('source', []))
        out.append(f"\n######## CELL {i} [{c['cell_type']}] ########\n{src}\n")
        if c['cell_type'] == 'code':
            for o in c.get('outputs', []):
                ot = o.get('output_type')
                if ot == 'stream':
                    out.append(f"---- OUTPUT (stream:{o.get('name')}) ----\n{''.join(o.get('text', []))}\n")
                elif ot in ('execute_result', 'display_data'):
                    d = o.get('data', {})
                    if 'text/plain' in d:
                        t = ''.join(d['text/plain'])
                        if not t.startswith('<Figure') and not t.startswith('<matplotlib'):
                            out.append(f"---- OUTPUT ({ot} text/plain) ----\n{t}\n")
                    for k in d:
                        if k.startswith('image/'):
                            out.append(f"---- OUTPUT ({ot}) [{k} omitted] ----\n")
                elif ot == 'error':
                    out.append(f"---- OUTPUT (error) ----\n{o.get('ename')}: {o.get('evalue')}\n")
    name = os.path.splitext(os.path.basename(p))[0]
    open(os.path.join('legend_dumps', name + '.txt'), 'w').write(''.join(out))
    print(name, len(''.join(out)))
