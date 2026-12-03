import json, sys, collections
R = [json.loads(l) for l in open(sys.argv[1])]
L = collections.OrderedDict()
for r in R: L.setdefault(r['layer'], {}).setdefault(r['mode'], []).append(r)
ok = 0; n = 0
for l, d in L.items():
    if len(d.get('act', [])) < 10 or len(d.get('std', [])) < 10: continue
    s, a = d['std'], d['act']; b = min(s, key=lambda r: r['prog'])
    hit = [r for r in a if r['prog'] <= b['prog'] * 1.0]; ab = min(a, key=lambda r: r['prog'])
    sp = (b['its'] / hit[0]['its']) if hit and hit[0]['its'] else (float('inf') if b['its'] == 0 and ab['prog'] < b['prog'] * 0.9 else None)
    a100 = [r for r in a if r['its'] == 100][0]; s100 = [r for r in s if r['its'] == 100][0]
    dev = l.endswith('h.0.attn.c_attn')
    if not dev: n += 1; ok += bool(sp and sp >= 3)
    print('%-30s std-best %.4f@%3d (w/c %.1f) | act-best %.4f@%3d | act hits std-best @%s -> speedup %s | H2 @100: std %.4f act %.4f ratio %.2f %s' % (
        l, b['prog'], b['its'], b['writes_per_cell'], ab['prog'], ab['its'], hit[0]['its'] if hit else '-', ('%.1fx' % sp) if sp else 'never',
        s100['prog'], a100['prog'], s100['prog'] / a100['prog'], '(dev)' if dev else ''))
print('H1 test layers with >=3x speedup: %d/%d' % (ok, n))
