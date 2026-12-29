"""Counts what was scored on the same year (Feb 2025 .. Jan 2026) according to ledger.jsonl. One 'variant' = one distinct forecast recipe (seeds of the same recipe count once), by arena and variable."""
import json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
L = [json.loads(l) for l in open(C.path('ledger.jsonl'))]; print('lines in the ledger', len(L), '| distinct names', len({j['nome'] for j in L}), '| first', L[0]['quando'], 'last', L[-1]['quando'])
strip = lambda a: re.sub(r':[\d,]+', '', a)
pool, city, other = {}, {}, {}
def add(d, arm, i): d.setdefault(arm, []).append(i)
for i, j in enumerate(L):
    n = j['nome']; m = None
    if (m := re.match(r'^s8_(cru_temp|temp)_(.+)_x_(.+)$', n)): [add(pool, f"{m[1]}|{strip(a)}", i) for a in m.groups()[1:]]
    elif (m := re.match(r'^s8_abl_temp_s1_(.+) -> (.+)$', n)): [add(pool, 'temp|' + {'completo': 'base', 'sem aprendiz': 'sem_aprendiz'}.get(a, 'abl ' + a), i) for a in m.groups()]
    elif (m := re.match(r'^s8_controle_temp_(.+)$', n)): add(pool, 'control|' + m[1][:3], i)
    elif (m := re.match(r'^s11_temp_(old|new|trees):(\w+):[\d,]+_vs_(old|new|trees):(\w+):[\d,]+(_crps)?$', n)): [add(pool, f"temp|{a if a == 'base' else 'new ' + a}", i) for a in (m[2], m[4])]
    elif n.startswith(('s4_tres_niveis', 's4_auto_pool', 's4_meia_vida')): add(pool, 'filter|' + n.replace('_todas', '').replace('_INMET', '').replace('_aeroportos', ''), i)
    elif (m := re.match(r'^s8_cid_(cru_temp|temp)_(.+)_x_(.+)$', n)): pass
    elif (m := re.match(r'^s11_cities_(.+)_to_(.+)$', n)): [add(city, strip(a), i) for a in m.groups()]
    elif n.startswith(('s2_', 's4_', 'HN1_', 'HL2_', 'p1_corrida', 'p1_mistura')): add(city, n, i)
    else: add(other, re.sub(r'\d+', '#', n)[:18], i)
# the summary script of the cities reuses the same names for different versions: separate them by the order of the runs (each run writes 8-9 lines in a row)
run = -1; last = None
for i, j in enumerate(L):
    m = re.match(r'^s8_cid_(cru_temp|temp)_(.+)_x_(.+)$', j['nome'])
    if not m: continue
    if last is None or i - last > 1 or m[3] == 'filtro': run += 1 if m[3] == 'filtro' else 0; ver = f"{m[1]} {m[2]}" if m[3] == 'filtro' else ver
    last = i; a = m[2]; add(city, f"{ver} | {a}" if a.startswith(('ma+',)) else f"{m[1]} {a}", i)
print('\nPOOL (541 stations, temperature):', len(pool)); print('  ' + '; '.join(sorted(pool)))
print('\n14 CITIES (temperature):', len(city)); print('  ' + '; '.join(sorted(city)))
print('\nother entries (other variables, intervals, predictability, rain...):', sum(map(len, other.values())), '| groups', len(other))
print('\ncity comparisons written to the ledger:', sum(1 for j in L if re.match(r'^(s8_cid_(cru_)?temp|s11_cities|s2_|HN1_|HL2_|s4_)', j['nome'])), '| pool comparisons:', sum(len(set(v)) for v in pool.values()))
json.dump(dict(pool=sorted(pool), city=sorted(city), lines=len(L)), open(os.path.join(C.HERE, 'out', 'variants.json'), 'w'), indent=1)
