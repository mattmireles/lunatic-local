"""Read results.csv and pool placements/seed ages with equal weight, once per engine."""
from pathlib import Path
import csv, sys
from collections import defaultdict

root = Path(sys.argv[1])
with (root / 'results.csv').open() as stream:
    all_rows = list(csv.DictReader(stream))
numeric = list(all_rows[0])[6:]
rows = {}
for row in all_rows:
    engine = row.pop('engine')
    key = tuple(row.pop(k) for k in ('workload','start','shape','placement','published'))
    assert (engine,key) not in rows
    r = rows[engine,key] = {k: int(v) for k,v in row.items()}
    assert r['weight'] >= r['traces'] > 0
    for policy in ['empty','lru']:
        assert r[policy+'_wins'] + r[policy+'_losses'] <= r['weight']
    if key[1]=='saturated':
        assert r['empty_rows']==r['old_rows'] and r['empty_hits']==r['old_hits']
        assert r['empty_wins']==r['empty_losses']==0
assert len(rows)==108
groups = defaultdict(list)
print('Independent placement and publication order, original fixed alphabet, 7,776 traces per row')
print('slot0_slot1 written_first_last  old_rows  empty_rows  lru_rows  lru_more  lru_equal  lru_fewer')
for (engine,key),r in rows.items():
    if engine!='Q35':
        continue
    assert r==rows['Q4',key]
    groups[key[:3]].append((key[3:], r))
    if key[:3]==('fixed_replay','saturated','single'):
        print(*key[3:], r['old_rows'],r['empty_rows'],r['lru_rows'],r['lru_wins'],r['weight']-r['lru_wins']-r['lru_losses'],r['lru_losses'])
print('Pooled placement and publication orders. Both engines agree. Pooled counts use one engine only.')
print('workload start shape weighted_histories old_rows/trace empty_rows/trace lru_rows/trace old_hits/trace empty_hits/trace lru_hits/trace empty_more empty_fewer lru_more lru_fewer')
for key, entries in sorted(groups.items()):
    want = {(p,t) for t in ['AB','BA'] for p in (['AB','BA'] if key[1]=='saturated' else ['dynamic'])}
    assert {placement for placement,_ in entries}==want
    assert len({r['weight'] for _,r in entries})==1
    sums = {name: sum(r[name] for _,r in entries) for name in numeric}
    mass = sums['weight']
    averages = [f"{sums[k]/mass:.4f}" for k in ('old_rows','empty_rows','lru_rows','old_hits','empty_hits','lru_hits')]
    rates = [f"{sums[k]/mass:.2%}" for k in ('empty_wins','empty_losses','lru_wins','lru_losses')]
    print(*key,mass,*averages,*rates)
    if key==('fixed_replay','saturated','single'):
        print('unweighted paired fixed replay totals',sums)
