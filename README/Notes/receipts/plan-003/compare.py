from pathlib import Path
import json,statistics as st
for n in [32000,64000,128000,256000]:
 for variant in ['q','staged']:
  p=Path('evidence')/variant/f'probe_{n}.json'
  if not p.exists():continue
  j=json.loads(p.read_text())
  rows=[r for r in j["rows"] if not r["warmup"]]
  print(variant,n,j['expected'],[round(st.median(r[k] for r in rows),3) for k in ["full_ms","rest_ms","only_ms"]])
