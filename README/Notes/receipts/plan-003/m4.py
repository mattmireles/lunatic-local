from pathlib import Path
import json
p=Path("qbench/crates/model/src/bin/p003v2.rs").read_text()
p=p.replace('SIZES: [usize; 4] = [32000, 64000, 128000, 256000]','SIZES: [usize; 3] = [32000, 64000, 128000]').replace('ids.len() == 256000','ids.len() == 128000').replace('        262144\n','        131072\n')
assert 'SIZES: [usize; 3]' in p and 'ids.len() == 128000' in p and '        131072\n' in p
Path('qbench/crates/model/src/bin/pm4.rs').write_text(p)
Path('prompt128.json').write_text(json.dumps(json.load(open('prompt.json'))[:128000]))
