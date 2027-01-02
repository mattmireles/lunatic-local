"""Create a second, disposable diagnostic binary for 32k attention controls."""
from pathlib import Path
p=Path('qbench/crates/model/src')
src=(p/'bin/p003v2.rs').read_text().replace(
    'SIZES: [usize; 4] = [32000, 64000, 128000, 256000]',
    'SIZES: [usize; 1] = [32000]').replace('ids.len() == 256000','ids.len() == 32000')
src=src.replace('        262144\n','        std::env::var("CAP")?.parse::<u32>()?\n')
src=src.replace('"P003_PROBE"\n                    |', '"P003_PROBE" | "LUNATIC_ATTN_STAGE" | "P003_SPLIT"\n                    |')
assert 'SIZES: [usize; 1]' in src and 'var("CAP")' in src
(p/'bin/controls.rs').write_text(src)
gpu=p/'gpu.rs'
s=gpu.read_text()
needle='&& gpu.apple_family() >= 10\n            && cfg.head_dim == 256'
assert s.count(needle)==1
gpu.write_text(s.replace(needle,'&& (gpu.apple_family() >= 10 || std::env::var("P003_SPLIT").as_deref() == Ok("1"))\n            && cfg.head_dim == 256'))
