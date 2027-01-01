#!/usr/bin/env python3
"""In-kernel ablations of attn.metal ATTEND_PREFILL (timing only): patch, build, run, restore."""
import subprocess, sys, os, re, shutil
from pathlib import Path
ROOT = Path('/Users/matt/.omp/wt/perf-decode-roofline-01a2-739993c')
F = ROOT / 'crates/vk/metal_shaders/attn.metal'
BIN = ROOT / 'tmp/attn_pf_probe_abl'
env = dict(os.environ, PATH=os.path.expanduser('~/.cargo/bin') + ':' + os.environ['PATH'], MACOSX_DEPLOYMENT_TARGET='15.0', LUNATIC_SIDECAR='memory')
orig = F.read_text()
VARIANTS = {
    'stock': [],
    'pv': [('simdgroup_multiply_accumulate(o_acc[d8], mp0, mv0, o_acc[d8]);', ''), ('simdgroup_multiply_accumulate(o_acc[d8], mp1, mv1, o_acc[d8]);', '')],
    'qk': [('simdgroup_multiply_accumulate(s_tile, mq, mk, s_tile);', '')],
    'qkloads': [('simdgroup_load(mq, sh_q  + q0 * STRIDE_H + ks * 8u,    STRIDE_H, ulong2(0, 0), false);', ''), ('simdgroup_load(mk, sh_kv + k_sub * STRIDE_H + ks * 8u, STRIDE_H, ulong2(0, 0), true);', '')],
    'soft': [('            if (warp == 0u) {\n                uint qr = lane;', '            if (false) {\n                uint qr = lane;')],
    'pvhoist': [('''            simdgroup_half8x8 mp0, mp1;
            simdgroup_load(mp0, sh_p + q0 * 16u + 0u, 16u, ulong2(0, 0), false);
            simdgroup_load(mp1, sh_p + q0 * 16u + 8u, 16u, ulong2(0, 0), false);''', '''            simdgroup_half8x8 mp0 = simdgroup_half8x8(0h), mp1 = simdgroup_half8x8(0h);'''), ('''                simdgroup_half8x8 mv0, mv1;
                simdgroup_load(mv0, sh_kv + 0u * STRIDE_H + d0 + d8 * 8u, STRIDE_H, ulong2(0, 0), false);''', '''                simdgroup_load(mp0, sh_p + q0 * 16u + 0u, 16u, ulong2(0, 0), false);
                simdgroup_load(mp1, sh_p + q0 * 16u + 8u, 16u, ulong2(0, 0), false);
                simdgroup_half8x8 mv0, mv1;
                simdgroup_load(mv0, sh_kv + 0u * STRIDE_H + d0 + d8 * 8u, STRIDE_H, ulong2(0, 0), false);''')],
    'nobars': [('            threadgroup_barrier(mem_flags::mem_threadgroup);', '            '), ('        threadgroup_barrier(mem_flags::mem_threadgroup);', '        ')],
    'resskip': [('''                o_acc[d8].thread_elements()[0] *= a_r0;
                o_acc[d8].thread_elements()[1] *= a_r1;''', '''                if (a_r0 != 1.0f) { o_acc[d8].thread_elements()[0] *= a_r0; }
                if (a_r1 != 1.0f) { o_acc[d8].thread_elements()[1] *= a_r1; }''')],
    'rescale': [('''                o_acc[d8].thread_elements()[0] *= a_r0;
                o_acc[d8].thread_elements()[1] *= a_r1;''', '')],
    'kvload': [('for (uint idx4 = t; idx4 < 16u * (FA_HD / 4u); idx4 += 256u) {', 'for (uint idx4 = t; false; ) {')],
}
def run(args):
    r = subprocess.run([str(BIN)] + args, capture_output=True, text=True, env=env, timeout=300)
    line = [l for l in r.stdout.splitlines() if 'us per layer' in l]
    return re.search(r'(\d+) us per layer', line[-1]).group(1) if line else 'ERR ' + r.stdout[-200:] + r.stderr[-200:]
for v in sys.argv[1:]:
    s = orig
    for name in v.split('+'):
      for a, b in VARIANTS[name]:
        n = s.count(a)
        assert n >= 1, (v, a[:50])
        s = s.replace(a, b)
    F.write_text(s)
    try:
        b = subprocess.run([os.path.expanduser('~/GitHub/Borg/scripts/heavy.sh'), '--quiet', '--wait', '900', 'cargo', 'build', '--release', '--locked', '--features', 'metal', '--bin', 'attn_pf_probe'], cwd=ROOT, env=env, capture_output=True, text=True, timeout=900)
        if b.returncode != 0:
            print(v, 'BUILD FAIL', b.stderr[-300:]); continue
        shutil.copy(ROOT / 'target/release/attn_pf_probe', BIN)
        print(f"{v:9} 4096 after 0: {run(['0', '4096', '16', '4', '256', '3'])} us   512 after 35550: {run(['35550', '512', '16', '4', '256', '3'])} us   reps={os.environ.get('PROBE_REPS','8')} random={os.environ.get('RANDOM_QK','0')} v={os.environ.get('RANDOM_V','0')}", flush=True)
    finally:
        F.write_text(orig)
