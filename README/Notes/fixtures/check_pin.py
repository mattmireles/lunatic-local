"""Replay Metal bank eviction using the actual cache methods from both Git trees."""

import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = "bb7b9dad412fb4887fa9b45853baa204cb2198bb"
PATCH = "e5e8b0365caa923b4caeaa4f2e88429d17df5d54"
CACHE = "crates/model/src/qwen35_metal.rs"


def variant(rev, name):
    src = subprocess.check_output(
        ["git", "show", f"{rev}:{CACHE}"], cwd=HERE, text=True
    )
    start = src.index("fn common_prefix_len(")
    end = src.index("struct LoadedDFlash {", start)
    # Reproduce the caller's index calculation. The old make_room returns ().
    if rev == BASE:
        assert "bi = bi.min(self.cache.banks.len() - 1)" in src
        call = """
        cache.make_room(need, false, Some(pin));
        let index = pin.min(cache.banks.len() - 1);
        """
    else:
        assert "bi = self.cache.make_room(grow_bytes + anchor_bytes, existing_ai.is_none(), bi);" in src
        call = "let index = cache.make_room(need, false, pin);"
    return f"mod {name} {{\ntype Buf = ();\n" + src[start:end] + """
    pub fn evaluate(ticks: &[usize], pin: usize, need: usize) -> (usize, Vec<usize>) {
        let mut cache = GpuHistoryCache::new(ticks.len(), 16, ticks.len());
        for (id, &tick) in ticks.iter().enumerate() {
            cache.banks.push(GpuHistoryBank {
                tokens: vec![id as u32],
                cap_rows: 1,
                kv_bufs: Vec::new(),
                df_kv_bufs: Vec::new(),
                anchors: Vec::new(),
                kv_bytes: 1,
                last_used_tick: tick as u64,
            });
        }
        cache.recompute_bytes();
        """ + call + """
        assert_eq!(cache.total_bytes, cache.banks.len());
        (index, cache.banks.iter().map(|b| b.tokens[0] as usize).collect())
    }
}
"""


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as scratch:
        src = Path(scratch) / "pins.rs"
        exe = Path(scratch) / "pins"
        src.write_text("\n".join([
            "#![allow(dead_code)]",
            variant(BASE, "stock"),
            variant(PATCH, "patched"),
            (HERE / "pin_cases.rs").read_text(),
        ]))
        subprocess.run(["rustc", "--edition=2024", "-O", src, "-o", exe], check=True)
        subprocess.run([exe], check=True)
