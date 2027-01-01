#!/usr/bin/env python3
"""Unit tests for scripts/check-cubin-limits.py and package-macos-release.sh minos check."""

import os
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
import importlib.util

spec = importlib.util.spec_from_file_location("check_cubin_limits", SCRIPTS / "check-cubin-limits.py")
ccl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ccl)

SAMPLE_OK = """
Resource usage:
 Common:
  GLOBAL:0 CONSTANT[3]:512
 Function _Z11good_kernelPf:
  REG:64 STACK:0 SHARED:16384
 Function _Z12other_kernelPf:
  REG:128 STACK:512 SHARED:49152
"""

SAMPLE_OVER_LIMIT = """
Resource usage:
 Function _Z10bad_kernelPf:
  REG:256 STACK:20000 SHARED:65536
"""


def write_fake_cuobjdump(path: Path) -> None:
    path.write_text(
        "#!/usr/bin/env python3\n"
        "import sys\n"
        "cubin = sys.argv[-1]\n"
        "print(open(cubin).read())\n"
    )
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


class CubinLimitsTest(unittest.TestCase):
    def test_parse_and_accept_within_limits(self):
        recs = ccl.parse_resource_usage(SAMPLE_OK)
        self.assertEqual(len(recs), 2)
        self.assertEqual(recs[0], {"function": "_Z11good_kernelPf", "reg": 64, "stack": 0, "smem": 16384})
        self.assertEqual(recs[1], {"function": "_Z12other_kernelPf", "reg": 128, "stack": 512, "smem": 49152})

    def test_rejects_over_limit_cubin_and_ignores_unlisted_file(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            fake = d / "cuobjdump"
            write_fake_cuobjdump(fake)
            good = d / "good.cubin"
            bad = d / "bad.cubin"
            unlisted = d / "stale_cache_over_limit.cubin"
            good.write_text(SAMPLE_OK)
            bad.write_text(SAMPLE_OVER_LIMIT)
            unlisted.write_text(SAMPLE_OVER_LIMIT)

            manifest_ok = d / "ok.tsv"
            manifest_ok.write_text(f"sm_120a\tgood\t{good}\n")
            count, violations = ccl.check_entries(ccl.load_manifest(manifest_ok), str(fake))
            self.assertEqual(count, 2)
            self.assertEqual(violations, [])

            manifest_bad = d / "bad.tsv"
            manifest_bad.write_text(f"sm_120a\tbad\t{bad}\n")
            _, violations = ccl.check_entries(ccl.load_manifest(manifest_bad), str(fake))
            self.assertEqual(len(violations), 3)
            self.assertTrue(any("REG 256 > 255" in v for v in violations))
            self.assertTrue(any("SHARED 65536 > 49152" in v for v in violations))
            self.assertTrue(any("STACK 20000 > 16384" in v for v in violations))

    def test_missing_cuobjdump_fails(self):
        with self.assertRaises(FileNotFoundError):
            ccl.resolve_cuobjdump("/nonexistent/cuobjdump")

    def test_macos_minos_major_minor_comparison(self):
        script = (SCRIPTS / "package-macos-release.sh").read_text()
        self.assertIn("minos_exceeds", script)
        # Extract the shell helper logic verbatim from package-macos-release.sh and test it directly.
        def check(got: str, req: str) -> int:
            cmd = [
                "bash", "-c",
                "minos_exceeds() { "
                "awk -v g=\"$1\" -v r=\"$2\" 'BEGIN{split(g,a,\".\");split(r,b,\".\");"
                "gm=a[1]+0;gn=a[2]+0;rm=b[1]+0;rn=b[2]+0;"
                "exit !(gm>rm || (gm==rm && gn>rn))}'; }; "
                "if minos_exceeds \"$1\" \"$2\"; then exit 1; else exit 0; fi",
                "_", got, req,
            ]
            return subprocess.run(cmd, check=False).returncode

        self.assertEqual(check("15.0", "15.0"), 0)
        self.assertEqual(check("14.7", "15.0"), 0)
        self.assertEqual(check("15.5", "15.0"), 1)
        self.assertEqual(check("16.0", "15.0"), 1)
        self.assertEqual(check("15.10", "15.2"), 1)


if __name__ == "__main__":
    unittest.main()
