"""Read the immutable two-policy host proof and add one independent alternative.

Usage: python3 assemble.py [output.rs] [../proof/combined.rs]
No source from either submission is changed. The alternative is an experimental
callback in cases.rs, not a claim about the shipping implementation.
"""
from pathlib import Path
from hashlib import sha256
import sys

here = Path(__file__).resolve().parent
if len(sys.argv) > 3:
    raise SystemExit(__doc__)
dest = Path(sys.argv[1]) if len(sys.argv) >= 2 else here / 'combined.rs'
src = Path(sys.argv[2]) if len(sys.argv) >= 3 else here.parent / 'proof/combined.rs'
if src.resolve() == dest.resolve():
    raise SystemExit("Refusing to modify the existing two-policy proof")
raw = src.read_bytes()
expected = "d9e6b04e53a57b0e54458ab96bf048793bbd200967841dceda2f817974773a2f"
if sha256(raw).hexdigest() != expected:
    raise SystemExit(f"Expected the saved two-policy proof sha256 {expected}")
text = raw.decode()


def splice(old, new):
    global text
    if text.count(old) != 1:
        raise ValueError(f"Missing or ambiguous insertion point {old!r}")
    text = text.replace(old, new)


splice("enum Policy { Old, New }", "enum Policy { Old, New, Empty }")
# Independent reference. Scan empty IDs in ascending order, then use old
# last-free order with no recency lookup. The real callback scans candidates.
splice("            *unused.last().unwrap()\n        } else {",
       """            *unused.last().unwrap()
        } else if policy == Policy::Empty {
            (0..snaps.len())
                .find(|&s| unused.contains(&s) && snaps[s].tokens.len() < 16)
                .unwrap_or_else(|| *unused.last().unwrap())
        } else {""")
splice("            Policy::New => candidate::assign(&mut free, wave, hint, victim),",
       """            Policy::New => candidate::assign(&mut free, wave, hint, victim),
            Policy::Empty => candidate::assign(&mut free, wave, hint,
                |c| first_unused(&self.snaps, c)),""")
splice("fn main() {", "fn prior_main() {")
extra = (here / 'cases.rs').read_text()
data = (text + '\n' + extra + '\n').encode()
dest.write_bytes(data)
print("two-policy source sha256", expected)
print("three-policy source sha256", sha256(data).hexdigest())
