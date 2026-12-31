"""Compile the slot hints and admission functions from the two public Git revisions."""
import re
import subprocess
import tempfile
from pathlib import Path

BASE = "bb7b9dad412fb4887fa9b45853baa204cb2198bb"
PATCH = "90966fcdec0c85e13470b31268b2f811594eb520"
HERE = Path(__file__).resolve().parent
SERVER = "serve/src/lib.rs"


def source(rev, path):
    return subprocess.check_output(
        ["git", "show", f"{rev}:crates/{path}"], text=True, cwd=HERE
    )


def function(src, name):
    """The pinned functions have their closing brace at the declaration indent."""
    (start,) = re.finditer(r"^( *)(?:pub )?fn " + name + r"\(", src, re.M)
    end = "\n" + start[1] + "}"
    return src[start.start():src.index(end, start.end()) + len(end)]


def program():
    yield function(source(BASE, SERVER), "pick_batched_slot")
    for name in ("reserve_batched_hint", "assign_batched_slots"):
        yield function(source(PATCH, SERVER), name)
    constants = set()
    for typ, file, name in [
        ("Cuda35", "cuda/src/qwen35.rs", "Q35"),
        ("Cuda4", "cuda/src/qwen4_slots.rs", "Q4"),
        ("Gpu35", "model/src/qwen35_gpu.rs", "Q35"),
        ("Gpu4", "model/src/qwen4_gpu.rs", "Q4"),
        ("Inkling", "model/src/inkling_gpu.rs", "INK"),
    ]:
        const = f"const {name}_BATCH_PREFIX_MIN: usize = 16;"
        hint = function(source(PATCH, file), "batched_slot_hint")
        for rev in (BASE, PATCH):
            src = source(rev, file)
            if const not in src or function(src, "batched_slot_hint") != hint:
                raise ValueError(f"Unexpected hint or prefix threshold in {rev} {file}")
        if const not in constants:
            yield const
            constants.add(const)
        yield f"impl {typ} {{\n{hint}\n}}"
    yield (HERE / "slots.rs").read_text()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as scratch:
        src = Path(scratch) / "matrix.rs"
        exe = Path(scratch) / "matrix"
        src.write_text("\n".join(program()))
        subprocess.run(["rustc", "--edition=2021", "-O", src, "-o", exe], check=True)
        subprocess.run([exe], check=True)
