import json, subprocess, sys
B = "tmp/bin-stock2"
def info_bytes(model, args=()):
    out = subprocess.run([f"{B}/lunatic-local", "info", model, "--ctx", "4096", *args], capture_output=True, text=True).stdout
    gib = None
    for l in out.splitlines():
        ls = l.strip()
        if ls.startswith("weights"):
            gib = float(ls.split()[1])
        elif ls.startswith("memory") and "(" in ls:
            import re
            m = re.search(r"\((\d+) bytes", ls)
            if m:
                gib = int(m.group(1)) / 2**30
    return gib, out
jobs = []
def add(tag, model, prompt, args=(), max_tokens=256, quant_note=""):
    gib, out = info_bytes(model, [a for a in args if a.startswith("--quant")])
    jobs.append({"tag": tag, "model": model, "prompt": prompt, "args": list(args), "max_tokens": max_tokens,
                 "weights_gib": gib, "weights_bytes": int(gib * 2**30) if gib else None, "port": 8100 + len(jobs) % 5,
                 "info_head": [l for l in out.splitlines() if l.strip()][:1]})
P_PROSE = "Explain how a bicycle works, in plain prose with no headings."
add("qwen35-4b-plain", "tmp/models/Qwen3.5-4B-Q4_K_M.gguf", P_PROSE, ["--no-draft"])
add("qwen35-4b-dflash", "tmp/models/Qwen3.5-4B-Q4_K_M.gguf", P_PROSE)
add("hy-mt3", "tmp/models/Hy-MT3-1.8B-Q4_K_M.gguf", "Translate into English: Das Fahrrad ist ein Fahrzeug mit zwei Rädern, das durch Muskelkraft angetrieben wird. Es ist ein beliebtes Verkehrsmittel in Städten, weil es billig, schnell und umweltfreundlich ist. Viele Menschen fahren jeden Tag mit dem Fahrrad zur Arbeit.", ["--no-draft"], 256)
add("nemotron-nano-4b", "tmp/models/nemotron-nano/NVIDIA-Nemotron-3-Nano-4B-Q4_K_M.gguf", P_PROSE, ["--no-draft"])
add("dory2-bf16", "tmp/models/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf", P_PROSE, ["--quant", "bf16"])
add("dory2-q8_0", "tmp/models/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf", P_PROSE, ["--quant", "q8_0"])
add("dory2-q4_1", "tmp/models/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf", P_PROSE, ["--quant", "q4_1"])
json.dump(jobs, open("tmp/m2air/jobs-part1.json", "w"), indent=1)
for j in jobs: print(j["tag"], j["weights_gib"], "GiB", j["info_head"])
