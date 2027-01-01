# pytest-gpu-proof: Enabling Cloud-CPU Continuous Integration for GPU Code with Local GPU Attestation

> **Paper metadata**
>
> - **Authors:** Brian Plancher
> - **Published:** 2026-09-24
> - **Venue:** arXiv (no publication venue in its registry records)
> - **Identifier:** `arXiv:2609.28862v1`
> - **Source URL:** https://arxiv.org/abs/2609.28862v1
> - **Edition:** arxiv:2609.28862v1
> - **Ingest source:** `README/Papers/pdfs/2026-plancher-pytest-gpu-proof-enabling-cloud-cpu.pdf`
> - **PDF SHA-256:** `c633f51c8e8d2255ed433fda8b07309d60313a22c5c3a28375a1c8376f187716`
> - **HTML SHA-256:** `e9314d77d9ac894311a42160723559150d8e8448ae1500edfb7197c90481b8f8`
> - **Evidence Digest:** `3098ef3d6605689bad39cc2869daf195709a656a5cedc560c6203dd087a36b2b`
> - **Ingested:** 2027-01-01
> - **Transcription method:** arxiv-html-to-md.py (exact-version HTML5 AST, gated by check-cleanup.py --mode pdf-html --html-source)

## Related repository material

- **Papers:** [Towards Robust Agentic CUDA Kernel Benchmarking, Verification, and Optimization](./2025-lange-towards-robust-agentic-cuda-kernel-benchmarking.md) — cited in references (arXiv:2509.14279)

- **Plan & brief:** [Plan 002 — Verification pipeline](../Plans/002-verification-pipeline-and-ergonomics-plan.md) · [Research brief](../Guides/.briefs/inference-verification-methodology-find-papers-brief.md) — this search collected the paper for its kernel, scheduler or measurement verification method.

---

## Abstract

GPU acceleration is now routine across robotics, but cloud-hosted GPU continuous integration (CI) runners are expensive, resulting in severe under-testing of GPU-accelerated code. We present `pytest-gpu-proof`, an open-source `pytest` plugin offering a practical middle ground. Tests can be run on a local machine, signed with a receipt of exactly what ran and what it produced, and integrated into standard CPU CI workflows (e.g., `GitHub` Actions). The tool is open source and on PyPI, and we are actively integrating it across our lab’s software stack.

## I Introduction

GPU acceleration is now routine across robotics and the trend is only accelerating. In fact, papers with “GPU” in the title or abstract grew from 25 at IROS and ICRA 2023 combined to 89 at IROS 2025 and ICRA 2026 combined. This includes work developed by industry and academia on topics from across the robotics stack, including: simulation, computer vision, estimation, mapping, planning, control, end-to-end learning and more [7, 6]. This is all occurring at a time when the number of paper submissions across academia is rapidly rising and AI coding tools have not only supported this trend but also led to a proliferation of poorly tested code that is hard to maintain [2, 12, 4, 8].

This underscores that academia, and software engineering more broadly, needs tools that can help low-resourced developers (e.g., common in small academic labs) maintain and test their code through industry best practices like continuous integration (CI) [3, 11].

**local GPU run** (pytest, one-time)

over source tree + marked GPU tests

canonical JSON receipt:

fingerprint $\cdot$ commit $\cdot$ outcomes $\cdot$ skips $\cdot$ env

**Ed25519 sign** (developer’s SSH key)

committed artifact `gpu-proof.json`

**CPU-only CI, every push:** verify

signature (signer’s published GitHub keys)

$\cdot$ source fingerprint at HEAD

$\cdot$ commit ancestry $\cdot$ exact outcome + skip set

$\cdot$ freshness $\cdot$ shard-carry policy

trust boundary: everything here is self-reported by the signer

Fig. 1: The (possibly expensive or time consuming) GPU run is local and is signed. Every following (cloud-based) CI run verifies the signed attestation in seconds and fails on any drift between the attested run and the current tree.

At the same time, while popular cloud-based code repositories like `GitHub` support CI workflows [3, 11] that can run popular testing suites (e.g., `pytest` [10]), running GPU programs in such environments often requires the use of costly advanced features [5]. For all but the largest corporations, cloud-based GPU CI is thus generally avoided. This means that open-source, GPU-accelerated robotics academic software is often severely under-tested despite the fact that this code often contains difficult to detect errors (e.g., data-dependent race conditions [13, 1]).

We address this issue with `pytest-gpu-proof`, a plugin for `pytest` that enables GPU tests to be run locally, cryptographically signed to provide attestation of exactly what ran and what it produced, and integrated into CPU-based CI workflows on popular repositories like `GitHub`. Our plugin is lightweight and easy to install as it only requires `pytest` and an SSH key, and its own CI runs at 100% test coverage. We hope this tool helps enable the explosion of GPU-based robotics software to be better maintained and more reliable. We have released our tool open source under an MIT license at `https://github.com/A2R-Lab/pytest-gpu-proof`, with version 0.4.0 on PyPI (`pip install pytest-gpu-proof`).

## II Plugin Design and Operation

`pytest-gpu-proof` operation can be summed up in one clause: run locally, sign, and verify everywhere.

As shown in Fig. 1, tests that need a GPU are selected with a pytest marker and run locally. We then record the collected test set, per-test outcomes and durations, expected skips, git commit and tree state, the environment and reported GPU, and a SHA-256 fingerprint over the configured source scope (by default every tracked file). This record is serialized as a JSON file and signed with the developer’s existing Ed25519 SSH key (verified later against published `GitHub` keys). The receipt is then committed with the code, and the CI (local or cloud) performs one quick, CPU-only step to verify the receipt. That is, verification recomputes the source fingerprint at HEAD, requires the recorded commit to be the current commit or an ancestor, requires every recorded test to have passed, compares the _exact_ expected-skip set, and applies freshness and clean-tree policies to ensure no edits were made after the signed test receipt.

Beyond simple GPU test markers, our plugin includes a comparison feature that pairs a GPU kernel under test with a (user provided) CPU or GPU reference implementation and records the outcome in the receipt.

`pytest-gpu-proof` supports a variety of different repository policies through the use of a small declarative policy file that e.g., pins the required fingerprint scope, maximum receipt age, recording mode, and an optional test manifest. To ensure that a misspelling cannot silently weaken the policy, unknown policy fields fail verification. For large suites, receipts can be recorded in _shards_ on different machines and merged, with a carry-forward policy that lets shards whose fingerprinted inputs are unchanged ride along without rerunning. Policies can also differentiate between acceptable CI for a single commit as compared to a release (e.g., requiring a full test set run before a release). Finally, policies can specify whether the signer policy is _open_, which enables a valid receipt from any GitHub user (e.g., to support contributor-signed pull requests), or _restricted_, which allowlists specific users for added security (e.g., around releases).

## III What a receipt does and does not prove

With `pytest-gpu-proof`, the claim “the GPU tests pass” is pinned to an exact source tree, commit, test list, outcome set, and date, and is re-checked on every push, so accidental staleness (the dominant failure mode in practice) is caught immediately. However, a receipt remains only an _attestation by a keyholder_, not cryptographic proof of GPU execution as a dishonest signer can sign anything. That being said, this is the same trust model as a signed git tag or release artifact [9], and a _restricted_ signing policy limits that trust to a chosen set of developers.

## IV Conclusion and Future Work

`pytest-gpu-proof` enables CI of GPU projects while keeping expensive GPU compute on local hardware. We hope the workshop discussion will help refine the policy vocabulary and we welcome adversarial feedback on our plugin design and trust model.

## Acknowledgments

We used LLM tools, including Codex and Claude Code, to assist with software implementation, proofreading, and review. All final text and references were edited and reviewed by humans.

## References

[1] A. Betts, N. Chong, A. F. Donaldson, S. Qadeer, and P. Thomson (2012) GPUVerify: a verifier for GPU kernels. In Proc. OOPSLA, External Links:
[2] A. Billard, R. Detry, N. Figueroa, M. Foriest, D. Lee, and K. Yao (2026) Surviving the paper deluge: a one-year study in learning from demonstration [science and technology watch]. IEEE Robotics & Automation Magazine 33 (2), pp. 205–211.
[3] P. M. Duvall, S. Matyas, and A. Glover (2007) Continuous integration: improving software quality and reducing risk. Pearson Education.
[4] A. Ghammam and M. Almukhtar (2026) Ai builds, we analyze: an empirical study of ai-generated build code quality. In Proceedings of the 23rd International Conference on Mining Software Repositories, pp. 727–731.
[5] GitHub (2026) Continuous integration. Note: `https://docs.github.com/en/actions/get-started/continuous-integration`
[6] IEEE RAS (2026) ICRA 2026 technical program. Note: `https://ras.papercept.net/conferences/conferences/ICRA26/program/`
[7] IEEE (2026) IEEE xplore digital library. Note: `https://ieeexplore.ieee.org/`
[8] R. T. Lange, Q. Sun, A. Prasad, M. Faldor, Y. Tang, and D. Ha (2025) Towards robust agentic cuda kernel benchmarking, verification, and optimization. arXiv:2509.14279.
[9] Z. Newman, J. S. Meyers, and S. Torres-Arias (2022) Sigstore: software signing for everybody. In Proc. ACM Conference on Computer and Communications Security (CCS),
[10] pytest (2026) Pytest: helps you write better programs. Note: `https://docs.pytest.org/en/stable/`
[11] M. Shahin, M. A. Babar, and L. Zhu (2017) Continuous integration, delivery and deployment: a systematic review on approaches, tools, challenges and practices. IEEE access 5, pp. 3909–3943.
[12] Z. Wang, C. Wang, Y. Yu, S. Wang, F. Xiong, W. Zhang, et al. (2026) Maintaincoder: maintainable code generation under dynamic requirements. Advances in Neural Information Processing Systems 38, pp. 15399–15436.
[13] Y. Yu, T. Rodeheffer, and W. Chen (2005) Racetrack: efficient detection of data race conditions via adaptive tracking. In Proceedings of the twentieth ACM symposium on Operating systems principles, pp. 221–234.
