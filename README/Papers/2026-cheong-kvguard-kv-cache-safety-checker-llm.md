# KVGuard: A KV Cache Safety Checker for LLM Serving Systems

> **Paper metadata**
>
> - **Authors:** Jonguk Cheong, Myungbin Hwang, Eulgyu Kim, Byoungyoung Lee
> - **Published:** 2026-11-04
> - **Venue:** arXiv (no publication venue in its registry records)
> - **Identifier:** `arXiv:2611.06138v2`
> - **Source URL:** https://arxiv.org/abs/2611.06138v2
> - **Edition:** arxiv:2611.06138v2
> - **Ingest source:** `README/Papers/pdfs/2026-cheong-kvguard-kv-cache-safety-checker-llm.pdf`
> - **PDF SHA-256:** `5be6998e2b7020b6739ee4d5b1727e89d2852995b77db77a77e51f1bfb76bd00`
> - **HTML SHA-256:** `9ac962bc89524c69c5e7632b1ff9bec9dd4664781433ea09912c2411c89736e2`
> - **Evidence Digest:** `e662961c0d30eecf133e494edd010f462fb05f8c1d21cb7b69470b4001120079`
> - **Ingested:** 2027-01-01
> - **Transcription method:** arxiv-html-to-md.py (exact-version HTML5 AST, gated by check-cleanup.py --mode pdf-html --html-source)

## Related repository material

- **Papers:** [Continuous Discovery of Vulnerabilities in LLM Serving Systems with Fuzzing](./2026-zhao-continuous-discovery-vulnerabilities-llm-serving-systems.md) — cited in references (arXiv:2605.11202)

- **Plan & brief:** [Plan 002 — Verification pipeline](../Plans/002-verification-pipeline-and-ergonomics-plan.md) · [Research brief](../Guides/.briefs/inference-verification-methodology-find-papers-brief.md) — this search collected the paper for its kernel, scheduler or measurement verification method.

---

## Abstract.

LLM serving systems keep the KV caches of all concurrent users in one GPU buffer, so a bug in managing it can silently corrupt outputs or leak one user’s data to another. Such bugs rarely crash and surface only as wrong or leaked responses, so they are hard to notice and even harder to trace to their root cause. This paper analyzes 67 such bugs in vLLM, SGLang, and TensorRT-LLM, one of which leaked other users’ prompts and outputs in Cloudflare’s AI service for almost two weeks, and categorizes them by the missing checks that they violate: permission, translation, initialization, and synchronization. Existing GPU memory debugging tools miss almost all of these bugs, because they check CUDA allocations rather than the blocks and slots of each request.

This paper presents KVGuard, a KV cache memory safety sanitizer for PagedAttention LLM serving systems. KVGuard records the decisions of the KV cache manager in shadows and runs the four checks on every decision and every KV cache access, so it detects a violation at the operation that causes it. To keep the overhead low, KVGuard checks the block table of a GPU kernel once, before the kernel runs. For a kernel with PTX, an intermediate representation of CUDA, KVGuard relies on this check alone only if static analysis proves that it covers every access. Because KVGuard builds only on the mechanisms that PagedAttention serving systems have in common, it works with vLLM, SGLang, and TensorRT-LLM. It detects all 67 bugs, including seven newly found, whereas the best existing tool detects 6, and on an H100 it raises median time per output token (TPOT) by 1.02$\times$ to 1.42$\times$ on 8B and 14B models.

## 1. Introduction

In September 2026, Cloudflare found that users of its Workers AI service could see pieces of other users’ prompts and outputs in their own responses (5). Such a leak is a critical security failure, because prompts often carry confidential data. Because nothing crashed, the leak lasted almost two weeks. The root cause of this leak is not an ordinary GPU memory error but an error in KV cache management. The KV cache is a custom memory management layer on top of the GPU memory allocator: a PagedAttention serving system allocates one GPU buffer at startup and manages it on its own, in blocks that it maps, shares, and reuses among the requests of all users. A wrong access to the block of another request thus still lands inside this one live buffer, so the GPU runtime raises no error.

The Cloudflare leak is not an isolated case. This paper analyzes 67 real-world bugs of this layer in vLLM, SGLang, and TensorRT-LLM (Table 1), 60 historical and seven newly found, and 59 of them raise no error. These bugs pass unchecked because PagedAttention borrows paging from virtual memory but not its enforcement. In virtual memory, the MMU checks every access against the page table. In the KV cache, the KV cache manager makes its decisions on the CPU, the GPU accesses the blocks later through a copy of these decisions, the GPU block table, and nothing checks an access against the decisions.

As a result, the KV cache lacks four checks that virtual memory provides: permission, translation, initialization, and synchronization. A permission violation, e.g., writes to a shared block or accesses a freed block: the manager tracks whether each block is free, private, or shared read-only, but the GPU block table carries no permission bits. A translation violation reaches a block unmapped for its request: the GPU block table maps each request’s logical blocks to physical blocks, and a wrong index or entry escapes this mapping. An initialization violation reads a slot that its request never wrote: the manager reuses a freed block without clearing it, so the slot still holds the data of an earlier request, as in the Cloudflare incident. A synchronization violation uses a stale table entry or conflicts with an in-flight operation on another GPU stream without being ordered after it: the GPU runs operations asynchronously on a copied table and across streams, so they can act on outdated decisions.

Existing mechanisms, i.e., GPU memory debugging tools and serving system self-checks, have critical limitations in detecting these bugs. Compute Sanitizer (20), a GPU memory debugging tool, detects at most 6 of the 67 bugs, because it checks CUDA allocations rather than the blocks and slots of each request. Serving system self-checks detect at most 3 of the 67 bugs, because they are ad hoc and not a general solution; e.g., the page tags of Cloudflare (5) detect a read of a block that was reallocated to another request, but miss a write to a read-only block and a read of an uninitialized block.

This paper presents KVGuard, a KV cache memory safety sanitizer for testing and debugging PagedAttention LLM serving systems. KVGuard supplies the four missing checks: it records each decision of the manager in a shadow and checks every use of the KV cache against the shadow. The key insight behind its design is that a KV kernel, i.e., a GPU kernel that accesses the KV cache, reaches the KV cache buffer only through the block indices that it reads from the GPU block table, as a process reaches memory only through its page table. Checking this table once, before the kernel runs, therefore covers every access of the kernel without a check inside it.

Realizing this design raises three challenges. First, the KV cache state exists only as decisions of the manager on the CPU, in code that differs among serving systems. KVGuard therefore observes these decisions through an adapter, which reports them as eight events, e.g., the allocation or the sharing of a block, and records each decision in a CPU shadow as it is made. It checks each decision against the CPU shadow, which detects permission and initialization violations, e.g., the unwritten slots of the Cloudflare incident. Second, GPU operations are asynchronous: a KV kernel uses a decision later than the manager makes it, and operations on different GPU streams are ordered only by explicit synchronization. To handle this asynchrony, KVGuard keeps a GPU shadow, which holds the decisions in effect for the running kernel, and runs a cross-stream order check, which detects a synchronization violation between GPU streams by checking the operations and synchronizations that the serving system issues. Third, checking each access inside a KV kernel is costly, because KV kernels are highly optimized, and they come in many variants, some of which ship without source code. The out-of-kernel check of KVGuard thus leaves the kernel unmodified and applies all four checks to the GPU block table, against the GPU shadow, once before the kernel runs. For a kernel with PTX, KVGuard relies on the out-of-kernel check alone only if static analysis proves that it covers every access.

KVGuard is general across serving systems and deployments. Across serving systems, KVGuard builds only on the mechanisms that PagedAttention serving systems have in common, i.e., block management on the CPU and the GPU block table, so it works with vLLM, SGLang, and TensorRT-LLM. Across deployments, KVGuard also covers the KV data that moves beyond GPU memory and across instances, e.g., with KV cache offload and prefill-decode disaggregation: its offload and transfer checks detect permission and initialization violations at each copy outside a kernel.

On these three serving systems, KVGuard detects all 67 bugs and all 75 injected faults with no false positives, whereas the best existing tool detects 6. It detects the bug behind the Cloudflare leak when the serving system schedules the affected request, before any kernel reads the unwritten block. One newly found bug has the same critical security implication as the Cloudflare leak: it corrupted the outputs of one user with the prompts of another.

KVGuard achieves this detection with overhead suited to testing and debugging. On an H100, it raises median time per output token (TPOT) by 1.02$\times$ to 1.42$\times$ on 8B and 14B models and up to 3.66$\times$ on a 1B model, which Compute Sanitizer slows by 15.9$\times$ to 206$\times$. Under prefill-decode disaggregation on 8B models, median TPOT rises by 1.11$\times$ to 1.17$\times$. KVGuard adds at most 0.42% of the KV cache in GPU memory.

## 2. Background: KV Cache Management

KV cache management is central to the performance and correctness of LLM serving systems. A KV cache (22) stores the key and value vectors that attention layers computed for a request’s prior tokens, so that later decoding steps avoid redundant computation. Because concurrent requests share GPU memory in one batch, KV cache capacity limits batch size (30, 43), making throughput depend on how efficiently the system allocates, tracks, and reuses KV blocks. Correctness likewise depends on this management, as an error lets one request read or overwrite another’s KV cache.

PagedAttention (10) is a paging mechanism that maps each request’s logical blocks to physical blocks in one GPU buffer, adopted by leading LLM serving systems including vLLM, SGLang, and TensorRT-LLM (10, 45, 19).

Figure 1. Overview of LLM serving systems with PagedAttention. The dashed line separates the CPU from the GPU.

As Figure 1 shows, PagedAttention manages the KV cache with four components: (1) the KV cache buffer, (2) the CPU block pool, (3) the CPU block table, and (4) the GPU block table. The KV cache buffer is a single GPU memory region that holds the KV vectors of all requests in fixed-size physical blocks. On the CPU, the KV cache manager allocates these blocks from the CPU block pool, which tracks their reference counts (Ref), and records which blocks each request maps to in the CPU block table. Thus, the CPU makes every block decision in the CPU block table, but the GPU kernels act on its copy, the GPU block table. Although their implementations differ, PagedAttention serving systems have these four components in common, as well as the CUDA API through which they run GPU operations.

Using these components, PagedAttention runs in two phases, block management on the CPU (

1

to

3

) and inference on the GPU (

4

to

8

). For block management, the system allocates the KV cache buffer once at startup via cudaMalloc (

1

) and divides it into physical blocks, PB0 through PB3, of two token slots each. When Req0 ("It is a cat") arrives, the manager allocates PB0 and PB1 from the CPU block pool for its logical blocks LB0 ("It is") and LB1 ("a cat") (

2

). When Req1 ("It is my") arrives later, it shares PB0 for the prefix "It is" and allocates PB2 for LB1, so the reference counts become (2, 1, 1, 0). The manager writes these assignments into the CPU block table (

3

).

During inference, the serving system first copies the metadata that the GPU kernels need to the GPU, e.g., the scheduled CPU block table entries, row lengths, and token positions as the GPU block table (

4

). It then launches its KV kernels, i.e., the cache write kernel and the attention kernel, which it loads once through the CUDA API (

5

). To access a slot, a KV kernel reads a physical block index from the GPU block table (

6

) and computes the slot address in the KV cache buffer from it. A KV kernel thus reaches the KV cache buffer only through the GPU block table. In each layer of the model, the cache write kernel writes new KV vectors, such as "job" in PB2 (

7

), and the attention kernel reads cached slots, such as those in PB0 and PB2 for Req1 (

8

).

**Block Sharing and Permissions.** Prefix caching (45), also called prefix sharing, lets requests with a common prefix share KV cache blocks, such as PB0 for "It is", which saves memory and computation but gives blocks different permissions. A shared block must be read-only, since an overwrite would corrupt the KV vectors that the other requests read, whereas only its own request can write a private block.

Table 1. The 67 real-world KV cache safety bugs per serving system and violated check (a) (P: permission, T: translation, I: initialization, S: synchronization), and the seven newly found in this work (b).

| **(a) Bugs per serving system and violated check** |        |        |       |        |        |             |       |
| -------------------------------------------------- | ------ | ------ | ----- | ------ | ------ | ----------- | ----- |
| System                                             | Total  | P      | T     | I      | S      | Multi-check | New   |
| vLLM                                               | 34     | 15     | 5     | 18     | 11     | 10          | 2     |
| SGLang                                             | 31     | 16     | 1     | 12     | 10     | 7           | 3     |
| TensorRT-LLM                                       | 2      | 2      | 0     | 1      | 0      | 1           | 2     |
| **Total**                                          | **67** | **33** | **6** | **31** | **21** | **18**      | **7** |

| **(b) Bugs newly found by KVGuard** |              |                                                  |       |
| ----------------------------------- | ------------ | ------------------------------------------------ | ----- |
| ID                                  | System       | Triggering features                              | Check |
| N0                                  | vLLM         | Chunked prefill, sliding-window eviction         | S     |
| N1                                  | vLLM         | Multi-module MTP, CPU offload, dense retention   | I     |
| N2                                  | SGLang       | int8 state checkpoint, short request             | I     |
| N3                                  | SGLang       | Speculative grammar decoding, overlap scheduling | P     |
| N4                                  | SGLang       | N-gram, streaming session                        | I     |
| N5                                  | TensorRT-LLM | Variable-width beam search, overlap scheduling   | P/I   |
| N6                                  | TensorRT-LLM | Host KV offload, warmup eviction                 | P     |

**Asynchronous GPU Execution.** The serving system runs inference in _steps_, where each step is a forward pass over a batch of scheduled requests. Steps execute asynchronously at two levels: (1) between the CPU and the GPU, and (2) between GPU streams. Between the CPU and the GPU, the CPU only enqueues operations of a step (i.e., the copy or KV kernels) on a GPU stream, while the GPU runs them later in queued order. Thus, the CPU keeps scheduling requests and allocating or freeing blocks while the GPU is still running the current step. Between GPU streams, operations on different streams are ordered only by an explicit synchronization.

**KV Offload and Transfer.** To scale LLM serving beyond GPU memory and across instances, serving systems also move KV data outside kernels via offloads and transfers. An offload copies physical blocks from the KV cache buffer to CPU memory or storage (30, 14, 6, 15), and a restore copies them back into newly allocated blocks when a later request reuses the prefix. A transfer in prefill-decode (P/D) disaggregation (46, 23) copies a prompt’s KV vectors from a prefill instance into blocks that a decode instance allocated from its CPU block pool in advance. Both run asynchronously on their own GPU streams or background threads.

(a) Virtual memory: hardware translation.

(b) KV cache: software translation.

(c) Initialization.

Figure 2. Virtual memory provides the permission, translation, initialization, and synchronization checks, whereas the KV cache lacks all four.

(a) Case 1: Wrong permission.

(b) Case 2: Wrong translation.

(c) Case 3: Uninitialized read.

(d) Case 4: Wrong synchronization.

Figure 3. Four real-world KV cache safety bugs, one per missing check; in each panel, a thick red arrow marks the violating KV cache access.

## 3. Motivation

Because concurrent users share one GPU KV cache allocation, a wrong access still lands inside the live buffer: the GPU runtime raises no error, while the serving system silently corrupts outputs or breaks request isolation. This section identifies the four checks that the KV cache lacks, each with a real-world bug (§3.1), explains why existing mechanisms miss them (§3.2), and states the design goals of KVGuard (§3.3).

### 3.1. Missing Checks in KV Cache Management

KV cache accesses act asynchronously on a copy of the manager’s decisions without checking against them: the manager decides block mappings on the CPU, and KV kernels, offloads, and transfers later access the cache through the copied GPU block table.

Virtual memory (VM), a mature architecture, has the same gap between management and access but is designed to close it (Figure 2). VM encodes the decisions of the operating system in page table entries that the MMU enforces at every access, and the operating system changes these entries through a fixed protocol. In contrast, the GPU block table encodes only block indices, each KV kernel interprets it in software, and the KV cache manager changes it without any protocol. As a result, the KV cache lacks four checks: permission, translation, initialization, and synchronization. This paper analyzes 67 real-world bugs that these missing checks let through in vLLM (10), SGLang (45), and TensorRT-LLM (19), and categorizes them by the check that each one violates (Table 1). Of these, 60 are historical bugs from issues and pull requests of the three systems from 2024 to 2026 (§6.1), and seven are newly found by KVGuard (N0 to N6). Figure 3 shows one representative bug per check (Case 1 to Case 4).

**Missing Permission Check.** A page table entry carries permission bits, so Process A’s write to the read-only PP0 faults (A1 and A2 in 2(a)). The KV cache manager also decides block permissions, i.e., whether each block is free, private to one request, or shared read-only, but the GPU block table has no bits to record them. Thus, an access to a freed block passes, and Req0’s cache write silently overwrites the shared PB0 (A1 and A2 in 2(b)). Of the 67 bugs, 33 violate permission, such as Case 1 (3(a)), where vLLM restored offloaded KV vectors into shared prefix blocks.

**Missing Translation Check.** The MMU translates every access in hardware with a per-process page table, so Process B’s read of the unmapped VP2 faults (B1 and B2). In contrast, each KV kernel translates its accesses in software by indexing the GPU block table, one table shared by all requests with neither valid bits nor per-request bounds. Thus, Req0’s read of LB2, past its two logical blocks, silently reaches Req1’s PB2 (B1 and B2). Of the 67 bugs, 6 violate translation, such as Case 2 (3(b)), where an over-long input in vLLM made a cache write run past the end of its row.

**Missing Initialization Check.** The operating system zero-fills a page before its reuse crosses a protection boundary, i.e., between processes (2(c)). In the KV cache, a request is the isolation unit, but the manager reuses blocks across requests without clearing them, like malloc. Thus, after Req0 writes and frees PB3, Req1 reads Req0’s KV vectors from it (1 to 4). Zero-filling would not fix this either, because a slot must be written for the expected token position, and attention over zeros or another position’s KV vectors still silently produces wrong outputs. Of the 67 bugs, 31 violate initialization, such as Case 3 (3(c)), where an SGLang transfer filled only part of its blocks, the bug behind the Cloudflare leak (5).

**Missing Synchronization Check.** Both VM and the KV cache hold copies of decisions that can become stale, i.e., the TLB and the GPU block table (M1). VM handles staleness with a protocol (M2): the operating system invalidates stale TLB entries before freeing a page. The MMU is the one point that every access goes through, so a changed decision takes effect for all processes at once. In contrast, the KV cache has no such protocol, so stale entries can stay in the GPU block table. Its accesses also go through no such point: they are queued as operations on different GPU streams, ordered across streams only by an explicit synchronization (§2). Thus, when the manager frees and reuses a block, an operation queued on another stream can still reference it. Of the 67 bugs, 21 violate synchronization, such as Case 4 (3(d)), where vLLM preempted Req0 and reallocated its PB1 to Req1 while a read of PB1 for Req0 was still queued, so the read can return Req1’s KV vectors. A bug can violate several checks, as 18 of 67 bugs do (Table 1).

Table 2. Checks inside the KV cache buffer and deployability of existing mechanisms and KVGuard ($\triangle$: partial coverage).

| Mechanism                                    | KV cache checks           |                           |                           |                           | Deployment                |                           |
| -------------------------------------------- | ------------------------- | ------------------------- | ------------------------- | ------------------------- | ------------------------- | ------------------------- |
| Mechanism                                    | P                         | T                         | I                         | S                         | General                   | Fast                      |
| Compute Sanitizer                            | $\times$                  | $\times$                  | $\triangle$               | $\times$                  | ✓                         | $\times$                  |
| Compute Sanitizer with NVTX blocks           | $\triangle$               | $\times$                  | $\triangle$               | $\triangle$               | ✓                         | $\times$                  |
| Compiler-based (cuCatch, CuSafe, SCuBA)      | $\times$                  | $\times$                  | $\times$                  | $\times$                  | $\times$                  | ✓                         |
| Compiler-based for Triton (Triton-Sanitizer) | $\times$                  | $\times$                  | $\times$                  | $\times$                  | $\times$                  | ✓                         |
| Hardware-assisted (GPUShield, LMI, GPUArmor) | $\times$                  | $\times$                  | $\times$                  | $\times$                  | $\times$                  | ✓                         |
| Canary (GMOD, clARMOR)                       | $\times$                  | $\times$                  | $\times$                  | $\times$                  | ✓                         | ✓                         |
| Serving system self-checks                   | $\triangle$               | $\times$                  | $\times$                  | $\triangle$               | ✓                         | ✓                         |
| **KVGuard**                                  | $\boldsymbol{\checkmark}$ | $\boldsymbol{\checkmark}$ | $\boldsymbol{\checkmark}$ | $\boldsymbol{\checkmark}$ | $\boldsymbol{\checkmark}$ | $\boldsymbol{\checkmark}$ |

### 3.2. Limitations of Existing Mechanisms

Existing memory safety mechanisms cannot close the gap in §3.1 or detect the bugs in Table 1. There are two classes of candidate mechanisms: (1) GPU memory debugging tools and (2) serving system self-checks. GPU memory debugging tools check CUDA allocations (i.e., cudaMalloc buffers) rather than KV cache blocks and requests, whereas serving system self-checks observe KV cache abstractions but check only a few specific cases. Table 2 summarizes each mechanism’s four KV cache checks, generality (no custom compiler, language, or hardware), and overhead.

**GPU Memory Debugging Tools.** GPU memory debugging tools bring the checks of CPU sanitizers (27, 33) to GPU kernels in four categories: binary instrumentation (Compute Sanitizer (20)), compiler instrumentation (cuCatch (34), CuSafe (16), SCuBA (7), and Triton-Sanitizer (40) for Triton kernels), hardware-assisted bounds checking (GPUShield (13), LMI (12), and GPUArmor (35)), and boundary canaries (GMOD (2) and clARMOR (4)). Thus, wrong or stale block references inside the live KV cache buffer pass all of them (e.g., Cases 2 and 4). Compute Sanitizer’s initcheck also misses Case 3, because a prior request already wrote the block’s bytes. Registering each block as an NVTX sub-allocation (21) catches freed and read-only blocks, but its permissions are process-wide rather than per request, so an access to another request’s live block still passes. Compute Sanitizer also slows serving by one to two orders of magnitude (§6.2).

**Serving System Self-Checks.** Serving system self-checks or internal assertions cover only a narrow part of the gap, as three examples show. Allocator-level checks, such as SGLang’s page invariants (28), only compare the CPU-side records of the block pool with one another, e.g., that no block is freed twice, so they miss stale GPU block tables. KV canaries (29) detect corrupted content only when a later read consumes it, and they do not check whether the access was allowed. Cloudflare’s page tags (5) detect a read of a block that was reallocated to another request, but miss writes to read-only blocks and reads of uninitialized blocks.

### 3.3. Design Goals

KVGuard is designed to detect violations of all four checks (permission, translation, initialization, and synchronization) at every manager decision, KV kernel access, offload, and transfer. Its design has three features: early detection, out-of-kernel checks, and generality. Early detection catches a violation at the decision or GPU operation that causes it, not at a corrupted or leaked output. Out-of-kernel checks keep overhead low: KVGuard checks the GPU block table once before a kernel where safe, not each access inside it, and needs no redzones, quarantines, or byte-level shadows. Generality comes from building only on mechanisms common to PagedAttention serving systems (§2), so KVGuard works with vLLM, SGLang, and TensorRT-LLM.

## 4. Design

KVGuard closes the gap between KV cache management on the CPU and asynchronous accesses on the GPU (§3.1) by recording every manager decision in a shadow and checking every decision and KV cache access against it.

Figure 4. Overview of KVGuard (offload and transfer checks omitted).

KVGuard runs the four checks that the KV cache lacks (§3.1), and each check is one comparison. The permission check (P) compares the request that an access serves against the permission that the shadow records for the accessed block. The translation check (T) compares the block that an access reaches against what the GPU block table entry of its request points to. The initialization check (I) compares the token position that a read expects against the position that the shadow records for the slot. The synchronization check (S) compares each GPU block table entry against the manager’s current mapping in the shadow, to reject stale entries, and compares each GPU operation against in-flight operations, to check that they are correctly synchronized.

Figure 4shows how KVGuard records the decisions and where it runs these checks, on the serving system of Figure 1. First, an adapter (§4.1) reports each decision on the CPU block pool (

1

) and the CPU block table (

2

) as an event, and KVGuard records the decisions in a CPU shadow and copies them to a GPU shadow ahead of the kernels of each step (

3

). Second, the CPU-side checks (§4.2) run when the manager makes a decision or the serving system issues a GPU operation through the CUDA API (

4

). Third, the GPU-side checks (§4.3) cover every access of a KV kernel to the KV cache buffer. At kernel load (

4

), static analysis decides whether the out-of-kernel check (

5

), which checks the GPU block table once before each launch, covers every access. Finally, the offload and transfer checks (§4.4) run at accesses outside KV kernels. Table 3 lists these mechanisms and their checks.

Table 3. KVGuard mechanisms and the checks (§3.1) each applies (P: permission, T: translation, I: initialization, S: synchronization).

| Mechanism                          | Applied to              | Against     | P   | T   | I   | S   |
| ---------------------------------- | ----------------------- | ----------- | --- | --- | --- | --- |
| CPU-side checks (§4.2)             |                         |             |     |     |     |     |
| CPU block pool checks              | Allocations and frees   | CPU shadow  | ✓   |     |     |     |
| CPU block table checks             | Changed table entries   | CPU shadow  | ✓   |     | ✓   |     |
| Cross-stream order checks          | GPU operations          | Order trace |     |     |     | ✓   |
| GPU-side checks (§4.3)             |                         |             |     |     |     |     |
| Out-of-kernel check                | GPU block table entries | GPU shadow  | ✓   | ✓   | ✓   | ✓   |
| Offload and transfer checks (§4.4) |                         |             |     |     |     |     |
| Offload checks (GPU)               | Offload copies          | GPU shadow  | ✓   |     | ✓   |     |
| Transfer checks (CPU)              | Transferred slots       | CPU shadow  | ✓   |     | ✓   |     |

### 4.1. Adapter and Shadows

Because a bug can leave the serving system’s own records wrong, KVGuard builds its record of the decisions from events rather than from the state of the serving system. An adapter reports these events, and KVGuard keeps the decisions in two shadows: a CPU shadow and a GPU shadow.

**Adapter.** For generality, the adapter hooks only the CPU-side components that PagedAttention serving systems have in common (§2), so it observes the manager’s decisions in the same way on different serving systems. The adapter therefore maps the manager’s decisions to eight events. At startup, Pool and Table events register the layouts of the KV cache buffer and the GPU block tables. During runtime, Alloc, Free, Share, and Assign events report the serving system’s decisions on blocks and block table entries, and Begin and End events report the start and completion of each operation, i.e., a step, an offload copy, or a transfer. In addition, an interposer on the CUDA API observes kernel loads, kernel launches, memory copies, and synchronizations.

Figure 5. The CPU shadow and the GPU shadow of KVGuard, next to the block tables of the serving system, on the example of Figure 1.

**CPU Shadow and GPU Shadow.** KVGuard keeps two shadows because a KV kernel uses a decision later than the manager makes it. The CPU shadow holds the decisions as of the latest event, whereas the GPU shadow holds the decisions in effect for the running kernel. To this end, KVGuard enqueues a copy for the GPU shadow in front of KV kernels, so the GPU shadow changes at the same point of the stream as the GPU block table that the kernels read. For example, in Figure 5, the manager allocates PB3 to Req0 while the attention kernel of step $k$ is still in flight, i.e., launched but not yet completed. The CPU shadow records this allocation at once in the permission of PB3 (

1

), when the manager writes the new entry into its CPU block table (

2

). The copy that KVGuard enqueues for the next step (

3

) then carries the allocation to the GPU shadow (

4

), together with the new entry of the GPU block table (

5

), so the attention kernel of step $k$ is still checked against the earlier decisions.

Figure 6. GPU shadow of PB0 (two slots, four layers) across its lifecycle; check marks and crosses show accepted and rejected accesses.

**Fields in the Shadow.** Both shadows track blocks and slots rather than individual buffer bytes, to keep memory overhead low. For each block, permission records whether the block is free, unassigned (allocated but not yet assigned to a request), private to one request, or shared by several requests. For each request, the shadows also record its live logical-to-physical block mapping. For each slot, the slot metadata records what was written into the slot: position holds the token position, and layers, in the GPU shadow, holds one bit per layer, because each layer writes its own KV vectors into the slot. Figure 6 shows how these fields change across the lifecycle of one block and which accesses pass in each state.

### 4.2. CPU-Side Checks

The three CPU-side checks run when the manager makes a decision or issues a GPU operation, catching violations early. They run on a separate monitor thread so they do not slow the serving system’s scheduling thread.

**CPU Block Pool Checks (P).** The CPU block pool checks apply the permission check to each allocation and free, against the permission of the block in the CPU shadow. Alloc must take a free block, and Free must release an allocated block, which rejects, e.g., a double free.

**CPU Block Table Checks (P, I).** The CPU block table checks apply the permission and initialization checks to the CPU block table entries that each step changes, against the CPU shadow. For permission, an entry must point to a block that its request can access, and the entries of two requests can point to the same block only when that block is shared. For initialization, every token position that the serving system counts as written must also be marked written in the slot metadata. Case 3 (3(c)) violates this property.

Figure 7. A correctly ordered cache write (1) and offload (4).

**Cross-Stream Order Checks (S).** The cross-stream order checks enforce synchronization across GPU streams, where operations are ordered only by an explicit event signal and wait (§2). For example, in Figure 7, stream 0 signals event e (

2

) after its cache write (

1

), and stream 1 waits on e (

3

), ordering the offload (

4

) after the cache write. Because the serving system issues every operation, including signal and wait, through the CUDA API, KVGuard records them in an order trace and checks their order on the CPU. Specifically, KVGuard regards an operation as in flight from its launch until a synchronization of the serving system shows that it has completed, e.g., when the serving system waits for the output of a step, and detects an operation that conflicts with an in-flight operation without being ordered after it. KVGuard regards two operations as conflicting when they access the same slot or the same GPU block table and at least one of them writes it. For example, without the wait (

3

) in Figure 7, the offload is not ordered after the cache write, so KVGuard detects it. Similarly, in Case 4 (3(d)), the attention kernel that reads PB1 for Req0 is still in flight when the cache write of Req1 fills the reallocated PB1, so KVGuard detects the cache write.

(a) Check at each access.

(b) Out-of-kernel check.

Figure 8. How the out-of-kernel check replaces (a) the checks at each access with (b) one check per GPU block table entry.

### 4.3. GPU-Side Checks

Even when every decision is valid, a KV kernel can perform a wrong KV access, e.g., by looking up a wrong block table entry as in Case 2 (3(b)). KVGuard therefore applies all four checks to every KV kernel access on the GPU. Checking each access inside the kernel is costly, however, because it adds branches and memory accesses to the inner loops of attention kernels (8(a)). KVGuard therefore checks a kernel once, before it runs, wherever static analysis proves that this out-of-kernel check covers every access (8(b)).

**Out-of-Kernel Check (P, T, I, S).** Because a KV kernel reaches the KV cache buffer only through block indices read from its registered GPU block table, checking those table entries once covers every access at low overhead. The out-of-kernel check therefore runs as a separate kernel, immediately before the KV kernel on the same stream, and applies the four checks to the entries in the row of each request, each of which must point into the KV cache buffer, and to the slots of the blocks that these entries point to. For example, in Case 2 (3(b)), the row length of the request exceeds its row’s capacity, so the launch fails the translation check before the cache write runs. For generality, the out-of-kernel check and static analysis rely only on the GPU block table, the GPU-side mechanism that PagedAttention serving systems have in common (§2). To find the KV cache buffer, the GPU block table, and the row lengths among the arguments of the KV kernel, the out-of-kernel check uses an argument map, which is manually written once per kernel family, i.e., once for the variants of one kernel template.

**Static Analysis.** Static analysis decides whether the out-of-kernel check covers a kernel, i.e., whether every access of the kernel goes through its GPU block table as intended. It proves this as three properties of every access: (1) the access uses a block index read from a GPU block table entry in the row of its request, (2) the access stays inside the block that this entry points to, and (3) the access does not go past the last token of its request, i.e., its token position is below the row length. With these properties, the kernel accesses only slots that the out-of-kernel check has checked. The analysis runs once per KV kernel, on its PTX, the intermediate representation of a CUDA kernel, so it also covers kernels that ship without source code. Its proof holds under preconditions on a launch, e.g., that the GPU block table is not null, which KVGuard checks at each launch.

Figure 9. Static analysis of a KV access of an attention kernel.

Table 4. The three steps of static analysis and failure conditions.

| Step                   | Failure condition                                                                                                                                  |
| ---------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1 Follow block indices | A block index passes through an instruction or a call that the analysis does not model, or a read of shared memory cannot be matched to its write. |
| 2 Remove unused paths  | A remaining path accesses the KV cache buffer without a table read.                                                                                |
| 3 Prove bounds         | The inequalities do not decide a bound.                                                                                                            |

Figure 9shows how the analysis proves these properties for one access, in three steps. First, it follows the block index from its table read to the access (

1

), through registers and shared memory, where other threads read it. Second, it removes the paths that are never taken under PagedAttention, e.g., the path for a null GPU block table (

2

). Third, it expresses the loop bounds and branches around the access as linear inequalities and proves that the access stays inside its block and below the row length on every path (

3

).

Static analysis is conservative, which keeps the out-of-kernel check sound. As shown in Table 4, each step gives no proof for what it does not model. A kernel without a full proof falls back to the in-kernel check: a kernel rewriter inserts code into its PTX that checks each access against the GPU block table entry that its block index was read from. Because the in-kernel check enforces the same properties at run time, it also tests the analysis: on a kernel with a proof, the two checks must agree. Static analysis thus decides only where a check runs, and KVGuard reports a kernel that it can neither prove nor rewrite as not covered. The only exception is a kernel that ships without PTX, which runs with the out-of-kernel check alone, through its argument map.

### 4.4. Offloads and Transfers

(a) KV offload with a wrong restore.

(b) Short KV transfer of Case 3.

Figure 10. An offload and a transfer under KVGuard.

Offloads and transfers access the KV cache buffer outside KV kernels (§2), so the GPU-side checks do not observe them. Both are performed by copy operations, each of which reads source slots and writes destination slots, like the accesses of a KV kernel. KVGuard therefore covers them in two ways: (1) it checks each copy made by an offload or a transfer as an access, and (2) it carries the slot metadata along with the KV data, beyond GPU memory and across instances.

**Checking a Copy (P, I).** The offload and transfer checks apply the permission and initialization checks to the read of the source slots and to the write of the destination slots of each copy. An offload check runs on the GPU stream immediately before each offload or restore copy, and a transfer check runs on the CPU at both ends of a transfer, when the sender hands over its KV data and when the receiver accepts delivery. For example, the restore of Case 1 (3(a)) writes into shared prefix blocks, so it fails the permission check at the restore.

**Carrying Slot Metadata.** A copy that passes these checks can still bring wrong content, because a copy does not say which token positions its destination should hold. KVGuard therefore moves the slot metadata with the KV data, so that the first use of the moved slots is checked against what they really hold. In 10(a), the offload reads PB1 (

1

) and writes it to the CPU memory block CB1 (

2

), and positions 2 and 3 go with it (

3

). A wrong restore then reads another CPU memory block, CB0 (

4

), and writes it into PB3 (

5

), together with positions 0 and 1 (

6

). The restore itself violates neither check: CB0 is initialized, and PB3 belongs to Req0. KVGuard detects the mismatch when Req0 first uses PB3: the read of position 2 fails the initialization check (

7

). Similarly, in 10(b), the short transfer of Case 3 passes its checks at the sender (

1

) and at the receiver (

2

), because every delivered slot is valid, but PB1 stays uninitialized. When the decode instance schedules the request for its first step, it regards PB1 as initialized, so the CPU block table checks detect this decision (

3

), and the GPU-side checks detect it again when an attention kernel first reads PB1 (

4

).

## 5. Implementation

KVGuard is implemented for vLLM 0.32.0 (10), SGLang 0.5.22 (45), and TensorRT-LLM 1.2.1 (19) in 66,485 lines of Python, C++, and CUDA, of which the kernel rewriter and static analysis take 21,656. Only the adapters and the argument maps are written per serving system, and the adapters take 14% of the lines.

**Adapters and Interposer.** Each adapter loads with its serving system (vLLM’s plugin entry point, a sitecustomize module in SGLang’s scheduler, and LD_PRELOAD for TensorRT-LLM’s block manager), wraps the functions of the CPU block pool, and reads the changed CPU block table entries at each step. SGLang keeps its block indices on the GPU, so its adapter copies them to the CPU asynchronously, and the CPU-side checks for SGLang can run one or more steps after a decision. The CUDA API interposer is an LD_PRELOAD library that wraps the lowest layer of the CUDA API, and the monitor thread takes the events from a lock-free ring.

**Static Analysis and Kernel Rewriter.** Static analysis runs offline, and KVGuard uses a proof only for a launch of code with the same hash as the analyzed code. The kernel rewriter, which implements the fallback in-kernel check, is a forward dataflow pass over the PTX of a kernel, which follows each block index through registers, shared memory, and warp shuffles and compiles the rewritten PTX with ptxas. For a kernel that ships as machine code only, KVGuard compiles the unmodified source with the build’s own compiler and flags and uses the resulting PTX only where the compiled code equals the shipped code. TensorRT-LLM ships its KV kernels, including FMHA, MMHA, and XQA, as machine code only, and KVGuard does not rebuild them, so it checks them with the out-of-kernel check alone, through argument maps. Any other kernel launch that accesses the KV cache buffer without a rewrite or argument map is reported as not covered.

**CUDA Graphs.** Serving systems capture a step’s kernels into a CUDA graph and replay it on later steps. KVGuard therefore launches the out-of-kernel check (or rewritten kernel) during capture, so it runs inside the graph on each replay’s GPU block table and row lengths.

**Violation Reports.** When a check fails, KVGuard records a report that identifies the violation by its kind, request, block, slot, layer, and step. KVGuard can stop at the first violation or keep the serving system running and collect the reports.

## 6. Evaluation

This section evaluates whether KVGuard meets its design goals in §3.3. It answers three research questions:

- Q1.

**Bug Detection.** Does KVGuard detect the bugs that existing tools miss, early and without false positives (§6.1)?

- Q2.

**Runtime Overhead.** How much overhead does KVGuard add, and where does it come from (§6.2)?

- Q3.

**Generality.** Does KVGuard work across serving systems and deployments (§6.3)?

**Platform and Workloads.** End-to-end and GPU breakdown experiments run on one NVIDIA H100 (80 GB), multi-GPU experiments run on two or four H100s on one or two machines, and bug detection, kernel-level, and memory experiments use one NVIDIA RTX A6000 (48 GB). The serving experiments evaluate four models on ShareGPT V3 (26) with Poisson arrivals: Llama 3.2 1B (8), Qwen 3.5 4B (a hybrid model), Llama 3.1 8B, and Qwen 2.5 14B (42).

**Configurations and Metrics.** Baseline runs a serving system without KVGuard, and KVGuard runs it with all checks enabled. Both configurations keep the CUDA graphs of the serving systems enabled (§5), except for TensorRT-LLM in the KV cache offload experiment. The performance metrics are the median time per output token (TPOT) and the median time to first token (TTFT), and a slowdown is the ratio of KVGuard to Baseline. Kernel-level experiments run one kernel in a harness outside a serving system.

### 6.1. Bug Detection

KVGuard detects every real-world bug and every injected fault of this evaluation, without false positives.

**Real-World Bugs.** The 67 bugs in Table 1 comprise 60 historical bugs and seven newly found by KVGuard in current releases. They are selected from 228 candidates: a historical bug is included when it is a KV cache memory safety bug that reproduces end to end on its buggy revision and has a fix pull request, which excludes availability bugs and memory leaks. Each bug is replayed on its buggy revision via a per-release adapter (§5). Because comparing outputs with a run without the bug exposes only 20 of the 67 bugs (Table 5), a historical bug counts as detected only when the report matches the code changed by its fix pull request.

**Injected Faults.** The injected faults form three sets, each with clean controls. First, a logical fault causes a running serving system’s KV cache manager to make a wrong decision, e.g., freeing a live block. Second, a table fault gives a KV kernel a wrong GPU block table entry. Finally, an indexing fault leaves the table valid but makes the kernel index wrongly, e.g., by omitting a row-length check. Table and indexing faults are injected at kernel level, and seven of the indexing faults are mutations of the PTX of FlashAttention-2. Out-of-scope faults such as memory leaks are excluded.

Table 5. Detected real-world bugs (Table 1) and injected faults. In parentheses: only a wrong output or an error; n/a: not applicable.

| Tool or configuration                      | Real bugs | Logical faults | Table faults | Indexing faults |
| ------------------------------------------ | --------- | -------------- | ------------ | --------------- |
| **KVGuard****(full)**                      | **67/67** | **44/44**      | **17/17**    | **14/14**       |
| KVGuard w/o CPU-side checks                | 51/67     | 43/44          | 17/17        | 14/14           |
| KVGuard w/o GPU-side checks                | 47/67     | 19/44          | 0/17         | 0/14            |
| KVGuard w/o offload and transfer checks    | 58/67     | 44/44          | 17/17        | 14/14           |
| **Compute Sanitizer (20)**                 |           |                |              |                 |
| memcheck, all or KV kernels only           | 2/67      | 1/44           | 10/17        | n/a             |
| memcheck, NVTX blocks (21)                 | 6/67      | 10/44          | 14/17        | n/a             |
| initcheck, NVTX blocks (21)                | 0/67      | 12/44          | 1/17         | n/a             |
| **Serving-system-level checks**            |           |                |              |                 |
| SGLang KV Canary (29)                      | 1/67      | 6/44           | n/a          | n/a             |
| KV Canary, ported (29)                     | 3/67      | 21/44          | n/a          | n/a             |
| SGLang page invariants (28)                | 2/67      | 5/44           | n/a          | n/a             |
| GIFT-style ownership (31)                  | 2/67      | 20/44          | n/a          | n/a             |
| Output difference (GRIEF-style) (44)       | 0/67 (20) | 0/44 (33)      | n/a          | n/a             |
| Serving system alone                       | 0/67 (8)  | 0/44 (10)      | n/a          | n/a             |
| **Kernel-level GPU tools**                 |           |                |              |                 |
| GMOD, CuSafe, Triton-Sanitizer (2, 16, 40) | n/a       | n/a            | 0/17         | n/a             |

**Results.** Table 5 shows that KVGuard detects all 67 bugs, including the bug behind the Cloudflare incident (Case 3 in §3.1), and every injected fault, with no false positives on the clean controls. On the fixed revision of each historical bug, KVGuard no longer reports the bug. For indexing faults, static analysis rejects every mutated kernel, so the in-kernel check (§4.3) runs and detects all of them, whereas the out-of-kernel check alone detects none. Conversely, on the kernels that have a proof, the two checks agree: with the in-kernel check in place of the out-of-kernel check, the serving runs of vLLM and SGLang pass on every access with identical outputs. Each mechanism of §4 is necessary for full detection, and the GPU-side checks matter most: without them, KVGuard misses 20 bugs and all table and indexing faults.

KVGuard also detects each bug at or before the operation that violates a check, not at an output. It detects 37 of the 67 bugs on the CPU before the affected kernel launches, 21 with the out-of-kernel check, right before the violating kernel runs, and 9 at an offload or transfer copy. In contrast, the serving system alone raises an error for only 8 bugs, and comparing outputs exposes only 20, after generation completes. The CPU-side checks run a median of 56.3 $\mu$s after the decision on vLLM and TensorRT-LLM, and one or more steps later on SGLang (§5). For example, N1 corrupted another request’s output by caching an unloaded block under CPU offload so a prefix hit read another user’s KV vectors.

Three rows of two panels for vLLM, SGLang, and TensorRT-LLM: grouped bars of the normalized median TPOT (left) and TTFT (right) slowdown per model size and request rate, each with an error bar for the range of three runs, on a shared linear y-axis per column.

Figure 11. TPOT (left) and TTFT (right) slowdown of KVGuard. Each bar shows mean and range of three runs.Three rows of two panels for vLLM, SGLang, and TensorRT-LLM: grouped bars of the normalized median TPOT (left) and TTFT (right) slowdown per model size and request rate, each with an error bar for the range of three runs, on a shared linear y-axis per column.

**Comparison with Other Tools.** KVGuard detects all 67 real-world bugs, whereas the best other tool detects only 6 of them (Table 5). Each tool runs in its original form or in a port to the KV cache that attaches where KVGuard attaches, and it detects a bug only when its report identifies the block, slot, request, or access involved and its clean control stays silent. Compute Sanitizer runs memcheck and initcheck on all or only KV kernels, with or without NVTX blocks (§3.2). Of the other ports, the ported KV Canary reimplements SGLang’s canary for all three serving systems, and GIFT-style ownership checks only which user owns an accessed block.

### 6.2. Runtime Overhead

**End-to-End Latency.** The runtime overhead is largest on the smallest model and shrinks as the model grows (Figure 11). KVGuard raises the median TPOT by 1.02$\times$ to 1.42$\times$ on Llama 3.1 8B and Qwen 2.5 14B, and by up to 3.66$\times$ on Llama 3.2 1B, whose steps are the shortest. On the hybrid Qwen 3.5 4B, where KVGuard also checks the recurrent-state pool, the slowdown peaks at 2.55$\times$ on SGLang at 16 req/s, where the added CPU time per step pushes the concurrency toward the cap of SGLang’s recurrent-state cache.

Three-panel line chart with shared log y-axis comparing median and p99 end-to-end latency in seconds on vLLM, SGLang, and TensorRT-LLM.

Figure 12. End-to-end latency of KVGuard on Qwen 2.5 14B.Three-panel line chart with shared log y-axis comparing median and p99 end-to-end latency in seconds on vLLM, SGLang, and TensorRT-LLM.

The user-visible latency also changes only moderately on the larger models (Figure 12): on the 8B and 14B models, the p99 end-to-end latency grows by 1.04$\times$ to 1.42$\times$, and KVGuard keeps 87% to 100% of the output throughput of Baseline. The tail grows more on Llama 3.2 1B, by up to 4.52$\times$. The median TTFT rises by at most 2.64$\times$ (Figure 11). Each result is the mean of three repeats, and the error bars of Figure 11 show their range.

Grouped bar chart with distinct hatches showing normalized TPOT slowdown of memcheck, memcheck-kv, memcheck-kv with NVTX blocks, and KVSan on vLLM, SGLang, and TensorRT-LLM at 1 and 4 req/s on a log scale.

Figure 13. Compute Sanitizer and KVGuard on Llama 3.2 1B.Grouped bar chart with distinct hatches showing normalized TPOT slowdown of memcheck, memcheck-kv, memcheck-kv with NVTX blocks, and KVSan on vLLM, SGLang, and TensorRT-LLM at 1 and 4 req/s on a log scale.

**Comparison with Compute Sanitizer.** Compute Sanitizer costs one to two orders of magnitude more than KVGuard (Figure 13), although it detects far fewer bugs (Table 5). On Llama 3.2 1B, memcheck slows the median TPOT by 15.9$\times$ to 206$\times$, against 1.10$\times$ to 2.35$\times$ for KVGuard. Its best configuration for detection, memcheck on the KV kernels with NVTX blocks, costs 163$\times$ to 479$\times$ on vLLM and SGLang. The cost lies in binary instrumentation itself: at kernel level on FlashAttention-2 on the RTX A6000, instrumenting every access without any check already costs 14.89$\times$ to 20.01$\times$ with NVBit (37) and 4.48$\times$ to 5.23$\times$ with Compute Sanitizer’s patching API, against 1.04$\times$ to 1.22$\times$ for the out-of-kernel check of KVGuard. Compute Sanitizer is the only existing GPU tool that runs end to end on all three systems; others require custom compilers or hardware, or are bypassed by PyTorch’s caching allocator (§3.2).

(a) CPU side, Llama 3.2 1B.

(b) GPU side, FlashAttention-2.

Figure 14. Cost breakdown of KVGuard on one H100.Two subfigures side by side: (a) vertical stacked bars of CPU time per output token for the CPU block table checks and the CPU block pool and order checks across vLLM, SGLang, and TensorRT-LLM; (b) vertical grouped bars of FA2 GPU slowdown for the in-kernel and the out-of-kernel check across five shapes.

**CPU-side Check Overhead.** Most of the overhead that remains on the smallest model is CPU-side. On Llama 3.2 1B, KVGuard adds 1.0 to 1.7 ms of CPU work to each step on vLLM and SGLang, which is comparable to a Baseline step of this model (1.55 to 2.27 ms) and explains why the relative overhead falls on the 8B and 14B models. About half of this work goes to the CPU-side checks (14(a)), and the rest prepares the GPU-side checks of the step. TensorRT-LLM has the highest CPU cost per step (4.29 ms) but the lowest slowdown, because its steps carry 3.1$\times$ more tokens and its Baseline step of the same model takes 11.3 to 64.6 ms.

**GPU-side Check Overhead.** The GPU-side cost stays low because every KV kernel of the serving runs uses the out-of-kernel check alone (14(b)). On FlashAttention-2, the out-of-kernel check costs only 1.12$\times$ to 1.21$\times$, because it checks each table entry once, whereas the in-kernel check costs 4.78$\times$ to 10.64$\times$, because it runs at every access in the inner loop. Rewriting a kernel for the in-kernel check costs time only at startup, when the rewritten kernel is compiled: 197 s on vLLM’s first startup and 1.0 s afterwards, once the rewritten kernels are cached. Static analysis is a one-time offline cost per kernel binary: with 16 processes on a 20-core Intel Core i7-14700K, analyzing the KV kernels of vLLM and SGLang takes 8.3 minutes, and one kernel takes at most 2.3 CPU minutes.

**Memory Overhead.** KVGuard adds little memory, because its shadows track blocks and slots rather than each byte of KV vectors: on vLLM and SGLang, 82 to 132 MiB of GPU memory (at most 0.42% of the KV cache) and 348 to 424 MiB of CPU memory. A 16-token block carries only 224 B of GPU shadow, at most 0.043% of its KV vectors, so most of the added GPU memory is fixed-size buffers.

### 6.3. Generality

**Serving Systems.** All results above hold on vLLM, SGLang, and TensorRT-LLM with the same checks, because only the adapters and the argument maps depend on a serving system implementation (§5). The adapters need maintenance across releases, but this cost is small: updating them to the December 2026 releases of vLLM and SGLang changed 1.9% of their lines and nothing else in KVGuard. With only this adapter update and no core changes, KVGuard detects a silent P/D race merged after the corpus freeze (vLLM #69905) on its buggy commit and not on its fix.

**KV Cache Offload.** KVGuard keeps the decode overhead moderate under continuous KV cache offload and restore. The GPU KV pool holds half of the 32 prefixes that the workload replays over three rounds, so every round offloads and restores blocks. The steady-state median TPOT rises by 1.05$\times$ to 1.16$\times$ on Llama 3.1 8B and by 1.08$\times$ to 2.31$\times$ on Llama 3.2 1B. The median TTFT rises by 1.74$\times$ to 2.89$\times$ on vLLM and SGLang, which restore several blocks in one copy, and by 10.0$\times$ to 10.7$\times$ on TensorRT-LLM, which restores one block at a time. By itself, an offload check adds 3.8% to the copy of a 32 KiB block.

**Multi-GPU Deployments.** KVGuard also supports multi-GPU and multi-instance deployments under data parallelism (DP), tensor parallelism (TP), and P/D disaggregation (Figure 15), which also exercises the transfer checks (§4.4).

Grouped bar charts of the normalized TPOT and TTFT slowdown at 2, 8, and 16 req/s on shared linear y-axes: ten DP and TP deployments across vLLM, SGLang, and TensorRT-LLM in two rows (TPOT, TTFT), and four P/D disaggregation deployments in a third row (TPOT left, TTFT right).

Figure 15. TPOT and TTFT slowdown under DP/TP (top) and P/D disaggregation (bottom). Each bar shows mean and range of three runs.Grouped bar charts of the normalized TPOT and TTFT slowdown at 2, 8, and 16 req/s on shared linear y-axes: ten DP and TP deployments across vLLM, SGLang, and TensorRT-LLM in two rows (TPOT, TTFT), and four P/D disaggregation deployments in a third row (TPOT left, TTFT right).

KVGuard checks each GPU against its own shadows: in the 33 serving runs of Figure 15, it reports no false positives across 84 processes, 1.52 million steps, and 7,680 P/D transfers. It also localizes a fault: a wrong block table entry injected on one of two GPUs is detected on that GPU alone.

Under DP and TP, KVGuard raises the median TPOT by 1.07$\times$ to 2.23$\times$ (Figure 15, top). vLLM stays close to its slowdown on one GPU, whereas TP costs more on SGLang and TensorRT-LLM. The one outlier is TensorRT-LLM with Llama 3.1 8B at 16 req/s (3.16$\times$), where the throughput falls to 76% of Baseline, because Baseline is already saturated at this rate and KVGuard’s per-step CPU overhead nearly doubles in-flight concurrency, from at most 68 to at least 89 requests. Under P/D disaggregation on Llama 3.1 8B, the TPOT slowdown is 1.11$\times$ to 1.17$\times$, near that on one GPU (Figure 15, bottom). With SGLang’s instances on two H100 machines, the TPOT slowdown is 1.12$\times$ to 1.13$\times$ at 2 and 4 req/s, and KVGuard keeps 98.4% to 99.0% of Baseline’s throughput. In this deployment, KVGuard also detects two injected faults: a wrong block order on the prefill instance and a short transfer on the decode instance (Case 3 in 3(c)).

## 7. Discussion

**Kernel Coverage.** KVGuard checks accesses inside a kernel only where its PTX is available. With PTX, static analysis proves all three properties (§4.3) for every KV kernel that vLLM and SGLang launch. TensorRT-LLM is evaluated as a third party uses it, with KV kernels that ship as machine code only and run through argument maps. A developer with kernel source can rebuild it to PTX (§5), as ASan (27) requires recompilation. The kernel then gets a proof, the in-kernel check, or a not covered report. PTX alone does not guarantee a proof. Only 864 of the 1,856 FlashAttention-2 variants have a full proof, and KVGuard does not yet check the tensor-map (TMA) accesses of TensorRT-LLM’s Hopper attention kernels, so whether these kernels would be proven is untested. Without PTX, KVGuard still detects every violation in the GPU block table or the shadows, including all 67 bugs (Table 1). It misses only an indexing error inside the kernel.

**Out-of-Scope Bugs.** KVGuard checks whether a decision or an access is consistent with the decisions that the manager reported (§4.1), not whether a decision is right in itself. For example, when a hash collision in prefix caching (41) makes the manager share a prefix block between unrelated requests, KVGuard records the sharing as valid. KVGuard also does not check numerical correctness.

## 8. Related Work

**Memory Safety for GPU Applications.** Prior GPU memory safety tools protect CUDA allocations and allow KV cache violations inside the buffer (§3.2). RoTS (24) and cuTile Rust (3) hoist statically provable GPU bounds checks to CPU-side launch preconditions. KVGuard’s out-of-kernel check also runs at launch, but differs in three ways: it needs no custom compiler or language, judges data-dependent GPU block table contents rather than allocation bounds alone, and enforces all four per-request checks.

**Sanitizers for Custom Allocators and Bug Finding.** Custom allocators carve software-defined objects out of a large region, hiding their boundaries and lifetimes from ASan (27). CPU tools such as CMASan (9), temporal safety tools (CETS (18), DangNULL (11)), and initialization checkers (MemorySanitizer (33), UniSan (17)) protect objects inside custom allocators, while capability systems (CHERI (38), Arm MTE (1), HDFI (32)) bind rights to pointers or memory in hardware. In contrast, KVGuard checks each request’s accesses against KV cache manager decisions for GPU-resident blocks shared across a batch, without redzones or quarantines, as a debugging sanitizer rather than an exploit mitigation. Fuzzers such as GRIEF (44) (for LLM serving) and cuFuzz (36) (for CUDA) inherit this blind spot: they rely on crashes, output replay, or allocation-level sanitizers that miss silent violations like Case 4, and can use KVGuard as a KV-cache-aware oracle.

**KV Cache and LLM Inference Security.** Prior work shows three other threats to LLM inference: prefix cache poisoning through hash collisions (41), timing side channels over shared KV blocks (39), and exploitable shape and index errors of GPU kernels in From Prompt to Pwn (25). None of its 116 errors are KV cache manager bugs. KVGuard is complementary, targeting memory safety across KV cache management and access rather than hash collisions or side channels.

## 9. Conclusion

This paper presents KVGuard, a KV cache memory safety sanitizer that raises GPU memory safety from CUDA allocations to the KV cache blocks, slots, and requests of PagedAttention LLM serving systems. KVGuard runs four checks, i.e., permission, translation, initialization, and synchronization, and its design combines early detection, out-of-kernel checks, and generality. On vLLM, SGLang, and TensorRT-LLM, KVGuard detects all 67 real-world KV cache safety bugs and all 75 injected faults with no false positives, and on an H100 it raises the median TPOT by 1.02$\times$ to 1.42$\times$ on 8B and 14B models.

## References

[1] ARM Limited. _Memory Tagging Extension_, 2019. https://developer.arm.com/-/media/Arm%20Developer%20Community/PDF/Arm_Memory_Tagging_Extension_Whitepaper.pdf.
[2] Bang Di, Jianhua Sun, Dong Li, Hao Chen, and Zhe Quan. GMOD: A dynamic GPU memory overflow detector. In _Proceedings of the 27th International Conference on Parallel Architectures and Compilation Techniques_, pages 1–13, 2018.
[3] Melih Elibol, Jared Roesch, Isaac Gelado, Eric Buehler, and Michael Garland. Fearless concurrency on the GPU. _arXiv preprint arXiv:2606.15991_, 2026.
[4] Christopher Erb, Mike Collins, and Joseph L Greathouse. Dynamic buffer overflow detection for GPGPUs. In _Proceedings of the IEEE/ACM International Symposium on Code Generation and Optimization (CGO)_, 2017.
[5] Kevin Flansburg and Michelle Chen. _Cross-request KV cache exposure in the GLM-5.3 Workers AI model, and our remediation with SGLang_. Cloudflare, 2026. https://blog.cloudflare.com/kv-cache-exposure-remediation/.
[6] Bin Gao, Zhuomin He, Puru Sharma, Qingxuan Kang, Djordje Jevdjic, Junbo Deng, Xingkun Yang, Zhou Yu, and Pengfei Zuo. Cost-Efficient large language model serving for multi-turn conversations with CachedAttention. In _2024 USENIX annual technical conference (USENIX ATC 24)_, pages 111–126, 2024.
[7] Anubhab Ghosh, Ajay Nayak, Dhananjay Rao Thallikar Shyam, and Arkaprava Basu. Chasing elusive memory bugs in GPU programs. _arXiv preprint arXiv:2601.21552_, 2026.
[8] Aaron Grattafiori, Abhimanyu Dubey, Abhinav Jauhri, Abhinav Pandey, Abhishek Kadian, Ahmad Al-Dahle, Aiesha Letman, Akhil Mathur, Alan Schelten, Alex Vaughan, et al. The Llama 3 herd of models. _arXiv preprint arXiv:2407.21783_, 2024.
[9] Junwha Hong, Wonil Jang, Mijung Kim, Lei Yu, Yonghwi Kwon, and Yuseok Jeon. CMASan: Custom memory allocator-aware address sanitizer. In _2025 IEEE Symposium on Security and Privacy (SP)_, pages 740–757. IEEE, 2025.
[10] Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, and Ion Stoica. Efficient memory management for large language model serving with PagedAttention. In _Proceedings of the 29th symposium on operating systems principles_, pages 611–626, 2023.
[11] Byoungyoung Lee, Chengyu Song, Yeongjin Jang, Tielei Wang, Taesoo Kim, Long Lu, and Wenke Lee. Preventing use-after-free with dangling pointers nullification. In _Proceedings of the 2015 Annual Network and Distributed System Security Symposium (NDSS)_, San Diego, CA, February 2015.
[12] Jaewon Lee, Euijun Chung, Saurabh Singh, Seonjin Na, Yonghae Kim, Jaekyu Lee, and Hyesoon Kim. Let-Me-In: (Still) employing in-pointer bounds metadata for fine-grained GPU memory safety. In _2025 IEEE International Symposium on High Performance Computer Architecture (HPCA)_, pages 1648–1661. IEEE, 2025.
[13] Jaewon Lee, Yonghae Kim, Jiashen Cao, Euna Kim, Jaekyu Lee, and Hyesoon Kim. Securing GPU via region-based bounds checking. In _Proceedings of the 49th Annual International Symposium on Computer Architecture_, pages 27–41, 2022.
[14] Wonbeom Lee, Jungi Lee, Junghwan Seo, and Jaewoong Sim. InfiniGen: Efficient generative inference of large language models with dynamic KV cache management. In _18th USENIX Symposium on Operating Systems Design and Implementation (OSDI 24)_, pages 155–172, 2024.
[15] Yuhan Liu, Yihua Cheng, Jiayi Yao, Yuwei An, Xiaokun Chen, Shaoting Feng, Yuyang Huang, Samuel Shen, Rui Zhang, Kuntai Du, et al. LMCache: An efficient KV cache layer for enterprise-scale LLM inference. _arXiv preprint arXiv:2510.09665_, 2025.
[16] Hongyi Lu, Fengwei Zhang, Zhenkai Zhang, Shuai Wang, and Yanan Guo. CuSafe: Capturing memory corruption on NVIDIA GPUs. In _Proceedings of the 35th USENIX Security Symposium (USENIX Security 2026). USENIX Association_, 2026.
[17] Kangjie Lu, Chengyu Song, Taesoo Kim, and Wenke Lee. UniSan: Proactive Kernel Memory Initialization to Eliminate Data Leakages. In _Proceedings of the 23rd ACM Conference on Computer and Communications Security (CCS)_, Vienna, Austria, October 2016.
[18] Santosh Nagarakatte, Jianzhou Zhao, Milo M. K. Martin, and Steve Zdancewic. CETS: Compiler-enforced temporal safety for C. In _Proceedings of the 2010 International Symposium on Memory Management (ISMM)_, pages 31–40, 2010.
[19] NVIDIA Corporation. _TensorRT-LLM_, 2025. https://github.com/NVIDIA/TensorRT-LLM.
[20] NVIDIA Corporation. _Compute Sanitizer Documentation_, 2026. https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html.
[21] NVIDIA Corporation. _NVTX API for Compute Sanitizer Reference Manual_, 2026. https://docs.nvidia.com/compute-sanitizer/SanitizerNvtxGuide/index.html.
[22] Reiner Pope, Sholto Douglas, Aakanksha Chowdhery, Jacob Devlin, James Bradbury, Anselm Levskaya, Jonathan Heek, Kefan Xiao, Shivani Agrawal, and Jeff Dean. Efficiently scaling transformer inference. _Proceedings of machine learning and systems_, 5:606–624, 2023.
[23] Ruoyu Qin, Zheming Li, Weiran He, Jialei Cui, Heyi Tang, Feng Ren, Teng Ma, Shangming Cai, Yineng Zhang, Mingxing Zhang, et al. Mooncake: A KVCache-centric disaggregated architecture for LLM serving. _ACM Transactions on Storage_, 22(4):1–38, 2026.
[24] Jonas Roels. Memory safety for commodity graphics processing units. In _Proceedings of the 2026 ACM SIGSAC Conference on Computer and Communications Security (CCS)_, pages 7297–7299, 2026.
[25] Jonas Roels, Adriaan Jacobs, Silviu Vlasceanu, Mahmoud Ammar, and Stijn Volckaert. From prompt to pwn: Exploiting GPU memory errors during ML inference. In _Proceedings of the 2026 ACM SIGSAC Conference on Computer and Communications Security (CCS)_, pages 2596–2610, 2026.
[26] RyokoAI. _ShareGPT52K Dataset_, 2023. https://huggingface.co/datasets/RyokoAI/ShareGPT52K.
[27] Konstantin Serebryany, Derek Bruening, Alexander Potapenko, and Dmitry Vyukov. AddressSanitizer: A fast address sanity checker. In _2012 USENIX Annual Technical Conference (USENIX ATC 12)_, pages 309–318, 2012.
[28] SGLang Project. _Add KV-page double-free checks to the invariant checker_, 2026. https://github.com/sgl-project/sglang/pull/27731.
[29] SGLang Project. _Add the KV-canary core: data layer, MHA KV-pool patcher, and per-forward runner_, 2026. https://github.com/sgl-project/sglang/pull/26808.
[30] Ying Sheng, Lianmin Zheng, Binhang Yuan, Zhuohan Li, Max Ryabinin, Beidi Chen, Percy Liang, Christopher Ré, Ion Stoica, and Ce Zhang. FlexGen: High-throughput generative inference of large language models with a single GPU. In _International Conference on Machine Learning_, pages 31094–31116. PMLR, 2023.
[31] Jiacheng Shi, Xunjie Wang, Cheng Tan, and Jinyu Gu. Here is a GIFT: Enforcing user data isolation in LLM serving via GPU information flow tracking. _arXiv preprint arXiv:2608.25431_, 2026.
[32] Chengyu Song, Hyungon Moon, Monjur Alam, Insu Yun, Byoungyoung Lee, Taesoo Kim, Wenke Lee, and Yunheung Paek. HDFI: Hardware-Assisted Data-Flow Isolation. In _Proceedings of the 37th IEEE Symposium on Security and Privacy (Oakland)_, San Jose, CA, May 2016.
[33] Evgeniy Stepanov and Konstantin Serebryany. MemorySanitizer: fast detector of uninitialized memory use in C++. In _2015 IEEE/ACM International Symposium on Code Generation and Optimization (CGO)_, pages 46–55. IEEE, 2015.
[34] Mohamed Tarek Ibn Ziad, Sana Damani, Aamer Jaleel, Stephen W Keckler, and Mark Stephenson. cuCatch: A debugging tool for efficiently catching memory safety violations in CUDA applications. _Proceedings of the ACM on Programming Languages_, 7(PLDI):124–147, 2023.
[35] Mohamed Tarek Ibn Ziad, Sana Damani, Mark Stephenson, Stephen W Keckler, and Aamer Jaleel. GPUArmor: A hardware-software co-design for efficient and scalable memory safety on GPUs. _ACM Transactions on Architecture and Code Optimization_, 23(3):1–25, 2026.
[36] Mohamed Tarek Ibn Ziad and Christos Kozyrakis. Hunting CUDA bugs at scale with cuFuzz. _Proceedings of the ACM on Programming Languages_, 10(OOPSLA1):877–904, 2026.
[37] Oreste Villa, Mark Stephenson, David Nellans, and Stephen W Keckler. NVBit: A dynamic binary instrumentation framework for NVIDIA GPUs. In _Proceedings of the 52nd Annual IEEE/ACM International Symposium on Microarchitecture_, pages 372–383, 2019.
[38] Robert N. M. Watson, Jonathan Woodruff, Peter G. Neumann, Simon W. Moore, Jonathan Anderson, David Chisnall, Nirav Dave, Brooks Davis, Khilan Gudka, Ben Laurie, et al. CHERI: A hybrid capability-system architecture for scalable software compartmentalization. In _2015 IEEE Symposium on Security and Privacy (SP)_, pages 20–37. IEEE, 2015.
[39] Guanlong Wu, Zheng Zhang, Yao Zhang, Weili Wang, Jianyu Niu, Ye Wu, and Yinqian Zhang. I know what you asked: Prompt leakage via KV-cache sharing in multi-tenant LLM serving. In _NDSS_, 2025.
[40] Hao Wu, Qidong Zhao, Songqing Chen, Yang Chen, Yueming Hao, Tony CW Liu, Sijia Chen, Adnan Aziz, and Keren Zhou. Triton-Sanitizer: A fast and device-agnostic memory sanitizer for Triton with rich diagnostic context. In _Proceedings of the 31st ACM International Conference on Architectural Support for Programming Languages and Operating Systems, Volume 2_, pages 2108–2124, 2026.
[41] XiangFan Wu, Lingyun Ying, Guoqiang Chen, Yacong Gu, and Haipeng Qu. Cache me, catch you: Cache related security threats in LLM serving frameworks. In _NDSS_, 2026.
[42] An Yang, Baosong Yang, Beichen Zhang, Binyuan Hui, Bo Zheng, Bowen Yu, Chengyuan Li, Dayiheng Liu, Fei Huang, Haoran Wei, et al. Qwen2.5 technical report. _arXiv preprint arXiv:2412.15115_, 2024.
[43] Chen Zhang, Kuntai Du, Shu Liu, Woosuk Kwon, Xiangxi Mo, Yufeng Wang, Xiaoxuan Liu, Kaichao You, Zhuohan Li, Mingsheng Long, et al. Jenga: Effective memory management for serving LLM with heterogeneity. In _Proceedings of the ACM SIGOPS 31st Symposium on Operating Systems Principles_, pages 446–461, 2025.
[44] Yunze Zhao, Yibo Zhao, Yuchen Zhang, Zaoxing Liu, and Michelle L Mazurek. Continuous discovery of vulnerabilities in LLM serving systems with fuzzing. _arXiv preprint arXiv:2605.11202_, 2026.
[45] Lianmin Zheng, Liangsheng Yin, Zhiqiang Xie, Chuyue Sun, Jeff Huang, Cody Hao Yu, Shiyi Cao, Christos Kozyrakis, Ion Stoica, Joseph E Gonzalez, et al. SGLang: Efficient execution of structured language model programs. _Advances in neural information processing systems_, 37:62557–62583, 2024.
[46] Yinmin Zhong, Shengyu Liu, Junda Chen, Jianbo Hu, Yibo Zhu, Xuanzhe Liu, Xin Jin, and Hao Zhang. DistServe: Disaggregating prefill and decoding for goodput-optimized large language model serving. In _18th USENIX Symposium on Operating Systems Design and Implementation (OSDI 24)_, pages 193–210, 2024.
