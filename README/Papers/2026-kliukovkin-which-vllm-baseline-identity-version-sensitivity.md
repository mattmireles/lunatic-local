# Which vLLM? Baseline Identity and Version Sensitivity in Multi-LoRA Serving Evaluations

> **Paper metadata**
>
> - **Authors:** Georgii Kliukovkin
> - **Published:** 2026-12-16
> - **Venue:** arXiv (no publication venue in its registry records)
> - **Identifier:** `arXiv:2612.25800v1`
> - **Source URL:** https://arxiv.org/abs/2612.25800v1
> - **Edition:** arxiv:2612.25800v1
> - **Ingest source:** `README/Papers/pdfs/2026-kliukovkin-which-vllm-baseline-identity-version-sensitivity.pdf`
> - **PDF SHA-256:** `b8bbd230a9dbafaebabd026e22ae824db10ff3438528c0dafc87d4bed273449d`
> - **HTML SHA-256:** `e37e0a5a3bececfa154d2e8f947a9f9012cb16175c706772c224a26efe59a8ce`
> - **Evidence Digest:** `3dc544146ca48c9ed692715a71fca4730c44e7a52fd43857f09aaf78ab34cc0c`
> - **Ingested:** 2027-01-01
> - **Transcription method:** arxiv-html-to-md.py (exact-version HTML5 AST, gated by check-cleanup.py --mode pdf-html --html-source)

## Related repository material

- **Plan & brief:** [Plan 002 — Verification pipeline](../Plans/002-verification-pipeline-and-ergonomics-plan.md) · [Research brief](../Guides/.briefs/inference-verification-methodology-find-papers-brief.md) — this search collected the paper for its kernel, scheduler or measurement verification method.

---

## Abstract

Papers on serving many LoRA adapters over one base model usually report their gains against “vLLM”. A companion study of 62 such papers found that the label covers several unlike configurations [6]. Here we go from reading to running. We execute the vLLM baselines shipped in the public artifacts of two widely cited systems and read the code of a third, and we measure how much the choice among baseline configurations, and the vLLM release underneath them, moves the measured quantity. We do not re-run any proposed system and make no claim about its reported advantage.

Three findings. First, the three artifacts, all built on vLLM releases that could not serve adapters natively, use three different stand-ins for a vLLM multi-adapter baseline, and each runs base-model computation only: separate vLLM processes that all load the unmodified base model; one engine whose batches are restricted to a single adapter id (labelled “w/o LoRA” in that artifact’s figure); and in-process copies of the base model executed one after another. Second, one artifact’s baseline launcher depends on how a single vLLM function accounts for GPU memory. It starts every published configuration on vLLM releases up to 0.2.4; on 0.2.5, which appeared after the paper, it either fails or starts a worker that returns empty responses, which the artifact’s client counts as served. The artifact does not record a vLLM version. The same client times the first response chunk on a streaming endpoint for the proposed system and on a non-streaming endpoint for the baseline; this does not affect the throughput comparison the paper reports, but it makes the baseline’s attainment field in the result files 5–10$\times$ lower than with streaming on. Third, on a fixed workload, model and engine release (Qwen3-8B, A100 80 GB, vLLM 0.34.0), the choice of baseline configuration alone moves goodput at 128 adapters by up to 1.4$\times$ among 16, 32, 64 and 128 adapter slots, by more than 7$\times$ between those and the engine’s default of one slot (one seed), and by about 2.6–3.7$\times$ between a bare base model and native multi-adapter serving at 16–32 slots; at two adapters, merged copies are below native serving without the MPS daemon (0.70–0.72$\times$ in the three seeds with estimates) and above it with the daemon (1.10–1.20$\times$).

We release the scripts, logs and a short protocol for stating a vLLM baseline so that it can be re-run.

## 1 Introduction

Low-rank adaptation lets one base model serve many tenants by attaching a small adapter per request. Punica [2] and S-LoRA [10] showed that requests for different adapters can share a batch, and later systems refined scheduling, caching and placement [14, 8, 4, 11, 5]. Most of these papers compare against vLLM [7], and the reported factors are large.

A reader who wants to know what those factors mean has to know what was on the other side of the ratio. vLLM had no native multi-adapter path before release 0.3.0 of 31 January 2024, where it was introduced as experimental [13]; S-LoRA and Punica appeared in late 2023. An early “vLLM baseline” therefore had to be built by the authors: merged weights in several copies, the bare base model, or model swapping. Later papers use the native path with settings that are rarely listed. The companion study [6] classified these baselines from paper text across 62 papers. Text is a limited source for this: it describes the design, and the artifact shows what ran. The concern is an instance of a general one in systems benchmarking, where unreported configuration and measurement choices change conclusions [9, 3, 12, 1].

This paper asks two questions that can only be answered by execution.

**What do the artifacts’ vLLM baselines actually load and run?** We executed the baseline scripts of S-LoRA and Punica at pinned commits and read the baseline mode of dLoRA (§3).

**How far does the baseline move when nothing about the proposed system changes?** We vary the vLLM release under one artifact’s own launcher (§4), and we vary the baseline configuration on a fixed workload and engine (§5).

We do not re-evaluate any proposed system and make no claim about whether its reported advantage holds. The observations concern only what the comparison point was. None of the choices we describe is a criticism of the authors: the early systems had no native baseline to compare with, and the Punica artifact states the nature of its baseline in its figure label and in the name of the function.

##### Contributions.

- •

An executed identity check of the vLLM baselines in three artifacts, with weight hashes, worker command lines and output comparisons (§3).

- •

A bisected version dependence: the S-LoRA baseline launcher works on vLLM $\leq$0.2.4 and not on 0.2.5 or 0.2.7, traced to one change in memory profiling (§4).

- •

A re-run of that baseline under the artifact’s own workload and client, which finds the same best worker count as the artifact’s result files with different absolute values, and documents a difference in how latency is timed on the two sides (§4).

- •

A measurement of how baseline configuration moves goodput on a fixed workload, with paired within-seed ratios (§5).

- •

A reporting protocol and the scripts to reproduce every number here (§6).

## 2 Background

### 2.1 Baseline configurations

Following [6] we distinguish five things a paper may mean by a vLLM baseline for $N$ adapters: (B1) _native_: one engine with vLLM’s multi-adapter support; (B2) _merged, packed_: $N$ engines on one GPU, each with one adapter merged into the weights; (B3) _bare base_: the base model with no adapter, as a stand-in; (B4) _swap_: one engine that reloads weights or adapters when the requested adapter changes; (B5) _replicated_: full copies of the model moved between host and GPU memory. Merging does not change the computation per token, so a merged model and the base model run at the same speed; they differ in what they can serve. B2 serves at most as many adapters as copies fit in memory.

### 2.2 What vLLM releases changed

Two properties of vLLM matter for baselines and both changed over time. Native multi-adapter serving appeared in 0.3.0 [13]; its `max_loras` setting (default 1) fixes how many adapters can be resident and share a batch, and trades adapter slots against KV-cache space, a trade-off analysed in [15]. And the way an engine sizes its KV cache from `gpu_memory_utilization` changed in 0.2.5 (§4), which matters whenever several engines share a GPU.

## 3 What the Artifacts Run

Table 1 summarizes the three artifacts. Commits: S-LoRA `c1ddf48` (2024-01-03), Punica `591b598` (2024-01-08), dLoRA `75f1c43` (2024-05-28).

Table 1: The vLLM baseline in three artifacts. [RUN] executed by us, [CODE] read only. In all three the proposed system is measured without trained adapter weights as well (random or dummy weights), so random weights are not a property of the baselines alone.

| Artifact     | Name given by the authors                                                                                                                                                                                             | What the artifact runs                                                                                                                                                          |
| ------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| S-LoRA [RUN] | “vLLM-packed”: merged weights, several vLLM workers on one GPU under MPS (paper)                                                                                                                                      | $N$ separate vLLM API servers, all loading the same unmodified base model; GPU memory split evenly                                                                              |
| Punica [RUN] | “vLLM (w/o LoRA)” (figure); `vllm_backbone` (code); vLLM (README text)                                                                                                                                                | one engine, base model with dummy weights, no adapter; a batch holds requests of one adapter id, as in the harness’s other baselines                                            |
| dLoRA [CODE] | “vLLM (uniform allocation)”: independent full-model instances representing merged LoRA models, with uniform resource allocation and host–GPU model weight swapping when GPU memory is insufficient (authors’ wording) | full copies of the base model inside each worker of a fork of vLLM 0.1.4; 4 copies (7B) or 2 resident on the GPU, others kept in host memory; one forward pass per copy in turn |

### 3.1 S-LoRA: packed workers load the base model

The artifact’s launcher (`benchmarks/launch_server.py`, backend `vllm-packed`) forks $N$ processes, each running `python -m vllm.entrypoints.api_server` with `--model {base_model}`, `--swap-space 0` and `--gpu-memory-utilization {ratio/N}` on port $8000{+}i$. The model name is the same for every process.

We ran the launcher unmodified with `huggyllama/llama-7b`, the model set in the artifact’s `exp_suite.py`, on an L40S with vLLM 0.2.2. The Hugging Face cache after start-up contained exactly one model; we record the SHA-256 of its weight files. The two workers’ command lines were identical except for the port. Greedy generation on eight prompts returned identical text from both workers in all eight cases. No merged weights are created or loaded.

Because merging leaves per-token cost unchanged, serving the base model in place of merged models is a valid way to measure the speed of B2. We report it because the paper text speaks of merged weights and the published launcher loads the base model, a simplification that leaves speed unchanged, and because it makes explicit that this baseline’s adapter count is bounded by how many copies fit. The paper’s table for this comparison is consistent with it: the baseline has the same throughput (2.04 requests/s at five adapters) under two model setups that differ only in adapter rank.

### 3.2 Punica: a backbone-only baseline with one adapter per batch

The function `lora_vllm_backbone` in `benchmarks/bench_textgen_lora.py` builds a vLLM engine with `load_format="dummy"` and adds a request to the running set only if its `lora_idx` equals that of the requests already running. The artifact is open about the first part: the code names the system `vllm_backbone` and the throughput figure labels it “vLLM (w/o LoRA)”, as it does the FasterTransformer baseline; only the README sentence above the figure says “vLLM”. The second part is the harness’s model of a system that cannot batch across adapters, and it is applied to every baseline in the file: the Hugging Face and FasterTransformer/DeepSpeed paths also batch only consecutive requests with the same adapter id. Punica’s own path is likewise run with randomly initialized weights.

As published the function does not run: the hard-coded model repository `decapoda-research/llama-13b-hf` is no longer on the Hugging Face Hub. With that one string replaced it runs, and what it fetches is a configuration file and a tokenizer; no weights and no adapters.

We ran it on an A100 80 GB with vLLM 0.2.4 at the batch size and maximum length of the artifact’s sweep script (batch 32, maximum length 2048, model `7b`), with 4 batches of requests instead of 32, in the three popularity settings the sweep applies to this baseline (Table 2). The sweep does not run the baselines in its fourth setting, one adapter per request. The results are close to the published figure, which shows, for a 7B model, about 1140 tokens/s for identical requests and about 89 and 100 in the uniform and skewed settings: we measure 1345–1351, 92 and 101. Throughput with 11 or 12 adapter ids is thus 13–15$\times$ lower than with one, in a function that loads no adapter and performs no adapter computation; the difference comes entirely from which requests may share a batch.

To see what part of it is due to the order of arrival, we changed five lines of the function so that it admits the earliest waiting request whose adapter id matches the running set, instead of only the next request in arrival order. A batch still holds one adapter id at a time. Throughput in the two multi-adapter settings rises about fivefold, to 446–530 tokens/s, and is then 2.5–3.0$\times$ below the single-adapter case. So in this harness roughly a factor of five of the baseline’s drop reflects strict arrival-order admission and a factor of 2.5–3 the one-adapter-per-batch model itself. Both are modelling choices, stated here so that a reader of the figure knows which system the bar stands for; the same rule is applied to the other baselines, which we did not run.

Table 2: Punica artifact, `vllm_backbone` baseline [RUN]: throughput in tokens/s. A100 80 GB (PCIe), vLLM 0.2.4, model `7b` with dummy weights, batch size 32, maximum length 2048, 128 requests; model repository string replaced as described. “As published” admits the next request only if its adapter id matches the running set; “skip-ahead” admits the earliest waiting request that matches. Values are single runs; where a cell was run three times the range is given.

| Popularity setting  | Adapter ids | As published | Skip-ahead |
| ------------------- | ----------- | ------------ | ---------- |
| Identical (`bmm`)   | 1           | 1345–1351    | 1344–1348  |
| Skewed (`zipf:1.5`) | 11          | 101          | 528–530    |
| Uniform             | 12          | 92           | 446–448    |

### 3.3 dLoRA: replicated models in a forked engine

dLoRA ships a modified copy of vLLM 0.1.4 with three execution types; its evaluation guide maps type 1 (`REPLICATED`) to “vLLM”. In that mode each worker holds $\texttt{num\_models}/\texttt{num\_groups}$ full copies of the base model, keeps a hard-coded number on the GPU (4 if the model name contains “7b”, otherwise 2), and moves a copy between host and GPU when a request needs a non-resident one. Copies with pending requests are executed one after another within a step. In the guide’s end-to-end setting (128 models in 32 groups, or 32 in 8 for 70B) a worker holds four copies, so for 7B all are resident and nothing moves; movement between host and GPU occurs for 13B and 70B, and for 7B in the scaling experiment at 64 and 128 models. All three execution types, the proposed system included, are launched with dummy base weights. We did not execute this artifact: its scripts assume a Slurm cluster with up to 32 GPUs.

The dLoRA authors read this description and confirmed it as consistent with the intended design. In their words, the baseline, called “vLLM (uniform allocation)” in the paper, represents the conventional way to serve several LoRA models with vLLM at a time when the release dLoRA was built on had no native multi-LoRA support: each LoRA model is treated as an independent LLM with its adapter conceptually merged into the base model, and resources are allocated uniformly. Copies of the base model with dummy weights stand for the merged models, because merged inference has the same architecture, computational cost and weight memory footprint as the base model. They also point out that the absence of weight swapping in the 7B end-to-end experiment is stated in Section 7.2 of their paper.

## 4 Version Sensitivity of a Published Baseline

The S-LoRA paper and artifact do not state a vLLM version; the paper first appeared on arXiv in November 2023. We ran the unmodified launcher on four releases (L40S, three workers) and then, on an A100 80 GB, with the worker counts and memory ratios from the artifact’s own A100 script (Table 3).

Table 3: KV-cache blocks obtained by each worker of the S-LoRA `vllm-packed` launcher on A100 80 GB. One block holds 16 tokens. One launch per cell.

| Workers          | Ratio | vLLM 0.2.4  | vLLM 0.2.5               |
| ---------------- | ----- | ----------- | ------------------------ |
| 1                | 0.95  | 7970        | 7877                     |
| 2                | 0.95  | 3151 / 3151 | 1357 / 6                 |
| 4                | 0.92  | 666 each    | 0 each; no worker starts |
| 5                | 0.92  | 199 each    | 0 each; no worker starts |
| 4, MPS daemon on | 0.92  | 666 each    | 0 each; no worker starts |

On the L40S, releases 0.2.1.post1 and 0.2.4 gave every worker the same block count, and 0.2.5 and 0.2.7 gave every worker zero. The break lies between 0.2.4 and 0.2.5, uploaded to PyPI on 11 and 14 December 2023, that is, after the paper appeared in November 2023, so its experiments could not have been pinned against it. We did not test 0.2.6 or releases from 0.3.0 on. The cause is in `Worker.profile_num_available_blocks`: up to 0.2.4 it subtracts `torch.cuda.max_memory_allocated()`, which counts the calling process only; from 0.2.5 it uses `torch.cuda.mem_get_info()`, which counts the whole device. With several engines on one GPU, each engine’s share is then reduced by whatever the others have already allocated, so the outcome depends on start order and, for more than two workers at these ratios, no engine gets a cache at all.

The consequence is narrow and concrete: the launcher works on the releases available when the paper appeared and up to 0.2.4, and re-running the baseline today requires a version pin that the artifact does not record. On 0.2.5 and 0.2.7 a reader gets either no baseline or a baseline in which one of two workers holds a cache of under a hundred tokens.

### 4.1 The baseline under load

We drove the launcher with the artifact’s own request generator and client, unmodified, at the settings of its published result file for this baseline (10 requests/s, input and output lengths 8–512, 300 s; 120 s for five workers; MPS daemon on), on an A100 80 GB. Table 4 compares vLLM 0.2.4 with the artifact’s result file. For this model setup only the five-worker throughput (2.04 requests/s) appears in the paper, whose comparison with this baseline is by throughput; the other rows and the latency and attainment columns exist only in the file.

Table 4: S-LoRA `vllm-packed` baseline under the artifact’s workload, A100 80 GB, vLLM 0.2.4, seed 42. “File” is the artifact’s result file (vLLM release and A100 variant not stated); only its five-worker throughput is reported in the paper. Attainment is the artifact’s metric: share of requests whose first response chunk arrives within 6 s.

|         | Requests/s |       | Mean latency (s) |       | Attainment |       |
| ------- | ---------- | ----- | ---------------- | ----- | ---------- | ----- |
| Workers | ours       | file  | ours             | file  | ours       | file  |
| 1       | 7.23       | 8.14  | 84.5             | 55.0  | 0.022      | 0.045 |
| 2       | 9.19       | 10.08 | 28.5             | 16.3  | 0.082      | 0.233 |
| 4       | 6.18       | 7.73  | 100.1            | 61.4  | 0.014      | 0.021 |
| 5       | 2.53       | 2.04  | 170.3            | 237.5 | 0.005      | 0.002 |

Our runs and the file agree on the ordering (best at two workers, lowest at five) and differ in absolute values: our throughput is 9–20% lower at one to four workers and 24% higher at five, our mean latency is 1.5–1.8$\times$ higher at one to four workers and lower at five, and attainment at two workers is 0.082 against 0.233. The GPU instance and possibly the vLLM release differ, so we draw no conclusion from the absolute gaps. Two further workload seeds at two workers gave 8.73 and 9.16 requests/s and attainment 0.082 and 0.124. A second set of runs on another A100 instance (PCIe instead of SXM, three seeds; Table 5) gave 9.03–9.16 requests/s and attainment 0.071–0.126 at two workers. On that instance, without the MPS daemon the two-worker cell gives 7.72–7.90 requests/s, mean latency 49–61 s and attainment 0.023–0.037 over the same three seeds, against 0.071–0.126 with it: the MPS daemon is worth 14–19% in throughput and about a factor of three in attainment for this baseline.

##### vLLM 0.2.5.

One worker behaves as on 0.2.4 (6.87 requests/s, attainment 0.021). With four workers nothing starts. With two workers both processes report ready, with 1349 and 3 KV-cache blocks in this run (1357 and 6 in the launch-only check of Table 3). In a run that also recorded response length, the worker with 3 blocks received 1485 requests and returned HTTP 200 with no generated text for 1269 of them, a partial generation for 66, a full one for 18, and no response within 900 s for 132; the other worker completed all 1515 of its requests. The artifact’s client does not inspect status or body, so it counts the empty responses as served: across three runs it reports attainment of 0.20–0.35 for this configuration, _higher_ than on 0.2.4, while about half of the workload received no output. This is behaviour on a release the artifact was not written for, and we report it as a hazard for re-runs, not as a property of the published results.

##### A metric difference between the two sides.

In the artifact’s client, requests to the proposed system go to a streaming endpoint, and requests to the vLLM baseline go to vLLM’s non-streaming `/generate`. The client timestamps the first response chunk as “first token latency” and computes attainment from it. For a non-streaming endpoint the first chunk is the complete response. The artifact’s published result files show this: for the vLLM baseline the average first-token latency equals the average request latency to three decimals (55.047 s and 55.047 s at one worker), whereas for the proposed system on the same workload they are 29.3 s and 61.7 s. In our runs with the unmodified client the two are equal in every cell.

The paper’s comparison with this baseline is by throughput, which this difference does not affect, so no published number changes. It matters for anyone who reads or reuses the attainment and first-token fields of the result files. To size it, we added `’stream’: True` to the baseline request (one line) and ran both clients on the same workloads (Table 5). Throughput stays within 6%. Attainment of the same baseline is 5.3–9.7$\times$ higher with streaming in each of the eight pairs: 0.17–0.20 against 0.021–0.036 at one worker and 0.56–0.67 against 0.071–0.126 at two, over three seeds, and 0.067 against 0.012 and 0.041 against 0.004 at four and five workers (one seed). An earlier pair of runs on a different A100 instance gave 0.184 against 0.022 and 0.532 against 0.082. We did not re-measure the proposed system, so we make no statement about the attainment gap between the two.

Table 5: Same baseline, same workload, vLLM 0.2.4, MPS on, A100 80 GB (PCIe); only the client’s request to vLLM differs. Each cell: non-streaming (artifact) / streaming. Seeds are those of the artifact’s request generator.

| Workers | Seed | Requests/s  | Mean time to first chunk (s) | Attainment    |
| ------- | ---- | ----------- | ---------------------------- | ------------- |
| 1       | 42   | 7.34 / 6.95 | 73.2 / 55.1                  | 0.029 / 0.171 |
| 1       | 43   | 7.03 / 6.97 | 80.6 / 46.9                  | 0.021 / 0.199 |
| 1       | 44   | 7.17 / 6.95 | 70.6 / 44.7                  | 0.036 / 0.197 |
| 2       | 42   | 9.16 / 9.31 | 30.0 / 6.1                   | 0.071 / 0.560 |
| 2       | 43   | 9.03 / 8.93 | 24.8 / 6.2                   | 0.095 / 0.591 |
| 2       | 44   | 9.04 / 8.94 | 22.9 / 4.4                   | 0.126 / 0.671 |
| 4       | 42   | 5.75 / 5.75 | 118.5 / 102.4                | 0.012 / 0.067 |
| 5       | 42   | 2.42 / 2.42 | 181.4 / 165.9                | 0.004 / 0.041 |

## 5 Configuration Sensitivity on a Fixed Workload

We measured goodput for baseline configurations B1–B3 on one engine release (vLLM 0.34.0), one model (Qwen3-8B, bf16) and one GPU (A100 80 GB, 72 GiB budget for every configuration), changing only the baseline. Adapters are 128 synthetic rank-16 adapters on all linear layers. Requests have 512 input and 128 output tokens with Poisson arrivals; adapter popularity is uniform at one and two adapters and Zipf(0.8) at 128. Goodput is the highest request rate at which at least 95% of requests meet TTFT $\leq$1 s and TPOT $\leq$50 ms, estimated on a five-point rate grid with 5% steps. Five workload seeds are used; ratios are formed within a seed. When the crossing falls outside a cell’s grid the cell yields a bound instead of an estimate, and we report it as such. Table 6 gives the per-seed values and Table 7 the ratios.

Table 6: Goodput in requests/s by workload seed. A100 80 GB, Qwen3-8B, vLLM 0.34.0, MPS off unless stated. “$<$” and “$\geq$”: the crossing lies below or above the cell’s rate grid. “–”: not run or no estimate. Slots are `max_loras`; the engine’s default is 1.

| Configuration                         | 301   | 302                | 303                 | 304        | 305   |
| ------------------------------------- | ----- | ------------------ | ------------------- | ---------- | ----- |
| Bare base model                       | 14.06 | $<$12.74           | 14.91               | 14.77      | 14.95 |
| Merged copy, 1 adapter                | 14.12 | $<$12.74           | 15.19               | 14.80      | 14.95 |
| Native, 1 adapter                     | 11.26 | 10.31              | 11.42               | 11.68      | 11.34 |
| Native, 128 adapters, 1 slot          | –     | –                  | $<$0.51             | –          | –     |
| Native, 128 adapters, 16 slots        | 4.06  | 4.10               | 4.06                | –          | 4.09  |
| Native, 128 adapters, 32 slots        | 5.30  | 5.24               | $\geq$5.48, $<$5.84 | 5.64       | 5.73  |
| Native, 128 adapters, 64 slots        | 4.78  | 4.79               | 4.92                | 4.98       | 4.96  |
| Native, 128 adapters, 128 slots       | 3.93  | –                  | $<$4.13             | –          | –     |
| Native, 2 adapters                    | 10.99 | 10.16              | 11.33               | 11.61      | 11.16 |
| Two merged copies, 2 adapters         | 7.67  | $\geq$7.75, $<$8.2 | 7.96                | $\geq$9.21 | 8.00  |
| Native, 2 adapters, MPS on            | 10.94 | 10.07              | 11.13               | 11.56      | 11.02 |
| Two merged copies, 2 adapters, MPS on | 13.06 | –                  | 13.35               | 12.77      | 13.25 |

Table 7: Goodput ratios within workload seed, from Table 6: range over the seeds in which both cells have an estimate, and their number $n$. Bounds from the remaining seeds are given in the text.

| Pair                                                 | Range     | $n$ |
| ---------------------------------------------------- | --------- | --- |
| Merged copy $\div$ native, 1 adapter                 | 1.25–1.33 | 4   |
| Bare base $\div$ native, 1 adapter                   | 1.25–1.32 | 4   |
| Merged copy $\div$ bare base                         | 1.00–1.02 | 4   |
| 32 slots $\div$ 16 slots, 128 adapters               | 1.28–1.40 | 3   |
| 32 slots $\div$ 64 slots, 128 adapters               | 1.09–1.16 | 4   |
| 16 slots $\div$ 128 slots, 128 adapters              | 1.03      | 1   |
| Bare base $\div$ native 32 slots, 128 adapters       | 2.61–2.65 | 3   |
| Bare base $\div$ native 16 slots, 128 adapters       | 3.46–3.67 | 3   |
| Two merged copies $\div$ native, 2 adapters, MPS off | 0.70–0.72 | 3   |
| Two merged copies $\div$ native, 2 adapters, MPS on  | 1.10–1.20 | 4   |
| Native, 2 adapters: MPS on $\div$ MPS off            | 0.98–1.00 | 5   |

##### The native adapter path is 20–25% slower at one adapter.

A merged copy and the bare base model are indistinguishable (1.00–1.02), as expected, and both exceed the native path with a single adapter by 1.25–1.33$\times$ in four seeds. In the fifth, heaviest seed their crossing lies below the grid in two attempts, which bounds the ratio at 1.24 or less.

##### The slot setting moves goodput by tens of per cent, and more is not better.

At 128 adapters, 32 adapter slots give 1.28–1.40$\times$ the goodput of 16 (and 1.35–1.44$\times$ by bounds in a fourth seed) and 1.09–1.16$\times$ that of 64. Making every adapter resident does not help: with 128 slots goodput was 3.93 requests/s against 4.06 with 16 slots in one seed, and below 4.13 against 4.06 in another. Slots displace KV cache and enlarge the adapter computation per batch [15]. With the engine’s default of a single slot the same workload sustained less than 0.51 requests/s in the one seed we ran, more than seven times below any other slot setting. In our earlier pilot the best value was 64; the pilot differs in model, GPU and memory budget at once, so we cannot attribute the difference. A paper that reports “vLLM with LoRA” without this setting leaves a factor between 1 and about 10 unspecified.

##### A bare base model is not a baseline at scale.

At 128 adapters the bare base model reaches 2.6–2.7$\times$ the goodput of the native path at the best slot setting we tried and 3.5–3.7$\times$ that at 16 slots. A speedup measured against a bare backbone and a speedup measured against native multi-adapter serving therefore differ by a factor in this range for the same system, and the two are not comparable across papers.

##### Merged copies against native serving: the ordering changes with MPS.

With two adapters and no MPS daemon, two merged copies in separate processes reached 0.70–0.72$\times$ the goodput of the native path in the three seeds with estimates and 0.76–0.81$\times$ by bounds in a fourth; the fifth seed gives only a lower bound (0.79). With the daemon they were above it in all four seeds measured (1.10–1.20$\times$). The native path, a single process, is unchanged under MPS within the resolution of the grid. Whether the “merged, packed” baseline is slower or faster than native serving thus depends on a daemon that papers rarely mention; the S-LoRA runs in §4 show the same sensitivity on a 2023 release.

##### Seeds and resolution.

The workload seed moves absolute goodput by up to 13% for the same configuration (10.31–11.68 requests/s for native at one adapter). Repeating three cells of the first seed at the end of the 9-hour run reproduced their earlier values within 2%, and three cells repeated on a re-provisioned machine were within 1% (native, one and two adapters) or consistent with the earlier estimate (two merged copies). Probes of 45 s and of 60 s at the same rate sometimes disagree near the crossing, which is why several cells give bounds; differences of a few per cent are within the resolution of the method.

Baselines that reload weights (B4, and B2 with more adapters than copies) were at least 80$\times$ slower than native in the pilot; we report that as a bound only and did not repeat it at this scale.

## 6 A Protocol for Stating a vLLM Baseline

The observations above suggest a short list that would have made each baseline here re-runnable and interpretable: (1) the vLLM release, by version or commit; (2) which of B1–B5 the baseline is, and for B2 and B5 how many copies and how memory is divided; (3) for B1, `max_loras` and the adapter cache settings, and for multi-process baselines whether the MPS daemon runs; (4) whether real adapter weights are loaded, and a check that outputs differ from the base model; (5) the batch admission rule, if the harness adds one; (6) the same latency definition on both sides of the comparison, in particular streaming on both; (7) model identifiers that resolve, or a mirror.

## 7 Limitations

The version result in §4 is a deterministic start-up behaviour observed on two GPU types; we tested vLLM 0.2.1.post1, 0.2.2, 0.2.4, 0.2.5 and 0.2.7 and nothing later with this launcher. The S-LoRA load cells have three seeds at one and two workers and one at four and five, on two A100 instances that differ from the unstated instance of the artifact’s result file, so we compare ordering only. Response length on vLLM 0.2.5 was recorded in one of three runs. The Punica baseline was run on a vLLM release of our choosing, with 128 requests per run instead of 1024, and only for the vLLM baseline; the as-published multi-adapter cells are single runs. dLoRA was read, not run. §5 uses one GPU type, one model, one engine release, one adapter rank on all linear layers and one request shape, so the 20–25% cost of the native path and the best slot value are specific to this setting; adapters on attention projections only would cost less. Its rate grid was re-centred during the main run after early cells fell below it, and seventeen cells were added afterwards on a re-provisioned machine of the same type; cells whose crossing fell outside their grid give bounds only, which removes the heaviest seed from the bare-base pairs. The one-slot and 128-slot cells have one and two seeds. The best slot setting was picked among four values on the seeds it is evaluated on. Adapters are synthetic, which fixes their cost but not their content. Three artifacts are a small sample: the companion study covers the remaining papers from text only. We did not re-run any proposed system.

## 8 Artifact

Scripts, pinned environments, raw logs and per-request latencies: `https://github.com/kliukovkin/multi-lora-bench` (directory `paper1/`). Package pins needed to run 2023 vLLM releases today (Python 3.10, matching torch, xformers and transformers versions) are listed in the repository.

##### Right of reply.

The authors of the three artifacts were sent this text before posting and asked to correct it. The dLoRA authors replied; their description of the baseline is used in Table 1 and §3. We thank Bingyang Wu for checking our reading of the dLoRA artifact.

##### Use of AI tools.

The author used a large language model assistant (Claude, Anthropic) for writing and reviewing the run scripts, for operating the rented machines, and for drafting parts of the text. The author checked the results and takes full responsibility for the content.

##### Competing interests.

The author is employed by Meta Platforms. This work was done independently, in a personal capacity and on personal and personally rented equipment; it does not use employer resources or data and does not represent the views of the employer. The author is an open-source contributor to KServe, including its LoRA adapter support; KServe is an orchestration layer above the engines studied here and is not evaluated. The author received no funding for this work.

## References

[1] Ashok Chandrasekar and Jason Kramberger. Identifying and mitigating systemic measurement bias in production LLM inference benchmarks, 2026.
[2] Lequn Chen, Zihao Ye, Yongji Wu, Danyang Zhuo, Luis Ceze, and Arvind Krishnamurthy. Punica: Multi-tenant LoRA serving. In _Proceedings of Machine Learning and Systems (MLSys)_, 2024. arXiv:2310.18547.
[3] Torsten Hoefler and Roberto Belli. Scientific benchmarking of parallel computing systems: Twelve ways to tell the masses when reporting performance results. In _Proceedings of the International Conference for High Performance Computing, Networking, Storage and Analysis (SC)_, 2015.
[4] Nikoleta Iliakopoulou, Jovan Stojkovic, Chloe Alverti, et al. Chameleon: Adaptive caching and scheduling for many-adapter LLM inference environments. In _Proceedings of the 58th IEEE/ACM International Symposium on Microarchitecture (MICRO)_, 2025. arXiv:2411.17741.
[5] Shashwat Jaiswal, Shrikara Arun, Anjaly Parayil, Ankur Mallick, Spyros Mastorakis, Alind Khare, Chloi Alverti, Renee St Amant, Chetan Bansal, Victor Rühle, and Josep Torrellas. Serving heterogeneous LoRA adapters in distributed LLM inference systems, 2025.
[6] Georgii Kliukovkin. How are multi-adapter LLM serving systems evaluated? An empirical study of baselines, workloads and artifacts in 62 multi-LoRA serving papers, 2026.
[7] Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, and Ion Stoica. Efficient memory management for large language model serving with PagedAttention. In _Proceedings of the 29th ACM Symposium on Operating Systems Principles (SOSP)_, 2023. arXiv:2309.06180.
[8] Suyi Li, Hanfeng Lu, Tianyuan Wu, Minchen Yu, Qizhen Weng, Xusheng Chen, Yizhou Shan, Binhang Yuan, and Wei Wang. Toppings: CPU-assisted, rank-aware adapter serving for LLM inference. In _2025 USENIX Annual Technical Conference (USENIX ATC 25)_, pages 613–629, 2025. Preprint as CaraServe, arXiv:2401.11240.
[9] Todd Mytkowicz, Amer Diwan, Matthias Hauswirth, and Peter F. Sweeney. Producing wrong data without doing anything obviously wrong! In _Proceedings of the 14th International Conference on Architectural Support for Programming Languages and Operating Systems (ASPLOS)_, 2009.
[10] Ying Sheng, Shiyi Cao, Dacheng Li, Coleman Hooper, Nicholas Lee, Shuo Yang, Christopher Chou, Banghua Zhu, Lianmin Zheng, Kurt Keutzer, Joseph E. Gonzalez, and Ion Stoica. S-LoRA: Serving thousands of concurrent LoRA adapters. In _Proceedings of Machine Learning and Systems (MLSys)_, 2024. arXiv:2311.03285.
[11] Jiuchen Shi, Hang Zhang, Yixiao Wang, et al. ELORA: Efficient LoRA and KV cache management for multi-LoRA LLM serving. In _IEEE International Symposium on High-Performance Computer Architecture (HPCA)_, 2026. Preprint as FastLibra, arXiv:2505.03756.
[12] Erik van der Kouwe, Dennis Andriesse, Herbert Bos, Cristiano Giuffrida, and Gernot Heiser. Benchmarking crimes: An emerging threat in systems security, 2018.
[13] vLLM project. vLLM v0.3.0 release (experimental multi-LoRA support). `https://github.com/vllm-project/vllm/releases/tag/v0.3.0`, 2024. Released 31 January 2024.
[14] Bingyang Wu, Ruidong Zhu, Zili Zhang, Peng Sun, Xuanzhe Liu, and Xin Jin. dLoRA: Dynamically orchestrating requests and adapters for LoRA LLM serving. In _18th USENIX Symposium on Operating Systems Design and Implementation (OSDI 24)_, 2024.
[15] Haoran Zhang, Zhiyu Liang, Decheng Zuo, and Hongzhi Wang. CLIMB: Taming the LoRA residency cliff in multi-LoRA serving. In _Proceedings of the 43rd International Conference on Machine Learning (ICML)_, 2026. OpenReview id 4bN7wxsIcL.
