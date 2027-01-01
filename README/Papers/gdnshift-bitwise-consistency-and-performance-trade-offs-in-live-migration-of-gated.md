# GDNShift: Bitwise Consistency and Performance Trade-offs in Live Migration of Gated DeltaNet Requests

> **Paper metadata**
>
> - **Authors:** Hanqing Yu, Jiaqi Yang, Si Wu, Feng Li, Xiuzhen Cheng, Pengfei Hu, Yongbo Yu
> - **Venue/status:** arXiv manuscript
> - **Published:** arXiv 2026-11-19; revision 2026-12-26
> - **Identifier:** arXiv:2611.26153v4
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2611.26153v4)
> - **Ingest source:** `README/Papers/pdfs/gdnshift-bitwise-consistency-and-performance-trade-offs-in-live-migration-of-gated-deltanet-requests.pdf` ([PDF](https://arxiv.org/pdf/2611.26153))
> - **Source SHA-256:** `9405e67d8aad4b658f588ae0eb6331ab3a2dd417bbb2eb23dc6056a818558f47`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30

## Repository context

Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — A · Which state must survive restoration or rollback?
- [Validating Hybrid-State Cache Recovery for GLM-5.3-Flash with vLLM and LMCache](./validating-hybrid-state-cache-recovery-for-glm-5-3-flash-with-vllm-and-lmcache.md) — Test the next steps after a handoff, rejection or rollback.
- [Aborted but Not Forgotten: KV-Cache Retention Breaks Rollback Consistency in Language Agents](./aborted-but-not-forgotten-kv-cache-retention-breaks-rollback-consistency-in-language.md) — Test the next steps after a handoff, rejection or rollback.
- **Papers:** [DeltaLog: Deferred Materialization of Recurrent States for Linear Attention Decoding](./deltalog-deferred-materialization-of-recurrent-states-for-linear-attention-decoding.md) — cited in references (arXiv:2608.15533)
- **Papers:** [ReplaySSM: Cache SSM Inputs, Not State](./replayssm-cache-ssm-inputs-not-state.md) — cited in references (arXiv:2610.13778)
- **Papers:** [FrontierReplay: Split-Free Exact Prefix Caching for Hybrid Language Models](./frontierreplay-split-free-exact-prefix-caching-for-hybrid-language-models.md) — cited in references (arXiv:2611.26020)

---

# GDNShift: Bitwise Consistency and Performance Trade-offs in Live Migration of Gated DeltaNet Requests

Hanqing Yu Jiaqi Yang Si Wu Feng Li Xiuzhen Cheng Pengfei Hu Yongbo Yu

## Abstract

During live migration of a Gated DeltaNet (GDN) request, the source may emit more tokens after the destination catches up. **GDNShift replays recurrent matrix updates while the handoff position is still changing and aligns all state for independent decoding at the final position.** On Qwen3.5-9B, replacing only the short-convolution buffers with those at the actual stop increased bitwise agreement of full logits with uninterrupted execution from 0/450 to 450/450 steps.

**We separate restoring history from keeping up with new outputs.** Across 1,920 configurations, recomputing new outputs from token IDs completed 35.5% of handoffs from IDs and 46.4% from a snapshot. Replaying the recurrent inputs recorded by the source in compact logs completed all handoffs from either start.

**Stop timing can reverse the effects of rebuilding history.** In 1,198/1,280 configurations at 100–1,000 MB/s, rebuilding instead of transferring history released the source earlier but lengthened the maximum user pause with an immediate stop. With ongoing log replay, rebuilding delayed release but shortened the pause. In two-host trace replay, snapshot + log reduced requests with a pause of at least 2 seconds by 32.5% relative to stop-and-transfer at 50 MB/s. The uncapped reduction was 4.3%, varying in direction across intervals. In three four-GPU evacuations sharing 50 MB/s, the number of active requests with these pauses after notification fell from 19 to 4 out of 42. The source reclaimed local state 1.59 seconds later on average.

**_CCS Concepts:_** • **Computer systems organization** → **Distributed architectures**; • **Computing methodologies** → _Machine learning_.

**_Keywords:_** live migration, recurrent state, LLM serving, bitwise consistency

## 1 Introduction

Load imbalance and server shutdowns can force a running inference request to move from replica A to B. Users want uninterrupted output. Operators want to free A early while maintaining background throughput. Evaluation and reproducibility may also require bitwise agreement with uninterrupted decoding under identical inputs and decoding conditions.

Once copied, historical key and value cache entries (KV) in standard attention layers remain valid. As A generates more tokens, only new KV entries need to be sent [1]. In contrast, Gated DeltaNet (GDN) overwrites the same recurrent matrix at each step [2] (Figure 1). A snapshot may already be stale when it reaches B. Waiting until A stops to send the latest matrix makes the user wait for the entire transfer.

We study on-demand migration. Only after notification does A prepare migration data. The existing history is fixed, but the number of tokens A will subsequently generate depends on the handoff. GDNShift supports direct transfer, recomputation from token IDs and recurrent replay under a common handoff rule. We make three contributions.

**1. Bitwise continuation at a moving handoff boundary.** In 1,691 of 2,880 timestamped short-input trials, B had already reached A’s actual position when requesting a stop, yet A emitted another token. B replays the recurrent inputs recorded by A (the compact log) while allowing local convolution buffers to lag. It retains completed matrix updates and aligns the remaining state at A’s final position. All 17,280 main handoffs passed bitwise checks of internal state and 30 subsequent steps of full logits and token IDs.

**2. Distinct limits on history restoration and processing new outputs.** We vary each stage independently. With B also serving a background request, recomputing everything from IDs completed 634 of 2,880 handoffs. Using a snapshot for history alone added 88 completions. Keeping the ID start and switching only new outputs to log replay completed all 2,880.

**3. Stop timing can reverse the benefits of rebuilding history.** When A stops immediately, it can leave after delivering the IDs, reclaiming local resources and receiving acknowledgment. The user waits for B to rebuild. During catch-up the user avoids the pause of snapshot preparation, but A now has to serve the request until B catches up. At 100–1,000 MB/s the reversal occurred in 600/640 configurations for 2B and 598/640 for 9B. On slower links the snapshot can also block subsequent log entries, so skipping it can shorten both waits. We examine path choices under a per-request release deadline and use two-host trace replay to test whether shorter migration pauses matter over the full response and how quickly A can free resources request by request during batch evacuation.

**Figure 1.** A continues decoding during transfer. Pink marks appended KV entries and overwritten GDN elements. B retains the historical KV but receives an older matrix.

## 2 Background and Related Work

### 2.1 GDN state and updates

In each GDN layer, a short convolution reads recent inputs, updates its buffer and contributes to keys and values. A recurrent kernel updates the matrix using keys, values and two gates [2]. Even identical keys and values can yield different states when the gates change. Hybrid models also maintain attention KV.

A **compact log** records each layer’s actual keys, values and gates per step. B can directly update the matrix without the forward pass producing these inputs. Independent decoding reads both matrices and convolution buffers to compute next-token logits.

### 2.2 Live migration and recurrent state recovery

**Serving during migration.** Clark et al. precopy memory for running virtual machines [3]. Megaphone moves stream state in batches [4]. Llumnix transfers KV in rounds [1], ServerlessLLM rebuilds KV from IDs to reduce cold starts [5], and Pallas rebuilds historical KV while receiving new blocks before users switch base stations [6]. B can write incoming KV blocks by position, whereas GDN log replay requires a starting matrix. As A continues generation, updates can accumulate behind history restoration.

**Reusing and replaying recurrent state.** Marconi studies which prefix states to cache in hybrid models [7]. To reduce state accesses during decoding, DeltaLog periodically merges compact update logs into a base matrix [8]. ReplaySSM represents recurrent state with checkpoints and recent inputs [9]. Applied to live migration, this approach lets B replay the recurrent inputs recorded by A. Replay skips the short convolution. The matrix advances while the convolution buffer stays at the starting position. Continuing with this old buffer can change the first step’s logits even when B has recovered the matrix bit for bit (Table 2).

**Cross-replica handoff.** Llumnix provides request migration tests for Qwen3-Next [10]. One SGLang prototype continues decoding during KV transfer and replays IDs at the destination [11]. Another transfers KV, convolution buffers and recurrent matrices for Qwen3.5 [12]. Sending only IDs requires full forward passes at B, and batching can break bitwise agreement (Section 5.2). Direct transfer avoids recomputation but exposes the entire transfer to the user if A stops first.

**Restoring a known prefix and handing off during generation.** In GDNShift, B starts computing before A has determined the last token it will emit. Concurrent work, FrontierReplay, also discusses short-convolution state and floating-point rounding in exact replay [13]. It aims to construct checkpoints for a selected prefix. Waiting for A to stop before choosing the prefix places recovery on the user’s critical path. Starting earlier raises the question of which computations remain valid and which state must come from the final position.

## 3 Motivation

### 3.1 When do users wait during migration?

A long recovery can overlap steady generation at A, while even an instantaneous handoff cannot undo a pause during snapshot preparation. We measure the largest gap anywhere in migration. Figure 2 shows a steady catch-up where the longer of the initial and handoff gaps determines the maximum. A longer intermediate gap would also count. Operators also care about release time and background throughput.

### 3.2 Restoring history once and keeping up with new outputs

**Restoring history incurs a one-time cost.** A can create and send a snapshot so that B obtains the starting state directly. Alternatively, A can send the existing token IDs for B to rebuild history. The former can interrupt decoding at A, the latter requires stepwise recomputation at B. To replay even the history from compact logs, A would have to retain logs for potential migration candidates before knowing which requests will move.

**Catching up requires sustained reduction of the backlog.** A continues generating as B restores history. If A generates one step each time B finishes one, the initial backlog never shrinks. Even a snapshot that eliminates historical recomputation may then leave B unable to catch up.

Once notified, A knows which request to log. B can rebuild a history of known length from IDs while A records compact logs only for subsequent outputs of that request. If replay is fast enough, B can work through the updates that accumulated during the rebuild.

**Figure 2.** Snapshot preparation and handoff can both interrupt output. B knows A has reached step 12. A actually stops at step 14.

## 4 Design and Implementation of GDNShift

### 4.1 From the migration notice to independent decoding

**Establishing the starting point.** A records the migration start at the end of a decoding step. The last token has been emitted to the user but has yet to be used as input to the next step. A can stop here or continue generating while B catches up. Both approaches use the last token A actually emits as the handoff boundary.

**Requesting a stop.** During catch-up, B queries A’s progress only after exhausting the executable updates it has on hand. B processes newly arriving data while waiting for a reply, with at most one outstanding query. B takes the more recent position from the reply and the data received as A’s known progress. Upon receiving a reply, B requests a stop if there is no executable update left and the gap to A’s known progress is at most one step. Otherwise B continues to catch up.

**Establishing the endpoint.** Only A can determine the handoff position once it actually stops. Its final packet specifies the last position emitted and supplies missing updates and state needed for independent decoding. Even if B is synchronized with A when requesting a stop, it must apply another update if A has emitted one more token. **The stop request allows a one-step gap. Takeover requires exact alignment.** Once aligned, B consumes the last emitted token exactly once as input to generate the next token.

**Releasing A.** Once the data in the send queue no longer depend on the original request’s storage, A can reclaim its recurrent state and KV. B acknowledges receipt as soon as it has all data needed for independent recovery. A can safely withdraw from the request when both conditions hold. B may still be recomputing or replaying at this point.

### 4.2 Two stop paths and four catch-up combinations

Both stop paths halt generation on notification. **(1) Stop-and-rebuild** sends only the prompt and generated IDs. B prefills the original prompt and recomputes generated history step by step. **(2) Stop-and-transfer** delivers complete state and the IDs needed to continue. Path 1 reduces source traffic, while path 2 spares B historical recomputation.

Catch-up paths combine two history methods with two ways of handling new outputs after notification. In each name the first term denotes history and the second denotes new outputs.

- **Snapshot start.** B installs the snapshot that A saved at the migration start. For each update B can perform a full forward pass on the preceding ID (**snapshot + ID**) or directly replay the recurrent inputs A computed (**(3) snapshot + log**).

- **ID start.** B follows the operation order of path 1 to rebuild history preceding the notice. It can then continue recomputing from IDs (**ID throughout**) or switch to replay starting at the first new update (**(4) ID + log**).

All combinations share scheduling, progress query and stop rules within each model and engine. We hold one stage fixed to compare choices for the other.

### 4.3 Connecting history restoration to compact-log replay

**Where replay begins.** Paths 3 and 4 both restore the state at the instant A has emitted the last token of the starting prefix but has yet to use it as the next input. Starting with the next step, A records the actual recurrent kernel inputs in each layer and sends them to B along with the newly generated ID. While installing the snapshot or rebuilding history, B buffers entries by generation position. The first entry already contains the update from consuming the last token of the starting prefix. B applies it directly to the matrix to avoid computing that step twice.

**After each replay step the matrix must match A’s at that step bit for bit.** B obtains the initial matrix from the snapshot or rebuilds an identical matrix in the original order. Given bitwise identical matrices at the previous step, B supplies the actual keys, values and gates used by each layer of A to the same deterministic single-step operation at the same precision. This yields bitwise identical matrices at the next step. The update does not read B’s short-convolution buffers. More tokens from A simply extend this sequence of updates. B can retain completed work and apply the new log entries in order.

**Before independent decoding, all state read by the next step must refer to the same endpoint.** B first reads the short-convolution buffers when computing its own keys and values. If A emits another token before stopping, the earlier buffers are stale even after B applies the extra matrix update. For hybrid 9B, B reuses the 50.33 MB matrices replayed to the endpoint, obtains the last three columns of convolution inputs (1.18 MB) from the final packet and aligns valid KV separately. Pure 9B also requires alignment of the Engram state.

**Continuing KV in hybrid models.** A sends historical KV for a snapshot start, whereas B rebuilds it locally for an ID start. For new outputs, ID recomputation generates KV locally at B and log replay requires A to send the new KV. Logs and KV share a link. B counts a position as restored only when both are ready. During history reconstruction, path 4 buffers new KV by position to prevent the two segments from overwriting one another.

In path 3, B can replay log entries and update the recurrent matrices before A stops. We implement two KV transfer methods for this path. **Per-step transfer** sends historical KV first, followed by the GDN snapshot and then new KV at every step. **Multi-round precopy** sends the GDN snapshot first, then historical KV, and upon each acknowledgment sends all KV added since the last round.

## 5 Evaluation

### 5.1 Setup and metrics

Paths 1–3 form the main experiment (Table 1). Both this experiment and the four catch-up combinations have **1,920/1,920 complete configurations** (two GPU pairs, four models, six rates, four loads and ten inputs), with three attempts per path including incomplete handoffs. The two comparisons share 5,748 path 3 trials, so their counts cannot be added. Both ignore the end-of-sequence token (EOS) to keep requests generating until handoff. We test completion during catch-up separately and end two-host replay at trace lengths.

The **maximum pause P** is the largest consecutive token gap from A’s last output before notification through B’s first. From notification we time B’s first token and **confirmed release R**, the time by which A has both reclaimed local state and received B’s acknowledgment.

**Deadlines.** A path meets a per-request deadline if R meets it in all three trials. We apply 0.5–2 second deadlines retrospectively to recorded timings, retaining median P and R. The deadlines do not trigger stops in these experiments or measure time to evacuate a server.

### 5.2 Bitwise continuation and the cost of separate recovery

**All 17,280 actual handoffs in the main experiment passed per-trial verification.** We save the handoff states at A’s actual stop and after recovery at B before independent decoding. After each timed trial we run a nonmigrating reference on the same GPU model with the same configuration, matching the emitted prefix and actual handoff position. For A, B and the reference we compare data types, shapes and SHA-256 hashes of the raw bytes in logical order. The checks cover recurrent matrices, short-convolution buffers and, where applicable, Engram state or all valid KV. We then compare B and the reference step by step for the first 30 steps of full logits at original precision and token IDs, totaling 518,400 steps. State copies count toward migration time. Hashing and comparisons are timed separately.

Pure models decode the foreground independently. For these models we stop background service for verification. For hybrid models we resubmit the original foreground and background requests to SGLang. B and the reference had different actual batch sizes on the first decode graph in 4,320/8,640 trials. Only this first execution was recorded for batch size. Bitwise agreement is limited to the conditions tested.

**Does requesting a stop determine the handoff position?** A emitted one more token after B requested a stop in 5,142 of the 5,760 main path 3 trials. For the 2,880 short-input trials with step-level timestamps, we checked A’s actual output at B’s request time. In 1,691, B had already recovered to the exact position A had emitted. The final position still advanced by one in all of them. We examine the effect of stale buffers on continuation and how early replay and deferred synchronization affect migration time.

**Matching matrices alone are insufficient.** Even with only two steps between start and stop and bitwise matches for all 24 layers of recurrent matrices and valid KV, stale buffers changed first-step logits in all 15 trials. Checking IDs alone would miss six. With matrices, KV and last ID fixed, replacing only the buffers restored agreement (Table 2).

**Batching can change rounding [14].** On one RTX 3090 with fixed initial state, weights and 32 consecutive input steps, stepwise computation matched all 120 native matrices. Two batched runs agreed with each other but matched none. Folding history into prefill and batching up to 32 updates each changed continuations on five of 12 GSM8K problems. B preserves native stepwise decoding order.

**Table 1.** Default settings. All paths and both replicas use the same engine within each model.

| **Item** | **Setting** |
|---|---|
| Hardware | Two RTX 3090s or two L20s on one host, one GPU each for A and B. |
| Pure GDN | PatrickHaller/gdn-midtraining-sft (2B) and summerAIO/Cyber-9B-Qwen-AllGDN-Engram. Custom engine with PyTorch and the Flash Linear Attention single-step recurrent kernel. |
| Hybrid GDN | Qwen3.5-2B and Qwen3.5-9B. SGLang v0.5.21 with replay through the Triton single-step decode kernel. New KV entries, when transferred, are sent per step. |
| Execution | Greedy decoding with CUDA Graphs. Each replica serves zero or one continuously decoding background request. |
| Inputs and notice | Two IFEval and three GSM8K inputs (25–103 tokens), five WildBench v2 inputs (1,003–6,021 tokens). In each set of five, notify after 32, 128, 64, 32 and 128 generated tokens, respectively. |
| Link | Packets share bandwidth in FIFO order at 30, 50, 100, 250, 500 or 1,000 MB/s. Native communication cost, no injected latency. |
| Pairing | The same request and actual start position within each configuration. Three trials per path. Use within-configuration medians, equal weights across configurations and round after differencing. |

**Table 2.** Hybrid 9B on two idle RTX 3090s at 1,000 MB/s, five short inputs. Paths 1 and 3 use actual handoffs. Other rows independently replay each prefix and stop on B’s original GPU. State and 30-ID matches count trials, logits count steps.

| **Recovery** | **State** | **Logits** | **IDs** |
|---|---|---|---|
| Replay, initial buffers | 0/15 | 0/450 | 6/15 |
| Same replay, replace buffers | 15/15 | 450/450 | 15/15 |
| (3) Replay, final buffer refresh | 15/15 | 450/450 | 15/15 |
| Fold history into prefill | 0/15 | 0/450 | 15/15 |
| Batch 32 steps, restore correct KV | 0/15 | 0/450 | 12/15 |
| (1) Prefill prompt, rebuild each step | 15/15 | 450/450 | 15/15 |

**Hardware boundary.** Without migration, one native step on an RTX 3090 and a 4090 with five IDs and two initial states agreed across three same-card repetitions but differed in logits for all ten cross-model pairs. We compare paths on matched GPU models only.

Both timing controls below passed per-trial state and 30-step logit and ID checks. We report medians of differences between within-configuration three-trial medians.

**Replay during reception.** We ran 720 trials per method on pure 2B and 9B with five short inputs, four loads and six rates, in separate batches on different RTX 3090 pairs. Both requested a stop upon unpacking the initial message. Replaying arrivals instead of waiting for the final packet reduced P in 116/120 configurations at 30, 50 and 100 MB/s (40 each), by 84.4, 48.0 and 17.7 ms respectively. In 22 retrospectively matched configurations with identical stops, prefixes and final states across six trials, every overlapping trial beat every deferred trial (median 37.3 ms). At 250–1,000 MB/s the difference was about 2 ms and reversed with another batch. This tests overlap only after the stop request.

**Deferring short-convolution buffers to the final packet.** We alternated two methods on the same pair of RTX 3090s using two short inputs each on hybrid 2B and 9B, notification at step 32, idle A and busy B. Both followed path 3, for 72 trials in total. Per-step synchronization sends one column of convolution inputs with each log entry, retaining the last three on B’s CPU. Final synchronization sends only the last three columns after the stop. Both install the buffers on the GPU once before takeover. At 30 MB/s, deferral reduced traffic during catch-up, and A generated 7–13 fewer tokens across the four configurations. Including the resulting savings in logs and KV, total transfer fell by 13.01 MB and R by 410.4 ms. Sending two extra columns at handoff increased P by 15.0 ms. Deferral released A earlier for every cross-trial pairing in all four configurations. Only one had consistently longer P. At 100 and 1,000 MB/s, four configurations each, we saw no consistent release advantage.

The trade-off depends on the number of steps. If A generates N tokens after the initial snapshot, per-step synchronization sends N columns and deferred synchronization sends three. Holding the 2,880 actual stop positions of path 3 in the hybrid main experiment fixed, we calculate that the volume of convolution inputs falls from 21.25 to 2.65 GB (87.5%). This fraction covers only convolution inputs. At 1,000 MB/s, 243/480 trials had fewer than three steps, so deferral would send more.

### 5.3 Catch-up completion and the cost of restoring history

All 16,239 handoffs in 23,040 attempts passed per-trial checks (487,170 steps). The remaining 6,801 attempts reached the 60-second limit (5,617), context limit (950) or source capacity limit (234). We include these attempts in the handoff denominator and exclude them from consistency verification.

**A snapshot saves one rebuild. A log saves a forward pass per update.** With B idle and new tokens processed by ID, starting from snapshots instead of IDs raised completions from 1,412 to 1,951, leaving 929 incomplete. With only B busy even a snapshot yielded 1/1,440 handoffs. With both busy, slower output at A let B drain more work, yielding 721. Log replay completed every handoff with either start (Table 3).

**Table 3.** Completed handoffs for four catch-up combinations by load. Each combination attempts 1,440 trials per load, 5,760 in total. Busy means serving one additional background request.

| **History** | **New outputs** | **Both idle** | **Only A busy** | **Only B busy** | **Both busy** | **Total** | **Rate** |
|---|---|---|---|---|---|---|---|
| Snapshot | ID recomputation | 800 | 1,151 | 1 | 721 | 2,673 | 46.4% |
| Snapshot | Log replay (3) | 1,440 | 1,440 | 1,440 | 1,440 | 5,760 | 100% |
| ID rebuild | ID recomputation | 459 | 953 | 0 | 634 | 2,046 | 35.5% |
| ID rebuild | Log replay (4) | 1,440 | 1,440 | 1,440 | 1,440 | 5,760 | 100% |

A sends about 0.2–0.5 MB per logged token including any incremental KV. In Table 2’s 15 idle catch-up trials, logging and sending slightly slowed A. On the same B GPU the median gap after takeover was 74 ms, versus 0.45 ms to replay one available update.

**How much work remains after IDs reach B?** In Table 3, snapshot + ID failed to catch up within 60 seconds in all 180 trials on two L20s with hybrid 2B and 9B, busy B, five short inputs and 30, 50 or 100 MB/s. At that point each trial had at most one transmitted ID still unread. The median number of IDs read but awaiting computation was 13 for 2B and 26 for 9B. In a separate batch of 180 matching trials on the same GPU pair, path 3 took over within 2.78 seconds in all cases. The backlog arose mainly after B received the IDs.

**Stop timing changes who waits for B to rebuild history.** Across all 1,280 configurations at 100–1,000 MB/s, replacing direct transfer (2) with rebuilding (1) after an immediate stop released A 381.6 ms earlier on average and lengthened the maximum user pause by 2,796.1 ms. With ongoing log replay, replacing a snapshot (3) with ID reconstruction (4) released A 2,291.5 ms later on average but shortened the maximum pause by 132.0 ms. Both metrics reversed in 1,198 configurations. In 1,118 the reversal held for all nine cross-trial pairings for each of paths 1 vs. 2 and 3 vs. 4. Among the 640 configurations where paths 3 and 4 shared the same physical GPU pair, 636 showed the reversal by three-trial medians.

**Meeting deadlines.** Of 320 configurations per rate, paths 3 and 4 met a 1-second limit in 20 and 73 configurations respectively at 30 MB/s, and in 128 and 80 at 50 MB/s. Across tested limits of 0.5–2 seconds path 4 led at 30 MB/s, path 3 at all five higher rates.

**When snapshot transfer is slow, path 4 can also release A earlier than path 3.** Path 4 both shortened the pause and released A earlier in 247 of 1,920 configurations. Requiring both advantages in all nine cross-trial pairings leaves 202 configurations, 194 at 30 or 50 MB/s. To explain the behavior we retrospectively selected two long inputs (1,003 and 4,442 tokens) on hybrid 9B notified after 32 generated tokens. Figure 3 includes all 32 configurations at 30 and 50 MB/s on both GPU models under four loads. Within each configuration paths 1, 3 and 4 shared the same physical GPU pair and migration start. All 288 handoffs, three trials per path, passed per-trial state, full logit and ID verification for the next 30 steps.

Path 1 released A in 61.7 ms on average but exposed a mean maximum pause of 3.45 seconds during reconstruction. On path 4, A generated about 39 tokens during B’s 2.47-second rebuild. B then requested a stop after another 46.7 ms of replay. Compared with path 1, paths 3 and 4 shortened mean P by 82.0% and 95.6%, with path 4 releasing A 2.54 seconds later than path 1.

Historical KV occupied 33.92 and 146.60 MB, bringing initial transfers on path 3 to 85.43 and 198.13 MB. Path 4 sent 4.34 and 18.09 KB of IDs and rebuilt KV and GDN locally. In all 96 trials per path the longest pause occurred as A enqueued initial state on path 3 and at handoff on path 4. Path 4 shortened mean P by 468.0 ms and released A 2.31 seconds earlier.

Time spent sending initial state can also delay handoff. At the end of this transfer, path 3 already had 59 log entries queued on average. From the notice, **in 28 of 32 configurations even the latest release by path 4 preceded the earliest completion of the initial transfer by path 3.** The remaining four all used two RTX 3090s, 50 MB/s and 1,003 input tokens. Path 3 released A after 2.11 seconds on average. Path 4 finished rebuilding after 2.61 seconds and released A after 2.73 seconds. With the same input and bandwidth on two L20s, path 4 took only 1.69 seconds to rebuild and reversed the release order (1.78 seconds for path 4 and 2.17 for path 3).

Holding other conditions fixed from 30 to 1,000 MB/s, initial transfer on path 3 fell from 5.11 to 0.60 seconds while rebuilding took about 2.47 seconds. Path 4 reduced P in all 96 configurations, yet released earlier in only 16/16, 12/16 and 4/16 at 30, 50 and 100 MB/s and 0/48 across 250, 500 and 1,000 MB/s. Even at 30 and 50 MB/s it released later in all 16 cases for a different 1,984-token prompt notified at step 128. Both lengths changed, limiting attribution.

**Why does path 3 represent catch-up in the main experiment and traffic replays?** Both log combinations completed all handoffs. Across 1,920 configurations paths 1, 3 and 4 had mean maximum pauses of 3,239.5, 203.7 and 79.4 ms. Relative to path 1, path 3 obtained 96.1% of the pause reduction achieved by path 4. Moving from path 3 to path 4 saved another 124.3 ms on average but released A 1.75 seconds later. Path 3 released A earlier in 1,658 configurations, or 822 of the 964 where the two paths used the same physical GPU pair. Figure 3 shows when to consider path 4. With large historical KV, few generated tokens and a slow link, B may rebuild history and catch up before path 3 can transfer its initial state.

**Figure 3.** Migration of hybrid 9B after 32 generated tokens on long prompts. Each point averages 16 configurations at the indicated rate. Parentheses give confirmed release time R and maximum user pause P in seconds. Axes match across panels. Lower and further left is better.

### 5.4 Trade-offs between the two stop paths and catch-up

**The endpoint trade-off held in all tested configurations.** Path 3 shortened mean P by 3.04 seconds and delayed release by 0.98 seconds relative to path 1 (Figure 4). All nine pairings retained that direction in all 1,920 configurations. Of the three main paths, path 1 always released earliest and path 3 had the shortest P in 1,911. In 1,718 configurations P decreased and R increased strictly from path 1 to 3, including 1,563 under all 27 trial combinations.

**Common release deadline.** At 1 second, paths 1, 2 and 3 met the deadline in 1,920, 1,506 and 1,299 configurations. In 207 configurations path 2 met the deadline while path 3 missed it at least once. Among the 1,299 meeting it on all three paths, path 3 minimized P in 1,290, beating both stop paths even in its worst trial against their best in 1,254. Against the shorter-pause stop path in each configuration, path 3 saved 141.6 ms and delayed release by 43.6 ms (paired medians). At 0.5 and 2 seconds it minimized P in 910/919 and 1,608/1,617 common configurations.

**Transfer can take longer than reconstruction.** In 176 of 202 departures from strict ordering, path 1 had shorter P than path 2, all at 30–100 MB/s. In 156, B had issued its first token on path 1 before path 2 finished sending. At these rates the shorter pause on path 1 occurred in 149/384 configurations notified at step 32 but only 4/384 at step 128 as recomputation grew. A background request at B raised mean hybrid path 1 pauses by 97.5%.

Matching other settings, longer prompts increased mean hybrid path 2 traffic from 38.8 to 111.9 MB and the number of cases with shorter P on path 1 from 8/480 to 64/480. Fixed matrix sizes kept pure model traffic at 24.7 MB for both sets.

**Later takeover can mean less waiting.** In 1,873 configurations path 3 transferred more bytes and delayed both takeover and release relative to path 2, yet reduced P. While A continued generating, B replayed 65,146/68,928 updates (94.5%) before requesting a stop in 2,880 short-input trials.

**Paths 2 and 3 converge.** From 30 to 1,000 MB/s their pause difference narrowed in all 320 matched pairs. Median paired savings on path 3 fell from 1,210.6 to 53.1 ms and additional release time from 687.2 to 30.8 ms. Paths 1 and 3 still differed in P by 1.82 seconds (median). The other 26 ordering exceptions occurred at 250 MB/s or above. In nine, path 2 shortened P by a median 3.9 ms and path 3’s longest gap occurred at startup. In 17, path 3 released earlier by a median 11.5 ms with overlapping trial ranges. Local reclamation alone followed the order 1, 2, 3 throughout.

**GDN recovery without KV.** On pure GDN, path 3 reduced P relative to path 2 in 951/960 configurations, also delaying release in 948. Mean P fell 74.1%, from 414.0 to 107.4 ms.

**Figure 4.** Main paths. Left, mean (R, P) in ms over 1,920 configurations. Middle and right, the same 320 configurations at different bandwidths. All axes use matched logarithmic scales.

Reusing timings for paths 1 and 2 on hybrid models, strict ordering held in 874/960 configurations with per-step KV transfer and 807/960 with multi-round precopy. Both preserved shorter P and later release for path 3 versus path 1 throughout. We report per-step transfer by default.

**Can early KV transfer alone explain the pause reduction?** Even if all KV were already copied for hybrid 9B, sending the complete uncompressed recurrent matrices (50.33 MB) only after A stops, with B waiting for all matrices before decoding, requires at least 1,677.7 and 1,006.6 ms at 30 and 50 MB/s. Even the longer P of the two KV modes of path 3 in each configuration was below that bound in **156/160 configurations**. Across 80 configurations per rate the median margins were 1,328.0 and 652.1 ms. The bound applies only to paths that transfer the entire matrix after stopping.

**Completion before handoff.** In 96 main configurations EOS preceded notification. The remaining 1,824 showed none through 30 steps after takeover. At 30 MB/s we reran path 3 capped at 256 output tokens for 56 configurations reaching that length before the stop request in at least one trial. A finished 165/168 trials (P through last output, R through local reclamation). Three handed off and passed verification. Against reused stop timings, path 1 released earliest and path 3 minimized P in all 56.

### 5.5 Throughput of migrating and background requests

We compare foreground and background rates in 480 configurations with one background request per replica (Figure 5).

Switching from path 2 to 3 improved foreground throughput in all eight deployments, though it remained below the pre-migration rate. **Aggregate throughput depends on how much compute the background yields.** Our custom engine for pure models alternates between foreground and background. Foreground throughput rose by 15.7 percentage points and background fell by 16.0, nearly canceling out. The SGLang engine for hybrid models batches decoding. Foreground rose by 18.1 points, background fell by just 1.2 points and aggregate throughput rose in all 240 configurations. We compute each difference within the same model and engine. As model and engine both change between families, the difference cannot be attributed to architecture alone.

**Figure 5.** Throughput shares from first enqueue to B’s first token, normalized by aggregate rate up to 500 ms before notification. Equal weights across four deployments per family.

### 5.6 Online migration on two hosts with two GPUs

**Trace replay.** We map two instances of one service (i0096402, i0333251) in the first Chutes row group [15] to two hosts, each running Qwen3.5-2B on one RTX 3090. We preserve arrivals, initial assignments and lengths. The trace omits text, so we match input lengths with WildBench v2 and stop at recorded output lengths, ignoring earlier EOS.

Following Llumnix [1, 16], our scheduler checks unfinished counts every 500 ms. If the counts differ by at least two, it selects the shortest context on the busier host among requests that have emitted a token and have never been chosen. Requests run concurrently, with one incoming migration per replica until B resumes or A finishes and cleans up. Paths schedule independently and may migrate different requests at different positions. We time P at a common client and R locally at A.

**Bandwidth available to migration.** To model limited allocations under competing traffic or resource policies, we cap migration data at 50 MB/s per direction and compare against uncapped transfer. We replay minutes 5–15, 70–80, 130–140 and 190–200 twice, once per setting. Each window runs the control and all three paths in an order rotated across intervals and matched across networks. We retain unfinished requests after five minutes of warm-up and let all arrivals finish after new migrations stop.

TCP/TLS uses separate data and control channels without injected delay. Uncapped calibration gave 1,170.2 MB/s median goodput and 0.112 ms median ICMP round trip. In uncapped replay median path 2 goodput from first send through acknowledgment was 445.5 MB/s and the median path 3 query round trip was 0.522 ms.

All 2,094 handoffs passed per-trial state, full logit and ID checks (61,643 steps, up to 30 per handoff or through completion). Another 27 requests finished at A after triggering and counted toward R. Three ended before notification took effect. Neither enters handoff verification.

**Release and long gaps rank oppositely.** In both networks mean R increased from path 1 to 2 to 3 (Table 4). Pooled long-gap counts decreased in that order at every tested threshold from 0.5 to 5 seconds (Figure 6). Path 1 delivers IDs early but leaves rebuilding to B. Path 2 transfers state after stopping. Path 3 overlaps transfer and recovery with generation.

Relative to path 2, path 3 delayed release by 130 ms under the cap and 156 ms without it. More bandwidth shortens exposed transfer on path 2. The advantage of path 3 in mean P narrowed from 1,199 to 193 ms. P compares means over actual handoffs, which can involve different requests. R covers all triggered migrations. Under the cap path 3 reduced gap counts at every threshold in each interval. Without it some comparisons reversed.

Throughput differed by less than 0.1% in both settings and path 3 had slightly higher P95 gaps. In 403/739 path 3 handoffs the longest pause occurred while A still generated.

**Full responses.** We tracked each of the 1,068 new requests through its last token and counted only the longest gap per response. Of these, 1,066 had multiple tokens. At 50 MB/s, requests with a pause of at least 2 seconds fell from 191 on path 2 to 129 on path 3 (32.5%, down 15, 16, 18 and 13 per interval). Uncapped counts fell from 138 to 132 (4.3%, interval changes +1, −1, −3, −3). Both controls had 114. Under the cap, P95 of per-response maximum gaps fell from 6.15 to 4.71 seconds, yet the median paired reduction was just 0.42 ms. Savings concentrated in the tail.

**The capped difference persists among requests handed off by both paths.** At 50 MB/s, paths 2 and 3 completed 400 and 356 handoffs (Table 4). Among 311 new requests handed off by both, 104 had a pause of at least 2 seconds on path 2 and 70 on path 3. Only path 2 reached the threshold for 36 requests and only path 3 for two. Net reductions across intervals were seven, eleven, eleven and five. Without the cap the counts were 81 and 78 among 346 shared handoffs. Pairing controls for request identity, while migration starts and batching times still depend on scheduling in each run.

To assess repeatability of the uncapped difference between paths 2 and 3, we separately replayed minutes 5–65 three times, rotating the order of the three migration paths. This hour includes the first interval above and is analyzed separately. Of 1,626 new requests per run, 1,624 had comparable gaps. For pauses of at least 2 seconds anywhere in a response, counts were 150, 147, 148 on path 2 and 149, 148, 146 on path 3. **The difference was only one or two requests per run, with the leader changing.**

**Early release can leave B busy.** In each one-hour run mean P decreased and R increased from path 1 to 3. Over actual handoffs, mean P was 9,700, 775 and 644 ms, and mean R was 26, 193 and 296 ms. Busy migration slots blocked 3,066, 147 and 1,078 checks respectively. On path 1 the slot remains occupied while B rebuilds. All 4,850 handoffs passed per-trial checks (142,490 steps). Another 21 requests finished before handoff.

### 5.7 Batch evacuation on two hosts with four GPUs

**Load balancing values incremental reclamation. Shutdown waits for the last confirmed release.** From batch notification we track both times per active request and the longest gap through completion, including requests finishing at A.

Each host runs Qwen3.5-2B on two RTX 3090s. Two source-to-destination GPU pairs share 50 MB/s. Following Section 5.6 we use six additional streams of the same service, two per source and one per destination GPU. Of four disjoint ten-minute windows, the fourth stopped when path 1 exhausted destination KV capacity during reconstruction. Three completed (2,380 arrivals, one run per condition per window).

In the control we check every 0.5 seconds from second 60. Once each source GPU has at least six decoding requests and each destination has at least one, we issue the notice at the next check. All paths share this time and redirect new arrivals to B. The control finishes active requests at A. Path 1 sends IDs in bulk and rebuilds serially per B GPU. Path 2 sends the next request after acknowledgment and reclamation. Path 3 catches up serially as A keeps decoding, allowing local completion while queued or catching up.

**Table 4.** Four ten-minute windows per network. P averages actual handoffs, which can differ by path. R covers all triggered migrations, ending at local reclamation for requests finishing at A. Throughput sums both hosts. P95 pools all inter-token gaps in the windows.

| **Link** | **Path** | **Handed off / triggered** | **P (ms)** | **R (ms)** | **Total (tokens/s)** | **Gap P95 (ms)** |
|---|---|---|---|---|---|---|
| 50 MB/s | No migration | — | — | — | 188.32 | 27.41 |
| 50 MB/s | (1) Stop-and-rebuild | 272/272 | 10,375.2 | 67.03 | 186.48 | 53.77 |
| 50 MB/s | (2) Stop-and-transfer | 400/400 | 1,970.5 | 1,124.28 | 188.11 | 27.66 |
| 50 MB/s | (3) Snapshot + log | 356/378 | 771.3 | 1,253.85 | 188.21 | 28.81 |
| Uncapped | No migration | — | — | — | 188.32 | 27.42 |
| Uncapped | (1) Stop-and-rebuild | 274/274 | 10,852.9 | 35.34 | 186.39 | 53.92 |
| Uncapped | (2) Stop-and-transfer | 409/409 | 1,006.1 | 190.34 | 188.25 | 27.56 |
| Uncapped | (3) Snapshot + log | 383/388 | 812.9 | 346.43 | 188.26 | 27.91 |

**Figure 6.** Long gaps across all requests in four matched intervals per setting. Every qualifying gap inside the window counts, including repeats within a request. Logarithmic vertical axis. Labels mark counts at 2 seconds.

Mean local reclamation time increased from path 1 to 3 in all windows (Figure 7). Pooled means were 0.410, 3.125 and 4.716 seconds. Mean maximum pauses were 119.45, 3.30 and 1.32 seconds. Serial rebuilding after bulk receipt left the 41 handoffs on path 1 waiting 92.66 seconds on average from acknowledgment to reconstruction.

Including queue time and acknowledgment, mean confirmed release was 1.455, 4.861 and 4.724 seconds. Path 2 reclaimed earlier but waited another 1.74 seconds on average for confirmation versus 0.01 for path 3. We count requests finishing at A through local reclamation.

Path 1 cleared both sources first in windows 1 and 2 (Table 5). In window 3 it reclaimed local state for 14/15 requests within 0.1 seconds. One request finished at A while queued, delaying final release to 15.20 seconds. Path 3 finished at 11.52 seconds.

**Table 5.** Last confirmed release across both source GPUs in seconds from notification. For the control we count through final completion and local reclamation.

| **Window** | **Active** | **Control** | **(1)** | **(2)** | **(3)** |
|---|---|---|---|---|---|
| 1 | 15 | 25.00 | **5.11** | 18.22 | 19.08 |
| 2 | 12 | 12.76 | **1.14** | 14.00 | 13.00 |
| 3 | 15 | 30.28 | 15.20 | 16.18 | **11.52** |

With snapshot + log (3), the two migration channels spent 0.82, 1.83 and 5.37 seconds in cumulative waits for shared bandwidth in the three windows. **Even with contention, active requests experiencing pauses of at least 2 seconds after notification fell from 5, 7 and 7 on path 2 to 0, 2 and 2 on path 3.** Among the 15 requests handed off by both paths, the count fell from ten to four. Nine others saw long pauses on path 2 but finished at A while queued or catching up on path 3, avoiding final handoff. Among the other 2,332 requests with recorded gaps, 1,085, 1,261, 1,082 and 1,081 experienced such pauses over the full response in the control and on paths 1, 2 and 3, respectively.

**Figure 7.** The same 42 active requests across conditions (15, 12 and 15 by window). Left, requests with gaps reaching each threshold, including the full gap spanning notification. Right, cumulative local reclamation.

Paths 1–3 handed off 41, 28 and 15 requests. The remaining 1, 14 and 27 finished locally. All 84 handoffs passed per-trial KV, matrix, convolution, full logit and ID checks (2,360 steps, ten requests with fewer than 30 remaining steps checked through completion).

## 6 Conclusion

GDNShift separates the state needed to replay updates from the state needed to generate independently. The matrices can advance before the final handoff position is known, provided that B aligns convolution buffers and other state at the actual stop. Both log paths completed every handoff in our controlled comparison, while a snapshot alone could not compensate for slow processing of new outputs.

Stop-and-rebuild released A earliest in every main configuration, and snapshot + log always shortened the pause relative to it. Rebuilding history from IDs shifts cost to the user when A stops immediately and to A when generation continues. When a large snapshot blocks new updates, rebuilding can shorten both waits. Catch-up reduced long pauses under limited bandwidth in two-host replay. Without a cap the difference narrowed and the leader changed. Batch evacuation further separates incremental reclamation from final release. Background costs can offset foreground gains.

Our results cover the tested homogeneous GPU pairs, deployments of up to two hosts and replayed workloads. Online path selection, migration triggers and batch deadlines remain open.

## References

- [1] Biao Sun, Ziming Huang, Hanyu Zhao, Wencong Xiao, Xinyi Zhang, Yong Li, and Wei Lin. 2024. Llumnix: Dynamic Scheduling for Large Language Model Serving. In _18th USENIX Symposium on Operating Systems Design and Implementation (OSDI ’24)_, 173–191.

- [2] Songlin Yang, Jan Kautz, and Ali Hatamizadeh. 2025. Gated Delta Networks: Improving Mamba2 with Delta Rule. In _13th International Conference on Learning Representations (ICLR ’25)_.

- [3] Christopher Clark, Keir Fraser, Steven Hand, Jacob Gorm Hansen, Eric Jul, Christian Limpach, Ian Pratt, and Andrew Warfield. 2005. Live Migration of Virtual Machines. In _2nd Symposium on Networked Systems Design and Implementation (NSDI ’05)_, 273–286.

- [4] Moritz Hoffmann, Andrea Lattuada, Frank McSherry, Vasiliki Kalavri, John Liagouris, and Timothy Roscoe. 2019. Megaphone: Latency-conscious State Migration for Distributed Streaming Dataflows. _Proceedings of the VLDB Endowment_ 12, 9 (2019), 1002–1015. doi:10.14778/3329772.3329777.

- [5] Yao Fu, Leyang Xue, Yeqi Huang, Andrei-Octavian Brabete, Dmitrii Ustiugov, Yuvraj Patel, and Luo Mai. 2024. ServerlessLLM: Low-Latency Serverless Inference for Large Language Models. In _18th USENIX Symposium on Operating Systems Design and Implementation (OSDI ’24)_, 135–153.

- [6] Tianhang Ding, Jianchun Liu, and Hongli Xu. 2026. Pallas: A Proactive KV Cache Migration Framework for LLM Inference in AI-RAN. arXiv:2608.16477.

- [7] Rui Pan, Zhuang Wang, Zhen Jia, Can Karakus, Luca Zancato, Tri Dao, Yida Wang, and Ravi Netravali. 2025. Marconi: Prefix Caching for the Era of Hybrid LLMs. In _Proceedings of Machine Learning and Systems (MLSys ’25)_, Vol. 7.

- [8] Junqing Lin, Jingwei Sun, and Guangzhong Sun. 2026. DeltaLog: Deferred Materialization of Recurrent States for Linear Attention Decoding. arXiv:2608.15533.

- [9] Ze-Wei Liou, Harris Nover, Amey Naik, Andrii Skliar, Igor Shovkun, Ido Shahaf, and Tri Dao. 2026. ReplaySSM: Cache SSM Inputs, Not State. arXiv:2610.13778.

- [10] Llumnix contributors. Qwen3-Next migration correctness test. Llumnix source code, commit 9ddea7cb, lines 255–269.

- [11] catyans. Prototype live P-to-D token handoff. SGLang, GitHub pull request #32177.

- [12] zeyuan-lcl. Add NIXL CPU-buffer PD support for TDX/CC. SGLang, GitHub pull request #45779.

- [13] Zekun Wang and Yizhuo Wang. 2026. FrontierReplay: Split-Free Exact Prefix Caching for Hybrid Language Models. arXiv:2611.26020.

- [14] PyTorch contributors. Numerical accuracy: Batched computations or slice computations. _PyTorch 2.9 documentation_.

- [15] William Nixon, Jon Durbin, Florian Standhartinger, Haryadi S. Gunawi, and Juncheng Yang. 2026. A Year in LLM Serving — Chutes Production Trace. Dataset. Anonymized request trace (Parquet). arXiv:2608.13573.

- [16] Llumnix contributors. Rescheduling defaults: scheduling interval and candidate ordering. Llumnix source code, commit aa9097c8, lines 196–205.
