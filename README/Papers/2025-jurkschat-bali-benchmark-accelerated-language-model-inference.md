# BALI—A Benchmark for Accelerated Language Model Inference

> **Paper metadata**
>
> - **Authors:** Lena Jurkschat, Preetam Gattogi, Sahar Vahdati, Jens Lehmann
> - **Published:** 2025
> - **Venue:** IEEE Access
> - **Identifier:** `DOI 10.1109/access.2025.3576898`
> - **Source URL:** https://doi.org/10.1109/access.2025.3576898
> - **Edition:** doi:10.1109/access.2025.3576898
> - **Ingest source:** `README/Papers/pdfs/2025-jurkschat-bali-benchmark-accelerated-language-model-inference.pdf`
> - **PDF SHA-256:** `407dae85626fb8fb867981faa0b6025d32af42899d4737327980fac5bfa755bd`
> - **Evidence Digest:** `0e2d702c472805b8482f81206e7b2c2651966ddf0dea2b22628c33ae10681917`
> - **Ingested:** 2027-01-01
> - **Transcription method:** pymupdf4llm + clean-pdf-http.py (accounts/fireworks/routers/deepseek-v4p1-flash-1214-ultrafast, gated by check-cleanup.py)

## Related repository material

- **Papers:** [DeepSpeed-FastGen: High-throughput Text Generation for LLMs via MII and DeepSpeed-Inference](./deepspeed-fastgen-high-throughput-text-generation-for-llms-via-mii-and-deepspeed.md) — cited in references (arXiv:2401.08671)
- **Papers:** [SpecInfer: Accelerating Large Language Model Serving with Tree-based Speculative Inference and Verification](./specinfer-accelerating-large-language-model-serving-with-tree-based-speculative.md) — cited in references (arXiv:2305.09781)
- **Papers:** [Inference with Reference: Lossless Acceleration of Large Language Models](./inference-with-reference-lossless-acceleration-of-large-language-models.md) — cited in references (arXiv:2304.04487)
- **Papers:** [MLPerf Inference Benchmark](./2020-reddi-mlperf-inference-benchmark.md) — cited in references (arXiv:1911.02549)

- **Plan & brief:** [Plan 002 — Verification pipeline](../Plans/002-verification-pipeline-and-ergonomics-plan.md) · [Research brief](../Guides/.briefs/inference-verification-methodology-find-papers-brief.md) — this search collected the paper for its kernel, scheduler or measurement verification method.

---

Received 12 May 2025, accepted 1 June 2025, date of publication 5 June 2025, date of current version 12 June 2025. _Digital Object Identifier 10.1109/ACCESS.2025.3576898_

# BALI—A Benchmark for Accelerated Language Model Inference

## LENA JURKSCHAT 1, PREETAM GATTOGI 1, SAHAR VAHDATI1, AND JENS LEHMANN1,2

1Technische Universität Dresden, Center for Interdisciplinary Digital Sciences (CIDS), ScaDS.AI Dresden/Leipzig, 01062 Dresden, Germany

2Amazon (work done outside of Amazon), 01097 Dresden, Germany

Corresponding author: Lena Jurkschat (lena.jurkschat@tu-dresden.de)

The authors acknowledge the financial support by the Federal Ministry of Research, Technology and Space of Germany and by Sächsische Staatsministerium für Wissenschaft, Kultur und Tourismus in the programme Center of Excellence for AI-research ‘‘Center for Scalable Data Analytics and Artificial Intelligence Dresden/Leipzig’’, project identification number: ScaDS.AI.

**ABSTRACT** The rise of Large Language Models (LLMs) has revolutionized natural language processing, enabling advancements across diverse applications, including chatbots, live translators, content generation, virtual assistants, and domain-specific automation tools. These applications rely on real-time or near-realtime responses to process sequential LLM requests, creating a critical demand for efficient and accelerated inference. These developments have led to numerous frameworks optimizing inference speed and resource utilization. However, they are often mutually incomparable or are inadequately described due to the lack of standardized benchmarks. Consequently, there is a notable lack of comparison frameworks due to the vast configuration space, bounded factors such as hardware specifications, inference framework parameters, and dataset variations. We propose BALI, an open-source Benchmark for Accelerated Language Model Inference, aiming to provide comprehensive analysis and standardized evaluation metrics to enhance the comparability of LLM performance across configurations. With BALI, we propose substantial measurements to evaluate and rank the efficiency of LLM frameworks across multiple aspects, including sequential decoding, parallelization, and setup efficiency. We show results for mainly small to medium-size models (1-30B parameters) in a sequential or non-batched setup, which is highly relevant for various real-time LLM applications. These observations reveal that the design decisions for such a framework constitute an application-dependent and multidimensional challenge. Thus, our objective is to provide LLM an inference benchmark with a clearly defined evaluation, incorporating multidimensional criteria to provide comparable performance assessments.

**INDEX TERMS** LLM inference, transformer decoder, LLM inference benchmarking, generation speed, performance analysis, inference standardization.

# I. INTRODUCTION

Large Language Models (LLMs) have demonstrated remarkable capabilities in natural language processing tasks, but deploying them efficiently remains a challenge. Open-sourced models such as the LLaMA series [26], [27], Mistral [28], MPT [24] have enabled researchers and developers to experiment with and build upon these models. The lack of unified benchmarks makes it difficult for both researchers and practitioners to compare and select suitable frameworks for LLM deployment in resources-constrained settings. This lack of comparability is due to a wide range of hardware configurations, model architectures and optimization techniques in different frameworks, making it difficult to assess their performance. Furthermore, while the initial cost of pre-training is substantial, it is a one-time effort. In contrast to this, inference remains a continuous process, consuming resources over an extended period of time, which means that it is a significant cost factor. Applications requiring immediate answers, such as conversational assistants (chatbots and voice assistants), live translators, interactive content generators, information retrieval [22], tool-based workflows [20], and agent-based workflows [21], need real-time responses, because an end user or another system is actively waiting for the response. These applications often require multiple inference passes, further highlighting the need for efficient inference.

To address this issue, various frameworks have emerged to accelerate LLM inference, each with its own focus and optimizations. To compare the frameworks and their implemented methods in a consistent manner, several aspects need to be considered, such as the utilized hardware, the model architectures or the framework configurations, as well as dissected inference stages. However, the reported improvements in the literature are often mutually incomparable, due to the large configuration space that arises from the above named aspects. Formalized benchmarks that ensure this consistency over several inference frameworks are not yet existent.

Therefore, we introduce BALI,<sup>1</sup> a benchmark for LLM frameworks that provides a comparability among currently six frameworks or acceleration approaches respectively. Through a centralized way of measuring performance, a dissection of the inference process into separate stages, including model loading times, we aimed for a fine-granular evaluation. BALI allows inference benchmarking fitted to the users application performance needs. Furthermore, we emphasize, that inference efficiency is a multi-aspect evaluation, meaning that applications needs have to be taken into account to make a well-founded decision on the inference setup. Therefore, we introduce categories of inference efficiency to compare the frameworks along several aspects such as model loading, pre-fill phase or parallelization efficiency. In our experiments, we primarily focused on benchmarking scenarios addressing those aspects. Our evaluation examines the influence of input and output length to reveal pre-fill and decode phase efficiency. The benchmark covers both technical perspectives with fixed inputs/outputs as well as end-to-end performance using full prompts of various lengths. Additionally, we evaluated model setup times, which can impact performance when fast model loading is required within researchers applications. BALI introduces the following key features for benchmarking LLM inference: a) comparability of frameworks and techniques due to the usage of a generalized measurement structure with clearly defined metrics for evaluation, b) allowance to application-specific benchmarking through various configuration options. c) introduction and evaluation of multiple inference efficiency aspects considerable within inference setups.

This paper has two core contributions: We propose BALI as a new LLM inference benchmark allowing to compare different LLM acceleration techniques in a well defined pipeline (Figure 1). We use BALI to do an extensive evaluation for LLM inference frameworks, addressing several aspects of LLM inference efficiency: a) inference speed in dependence of sequence length, b) prompt batching, c) influence of the models architecture on inference speed, d) the pre-fill phase efficiency aka the Time to First Token (TTFT) e) latency of models setup time and f) the scaling efficiency over multiple GPUs. Finally, we give an overview of the efficiency of each framework for the evaluated aspects, allowing to consider multiple dimensions for deciding about inference setups rather than relying on single metrics in a restricted, non-application suited setting.

## II. RELATED WORK

LLM inference acceleration frameworks have become widely utilized, driven by the increasing demand for fast text generation in online applications such as chatbots. These frameworks serve various purposes: some are exclusive for inference (e.g., VLLM [30], OpenLLM [3], LLama, Deepspeed MII [1]), while others are part of the entire pipeline, including training and fine-tuning (e.g., MegatronLM [10]). Some frameworks optimize specifically for model architecture (e.g., Lama CPP [8]) or hardware architecture (e.g., TensorRTLLM for NVIDIA GPUs [2]). The mentioned frameworks are partially used as backend for efficient LLM serving through APIs. The frameworks that have additional overhead to the inference itself or being a non-local deployable solution, server-based architectures such as LightLLM [7], Mosec [9], the OpenLLM Server solution [3] or LLM Foundry MosaicML platform for MPT models [6] are not covered within BALI. As of now, existing benchmarks for LLM inference, primarily fall into two categories: those focusing on specific modalities and those that are part of a new inference acceleration approach. Among the first category, there are ML Perf, emphasizing on inference system comparison [17], LLM Perf Ray for API benchmarking [18], a LLama.cpp benchmark developed entirely on LLama models [19] and LLM-Inference-Bench [31], focusing on different hardware platforms. Focusing on the measurement of energy costs of LLM, Samsi et al. [32] showed that a specific GPU power capping can be useful tool for saving energy while having only a small inference time increase. The second category includes approaches like Flashdecoding++ [11] optimizing flat GEMM and the softmax function. It covers a comparison with other frameworks such as Deepspeed or TensorRT-LLM on different Nvidia GPUs. Beyond that, inference acceleration techniques like speculative decoding [12], [15], Inference with reference [16], sparse fine-tuning [13] or intermediate layer decoding [14] include benchmark measurements. There are approaches to compare Inference frameworks. Mainly [31] covers a large variety of models, hardware architectures and acceleration methods, although a generalized benchmark, having defined measurement structures and metrics, is still missing. Table 1 shows an overview of LLM inference efficiency benchmarks and their respective features and available configurations in comparison to our work. Beyond that, multiple non-scientific articles are published, showing

**FIGURE 1.** BALI - Systems Pipeline dissecting the inference into three benchmark measurement stages, the setup(1), tokenization (2) and generation (3). The framework initialization, benchmark measurement and evaluation are performed repeatedly for a configurable number of iterations. The Evaluations are then averaged and saved.

**TABLE 1.** Comparison of LLM benchmarks and their respective measurement features and available configurations.

first promising benchmarks results for comparison. BentoML revealed [33] time to first token and token generation rates comparisons for specific inference frameworks including VLLM and LMDeploy [36]. Alternatively there performance tuning-guides for single frameworks on specific acceleration hardware like VLLM on AMD MI300X GPUs [35]. Due to variations in model size, architectural design, hardware configurations, and the absence of standardized evaluation metrics and benchmark specifications, no universal benchmarking framework currently exists to the best of our knowledge. Nonetheless, Hodak et al. [34] emphasize the growing necessity for representative benchmarking of large language models (LLMs), given the increasing scale and associated costs of these model deployments, not exclusively for inference.

### III. THE BALI APPROACH

BALI, the proposed Benchmark for Accelerated Language Model Inference is a customisable open-source approach to measure the inference speed of various LLM acceleration frameworks within a defined pipeline, dissecting the process of text generation into autonomous stages. The initiation of the system is triggered by the following main parameters: a supported LLM _m_ , a set of acceleration frameworks _F_ , a benchmark setting flag _generate_from_token t_ and a set of Prompts _P_ to be benchmarked. Given this configuration, a small amount of data is loaded, and then a user defined quantity of prompts is drawn from the data to apply the tests. To enable fine-grained and comparable evaluation, we divided the inference process into three distinct stages essential for LLM text generation. These stages, measured separately in BALI, are as follows:

- 1. **Setup Model** : this stage refers to loading the model or the inference pipeline of a framework, given the model, the datatype and the sequence length restriction, defined by the configured number of input and output tokens.

- 2. **Tokenize Data** : this stage is the tokenization of the data, returning a list of token ids, if _t_ = _true_ holds.

- 3. **Text Generation from Token/Prompts** : this stage is about calling the generation function of the model or its pipeline, given a list of token ids or strings depending on the flag _t_ .

Additionally, BALI is designed in a way that it allows two settings of benchmarking inference to provide a technical precise as well as an application- and data-driven benchmark. The first setting, the technical benchmark, with a defined fixed number of input tokens per prompt and output token to generate is represented through the _generate_from_token_ flag _t_ = _true_ . Each prompt is padded or truncated to the respective input length and the text generation is stopped after outputs. We shall note that, only the text generation stage is used to define the generation speed, for example tokens per second. The second setting is a prompt-to-answer performance benchmark, evaluating the inference including the tokenization step ( _t_ = _false_ ), without imposing any length restrictions on the prompts. In case the prompt tokenization is available internally through the framework, the prompt strings are directly fed into the inference pipeline of the respective framework. Alternatively, the tokenize function is called within the generate function.

Thereby, we aimed to create an application-driven benchmark, revealing the inference performance from given prompts rather than a fixed amount of tokens. This shall create a data-centric and end-to-end view on performance, showing the inference speed based on the specific prompts rather than a fixed amount of tokens. As an example, individual application prompts might differ tremendously in length such that the technical benchmark would not produce the needed insights. Additionally, it allows us to benchmark the systems internal implementation of the tokenization process. For both settings, the initialization and measurement processes are repeated in a configurable number of times, with optional warm-up iterations excluded from the evaluation. This ensures that warm-up effects and model download times do not influence the evaluation results. For each repetition, the time of each stage is saved, as well as the performance metrics: Tokens per second, Time per Token and Sequences per second. these metrics are derived during the time of the generation stage. Each framework is initialized alongside an external timer which records timestamps before and after each step of the BALI pipeline, independent of the benchmarked framework. This design ensures consistent measurement across all frameworks (see Figure 1). Finally, all individual repetition results are recorded, and a summary is provided, including the averages and standard deviations of the all results and stage times for each framework. In addition, when BALI is used on an HPC Cluster with Slurm as a workload manager, the Slurm environment variables can also be saved including the node the benchmark was executed on. In the event of unexpected behavior within the benchmark, it is possible to trace the issue back to the specific compute node used. In Figure 1, the full benchmarking pipeline is visualized. A complete list of parameters to configure the inference setup within BALI can be found in Table 4.

### _A. INFERENCE VELOCITY METRICS_

We assess the inference speed of a specified configuration during the generation phase of BALI, focusing exclusively on measuring the acceleration in the pre-fill and decode stage. For persistent applications, where an LLM is loaded once, the significance of the setup time is relatively low. Consequently, we ensure that factors such as slow model loading do not adversely affect inference speed.

By separating these measurements, one can independently evaluate the model setup, tokenization, and text generation based on their specific inference requirements. This approach enables a more detailed analysis compared to an end-to-end measurement, providing insights into potential bottlenecks. Defining the metrics, the variable **i** is used to indicate the input length/amount of input token; the variable **o** refers to the output length/amount of output token. With variable **b** , we denote the batch size, and with variable **P** we show the set of prompts, and **t(generation)** is used to refer to the time of generation. Note that for the data-centric benchmark setting with _t_ = _false_ , the input length _i_ is disregarded.

Aside from this, the calculation remains unchanged.

_Tokens Per Second (toks/sec):_ Widely utilized for measuring generation speed, we define it as the number of tokens that can be generated per second. It does only assess the amount of output token _o_ and is therefore a generation velocity rather than a token throughput metric. The LLM pre-fill phase efficiency is indirectly covered here, as it possible to benchmark rather short outputs as well as the Time to first token. For increasing output token lengths, the impact of the pre-fill phase (or input token length) on the token per second metric diminishes, as it’s time share on the generation speed decreases.

$$\text{tokens}(i, o, b) = \frac{|P| \cdot o}{t(\text{generation}(i, o, b))} \tag{1}$$

_Time Per Token:_ Time per Token is more fine-granular than Tokens per second, employed to compute absolute latency per prompt.

$$t_{\text{token}} = \frac{t(\text{generation}(i, o, b))}{|P| \cdot o} \tag{2}$$

_Sequences Per Second:_ Also referred to as Requests per second, this metric is valuable for Large Language Model (LLM) server-based architectures, assessing inference speed based on prompt rather than token granularity.

$$\text{seqs}(i, o, b) = \frac{|P|}{t(\text{generation}(i, o, b))} \tag{3}$$

_Time-to-First-Token:_ Generating the first token has the highest compute resource requirements and GPU utilization, while the decode phase suffers from the opposite problem. The compute density of the pre-fill phase increases quadratically with the number of tokens. Therefore, we evaluate the influence of the input length on the Time to First Token (TTFT) which is defined as following:

$$t_{\text{ttft}}(i, b) = t(\text{generation}(i, o = 1, b)) \tag{4}$$

### B. BALI CONFIGURATION PARAMETERS

BALI comes with a large variety of parameters to configure the benchmark application specific. Table 3 lists them together with a detailed description.

**TABLE 2.** Models evaluated within BALI, their number of parameters, license and framework availability.

**TABLE 3.** BALI - available benchmark parameters with description and datatype.

consistent model size and data types. In addition, we excluded server-based Inference frameworks to avoid benchmarking the probable overhead with them. Therefore, BALI integrates solely non-persistent and local LLM Inference pipelines.

**Huggingface transformers** library offers an interface for LLM inference [5] and is used as our baseline. Most frameworks use the option to load the models via the transformers library. In addition, it is the chosen framework for BALI’s tokenization pipeline. We installed the Huggingface accelerate Library on top to enable automatic multi-gpu model sharding.

**VLLM (Asnychronous)** [30] is a framework exclusive for LLM inference. Due to its necessity for LLM API’s in e.g. Chatbots. BALI facilitates the asynchronous (async.) in addition to the synchronous (sync.) engine. By configuring the max-num-seqs parameter in the VLLM async. engine, we manually batched the requests to the specified batch size. For Model sharding, we used tensor parallelism.

**OpenLLM** is a framework for self-hosting of open source LLMs [3]. In our experiments, we utilized its Python SDK<sup>2</sup> to ensure the non-persistent inference setup. As a backend, the VLLM asynchronous engine is used. For Model sharding we used tensor parallelism. Since OpenLLM does not natively foward the vllm _num_ seq_ parameter to the LLM Engine controlling the batch size. We patched the parameter into BALI.

**Deepspeed MII** is a dedicated LLM inference open-source library with a focus on high throughput and low latency [1]. For BALI, we used their non-persistent pipeline. For Model sharding we used tensor parallelism.

**LLMLingua** provides small language models for prompt compression [4]. For BALI, we have used _NousResearch/ Llama-2-7b-hf_ as the additional prompt compressor. Here we evaluated with HF transformers library, the input length is never restricted, due to its inherent acceleration method of reducing the prompt length.

### IV. EXPERIMENTAL SETUP

In its current version, BALI includes six state-of-the-art acceleration frameworks that employ a large variety of acceleration techniques or cumulative acceleration features. These frameworks are evaluated alongside nine different LLMs from six distinct model families.

### A. FRAMEWORKS

The integrated frameworks along with their custom configurations are described here. Quantization (model compression for acceleration) is omitted for all frameworks to maintain

### B. PROMPTS, MODELS, AND CONFIGURATION

BALI allows the user to read their own prompts and to sample from them. For our experiments, we chose the Awesome ChatGPT prompts,<sup>3</sup> containing 154 prompts, from which 128 prompts were randomly selected for most of our experiments. A range of different LLM architectures

> 2https://github.com/bentoml/OpenLLM/tree/v0.4.44?tab=readme-ovfile#-python-sdk

> 3https://github.com/f/awesome-chatgpt-prompts

**TABLE 4.** Configurations tested with the BALI framework and settings evaluated for LLM inference optimization.

have been considered to reveal their differences in inference velocity. Table 2 provides an overview on the models, the explored sizes, and their availability. It is noteworthy that we have mainly evaluated models of parameter size 1-7B which fit into a single Nvidia A100 GPU, since small models are more applicable for a wide range of researchers and practitioners. Additionally, the frameworks do not share a common parallelization to use. For our experiments, we used a fixed configuration, shown in Table 4. In addition, we investigated the OPT-30B model, sharded onto two and four Nividia A100 GPUs respectively, to cover the need for models with larger language capabilities as well as revealing the impact of unavoidable model sharding due to its size.

### C. BENCHMARKING TAKEAWAYS

During the setup of our experiments, several challenges emerged in the implementation process. In the following, we outline the identified issues and key takeaways (T) from both the implementation and evaluation stages:

- T 1. Multi-GPU: Parallelization centralization making BALI available on multi GPUs remains a challenge yet to tackle. Not all frameworks use the same backends to initialize multiple processes (e.g. PyTorch or Ray), therefore there is not centralized multi-gpu run for all frameworks available in BALI yet. Additionally, we saw multiple issues, leading to hanging code, initializing the distributed run via PyTorch.

- T 2. Persistent Configuration per Framework: Configuring frameworks in a comparable way is hardly ensureable due to different naming and implementations of similar parameters. We did our best to ensure a comparable setup. Since BALI is open-source, the community can discuss and adapt the configuration, further improving comparability.

- T 3. Framework Repetition: Re-running a framework leads partially to out of memory issues or hanging. We tried to clean GPU cache via torch.cuda.empty_cache to avoid these issues.

- T 4. Model memory Usage: Depending on the framework configurations, out-of-memory errors (OOM) happen using a single model. Despite the GPU usage parameters induced ones, not all OOM errors had trivial reasons. A tracing or profiling of the respective runs could reveal further insights and is planned as a future integration into BALI.

- T 5. Quantization: Quantizing models is an acceleration technique, nowadays widely used to save GPU memory and be therefore able to fit larger models onto a single GPU. However, since it changes the datatype, we needed to carefully ensure that no quantized models were used. A dedicated quantization benchmark is planned as future work.

- T 6. Failing Engines: Certain experiments had to be repeated or left with missing values due to a malfunctioning inference engine. For some of these failures, we were unable to determine a cause or obtain a result despite multiple repetitions (see missing values in Figure 4b). When benchmarking inference frameworks, additional repetitions might be needed to ensure a reasonable amount of results.

## V. EVALUATION AND RESULTS

This section evaluates the framework with the fastest inference and explores the trade-offs between throughput optimization and sequential performance. Here, our experiments address the following aspects of LLM inference efficiency: General Decoding efficiency(see V-A,V-C), Decoding efficiency for model size scaling V-B, Throughput/Batching efficiency (V-D), pre-fill-phase or input processing efficiency (V-E), model setup efficiency V-F as well as sharding efficiency (V-G). The majority of the experiments are conducted in a sequential inference setting, using a batch size of one. This approach provides insights into inference velocity for scenarios where batching is not feasible, as well as an overview of each framework’s latency optimization on a single GPU and in a sharded environment. Subsequently, we evaluated the frameworks based on the identified efficiency aspects, offering a comprehensive guide to help researchers and practitioners optimize LLMs for their applications.

### A. IMPACT OF SEQUENCE LENGTH

To determine which framework generates tokens most rapidly in a sequential setting, we utilized the ‘generate_from_token’ setting (see Section III), examining the impact of specific sequence lengths on inference speed, with a batch size of one. While most frameworks allow defining a maximum number of tokens to be generated, we configured each framework to produce a fixed, yet adjustable, number of output tokens to enable a precise, length-restricted benchmark. For Mistral 7B, the generation speed varies with the output length (see Figure 2), showing the decreasing impact of the LLM pre-fill phase on the generation speed with increased output length for all frameworks. VLLM was the fastest framework benchmarked across all tested models, outperforming others by up to 54 tokens per second for short outputs (1–4 tokens). However, this advantage decreases for longer outputs (>64 tokens), narrowing to 8 tokens per second compared to DeepSpeed and OpenLLM, and to 41 tokens per second compared to LLMLingua and the Transformers library. We conclude that VLLM has the most optimized pre-fill phase among the benchmarked frameworks. Additionally, VLLM’s asynchronous engine exhibits a consistent overhead compared to its synchronous engine, resulting in a generation speed up to 5 tokens per second slower. When generating 128–256 output tokens, we observe a peak in generation speed (in tokens per second) for OpenLLM, VLLM, and partially for VLLM’s asynchronous engine. We suspect that the increase in tokens per second with longer outputs is due to the decreasing influence of the pre-fill phase. However, for outputs of 512 tokens, a drop in generation speed occurs and requires further investigation. This effect is observed across all frameworks and models, particularly for 1.3B models, where the speed drops by up to 15 tokens per second

**TABLE 5.** Decoding efficiency (generation speed) in token per second (T/s) for a fixed 16 input and 128 output Token setting for all models and inference engines available in BALI, using a batch size of one and a single Nvidia A100 GPU if not stated otherwise.

We conclude that sequential text generation can be optimized by restricting the amount of generated tokens to a maximum smaller than the models upper limited context size. For an exemplary configuration of 16 input and 128 output tokens, we compare the generation speed for all models and frameworks (Table 5). For a major number of the models and frameworks, we observe a small standard deviation, ensuring that our results remain stable for over 10 reruns. We categorized the models based on their parameter sizes to compare generation speed among models of roughly similar sizes. Despite having similar sizes, LLaMA2 7B showed consistently faster performance than the Gemma 7B, across all frameworks. This shows that the model architecture and implementation choices can impact the inference speed up to roughly 20 toks/sec.

For larger models, such as OPT30B, sharding over multiple GPUs becomes necessary and communication between GPUs a factor for inference speed. For the Transformers library and LLMLingua, we observe less efficient memory usage compared to VLLM, OpenLLM, and DeepSpeed MII, leading to out-of-memory errors when the OPT 30B model is sharded across two GPUs. Increasing the number of GPUs to 4 allows to run the model under the Transformers library with less than 10 Tokens per second, depicting the slowest inference by around 20 toks/s. For VLLM and Deepspeed MII we see a speedup of ∼1.4 each when scaling to 4 GPUs using Tensor parallelism, while the VLLM asyncronous engine and OpenLLM do not benefit from GPU scaling or even suffer.

### B. IMPACT OF MODEL SIZE SCALING

It is well-known in the community that increasing model sizes result in slower inference due to the higher computational requirements. In addition to the sequence length scaling discussed earlier, we also examined the impact of model size on generation speed as it relates to sequence length. For OPT 1.3B, 2.7B and 6.7B, the results are shown for VLLM in Figure 3. Scaling from 1.3 to 2.7B parameters, we observed approximately 60% of the toks/sec while doubling the amount of parameters. Increasing the model size by 2.5x to 6.7B reduces the generation speed to approximately 50% of the tokens per second. The correlation between input and output length remains constant, with peak inference speed observed around 128 output tokens.

Moreover, scaling up the model size revealed inconsistencies in generation speed and offsets between frameworks, highlighting variations in their performance. Our experiments show that for smaller models, such as OPT 1.3B, OPT 2.7B, and Phi 1.5, OpenLLM outperforms VLLM asynchronous when generating outputs longer than 8 tokens in a sequential request context. For all the models with more than 3 Billion parameters, OpenLLM remains a latency overhead or is on par with the asynchronous engine speed. There is insufficient evidence to support the claim that a framework fastest for one model will also excel with others. Figure 4 shows the generation speed of OPT 1.3B and OPT 6.7B for VLLM async. and OpenLLM. Although using the same inference engine, OpenLLM can reduce the latency for small models, it also creates an overhead when used with 6B models or larger. For 256 output tokens from OPT 1.3B, OpenLLM is up to 88 tok/s faster then VLLM asynchronous. For OPT 6.7B, both frameworks are on par for longer outputs. We emphasize on partially missing values in the heatmap 4b, meaning that the underlying engine fails repetitively for long sequence lengths of _>_ 128 output and 512 input token. We observed this issue model-dependent with VLLM async.

**FIGURE 2.** Sequential inference speed (generation speed) of BALI in Token per second on input/output lengths of 1-512 for Mistral 7B over all frameworks. Using a single Nvidia A100 GPU and a batch size of one.

### C. IMPACTS OF VARIABLE INPUT LENGTH

Benchmarking text generation from Strings instead of Token IDs shows an end-to-end performance including the frameworks internal tokenization process. In addition, it allows for a data-centric benchmark using prompts of different lengths. Therefore, BALI allows to feed the prompts to the frameworks rather than token ids by setting the _generate_from_token_ flag _t_ = _false_ within the configuration. The setup and model loading times are measured separately. Figure 5 illustrates the performance of the frameworks across varied input lengths with a fixed batch size of one. VLLM and its asynchronous variant (VLLM async.) consistently outperform others, likely due to efficient memory management techniques (e.g., PagedAttention) and continuous batching, which optimize memory utilization and reduce latency.

DeepSpeed demonstrates a comparable performance to VLLM and its asynchronous variant for shorter output lengths. However, it also exhibits a noticeable performance decline as output length increases. This is likely caused by the Dynamic SplitFuse technique, which effectively breaks down prompts into smaller chunks for improved efficiency, with a trade-off of reduced performance and higher memory allocation for longer outputs. OpenLLM benefits primarily from long generated sequences but can achieve performance comparable to VLLM (async.) or DeepSpeed on Mistral 7B. Transformers and LLMLingua have similar toks/sec regardless of the output length, showing no advantage of the prompt compression on the chosen data. To note, all the frameworks plateaus at around 128 output length.

### D. THROUGHPUT SCALING

Batching is a widely used inference optimization for throughput. However, not all applications benefit from high batch sizes. We evaluated batch sizes in the range of 1-512 on one Nvidia A100 GPU, with a fixed input and output length of 128 tokens. This was done in order to see how the inference speed (toks/sec) scales with increasing batch sizes, for all frameworks in BALI or until Out of Memory Error<sup>˜</sup> (See Table 4). For the asynchronous engines, we set the maximum number of sequences processed in one iteration to 1. This acts as the batch size parameter and ensures that the asynchronous engine does not batch the sequences automatically when all sequences are sent consecutively to the engine. The batch size scaling results are shown in Figure 7 for OPT 1-7b, LLama2 7B, Phi 1.5B and Mistral 7B, as these models were supported by all frameworks. As can be seen, VLLM scales the best due to its continuous batching ability. The asynchronous engine of VLLM maintains scalability. However, it introduces an overhead of approximately 1,000 tokens per second to the processing throughput. The Transformers library uses static batching compared to VLLM which results in approximately six times lower throughput in tokens per second. This library also has an inefficient memory usage due to its ability to handle batch sizes up to 128 until out of memory was reached. Despite the fact that OpenLLM uses VLLM async as its backend, it generally does not profit from its batching technique for all tested models, resulting in a maximum of 2300 toks/sec for the smallest models OPT 1.3B and Phi 1.5B. We also observed differences in batching performance for different models of the same size. For VLLM, OPT 6.7B, LLAMA 7B and Mistral 7B scale equally up to a batch size of 128. For larger batch sizes LLAMAs and OPTs inference speed decreases while Mistral 7B continues to improve. Across all frameworks, inference speed either converges or declines as the batch size increases. A peak performance therefor occurs at a batch size between 128 and 256. In cases of convergence, we suspect that the compute-bound is reached. The decrease in inference speed is currently unexplained, but planned for future work to identify the causes.

**FIGURE 3.** OPT Model Size scaling on a Single A100 GPU for the VLLM Framework.

### E. TIME TO FIRST TOKEN LATENCY

Quantifying the role of the pre-fill phase in text generation plays a valuable role in the overall performance. Given the generation time in BALI, we produce exactly one token for each prompt, and calculate the average TTFT over all prompts. The results for MPT 7B are shown in Figure 6. The Transformers library exhibits a significant increase in TTFT as input length grows, whereas most other frameworks remain nearly constant for input lengths up to 512 tokens. This inefficiency is code related, such that the GPU becomes saturated with shorter prompts. For tasks involving longer prompts, such as summarization, this results in significantly slower text generation. Since LLMLingua shortens the prompts to a fixed rate, the TTFT stays constant in this setting. Although the asynchronous engine of VLLM is optimized for latency, we do not observe an improvement in TTFT latency compared to VLLM’s synchronous engine. We hypothesize that the latency optimization is influenced by model setup times (Table 6 and Section V-F) as well as the asynchronous execution process itself. A similar observation applies to OpenLLM when using VLLM’s asynchronous engine as the backend, indicating an additional overhead compared to the standalone asynchronous engine. Deepspeed, VLLM and VLLM async. have similar TTFTs, that remain constant up to 256 input tokens and start increasing from 512 input tokens. As shown in Figure 2 and Figure 5, the fast pre-fill phase explains the high generation speed for small output-lengths. In summary, the constant efficient pre-fill phase of Deepspeed and both sync and async VLLM not only results in fast generation for short output lengths, but also makes them suitable for larger prompts. This is due to their consistently low TTFT up to 512 Tokens compared to Transformers or OpenLLM. For Sequences larger then 1024 tokens, the TTFT starts to increase exponentially for VLLM (async), OpenLLM and DeepSpeed MII. This reveals a research gap for further improvements of the LLMs pre-fill phase for long input sequences.

### _F. MODEL SETUP TIME_

### _E. TIME TO FIRST TOKEN LATENCY_

Quantifying the role of the pre-fill phase in text generation plays a valuable role in the overall performance.

Model setup time can increase latency, especially when running LLM requests synchronously and the model needs to be reloaded for each run. VLLM and OpenLLM provide their own model checkpoints to load. Transformers, Deepspeed-MII and LLMLingua use the Huggingface Hub Checkpoints. The model setup times are displayed in Table 6, sorted by the model size. For all Frameworks we see a stable setup times, leading to small deviations for small models on a single GPU. The BentoML checkpoints from OpenLLM can be loaded the fastest, independent from the model size and architecture, due to its focus on latency optimization. Setting up the model for OpenLLM takes less than 0.1s in all cases. However, based on the observations made throughout the evaluation, asynchronous serving frameworks offer no noticeable advantage in this scenario, as the model is loaded only once. In addition to model size and framework, the architecture of the underlying model has also an impact on the setup time. Gemma 2B is initialized faster than OPT 2.7B within all frameworks, except for VLLM async. The latency difference between both models is 19.42s for LLMLingua and 3.13s for VLLM. The Gemma 2B setup in VLLM async is slower compared to OPT 2.7B. The relatively high standard deviation further increases this difference. For Llama2 7B versus Gemma 7B, we see the opposite effect where the Gemma model is loaded ∼30% slower for the supporting frameworks. For the compression framework LLMLingua, we experienced an overhead due to the compression model that needs to be loaded alongside the actual LLM. When loading larger models into multiple GPUs, the sharding creates a latency overhead in model loading next to the sheer model size. For VLLM, the model setup time of OPT30B increases by 12.5%, while for its asynchronous engine, it increases by 34.7%. In addition, it’s leading to more unstable model loading times using the VLLM framework, regarding the 95% confidence intervals. Within Transformers, model loading showed significant fluctuations having a standard deviation of approximately 60 seconds for OPT 30B on four Nvidia A100 GPUs.

**FIGURE 4.** Comparison of VLLM Async. (right) and OpenLLM (left) using the VLLM asynchronous engine as back-end for model size scaling of OPT 1.3B and 6.7B. Configurations similar to Fig. 3. Showing the impact of model size scaling for two inference engines, where the framework decision can be model size dependent, as we see faster sequential inference with OpenLLM for small models to 3 billion parameters and output lengths longer then 8 token.

**TABLE 6.** Model setup times in seconds for all models and frameworks with 95% confidence intervals (CI). Missing values represent non supported models for the respective frameworks. Using a Single A100 GPU, otherwise the GPU amount is mentioned in brackets. Models, not fitting on the respective accelerator are marked with M (Out of Memory).

**TABLE 7.** Framework rating based on efficiency aspects. Ranking based on evaluations, see Section V, measured using BALI with mainly sequential inference settings. The scales goes from – (Worse, not recommended) over 0 (medium) up to **++** (Very efficient, recommended).

**FIGURE 5.** End to End Inference performance aka generate from prompts for Mistral 7B.

**FIGURE 6.** Time to first Token (TTFT) latency on Meta Llama2 7B model for 1-2048 input token per framework on logscale. Using the sequential inference setup with a batch size of one and a single GPU.

### _G. PARALLELISATION OVER MULTIPLE GPUs_

As the LLM parameter size increases to more then 10 billion parameters, models do mostly not fit into the memory of a single GPU. Thus, model parallelization is needed to deploy those models for inference. Parallelization requires communication over multiple GPUs, which can introduce potential bottlenecks, particularly in sequential inference scenarios. Here, we evaluated the scalability over multiple GPUs, while sharding the model via tensor-parallelism<sup>˜</sup> (TP). The degree of TP corresponds directly to the number of GPUs utilized. We solely evaluated VLLM (Async.), OpenLLM and DeepSpeedMII, as the Transformers library did not support tensor-parallelism natively. Furthermore, we investigate the impact on LLM scalability for large inputs of 1024 tokens as well as for large outputs of the same size to emphasize on the frameworks decoding and pre-fill phase efficiency in a sharded setup.

Figure 8 shows the scaling behaviour of Llama2-7B on 1-4 Nvidia A100 GPUs, using a batch size of 1 for the pre-fill (top), and the decode (bottom) intense inference setting. While OpenLLM and DeepspeedMII demonstrating a constant generation speed for large input lengths, the asynchronous engine of VLLM degrades in speed on multiple GPUs. Only the synchronous engine of VLLM reaches a small speedup of 1.3 for TP = 2 and 1.5 for TP = 4 compared to the single GPU inference. For an output length of 1024 tokens, the model scaling is similar, although OpenLLM demonstrates a neglectable better speedup of 1.2 (TP = 2), compared to the pre-fill-heavy setup with a respective speedup of 1.1 for TP = 2. This aligns with the results presented in Section V-A, highlighting that OpenLLM exhibits inefficiencies during the inference pre-fill phase, irrespective of whether the LLM is sharded. It can be concluded that sharding smaller models, which also fit onto a single GPU, does not provide significant benefits in a sequential inference setup for the tested frameworks.

**FIGURE 7.** Batch Size Scaling for frameworks Transformers, VLLM (async.), DeepSpeed MII, LLMLingua and OpenLLM on a Single Nvidia A100 GPU for models up to 7 billion parameters.

**FIGURE 8.** Average Generation Speed in Tokens per Second of Tensor-parallelization (TP) for Llama2-7B for long inputs of 1024 token (top) and large amount of 1024 generated output token (bottom) and a sequential inference setting (batch size of 1). The TP degree is identical to the number of Nvidia A100 GPUs used.

## VI. CONCLUSION AND FUTURE WORK

With BALI, we introduced a structured benchmarking approach for LLM inference frameworks and techniques. BALI–s modular architecture, fine-grained pipeline, and flexible configuration options offer a versatile and extensible solution for benchmarking LLM inference. This approach enables detailed and adaptable evaluations of various models and frameworks, meeting the evolving needs of researchers and industry practitioners in developing efficient and effective LLM inference solutions. Additionally, we demonstrated that inference efficiency can be assessed across multiple dimensions, highlighting that selecting a framework is both complex and highly application-dependent. Using BALI, we primarily evaluated inference in a sequential setting, uncovering weaknesses in all frameworks related to model loading, sharding, and the efficiency of the pre-fill phase. Our experiments shows that most frameworks and backends in the design of BALI are throughput-oriented, aiming to maximize the number of processed requests. We observed that while OpenLLM is optimized for latency, its advantage is often diminished by the overhead it introduces compared to using backends directly, such as the VLLM asynchronous engine or the synchronous engine. Asynchronous engines offer convenience but frequently at the cost of reduced inference speed, particularly depending on the model size and family. Notably, OpenLLM demonstrates faster performance for longer output sequences with models such as Phi 1.5B and OPT up to 3B parameters. Sharding LLMs with Tensor-parralelism did not yield sufficient speedups across all frameworks with our setup. We ranked the evaluated frameworks based on their efficiency aspects, as shown in Table 7. This ranking emphasizes the importance of a more detailed efficiency evaluation when benchmarking LLM inference. It also serves as a guide for researchers to choose the most appropriate framework according to their application requirements.

_Future Work an Limitations:_ will focus on expanding BALI’s capabilities to include support for larger models and more diverse hardware setups, such as multi-GPU and TPU configurations, enhancing its relevance for cutting-edge model deployments. Additionally, integrating advanced acceleration techniques, such as model quantization, and exploring new parallelization methods will provide a more comprehensive perspective on potential performance improvements. Some inference configurations can also influence the models response quality, such as a restricted input or output length. As future work, we plan to incorporate downstream task performance evaluations to explore the relationship between text generation quality and efficiency. One limitation of our current work is that we primarily used standard configurations for all frameworks during evaluations. We recognize that inference speed can be improved by tuning framework-specific generation parameters. Although BALI is capable of evaluating these parameters, a detailed exploration of their impact on generation speed remains an area for future research.

While BALI has shown promising results, it also offers opportunities for improvement. Currently limited to small to medium models (up to 30B parameters) using a single Nvidia A100 GPU, expanding BALI to larger models and multi-GPU or TPU setups will enhance its scalability and applicability to cutting-edge deployments. Additionally, BALI currently excludes certain acceleration techniques, such as model quantization and advanced parallelization, for consistency. Future iterations is planned to incorporate these for a broader performance perspective. Expanding prompts and configurations would enhance its utility as a comprehensive benchmark for LLM inference.

## REFERENCES

[1] C. Holmes, M. Tanaka, M. Wyatt, A. Ahmad Awan, J. Rasley, S. Rajbhandari, R. Yazdani Aminabadi, H. Qin, A. Bakhtiari, L. Kurilenko, and Y. He, ‘‘DeepSpeed-FastGen: High-throughput text generation for LLMs via MII and DeepSpeed-inference,’’ 2024, arXiv:2401.08671.

[2] J. Clayton. Striking Performance: Large Language Models Up to 4X Faster on RTX With TensorRT-LLM for Windows. Accessed: Jun. 14, 2024. [Online]. Available: https://blogs.nvidia.com/blog/tensorrt-llm-windows-stable-diffusion-rtx/

[3] A. Pham, C. Yang, S. Sheng, S. Zhao, S. Lee, B. Jiang, F. Dong, X. Guan, and F. Ming. (Jun. 2023). OpenLLM: Operating LLMs in Production. [Online]. Available: https://github.com/bentoml/OpenLLM

[4] Z. Pan, Q. Wu, H. Jiang, M. Xia, X. Luo, J. Zhang, Q. Lin, V. Ruhle, Y. Yang, C.-Y. Lin, H. Vicky Zhao, L. Qiu, and D. Zhang, ‘‘LLMLingua-2: Data distillation for efficient and faithful task-agnostic prompt compression,’’ 2024, arXiv:2403.12968.

[5] T. Wolf et al., ‘‘HuggingFace’s transformers: State-of-the-art natural language processing,’’ 2019, arXiv:1910.03771.

[6] D. MosaicML. LLM Foundry-pretrain, Finetune, Evaluate and Deploy LLMs. Accessed: Jun. 13, 2024. [Online]. Available: https://github.com/mosaicml/llm-foundry

[7] GitHub. ModelTC LightLLM—A Light and Fast Inference Service for LLM. Accessed: Jun. 13, 2024. [Online]. Available: https://github.com/ModelTC/lightllm

[8] G. Gerganov. Llama. Accessed: Jun. 13, 2024. [Online]. Available: https://github.com/ggerganov/llama.cpp?tab=readme-ov-file

[9] K. Yang, Z. Liu, and P. Cheng. (Sep. 2021). MOSEC: Model Serving Made Efficient in the Cloud. [Online]. Available: https://github.com/mosecorg/mosec

[10] M. Shoeybi, M. Patwary, R. Puri, P. LeGresley, J. Casper, and B. Catanzaro, ‘‘Megatron-LM: Training multi-billion parameter language models using model parallelism,’’ 2019, arXiv:1909.08053.

[11] K. Hong, G. Dai, J. Xu, Q. Mao, X. Li, J. Liu, K. Chen, Y. Dong, and Y. Wang, ‘‘FlashDecoding++: Faster large language model inference on GPUs,’’ 2023, arXiv:2311.01282.

[12] X. Miao, G. Oliaro, Z. Zhang, X. Cheng, Z. Wang, Z. Zhang, R. Ying Yee Wong, A. Zhu, L. Yang, X. Shi, C. Shi, Z. Chen, D. Arfeen, R. Abhyankar, and Z. Jia, ‘‘SpecInfer: Accelerating generative large language model serving with tree-based speculative inference and verification,’’ 2023, arXiv:2305.09781.

[13] E. Kurtic, D. Kuznedelev, E. Frantar, M. Goin, and D. Alistarh, ‘‘Sparse fine-tuning for inference acceleration of large language models,’’ 2023, arXiv:2310.06927.

[14] N. Varshney, A. Chatterjee, M. Parmar, and C. Baral, ‘‘Accelerating LLaMA inference by enabling intermediate layer decoding via instruction tuning with LITE,’’ 2023, arXiv:2310.18581.

[15] B. Spector and C. Re, ‘‘Accelerating LLM inference with staged speculative decoding,’’ 2023, arXiv:2308.04623.

[16] N. Yang, T. Ge, L. Wang, B. Jiao, D. Jiang, L. Yang, R. Majumder, and F. Wei, ‘‘Inference with reference: Lossless acceleration of large language models,’’ 2023, arXiv:2304.04487.

[17] V. J. Reddi et al., ‘‘MLPerf inference benchmark,’’ 2019, arXiv:1911.02549.

[18] Ray LLMPerf—A Tool for Evaulation the Performance of LLM APIs. Accessed: Jun. 13, 2024. [Online]. Available: https://github.com/rayproject/llmperf?tab=readme-ov-file

[19] X. Dai. GPU-Benchmarks-on-LLM-Inference. Accessed: May 5, 2025. [Online]. Available: https://github.com/XiongjieDai/GPU-Benchmarks-on-LLM-Inference

[20] S. Yao, J. Zhao, D. Yu, N. Du, I. Shafran, K. Narasimhan, and Y. Cao, ‘‘ReAct: Synergizing reasoning and acting in language models,’’ 2022, arXiv:2210.03629.

[21] Q. Wu, G. Bansal, J. Zhang, Y. Wu, B. Li, E. Zhu, L. Jiang, X. Zhang, S. Zhang, J. Liu, A. H. Awadallah, R. W. White, D. Burger, and C. Wang, ‘‘AutoGen: Enabling next-gen LLM applications via multi-agent conversation,’’ 2023, arXiv:2308.08155.

[22] J. Lehmann, D. Bhandiwad, P. Gattogi, and S. Vahdati, ‘‘Beyond boundaries: A human-like approach for question answering over structured and unstructured information sources,’’ Trans. Assoc. Comput. Linguistics, vol. 12, pp. 786–802, Jun. 2024.

[23] G. Team et al., ‘‘Gemma: Open models based on Gemini research and technology,’’ 2024, arXiv:2403.08295.

[24] M. Team Others. (2023). Introducing MPT-7B: A New Standard for Open-Source, Commercially Usable LLMs. [Online]. Available: Www. Mosaicml.Com/blog/mpt-7b

[25] S. Zhang, S. Roller, N. Goyal, M. Artetxe, M. Chen, S. Chen, C. Dewan, M. Diab, X. Li, X. Victoria Lin, T. Mihaylov, M. Ott, S. Shleifer, K. Shuster, D. Simig, P. Singh Koura, A. Sridhar, T. Wang, and L. Zettlemoyer, ‘‘OPT: Open pre-trained transformer language models,’’ 2022, arXiv:2205.01068.

[26] H. Touvron et al., ‘‘Llama 2: Open foundation and fine-tuned chat models,’’ 2023, arXiv:2307.09288.

[27] H. Touvron, T. Lavril, G. Izacard, X. Martinet, M.-A. Lachaux, T. Lacroix, B. Rozière, N. Goyal, E. Hambro, F. Azhar, A. Rodriguez, A. Joulin, E. Grave, and G. Lample, ‘‘LLaMA: Open and efficient foundation language models,’’ 2023, arXiv:2302.13971.

[28] A. Q. Jiang, A. Sablayrolles, A. Mensch, C. Bamford, D. S. Chaplot, D. de las Casas, F. Bressand, G. Lengyel, G. Lample, L. Saulnier, L. R. Lavaud, M.-A. Lachaux, P. Stock, T. Le Scao, T. Lavril, T. Wang, T. Lacroix, and W. El Sayed, ‘‘Mistral 7B,’’ 2023, arXiv:2310.06825.

[29] Y. Li, S. Bubeck, R. Eldan, A. Del Giorno, S. Gunasekar, and Y. Tat Lee, ‘‘Textbooks are all you need II: Phi-1.5 technical report,’’ 2023, arXiv:2309.05463.

[30] W. Kwon, Z. Li, S. Zhuang, Y. Sheng, L. Zheng, C. H. Yu, J. Gonzalez, H. Zhang, and I. Stoica, ‘‘Efficient memory management for large language model serving with PagedAttention,’’ in Proc. 29th Symp. Operating Syst. Princ., Oct. 2023, pp. 611–626.

[31] K. Teja Chitty-Venkata, S. Raskar, B. Kale, F. Ferdaus, A. Tanikanti, K. Raffenetti, V. Taylor, M. Emani, and V. Vishwanath, ‘‘LLM-Inference-bench: Inference benchmarking of large language models on AI accelerators,’’ 2024, arXiv:2411.00136.

[32] S. Samsi, D. Zhao, J. McDonald, B. Li, A. Michaleas, M. Jones, W. Bergeron, J. Kepner, D. Tiwari, and V. Gadepally, ‘‘From words to watts: Benchmarking the energy costs of large language model inference,’’ 2023, arXiv:2310.03003.

[33] R. Zhou, L. Zhao, B. Jiang, and S. Sheng. (2024). Benchmarking LLM Inference Backends: VLLM, LMDeploy, MLC-LLM, TensorRT-LLM, and TGI. [Online]. Available: https://www.bentoml.com/blog/benchmarking-llm-inference-backends

[34] M. Hodak, D. Ellison, C. Van Buren, X. Jiang, and A. Dholakia. (Sep. 2024). Benchmarking Large Language Models: Opportunities and Challenges. [Online]. Available: https: link.springer.comchapter/10.1007/978-3-031-68031-16

[35] Embedded LLM Hot Aisle Inc. (Oct. 2024). Serving LLMs on AMD MI300X: Best Practices. [Online]. Available: https://blog.vllm.ai/2024/10/23/vllm-serving-amd.html

[36] L. Contributors. (2023). LMDeploy: A Toolkit for Compressing, Deploying, and Serving LLM. [Online]. Available: https://github.com/InternLM/lmdeploy

LENA JURKSCHAT received the M.Sc. degree in computer science from the Technical University of Dresden (TU-Dresden), in 2022, where she is currently pursuing the Ph.D. degree with the Center for Interdisciplinary Digital Sciences (CIDS), Department Center for Information Services and HPC (ZIH). She is a Research Associate with CIDS, Department Center for Information Services and HPC (ZIH), TU-Dresden. Her current research interests include LLM performance analysis, LLM parallelization and acceleration techniques, and high performance computing.

PREETAM GATTOGI received the M.Sc. degree in computer science from the Technical University of Dresden, where he is currently pursuing the Ph.D. degree with the Nature-Inspired Machine Intelligence Research Group, Center for Scalable Data Analytics and Artificial Intelligence (ScaDS.AI). He is a Research Associate with the Nature-Inspired Machine Intelligence Research Group, ScaDS.AI, Technical University of Dresden. His current research interests include reasoning with language models and knowledge graphs.

SAHAR VAHDATI received the M.Sc. and Ph.D. degrees in computer science from the University of Bonn. She has been a Senior Researcher and a Postdoctoral Researcher with Oxford University, U.K. She is currently an AI Scientist and a Professor with Leibniz University Hannover. She is leading a Cross-Organization Research Group, ScaDS.AI Competence Center, TU Dresden, one of the six excellence clusters in Germany. Previously, she was with the Institute of Applied Informatics (InfAI), University of Leipzig named Nature-Inspired Machine Intelligence. Her research interests include using representation learning, foundation models, and AI for science.

JENS LEHMANN received the dual master’s degree in computer science from the Technical University of Dresden and the University of Bristol, and the Ph.D. degree (summa cum laude) from the University of Leipzig. He is currently a Principal Scientist with Amazon and a Honorary Professor with TU Dresden. Within Amazon, he is working in the artificial general intelligence (AGI) organization on building foundational models and connecting them to information sources. He has contributed to various open-source projects, such as DL-Learner, SANSA, LinkedGeoData, and DBpedia. His research interests include semantic web technologies, question answering, machine learning, language models, and knowledge graph analysis. He authored more than 200 publications, which were cited more than 28000 times, and won 16 international awards.
