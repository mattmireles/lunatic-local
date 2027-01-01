# MLPerf Inference Benchmark

> **Paper metadata**
>
> - **Authors:** Vijay Janapa Reddi, Christine Cheng, David Kanter, Peter Mattson, Guenther Schmuelling, Carole-Jean Wu, Brian Anderson, Maximilien Breughe, Mark Charlebois, William Chou, Ramesh Chukka, Cody Coleman, Sam Davis, Pan Deng, Greg Diamos, Jared Duke, Dave Fick, J. Scott Gardner, Itay Hubara, Sachin Idgunji, Thomas B. Jablin, Jeff Jiao, Tom St. John, Pankaj Kanwar, David Lee, Jeffery Liao, Anton Lokhmotov, Francisco Massa, Peng Meng, Paulius Micikevicius, Colin Osborne, Gennady Pekhimenko, Arun Tejusve Raghunath Rajan, Dilip Sequeira, Ashish Sirasao, Fei Sun, Hanlin Tang, Michael Thomson, Frank Wei, Ephrem Wu, Lingjie Xu, Koichi Yamada, Bing Yu, George Yuan, Aaron Zhong, Peizhao Zhang, Yuchen Zhou
> - **Published:** 2020-05; first posted to arXiv 2019-11-06
> - **Venue:** 2020 ACM/IEEE 47th Annual International Symposium on Computer Architecture (ISCA)
> - **Identifier:** `DOI 10.1109/isca45697.2020.00045; arXiv:1911.02549v2`
> - **Source URL:** https://doi.org/10.1109/isca45697.2020.00045
> - **Edition:** doi:10.1109/isca45697.2020.00045+arxiv:1911.02549v2
> - **Ingest source:** `README/Papers/pdfs/2020-reddi-mlperf-inference-benchmark.pdf`
> - **PDF SHA-256:** `ab71faac2c06fa5c317f559e3e96c7baa24a7d15bcf757efcee085ee1a3a1efd`
> - **HTML SHA-256:** `ae807d89bbac0a95603971765a87bc06a5b84a22da612a2066530a554fdbc1a2`
> - **Evidence Digest:** `9d2954524f3e9aeddcb101c997b3fcc06f9b074748e8c9a3e7f44066c41aec9c`
> - **Ingested:** 2027-01-01
> - **Transcription method:** arxiv-html-to-md.py (exact-version HTML5 AST, gated by check-cleanup.py --mode pdf-html --html-source)

## Related repository material

- **Papers:** [BALI—A Benchmark for Accelerated Language Model Inference](./2025-jurkschat-bali-benchmark-accelerated-language-model-inference.md) — cites this paper (arXiv:1911.02549)
- **Papers:** [Bench360: Benchmarking Local LLM Inference from 360 Degrees](./2025-stuhlmann-bench360-benchmarking-local-llm-inference-360.md) — cites this paper (arXiv:1911.02549)
- **Papers:** [Stacking LLM Inference Optimizations: When Individual Speedups Fail to Combine](./2026-billah-stacking-llm-inference-optimizations-when-individual.md) — cites this paper (arXiv:2020.00045)
- **Papers:** [AutoTuneBench: Trustworthy Measurement for Agent Auto-Tuning of LLM Serving Engines](./2026-chen-autotunebench-trustworthy-measurement-agent-auto-tuning.md) — cites this paper (arXiv:1911.02549)
- **Papers:** [INT8 Quantization Makes ARM Edge Inference Dispatch-Invariant](./2026-romero-int8-quantization-makes-arm-edge-inference.md) — cites this paper (arXiv:2020.00045)
- **Papers:** [Benchmarking LLM Serving Systems for Agentic AI Workloads with XPerf](./2026-wang-benchmarking-llm-serving-systems-agentic-ai.md) — cites this paper (arXiv:1911.02549)
- **Papers:** [Decomposing Runtime, Kernel, and Quantization Speedups via a Matched FP16 Intermediate: A Hardware-Conditioned Case Study on Four NVIDIA RTX A5000 GPUs](./decomposing-runtime-kernel-and-quantization-speedups-via-a-matched-fp16-intermediate.md) — cites this paper (arXiv:1911.02549)
- **Papers:** [From Throughput to Deployment Decisions: Roofline-Based Diagnosis for On-Device LLM Inference](./from-throughput-to-deployment-decisions-roofline-based-diagnosis-for-on-device-llm.md) — cites this paper (arXiv:1911.02549)

- **Plan & brief:** [Plan 002 — Verification pipeline](../Plans/002-verification-pipeline-and-ergonomics-plan.md) · [Research brief](../Guides/.briefs/inference-verification-methodology-find-papers-brief.md) — this search collected the paper for its kernel, scheduler or measurement verification method.

---

## Abstract

Machine-learning (ML) hardware and software system demand is burgeoning. Driven by ML applications, the number of different ML inference systems has exploded. Over 100 organizations are building ML inference chips, and the systems that incorporate existing models span at least three orders of magnitude in power consumption and five orders of magnitude in performance; they range from embedded devices to data-center solutions. Fueling the hardware are a dozen or more software frameworks and libraries. The myriad combinations of ML hardware and ML software make assessing ML-system performance in an architecture-neutral, representative, and reproducible manner challenging. There is a clear need for industry-wide standard ML benchmarking and evaluation criteria. MLPerf Inference answers that call. In this paper, we present our benchmarking method for evaluating ML inference systems. Driven by more than 30 organizations as well as more than 200 ML engineers and practitioners, MLPerf prescribes a set of rules and best practices to ensure comparability across systems with wildly differing architectures. The first call for submissions garnered more than 600 reproducible inference-performance measurements from 14 organizations, representing over 30 systems that showcase a wide range of capabilities. The submissions attest to the benchmark’s flexibility and adaptability.

###### Index Terms:

Machine Learning, Inference, Benchmarking

## I Introduction

Machine learning (ML) powers a variety of applications from computer vision ([20, 18, 34, 29]) and natural-language processing ([50, 16]) to self-driving cars ([55, 6]) and autonomous robotics [32]. Although ML-model training has been a development bottleneck and a considerable expense [4], inference has become a critical workload. Models can serve as many as 200 trillion queries and perform over 6 billion translations a day [31]. To address these growing computational demands, hardware, software, and system developers have focused on inference performance for a variety of use cases by designing optimized ML hardware and software. Estimates indicate that over 100 companies are targeting specialized inference chips [27]. By comparison, only about 20 companies are targeting training chips [48].

Each ML system takes a unique approach to inference, trading off latency, throughput, power, and model quality. The result is many possible combinations of ML tasks, models, data sets, frameworks, tool sets, libraries, architectures, and inference engines, making the task of evaluating inference performance nearly intractable. The spectrum of tasks is broad, including but not limited to image classification and localization, object detection and segmentation, machine translation, automatic speech recognition, text to speech, and recommendations. Even for a specific task, such as image classification, many ML models are viable. These models serve in a variety of scenarios from taking a single picture on a smartphone to continuously and concurrently detecting pedestrians through multiple cameras in an autonomous vehicle. Consequently, ML tasks have vastly different quality requirements and real-time processing demands. Even the implementations of the model’s functions and operations can be highly framework specific, and they increase the complexity of the design task. To quantify these tradeoffs, the ML field needs a benchmark that is architecturally neutral, representative, and reproducible.

Both academic and industrial organizations have developed ML inference benchmarks. Examples of prior art include AIMatrix [3], EEMBC MLMark [17], and AIXPRT [43] from industry, as well as AI Benchmark [23], TBD [57], Fathom [2], and DAWNBench [14] from academia. Each one has made substantial contributions to ML benchmarking, but they were developed without industry-wide input from ML-system designers. As a result, there is no consensus on representative machine learning models, metrics, tasks, and rules.

In this paper, we present MLPerf Inference, a standard ML inference benchmark suite with proper metrics and a benchmarking method (that complements MLPerf Training [35]) to fairly measure the inference performance of ML hardware, software, and services. Industry and academia jointly developed the benchmark suite and its methodology using input from researchers and developers at more than 30 organizations.

Over 200 ML engineers and practitioners contributed to the effort. MLPerf Inference is a consensus on the best benchmarking techniques, forged by experts in architecture, systems, and machine learning. We explain why designing the right ML benchmarking metrics, creating realistic ML inference scenarios, and standardizing the evaluation methods enables realistic performance optimization for inference quality.

**\footnotesize{1}⃝We picked representative workloads for reproducibility and accessibility.** The ML ecosystem is rife with models. Comparing and contrasting ML-system performance across these models is nontrivial because they vary dramatically in model complexity and execution characteristics. In addition, a name such as ResNet-50 fails to uniquely or portably describe a model. Consequently, quantifying system-performance improvements with an unstable baseline is difficult.

A major contribution of MLPerf is selection of representative models that permit reproducible measurements. Based on industry consensus, MLPerf Inference comprises models that are mature and have earned community support. Because the industry has studied them and can build efficient systems, benchmarking is accessible and provides a snapshot of ML-system technology. MLPerf models are also open source, making them a potential research tool.

**\footnotesize{2}⃝We identified scenarios for realistic evaluation.** ML inference systems range from deeply embedded devices to smartphones to data centers. They have a variety of real-world applications and many figures of merit, each requiring multiple performance metrics. The right metrics, reflecting production use cases, allow not just MLPerf but also publications to show how a practical ML system would perform.

MLPerf Inference consists of four evaluation scenarios: single-stream, multistream, server, and offline. We arrived at them by surveying MLPerf’s broad membership, which includes both customers and vendors. These scenarios represent many critical inference applications. We show that performance can vary drastically under these scenarios and their corresponding metrics. MLPerf Inference provides a way to simulate the realistic behavior of the inference system under test; such a feature is unique among AI benchmarks.

**\footnotesize{3}⃝We prescribe target qualities and tail-latency bounds in accordance with real-world use cases.** Quality and performance are intimately connected for all forms of ML. System architectures occasionally sacrifice model quality to reduce latency, reduce total cost of ownership (TCO), or increase throughput. The tradeoffs among accuracy, latency, and TCO are application specific. Trading 1% model accuracy for 50% lower TCO is prudent when identifying cat photos, but it is risky when detecting pedestrians for autonomous vehicles.

To reflect this aspect of real deployments, MLPerf defines model-quality targets. We established per-model and scenario targets for inference latency and model quality. The latency bounds and target qualities are based on input gathered from ML-system end users and ML practitioners. As MLPerf improves these parameters in accordance with industry needs, the broader research community can track them to stay relevant.

**\footnotesize{4}⃝We set permissive rules that allow users to show both hardware and software capabilities.** The community has embraced a variety of languages and libraries, so MLPerf Inference is a semantic-level benchmark. We specify the task and the rules, but we leave implementation to submitters.

Our benchmarks allow submitters to optimize the reference models, run them through their preferred software tool chain, and execute them on their hardware of choice. Thus, MLPerf Inference has two divisions: closed and open. Strict rules govern the closed division, which addresses the lack of a standard inference-benchmarking workflow. The open division, on the other hand, allows submitters to change the model and demonstrate different performance and quality targets.

**\footnotesize{5}⃝We present an inference-benchmarking method that allows the models to change frequently while preserving the aforementioned contributions.** ML evolves quickly, so the challenge for any benchmark is not performing the tasks, but implementing a method that can withstand rapid change.

MLPerf Inference focuses heavily on the benchmark’s modular design to make adding new models and tasks less costly while preserving the usage scenarios, target qualities, and infrastructure. As we show in Section VI-E, our design has allowed users to add new models easily. We plan to extend the scope to include more areas and tasks. We are working to add new models (e.g., recommendation and time series), new scenarios (e.g., “burst” mode), better tools (e.g., a mobile application), and better metrics (e.g., timing preprocessing) to better reflect the performance of the whole ML pipeline.

**Impact.** MLPerf Inference (version 0.5) was put to the test in October 2019. We received over 600 submissions from 14 organizations, spanning various tasks, frameworks, and platforms. Audit tests automatically evaluated the submissions and cleared 595 of them as valid. The results show a four-orders-of-magnitude performance variation ranging from embedded devices and smartphones to data-center systems, demonstrating how the different metrics and inference scenarios are useful in more robustly accessing AI inference accelerators.

**Staying up to date.** Because ML is still evolving, we established a process to regularly maintain and update MLPerf Inference. See `mlperf.org` for the latest benchmarks, rules etc.

## II Inference-Benchmarking Challenges

A useful ML benchmark must overcome three critical challenges: the diversity of models, the variety of deployment scenarios, and the array of inference systems.

### II-A _Diversity of Models_

Fig. 1: An example of ML-model diversity for image classification (plot from [9]). No single model is optimal; each one presents a design tradeoff between accuracy, memory requirements, and computational complexity.

Choosing the right models for a benchmark is difficult; the choice depends on the application. For example, pedestrian detection in autonomous vehicles has a much higher accuracy requirement than does labeling animals in photographs, owing to the different consequences of incorrect predictions. Similarly, quality-of-service (QoS) requirements for machine learning inference vary by several orders of magnitude from effectively no latency constraint for offline processes to milliseconds for real-time applications.

Covering the vast design space necessitates careful selection of models that represent realistic scenarios. But even for a single ML task, such as image classification, numerous models present different tradeoffs between accuracy and computational complexity, as Figure 1 shows. These models vary tremendously in compute and memory requirements (e.g., a 50$\times$ difference in gigaflops), while the corresponding Top-1 accuracy ranges from 55% to 83% [9]. This variation creates a Pareto frontier rather than one optimal choice. Even a small accuracy change (e.g., a few percent) can drastically alter the computational requirements (e.g., by 5–10$\times$). For example, SE-ResNeXt-50 ([22, 54]) and Xception [13] achieve roughly the same accuracy ($\sim$79%) but exhibit a 2$\times$ computational difference.

### II-B _Deployment-Scenario Diversity_

In addition to accuracy and computational complexity, a representative ML benchmark must take into account the input data’s availability and arrival pattern across a variety of application-deployment scenarios. For example, in offline batch processing, such as photo categorization, all the data may be readily available in (network) storage, allowing accelerators to reach and maintain peak performance. By contrast, translation, image tagging, and other tasks experience variable arrival patterns based on end-user traffic.

Similarly, real-time applications such as augmented reality and autonomous vehicles handle a constant flow of data rather than having it all in memory. Although the same model architecture could serve in each scenario, data batching and similar optimizations may be inapplicable, leading to drastically different performance. Timing the on-device inference latency alone fails to reflect the real-world requirements.

### II-C _Inference-System Diversity_

The possible combinations of inference applications, data sets, models, machine-learning frameworks, tool sets, libraries, systems, and platforms are numerous, further complicating systematic and reproducible benchmarking. Figure 2 shows the wide breadth and depth of the ML space. The hardware and software side both exhibit substantial complexity.

Fig. 2: The diversity of options at every level of the stack, along with the combinations across the layers, make benchmarking inference systems hard.

TABLE I: ML tasks in MLPerf Inference v0.5. Each one reflects critical commercial and research use cases for a large class of submitters, and together they cover a broad set of computing motifs (e.g., CNNs and RNNs).

| **Area** | **Task**                     | **Reference Model**                                  | **Data Set**       | **Quality Target**                   |
| -------- | ---------------------------- | ---------------------------------------------------- | ------------------ | ------------------------------------ |
| Vision   | Image classification (heavy) | ResNet-50 v1.5  25.6M parameters 8.2 GOPS / input    | ImageNet (224x224) | 99% of FP32 (76.456%) Top-1 accuracy |
| Vision   | Image classification (light) | MobileNet-v1 224  4.2M parameters 1.138 GOPS / input | ImageNet (224x224) | 98% of FP32 (71.676%) Top-1 accuracy |
| Vision   | Object detection (heavy)     | SSD-ResNet-34 36.3M parameters 433 GOPS / input      | COCO (1,200x1,200) | 99% of FP32 (0.20 mAP)               |
| Vision   | Object detection (light)     | SSD-MobileNet-v1 6.91M parameters 2.47 GOPS / input  | COCO (300x300)     | 99% of FP32 (0.22 mAP)               |
| Language | Machine translation          | GNMT  210M parameters                                | WMT16 EN-DE        | 99% of FP32 (23.9 SacreBleu)         |

On the software side, about a dozen ML frameworks commonly serve for developing deep-learning models, such as Caffe/Caffe2 [26], Chainer [49], CNTK [46], Keras [12], MXNet [10], TensorFlow [1], and PyTorch [41]. Independently, there are also many optimized libraries, such as cuDNN [11], Intel MKL [25], and FBGEMM [28], supporting various inference run times, such as Apple CoreML [5], Intel OpenVino [24], NVIDIA TensorRT [39], ONNX Runtime [7], Qualcomm SNPE [44], and TF-Lite [30]. Each combination has idiosyncrasies that make supporting the most current neural-network model architectures a challenge. Consider the non-maximum-suppression (NMS) operator for object detection. When training object-detection models in TensorFlow, the regular NMS operator smooths out imprecise bounding boxes for a single object. But this implementation is unavailable in TensorFlow Lite, which is tailored for mobile and instead implements fast NMS. As a result, when converting the model from TensorFlow to TensorFlow Lite, the accuracy of SSD-MobileNet-v1 decreases from 23.1% to 22.3% mAP. Such subtle differences make it hard to port models exactly from one framework to another.

On the hardware side, platforms are tremendously diverse, ranging from familiar processors (e.g., CPUs, GPUs, and DSPs) to FPGAs, ASICs, and exotic accelerators such as analog and mixed-signal processors. Each platform comes with hardware-specific features and constraints that enable or disrupt performance depending on the model and scenario.

## III Benchmark Design

Combining model diversity with the range of software systems presents a unique challenge to deriving a robust ML benchmark that meets industry needs. To overcome that challenge, we adopted a set of principles for developing a robust yet flexible offering based on community input. In this section, we describe the benchmarks, the quality targets, and the scenarios under which the ML systems can be evaluated.

### III-A _Representative, Broadly Accessible Workloads_

Designing ML benchmarks is different from designing traditional non-ML benchmarks. MLPerf defines high-level tasks (e.g., image classification) that a machine-learning system can perform. For each we provide one or more canonical reference models in a few widely used frameworks. Any implementation that is mathematically equivalent to the reference model is considered valid, and certain other deviations (e.g., numerical formats) are also allowed. For example, a fully connected layer can be implemented with different cache-blocking and evaluation strategies. Consequently, submitted results require optimizations to achieve good performance.

A reference model and a valid class of equivalent implementations gives most ML systems freedom while still enabling relevant comparisons. MLPerf provides reference models using 32-bit floating-point weights and, for convenience, carefully implemented equivalent models to address three formats: TensorFlow [1], PyTorch [41], and ONNX [7].

As Table I illustrates, we chose an initial set of vision and language tasks along with associated reference models. Together, vision and translation serve widely across computing systems, from edge devices to cloud data centers. Mature and well-behaved reference models with different architectures (e.g., CNNs and RNNs) were available, too.

**Image classification.** Many commercial applications employ image classification, which is a de facto standard for evaluating ML-system performance. A classifier network takes an image and selects the class that best describes it. Example applications include photo searches, text extraction, and industrial automation, such as object sorting and defect detection. We use the ImageNet 2012 data set [15], crop the images to 224x224 in preprocessing, and measure Top-1 accuracy.

TABLE II: Scenario description and metrics. Each scenario targets a real-world use case based on customer and vendor input.

| **Scenario**       | **Query Generation**           | **Metric**                                  | **Samples/Query** | **Examples**                                          |
| ------------------ | ------------------------------ | ------------------------------------------- | ----------------- | ----------------------------------------------------- |
| Single-stream (SS) | Sequential                     | 90th-percentile latency                     | 1                 | Typing autocomplete, real-time AR                     |
| Multistream (MS)   | Arrival interval with dropping | Number of streams subject to latency bound  | $N$               | Multicamera driver assistance, large-scale automation |
| Server (S)         | Poisson distribution           | Queries per second subject to latency bound | 1                 | Translation website                                   |
| Offline (O)        | Batch                          | Throughput                                  | At least 24,576   | Photo categorization                                  |

We selected two models: a computationally heavyweight model that is more accurate and a computationally lightweight model that is faster but less accurate. The heavyweight model, ResNet-50 v1.5 ([20, 37]), comes directly from the MLPerf Training suite to maintain alignment. ResNet-50 is the most common network for performance claims. Unfortunately, it has multiple subtly different implementations that make most comparisons difficult. We specifically selected ResNet-50 v1.5 to ensure useful comparisons and compatibility across major frameworks. This network exhibits good reproducibility, making it a low-risk choice.

The lightweight model, MobileNet-v1-224 [21], employs smaller, depth-wise-separable convolutions to reduce the complexity and computational burden. MobileNet networks offer varying compute and accuracy options—we selected the full-width, full-resolution MobileNet-v1-1.0-224. It reduces the parameters by 6.1$\times$ and the operations by 6.8$\times$ compared with ResNet-50 v1.5. We evaluated both MobileNet-v1 and MobileNet-v2 [45] for the MLPerf Inference v0.5 suite, selecting the former because of its wider adoption.

**Object detection.** Object detection is a vision task that determines the coordinates of bounding boxes around objects in an image and then classifies those boxes. Implementations typically use a pretrained image-classifier network as a backbone or feature extractor, then perform regression for localization and bounding-box selection. Object detection is crucial for automotive tasks, such as detecting hazards and analyzing traffic, and for mobile-retail tasks, such as identifying items in a picture. We chose the COCO data set [33] with both a lightweight model and a heavyweight model.

Similar to image classification, we selected two models. Our small model uses the 300x300 image size, which is typical of resolutions in smartphones and other compact devices. For the larger model, we upscale the data set to more closely represent the output of a high-definition image sensor (1.44 MP total). The choice of the larger input size is based on community feedback, especially from automotive and industrial-automation customers. The quality metric for object detection is mean average precision (mAP).

The heavyweight object detector’s reference model is SSD [34] with a ResNet-34 backbone, which also comes from our training benchmark. The lightweight object detector’s reference model uses a MobileNet-v1-1.0 backbone, which is more typical for constrained computing environments. We selected the MobileNet feature detector on the basis of feedback from the mobile and embedded communities.

**Translation.** Neural machine translation (NMT) is popular in natural-language processing. NMT models translate a sequence of words from a source language to a target language and appear in translation applications and services. Our translation data set is WMT16 EN-DE [52]. The quality measurement is the Bilingual Evaluation Understudy (BLEU) score [40], implemented using SacreBLEU [42]. Our reference model is GNMT [53], which employs a well-established recurrent-neural-network (RNN) architecture and is part of the training benchmark. RNNs are popular for sequential and time-series data, so including GNMT ensures our reference suite captures a variety of compute motifs.

### III-B _Robust Quality Targets_

Quality and performance are intimately connected for all forms of machine learning. Although the starting point for inference is a pretrained reference model that achieves a target quality, many system architectures can sacrifice model quality to reduce latency, reduce total cost of ownership (TCO), or increase throughput. The tradeoffs between accuracy, latency, and TCO are application specific. Trading 1% model accuracy for 50% lower TCO is prudent when identifying cat photos, but it is less so during online pedestrian detection. To reflect this important aspect, we established per-model quality targets.

We require that almost all implementations achieve a quality target within 1% of the FP32 reference model’s accuracy. (For example, the ResNet-50 v1.5 model achieves 76.46% Top-1 accuracy, and an equivalent model must achieve at least 75.70% Top-1 accuracy.) Initial experiments, however, showed that for mobile-focused networks—MobileNet and SSD-MobileNet—the accuracy loss was unacceptable without retraining. We were unable to proceed with the low accuracy as performance benchmarking would become unrepresentative.

To address the accuracy drop, we took three steps. First, we trained the MobileNet models for quantization-friendly weights, enabling us to narrow the quality window to 2%. Second, to reduce the training sensitivity of MobileNet-based submissions, we provided equivalent MobileNet and SSD-MobileNet implementations quantized to an 8-bit integer format. Third, for SSD-MobileNet, we reduced the quality requirement to 22.0 mAP to account for the challenges of using a MobileNet backbone.

To improve the submission comparability, we disallow retraining. Our prior experience and feasibility studies confirmed that for 8-bit integer arithmetic, which was an expected deployment path for many systems, the $\sim$1% relative-accuracy target was easily achievable without retraining.

### III-C _Realistic End-User Scenarios_

ML applications have a variety of usage models and many figures of merit, which in turn require multiple performance metrics. For example, the figure of merit for an image-recognition system that classifies a video camera’s output will be entirely different than for a cloud-based translation system.

To address these scenarios, we surveyed MLPerf’s broad membership, which includes both customers and vendors. On the basis of that feedback, we identified four scenarios that represent many critical inference applications: single-stream, multistream, server, and offline. These scenarios emulate the ML-workload behavior of mobile devices, autonomous vehicles, robotics, and cloud-based setups (Table II).

**Single-stream.** The single-stream scenario represents one inference-query stream with a query sample size of 1, reflecting the many client applications where responsiveness is critical. An example is offline voice transcription on Google’s Pixel 4 smartphone. To measure performance, we inject a single query into the inference system; when the query is complete, we record the completion time and inject the next query. The metric is the query stream’s 90th-percentile latency.

**Multistream.** The multistream scenario represents applications with a stream of queries, but each query comprises multiple inferences, reflecting a variety of industrial-automation and remote-sensing tasks. For example, many autonomous vehicles analyze frames from multiple cameras simultaneously. To model a concurrent scenario, we send a new query comprising _N_ input samples at a fixed time interval (e.g., 50 ms). The interval is benchmark specific and also acts as a latency bound that ranges from 50 to 100 milliseconds. If the system is available, it processes the incoming query. If it is still processing the prior query in an interval, it skips that interval and delays the remaining queries by one interval. No more than 1% of the queries may produce one or more skipped intervals. A query’s _N_ input samples are contiguous in memory, which accurately reflects production input pipelines and avoids penalizing systems that would otherwise require copying of samples to a contiguous memory region before starting inference. The performance metric is the integer number of streams that the system supports while meeting the QoS requirement.

**Server.** The server scenario represents online applications where query arrival is random and latency is important. Almost every consumer-facing website is a good example, including services such as online translation from Baidu, Google, and Microsoft. For this scenario, queries have one sample each, in accordance with a Poisson distribution. The system under test responds to each query within a benchmark-specific latency bound that varies from 15 to 250 milliseconds. No more than 1% of queries may exceed the latency bound for the vision tasks and no more than 3% may do so for translation. The server scenario’s performance metric is the Poisson parameter that indicates the queries-per-second (QPS) achievable while meeting the QoS requirement.

TABLE III: Latency constraints in the multistream and server scenarios.

| **Task**                     | **Multistream** **Arrival Time** | **Server QoS** **Constraint** |
| ---------------------------- | -------------------------------- | ----------------------------- |
| Image classification (heavy) | 50 ms                            | 15 ms                         |
| Image classification (light) | 50 ms                            | 10 ms                         |
| Object detection (heavy)     | 66 ms                            | 100 ms                        |
| Object detection (light)     | 50 ms                            | 10 ms                         |
| Machine translation          | 100 ms                           | 250 ms                        |

**Offline.** The offline scenario represents batch-processing applications where all data is immediately available and latency is unconstrained. An example is identifying the people and locations in a photo album. For this scenario, we send a single query that includes all sample-data IDs to be processed, and the system is free to process the input data in any order. Similar to the multistream scenario, neighboring samples in the query are contiguous in memory. The metric for the offline scenario is throughput measured in samples per second.

For the multistream and server scenarios, latency is a critical component of the system behavior and constrains various performance optimizations. For example, most inference systems require a minimum (and architecture-specific) batch size to fully utilize the underlying computational resources. But the query arrival rate in servers is random, so they must optimize for tail latency and potentially process inferences with a suboptimal batch size.

Table III shows the latency constraints for each task in MLPerf Inference v0.5. As with other aspects of the benchmark, we selected these constraints on the basis of feasibility and community consultation. The multistream scenario’s arrival times for most vision tasks correspond to a frame rate of 15–20 Hz, which is a minimum for many applications. The server scenario’s QoS constraints derive from estimates of the inference timing budget given an overall user latency target.

### III-D _Statistically Confident Tail-Latency Bounds_

Each task and scenario combination requires a minimum number of queries to ensure results are statistically robust and adequately capture steady-state system behavior. That number is determined by the tail-latency percentile, the desired margin, and the desired confidence interval. Confidence is the probability that a latency bound is within a particular margin of the reported result. We chose a 99% confidence bound and set the margin to a value much less than the difference between the tail-latency percentage and 100%. Conceptually, that margin ought to be relatively small. Thus, our selection is one-twentieth of the difference between the tail-latency percentage and 100%. The equation is as follows:

$$
Margin=\frac{1-TailLatency}{20} \tag{1}
$$

$$
\begin{aligned}
{NumQueries} =({Normslnv}(\frac{1-{Confidence}}{2}))^{2} \\
\times\frac{{TailLatency}\times({1-TailLatency})}{{Margin}^{2}}
\end{aligned} \tag{2}
$$

Equation 2 provides the number of queries that are necessary to achieve a statistically valid measurement. The math for determining the appropriate sample size for a latency-bound throughput experiment is the same as that for determining the appropriate sample size for an electoral poll given an infinite electorate where three variables determine the sample size: tail-latency percentage, confidence, and margin [47].

Table IV shows the query requirements. The total query count and tail-latency percentile are scenario and task specific. The single-stream scenario requires 1,024 queries, and the offline scenario requires 1 query with at least 24,576 samples. The former has the fewest queries to execute, as we wanted the run time to be short enough that embedded platforms and smartphones could complete the benchmarks quickly.

TABLE IV: Query requirements for statistical confidence. All results must meet the minimum LoadGen scenario requirements.

| **Tail-Latency** **Percentile** | **Confidence** **Interval** | **Error** **Margin** | **Inferences** | **Rounded** **Inferences** |
| ------------------------------- | --------------------------- | -------------------- | -------------- | -------------------------- |
| 90%                             | 99%                         | 0.50%                | 23,886         | $3\times 2^{13}=24,576$    |
| 95%                             | 99%                         | 0.25%                | 50,425         | $7\times 2^{13}=57,344$    |
| 99%                             | 99%                         | 0.05%                | 262,742        | $33\times 2^{13}=270,336$  |

For scenarios with latency constraints, our goal is to ensure a 99% confidence interval that the constraints hold. As a result, the benchmarks with more-stringent latency constraints require more queries in a highly nonlinear fashion. The number of queries is based on the aforementioned statistics and is rounded up to the nearest multiple of $2^{13}$.

A 99th-percentile guarantee requires 262,742 queries, which rounds up to $33\times 2^{13}$, or 270K. For both multistream and server, this guarantee for vision tasks requires 270K queries, as Table V shows. Because a multistream benchmark will process $N$ samples per query, the total number of samples will be $N\times$ 270K. Machine translation has a 97th-percentile latency guarantee and requires only 90K queries.

For repeatability, we run the multistream and server scenarios several times. But the multistream scenario’s arrival rate and query count guarantee a 2.5- to 7.0-hour run time. To strike a balance between repeatability and run time, we require five runs for the server scenario, with the result being the minimum of these five. The other scenarios require one run. We expect to revisit this choice in future MLPerf versions.

All benchmarks must also run for at least 60 seconds and process additional queries and/or samples as the scenarios require. The minimum run time ensures we measure the equilibrium behavior of power-management systems and systems that support dynamic voltage and frequency scaling (DVFS), particularly for the single-stream scenario with few queries.

## IV Inference Submission System

An MLPerf Inference submission system contains a system under test (SUT), the Load Generator (LoadGen), a data set, and an accuracy script. In this section we describe these various components. Figure 3 shows an overview of an inference system. The data set, LoadGen, and accuracy script are fixed for all submissions and are provided by MLPerf. Submitters have wide discretion to implement an SUT according to their architecture’s requirements and their engineering judgment. By establishing a clear boundary between submitter-owned and MLPerf-owned components, the benchmark maintains comparability among submissions.

### IV-A _System Under Test_

The submitter is responsible for the system under test. The goal of MLPerf Inference is to measure system performance across a wide variety of architectures. But realism, comparability, architecture neutrality, and friendliness to small submission teams require careful tradeoffs. For instance, some deployments have teams of compiler, computer-architecture, and machine-learning experts aggressively co-optimizing the training and inference systems to achieve cost, accuracy, and latency targets across a massive global customer base. An unconstrained benchmark would disadvantage companies with less experience and fewer ML-training resources.

Therefore, we set the model-equivalence rules to allow submitters to, for efficiency, reimplement models on different architectures. The rules provide a complete list of disallowed techniques and a list of allowed-technique examples. We chose an explicit blacklist to encourage a wide range of techniques and to support architectural diversity. The list of examples illustrates the blacklist boundaries while also encouraging common and appropriate optimizations.

TABLE V: Number of queries and samples per query for each task.

| **Model**                    | **Number of Queries / Samples per Query** |            |             |         |
| ---------------------------- | ----------------------------------------- | ---------- | ----------- | ------- |
| **Single-Stream**            | **Multistream**                           | **Server** | **Offline** |         |
| Image classification (heavy) | 1K / 1                                    | 270K / $N$ | 270K / 1    | 1 / 24K |
| Image classification (light) | 1K / 1                                    | 270K / $N$ | 270K / 1    | 1 / 24K |
| Object detection (heavy)     | 1K / 1                                    | 270K / $N$ | 270K / 1    | 1 / 24K |
| Object detection (light)     | 1K / 1                                    | 270K / $N$ | 270K / 1    | 1 / 24K |
| Machine translation          | 1K / 1                                    | 90K / $N$  | 90K / 1     | 1 / 24K |

**Allowed techniques.** Examples of allowed techniques include arbitrary data arrangement as well as different input and in-memory representations of weights, mathematically equivalent transformations, approximations (e.g., replacing a transcendental function with a polynomial), out-of-order query processing within the scenario’s limits, replacing dense operations with mathematically equivalent sparse operations, fusing and unfusing operations, and dynamically switching between one or more batch sizes.

To promote architecture and application neutrality, we adopted untimed preprocessing. Implementations may transform their inputs into system-specific ideal forms as an untimed operation. Ideally, a whole-system benchmark should capture all performance-relevant operations. In MLPerf, however, we explicitly allow untimed preprocessing. There is no vendor- or application-neutral preprocessing. For example, systems with integrated cameras can use hardware/software co-design to ensure that images reach memory in an ideal format; systems accepting JPEGs from the Internet cannot.

We also allow and enable quantization to many different numerical formats to ensure architecture neutrality. Submitters register their numerics ahead of time to help guide accuracy-target discussions. The approved list includes INT4, INT8, INT16, UINT8, UINT16, FP11 (1-bit sign, 5-bit mantissa, and 5-bit exponent), FP16, bfloat16, and FP32. Quantization to lower-precision formats typically requires calibration to ensure sufficient inference quality. For each reference model, MLPerf provides a small, fixed data set that can be used to calibrate a quantized network. Additionally, it offers MobileNet versions that are prequantized to INT8, since without retraining (which we disallow) the accuracy falls dramatically.

**Prohibited techniques.** We prohibit retraining and pruning to ensure comparability. Although this restriction may fail to reflect realistic deployment in some cases, the interlocking requirements to use reference weights (possibly with calibration) and minimum accuracy targets are most important for comparability. We may eventually relax this restriction.

To simplify the benchmark evaluation, we disallow caching. In practice, inference systems cache queries. For example, “I love you” is one of Google Translate’s most frequent queries, but the service does not translate the phrase ab initio each time. Realistically modeling caching in a benchmark, however, is difficult because cache-hit rates vary substantially with the application. Furthermore, our data sets are relatively small, and large systems could easily cache them in their entirety.

We also prohibit optimizations that are benchmark or data-set aware and that are inapplicable to production environments. For example, real query traffic is unpredictable, but for the benchmark, the traffic pattern is predetermined by the pseudorandom-number-generator seed. Optimizations that take advantage of a fixed number of queries or that take the LoadGen implementation into account are prohibited. Similarly, any optimization employing the statistics of the performance or accuracy data sets is forbidden.

### IV-B _Load Generator_

The LoadGen is a traffic generator for MLPerf Inference that loads the SUT and measures performance. Its behavior is controlled by a configuration file it reads at the start of the run. The LoadGen produces the query traffic according to the rules of the previously described scenarios (i.e., single-stream, multistream, server, and offline). Additionally, it collects information for logging, debugging, and postprocessing the data. It records queries and responses from the SUT, and at the end of the run, it reports statistics, summarizes the results, and determines whether the run was valid. Figure 4 shows how the LoadGen creates query traffic for each scenario. In the server scenario, for instance, it issues queries in accordance with a Poisson distribution to mimic a server’s query-arrival rates. In the single-stream case, it issues a query to the SUT and waits for completion of that query before issuing another.

Fig. 3: MLPerf Inference system under test (SUT) and associated components. First, the LoadGen requests that the SUT load samples (1). The SUT then loads samples into memory (2–3) and signals the LoadGen when it is ready (4). Next, the LoadGen issues requests to the SUT (5). The benchmark processes the results and returns them to the LoadGen (6), which then outputs logs for the accuracy script to read and verify (7).

At startup, the LoadGen requests that the SUT load data-set samples into memory. The SUT may load them into DRAM as an untimed operation and perform other timed operations as the rules stipulate. These untimed operations include but are not limited to compilation, cache warmup, and preprocessing. The SUT signals the LoadGen when it is ready to receive the first query; a query is a request for inference on one or more samples. The LoadGen sends queries to the SUT in accordance with the selected scenario. Depending on that scenario, it can submit queries one at a time, at regular intervals, or in a Poisson distribution. The SUT runs inference on each query and sends the response back to the LoadGen, which either logs the response or discards it. After the run, an accuracy script checks the logged responses to determine whether the model accuracy is within tolerance.

Fig. 4: Timing and number of queries from the LoadGen.

The LoadGen has two primary operating modes: accuracy and performance. Both are necessary to validate MLPerf submissions. In accuracy mode, the LoadGen goes through the entire data set for the ML task. The model’s task is to run inference on the complete data set. Afterward, accuracy results appear in the log files, ensuring the model met the required quality target. In performance mode, the LoadGen avoids going through the entire data set, as the system’s performance can be determined by subjecting it to enough data-set samples.

We designed the LoadGen to flexibly handle changes to the benchmark suite. MLPerf Inference has an interface between the SUT and LoadGen so it can handle new scenarios and experiments in the LoadGen and roll them out to all models and SUTs without extra effort. Doing so also facilitates compliance and auditing, since many technical rules about query arrivals, timing, and accuracy are implemented outside of submitter code. We achieved this feat by decoupling the LoadGen from the benchmarks and the internal representations (e.g., the model, scenarios, and quality and latency metrics). The LoadGen implementation is a standalone C++ module.

The decoupling allows the LoadGen to support various language bindings, permitting benchmark implementations in any language. The LoadGen supports Python, C, and C++ bindings; additional bindings can be added. Another benefit of decoupling the LoadGen from the benchmark is that the LoadGen is extensible to support more scenarios, such as a multitenancy mode where the SUT must continuously serve multiple models while maintaining QoS constraints.

Moreover, placing the performance-measurement code outside of submitter code fits with MLPerf’s goal of end-to-end system benchmarking. The LoadGen therefore measures the holistic performance of the entire SUT rather than any individual part. Finally, this condition enhances the benchmark’s realism: inference engines typically serve as black-box components of larger systems.

### IV-C _Data Set_

We employ standard and publicly available data sets to ensure the community can participate. We do not host them directly, however. Instead, MLPerf downloads the data set before LoadGen uses it to run the benchmark. Table I lists the data sets that we selected for each of the benchmarks.

### IV-D _Accuracy Checker_

The LoadGen also has features that ensure the submission system complies with the rules. In addition, it can self-check to determine whether its source code has been modified during the submission process. To facilitate validation, the submitter provides an experimental config file that allows use of non-default LoadGen features. Details are in Section V-B.

## V Submission-System Evaluation

In this section, we describe the submission, review, and reporting process. Participants can submit results to different divisions and categories. All submissions are peer reviewed for validity. Finally, we describe how the results are reported.

### V-A _Result Submissions, Divisions, and Categories_

A result submission contains information about the SUT: performance scores, benchmark code, a system-description file that highlights the SUT’s main configuration characteristics (e.g., accelerator count, CPU count, software release, and memory system), and LoadGen log files detailing the performance and accuracy runs for a set of task and scenario combinations. All this data is uploaded to a public GitHub repository for peer review and validation before release.

MLPerf Inference is a suite of tasks and scenarios that ensures broad coverage, but a submission can contain a subset of them. Many traditional benchmarks, such as SPEC CPU, require submissions for all components. This approach is logical for a general-purpose processor that runs arbitrary code, but ML systems are often highly specialized.

**Divisions.** MLPerf Inference has two divisions for submitting results: closed and open. Participants can send results to either or both, but they must use the same data set.

The closed division enables comparison of different systems. Submitters employ the same models, data sets, and quality targets to ensure comparability across wildly different architectures. This division requires preprocessing, postprocessing, and a model that is equivalent to the reference implementation. It also permits calibration for quantization (using the calibration data set we provide) and prohibits retraining.

The open division fosters innovation in ML systems, algorithms, optimization, and hardware/software co-design. Perticipants must still perform the same ML task, but they may change the model architecture and the quality targets. This division allows arbitrary pre- and postprocessing and arbitrary models, including techniques such as retraining. In general, submissions are directly comparable neither with each other nor with closed submissions. Each open submission must include documentation about how it deviates from the closed division.

**Categories.** Following MLPerf Training, participants classify their submissions into one of three categories on the basis of hardware and software availability: available; preview; and research, development, or other systems (RDO). This categorization helps consumers identify the systems’ maturity and whether they are readily available (for rent or purchase).

### V-B _Result Review_

A challenge of benchmarking inference systems is that many include proprietary and closed-source components, such as inference engines and quantization flows, that make peer review difficult. To accommodate these systems while ensuring reproducible results that are free from common errors, we developed a validation suite to assist with peer review. These validation tools perform experiments that help determine whether a submission complies with the defined rules.

**Accuracy verification.** The purpose of this test is to ensure valid inferences in performance mode. By default, the results that the inference system returns to the LoadGen are not logged and thus are not checked for accuracy. This choice reduces or eliminates processing overhead to allow accurate measurement of the inference system’s performance. In this test, results returned from the SUT to the LoadGen are logged randomly. The log is checked against the log generated in accuracy mode to ensure consistency.

**On-the-fly caching detection.** The LoadGen produces queries by randomly selecting query samples with replacement from the data set, and inference systems may receive queries with duplicate samples. This duplication is likely for high-performance systems that process many samples relative to the data-set size. To represent realistic deployments, the rules prohibit caching of queries and intermediate data. The test has two parts: the first generates queries with unique sample indices, and the second generates queries with duplicate sample indices. It measures performance in each case. The way to detect caching is to determine whether the test with duplicate sample indices runs significantly faster than the test with unique sample indices.

**Alternate-random-seed testing.** Ordinarily, the LoadGen produces queries on the basis of a fixed random seed. Optimizations based on that seed are prohibited. The alternate-random-seed test replaces the official random seed with alternates and measures the resulting performance.

**Custom data sets.** In addition to the LoadGen’s validation features, we use custom data sets to detect result caching. MLPerf Inference validates this behavior by replacing the reference data set with a custom data set. We measure the quality and performance of the system operating on the latter and compare the results with operation on the former.

### V-C _Result Reporting_

MLPerf Inference provides no “summary score.” Benchmarking efforts often elicit a strong desire to distill the capabilities of a complex system to a single number and thereby enable comparison of different systems. But not all ML tasks are equally important for all systems, and the job of weighting some more heavily than others is highly subjective. At best, weighting and summarization are driven by the submitter catering to customer needs, as some systems may be designed for specific ML tasks. For instance, a system may be highly optimized for vision rather than for translation. In such cases, averaging the results across all tasks makes no sense, as the submitter may not be targeting those markets.

## VI Benchmark Assessment

On October 11, we put the inference benchmark to the test. We received from 14 organizations more than 600 submissions in all three categories (available, preview, and RDO) across the closed and open divisions. The results are the most extensive corpus of inference performance data available to the public, covering a range of ML tasks and scenarios, hardware architectures, and software run times. Each has gone through extensive review before receiving approval as a valid MLPerf result. After review, we cleared 595 results as valid. In this section, we assess the closed-division results on the basis of our inference-benchmark objectives:

- •

Pick representative workloads for reproducibility, and allow everyone to access them (Section VI-A).

- •

Identify usage scenarios for realistic evaluation (Section VI-B).

- •

Set permissive rules that allow submitters to showcase both hardware and software capabilities (Sections VI-C and VI-D).

- •

Describe a method that allows the benchmarks to change (Section VI-E).

### VI-A _Task Coverage_

Because we allow submitters to pick any task to evaluate their system’s performance, the distribution of results across tasks can reveal whether those tasks are of interest to ML-system vendors. We analyzed the submissions to determine the overall coverage. Figure 5 shows the breakdown for the tasks and models in the closed division. Although the most popular model was—unsurprisingly—ResNet-50 v1.5, it was just under three times as popular as GNMT, the least popular model. This small spread and the otherwise uniform distribution suggests we selected a representative set of tasks.

Fig. 5: Results from the closed division. The distribution indicates we selected representative workloads for the benchmark’s initial release.

In addition to selecting representative tasks, another goal is to provide vendors with varying quality and performance targets. The ideal ML model may differ with the use case (as Figure 1 shows, a vast range of models can target a given task). Our results reveal that vendors equally supported different models for the same task because each model has unique quality and performance tradeoffs. In the case of object detection, we saw about the same number of submissions for both SSD-MobileNet-v1 and SSD-ResNet-34.

TABLE VI: High coverage of models and scenarios.

|                      | **Single-Stream** | **Multistream** | **Server** | **Offline** |
| -------------------- | ----------------- | --------------- | ---------- | ----------- |
| **GNMT**             | 2                 | 0               | 6          | 11          |
| **MobileNet-v1**     | 18                | 3               | 5          | 11          |
| **ResNet-50 v1.5**   | 19                | 5               | 10         | 20          |
| **SSD-MobileNet-v1** | 8                 | 3               | 5          | 13          |
| **SSD-ResNet-34**    | 4                 | 4               | 7          | 12          |
| **Total**            | **51**            | **15**          | **33**     | **67**      |

### VI-B _Scenario Usage_

We aim to evaluate systems in realistic use cases—a major motivator for the LoadGen and scenarios. To this end, Table VI shows the distribution of results among the various task and scenario combinations. Across all tasks, the single-stream and offline scenarios are the most widely used and are also the easiest to optimize and run. Server and multistream were more complicated and had longer run times because of the QoS requirements and more-numerous queries. GNMT garnered no multistream submissions, possibly because the constant arrival interval is unrealistic in machine translation. Therefore, it was the only model and scenario combination with no submissions.

The realistic MLPerf Inference scenarios are novel and illustrate many important and complex performance considerations that architects face but that studies often overlook. Figure 6 demonstrates that all systems deliver less throughput for the server scenario than for the offline scenario owing to the latency constraint and attendant suboptimal batching. Optimizing for latency is challenging and underappreciated.

Fig. 6: Throughput degradation from server scenario (which has a latency constraint) for 11 arbitrarily chosen systems from the closed division. The server-scenario performance for each model is normalized to the performance of that same model in the offline scenario. A score of 1 corresponds to a model delivering the same throughput for the offline and server scenarios. Some systems, including C, D, I, and J, lack results for certain models because participants need not submit results for all models.

Not all systems handle latency constraints equally well, however. For example, system B loses about 50% or more of its throughput for all three models, while system A loses as much as 40% for NMT, but approximately 10% for the vision models. The throughput-degradation differences may be a result of a hardware architecture optimized for low batch size or more-effective dynamic batching in the inference engine and software stack—or, more likely, a combination of the two. Even with this limited data, one clear implication is that a performance comparison with unconstrained latency has little bearing on a latency-constrained scenario. Therefore, performance analysis should ideally include both.

Additionally, the performance impact of latency constraints varies with network type. Across all five systems with NMT results, the throughput reduction for the server scenario is 39–55%. In contrast, the throughput reduction for ResNet-50 v1.5 varies from 3% to 35% with an average of about 20%, and the average for MobileNet-v1 is under 10%. The vast throughput-reduction differences likely reflect some combination of NMT’s variable text input, more-significant software-stack optimization, and NMT’s more-complex network architecture. A second lesson from this data is that the impact of latency constraints on different models extrapolates poorly. Even among classification models, the average performance loss for ResNet-50 v1.5 is approximately double that of MobileNet-v1.

### VI-C _Processor Types and Software Frameworks_

A variety of platforms can employ ML solutions, from fully general-purpose CPUs to programmable GPUs and DSPs, FPGAs, and fixed-function accelerators. Our results reflect this diversity. Figure 7 shows that the MLPerf Inference submissions covered most hardware categories, indicating our v0.5 benchmark suite and method can evaluate any processor architecture.

Many ML software frameworks accompany the various processor types. Table VII shows the frameworks for benchmarking the hardware platforms. ML software plays a vital role in unleashing the hardware’s performance. Some run times are designed to work with certain hardware types to fully harness their capabilities; employing the hardware without the corresponding framework may still succeed, but the performance may fall short of the hardware’s potential. The table shows that CPUs have the most framework diversity and that TensorFlow has the most architectural variety.

Fig. 7: Results from the closed division. They cover almost every kind of processor architecture—CPUs, GPUs, DSPs, FPGAs, and ASICs.

TABLE VII: Framework versus hardware architecture.

|                     | **ASIC** | **CPU** | **DSP** | **FPGA** | **GPU** |
| ------------------- | -------- | ------- | ------- | -------- | ------- |
| **Arm NN**          |          | X       |         |          | X       |
| **FuriosaAI**       |          |         |         | X        |         |
| **Hailo SDK**       | X        |         |         |          |         |
| **HanGuang AI**     | X        |         |         |          |         |
| **ONNX**            |          | X       |         |          |         |
| **OpenVino**        |          | X       |         |          |         |
| **PyTorch**         |          | X       |         |          |         |
| **SNPE**            |          |         | X       |          |         |
| **Synapse**         | X        |         |         |          |         |
| **TensorFlow**      | X        | X       |         |          | X       |
| **TensorFlow Lite** |          | X       |         |          |         |
| **TensorRT**        |          |         |         |          | X       |

### VI-D _System Diversity_

The submissions cover a broad power and performance range, from mobile and edge devices to cloud computing. The performance delta between the smallest and largest inference systems is four orders of magnitude, or about 10,000$\times$.

Figure 8 shows the results across all tasks and scenarios except for GNMT (MS), which had no submissions. In cases such as the MobileNet-v1 single-stream scenario (SS), ResNet-50 v1.5 (SS), and SSD-MobileNet-v1 offline (O), systems exhibit a large performance difference (100$\times$). Because these models have many applications, the systems that target them cover everything from low-power embedded devices to high-performance servers. GNMT server (S) exhibits much less performance variation among systems.

The broad performance range implies that the tasks we initially selected for MLPerf Inference v0.5 are general enough to represent many use cases and market segments. The wide array of systems also indicates that our method (the LoadGen, metrics, etc.) is widely applicable.

### VI-E _Open Division_

We received 429 results in the less restrictive open division. A few highlights include 4-bit quantization to boost performance, exploration of various models (instead of the reference model) to perform the task, and high throughput under latency bounds tighter than what the closed-division rules stipulate.

We also saw submissions that pushed the limits of mobile-chipset performance. Typically, vendors use one accelerator at a time. We are seeing instances of multiple accelerators working concurrently to deliver high throughput in a multistream scenario—a rarity in conventional mobile situations. Together these results show the open division is encouraging the industry to push system limits.

Fig. 8: Performance for different models in the single-stream (SS), multistream (MS), server (S), and offline (O) scenarios. Scores are relative to the performance of the slowest system for the particular scenario.

## VII Lessons Learned

Over the course of a year we have learned several lessons and identified opportunities for improvement, which we present here.

### VII-A _Models: Breadth vs. Use-Case Depth_

Balancing the breadth of applications (e.g., image recognition, objection detection, and translation) and models (e.g., CNNs and LSTMs) and the depth of the use cases (Table II) is important to industry. We therefore implemented 4 versions of each benchmark, 20 in total. Limited resources and the need for speedy innovation prevented us from including more applications (e.g., speech recognition and recommendation) and models (e.g., Transformers [50], BERT [16], and DLRM [38, 19]), but we aim to add them soon.

### VII-B _Metrics: Latency vs. Throughput_

Latency and throughput are intimately related, and considering them together is crucial: we use latency-bounded throughput (Table III). A system can deliver excellent throughput yet perform poorly when latency constraints arise. For instance, the difference between the offline and server scenarios is that the latter imposes a latency constraint and implements a nonuniform arrival rate. The result is lower throughput because large input batches become more difficult to form. For some systems, the server scenario’s latency constraint reduces performance by as little as 3% (relative to offline); for others, the loss is much greater (50%).

### VII-C _Data Sets: Public vs. Private_

The industry needs larger and better-quality public data sets for ML-system benchmarking. After surveying various industry and academic scenarios, we found for the SSD-large use case a wide spectrum of input-image sizes, ranging roughly from 200x200 to 8 MP. We settled on two resolutions as use-case proxies: small images, where 0.09 MP (300x300) represents mobile and some data-center applications, and large images, where 1.44 MP (1,200x1,200) represents robotics (including autonomous vehicles) and high-end video analytics. In practice, however, SSD-large employs an upscaled (1,200x1,200) COCO data set (Table I), as dictated by the lack of good public detection data sets with large images. Some such data sets exist, but they are less than ideal. ApolloScape [51], for example, contains large images, but it lacks bounding-box annotations and its segmentation annotations omit labels for some object pixels (e.g., when an object has pixels in two or more noncontiguous regions, owing to occlusion). Generating the bounding-box annotations is therefore difficult in these cases. The Berkeley DeepDrive [56] images are lower in resolution (720p). We need more data-set generators to address these issues.

### VII-D _Performance: Modeled vs. Measured_

Although it is common practice, characterizing a network’s computational difficulty on the basis of parameter size or operator count (Figure 1) can be an oversimplification. For example, 10 systems in the offline and server scenarios computed the performance of both SSD-ResNet-34 and SSD-MobileNet-v1. The former requires 175$\times$ more operations per image, but the actual throughput is only 50–60$\times$ less. This consistent 3$\times$ difference between the operation count and the observed performance shows how network structure can affect performance.

### VII-E _Process: Audits and Auditability_

Because submitters can reimplement the reference benchmark to maximize their system’s capabilities, the result-review process (Section V-B) was crucial to ensuring validity and reproducibility. We found about 40 issues in the approximately 180 results from the closed division. We ultimately released only 166 of these results. Issues ranged from failing to meet the quality targets (Table I), latency bounds (Table III), and query requirements (Table V) to inaccurately interpreting the rules. Thanks to the LoadGen’s accuracy checkers (Section IV-D) and submission-checker scripts, we identified many issues automatically. The checkers also reduced the burden so only about three engineers had to comb through the submissions. In summary, since the diversity of options at every level of the ML inference stack is complicated (Figure 2), we found auditing and auditability to be necessary for ensuring result integrity and reproducibility.

## VIII Prior Art in AI/ML Benchmarking

MLPerf strives to incorporate and build on the best aspects of prior work while also including community input.

**AI Benchmark.** AI Benchmark [23] is arguably the first mobile-inference benchmark suite. Its results and leaderboard focus on Android smartphones and only measure latency. The suite provides a summary score, but it fails to explicitly specify quality targets. We aim at a variety of devices (our submissions range from IoT devices to smartphones and edge/server-scale systems) as well as four scenarios per benchmark.

**EEMBC MLMark.** EEMBC MLMark [17] measures the performance and accuracy of embedded inference devices. It also includes image-classification and object-detection tasks, as MLPerf does, but it lacks use-case scenarios. MLMark measures performance at explicit batch sizes, whereas MLPerf allows submitters to choose the best batch sizes for different scenarios. Also, the former imposes no target-quality restrictions, whereas the latter does impose restrictions.

**Fathom.** Fathom [2] provides a suite of models that incorporate several layer types (e.g., convolution, fully connected, and RNN). Still, it focuses on throughput rather than accuracy. Like Fathom, we include a suite of models that comprise various layers. Compared with Fathom, MLPerf provides both PyTorch and TensorFlow reference implementations for optimization, and it introduces a variety of inference scenarios with different performance metrics.

**AI Matrix.** AI Matrix [3] is Alibaba’s AI-accelerator benchmark. It uses microbenchmarks to cover basic operators such as matrix multiplication and convolution, it measures performance for fully connected and other common layers, it includes full models that closely track internal applications, and it offers a synthetic benchmark to match the characteristics of real workloads. MLPerf has a smaller model collection and focuses on simulating scenarios using the LoadGen.

**DeepBench.** Microbenchmarks such as DeepBench [8] measure the library implementation of kernel-level operations (e.g., 5,124$\times$700$\times$2,048 GEMM) that are important for performance in production models. They are useful for efficient development but fail to address the complexity of full models.

**TBD (Training Benchmarks for DNNs).** TBD [57] is a joint project of the University of Toronto and Microsoft Research that focuses on ML training. It provides a wide spectrum of ML models in three frameworks (TensorFlow, MXNet, and CNTK), along with a powerful tool chain for their improvement. It focuses on evaluating GPU performance and only has one full model (Deep Speech 2) that covers inference.

**DAWNBench.** DAWNBench [14] was the first multi-entrant benchmark competition to measure the end-to-end performance of deep-learning systems. It allowed optimizations across model architectures, optimization procedures, software frameworks, and hardware platforms. DAWNBench inspired MLPerf, but we offer more tasks, models, and scenarios.

## IX Conclusion

MLPerf Inference’s core contribution is a comprehensive framework for measuring ML inference performance across a spectrum of use cases. We briefly summarize the three main aspects of inference benchmarking here.

**Performance metrics.** To make fair, apples-to-apples comparisons of AI systems, consensus on performance metrics is critical. We crafted a collection of such metrics: latency, latency-bounded throughput, throughput, and maximum number of inferences per query—all subject to a predefined accuracy target and some likelihood of achieving that target.

Latency or inference-execution time is often the metric that system and architecture designers employ. Instead, we identify latency-bounded throughput as a measure of inference performance in industrial use cases, representing data-center inference processing. Although this metric is common for data-center CPUs, we introduce it for data-center ML accelerators. Prior work often uses throughput or latency; the formulation in this paper reflects more-realistic deployment constraints.

**Accuracy/performance tradeoff.** ML systems often trade off between accuracy and performance. Prior art varies widely concerning acceptable inference-accuracy degradation. We consulted with domain experts from industry and academia to set both the accuracy and the tolerable degradation thresholds for MLPerf Inference, allowing distributed measurement and optimization of results to tune the accuracy/performance tradeoff. This approach standardizes AI-system design and evaluation, and it enables academic and industrial studies, which can now use the accuracy requirements of MLPerf Inference workloads to compare their efforts to industrial implementations and the established accuracy standards.

**Evaluation of AI inference accelerators.** An important contribution of this work is identifying and describing the metrics and inference scenarios (server, single-stream, multistream, and offline) in which AI inference accelerators are useful. An accelerator may stand out in one category while underperforming in another. Such a degradation owes to optimizations such as batching (or the lack thereof), which is use-case dependent. MLPerf introduces batching for three out of the four inference scenarios (server, multistream, and offline) across the five networks, and these scenarios can expose additional optimizations for AI-system development and research.

ML is still evolving. To keep pace with the changes, we established a process to maintain MLPerf [36]. We are updating the ML tasks and models for the next submission round while sticking to the established, fundamental ML-benchmarking method we describe in this paper. Nevertheless, we have much to learn. The MLPerf organization welcomes input and contributions; please visit `https://mlperf.org/get-involved`.

## References

[1] M. Abadi, P. Barham, J. Chen, Z. Chen, A. Davis, J. Dean, M. Devin, S. Ghemawat, G. Irving, M. Isard _et al._, “TensorFlow: A System for Large-Scale Machine Learning,” in _OSDI_, vol. 16, 2016.
[2] R. Adolf, S. Rama, B. Reagen, G.-Y. Wei, and D. Brooks, “Fathom: Reference Workloads for Modern Deep Learning Methods,” in _IEEE International Symposium on Workload Characterization (IISWC)_, 2016.
[3] Alibaba, “Ai matrix.” `https://aimatrix.ai/en-us/`, Alibaba, 2018.
[4] D. Amodei and D. Hernandez, “Ai and compute,” `https://blog.openai.com/ai-and-compute/`, OpenAI, 2018.
[5] Apple, “Core ml: Integrate machine learning models into your app,” `https://developer.apple.com/documentation/coreml`, Apple, 2017.
[6] V. Badrinarayanan, A. Kendall, and R. Cipolla, “Segnet: A deep convolutional encoder-decoder architecture for image segmentation,” _IEEE transactions on pattern analysis and machine intelligence_, vol. 39, no. 12, 2017.
[7] J. Bai, F. Lu, K. Zhang _et al._, “Onnx: Open neural network exchange,” `https://github.com/onnx/onnx`, 2019.
[8] Baidu, “DeepBench: Benchmarking Deep Learning Operations on Different Hardware,” `https://github.com/baidu-research/DeepBench`, 2017.
[9] S. Bianco, R. Cadene, L. Celona, and P. Napoletano, “Benchmark analysis of representative deep neural network architectures,” _IEEE Access_, vol. 6, 2018.
[10] T. Chen, M. Li, Y. Li, M. Lin, N. Wang, M. Wang, T. Xiao, B. Xu, C. Zhang, and Z. Zhang, “Mxnet: A flexible and efficient machine learning library for heterogeneous distributed systems,” _arXiv preprint arXiv:1512.01274_, 2015.
[11] S. Chetlur, C. Woolley, P. Vandermersch, J. Cohen, J. Tran, B. Catanzaro, and E. Shelhamer, “cudnn: Efficient primitives for deep learning,” _CoRR_, vol. abs/1410.0759, 2014. [Online]. Available: `http://arxiv.org/abs/1410.0759`
[12] F. Chollet _et al._, “Keras,” `https://keras.io`, 2015.
[13] F. Chollet, “Xception: Deep learning with depthwise separable convolutions,” in _Proceedings of Conference on Computer Vision and Pattern Recognition_, 2017.
[14] C. Coleman, D. Narayanan, D. Kang, T. Zhao, J. Zhang, L. Nardi, P. Bailis, K. Olukotun, C. Ré, and M. Zaharia, “DAWNBench: An End-to-End Deep Learning Benchmark and Competition,” _NeurIPS ML Systems Workshop_, 2017.
[15] J. Deng, W. Dong, R. Socher, L.-J. Li, K. Li, and L. Fei-Fei, “Imagenet: A large-scale hierarchical image database,” in _2009 IEEE conference on computer vision and pattern recognition_. Ieee, 2009.
[16] J. Devlin, M.-W. Chang, K. Lee, and K. Toutanova, “Bert: Pre-training of deep bidirectional transformers for language understanding,” _arXiv preprint arXiv:1810.04805_, 2018.
[17] EEMBC, “Introducing the eembc mlmark benchmark,” `https://www.eembc.org/mlmark/index.php`, Embedded Microprocessor Benchmark Consortium, 2019.
[18] I. Goodfellow, J. Pouget-Abadie, M. Mirza, B. Xu, D. Warde-Farley, S. Ozair, A. Courville, and Y. Bengio, “Generative adversarial nets,” in _Advances in Neural Information Processing Systems_, 2014.
[19] U. Gupta, X. Wang, M. Naumov, C. Wu, B. Reagen, D. Brooks, B. Cottel, K. M. Hazelwood, B. Jia, H. S. Lee, A. Malevich, D. Mudigere, M. Smelyanskiy, L. Xiong, and X. Zhang, “The architectural implications of facebook’s dnn-based personalized recommendation,” _CoRR_, vol. abs/1906.03109, 2019. [Online]. Available: `http://arxiv.org/abs/1906.03109`
[20] K. He, X. Zhang, S. Ren, and J. Sun, “Deep residual learning for image recognition,” in _Proceedings of Conference on Computer Vision and Pattern Recognition_, 2016.
[21] A. G. Howard, M. Zhu, B. Chen, D. Kalenichenko, W. Wang, T. Weyand, M. Andreetto, and H. Adam, “Mobilenets: Efficient convolutional neural networks for mobile vision applications,” _arXiv preprint arXiv:1704.04861_, 2017.
[22] J. Hu, L. Shen, and G. Sun, “Squeeze-and-excitation networks,” in _Proceedings of Computer Vision and Pattern Recognition_, 2018.
[23] A. Ignatov, R. Timofte, A. Kulik, S. Yang, K. Wang, F. Baum, M. Wu, L. Xu, and L. Van Gool, “Ai benchmark: All about deep learning on smartphones in 2019,” _arXiv preprint arXiv:1910.06663_, 2019.
[24] Intel, “Intel distribution of openvino toolkit,” `https://software.intel.com/en-us/openvino-toolkit`, Intel, 2018.
[25] Intel, “Math kernel library,” `https://software.intel.com/en-us/mkl`, 2018.
[26] Y. Jia, E. Shelhamer, J. Donahue, S. Karayev, J. Long, R. Girshick, S. Guadarrama, and T. Darrell, “Caffe: Convolutional Architecture for Fast Feature Embedding,” in _ACM International Conference on Multimedia_, 2014.
[27] D. Kanter, “Supercomputing 19: Hpc meets machine learning,” `https://www.realworldtech.com/sc19-hpc-meets-machine-learning/`, real world technologies, 11 2019.
[28] D. S. Khudia, P. Basu, and S. Deng, “Open-sourcing fbgemm for state-of-the-art server-side inference,” `https://engineering.fb.com/ml-applications/fbgemm/`, Facebook, 2018.
[29] A. Krizhevsky, I. Sutskever, and G. E. Hinton, “Imagenet classification with deep convolutional neural networks,” in _Advances in Neural Information Processing Systems_, 2012.
[30] J. Lee, N. Chirkov, E. Ignasheva, Y. Pisarchyk, M. Shieh, F. Riccardi, R. Sarokin, A. Kulik, and M. Grundmann, “On-device neural net inference with mobile gpus,” _arXiv preprint arXiv:1907.01989_, 2019.
[31] K. Lee, V. Rao, and W. C. Arnold, “Accelerating facebook’s infrastructure with application-specific hardware,” `https://engineering.fb.com/data-center-engineering/accelerating-infrastructure/`, Facebook, 3 2019.
[32] S. Levine, P. Pastor, A. Krizhevsky, J. Ibarz, and D. Quillen, “Learning hand-eye coordination for robotic grasping with deep learning and large-scale data collection,” _The International Journal of Robotics Research_, vol. 37, no. 4-5, 2018.
[33] T.-Y. Lin, M. Maire, S. Belongie, J. Hays, P. Perona, D. Ramanan, P. Dollár, and C. L. Zitnick, “Microsoft coco: Common objects in context,” in _European conference on computer vision_. Springer, 2014.
[34] W. Liu, D. Anguelov, D. Erhan, C. Szegedy, S. Reed, C.-Y. Fu, and A. C. Berg, “Ssd: Single shot multibox detector,” in _European conference on computer vision_. Springer, 2016.
[35] P. Mattson, C. Cheng, C. Coleman, G. Diamos, P. Micikevicius, D. Patterson, H. Tang, G.-Y. Wei, P. Bailis, V. Bittorf, D. Brooks, D. Chen, D. Dutta, U. Gupta, K. Hazelwood, A. Hock, X. Huang, B. Jia, D. Kang, D. Kanter, N. Kumar, J. Liao, D. Narayanan, T. Oguntebi, G. Pekhimenko, L. Pentecost, V. J. Reddi, T. Robie, T. S. John, C.-J. Wu, L. Xu, C. Young, and M. Zaharia, “Mlperf training benchmark,” _arXiv preprint arXiv:1910.01500_, 2019.
[36] P. Mattson, V. J. Reddi, C. Cheng, C. Coleman, G. Diamos, D. Kanter, P. Micikevicius, D. Patterson, G. Schmuelling, H. Tang _et al._, “Mlperf: An industry standard benchmark suite for machine learning performance,” _IEEE Micro_, vol. 40, no. 2, pp. 8–16, 2020.
[37] MLPerf, “ResNet in TensorFlow,” `https://github.com/mlperf/training/tree/master/image_classification/tensorflow/official`, 2019.
[38] M. Naumov, D. Mudigere, H. M. Shi, J. Huang, N. Sundaraman, J. Park, X. Wang, U. Gupta, C. Wu, A. G. Azzolini, D. Dzhulgakov, A. Mallevich, I. Cherniavskii, Y. Lu, R. Krishnamoorthi, A. Yu, V. Kondratenko, S. Pereira, X. Chen, W. Chen, V. Rao, B. Jia, L. Xiong, and M. Smelyanskiy, “Deep learning recommendation model for personalization and recommendation systems,” _CoRR_, vol. abs/1906.00091, 2019. [Online]. Available: `http://arxiv.org/abs/1906.00091`
[39] NVIDIA, “Nvidia tensorrt: Programmable inference accelerator,” `https://developer.nvidia.com/tensorrt`, NVIDIA.
[40] K. Papineni, S. Roukos, T. Ward, and W.-J. Zhu, “Bleu: a method for automatic evaluation of machine translation,” in _Proceedings of the 40th annual meeting on association for computational linguistics_. Association for Computational Linguistics, 2002.
[41] A. Paszke, S. Gross, S. Chintala, G. Chanan, E. Yang, Z. DeVito, Z. Lin, A. Desmaison, L. Antiga, and A. Lerer, “Automatic differentiation in pytorch,” 2017.
[42] M. Post, “A call for clarity in reporting bleu scores,” _arXiv preprint arXiv:1804.08771_, 2018.
[43] Principled Technologies, “Aixprt community preview,” `https://www.principledtechnologies.com/benchmarkxprt/aixprt/`, 2019.
[44] Qualcomm, “Snapdragon neural processing engine sdk reference guide,” `https://developer.qualcomm.com/docs/snpe/overview.html`, Qualcomm.
[45] M. Sandler, A. Howard, M. Zhu, A. Zhmoginov, and L.-C. Chen, “Mobilenetv2: Inverted residuals and linear bottlenecks,” in _Proceedings of Conference on Computer Vision and Pattern Recognition_, 2018.
[46] F. Seide and A. Agarwal, “Cntk: Microsoft’s open-source deep-learning toolkit,” in _Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining_. ACM, 2016.
[47] A. Tamhane and D. Dunlop, “Statistics and data analysis: from elementary to intermediate,” _Prentice Hall_, 2000.
[48] S. Tang, “Ai-chip,” `https://basicmi.github.io/AI-Chip/`, 2019.
[49] S. Tokui, K. Oono, S. Hido, and J. Clayton, “Chainer: a next-generation open source framework for deep learning,” in _Proceedings of workshop on machine learning systems (LearningSys) in Neural Information Processing Systems (NeurIPS)_, vol. 5, 2015.
[50] A. Vaswani, N. Shazeer, N. Parmar, J. Uszkoreit, L. Jones, A. N. Gomez, Ł. Kaiser, and I. Polosukhin, “Attention is all you need,” in _Advances in Neural Information Processing Systems_, 2017.
[51] P. Wang, X. Huang, X. Cheng, D. Zhou, Q. Geng, and R. Yang, “The apolloscape open dataset for autonomous driving and its application,” _IEEE transactions on pattern analysis and machine intelligence_, 2019.
[52] WMT, “First conference on machine translation,” 2016. [Online]. Available: `http://www.statmt.org/wmt16/`
[53] Y. Wu, M. Schuster, Z. Chen, Q. V. Le, M. Norouzi, W. Macherey, M. Krikun, Y. Cao, Q. Gao, K. Macherey _et al._, “Google’s neural machine translation system: Bridging the gap between human and machine translation,” _arXiv preprint arXiv:1609.08144_, 2016.
[54] S. Xie, R. Girshick, P. Dollár, Z. Tu, and K. He, “Aggregated residual transformations for deep neural networks,” in _Proceedings of Conference on Computer Vision and Pattern Recognition_, 2017.
[55] D. Xu, D. Anguelov, and A. Jain, “Pointfusion: Deep sensor fusion for 3d bounding box estimation,” in _Proceedings of Conference on Computer Vision and Pattern Recognition_, 2018.
[56] F. Yu, W. Xian, Y. Chen, F. Liu, M. Liao, V. Madhavan, and T. Darrell, “Bdd100k: A diverse driving video database with scalable annotation tooling,” _arXiv preprint arXiv:1805.04687_, 2018.
[57] H. Zhu, M. Akrout, B. Zheng, A. Pelegris, A. Jayarajan, A. Phanishayee, B. Schroeder, and G. Pekhimenko, “Benchmarking and analyzing deep neural network training,” in _IEEE International Symposium on Workload Characterization (IISWC)_, 2018.

## Acknowledgements

MLPerf Inference is the work of many individuals from multiple organizations. In this section, we acknowledge all those who helped produce the first set of results or supported the overall benchmark development.

**Alibaba T-Head:** Zhi Cai, Danny Chen, Liang Han, Jimmy He, David Mao, Benjamin Shen, ZhongWei Yao, Kelly Yin, XiaoTao Zai, Xiaohui Zhao, Jesse Zhou, and Guocai Zhu.

**Baidu:** Newsha Ardalani, Ken Church, and Joel Hestness.

**Cadence:** Debajyoti Pal.

**Centaur Technology:** Bryce Arden, Glenn Henry, CJ Holthaus, Kimble Houck, Kyle O’Brien, Parviz Palangpour, Benjamin Seroussi, and Tyler Walker.

**Dell EMC:** Frank Han, Bhavesh Patel, Vilmara Rocio Sanchez, and Rengan Xu.

**dividiti:** Grigori Fursin and Leo Gordon.

**Facebook:** Soumith Chintala, Kim Hazelwood, Bill Jia, and Sean Lee.

**FuriosaAI:** Dongsun Kim and Sol Kim.

**Google:** Michael Banfield, Victor Bittorf, Bo Chen, Dehao Chen, Ke Chen, Chiachen Chou, Sajid Dalvi, Suyog Gupta, Blake Hechtman, Terry Heo, Andrew Howard, Sachin Joglekar, Allan Knies, Naveen Kumar, Cindy Liu, Thai Nguyen, Tayo Oguntebi, Yuechao Pan, Mangpo Phothilimthana, Jue Wang, Shibo Wang, Tao Wang, Qiumin Xu, Cliff Young, Ce Zheng, and Zongwei Zhou.

**Hailo:** Ohad Agami, Mark Grobman, and Tamir Tapuhi.

**Intel:** Md Faijul Amin, Thomas Atta-fosu, Haim Barad, Barak Battash, Amit Bleiweiss, Maor Busidan, Deepak R Canchi, Baishali Chaudhuri, Xi Chen, Elad Cohen, Xu Deng, Pradeep Dubey, Matthew Eckelman, Alex Fradkin, Daniel Franch, Srujana Gattupalli, Xiaogang Gu, Amit Gur, MingXiao Huang, Barak Hurwitz, Ramesh Jaladi, Rohit Kalidindi, Lior Kalman, Manasa Kankanala, Andrey Karpenko, Noam Korem, Evgeny Lazarev, Hongzhen Liu, Guokai Ma, Andrey Malyshev, Manu Prasad Manmanthan, Ekaterina Matrosova, Jerome Mitchell, Arijit Mukhopadhyay, Jitender Patil, Reuven Richman, Rachitha Prem Seelin, Maxim Shevtshov, Avi Shimalkovski, Dan Shirron, Hui Wu, Yong Wu, Ethan Xie, Cong Xu, Feng Yuan, and Eliran Zimmerman.

**MediaTek:** Bing Yu.

**Microsoft:** Scott McKay, Tracy Sharpe, and Changming Sun.

**Myrtle:** Peter Baldwin.

**NVIDIA:** Felix Abecassis, Vikram Anjur, Jeremy Appleyard, Julie Bernauer, Anandi Bharwani, Ritika Borkar, Lee Bushen, Charles Chen, Ethan Cheng, Melissa Collins, Niall Emmart, Michael Fertig, Prashant Gaikwad, Anirban Ghosh, Mitch Harwell, Po-Han Huang, Wenting Jiang, Patrick Judd, Prethvi Kashinkunti, Milind Kulkarni, Garvit Kulshreshta, Jonas Li, Allen Liu, Kai Ma, Alan Menezes, Maxim Milakov, Rick Napier, Brian Nguyen, Ryan Olson, Robert Overman, Jhalak Patel, Brian Pharris, Yujia Qi, Randall Radmer, Supriya Rao, Scott Ricketts, Nuno Santos, Madhumita Sridhara, Markus Tavenrath, Rishi Thakka, Ani Vaidya, KS Venkatraman, Jin Wang, Chris Wilkerson, Eric Work, and Bruce Zhan.

**Politecnico di Milano:** Emanuele Vitali.

**Qualcomm:** Srinivasa Chaitanya Gopireddy, Pradeep Jilagam, Chirag Patel, Harris Teague, and Mike Tremaine.

**Samsung:** Rama Harihara, Jungwook Hong, David Tannenbaum, Simon Waters, and Andy White.

**Stanford University:** Peter Bailis and Matei Zaharia.

**Supermicro:** Srini Bala, Ravi Chintala, Alec Duroy, Raju Penumatcha, Gayatri Pichai, and Sivanagaraju Yarramaneni.

**Unaffiliated:** Michael Gschwind and Justin Sang.

**University of California, Berkeley / Google:** David Patterson.

**Xilinx:** Ziheng Gao, Yiming Hu, Satya Keerthi Chand Kudupudi, Ji Lu, Lu Tian, and Treeman Zheng.
