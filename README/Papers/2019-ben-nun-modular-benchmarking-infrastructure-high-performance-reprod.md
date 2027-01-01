# A Modular Benchmarking Infrastructure for High-Performance and Reproducible Deep Learning

> **Paper metadata**
>
> - **Authors:** Tal Ben-Nun, Maciej Besta, Simon Huber, Alexandros Nikolaos Ziogas, Daniel Peter, Torsten Hoefler
> - **Published:** 2019-01-29
> - **Venue:** arXiv (no publication venue in its registry records)
> - **Identifier:** `arXiv:1901.10183v2`
> - **Source URL:** https://arxiv.org/abs/1901.10183v2
> - **Edition:** arxiv:1901.10183v2
> - **Ingest source:** `README/Papers/pdfs/2019-ben-nun-modular-benchmarking-infrastructure-high-performance-reprod.pdf`
> - **PDF SHA-256:** `c14da248e2f529b678a7248d924aee55da242060a37fbb2509af28e97f372b5b`
> - **HTML SHA-256:** `74e72f6af8b3ea7e21b47e7cff3e189fc42fe4c64e52e0f0bb15dd67febd4cc7`
> - **Evidence Digest:** `11f56193cf1c8bedad87b722a748185ed8ff3cf62beeef04a47fa21b34e7852c`
> - **Ingested:** 2027-01-01
> - **Transcription method:** arxiv-html-to-md.py (exact-version HTML5 AST, gated by check-cleanup.py --mode pdf-html --html-source)

## Related repository material

- **Plan & brief:** [Plan 002 — Verification pipeline](../Plans/002-verification-pipeline-and-ergonomics-plan.md) · [Research brief](../Guides/.briefs/inference-verification-methodology-find-papers-brief.md) — this search collected the paper for its kernel, scheduler or measurement verification method.

---

## Abstract

We introduce Deep500: the first customizable benchmarking infrastructure that enables fair comparison of the plethora of deep learning frameworks, algorithms, libraries, and techniques. The key idea behind Deep500 is its _modular_ design, where deep learning is factorized into four distinct _levels_: operators, network processing, training, and distributed training. Our evaluation illustrates that Deep500 is _customizable_ (enables combining and benchmarking different deep learning codes) and _fair_ (uses carefully selected metrics). Moreover, Deep500 is _fast_ (incurs negligible overheads), _verifiable_ (offers infrastructure to analyze correctness), and _reproducible_. Finally, as the first distributed and reproducible benchmarking system for deep learning, Deep500 provides software infrastructure to utilize the most powerful supercomputers for extreme-scale workloads.

###### Index Terms:

Deep Learning, High-Performance Computing, Benchmarks, Distributed Deep Learning

**Deep500 Code: `https://www.github.com/deep500/deep500`**

## I Introduction

Deep Learning (DL) has transformed the world and is now ubiquitous in areas such as speech recognition, image classification, or autonomous driving [1]. Its central concept is a Deep Neural Network (DNN), a structure modeled after the human brain. Thanks to rigorous training, DNNs are able to solve various problems, previously deemed unsolvable.

Recent years saw an unprecedented growth in the number of approaches, schemes, algorithms, applications, platforms, and frameworks for DL. First, DL computations can aim at inference or training. Second, hardware platforms can vary significantly, including CPUs, GPUs, or FPGAs. Third, operators can be computed using different methods, e.g., im2col [2] or Winograd [3] in convolutions. Next, DL functionalities have been deployed in a variety of frameworks, such as TensorFlow [4] or Caffe [5]. These functionalities may incorporate many parallel and distributed optimizations, such as data, model, and pipeline parallelism. Finally, DL workloads are executed in wildly varying environments, such as mobile phones, multi-GPU clusters, or large-scale supercomputers.

| **System**                                         | Operators |         | Networks |         |         |         | Training |         |         | Dist. Training |         |         |         |
| -------------------------------------------------- | --------- | ------- | -------- | ------- | ------- | ------- | -------- | ------- | ------- | -------------- | ------- | ------- | ------- |
| **System**                                         | **Sta**   | **Cus** | **Def**  | **Eag** | **Com** | **Tra** | **Dat**  | **Opt** | **Cus** | **PS**         | **Dec** | **Asy** | **Cus** |
| **(L) cuDNN**                                      |           |         |          |         |         |         |          |         |         |                |         |         |         |
| **(L) MKL-DNN**                                    |           |         |          |         |         |         |          |         |         |                |         |         |         |
| **(F) TensorFlow [6]**                             |           |         |          |         |         |         |          | UR      |         |                |         |         |         |
| **(F) Caffe, Caffe2${}^{\text{\textdagger}}$ [5]** |           |         |          |         |         |         |          | UR      |         |                |         |         |         |
| **(F) [Py]Torch${}^{\text{\textdagger}}$ [7, 8]**  |           |         |          |         |         |         |          |         |         |                |         |         |         |
| **(F) MXNet [9]**                                  |           |         |          |         |         |         |          | UR      |         |                |         |         |         |
| **(F) CNTK [10]**                                  |           |         |          |         |         |         |          | UR      |         |                |         |         |         |
| **(F) Theano [11]**                                |           |         |          |         |         |         |          |         |         |                |         |         |         |
| **(F) Chainer[MN] [12]**                           |           |         |          |         |         |         |          |         |         |                |         |         |         |
| **(F) Darknet [13]**                               |           |         |          |         |         |         |          |         |         |                |         |         |         |
| **(F) DL4j [14]**                                  |           |         |          |         |         |         |          | UR      |         |                |         |         |         |
| **(F) DSSTNE**                                     |           |         |          |         |         |         |          | UR      |         |                |         |         |         |
| **(F) PaddlePaddle**                               |           |         |          |         |         |         |          | UR      |         |                |         |         |         |
| **(F) TVM [15]**                                   |           |         |          |         |         |         |          |         |         |                |         |         |         |
| **(E) Keras [16]**                                 |           |         |          |         |         |         |          | UR      |         |                |         |         |         |
| **(E) Horovod [17]**                               |           |         |          |         |         |         |          |         |         |                |         |         |         |
| **(E) TensorLayer [4]**                            |           |         |          |         |         |         |          | UR      |         |                |         |         |         |
| **(E) Lasagne**                                    |           |         |          |         |         |         |          | UR      |         |                |         |         |         |
| **(E) TFLearn [18]**                               |           |         |          |         |         |         |          |         |         |                |         |         |         |
| **Integration within** **Deep500 [This work]**     | ^_∗‡_     | ^_∗_    | ^_∗‡_    | ^_∗‡_   |         | ^_∗_    | ^_∗‡_    | ^_∗‡_   | ^_∗_    | ^_∗‡_          | ^_∗‡_   | ^_∗‡_   | ^_∗_    |

TABLE I: **An overview of DL frameworks, related systems that can be integrated within Deep500, and the advantages of such integration**. Each column is a specific feature/functionality; they are explained in more detail in Background (§ II). **Sta**: Standard Operators, **Cus**: Customizable (without full recompilation), **Def**: Deferred Execution Mode, **Eag**: Eager Execution Mode (also called “define-by-run”), **Com**: Network Compilation, **Tra**: Transformable, **Dat**: Dataset Network Integration, **Opt**: Standard Optimizers, **PS**: Parameter Server, **Dec**: Decentralized, **Asy**: Asynchronous SGD, **UR**: Update Rule Optimizers, , , : A given system does offer a given feature, offers a given feature in a limited way, or does not offer it. **(L)**: a library, **(F)**: a framework, **(E)**: a frontend. ${}^{\text{\textdagger}}$Caffe2 and PyTorch exist as a single repository of code, but execute as two separate frameworks. ^_∗_ Deep500 provides an isolated modular abstraction of a given feature. ^*‡*Deep500 provides a reference implementation. Native system support for a category of features: none, partial, full.

This richness of the DL domain raises an important question: **How can one ensure a leveled, fair ground for comparison, competition, and benchmarking in Deep Learning?** The key issue is that, due to the complex nature of DL workloads, there is no single metric by which one DNN or hardware is objectively better than another on all counts. This is an open question and there are multiple proposed metrics (e.g., throughput, time-to-solution), especially for hardware ranking for distributed DL. Thus, it is necessary to design an abstraction that supports these and future potential metrics for DL evaluation. Several benchmarks [19, 20, 21, 22, 23, 24, 25, 20] have been designed for DL, but they are either specialized for a given aspect (e.g., single-layer performance) or perform black-box tests, which hinder verifiability and reproducibility. Since DL is converging in terms of procedures, it is possible to design a white-box abstraction that covers key functionalities of the problem, enabling _arbitrary_ metric measurement and full integration of the different software stacks (see Table I) for benchmarking.

We propose **Deep500**: a white-box benchmarking infrastructure that enables fair analysis and comparison of diverse DL workloads and algorithms. Deep500 is based on the following **five pillars**: ❶ **Customizability**, ❷ **Metrics**, ❸ **Performance**, ❹ **Validation**, and ❺ **Reproducibility**. ❶ “Customizability” indicates that Deep500 enables benchmarking of arbitrary combinations of DL elements, such as various frameworks running on different platforms, and executing custom algorithms. To achieve this, we design Deep500 to be a _meta-framework_ that can be straightforwardly extended to benchmark any DL code. Table I illustrates how various DL frameworks, libraries, and frontends can be integrated in Deep500 to enable easier and faster DL programming. ❷ “Metrics” indicates that Deep500 embraces a complex nature of DL that, unlike benchmarks such as Top500 [26], makes a single number such as FLOPS an insufficient measure. To this end, we propose metrics that consider the accuracy-related aspects of DL (e.g., time required to ensure a specific test-set accuracy) and performance-related issues (e.g., communication volume). ❸ “Performance” means that Deep500 is the first DL benchmarking infrastructure that can be integrated with parallel and distributed DL codes. ❹ “Validation” indicates that Deep500 provides infrastructure to ensure correctness of aspects such as convergence. Finally, Deep500 embraces ❺ “Reproducibility” as specified in recent HPC initiatives [27] to help developing reproducible DL codes.

Table II compares Deep500 to other benchmarking infrastructures with respect to the offered functionalities. Deep500 is the only system that focuses on performance, accuracy, and convergence, while simultaneously offering a wide spectrum of metrics and criteria for benchmarking, enabling customizability of design, and considering a diversity of workloads.

Towards these goals, we contribute:

- •

the identification and analysis of challenges in high-performance reproducible benchmarking of deep learning,

- •

the design and implementation of the **Deep500 Benchmark**, a _meta-framework_ for customizable, fast, validatable, and reproducible benchmarking of _extreme-scale_ DL frameworks, applications, algorithms, and techniques,

- •

extensive evaluation, illustrating that Deep500 ❶ incurs negligible ($<$1%) overheads of benchmarking on top of tested systems, and ❷ vastly reduces development efforts to integrate and benchmark various elements of deep learning.

| **Benchmark**  | Focus    |         |         | Metrics |         |         |          |         |          |         |         |         | Criteria |         |         | Customizability |         |         | DL Workloads |         |         |         |         |        | Remarks                          |
| -------------- | -------- | ------- | ------- | ------- | ------- | ------- | -------- | ------- | -------- | ------- | ------- | ------- | -------- | ------- | ------- | --------------- | ------- | ------- | ------------ | ------- | ------- | ------- | ------- | ------ | -------------------------------- |
| **Benchmark**  | **Perf** | **Con** | **Acc** | **Tim** | **Cos** | **Ene** | **Util** | **Mem** | **Tput** | **Brk** | **Sca** | **Com** | **TTA**  | **FTA** | **Lat** | **Clo**         | **Ope** | **Inf** | **Ops**      | **Img** | **Obj** | **Spe** | **Txt** | **RL** |                                  |
| DeepBench [28] |          |         |         |         |         |         |          |         |          |         |         |         |          |         |         |                 |         |         |              |         |         |         |         |        | Ops: Conv., GEMM, RNN, Allreduce |
| TBD [21]       |          |         |         |         |         |         |          |         |          |         |         |         |          |         |         |                 |         |         |              |         |         |         |         |        | +GANs                            |
| Fathom [22]    |          |         |         |         |         |         |          |         |          |         |         |         |          |         |         |                 |         |         |              |         |         |         |         |        | +Auto-encoders                   |
| DLBS [23]      |          |         |         |         |         |         |          |         |          |         |         |         |          |         |         |                 |         |         |              |         |         |         |         |        |                                  |
| DAWNBench [19] |          |         |         |         |         |         |          |         |          |         |         |         |          |         |         |                 |         |         |              |         |         |         |         |        |                                  |
| Kaggle [24]    |          |         |         |         |         |         |          |         |          |         |         |         |          |         |         |                 |         |         |              |         |         |         |         |        | Varying workloads                |
| ImageNet [25]  |          |         |         |         |         |         |          |         |          |         |         |         |          |         |         |                 |         |         |              |         |         |         |         |        |                                  |
| MLPerf [20]    |          |         |         |         |         |         |          |         |          |         |         |         |          |         |         |                 |         |         |              |         |         |         |         |        |                                  |
| **Deep500**    |          |         |         |         |         |         |          |         |          |         |         |         |          |         |         |                 |         |         |              |         |         |         |         |        |                                  |

TABLE II: **An overview of available DL benchmarks**, focusing on the offered functionalities. **Perf**: Performance, **Con**: Convergence, **Acc**: Accuracy, **Tim**: Time, **Cos**: Cost, **Ene**: Energy, **Util**: Utilization, **Mem**: Memory Footprint, **Tput**: Throughput (Samples per Second), **Brk**: Timing Breakdown, **Sca**: Strong Scaling, **Com**: Communication and Load Balancing, **TTA**: Time to Accuracy, **FTA**: Final Test Accuracy, **Lat**: Latency (Inference), **Clo**: Closed (Fixed) Model Contests, **Ope**: Open Model Contests, **Inf**: Fixed Infrastructure for Benchmarking, **Ops**: Operator Benchmarks, **Img**: Image Processing, **Obj**: Object Detection and Localization, **Spe**: Speech Recognition, **Txt**: Text Processing and Machine Translation, **RL**: Reinforcement Learning Problems, : A given benchmark does offer the feature. : Planned benchmark feature. : A given benchmark does not offer the feature.

## II Background

Fig. 1: Components in Deep Learning

We start with describing background on deep learning.

### II-A _Deep Learning_

We focus on _Deep Learning_ (DL): a subclass of Machine Learning (ML) that uses Deep Neural Networks (DNNs) [1] for approximating certain complex functions. In this paper, we mostly discuss _supervised learning_, but Deep500 can be used to benchmark workloads for other tasks, such as unsupervised and reinforcement learning. A DNN is first _trained_: it is provided with various input data samples in a randomized order to minimize the difference (_loss_) between the obtained and the desired outcome (this difference is computed with some loss function $\ell$). After training, a DNN is used to _infer_ outcomes for given inputs.

Intuitively, a DNN is a composition of multiple functions called _operators_. Operators can range from fully-connected neural networks, through multi-dimensional convolution, to recurrent operators that maintain state. The process of evaluating a given operator for a given input data (referred to as a _sample_) is called _inference_. These operators are organized as a Directed Acyclic Graph (DAG) (Fig. 1, top right).

Formally, for an input dataset $S\subset\left(X\times Y\right)\sim\mathcal{D}$ of labeled samples (sampled from a data distribution $\mathcal{D}$), and a parametric model $f:X\rightarrow Y$ (denoted by $f(w,x)$), the goal is to minimize the _expected loss over the dataset_, i.e., find a _minimizing set of parameters_ $w^{*}=\argmin_{w}\mathbb{E}_{(x,y)}\left[\ell\left(f(w,x),y\right)\right]$, where $\ell$ is a certain norm function for assessing difference.

**Training** To minimize the expected loss, we use algorithms such as Stochastic Gradient Descent (SGD) [29] for training. In SGD, dataset elements are sampled at random in _minibatches_ (data portions) of size $B$; usually $16\leq B\leq 64$k [30]. In training, one iterates over the whole dataset (one such loop iteration is called an _epoch_) multiple times, and modifies minimizing parameters $w^{(t)}$ at iteration $t$ according to the _average_ gradient and possibly historical values of $w$. Algorithm 1 depicts such an SGD optimizer with a weight update rule $U$.

1: **for** $t=0$ **to** $\frac{|S|}{B}\cdot\#epochs$ **do** $\triangleright$ $|S|$: input dataset size

2:    $\vec{x},\vec{y}\leftarrow$ Sample $B$ elements from $S$ $\triangleright$ $\vec{x},\vec{y}$: samples of input data

3:    $w_{mb}\leftarrow w^{(t)}$ $\triangleright$ Load minimizing parameters from iteration $t$

4:    $\vec{z}\leftarrow\ell(w_{mb},\vec{x},\vec{y})$ $\triangleright$ Inference; $\vec{z}$ is a full minibatch.

5:    $g_{mb}\leftarrow\frac{1}{B}\sum_{i=0}^{B}\nabla\ell(w_{mb},\vec{z}_{i})$ $\triangleright$ Backpropagation; $\vec{z}_{i}$ is a sample.

6:    $\Delta w\leftarrow U(g_{mb},w^{(0,\dots,t)},t)$ $\triangleright$ Apply an update rule

7:    $w^{(t+1)}\leftarrow w_{mb}+\Delta w$ $\triangleright$ Store updated minimizing parameters

8: **end** **for**

**Algorithm 1** Minibatch Stochastic Gradient Descent [29]

**Distributed Training** When distributing training among compute nodes, it is common to use data parallelism, i.e., partitioning across minibatches. The gradient average (Algorithm 1, line 5), necessary for descent, becomes a parallel reduction that is performed collectively (_allreduce_ in MPI nomenclature). Data-parallel distributed training can be implemented in one of two general approaches: _decentralized_, using an allreduce operation; or _centralized_, where a (possibly sharded) “parameter server” (PS) governs optimization [31] by receiving individual gradients and broadcasting back new parameters (Algorithm 1, lines 3 and 5–7). Deep500 enables all these distributed schemes while vastly reducing development effort.

### II-B _Frameworks_

Many frameworks for training and inference exist; see Table I. According to GitHub [32], the three most popular DL frameworks are TensorFlow [6], Caffe [5], and PyTorch [7]. We use these three frameworks (except for Caffe, which we replace with Caffe2, an improved Caffe version written by the same authors) as use cases to demonstrate the flexibility of Deep500. Now, the frameworks can differ vastly, ranging from how operators are implemented and how extensible (_Customizable_) the frameworks are; to how DNNs are evaluated and trained. Some frameworks compute operators on-the-fly, i.e., as they are called (_Eager Execution_). Others construct a graph in advance (_Deferred Execution_) and modify it for high-level optimizations (_Transformable_), ahead-of-time _Network Compilation_, or employ _Dataset Integration_ by adding data loading operators to the graph, enabling automatic pipelining of samples to accelerators and distributed storage integration. As for training, most frameworks support the aforementioned _Update Rule_ SGD, but some also provide other optimizers, or enable implementing arbitrary algorithms.

A complete DL framework provides: ❶ operator representation and implementations, ❷ network definition (connections between operators), ❸ schemes for loading datasets and for data augmentation (i.e., increasing variation in samples by perturbing data), ❹ inference and gradient computation, ❺ stochastic optimization (training), and ❻ distributed optimization and communication infrastructure. Elements ❶–❷ are partially standardized by initiatives such as ONNX [33] and NNEF [34] that define portable (up to framework limitations) file formats. Other elements are not standardized at all. Moreover, frameworks do not provide standardized metrics, such as accuracy and performance, which are absolutely necessary for scientific computing purposes, high-performance computing, and reproducibility. Table I illustrates the various DL frameworks, libraries, and frontends, and how Deep500 integrates them through its meta-framework design. These systems can then be analyzed using a set of carefully selected metrics.

### II-C _Benchmarks_

There exist preliminary efforts to benchmark DL and general ML. Table II analyzes the functionalities of these efforts. In general, only Deep500 focuses on performance, accuracy, _and_ convergence, considering the five challenges of large-scale DL benchmarking discussed in the introduction.

### II-D _Data Model and Format_

We use the Open Neural Network Exchange (ONNX) [33] format to store DNNs reproducibly. ONNX provides a binary file format capable of describing an arbitrary DAG and standardizes a list of 118 common operators (as of version 1.3.0) used in DL and in general ML. Many popular frameworks provide and are actively improving interoperability with ONNX. Thus, we select ONNX as the basis of data format for Deep500. To use ONNX for reproducible training and to enable extensibility, we augment the ONNX with additional built-in operators and with support for user-defined operators.

## III Benchmarking Deep Learning: Challenges

We analyze challenges in benchmarking large-scale DL.

### III-A _Motivation_

We first describe motivating example use cases.

Use Case 1

We observe that different frameworks come with significant differences between basic functionalities. For example, we present the initialization of 2D convolution in TensorFlow and CNTK in Listings –. TensorFlow uses 19 parameters while CNTK needs 10. Thus, comparing fairly both frameworks in metrics such as runtime or accuracy is unclear (“Which parameters correspond to each other?”), and for some operators _impossible_ due to implementation differences. Among the factors that vary between frameworks is data layout, which is unclear in the CNTK example. For the case of performance, we use the Adam SGD optimizer [35] as a second example. As TensorFlow provides general tensor operators (using the Eigen linear algebra library), it requires sequentially executing several short operations on the GPU (e.g. subtraction, division) to compute the optimizer update. Conversely, Caffe2 implements a specific “Adam” operator that performs the entire update using a single GPU kernel, drastically reducing invocation and GPU scheduling overheads. This _operation fusion_ in Caffe2 is a common optimization technique, and Deep500 enables straightforward comparison of such TensorFlow and Caffe2 instances, both in an isolated environment and as an integrated part of training over existing datasets. In general, _this use case calls for an infrastructure that enables straightforward invocation of existing and custom implementations, in order to enable simple, maintainable comparison and benchmarking._

⬇

1 `tf``.``layers``.``conv2d``(`

2 `inputs``,``filters``,`

3 `kernel_size``,``strides``,``padding``,`

4 `data_format``,``dilation_rate``,`

5 `activation``,``use_bias``,`

6 `kernel_initializer``,``bias_initializer``,`

7 `kernel_constraint``,``bias_constraint``,`

8 `kernel_regularizer``,`

9 `activity_regularizer``,`

10 `trainable``,``name``,``reuse`

11 `)`

Listing 1: **TensorFlow: 19 parameters** to init 2D convolution.

⬇

1 `cntk``.``layers``.``Convolution2D``(`

2 `filter_shape``,``num_filters``,`

3 `activation``,``init``,`

4 `pad``,``strides``,``bias``,``init_bias``,`

5 `reduction_rank``,``name`

6 `)`

Listing 2: **CNTK: 10 parameters** to init 2D convolution.

Use Case 2

Constructing a complex DNN may be a significant time investment. Yet, today’s DL frameworks do not enable a straightforward use of a network developed in a different framework. For example, networks designed in TensorFlow cannot easily be used in Caffe2 (e.g., due to the aforementioned differences in operators). _One would welcome a system that facilitates porting between different DNN formats, in order to develop DNN-related techniques independently, as well as reuse networks across frameworks._

Use Case 3

No single framework provides all the required functionalities. Thus, one may be interested in extending a selected framework. Unfortunately, this is usually difficult and time-consuming. For example, implementing a second-order optimization, such as Stochastic L-BFGS [36], requires a training loop that is vastly different than that in Algorithm 1, which is the basis of many frameworks. Now, while some frameworks (e.g., TensorFlow) enable the creation of custom training loops (e.g., using optimized tensor operations), the CNTK `Learner` extension does not enable this straightforwardly. _An infrastructure for combining the best of different DL frameworks would be advantageous in such cases._

Use Case 4

Many DL tools are distributed. In such cases, _to ensure scalability and high performance, one needs a system that can benchmark and analyze aspects related to distributed processing, such as the amount of communicated data._

Others

There are many other situations requiring a standard benchmarking platform for DL. They can be pictured by the following example questions: “What is the reduction in communication over the network, when a certain compression scheme is applied in training?”, “How to illustrate performance and power advantages of using a novel ASIC for a particular class of DL workloads?”, “How fast and accurate is a certain provably optimal operator?”, “What is the advantage of using FPGAs for DL training?”, “For a given DL workload, which one of the available machines will perform best?”.

### III-B Challenge 1: Customizability

The first challenge emerging from the above examples is _customizability_: the ability to seamlessly and effortlessly combine different features of different frameworks and still be able to provide fair analysis of their performance and accuracy.

**Deep500 enables customizability and interoperability with various DL codes through its _meta-framework_ design.** By incorporating both Python and C/C++ capabilities, we provide an infrastructure that can be straightforwardly extended to virtually any DL framework or arbitrary operator code.

### III-C Challenge 2: Metrics

Another challenge lies in a proper selection of metrics. On one hand, some metrics may simply be too detailed, for example the number of cache misses in 2D convolution implemented in TensorFlow or Caffe2. Due to the sheer complexity of such frameworks, this metric would probably not provide useful insights in potential performance regressions. On the other hand, other metrics may be too generic, for example simple runtime does not offer any meaningful details and does not relate to accuracy. Thus, one must select metrics that find the right balance between accuracy and genericness.

**In Deep500, we offer carefully selected metrics, considering performance, correctness, and convergence in shared- as well as distributed-memory environments.** ❶ Some metrics can test the performance of both the whole computation and fine-grained elements, for example _latency_ or _overhead_. ❷ Others, such as _accuracy_ or _bias_, assess the quality of a given algorithm, its convergence, and its generalization towards previously-unseen data. ❸ We also combine performance and accuracy (_time-to-accuracy_) to analyze the tradeoffs. ❹ Finally, we propose metrics for the distributed part of DL codes: _communication volume_ and _I/O latency_.

### III-D Challenge 3: Performance and Scalability

Fig. 2: Statistics of using compute nodes in distributed DL [1]

Another unaddressed challenge is the design of distributed benchmarking of DL to ensure high performance and scalability. As DL datasets and training complexity continue to grow, large-scale distributed training is becoming an essential DL component [1] (Fig. 2). Every top competitor in DAWNBench [19] uses multiple multi-GPU nodes, and recently the entire Titan supercomputer (18,000 nodes) was used for a full 24 hours to perform distributed DL via meta-optimization (i.e., where the DNN structure may change) [37]. To deliver high-quality scalable distributed DL codes, one must be able to debug scalability issues, simultaneously preventing negative performance impact coming from the benchmarking infrastructure. Moreover, we need proper techniques to understand such scalability bugs in the context of DL workloads. As we show later (§ V), **the Deep500 benchmarking infrastructure potentially scales to thousands of cores and incurs negligible overheads over native performance**.

### III-E Challenge 4: Validation

A benchmarking infrastructure for DL must allow to _validate_ results with respect to several criteria. As we discuss in § V, **Deep500 offers validation of convergence, correctness, accuracy, and performance**. Validation comes in the form of $\ell_{1},\ell_{2},\ell_{\infty}$ norms, but also in forms of heatmaps, to highlight regions of interest, or repeatability via a map of output variance. In addition, we provide gradient validation through numerical differentiation with similar metrics. We also test optimizers in similar ways, making sure that optimization trajectories do not diverge given the same inputs.

### III-F Challenge 5: Reproducibility

The final challenge in distributed DL benchmarking is the ability to _reproduce_ or at least _interpret_ [27] results. **In Deep500, we ensure these properties by using our interfaces and several careful design decisions**, described in § IV.

Fig. 3: The design of Deep500.

## IV Design and Implementation of Deep500

We now describe the purpose and design of Deep500, addressing the above-discussed challenges. _The core enabler_ in Deep500 is _the modular design_ that groups all the required functionalities into four _levels_: ❶ “Operators”, ❷ “Network Processing”, ❸ “Training”, and ❹ “Distributed Training”. Each level provides relevant abstractions, interfaces, reference implementations, validation procedures, and metrics. We illustrate levels and their relationships in Fig. 1; the full design of the Deep500 meta-framework is shown in Fig. 3.

### IV-A _Intended Purpose and Roles_

The Deep500 meta-framework is a benchmarking environment, and as such it is not meant to be a DL framework that provides optimized implementations of its own. Rather, Deep500 assumes high-performance frameworks exist. By abstracting the high-level aspects of DL (e.g., data loading) in a platform-agnostic manner, Deep500 enables the measurement and development of various metrics (performance, accuracy) in the different contexts of DL and distributed DL.

By taking the white-box approach, the user roles that Deep500 enables can be of a benchmark evaluator, or of an experimental scientist. In the former, one might use Deep500 and the various built-in metrics to choose hardware (or software) that performs best given a target workload. The latter role can use metrics and automatic integration with existing frameworks in order to empirically evaluate new operators, training algorithms, or communication schemes for DL. Since Deep500 provides reference code for nearly every concept, new methods can be validated against existing verified (yet slow) implementations.

Deep500 complements existing DL frameworks in assisting user efforts. DL frameworks and other integrations provide baselines for both performance and convergence, and all a user has to do is implement their own part, reusing the rest of the existing components. In the rest of this paper, we show that such extensions to the algorithms and metrics are simple to implement in a concise manner, and that the incurred overhead on performance is relatively low.

### IV-B _Common Components_

We first describe elements common to all four levels.

**Metrics** Answering

Use Cases 1, 3

and the resulting Challenge 2, Deep500 provides a general-purpose interface _to access and use metrics_. In particular, the `TestMetric` class contains methods to obtain the number of re-runs needed for a selected measurement (e.g., used in ensuring numerical stability), to make or summarize a measurement, and to generate a selected result (e.g., a plot file or a series of numbers).

**Interoperability: DNN Format** To read and write DNNs, we use the ONNX format, and thus need to interoperate with its Python package. As we show in more detail later (§ IV-D), Deep500 _converts the ONNX format to an object-oriented notation for easier interoperability_. To support this, we auto-generate code from the ONNX operator definition files. We also extend ONNX with new operations for computing loss functions and optimization, as well as distributed optimization. Finally, we embrace the ONNX correctness tests. This addresses

Use Case 2

and Challenge 1: customizability and interoperability with various data formats. By using ONNX operators, we also address

Use Case 1

: Since ONNX standardizes a wide range of ML-related operators, Deep500 can be used to construct conforming DNNs between frameworks, such as TensorFlow and CNTK in the example.

**Interoperability: Datasets and Networks** Deep500 can download the MNIST [38], Fashion-MNIST [39], and CIFAR-10/100 [40] datasets on demand, as well as parse ImageNet [25]. Similarly, it facilitates access to DNN architectures (as ONNX files) for LeNet [41], ResNet [42] with varying depths, and Wide ResNet [43]. Facilitating access to various datasets enhances DL programmability and addresses

Use Case 2

.

**Interoperability: Frameworks and Platforms** Deep500 uses its own _descriptors_ for _tensors_ and _devices_ to enable interoperability with frameworks and platforms (

Use Case 1

). Tensor descriptors (`tensordesc`), which are also C Application Binary Interface (ABI) compatible, extend the types given in ONNX by describing the data type in more detail (e.g., allowing bitsets, or including data layout types). These extensions enable each implemented framework to convert types back and forth from Deep500 tensor descriptors. Additionally, we provide extensible Device Descriptors (CPU, GPU, FPGA, etc.), for example used to identify the most advantageous compute device for a specific operator computation, addressing several use cases from “

Others

”.

**Interoperability: Distributed Training** To facilitate distributed training and thus address

Use Case 4

and Challenge 3 (performance and scalability), we use a Python interface with MPI, `mpi4py`, _to link with MPI_, and use OS forking to turn an existing Python application into an MPI-capable one, all while keeping the proper distributed DL semantics w.r.t. dataset sampling and distributed storage, as well as to the DNN model.

### IV-C _Level 0: Operators_

Level 0 enables implementing, computing, and benchmarking individual operators, which are the building blocks of DNNs. An operator’s functionality is general, and spans DNN layers (e.g., convolution) as well as training-related operations (e.g., distributed gradient accumulation).

**Interfaces** Deep500 Level 0 allows to integrate new custom operators with real datasets, networks, or frameworks, without having to implement other operators. For this, we provide the `CustomOperator` interface, available in Python (addressing high-level ML researchers and experimentation) or in C++ (addressing high-performance implementations). `CustomOperator` provides two functions, `forward(inputs)` and `backward(grad_inputs, fwd_inputs, fwd_outputs)`. To support the integration of arbitrary C++ code in existing frameworks and abstractions, we provide a runtime _compilation interface_. The compiler interface is a simple wrapper around CMake, which includes stub templates for each implemented DL framework. These templates include the custom C++ code to create a framework-compatible interface of an operator, which can be seamlessly used in the frameworks, even without the rest of Deep500. Using this abstraction, Deep500 supports both Just-In-Time (JIT) or Ahead-Of-Time (AOT) compilation of operators, enabling flexible benchmarking of high-performance code.

**Example Use Case** Listings – illustrate Deep500’s interoperability with frameworks: they contain an example definition of a custom _median-pooling_ operator in C++ and its straightforward registration as well as compilation for PyTorch.

⬇

1

`template``<``typename``T``>`

2 `class``MedianPooling``:``public``deep500``::``CustomOperator``{`

3 `public``:`

4 **void**`forward``(`**const**`T``*``input``,``T``*``output``)``{``/* Inference code */``}`

5 **void**`backward``(`**const**`T``*``nextop_grad``,`**const**`T``*``fwd_input_tensor``,`

6 **const**`T``*``fwd_output_tensor``,``T``*``input_tensor_grad``)``{`

7 `/* Backpropagation code */``}`

8 `};`

**Operator definition**

9

10

`D500_REGISTER_OP``(``MedianPooling``<``DTYPE``>);``//Register a custom operator`

11 `D500_EXPORTED`**void**`*``create_new_op``(``deep500``::``tensor_t``*``input_descs``,`

12 **int**`ninputs``,``deep500``::``tensor_t``*``output_descs``,`**int**`noutputs``)``{`

13 `//Create the actual operator object.`

14 **return**`new``MedianPooling``<``DTYPE``>(``/* ... */``);`

15 `}`

**Operator registration**

Listing 3: (§ IV-C) Defining a custom operator in Deep500 with C++.

⬇

1 **import**`deep500``as``d5`

2 **from**`deep500``.``frameworks`**import**`pytorch``as``d5pt`

3

# Create an operator descriptor for compilation

**Operator compilation**

4 `opdesc``=``d5``.``compile_custom_cppop``(``’MedianPooling’``,``’mp.cpp’``,`

5 `[``d5``.``tensordesc``(``tf``.``float32``,``[256,``256])],``# Input tensor shapes`

6 `[``d5``.``tensordesc``(``tf``.``float32``,``[128,``128])],``# Output tensor shapes`

7 `additional_definitions``={``’DTYPE’``:``’float’``})`

8

`mycppop``=``d5pt``.``custom_op``(``opdesc``)``# Compiles operator for framework`

Listing 4: (§ IV-C) Using a custom operator in Deep500 with Python.

**Interoperability** When an operator has more than one input or output, supporting a high-performance C++ implementation is complicated. Arrays incur overheads due to dynamic memory management and the code becomes less readable. To solve this issue, Deep500 uses _variable_ arguments in the C++ interface, then exports a C _ABI-compatible_ function (`extern "C"`, containing no defined arguments), and uses Python’s dynamic library invocation interface (`ctypes`) to call the function _with unpacked arguments_. We also automatically convert native tensor types into C pointers, so that _any_ operator is implemented _only once_ for _all_ frameworks.

To support custom C++ operators across frameworks _and_ OSes (Deep500 supports Linux, Windows, and Mac OS), we use CMake. To enable JIT/AOT compilation of operations, we wrap CMake process with a cross-platform Python interface that can accept multiple files for compilation.

Finally, our operator interface allows to convert native operators from frameworks into custom Deep500 operators for use in, e.g., other frameworks, see Listing .

⬇

1 **import**`tensorflow``as``tf`

2 **from**`deep500``.``frameworks`**import**`tensorflow``as``d5tf`

3

# ...Define A, B and C as TensorFlow tensors

**Operator customization**

4 `op``=``d5tf``.``custom_op_from_native``(``tf``.``matmul``,`

5 `[``d5tf``.``desc_from_tensor``(``A``),``d5tf``.``desc_from_tensor``(``B``)],`

6 `[``d5tf``.``desc_from_tensor``(``C``)])`

7

`# Deep500 can now use the operator interface to test ‘op‘`

Listing 5: (§ IV-C) Using a native operator as a custom one in Deep500 (Python).

**Provided Implementations** Deep500 provides reference implementations of all operators required for the DNNs in § IV-B.

**Metrics** One family of the associated metrics are performance per operator, for example wallclock time, FLOPs, or consumed energy. Another family are accuracy per operator: norms (e.g., $\ell_{1},\ell_{2},\ell_{\infty}$), variance in output, and 2D/3D heatmaps.

**Validation** Validation is enabled by two functions. First, `test_forward` tests operator correctness and performance. Second, `test_gradient` uses numerical differentiation (Jacobian matrix evaluation using finite differences) to provide automatic gradient checking, as well as measure the performance of the `backward` method.

Fig. 4: An automatic transformation of an ONNX network to a Deep500 network.

### IV-D _Level 1: Network Processing_

Level 1 is dedicated to the construction, modification, evaluation, and backpropagation of entire neural networks. Deep500 separates the network abstraction from file formats, operators, and training to enable a fair and extensible infrastructure upon which researchers can build their own graph transformations to optimize between operators.

**Interfaces** To represent a DNN, we use two classes: `Network` and `GraphExecutor`. `Network` defines the network structure and exposes a standard graph API that allows to `add` and `remove` nodes/edges, `fetch` node data contents, `feed` nodes with new values, and others. `GraphExecutor` controls the DNN execution. It provides two functions that enable inference and possibly backpropagation: `inference`, and `inference_and_backprop`.

To enable fine-grained measurements and support early exits, graph executors must be able to invoke certain `Event`s at the right time. Events are user-specified “hooks” that are called at certain points during complex actions such as backpropagation and training. An example of an event “hook” is providing an early stopping condition. To enable benchmarking events with a selected metric, the same metric class can extend both the `TestMetric` and `Event` classes.

**Interoperability** While `Network`s can be created manually (node by node), Deep500 also provides a convenient interface to construct networks from ONNX files. This entails a non-trivial processing scheme, depicted in Fig. 4, in which an ONNX graph is first transformed to an intermediate, object-oriented representation. Deep500 then uses the _Visitor design pattern_ to invoke `Network` construction by calling the right functions. An example construction is in Listing .

⬇

1 **class**`TensorflowVisitor``(``d5``.``OnnxBaseVisitor``):`

2 `# ... other definitions ...`

3

**def**`visit_dropout``(``self``,``op``:``d5``.``ops``.``Dropout``,``network``:``TFNetwork``):`

4 `X``=``network``.``fetch_internal_tensor``(``op``.``i_data``)`

5 `ratio``=``op``.``ratio``.``get_value``()`**if**`op``.``ratio`**else**`0.5`

6 `Y``=``tf``.``nn``.``dropout``(``X``,``ratio``)`

7

`network``.``feed_internal_tensor``(``op``.``o_output``,``Y``)`

**Dropout visitor**

8

9

**def**`visit_sub``(``self``,``op``:``d5``.``ops``.``Sub``,``network``:``TFNetwork``):`

10 `A``,``B``=``network``.``fetch_internal_tensors``([``op``.``i_A``,``op``.``i_B``])`

11 `C``=``tf``.``subtract``(``A``,``B``)`

12

`network``.``feed_internal_tensor``(``op``.``o_C``,``C``)`

**Subtraction visitor**

13

14

**def**`visit_mul``(``self``,``op``:``d5``.``ops``.``Mul``,``network``:``TFNetwork``):`

15 `A``,``B``=``network``.``fetch_internal_tensors``([``op``.``i_A``,``op``.``i_B``])`

16 `C``=``tf``.``multiply``(``A``,``B``)`

17

`network``.``feed_internal_tensor``(``op``.``o_C``,``C``)`

**Multiplication visitor**

Listing 6: An example DNN construction using the TensorFlow ONNX visitor.

**Provided Implementations** Deep500 implements a reference `Network` using the `networkx` Python graph library. `GraphExecutor` is implemented by a topological graph sort.

**Metrics** We adapt the metrics from Level 0 to full DNN execution. We also add the `FrameworkOverhead` metric, which measures the overall time for inference and backpropagation and compares it with the sum of running times of individual operators. This evaluates the impact from framework and hardware management (e.g., GPU kernel invocation latency).

**Validation** To validate the accuracy and performance of `Network` and `GraphExecutor`, we provide two functions: `test_executor`, and `test_executor_backprop` for inference and backpropagation, respectively.

Fig. 5: Examples of distributed deep learning schemes ($w^{(x,m)}$ are minimizing parameters in iteration $x$ belonging to agent $m$; see § II-A for more details).

### IV-E _Level 2: Training_

Level 2 of Deep500 implements DNN training.

**Interfaces** The main Level 2 interfaces are `DatasetSampler` and `Optimizer`. First, `DatasetSampler` provides minibatches by sampling a given dataset, and can be extended to test different sampling schemes. For more performance, samplers can be implemented as custom operators in C++ and plugged into a DNN `Network` as native operators. Existing native sampler operators, such as `tf.Dataset` in TensorFlow, can also seamlessly be used. The second main interface, `Optimizer`, uses a `GraphExecutor` and a `DatasetSampler`, and can run any code as the training procedure. We provide two abstractions of SGD optimizers: `UpdateRuleOptimizer`, which runs an update rule akin to $U$ in Algorithm 1, and `ThreeStepOptimizer`, a novel abstraction that facilitates _distributed_ optimization. To facilitate automatic distribution of optimization, we divide `optimizer`’s execution into three steps: ❶ input sampling (Algorithm 1, line 2), ❷ adjusting parameters prior to inference (line 3), and ❸ applying an update rule (line 6).

**Interoperability** Implementing new optimizers in DL frameworks, especially ones that do not conform to simple update rules, is a notoriously hard task. This hinders testing new algorithms with good convergence guarantees [44] or non-SGD methods such as second-order optimization. Additionally, interfacing with datasets is not standardized across frameworks, with varying data augmentation methods, and minibatch sampling being hardcoded into frameworks. Deep500 alleviates these issues with the `ThreeStepOptimizer` interface.

**Example Use Case** Listing  illustrates the _full_ implementation of AcceleGrad, a state-of-the-art DL optimizer [44], using Deep500’s `ThreeStepOptimizer`. It is apparent that the code retains its algorithmic form.

⬇

1 **class**`AcceleGradOptimizer``(``d5``.``ThreeStepOptimizer``):`

2

**def**`new_input``(``self``):`

**New input**

3 `self``.``t``=``self``.``t``+``1`

4 `self``.``alpha_t``=``1`**if**`0``<=``self``.``t``<=``2`**else**`1``/``4``*``(``self``.``t``+``1)`

5

`self``.``tau_t``=``1``/``self``.``alpha_t`

6

7

**def**`prepare_param``(``self``,``param_name``):`

**Adjust parameters**

8 `param``=``self``.``executor``.``network``.``fetch_tensors``([``param_name``])[0]`

9 **if\****not**`self``.``init``:`

10 `self``.``y``[``param_name``]``=``param`

11 `self``.``z``[``param_name``]``=``param`

12 `self``.``squares``[``param_name``]``=``0`

13 `y``=``self``.``y``[``param_name``]`

14 `z``=``self``.``z``[``param_name``]`

15 `new_param``=``self``.``tau_t``*``z``+``(1``-``self``.``tau_t``)``*``y`

16

`self``.``executor``.``network``.``feed_tensor``(``param_name``,``new_param``)`

17

18

**def**`update_rule``(``self``,``grad``,``old_param``,``param_name``):`

19 `squared_grad``=``self``.``squares``[``param_name``]`

20 `squared_grad``+=``self``.``alpha_t``**``2``*``np``.``linalg``.``norm``(``grad``)``**``2`

21 `eta_t``=``2``*``self``.``D``/``np``.``sqrt``(``self``.``G``**``2``+``squared_grad``)`

22 `z_t``=``self``.``z``[``param_name``]`

23 `z_t2``=``z_t``-``self``.``alpha_t``*``eta_t``*``grad`

24 `y_t2``=``old_param``-``eta_t``*``grad`

25 `self``.``z``[``param_name``]``=``z_t2`

26 `self``.``y``[``param_name``]``=``y_t2`

27 `self``.``squares``[``param_name``]``=``squared_grad`

28 `adjusted_lr``=``self``.``lr``/``(``self``.``eps``+``np``.``sqrt``(``squared_grad``))`

29 `self``.``init``=``False`

30

31

**return**`old_param``-``adjusted_lr``*``grad`

**Update rule**

Listing 7: Implementation of AcceleGrad in Deep500.

**Provided Implementations** Deep500 provides many popular optimizers written in Python, such as Gradient Descent with learning rate schedule, momentum, Adam [35], and AdaGrad.

**Metrics** Deep500 provides two main metrics in Level 2: `TrainingAccuracy` (measures the training accuracy at every $k$th step) and `TestAccuracy` (measures the test accuracy at every $k$th epoch). Additionally, dataset samplers can be tested _individually_ by running `test_sampler` with the `DatasetBias` metric, which collects a histogram of sampled elements w.r.t. corresponding labels.

**Validation** First, `test_optimizer` verifies the performance and correctness of _one step_ of the optimizer (ensuring that an optimizer trajectory does not diverge from the Deep500 one). Second, `test_training` tests the convergence, performance, and the related tradeoff of the _overall_ training.

### IV-F _Level 3: Distributed Training_

A _cornerstone feature_ of Deep500 is that _it distributes_ DNN training _with virtually no effort from an API user_. The core enablers are the two class interfaces from Level 2: an update-rule optimizer and a three-step optimizer. The distributed MPI-based optimizer uses these classes to distribute new gradients and parameters before or after executing update rules.

**Interfaces** We provide two interfaces: `DistributedSampler` and `DistributedOptimizer`. The former refers to a potentially distributed data store. The latter refers to a specific subclass of `Optimizer`s from Level 2, which support distributed communication. Still, there are no pre-defined constraints on _how_ and _when_ communication should occur, so this could potentially be a gradient-free optimizer, e.g., employing Genetic Algorithms [45, 37]. The three-step and update-rule optimizers from Level 2 also extend `DistributedOptimizer`, so implementing a custom optimizer based on these methods _automatically grants distribution capabilities_.

**Example Use Case** Testing for cluster-wide performance of different communication and parameter consistency schemes are notoriously hard tasks. In most codes, they require an almost total re-write of the program logic, depend on additional libraries (sometimes entailing _framework recompilation_), and not supported on all platforms, especially supercomputers. Due to the modularity of Deep500, the task is a matter of wrapping an optimizer with the right distributed scheme (Listing ).

⬇

1 `gexec``=``# ... (the definition uses previous levels)`

2 `opt``=``d5ref``.``AdamOptimizer``(``gexec``)`

3 `ds``=``d5ref``.``ShuffleDistributedSampler``(``dataset``,``batch_size``)`

4 `# Collect metrics for different training schemes and topologies`

5 `ref``=``d5``.``test_training``(``d5ref``.``ConsistentDecentralized``(``opt``),``ds``)`

6 `ps``=``d5``.``test_training``(``d5ref``.``ConsistentCentralized``(``opt``),``ds``)`

7 `asgd``=``d5``.``test_training``(``d5ref``.``InconsistentCentralized``(``opt``),``ds``)`

8 `hvd``=``d5``.``test_training``(``d5tf``.``HorovodDistributedOptimizer``(``opt``),``ds``)`

Listing 8: Testing cluster-wide performance of distributed training in Deep500.

**Interoperability** Deep500 also facilitates the construction of new communication methods, topologies, and interfaces. None of these features are natively supported by frameworks. For example, modifying a DNN graph to create pipeline parallelism across processes is impossible automatically in _any_ of the frameworks, but can straightforwardly be done in Deep500.

**Provided Implementations** Deep500 implements different distributed SGD variants. This includes centralized and decentralized optimization (§ II-A), a variant with a globally-consistent model (synchronous SGD) [1], inconsistent model (asynchronous SGD, e.g., HOGWILD [46]), and stale-synchronous SGD, which enables inconsistency in the parameters up to a certain delay. Fig. 5 illustrates possible timelines of each method. These methods are, of course, compatible with all frameworks, as they use the MPI library separately. Listing  illustrates the achieved compatibility using the _full_ implementation of the Consistent Decentralized optimizer.

(a) Convolution Performance (left: violin plot of all kernels, right: box plot of size $N=16$, $C=3$, $H=W=224$, filter size $3\times 3$).

(b) Matrix Multiplication Performance (left: violin plot of all kernels, right: box plot of size $M=K=2560$, $N=64$).

Fig. 6: **Analysis of Deep500 Level 0: Performance of operators implemented with Deep500 and selected frameworks, together with the DeepBench baseline.**

⬇

1 **class**`ConsistentDecentralized``(``DistributedOptimizer``):`

2 `# self.base_optimizer is a ‘ThreeStepOptimizer‘ object`

3 **def**`train``(``self``,``inputs``):`

4 `self``.``base_optimizer``.``new_input``()`

5 **for**`param`**in**`self``.``network``.``get_params``():`

6 `self``.``base_optimizer``.``prepare_param``(``param``)`

7 `output``=``self``.``executor``.``inference_and_backprop``(``inputs``)`

8 `gradients``=``self``.``network``.``gradient``()`

9 **for**`pname``,``grad_name`**in**`gradients``:`

10 `param``,``grad``=``self``.``network``.``fetch_tensors``([``pname``,``grad_name``])`

11 `grad``=``self``.``communication``.``sync_all``(``grad``)`

12 `param``=``self``.``base_optimizer``.``update_rule``(``grad``,``param``,``pname``)`

13 `self``.``network``.``feed_tensor``(``pname``,``param``)`

14 **return**`output`

Listing 9: Consistent Decentralized reference optimizer in Deep500.

As opposed to native distributed optimization, using reference implementations in conjunction with a GPU incurs a synchronous GPU-to-host copy prior to communicating, and vice versa. This could be further improved by custom C++ operators that implement a specialized `forward_cuda` method, e.g., using CUDA-aware MPI or GPUDirect.

**Metrics** We provide two metrics: `CommunicationVolume` and `DatasetLatency`.

**Validation** We reuse the two validation functions from Level 2: `test_optimizer` and `test_training`. However, instead of an `Optimizer` and a `DatasetSampler`, we feed `DistributedOptimizer` and `DistributedSampler` classes.

## V Evaluation

Our key goal in this section is to show that **Deep500 enables detailed, accurate, and customizable benchmarking of DL codes while incurring negligible overheads**.

### V-A _Methodology, Setup, Parameters_

**Neural Networks** Operator dimensions and types for Level 0 tests were collected from the DeepBench [28] low-level benchmark. For convergence tests, we use ResNet-18 and 50 [42]. We use the small datasets MNIST [38] and CIFAR-10 [40], as well as the large-scale Imagenet [25] dataset, where the latter uses JPEG files packed in the `TFRecord` file format.

**Experimental Setup and Architectures** We use the CSCS Piz Daint supercomputer. Each XC50 compute node contains a 12-core HT-enabled Intel Xeon E5-2690 CPU with 64 GiB RAM, and one NVIDIA Tesla P100 GPU. The nodes communicate using Cray’s Aries interconnect.

**Evaluation Methodology** To gather data for the non-distributed experiments (Levels 0–2), we run them 30 times and report median results and nonparametric 95% confidence intervals. We use 32-bit (single precision) floating point values for all DNN parameters and errors.

In all following benchmarks, Deep500 incurs certain overheads caused by additional data copying while conducting measurements and recording the outcomes. We expect that — as with any other benchmarking infrastructure — Deep500 users would switch off unnecessary benchmarking metrics and instrumentation for production runs and other performance-critical scenarios.

### V-B _Level 0: Operators_

We first investigate _performance and accuracy of operators_ implemented with Deep500, PyTorch, TensorFlow, and Caffe2. We also consider NVIDIA _native results_ obtained with DeepBench. DeepBench provides 160 different matrix multiplication sizes and 94 convolution dimensions, typically found in DL workloads. We aggregate the results and present the running time distribution and accuracy of each framework.

We seek to show that **Deep500’s Level 0 is reliable and fast.** Indeed, Fig. 6 shows that for all frameworks, _Deep500 operator runtime differs negligibly (within CIs) from the native frameworks_. Moreover, DeepBench can be used as a baseline for operator runtime (assuming all frameworks are implemented over the same low-level libraries, such as cuDNN), as it only calls a given kernel and outputs the resulting GPU runtime. This is not the case in other frameworks, as they contain management overhead and additional actions, such as copying tensors.

Since convolution and matrix multiplications vary widely in size and runtime, we choose two common problem sizes from DeepBench and present the results in the right-hand side of Figures 6(a) and 6(b). The figures show that DeepBench is indeed faster than all frameworks, and the processing time varies between frameworks, where TensorFlow is the slowest and PyTorch is on average the fastest. The trends in a single example are similar to the overall results, however, TensorFlow and PyTorch over Deep500 are slightly faster than their native counterparts. Upon closer inspection, though, the runtime distributions are statistically indistinguishable.

As for correctness, the median (over the set of problem sizes) of the $\ell_{\infty}$ norms between Deep500 and the frameworks are $\approx$0.0007, $\approx$0.00068, and $\approx$0.00073 for TensorFlow, Caffe2, and PyTorch respectively.

### V-C _Level 1: Networks_

In the Level 1 analysis, we investigate the performance and accuracy benefits of _transforming a DNN convolution_ by splitting input minibatches into smaller micro-batches, as Oyama et al. propose [47]. We apply the transformation on the network _independently of the framework_ by solving an Integer Linear Program (ILP) to maximize performance and preserve memory utilization constraints. The Level 1 code then replaces convolutions with a split, followed by micro-batch convolution and concatenation operations, as illustrated in Fig. 7.

Fig. 7: The illustration of the Microbatch transformation.

We use Deep500 to apply this transformation on both PyTorch and TensorFlow. Before the transformation, PyTorch suffered out-of-memory (OOM) errors for AlexNet [48] for minibatch sizes of 468 or higher. Deep500’s transformation decreases memory requirements, **eliminating OOM issues and enabling PyTorch to process a given dataset** in $\approx$225ms. Yet, the same optimization slows down TensorFlow from $\approx$350ms to $\approx$380ms, because splitting and concatenating nodes in TensorFlow incur additional memory copies. To alleviate this, one could modify the ONNX format to allow _referencing_ sub-tensors instead of copying them.

### V-D _Level 2: Training_

In the Level 2 analysis, _we compare the performance and accuracy of training using TensorFlow, Caffe2, and Deep500 reference optimizers_.

**Optimization Overhead** We first measure the runtime of training in native TensorFlow and using the Deep500 TensorFlow integration. Apart from an instantiation overhead in the first epoch, Deep500 consistently incurs negligible ($<$1%) overhead, where both implementations take $\approx$243ms per epoch.

Fig. 8: The latency of loading various datasets.

**Dataset Latency** In Fig. 8, we measure the latency of loading data from different image processing datasets (`DatasetLatency` metric), which include reading the files, decoding data, and constructing minibatches of size 128. We test different formats (binary, `TFRecord`, POSIX `tar`) on one node and a distributed training setting with 64 nodes. For each dataset, we measure both data loading as well as synthetic data generation. In the left-hand side of the figure (using raw binary files), we see that for small datasets (MNIST, Fashion-MNIST), data loading is faster than allocating and generating synthetic data. This is because the dataset is already stored in memory, and not encoded. In larger datasets, such as CIFAR-10 and 100, new data is occasionally loaded from the filesystem, thus synthetic generation is faster.

For ImageNet, the figure (right-hand side) shows synthetic dataset generation is 2 orders of magnitude faster than loading images, as opposed to the other datasets. The main differences between ImageNet and the aforementioned datasets are the container (`TFRecord`) and image (encoded JPEG) format. To break down the image pipeline latency, we create an ImageNet dataset in a POSIX `tar` container with precomputed indexing (`IndexedTarDataset` in Deep500) and ingest it through two JPEG decoding pipelines (`PIL` and `libjpeg-turbo`). In Table III we see that using the `TFRecord` format and the TensorFlow pipeline is advantageous over the `tar` format. When using the POSIX format, both random file access and JPEG decoding play a role in slowdown. Even though for a single image `libjpeg-turbo` decodes images faster than the TensorFlow native decoder, the ratios between runtime of a minibatch and one image suggest that TensorFlow employs parallel decoding. Additionally, as opposed to the true random image selection in the `tar` format, TensorFlow uses pseudo-shuffling, where a buffer of (10,000) images is loaded into memory once and shuffled internally. This chunk-based loading reduces stochasticity, but, as the table shows, enables pipelining file I/O and in-memory shuffling.

| **Data Type**           | **Time [ms]**     |                 |                |
| ----------------------- | ----------------- | --------------- | -------------- |
|                         | **Indexed `tar`** |                 | **TFRecord**   |
|                         | `PIL`             | `libjpeg-turbo` | Native Decoder |
| 1 image (sequential)    | 10.04             | 2.80            | 7.43           |
| 1 image (shuffled)      | 51.19             | 34.60           | 9.50           |
| 128 images (sequential) | 1,378.34          | 315.18          | 127.02         |
| 128 images (shuffled)   | 6,849.45          | 6,433.72        | 139.13         |

TABLE III: ImageNet decoding latency breakdown (median time).

For the distributed experiment, we test the ImageNet training set sharded to 1024 files (default) vs. 1 large file. In HPC, Parallel File Systems (PFS) generally prefer one segmented file rather than querying strings and inodes. Indeed, the latency of loading one file on a single node is lower than 1024. However, when using 64 nodes, we observe that surprisingly, 1024 files are $\approx$10% faster on Piz Daint. In all cases, the latency of loading a batch can be hidden by pipelining loading with DNN computation, a technique that is standard practice in large-scale ML.

**Convergence** In Fig. 9 and 10, we analyze the _convergence_ of different native optimizers in Caffe2, Deep500, and of AcceleGrad [44], the Deep500 custom Python operator from Listing . While the AcceleGrad algorithm is short and descriptive, it exhibits lower performance than the native Caffe2 optimizers ($\approx$1.6$\times$ slower). This can be attributed to the native Caffe2 weight update kernels, which are written specifically for GPUs. AcceleGrad also achieves comparable accuracy to similar algorithms (e.g., AdaGrad). Furthermore, while Deep500’s Adam, which was directly translated from the original algorithm [35], is $\approx$5$\times$ slower than native, it still achieves high accuracy, even when the framework does not (Fig. 10).

Fig. 9: The analysis of test accuracy vs. epoch number and training loss vs. elapsed time for different optimizers (assuming Caffe2, ResNet-18, CIFAR).

Fig. 10: The analysis of test accuracy vs. epoch number and training loss vs. elapsed time for different frameworks (assuming Adam, ResNet-18, CIFAR).

In an attempt to understand this difference, we test the accuracy of the TensorFlow Adam optimizer on a smaller scale by comparing its trajectory with the Deep500 implementation. Fig. 11 shows the $\ell_{2}$ and $\ell_{\infty}$ norms of the difference between the parameters, illustrating the chaotic divergence of deep learning, now easily visualized by Deep500. We observe that a single step of TensorFlow is faithful to the original algorithm, however, continuing training increases divergence, where some parameters (e.g., fully connected, layers 5,7) diverge faster than others (additive bias, layers 2,4,6,8).

The Deep500 reference optimizers are evidently slower (e.g., Figure 10), as they are unoptimized reference implementations. Here, our primary goal is _not_ to offer tuned competitive codes, but instead to illustrate that Deep500 enables comparison and convergence of a multitude of optimizers.

(a) Divergence for the $\ell_{2}$ norm.

(b) Divergence for the $\ell_{\infty}$ norm.

Fig. 11: The difference (divergence) between DNN weights in the native optimization (Adam on TensorFlow) and the Deep500 Adam optimization (MNIST).

### V-E _Level 3: Distributed Training_

Fig. 12: **Scaling of Level 3: Strong (left) and weak (right) scaling on Piz Daint and ImageNet. Communicated data per node: 0.952 GB (CDSGD), 0.951 GB (SparCML), 0.952 GB (REF-dsgd), 28.573 GB (REF-asgd), 1.904 GB (REF-dpsgd), 1.903 GB (REF-pssgd).**

Finally, we analyze Deep500’s Level 3. _We compare distributed variants of SGD_, including TensorFlow’s native parameter server (TF-PS), Horovod, as well as Deep500 reference implementations of centralized SGD (PSSGD), decentralized (DSGD), decentralized with a neighbor-based communication graph (DPSGD), asynchronous (ASGD), model-averaging (MAVG), DSGD with a Deep500 custom C++/MPI _allreduce_ operator (CDSGD), and the _custom distributed communication_ scheme SparCML [49], written as a custom Deep500 operator. All compared Deep500 implementations are distributed over the TensorFlow graph executor. We use ResNet-50 for strong and weak scaling, and up to 256 compute nodes. We use the `CommunicationVolume` metric in conjunction with mpiP [50] to collect communication statistics.

Fig. 12 (left) presents strong scaling results of the distributed implementations and competitors, compared with two baselines --- TF-PS and Horovod --- both measured using the TensorFlow Benchmark (Footnote 1: https://www.github.com/tensorflow/benchmarks). We use a minibatch size of 1,024 images on 8–64 nodes (since fewer nodes run out of memory and more nodes become ineffective). The figure shows that while _Python distributed optimizers provide reference results for **correctness**_ analysis, _C++ operators can deliver **high-performance**_ necessary for large-scale training, which are on-par with the state-of-the-art (Horovod). In particular, several effects can be seen: ❶ ASGD is centralized but does not use broadcast/gather operations. Consequently, despite being asynchronous, ASGD becomes slower the more worker nodes queue up to communicate. ❷ PSSGD, MAVG, and DSGD all start with similar epoch times, but as nodes increase, the decentralized versions (MAVG, DSGD) prove more efficient. ❸ DSGD written in C++, which uses direct CPU/GPU pointers, scales strongly up to 32 nodes and is almost an order of magnitude faster than its Python counterpart, which undergoes conversions to/from NumPy arrays.

In terms of communication volume, the collected metrics indicate that the reference DSGD and C++ DSGD exhibit the same communication volume, as expected. The number of PSSGD messages, however, scales linearly with the number of nodes. DPSGD communication volume remains constant with respect to the number of nodes, but usually converges slower and to a less accurate result [1]. As for SparCML’s sparse allreduce (183 lines of C++ code), we see that while communication is greatly reduced (up to 2$\times$ on 8 nodes), the running time is still high compared to the DSGD _allreduce_ custom operator (23 lines of code), and increases with the number of participating nodes. This is both due to the reduced vector representation, which becomes denser with increasing nodes [49] (every allreduce step aggregates more sparse vectors with different indices), and due to the time it takes to filter the dense gradient to the sparse representation, which could potentially be optimized by using a CUDA custom operator.

In Fig. 12 (right), we study the weak scaling of the same implementations on 1–256 nodes. The baseline for this test is TF-PS, the default distributed implementation available in TensorFlow. Although simple, the _allreduce_ operator (CDSGD) provides full DSGD, and is able to scale better than the PS architecture and Horovod, as in point ❷ above. This result is also non-trivial, since the parameters are stored on the GPUs, and they are copied automatically using Deep500 for use with MPI. Also observe that the native TensorFlow and Horovod implementations are missing results at 256 nodes. For TF-PS, the application crashed, whereas on Horovod the test ran but produced exploding (infinitely increasing) loss values, which is an indicator of incorrect gradient accumulation.

Overall, the plots show that **using Deep500, comparing multiple communication schemes is as easy as replacing an operator**. Deep500 facilitates the tradeoff analysis between different topologies, operator overhead (e.g., gradient sparsification), and optimizer quality (async. vs. sync. SGD); and enables benchmarking results on large node configurations.

## VI Related Work

Our work touches on various areas. We now discuss related works, briefly summarizing the ones covered in previous sections: DL frameworks in § II-B and Table I, DL data model and format in § II-D, and DL benchmarks in Table II.

**DL Benchmarks** The DL community has recently gained interest in benchmarking DL codes. Example benchmarks are DAWNBench [19], MLPerf [20], or DeepBench [28]; see Table II for a full list and analysis of their functionalities. _Deep500 is the only benchmark that addresses **the five challenges** described in § III: customizability, metrics, performance, validation, and reproducibility_.

**DL Frameworks** There exist many DL frameworks and related libraries as well as frontends [6, 5, 9, 8]. As we illustrate in Table I, none of them offers a full spectrum of functionalities. _Deep500 does not only enable benchmarking of these systems. On top of that – through its meta-framework design – it enables integrating arbitrary elements of the considered DL systems to **combine the best of different DL worlds**_.

**DL Data Formats** Finally, we use and extend the established ONNX DNN format [33] with an object-oriented notation, new operations, and others. Thus, _Deep500 significantly improves interoperability between ONNX and DL frameworks_.

## VII Conclusion

Deep Learning (DL) has become ubiquitous in areas as diverse as speech recognition and autonomous driving. However, it is still unclear how to compare and benchmark the plethora of available DL algorithms and systems, especially in extreme-scale distributed environments.

To answer these questions, we introduce Deep500: a customizable infrastructure that enables detailed, accurate, fast, and fair benchmarking of DL codes. The essence of Deep500 is its _layered and modular_ design that allows to _independently_ extend and benchmark DL procedures related to simple operators, whole neural networks, training schemes, and distributed training. The principles behind this design can be reused to enable interpretable and reproducible benchmarking of extreme-scale codes in domains outside DL.

To ensure the best design decisions for Deep500, we analyze challenges in benchmarking complex and large-scale DL codes. To this end, we identify _five core challenges_: customizability, metrics, performance, validation, and reproducibility. Through extensive evaluation, we illustrate that Deep500 satisfies these challenges. For example, it ensures identical accuracy while offering negligible ($<$1%) performance overheads over native operators or whole DNNs in state-of-the-art DL frameworks, including TensorFlow, PyTorch, and Caffe2.

Finally, we predict that Deep Learning will become a part of computing as important as general dense or sparse linear algebra. Thus, we construct Deep500 such that it can be freely modified to ensure fair benchmarking, produce artifacts for DL papers, provide insightful analyses, and enable effective development of any future DL effort.

## Acknowledgments

We thank Cédric Renggli, Dan Alistarh, Yosuke Oyama, and Kfir Y. Levy for valuable discussions; and Hussein Harake, Colin McMurtrie, and the whole CSCS team granting access to the Greina and Daint machines, and for their excellent technical support. This project has received funding from the European Research Council (ERC) under the European Union’s Horizon 2020 programme (grant agreement DAPP, No. 678880). T.B.N. is supported by the ETH Zurich Postdoctoral Fellowship and Marie Curie Actions for People COFUND program.

## References

[1] T. Ben-Nun and T. Hoefler, “Demystifying parallel and distributed deep learning: An in-depth concurrency analysis,” _arXiv:1802.09941_, 2018.
[2] K. Chellapilla, S. Puri, and P. Simard, “High Performance Convolutional Neural Networks for Document Processing,” in _ICFHR_, 2006.
[3] A. Lavin and S. Gray, “Fast algorithms for convolutional neural networks,” in _CVPR_, 2016.
[4] H. Dong, A. Supratak, L. Mai, F. Liu, A. Oehmichen, S. Yu, and Y. Guo, “Tensorlayer: a versatile library for efficient deep learning development,” in _ACMMM_, 2017.
[5] Y. Jia, E. Shelhamer, J. Donahue, S. Karayev, J. Long, R. Girshick, S. Guadarrama, and T. Darrell, “Caffe: Convolutional architecture for fast feature embedding,” in _ACMMM_, 2014.
[6] M. Abadi, P. Barham, J. Chen, Z. Chen, A. Davis, J. Dean, M. Devin, S. Ghemawat, G. Irving, M. Isard _et al._, “Tensorflow: a system for large-scale machine learning.” in _OSDI_, 2016.
[7] R. Collobert, S. Bengio, and J. Mariéthoz, “Torch: a modular machine learning software library,” Idiap, Tech. Rep., 2002.
[8] A. Paszke, S. Gross, S. Chintala, G. Chanan, E. Yang, Z. DeVito, Z. Lin, A. Desmaison, L. Antiga, and A. Lerer, “Automatic differentiation in PyTorch,” Tech. Rep., 2017.
[9] T. Chen, M. Li, Y. Li, M. Lin, N. Wang, M. Wang, T. Xiao, B. Xu, C. Zhang, and Z. Zhang, “Mxnet: A flexible and efficient machine learning library for heterogeneous distributed systems,” _arXiv:1512.01274_, 2015.
[10] D. Yu, A. Eversole, M. Seltzer, K. Yao, Z. Huang, B. Guenter, O. Kuchaiev, Y. Zhang, F. Seide, H. Wang _et al._, “An introduction to computational networks and the computational network toolkit,” _Microsoft Technical Report MSR-TR-2014–112_, 2014.
[11] J. Bergstra, F. Bastien, O. Breuleux, P. Lamblin, R. Pascanu, O. Delalleau, G. Desjardins, D. Warde-Farley, I. Goodfellow, A. Bergeron _et al._, “Theano: Deep learning on GPUs with Python,” in _NIPS, BigLearning Workshop, Granada, Spain_, 2011.
[12] S. Tokui, K. Oono, S. Hido, and J. Clayton, “Chainer: a next-generation open source framework for deep learning,” in _LearningSys @NIPS_, 2015.
[13] J. Redmon, “Darknet: Open source neural networks in c,” 2013–2018.
[14] D. Team _et al._, “Deeplearning4j: Open-source distributed deep learning for the JVM,” _Apache Software Foundation License_, vol. 2, 2016.
[15] T. Chen, T. Moreau, Z. Jiang, H. Shen, E. Q. Yan, L. Wang, Y. Hu, L. Ceze, C. Guestrin, and A. Krishnamurthy, “TVM: end-to-end optimization stack for deep learning,” _arXiv:1802.04799_, 2018.
[16] F. Chollet, “Keras,” 2015.
[17] A. Sergeev and M. Del Balso, “Horovod: fast and easy distributed deep learning in tensorflow,” _arXiv:1802.05799_, 2018.
[18] A. Damien and Others, “Tflearn,” 2016.
[19] C. Coleman, D. Narayanan, D. Kang, T. Zhao, J. Zhang, L. Nardi, P. Bailis, K. Olukotun, C. Ré, and M. Zaharia, “Dawnbench: An end-to-end deep learning benchmark and competition,” _ML Systems Workshop @ NIPS_, 2017.
[20] MLPerf, “A broad ML benchmark suite,” 2018. [Online]. Available: `https://www.mlperf.org`
[21] H. Zhu, M. Akrout, B. Zheng, A. Pelegris, A. Phanishayee, B. Schroeder, and G. Pekhimenko, “Tbd: Benchmarking and analyzing deep neural network training.” IISWC, 2018.
[22] R. Adolf, S. Rama, B. Reagen, G. Wei, and D. M. Brooks, “Fathom: Reference workloads for modern deep learning methods,” _arXiv:1608.06581_, 2016.
[23] HPE, “Deep learning benchmarking suite,” 2018. [Online]. Available: `https://developer.hpe.com/platform/hpe-deep-learning-cookbook/home`
[24] Kaggle, “Data science competition repository,” 2018. [Online]. Available: `https://www.kaggle.com`
[25] J. Deng, W. Dong, R. Socher, L.-J. Li, K. Li, and L. Fei-Fei, “ImageNet: A Large-Scale Hierarchical Image Database,” in _CVPR_, 2009.
[26] J. J. Dongarra _et al._, “Top500 supercomputer sites,” 1994.
[27] T. Hoefler and R. Belli, “Scientific benchmarking of parallel computing systems,” in _SC_, 2015.
[28] B. Research, “Deepbench: Benchmarking deep learning operations on different hardware,” 2018. [Online]. Available: `https://github.com/baidu-research/DeepBench`
[29] H. Robbins and S. Monro, “A stochastic approximation method,” _The Annals of Mathematical Statistics_, 1951.
[30] X. Jia, S. Song, W. He, Y. Wang, H. Rong, F. Zhou, L. Xie, Z. Guo, Y. Yang, L. Yu, T. Chen, G. Hu, S. Shi, and X. Chu, “Highly scalable deep learning training system with mixed-precision: Training imagenet in four minutes,” 2018.
[31] J. Dean, G. Corrado, R. Monga, K. Chen, M. Devin, M. Mao, A. Senior, P. Tucker, K. Yang, Q. V. Le _et al._, “Large scale distributed deep networks,” in _Advances in neural information processing systems_, 2012.
[32] GitHub, “Deep learning repositories on github,” 2018. [Online]. Available: `https://github.com/topics/deep-learning`
[33] Open Neural Network Exchange, “Onnx github repository,” 2018. [Online]. Available: `https://www.github.com/onnx`
[34] Khronos Group, “Neural Network Exchange Format,” 2018.
[35] D. P. Kingma and J. Ba, “Adam: A method for stochastic optimization,” in _ICLR_, 2015.
[36] P. Moritz, R. Nishihara, and M. I. Jordan, “A linearly-convergent stochastic l-bfgs algorithm,” in _ICAIS_, 2016.
[37] S. R. Young, D. C. Rose, T. Johnston, W. T. Heller, T. P. Karnowski, T. E. Potok, R. M. Patton, G. Perdue, and J. Miller, “Evolving deep networks using hpc,” ser. MLHPC’17, 2017.
[38] Y. LeCun and C. Cortes, “The MNIST database of handwritten digits,” 1998.
[39] H. Xiao, K. Rasul, and R. Vollgraf. (2017) Fashion-mnist: a novel image dataset for benchmarking machine learning algorithms.
[40] A. Krizhevsky, “Learning multiple layers of features from tiny images,” Master’s thesis, 2009.
[41] Y. LeCun, L. Bottou, Y. Bengio, and P. Haffner, “Gradient-based learning applied to document recognition,” _Proc. IEEE_, 1998.
[42] K. He, X. Zhang, S. Ren, and J. Sun, “Deep residual learning for image recognition,” in _CVPR_, 2016.
[43] S. Zagoruyko and N. Komodakis, “Wide residual networks,” _arXiv:1605.07146_, 2016.
[44] K. Y. Levy, A. Yurtsever, and V. Cevher, “Online adaptive methods, universality and acceleration,” _arXiv:1809.02864_, 2018.
[45] E. Real, A. Aggarwal, Y. Huang, and Q. V. Le, “Regularized Evolution for Image Classifier Architecture Search,” 2018.
[46] B. Recht, C. Re, S. Wright, and F. Niu, “Hogwild: A lock-free approach to parallelizing stochastic gradient descent,” in _NIPS_, 2011.
[47] Y. Oyama, T. Ben-Nun, T. Hoefler, and S. Matsuoka, “Accelerating deep learning frameworks with micro-batches,” in _IEEE International Conference on Cluster Computing (CLUSTER)_, 2018.
[48] A. Krizhevsky, I. Sutskever, and G. Hinton, “Imagenet classification with deep convolutional neural networks,” in _Advances in Neural Information Processing Systems 25_, 2012, pp. 1097–1105.
[49] C. Renggli, D. Alistarh, and T. Hoefler, “Sparcml: High-performance sparse communication for machine learning,” _arXiv:1802.08021_, 2018.
[50] J. S. Vetter and M. O. McCracken, “Statistical scalability analysis of communication operations in distributed applications,” in _Proceedings of the Eighth ACM SIGPLAN Symposium on Principles and Practices of Parallel Programming_, ser. PPoPP ’01. New York, NY, USA: ACM, 2001, pp. 123–132.
