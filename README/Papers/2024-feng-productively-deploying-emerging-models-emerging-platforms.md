# Productively Deploying Emerging Models on Emerging Platforms: A Top-Down Approach for Testing and Debugging

> **Paper metadata**
>
> - **Authors:** Siyuan Feng, Jiawei Liu, Ruihang Lai, Charlie F. Ruan, Yong Yu, Lingming Zhang, Tianqi Chen
> - **Published:** 2024-04-14
> - **Venue:** arXiv (no publication venue in its registry records)
> - **Identifier:** `arXiv:2404.09151v3`
> - **Source URL:** https://arxiv.org/abs/2404.09151v3
> - **Edition:** arxiv:2404.09151v3
> - **Ingest source:** `README/Papers/pdfs/2024-feng-productively-deploying-emerging-models-emerging-platforms.pdf`
> - **PDF SHA-256:** `cfcf1af56987d2d1b66763059ad9e3bbc626cbb360ebe7f4115c932d2fd3786c`
> - **Evidence Digest:** `7257abbc2acafdc3714614d88ab49dff1645cebbab4a24ca825956963416f36e`
> - **Ingested:** 2027-01-01
> - **Transcription method:** pymupdf4llm + clean-pdf-http.py (accounts/fireworks/routers/deepseek-v4p1-flash-1214-ultrafast, gated by check-cleanup.py)

## Related repository material

- **Papers:** [NNSmith: Generating Diverse and Valid Test Cases for Deep Learning Compilers](./2022-liu-nnsmith-generating-diverse-valid-test-cases.md) — cited in references (DOI 10.1145/3575693.3575707)
- **Papers:** [DocTer: Documentation Guided Fuzzing for Testing Deep Learning API Functions](./2021-xie-docter-documentation-guided-fuzzing-testing-deep.md) — cited in references (DOI 10.1145/3533767.3534220)

- **Plan & brief:** [Plan 002 — Verification pipeline](../Plans/002-verification-pipeline-and-ergonomics-plan.md) · [Research brief](../Guides/.briefs/inference-verification-methodology-find-papers-brief.md) — this search collected the paper for its kernel, scheduler or measurement verification method.

---

# Productively Deploying Emerging Models on Emerging Platforms: A Top-Down Approach for Testing and Debugging

SIYUAN FENG<sup>_★_</sup>, Shanghai Jiao Tong University, China
JIAWEI LIU<sup>_★_</sup>, University of Illinois Urbana-Champaign, USA
RUIHANG LAI, Carnegie Mellon University, USA
CHARLIE F. RUAN, Carnegie Mellon University, USA
YONG YU, Shanghai Jiao Tong University, China
LINGMING ZHANG, University of Illinois Urbana-Champaign, USA
TIANQI CHEN, Carnegie Mellon University, USA

While existing machine learning (ML) frameworks focus on established platforms, like running CUDA on server-grade GPUs, there have been growing demands to enable emerging AI applications in a broader set of scenarios, such as running Large Language Models (LLMs) within browsers and mobile phones. However, deploying emerging models on new platforms (such as Metal and WebGPU) presents significant software engineering challenges due to rapid model evolution and limited tooling and practices for these platforms.

Previous practice for ML model deployment often follows a bottom-up fashion, where engineers first implement individual required operators and then put them together. However, this traditional development approach fails to meet the productivity requirements when deploying emerging ML applications, with the testing and debugging part as a bottleneck. To this end, we introduce TapML, a top-down approach designed to streamline model deployment on diverse platforms. While the traditional bottom-up approach requires crafting manual tests, TapML automatically creates high-quality, realistic test data through operator-wise test carving. Furthermore, TapML uses a migration-based strategy to gradually offload model implementation from the mature source platform to the target platform, minimizing the debugging scope of compound errors.

TapML has been used as the default development method in the MLC-LLM project to deploy emerging ML models. In the past two years, TapML has accelerated the deployment of 105 emerging models in 27 model architectures across 5 emerging platforms. We show that TapML effectively boosts developer productivity while ensuring the quality of deployed models. Furthermore, we summarize comprehensive case studies from our real-world development, offering best practices for developing emerging ML systems.

Additional Key Words and Phrases: Developer Productivity, Software Testing, Machine Learning Systems

# 1 INTRODUCTION

With the recent interest in generative AI, such as Large Language Models (LLMs), major organizations have been releasing and deploying various powerful models. These emerging models have been empowering various emerging applications such as art generation, coding assistance, and autonomous agents for computer use [5]. Meanwhile, these models of billions of parameters are computationally expensive yet can be served under various computing scenarios. As such, the silicon industry has been continually expanding the boundaries of what is computationally possible, by innovating their computing platforms based on efficient accelerators such as GPU, TPU [27], and LPU [2].

From a software development perspective, deploying machine learning (ML) models is engineering-intensive. Because there is a huge gap in mapping high-level ML mathematics to low-level machine

> _★_ Equal contribution.

Authors’ addresses: Siyuan Feng, Shanghai Jiao Tong University, China, hzfengsy@sjtu.edu.cn; Jiawei Liu, University of Illinois Urbana-Champaign, USA, jiawei6@illinois.edu; Ruihang Lai, Carnegie Mellon University, USA, ruihangl@andrew.cmu.edu; Charlie F. Ruan, Carnegie Mellon University, USA, cfruan@andrew.cmu.edu; Yong Yu, Shanghai Jiao Tong University, China, yyu@apex.sjtu.edu.cn; Lingming Zhang, University of Illinois Urbana-Champaign, USA, lingming@illinois.edu; Tianqi Chen, Carnegie Mellon University, USA, tqchen@cmu.edu.

Fig. 1. Bottom-up _v.s._ Top-down approaches to emerging ML system development

executables, substantial efforts have been made to develop optimized inference engines [13, 43, 47] to serve ML models efficiently. Specifically, these frameworks deploy a given trained model by overloading its computation ( _e.g.,_ operators and sub-graphs) using platform-optimized native kernel<sup>1</sup> functions ( _e.g.,_ implemented in CUDA/C). Such kernel functions can be either manually crafted in a platform-native programming language ( _e.g.,_ CUDA) or automatically generated by ML compilers [13, 30, 55]. Crafting new operator kernels or building a complicated compiler to generate kernels requires extensive efforts from domain experts. Therefore, existing ML frameworks focus on supporting and optimizing a limited set of mainstream platforms such as the CPU and CUDA platforms, leaving other emerging platforms under-supported.

The models behind these emerging AI applications do not only run on CUDA functions and NVIDIA servers. Expanding the computing diversity in serving ML models can unlock a broader range of applications and features. For example, serving LLMs within browsers via the WebGPU [15] platform allows for local web agents without compromising data privacy. Likewise, the new “Siri” based on Apple Intelligence [25] depends on the neural processing unit to drive energy-efficient on-device machine learning. These examples highlight the growing trend of diversifying computation platforms to support next-generation models and applications.

Deploying ML models is hard, and deploying emerging ML models on emerging platforms presents an even greater software development challenge. Beyond implementing the corresponding operators, significant time and energy are required for testing and debugging both individual operators and the whole end-to-end model. To this end, our work focuses on studying and enhancing the productivity of workflows that support these emerging models. We begin by explaining the current model deployment practices, followed by a demonstration of our solution. **Current practice: bottom-up deployment.** The existing practice of model deployment naturally follows a _bottom-up_ pipeline, shown in the top half of Figure 1: _(i) “Bottom”:_ Developers analyze and implement the missing operator implementations that are required to serve the under-deployment model on the target platform efficiently; and _(ii) “Up”:_ developers attempt to serve the model using the target-platform operator implementations and test it using end-to-end samples and benchmarks.

> 1 _Kernels_ in our paper refers to low-level functions that implement the computation of an operator or fused-computation of a sub-group of operators ( _e.g.,_ implementing convolution plus ReLU in one function). For clarity, the subsequent discussion assumes one kernel corresponds to one operator and uses both terms interchangeably.

However, such a strategy presents challenges in both testing and debugging. In the “bottom” phase, developers typically construct synthetic inputs, resulting in test insufficiency in both quality and quantity, due to the synthetic and unscalable nature of manual testing. Meanwhile, deferring model-wise testing after kernel-wise testing can lead to debugging disasters: When numerical inaccuracy occurs in the integral model testing, fault localization becomes challenging. The error could come from inaccuracy caused by faulty single-operator implementations or propagated precision errors due to the co-functioning of multiple operators. As such, troubleshooting in the large operator space can bring significant mental burdens, slowing down the development process.

We argue that productive deployments of emerging ML require innovations in software methodologies and toolings. As such, we introduce TapML, a _top-down_ approach for testing and debugging the deployment of emerging ML systems.

**Our top-down & incremental practice.** The bottom half of Figure 1 illustrates the workflow of TapML. First, we perform test carving on the model’s source platform ( _i.e.,_ already supported mature platforms such as CUDA) by running the model with real-world inputs ( _e.g.,_ meaningful sentences and images). During the model execution, we automatically instrument intermediate inputs/outputs as test cases to be used for testing operator implementations on the target platform ( _i.e.,_ the emerging platform to deploy the model). Next, developers support the under-deployed model on the target platform by regarding it as a platform migration task. The migration process starts by serving the compute graph of the model entirely on its source platform ( _e.g.,_ CUDA). Each time, we implement one operator for the target platform, test it, and update the hybrid compute graph, until the whole graph entirely runs on the target platform. Specifically, we test each target-platform operator in two steps: _(i)_ test the standalone operator implementation using carved test cases; and _(ii)_ test the end-to-end model via an operator offloading mechanism, _i.e.,_ replacing the corresponding source-platform implementation with target-platform implementation in the flow of computation. Such a flow provides an error isolation mechanism where a test failure must be introduced by the operator newly implemented on the target platform. As such, developers can quickly localize the error in a small scope and eagerly debug it while the development context is still fresh. Additionally, emerging platforms typically lack robust developer utilities to support our methodology. Therefore, tooling-wise TapML builds a universal runtime that unifies cross-platform data communication and function calling, which can support hybrid computation graphs during migration and simplifies the testing and debugging on the emerging platform.

We summarize our main contributions as follows:

- **Dimension:** While the optimization and abstraction for ML computation have been well studied in the past decade, we look at the productivity challenge for deploying emerging ML and address this challenge by advancing the software development approach.

- **Methodology:** We propose TapML, a _top-down_ approach to deploying emerging ML on emerging platforms. While the traditional _bottom-up_ scheme suffers from coarse-grained troubleshooting, TapML automates unit testing by carving tests from executions in mature platforms and adopts a migration-based approach to gradually offload the computation from the source platform to the target platform via our universal runtime.

- **Implementation:** We implemented a universal runtime to facilitate the practice of the TapML methodology. Our universal runtime currently supports 5 platforms.

- **Study:** TapML has been used as the testing and debugging method behind the MLC-LLM project [39]. Within two years of efforts, we have been applying TapML to deploy 105 emerging models on 5 novel platforms. Based on these experiences, we case study the use of TapML and interesting troubleshooting experiences to facilitate the future development of emerging ML systems.

## 2 CHALLENGES

In this section, we discuss the main challenges in deploying emerging ML systems and why a bottom-up development methodology can be largely optimized.

## 2.1 Motivating Example

Consider the deployment of a Llama model [56] in a browser environment through the WebGPU platform. ML engineers typically approach this deployment in a bottom-up fashion:

- (1) **Operator analysis:** The very first step is to analyze the model’s operator structure. Models like Llama include complex operators such as embeddings, multi-head attention, root-mean-square layer normalization, and matrix multiplications. In reality, the required implementations can become intricate due to efficiency demands; for instance, matrix multiplication alone may require dozens of specialized variants tailored to scenarios like query-key-value (QKV) and feedforward layers.

- (2) **Operator implementation:** Once the necessary operators are identified, engineers implement their computational logic on the WebGPU platform using WebGPU Shading Language (WGSL). The computation logic is often inferred from academic papers, online documents, and existing implementations from other platforms.

- (3) **Operator-wise testing & debugging:** Each operator implemented in WGSL undergoes targeted testing. Engineers craft test cases according to the operator’s semantics and validate the operator’s accuracy by running these tests across browser platforms with WebGPU support ( _e.g.,_ Chrome and Safari). Per the testing results, they debug the operator implementation until all tests pass before moving to other operators.

- (4) **Model-wise testing:** After implementing all operators in WGSL, engineers attempt to reproduce full model execution in the browser by scheduling these WGSL functions according to the model’s data flow. Specifically, for language models like Llama, developers test them by gathering prompts ( _e.g.,_ from open datasets or developer customization) and observing the output coherence and corresponding metrics. Sometimes, even when individual operators pass, model-wise validation may reveal issues<sup>2</sup> . Common model-wise errors include faulty operator implementation due to insufficient operator-wise testing, accumulated inaccuracies when propagating data across multiple operators, and even platform bugs ( _e.g.,_ miscompilation or runtime errors), making debugging especially challenging.

In the follow-up subsections, we discuss the inherent limitations of the traditional bottom-up development pipeline.

## 2.2 Test Insufficiency

Complex systems such as ML frameworks require extensive testing to ensure their reliability. For example, 40-42% of the Python and C++ source code of PyTorch [47] and TVM [13] are testing code, as of Q3 2024. While ML frameworks developed comprehensive tests to exercise implementations on mature platforms, setting up emerging models on emerging platforms often suffers from low test coverage due to limited tests and constrained timelines. Meanwhile, manually curating high-quality test cases is labor-intensive for developers. For instance, the WebGPU backend of TensorFlow.js [22] is implemented in 19,530 lines of code, with only 3,549 lines of code attributed to testing. Specifically, most testing codes are dominated by a few common operators such as matrix multiplication and convolution. Furthermore, directly migrating tests from one platform to another is also challenging due to inconsistency in API granularity, interface compatibility, and supported data types.

> 2For example, real-world inputs may easily trigger activations ( _e.g.,_ ReLU) that manual inputs cannot trigger.

```
1:  t('x=[3,3,2] f=[2,2,2,1] s=1 d=1 p=valid', async () => {
2:   const pad = 'valid';
3:   const stride = 1;
4:   const x = tf.tensor3d(
5:     [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 20, 30, 40, 50, 60, 70, 80, 90],
6:     [3, 3, 2]);
7:   const w = tf.tensor4d([.1, .2, .3, .4, .5, .6, .7, .8], [2, 2, 2, 1]);
8:   const result = tf.conv2d(x, w, stride, pad);
9:   const resultData = await result.data();
10:
11:  expect(result.shape).toEqual([2, 2, 1]); // 🔍Check shape equivalence
12:  test_util.expectArraysClose(             // 🔍Check value equivalence
13:    resultData, new Float32Array([25.6, 53.5, 157.0, 220.9]));
14: });
```

Fig. 2. Sample unit test in TensorFlow.js.

Figure 2 exemplifies a test case for conv2d in TensorFlow.js. Developers craft the test case by specifying operator attributes (Lines 2-3), input data (Lines 4-7), and the oracle, including the expected output shape (Line 11) and output values (Lines 12-13). It is worth noting from Lines 4-7 that the test inputs are rather synthetic, given the apparent value orders in x and w. Such simplistic test inputs may not represent the distribution of inputs derived from real-world user-given data, whose precision deserves more attention.

## 2.3 Obscure Precision Bugs

Result inconsistency is one of the most challenging and harmful bug symptoms in software engineering. Compared to other fail-stop bugs such as program crashes, debugging result inconsistency is extremely hard as it only presents the error in the final result without associating the intermediate step that introduces the error. Unfortunately, such types of errors can be common in ML due to its heavy use of arithmetic computation (_i.e.,_ few operators can trigger crashes) and floating-point numbers. For example, we found the calculation 1035 − 1031 in float16 erroneously leads to a result of 5 on the Qualcomm Hexagon backend.

Furthermore, despite passing operator-wise testing, result inconsistency bugs can still happen and can be even more challenging to debug in the end-to-end model execution. This is because emerging models have increasing complexity and size and incorporate a greater number of operators of various data types. Therefore, the cumulative impact of precision errors becomes more pronounced, and a large debugging scope needs to be checked in order to isolate the error.

Meanwhile, in the bottom-up development pipeline, operator-wise testing and model-wise testing are entirely separated into different phases. As such, when debugging model-wise issues, it is challenging for developers to recall related operator-wise debugging contexts. This limitation calls for applying model-wise testing while developing single operators.

## 2.4 Limited Tooling in Arising Systems

The infrastructure stack in mature platforms has been long developed, allowing developers to seamlessly invoke device functions, transfer data between host and device, and so on. In addition, these platforms can also provide ready-to-use debugging tools. For example, the TensorRT [43] ecosystem implements Polygraphy [42], a graph reducer to localize error-inducing sub-graphs.

Fig. 3. The computation representations in the TapML workflow. To deploy a trained model, TapML converts it into a general compute graph, where each operator can be offloaded to various backends through target code generation.

In contrast, emerging platforms often have limited tooling support, making it challenging for developers to analyze internal computational states—a crucial aspect of debugging. This lack of tools exacerbates existing challenges. Therefore, developing infrastructures and tooling that facilitate developer interaction with these platforms is essential.

## 3 DESIGN OF TAPML

## 3.1 Overview

The goal of deploying a model on a specific platform is to describe the model’s computation using the native program of the target platform. Specifically, Figure 3 illustrates a typical deployment workflow in TapML. The input to the deployment flow is a trained model produced by the training framework ( _e.g.,_ PyTorch). Subsequently, the trained model is translated by the framework into an internal intermediate representation (IR) that generally describes the semantics of the model. Through a series of general-purpose optimizations, the IR flows to the target code generation stage, which transforms the computation to native programs of the target platform. For example, existing frameworks often specialize the code generation pipeline to CUDA, a mature platform in the NVIDIA ecosystem, and these computations are finally represented by CUDA C functions, shown in the purple box in Figure 3.

We describe the goal and overall steps of TapML using the example of Figure 3. The goal of TapML is to facilitate the process of implementing and testing target code generation of the model operators on the emerging platform, _i.e.,_ on WebGPU such that users can run their model on a browser, as is shown in the blue box in Figure 3. To make this happen, in Section 3.2 TapML makes basic assumptions for the deployment framework, including a compute graph abstraction and a reference implementation from a mature platform, _i.e.,_ CUDA here. To make testing easy, in Section 3.3, TapML _automatically_ creates realistic operator-level tests through test carving, which instruments the execution of each operator on CUDA and collects its input-output pairs as unit tests for the WebGPU support. Specifically, TapML views the deployment process as a migration task: in the very beginning, we have a reliable CUDA implementation ( _i.e.,_ pure CUDA compute graph) of the model, and we want to eventually run the model fully on WebGPU ( _i.e.,_ pure WebGPU compute graph). As such, to simplify the mindset, each time we focus on implementing one operator for WebGPU and validate the operator implementation using the automated tests. Furthermore, for correctness, we also want to make sure that after putting in the newly implemented operator, everything still works as previously. Therefore, in Section 3.4, we maintain an initial CUDA compute graph whose corresponding operators are gradually offloaded to WebGPU once a new WebGPU operator is implemented, and thus, we perform model-wise validation in each step. The gradual offloading mechanism allows developers to focus on a minimal unit ( _i.e.,_ one operator) each time, which minimizes the debugging scope, and once it passes model-wise validation, we are confident that it will not bring hidden bugs to further steps. In Section 3.5, TapML also simplifies these procedures through its universal runtime for flexible cross-platform interaction. The universal tooling stack in TapML can easily run remote computation as if locally and exchange useful information ( _e.g.,_ debugging message) with the target platform.

Fig. 4. Carving intermediate inputs and outputs to a test case.

## 3.2 Prerequisites

While TapML is general, it makes the following lightweight assumptions to the deployment process: **Compute graph abstraction:** TapML requires the developing system to model ML computation using a compute graph, _i.e.,_ a directed graph of tensor operators, each of which transforms a set of input tensors to output tensors. The abstraction of the compute graph allows for straightforward instrumentation of input and output tensors during test carving (in Section 3.3). Viewing an operator as a minimal computation unit also offers a decent granularity for implementation, validation, and offloading to the intended platform (in Section 3.4). This assumption is reasonable as the concept of compute graphs has long existed in various major ML frameworks and compilers, such as TensorFlow [1] and PyTorch [47].

**Reference implementation:** TapML for test automation depends on a _mature_ platform as a reference to cross-check the implementation of the target platform. For example, a mature platform can be the host environment ( _e.g.,_ x86/x64 CPU) or the NVIDIA ecosystem ( _e.g.,_ CUDA). These platforms have been engineered for decades, achieving the highest level of coverage and reliability. The assumption is also practical given that CPU and CUDA are the de facto platforms supported by major ML frameworks since the early days.

## 3.3 Test Carving

Test Carving [18] is a technique to automatically extract fine-grained unit tests from a given system-level test. The extracted unit tests are used to replay the intermediate behaviors ( _e.g.,_ individual function calls) that happened during the system test. To achieve this, test carving instruments [24] a system test by recording invocations of desired functions and their corresponding inputs and outputs. By knowing the function, inputs ( _e.g.,_ arguments and context), and outputs ( _i.e.,_ test oracle of differential testing [37]), a test carver synthesizes a unit test to reproduce the expected intermediate step of the system test.

In model deployment, a system test refers to the end-to-end validation of a full model, where the model is given some semantically meaningful inputs ( _e.g.,_ pictures and sentences) and is expected to produce reasonable end-to-end outputs ( _e.g.,_ correctly completing a motto). From the high level, TapML carves operator-level unit tests by instrumenting the end-to-end model execution on the source platform, to obtain reliable test inputs and reference outputs. Specifically, Figure 4 illustrates the carving process. First, the original compute graph on the source platform is modified such that each operator F _𝑆_ is wrapped by an instrumentor, highlighted in the blue-green box. The instrumentation includes two instructions: _(i)_ a pre-operator instruction to collect the operator call F and runtime inputs I feed to the instrumented operator; and _(ii)_ a post-operator instruction to document the produced output O = F _𝑆_ (I) as the oracle from the source platform. Hence, each operator per execution forms a unit test as _𝑡_ = (F _,_ I _,_ O) which can be replayed to validate the target-platform implementation. Such a source-to-target cross-checking mechanism also indirectly implements Differential Testing [37].

Notably, the model-wise inputs for bootstrapping the instrumented system test should be semantically meaningful, _e.g.,_ real-world data from the evaluation test set. This is important as it allows developers to focus the precision regression over realistic inputs, whereas synthetic test inputs, though meaningful for defending adversarial attacks [48], are inadequate to validate the numeric precision stability due to the inconsistent distribution of natural inputs, though convenient as it is challenging to specify meaningful high-dimensional embeddings as intermediate inputs.

## 3.4 Gradual Target Offloading

_TapML_ employs the _Gradual Target Offloading_ mechanism to progressively transfer the compute graph from a standalone host to a standalone target platform. Algorithm 1 details steps of the _Gradual Target Offloading_ procedure. In the high level, _Gradual Target Offloading_ takes a source-platform compute graph M _𝑆_ as input and migrates it to a target-platform compute graph M _𝑇_ . Recall Section 3.2 that M _𝑆_ is a reference implementation from a mature source platform, assumed to be available beforehand. Both M _𝑆_ and M _𝑇_ can be initially represented using a general platform-agnostic representation shown in Figure 3, but they are specialized to different code targets. Specifically, M _𝑆_ can be defined by a list of operators F _𝑆_ and their topology information G (Line 2). Therefore, to obtain M _𝑇_ the goal is to transform F _𝑆_ to F _𝑇_ starting from an empty set (Line 3). To start with, we perform test carving (Section 3.3) to get a test suite where each operator maps to its corresponding unit tests (Line 4). For each operator F _𝑖_ in F _𝑆_ we run following migration steps: _(i)_ We draft an initial implementation for F _𝑖_ on the target platform, _i.e.,_ F _𝑇𝑖_ (Line 6); _(ii)_ we test and debug the implementation of F _𝑇𝑖_ using the carved tests until the operator-wise validation passes (Lines 8 and 9); _(iii)_ after operator validation, we perform model-wise validation over a hybrid compute graph ⟨F<sup>∗</sup> _,_ G⟩, by substituting corresponding parts in F _𝑆_ with implemented target-platform operators, _i.e.,_ {F _𝑇_ ∪{F _𝑇𝑖_ }} (Lines 10 to 12); and _(iv)_ lastly we append the tested F _𝑇𝑖_ to M _𝑇_ to finalize the migration of F _𝑖_ (Line 13). As such, once all target-platform operators are implemented and tested ( _i.e.,_ F _𝑇_ ), we wrap up the procedure by returning a compute graph M _𝑇_ fully supported on the target platform (Lines 14 and 15).

## 3.5 Universal Runtime

As is shown in Figure 3, we need a runtime system to transfer data ( _e.g.,_ device code and test inputs) and perform differential testing. To this end, we build a _universal runtime_ to unify these procedures to facilitate cross-platform data transfer and operation. We argue that it is crucial to unify related behaviors through a standardized interface, which provides a reliable programming model and maximizes code reuse.

**Algorithm 1:** Gradual Target Offloading Procedure

1 Function GradualTargetOffloading(M _𝑆_ ):
2 ⟨F _𝑆_ , G⟩ ← M _𝑆_
3 F _𝑇_ ← {}
4 T = {F _𝑖_ ↦→ T _𝑖_ ; _𝑖_ ∈ 1 · · · ∥F _𝑆_ ∥} ← Carving(M _𝑆_ )
5 **for** F _𝑆𝑖_ ∈ F _𝑆_ **do**
6 F _𝑇𝑖_ ← Initial implementation of F _𝑖_
7 T _𝑖_ ← T[F _𝑖_ ]
8 **while** OpWiseValidation(T _𝑖_ , F _𝑇𝑖_ ) **do**
9 Debugging F _𝑇𝑖_
10 F<sup>∗</sup> ← F _𝑆𝑘_ ↦→ F _𝑇𝑘_ (F _𝑆_ ); _𝑘_ ∈ arg {F _𝑇_ ∪ {F _𝑇𝑖_ }}
11 **while** ModelWiseValidation(⟨F<sup>∗</sup> , G⟩) **do**
12 Debugging F _𝑇𝑖_
13 F _𝑇_ ← F _𝑇_ ∪ {F _𝑇𝑖_ }
14 M _𝑇_ ← ⟨F _𝑇_ , G⟩
15 **return** M _𝑇_
16 Function OpWiseValidation(T , F ):
17 **for** _𝑡𝑖_ ∈ T **do**
18 ⟨I , O⟩ ← _𝑡𝑖_
19 **if** F (I) ≠ O **then**
20 **return** False
21 **return** True

```
1: import tapml as tml
2:
3: def validate(mod: tml.Module, np_inputs: List[np.ndarray]):
4:   def run(device):
5:     # Locally compile a module for the device platform
6:     lib = tml.compile(mod, device)
7:     remote_lib = tml.upload(lib) # Upload compiled code
8:
9:     # Prepare remote inputs and outputs
10:    tml_inputs = [tml.tensor(inp, device) for inp in np_inputs]
11:    shape, dtype = mod.output[0].shape, mod.output[0].dtype
12:    tml_output = tml.allocate(shape, dtype, device)
13:
14:    # Invoke remote function of the decoder block
15:    remote_fn = remote_lib.get_function("transformer_block")
16:    remote_fn(*tml_inputs, tml_output)
17:
18:    # Copy back the remote data to local host and return
19:    return tml_output.numpy()
20:
21:  np.testing.assert_allclose(run(tml.cuda()), run(tml.webgpu()))
```

Fig. 5. Sample validation code using TapML APIs.

**Exemplification.** Figure 5 demonstrates the interface via an example of differential testing on CUDA and WebGPU implementations. Specifically, the tester takes a transformer_block operator module and a set of computational inputs as the function input (Line 3), based on which we compile the module to both CUDA and WebGPU platforms and perform differential testing (Line 21). In Line 4, the local function run compiles the transformer_block module on a given device, returning the results of running the compiled module over the given inputs. More specifically, we first compile the target device code locally (Line 6) and upload the compiled device code to the remote device via tapml.upload (Line 7), which returns a handle ( _i.e.,_ reference) to the remote library. Next, we convert and transfer the test inputs from the local host to the device platform as tml_inputs in Line 10. To obtain the output on the device, we also need to allocate space for the output tensor tml_output in Line 12. As such, in Line 15 and 16 we call the remote device function, which transforms tml_inputs to tml_output, which are transferred back to the local host in Line 19 to perform concrete testing.

**Implementation.** The core of the runtime is communication, _i.e.,_ how to transfer data and instructions across multiple platforms. Consequently, we developed a lightweight Remote Procedure Call (RPC) framework to manage host-device data transfer and perform device function calling. Additionally, error handling is a critical yet challenging aspect of universal runtime systems. When an error occurs, the runtime is designed to collect error information as much as possible, with complete trackback information, and transmit these debugging messages back to the host before device termination.

## 4 EVALUATION

We evaluate TapML via the following research questions:

- RQ1 (Section 4.2): How is the overall model support progress by using TapML?
- RQ2 (Section 4.3): How TapML improves developer productivity in model debugging?
- RQ3 (Section 4.4): What is the overhead of applying TapML to model deployments?
- RQ4 (Section 4.5): What do the bugs look like when deploying models on emerging platforms? How does the TapML approach help accelerate the troubleshooting process?
- RQ5 (Section 4.6): What are the empirical lessons and best practices of using TapML?

## 4.1 Setup

**Framework.** TapML is built as the testing and debugging methodology and tooling behind the MLC-LLM [39] project, which focuses on native deployment of LLM models on a diverse set of environments across cloud, edge, and emerging platforms like web browsers. Specifically, as MLC-LLM is built on top of Apache TVM [13], an open-source ML compiler infrastructure, our implementation of TapML relies on the TVM framework to perform various operations, such as manipulating models via its compiler intermediate representation [29].

**Platforms.** To demonstrate the versatility and adaptability of TapML across a diverse range of configurations, we evaluate TapML over platforms shown in Table 1. The corresponding hardware selection spans from a GPU-intensive workstation to energy-efficient mobile devices. Furthermore, we consider a rich set of mature and emerging runtime platforms below:

(1) CUDA [35]: A parallel computing platform and application programming interface model for _NVIDIA GPUs_.

| Platform         | Hardware                           | RAM Size |
| ---------------- | ---------------------------------- | -------- |
| Mature: CUDA     | NVIDIA RTX 3080                    | 10 GB    |
| Emerging: Vulkan | NVIDIA RTX 3080                    | 10 GB    |
| Emerging: WebGPU | Apple M1 Pro (Macbook Pro)         | 16 GB    |
| Emerging: OpenCL | Snapdragon 8 Gen 3 (Xiaomi 14 Pro) | 16 GB    |
| Emerging: ROCm   | Radeon 7900 XTX                    | 24 GB    |
| Emerging: Metal  | Apple M1 Pro (Macbook Pro)         | 16 GB    |
| Emerging: Metal  | Apple A18 Pro (iPhone 16 Pro)      | 8 GB     |

Table 1. Platforms covered in our experimental setup.

| Platform          | First Available Date: Ours | First Available Date: Others   |
| ----------------- | -------------------------- | ------------------------------ |
| WebGPU            | May 1, 2023                | Mar 7, 2024 (Google MediaPipe) |
| OpenCL on Android | May 1, 2023                | Mar 7, 2024 (Google MediaPipe) |
| Metal on iOS      | May 1, 2023                | Nov 30 2023 (Apple MLX)        |
| Vulkan            | May 1, 2023                | Sep 18, 2023 (GPT4All)         |
| ROCm              | May 1, 2023                | Aug 25, 2023 (llama.cpp)       |
| Metal on macOS    | May 1, 2023                | Jun 5, 2023 (llama.cpp)        |

Table 2. Timeline of emerging platform support availability across frameworks. Our support is up to 10 months earlier than other open-source and industrial teams.

(2) ROCm [4]: An open-source platform by AMD for GPU-accelerated computing, analogous to NVIDIA’s CUDA but for _AMD GPUs_. It provides a comprehensive suite of tools and libraries for high-performance, parallel computing applications across various domains.

(3) Metal [6]: Apple’s low-level API for optimizing graphics and parallel computing on _Apple ecosystems_. Note that the development setups for iOS-based Metal and macOS-based Metal are quite different; yet, we count the two development pipelines as one platform.

(4) WebGPU [15]: A web standard providing cross-platform, low-level graphics and computation APIs and capabilities on _web browsers_.

(5) Vulkan [53]: A _cross-platform_ graphics and compute API, providing high-efficiency, low-overhead access to modern GPUs on various devices.

(6) OpenCL [40]: An open and royalty-free standard for _cross-platform_ parallel programming of diverse processors found in servers, mobile devices, embedded platforms, etc.

## 4.2 RQ1: Platform and Model Support

**Overview.** Starting in April 2023, based on TapML, we have deployed **105** models of **27** model architectures over **5** emerging platforms, empowering emerging AI applications on mobile phones, browsers, servers, and personal laptops. Meanwhile, to our knowledge, Table 2 shows that we are the first in the open-source community to support such a wide range of emerging platforms. For example, we supported the mobile and browser platforms 10 months ahead of the MediaPipe engine from Google. Furthermore, Table 3 demonstrates our productivity by showing the gap between the

| Domain    | Arch.      | Model Release Date | Our Support Date | Gap Days |
| --------- | ---------- | ------------------ | ---------------- | -------- |
| Causal    | Llama      | Feb 24, 2023       | Apr 29, 2023 *   | 64       |
| Causal    | Mistral    | Sep 27, 2023       | Sep 28, 2023     | 1        |
| Causal    | Orion      | Jan 20, 2024       | Mar 4, 2024      | 44       |
| Causal    | MiniCPM    | Feb 1, 2024        | Feb 1, 2024 †    | 0        |
| Causal    | Qwen2      | Feb 5, 2024        | Feb 13, 2024     | 8        |
| Causal    | StarCoder2 | Feb 28, 2024       | Jul 14, 2024     | 137      |
| Causal    | Qwen2Moe   | Mar 14, 2024       | Apr 5, 2024      | 22       |
| Causal    | Phi3       | Apr 23, 2024       | Apr 25, 2024     | 2        |
| Causal    | Cohere     | May 23, 2024       | Jun 25, 2024     | 33       |
| Causal    | Gemma2     | Jun 27, 2024       | Jul 20, 2024     | 23       |
| Causal    | InternLM2  | Jul 3, 2024        | Jul 7, 2024      | 4        |
| Recursive | RWKV6      | Feb 29, 2024       | Mar 14, 2024     | 14       |
| Vision    | LLaVA      | Oct 6, 2023        | Mar 19, 2024 ‡   | 165      |
| Vision    | Phi3 V     | May 19, 2024       | Jul 15, 2024     | 57       |

- We started building our framework in April 2023, one month after Llama’s release.

† MiniCPM authors supported emerging platforms using our framework at their release.

‡ We started supporting vision language models in March 2024.

Table 3: Release and support dates across various model architectures and domains.

model release date and our full-platform support date. Our team typically integrates support for new model architectures within 30 days of release. Longer implementation times generally reflect strategic prioritization decisions due to our small team size rather than technical limitations. It is also worth noting that when we say “support”, it means the model can not only run on our target platforms but also pass our model-wise testing.

**Highlights.** We exemplify a few of our support highlights below:

- (1) **The first LLM on mobile GPUs:** Thanks to TapML, we are the _first_ in open source to successfully deploy LLMs on mobile GPUs of Android and iOS devices. By maximizing the efficiency of mobile GPUs via Metal and OpenCL, running large LLMs on mobile phones becomes a possible and decent experience, _e.g.,_ running Llama3-8B on Snapdragon 8 Gen 3 at over 10 tokens per second. Our pioneering work motivates the community to develop native and mobile LLM applications without the fear of sacrificing user privacy.

- (2) **The first LLM on WebGPU:** TapML allows us to be the _first_ in public to run LLMs on WebGPU, despite its status as an experimental feature in Chrome at the time of development. Enabling emerging ML on WebGPU is of significant broader impact as it allows everyone to run powerful models as easily as opening a web page. Notably, 10 months after our effort, Google introduced the MediaPipe [36] via LLM Inference API on TensorFlow.js [22] for WebGPU and mobile platforms. We believe TapML approach can complement and speed up the development of these related efforts.

- (3) **The only LLM support on Orange Pi GPU:** To date, we are the _only_ team that has successfully deployed LLMs on the Orange Pi 5 [46], an edge device and embedded system in $100. Yet, we achieve a practical operational speed of 2.5 tokens per second for running Llama2-7B and 5 tokens per second for RedPajama-3B using the OpenCL APIs to maximize

| Arch.                | Model                                                  | RTX 3080 CUDA | RTX 3080 Vulkan | 7900 XTX ROCm | Apple M1 Pro Metal | Apple M1 Pro WebGPU | 8 Gen 3 OpenCL | A18 Pro Metal |
| -------------------- | ------------------------------------------------------ | ------------- | --------------- | ------------- | ------------------ | ------------------- | -------------- | ------------- |
| Causal               | Llama-3.1-8B-Instruct                                  | 129.5         | 80.1            | 144.2         | 24.7               | 17.0                | 10.2           | 10.2          |
| Causal               | Mistral-7B-Instruct                                    | 141.2         | 83.0            | 156.1         | 24.1               | 19.5                | 10.6           | 11.6          |
| Causal               | Orion-14B-Chat                                         | 74.0          | 41.9            | 85.7          | 13.9               | OOM                 | OOM            | OOM           |
| Causal               | MiniCPM-2B-128k                                        | 234.2         | 124.2           | 208.0         | 33.1               | 17.1                | 13.4           | 27.0          |
| Causal               | StarCoder2-3B                                          | 234.5         | 106.6           | 223.2         | 36.7               | 28.5                | 12.9           | 18.6          |
| Causal               | Qwen1.5-MoE-A2.7B-Chat                                 | 246.1         | 147.4           | 257.0         | 46.9               | 17.3                | 12.4           | OOM           |
| Causal               | Phi-3.5-mini-instruct                                  | 226.7         | 142.2           | 239.8         | 32.8               | 32.1                | 11.1           | 16.4          |
| Causal               | Gemma-2-2B-it                                          | 279.4         | 139.7           | 247.7         | 39.4               | 21.4                | 12.7           | 28.6          |
| Causal               | InternLM2.5-1.8B-Chat                                  | 410.0         | 178.0           | 369.0         | 67.0               | 46.1                | 20.4           | 45.1          |
| Causal               | rwkv-6-world-3b                                        | 129.0         | 56.6            | 129.5         | 29.5               | N/A†                | 4.4            | 14.2          |
| Causal               | llava-1.5-7b-hf                                        | 152.7         | 110.4           | 174.4         | 23.1               | 17.5                | 8.2            | 12.5          |
| Causal               | Phi-3.5-vision-instruct                                | 234.6         | 154.9           | 240.6         | 29.7               | 31.3                | 11.3           | 17.0          |
| Speculative Decoding | Llama-3.1-8B-Instruct w/ Llama-3.2-1B-Instruct (Draft) | 131.0         | 96.2            | 144.5         | 22.9               | N/A‡                | N/A‡           | N/A‡          |

† RWKV depends on a special tokenizer, which is currently not supported on web.

‡ Speculative decoding requires extensive RAM which is not suitable for resource-constrained platforms.

Table 4: Demonstrating deployment quality by showing the performance of recent models on various backends.

the edge GPU on Orange Pi. This inspires the community to develop affordable LLM applications on edge scenarios.

Thanks to the productivity gain brought by TapML, we are able to achieve these highlights and support emerging platforms much earlier than industrial and other open-source teams, despite that we are a team with less than 10 core developers. Through test carving TapML frees developers from writing tedious test cases and ensures the test quality. Meanwhile, the gradual offloading mechanism in TapML minimizes the mental burden of developers by allowing them to focus on the minimal implementation unit of single operators each time until it is fully validated. Lastly, the universal runtime becomes a huge time saver since interacting with such emerging and under-developed platforms is made as easy as calling Python functions locally.

**Deployment quality.** We demonstrate the quality of our model deployments by showcasing their inference efficiency and benchmark accuracy. Table 4 lists the inference performance of recent models we deployed and quantized in 4 bits. This result shows that our swift model supports also come with decent quality by being able to serve these models efficiently, even under resource-constrained scenarios. Beyond efficiency, our deployments have undergone rigorous and productive testing with TapML. Table 5 evaluates several recent models deployed by our and other CUDA-focused frameworks using code generation benchmarks, in which these models excel. Specifically, we evaluate them using HumanEval+ [34], a program synthesis benchmark to rigorously test if LLMs can generate functionally correct code. The results show that our deployed models perform comparably, trailing by no more than three tasks relative to the median number of passing tasks achieved by other frameworks’ deployments.

Notably, in the LLM domain, slight result discrepancy can be expected due to the nature of floating-point arithmetic — the exact result depends on the floating-point accuracy ( _e.g.,_ 16-bit or even lower precisions are commonly used for LLMs) and the detailed computation orders ( _e.g.,_

| Model                       | HuggingFace | vLLM   | SGLang | Ours CUDA | Ours ROCm | Ours Vulkan | Ours Metal |
| --------------------------- | ----------- | ------ | ------ | --------- | --------- | ----------- | ---------- |
| Qwen2.5-Coder-1.5B-Instruct | 101         | _m_107 | 109    | 110       | 110       | 109         | 109        |
| Llama-3.2-3B-Instruct       | 92          | 98     | _m_94  | 92        | 92        | 91          | 94         |
| Gemma-2-2B-it               | 57          | _m_58  | 61     | 65        | 67        | 65          | 67         |
| Qwen2.5-0.5B-Instruct       | 42          | 54     | _m_53  | 52        | 52        | 51          | 51         |

Table 5. Number of passing HumanEval+ tasks (164 in total) for recent models deployed by our framework and other CUDA-focused frameworks. Our deployments can either outperform ( _i.e.,_ Gemma-2-2B-it) or match the medium of reference results (highlighted as “<sup>_𝑚_</sup> □”) within 3-task discrepancy; yet, the popular HuggingFace transformer library can present a notable discrepancy of nearly 10 tasks ( _i.e.,_ Qwen2.5-0.5B-Instruct).

_𝑎_ + ( _𝑏_ + _𝑐_ ) ≠ ( _𝑎_ + _𝑏_ ) + _𝑐_ ) of the implementation. During decoding, minor differences in decoding probability between two output logits can lead to different, but likely valid, tokens being chosen. Furthermore, due to the casual nature of LLMs, one inconsistent token in the context can lead to entirely different subsequent sentences.

## 4.3 RQ2: Productivity Improvements

To evaluate how much TapML can improve developer productivity when debugging model deployments, we designed a controlled experiment using human study to compare TapML and bottom-up methods. In particular, our human study focuses on localizing buggy operators instead of fixing them, because the efficiency of fixing depends on specific expertise and is orthogonal to the deployment methods.

**Evaluation setup.** We recruited three volunteers to debug 10 cases, each of which includes _(i)_ a real-world model including weights and operator information, _(ii)_ a golden CUDA library to run the model, and _(iii)_ a buggy Vulkan library with manually injected bugs in the low-level model IR. All of the three participants are Ph.D. students in computer science with over 3 to 6 years of experience in ML system engineering. Each participant is randomly assigned to 3 to 4 cases. For each case, they are asked to localize the list of problematic operators and we record the debugging time and accuracy of debugging outcomes. Specifically, for bottom-up debugging, volunteers construct operator-wise test cases to perform differential testing over the two libraries. They are allowed to access tools that are available in real-world development scenarios, including but not limited to using search engines and LLMs, and can create reusable scripts and tools to (partially) automate the workflow. For top-down debugging, participants can use the TapML tool set which can automatically perform gradual target offloading (Section 3.4) over all operators.

**Result overview.** Table 6 demonstrates that TapML brings improvements in not only productivity but also quality in debugging. Despite the bottom-up baseline on average costing 31 minutes per model to implement tests to identify bugs, it incurs a false positive rate as high as 58.2% and a false negative rate of 5.5%. In contrast, TapML can quickly localize bugs in one minute with no false negatives and a light false positive rate of 10.3%. It is also worth noting that case #1 took significantly longer than the others because it is the first-time setup from the volunteer with the least experience in the toolchain.

**False positives.** The bottom-up approach struggled with a high number of false positives (32 in total across all models), with volunteers frequently reporting non-buggy operators. These false positives are frequent when doing bottom-up debugging for two reasons: _(i)_ models are often quantized for efficient deployment and thus sensitive to the numerical distribution of inputs; and

| Model |              |        | Bottom-up |           |      |      | TapML |           |      |      |
| ----- | ------------ | ------ | --------- | --------- | ---- | ---- | ----- | --------- | ---- | ---- |
| ID    | # Unique Op. | # Bugs | Min.      | # Reports | # FP | # FN | Min.  | # Reports | # FP | # FN |
| 1     | 71           | 1      | 74        | 6         | 5    | 0    | 1     | 1         | 0    | 0    |
| 2     | 71           | 4      | 22        | 5         | 1    | 0    | 1     | 4         | 0    | 0    |
| 3     | 71           | 11     | 13        | 11        | 0    | 0    | 1     | 11        | 0    | 0    |
| 4     | 65           | 2      | 29        | 5         | 3    | 0    | 1     | 2         | 0    | 0    |
| 5     | 67           | 2      | 21        | 10        | 8    | 0    | 1     | 2         | 0    | 0    |
| 6     | 96           | 1      | 71        | 3         | 3    | 1    | 1     | 4         | 3    | 0    |
| 7     | 67           | 1      | 18        | 1         | 0    | 0    | 1     | 1         | 0    | 0    |
| 8     | 67           | 1      | 16        | 5         | 4    | 0    | 1     | 1         | 0    | 0    |
| 9     | 71           | 1      | 20        | 5         | 4    | 0    | 1     | 1         | 0    | 0    |
| 10    | 67           | 2      | 28        | 4         | 4    | 2    | 1     | 2         | 0    | 0    |

Table 6. Debugging productivity and quality comparison between traditional bottom-up approach and TapML.

_(ii)_ in bottom-up testing, developers often use random and unrealistic out-of-domain inputs that are not considered by the quantization. In contrast, the test inputs used in TapML are derived from real-world user inputs to meet the input expectation of model quantization, resulting in only 3 false positives from merely 1 model ( _i.e.,_ case #6). Nonetheless, TapML is not perfect as it also yields 3 false positives in case #6, which uses a complex Mixture-of-Experts (MoE) model.

**False negatives.** The model behind case #10 is an LLM whose Vulkan implementation of paged attention [28] is buggy. These bugs are missed in bottom-up debugging as our volunteers failed to implement tests for the paged attention kernel. Implementing paged attention is challenging as it requires a real-world historical key-value (KV) cache with complex page management. Using random inputs for this kernel usually leads to incompatible configurations and data, crashing the kernel due to API misuse. On the other hand, TapML uses realistic KV caches and configurations derived from the golden library implementation, leading to zero observed false negatives.

Overall, these findings confirm that TapML’s top-down design substantially improves the speed and quality of bug localization, providing developers with precise and actionable information about problematic operators, eliminating the need for extensive manual checking and minimizing the debugging scope.

## 4.4 RQ3: Overhead

We also systematically examine the testing overhead incurred by applying TapML in model deployment, compared to what is necessary. For clarity, we exemplify the overhead analysis using a case study of deploying Llama2-7B on WebGPU, using CUDA as the reference platform. The hardware setup is based on a workstation with an AMD Ryzen 9 5900X CPU and an NVIDIA RTX 3080 GPU. Specifically, Llama2-7B includes 32 decoder blocks; when compiled to the general representation of our base framework, it leads to 456 operator kernels in 18 operator types. Consequently, to support Llama2-7B, we need to implement test 18 operator kernel functions and pass 456 × _𝑘_ operator-level tests, where _𝑘_ is the number of inference tokens determined by the end-to-end testing prompts.

Table 7 depicts the testing time breakdown of supporting Llama-2 given 6 prefilled token and 1 decoding token. Specifically, the model testing time is dominated by two parts:

| Development Step       | Platform | Cost  | One-time Effort? |
| ---------------------- | -------- | ----- | ---------------- |
| Compiling WebGPU model | Host     | 40.1s | ✗                |
| Weight loading         | WebGPU   | 1.6s  | ✗                |
| End-to-end validation  | WebGPU   | 4.6s  | ✗                |
| Compiling CUDA model   | Host     | 50.8s | ✓                |
| Weight loading         | CUDA     | 1.6s  | ✓                |
| Test carving           | CUDA     | 5.2s  | ✓                |
| Operator validation    | WebGPU   | 0.1s  | ✗                |

Table 7. Breakdown TapML testing time, exemplified by deploying Llama2-7B on WebGPU with CUDA reference.

(1) _Rooting time:_ The time for running a model-wise validation on the target platform ( _i.e.,_ WebGPU), including compiling the model into WebGPU code ( _i.e.,_ WGSL), initializing the model on WebGPU, and running the model on WebGPU with model-wise test inputs. These steps are used for end-to-end model validation, which is _indispensable_ regardless of the development methods employed. Specifically, the bottleneck comes from model compilation where compiling Llama2-7B fully on WebGPU results in 87% of the end-to-end testing time.

(2) _Overhead time:_ Besides routine end-to-end validation, TapML additionally requires a full CUDA compute graph for test carving and gradual offloading. Compiling Llama2-7B on CUDA, loading its weights, and performing test carving are one-time efforts, which in total can cost less than one minute. Furthermore, after implementing each operator, we validate the operator implementation using the carved tests, taking 0.1 seconds on average, which will happen as many times as the number of operator types ( _i.e.,_ 18 times).

To conclude, the overhead introduced by TapML is negligible compared to the significant improvement of productivity when developing emerging ML systems.

## 4.5 RQ4: Encountered Bugs when Developing Emerging ML Systems

TapML aims to facilitate the model development on various emerging platforms. These nextgen platforms are so new that oftentimes they come with limited ecosystem and test coverage, leading to challenging bugs and sophisticated debugging experience. Consequently, in addition to our technical contribution, we share our concrete experiences of debugging two types of bugs encountered during our development.

**Bugs from platform drivers.** The emergence of new computing platforms often brings with it a degree of instability, including inconsistent or incomplete implementations to its specifications. For instance, our approach led to the discovery of a _confirmed_ concurrency bug in Safari, a mature and major browser used by billions of Apple users. We found that one of our WebGPU programs runs flawlessly on Google Chrome but mysteriously produces wrong results on the Technology Preview (Release 188) version of Safari on the same MacBook. Our diagnosis shows that such discrepancies can be attributed to the incomplete WebGPU API support on Safari, such as onSubmittedWorkDone, whose incompleteness leads to a synchronization bug in which unready buffers were accessed. This interesting bug finding highlights the effectiveness of TapML in capturing challenging and subtle bugs in foundational software stacks before its major release, contributing to developer efficiency and software reliability both at once. Furthermore, the base framework by default reuses shared memory buffers of different data types, which is okay for CUDA but introduced Vulkan compilation failures as this feature is not permitted by Vulkan’s design. Additionally, WebGPU is subject to varying constraints across different devices. For example, when deploying Gemma on WebGPU of the MacOS system, we assumed the maximum number of threads to be the same as that of the native Metal runtime. However, this leads to GPUPipelineError because WebGPU at most allows for 256 threads on Apple Silicon, which is much smaller than our assumed value. Similarly, on the PC end, WebGPU allows for 1024MB maximum storage buffer sizes; however, it is limited to 128MB for mobile devices that over-requesting buffer sizes, leading to an error of “Invalid BindGroup”.

**Bugs by base framework.** Our base framework, _i.e.,_ TVM, is a compilation-based framework that compiles an ML model from its internal representation into target code. When extending our base framework, a range of issues surfaced, predominantly from compiler errors from both the base and extended parts of the framework. For instance, we observed that our generated Metal code does not perform checks for unaligned data, which leads to incorrect results due to accessing unknown data. Meanwhile, missing instruction support in code generation is a major error type discovered by our carved tests. For example, certain compilation failures were encountered when offloading a matrix multiplication operator to the Metal platform because of unsupported SIMD instructions, such as the selection instructions. Furthermore, we also encountered performance issues. For example, our Metal code-generation pipeline initially did not support warp-level instructions, such as simd_shuffle, and therefore, vanilla instructions are used, leading to sub-optimal performance. Meanwhile, we also used to assume an inefficient setting of warp sizes on Apple Silicon devices, leading to undesired processing speed. All of these errors are quickly located, thanks to the test carving and gradual offloading mechanism in TapML, which isolates the debugging scope to a single operator each time.

Besides errors from system implementations, the rest of the issues pertain to numerical discrepancies that arise during runtime, making them considerably more challenging to pinpoint. For example, we detected numerical errors when running LLMs with int8 quantization on the Metal platform, yet the same quantization method works perfectly on other platforms. To isolate this issue, we leveraged automated unit tests carved from the CUDA implementation of the operators and compared the results with those from the Metal platform. As such, we quickly identified the root cause in the dequantization kernel, where an unexpected conversion from uint8x4 to uint32 was erroneously performed prior to converting to halfx4. The correct procedure should have been a direct conversion from uint8x4 to halfx4. Remarkably, this debugging process was completed within just two hours, showcasing the debuggability of TapML.

The presented cases empirically demonstrated the huge inconsistency and complexity of various platforms, posing significant challenges in model deployment. Nevertheless, the adoption of a topdown methodology has significantly enhanced our ability to support emerging models progressively. Initially, our adaptation process could span up to a few months based on a traditional bottom-up flow; however, with refinements to our approach, we have reduced this time to even a single day, regardless of the additional development complexity involved by the new runtime environments or backend systems. This agile response capability underscores the effectiveness of the top-down approach in the dynamic landscape of language model development.

## 4.6 RQ5: Lessons and Best Practices

We present a practical exploration of real-world debugging scenarios, illustrating how the integration of TapML with a top-down methodology can be effectively applied to complex, real-life cases. We showcase two best practices of using TapML, corresponding to our two main sub-techniques. **Best practice of test carving:** Debugging runtime numerical errors, particularly those that occur sporadically, presents a significant challenge. Such errors were encountered when developing the Phi-2 model on Metal, leading to the emergence of NaN outputs. Interestingly, this problem did not happen on CUDA and was only induced when using certain prompts.

To address this, we employed top-down debugging via TapML. By using our test carvers to automatically break down the CUDA Phi-2 model into individual reliable tests, we automatically examine the correctness of the Metal implementation at a granularity of operators, which allowed us to quickly pinpoint the GeLU operator as the source of erroneous output. Further investigation revealed that the root cause was the Metal platform’s numerically unstable fast-math implementation of the tanh function, which could yield NaN values for inputs exceeding 45. We resolved the issue by disabling the fast-math option on the Metal platform, which is replaced by a numerically stable version of the tanh reimplemented by us.

In contrast, a bottom-up strategy for debugging would likely have entailed writing unit tests for each operator, typically with random inputs. Such a method, however, would not always trigger the specific error we encountered as it depends on particular activation values that can be induced by real-life input. Meanwhile, it is also hard to pin down the error in end-to-end integration. Our experience underscores the importance of a targeted, top-down method to isolate and resolve elusive numerical errors in complex computational models.

**Best practice of gradual offloading:** RWKV [49] is an innovative neural network architecture with RNN architecture and Transformer-level performance. Distinct from the prevailing Transformer architectures, RWKV introduces a unique and specialized scan kernel, namely the wkv kernel. This kernel does not lend itself to straightforward representation as a mere aggregation of conventional operators, which requires support from scratch to deploy on nascent platforms.

The gradual target offloading mechanism in TapML facilitates the deployment by allowing us to focus on individual operators. Initially, we implemented the wkv kernel by describing its IR in our base framework, which is then offloaded to the target platform, with every else model component maintained on the CUDA platform. As such, we isolate the newly implemented wkv target kernel into the CUDA graph and through end-to-end model validation can fully validate if the new support can tackle real-life inputs. Thanks to the universal runtime, the detailed steps such as data transfer and remote code execution are all done in a Python environment as if locally, largely lowering the programming barrier. Consequently, by using TapML, we become the first and sole team to run RWKV models across a wide range of platforms.

In contrast, a bottom-up scheme would have necessitated the completion of the entire RWKV model before end-to-end testing on the target platform. This could lead to significant challenges in troubleshooting if the eventual integration turns out to be erroneous. Furthermore, the wkv kernel’s dependency on real-world inputs and the state of preceding tokens complicates the creation of unit tests. Given these intricacies, comprehensive end-to-end validation or automatic tests emerge as viable options for progressive model deployment.

## 5 RELATED WORK

## 5.1 Emerging ML Models and Platforms

Machine Learning has demonstrated remarkable capabilities across a variety of tasks. Specifically, Large Language Models [3, 23, 26, 56] have shown proficiency in linguistic tasks by accurately predicting subsequent tokens. Meanwhile, diffusion models [11, 12, 45, 50, 52] are adept at producing realistic images and videos in response to textual prompts. However, deploying these models presents significant challenges. They not only require substantial computational resources but also necessitate repeated executions within a single request.

As these models increase in size and complexity, the desire to deploy them broadly, conveniently, and efficiently persists. Major high-performance computing corporations such as NVIDIA, AMD, Intel, and Google have released cutting-edge AI accelerators. Concurrently, startups like SambaNova, Cerebras, and Tenstorrent are introducing chips with innovative architectures. Additionally, mobile SoCs have incorporated specialized Neural Processing Units (NPUs), _e.g.,_ Apple’s Neural Engine and Qualcomm’s Hexagon Tensor Processor.

To close the gap between hardware performance and programmability, open APIs such as Vulkan and OpenCL enable compatibility with different GPU types, allowing for the construction of universally deployable models on supported hardware without complicated dependency chains. More recently, WebGPU unlocks the GPU power within web browsers. While these runtimes offer considerable convenience in production, they also pose development challenges due to the nascent state of their associated development and debugging tools.

At the higher level, several recent frameworks have been developed to catch up with the rapid evolution of models. Examples include vLLM [28], Hugging Face Transformers [61], llama.cpp [21], TensorRT-LLM [44], SGLang [65], and MediaPipe [36]. However, these frameworks often focus on major or specific platforms, _e.g.,_ CUDA for NVIDIA GPUs. TapML aims to close the gap by initiating and accelerating the support of underrepresented emerging platforms, to diversify the possible scenarios of ML applications.

## 5.2 Testing and Debugging in ML Systems

Software testing techniques for ML frameworks and compilers have been well studied in recent years to improve their reliability. These approaches mainly focus on fuzzing-oriented [38] solutions to develop interesting test cases and extensive test oracles.

For diverse test generation, recent work has been focusing on generating valid and diverse ML models [16, 32, 33, 54, 59, 60, 62] (_e.g.,_ PyTorch programs) or IRs [31, 57]. For example, NNSmith [32] applies a solver-aided approach to define operator constraints and generate valid graphs through SMT solving. TapML does not perform model generation since the model to test (_i.e.,_ the model to be deployed) is determined in model deployment.

Besides test model generation, developing test oracles is also crucial. The oracle behind TapML is differential testing [19, 37], which has often served as the de facto oracle in existing ML system fuzzers [16, 32, 33, 54, 59, 60, 62]. For example, given the same model and model inputs, we run the model computation over different settings in terms of platforms (_e.g.,_ CPU and GPU), optimization, etc. More recently, novel differential testing oracles have also been proposed to detect even more bugs. This includes applying translation validation [8] to test ML compiler passes, inferring output equivalence via API relationship [17], and expanding testing scenarios [14, 58, 63].

Debugging techniques have been used in ML system development to accelerate troubleshooting. PolyGraphy [42] is a tool aiming to diagnose a small error-inducing subgraph out of an ONNX model [7] that fails on NVIDIA TensorRT [43], via test input reduction [64]. Specifically, PolyGraphy either performs bisection or linearly removes the top and bottom layers to get smaller sequence models to reproduce the error. However, such a test input reduction mechanism is neither optimal nor efficient, as it assumes the input model to be a sequence that can actually be a graph and requires significant attempts of recompilation and testing. TapML addresses the limitations by directly isolating errors in small minimal subgraphs through a migration-based strategy to implement and test one operator each time.

Last, our paper is closely related to software migration [20]. However, instead of migrating code [41, 66], TapML focuses on platform migration [9, 10, 51] of ML models. Such migration requires correct and efficient model implementation using target-platform languages and runtime. Cross-platform migration is challenging; therefore, the methodology of TapML encourages making the process incremental and the result observable per step to minimize the scope of errors.

## 6 CONCLUSION

TapML aims to address the critical software development challenges posed by the rapid evolution of ML models and the emergence of new computing platforms. By adopting a top-down approach and utilizing the universal runtime, TapML streamlines the deployment process on diverse platforms, significantly enhancing developer productivity. This method, characterized by automated testing and a migration-based strategy, has proven effective in our real-world practice, evidenced by the successful deployment of 105 emerging models across 5 novel platforms. The comprehensive case studies derived from these deployments offer great insights and best practices for developing ML systems on emerging platforms. Ultimately, we show that the TapML approach accelerates the deployment process while ensuring the quality of emerging models, bridging the gap left by traditional methods and existing frameworks.

## DATA AVAILABILITY

The artifact of this paper is available at https://zenodo.org/records/15117702. The core implementation in TapML has been merged and maintained as part of the MLC-LLM project at https://github.com/mlc-ai/mlc-llm.

## ACKNOWLEDGEMENT

This project would have been impossible without the open-source efforts of the communities behind Apache TVM and MLC-LLM. Jiawei Liu is supported by a Ph.D. fellowship provided by Amazon.

## REFERENCES

- [1] Martín Abadi, Paul Barham, Jianmin Chen, Zhifeng Chen, Andy Davis, Jeffrey Dean, Matthieu Devin, Sanjay Ghemawat, Geoffrey Irving, Michael Isard, et al. 2016. Tensorflow: A system for large-scale machine learning. In _12th USENIX symposium on operating systems design and implementation (OSDI 16)_ . 265–283.

- [2] Dennis Abts, Garrin Kimmell, Andrew Ling, John Kim, Matt Boyd, Andrew Bitar, Sahil Parmar, Ibrahim Ahmed, Roberto DiCecco, David Han, et al. 2022. A software-defined tensor streaming multiprocessor for large-scale machine learning. In _Proceedings of the 49th Annual International Symposium on Computer Architecture_ . 567–580.

- [3] Josh Achiam, Steven Adler, Sandhini Agarwal, Lama Ahmad, Ilge Akkaya, Florencia Leoni Aleman, Diogo Almeida, Janko Altenschmidt, Sam Altman, Shyamal Anadkat, et al. 2023. Gpt-4 technical report. _arXiv preprint arXiv:2303.08774_ (2023).

- [4] AMD. 2024. AMD ROCm Software. https://www.amd.com/en/products/software/rocm.html.

- [5] Anthropic. 2024. Introducing Computer Use, a New Claude 3.5 Sonnet, and Claude 3.5 Haiku. https://www.anthropic.com/news/3-5-models-and-computer-use Accessed: 2024-11-01.

- [6] Apple. 2024. Metal Overview - Apple Developer. https://developer.apple.com/metal/.

- [7] Junjie Bai, Fang Lu, Ke Zhang, et al. 2019. ONNX: Open Neural Network Exchange. https://github.com/onnx/onnx.

- [8] Seongwon Bang, Seunghyeon Nam, Inwhan Chun, Ho Young Jhoo, and Juneyoung Lee. 2022. SMT-Based Translation Validation for Machine Learning Compiler. In _Computer Aided Verification_ , Sharon Shoham and Yakir Vizel (Eds.). Springer International Publishing, Cham, 386–407.

- [9] Farnaz Behrang and Alessandro Orso. 2018. Automated test migration for mobile apps. In _Proceedings of the 40th International Conference on Software Engineering: Companion Proceeedings_ . 384–385.

- [10] Farnaz Behrang and Alessandro Orso. 2019. Test migration between mobile apps with similar functionality. In _2019 34th IEEE/ACM International Conference on Automated Software Engineering (ASE)_ . IEEE, 54–65.

- [11] James Betker, Gabriel Goh, Li Jing, Tim Brooks, Jianfeng Wang, Linjie Li, Long Ouyang, Juntang Zhuang, Joyce Lee, Yufei Guo, et al. 2023. Improving image generation with better captions. _Computer Science. https://cdn.openai.com/papers/dall-e-3.pdf_ 2, 3 (2023), 8.

- [12] Andreas Blattmann, Tim Dockhorn, Sumith Kulal, Daniel Mendelevitch, Maciej Kilian, Dominik Lorenz, Yam Levi, Zion English, Vikram Voleti, Adam Letts, et al. 2023. Stable video diffusion: Scaling latent video diffusion models to large datasets. _arXiv preprint arXiv:2311.15127_ (2023).

- [13] Tianqi Chen, Thierry Moreau, Ziheng Jiang, Lianmin Zheng, Eddie Yan, Haichen Shen, Meghan Cowan, Leyuan Wang, Yuwei Hu, Luis Ceze, et al. 2018. TVM: An automated end-to-end optimizing compiler for deep learning. In _13th USENIX Symposium on Operating Systems Design and Implementation (OSDI 18)_ . 578–594.

- [14] Yanzuo Chen, Yuanyuan Yuan, and Shuai Wang. 2023. OBSan: An Out-Of-Bound Sanitizer to Harden DNN Executables.. In _NDSS_ .

- [15] World Wide Web Consortium. 2024. WebGPU. https://www.w3.org/TR/webgpu/

- [16] Yinlin Deng, Chunqiu Steven Xia, Haoran Peng, Chenyuan Yang, and Lingming Zhang. 2023. Large language models are zero-shot fuzzers: Fuzzing deep-learning libraries via large language models. In _Proceedings of the 32nd ACM SIGSOFT international symposium on software testing and analysis_ . 423–435.

- [17] Yinlin Deng, Chenyuan Yang, Anjiang Wei, and Lingming Zhang. 2022. Fuzzing deep-learning libraries via automated relational api inference. In _Proceedings of the 30th ACM Joint European Software Engineering Conference and Symposium on the Foundations of Software Engineering_ . 44–56.

- [18] Sebastian Elbaum, Hui Nee Chin, Matthew B Dwyer, and Jonathan Dokulil. 2006. Carving differential unit test cases from system test cases. In _Proceedings of the 14th ACM SIGSOFT international symposium on Foundations of software engineering_ . 253–264.

- [19] Robert B Evans and Alberto Savoia. 2007. Differential testing: a new approach to change detection. In _The 6th Joint Meeting on European software engineering conference and the ACM SIGSOFT Symposium on the Foundations of Software Engineering: Companion Papers_ . 549–552.

- [20] Franck Fleurey, Erwan Breton, Benoit Baudry, Alain Nicolas, and Jean-Marc Jézéquel. 2007. Model-driven engineering for software migration in a large industrial context. In _International Conference on Model Driven Engineering Languages and Systems_ . Springer, 482–497.

- [21] Georgi Gerganov. 2023. llama.cpp. https://github.com/ggerganov/llama.cpp.

- [22] Google. 2024. tensorflow/tfjs: A WebGL accelerated JavaScript library for training and deploying ML models. https://github.com/tensorflow/tfjs.

- [23] Suriya Gunasekar, Yi Zhang, Jyoti Aneja, Caio César Teodoro Mendes, Allie Del Giorno, Sivakanth Gopi, Mojan Javaheripi, Piero Kauffmann, Gustavo de Rosa, Olli Saarikivi, et al. 2023. Textbooks Are All You Need. _arXiv preprint arXiv:2306.11644_ (2023).

- [24] JC Huang. 1978. Program instrumentation and software testing. _Computer_ 11, 4 (1978), 25–32.

- [25] Apple Inc. 2024. Apple Intelligence. https://www.apple.com/apple-intelligence/ Accessed: 2024-11-01.

- [26] Albert Q Jiang, Alexandre Sablayrolles, Antoine Roux, Arthur Mensch, Blanche Savary, Chris Bamford, Devendra Singh Chaplot, Diego de las Casas, Emma Bou Hanna, Florian Bressand, et al. 2024. Mixtral of experts. _arXiv preprint arXiv:2401.04088_ (2024).

- [27] Norm Jouppi, George Kurian, Sheng Li, Peter Ma, Rahul Nagarajan, Lifeng Nai, Nishant Patil, Suvinay Subramanian, Andy Swing, Brian Towles, et al. 2023. Tpu v4: An optically reconfigurable supercomputer for machine learning with hardware support for embeddings. In _Proceedings of the 50th Annual International Symposium on Computer Architecture_ . 1–14.

- [28] Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph Gonzalez, Hao Zhang, and Ion Stoica. 2023. Efficient memory management for large language model serving with pagedattention. In _Proceedings of the 29th Symposium on Operating Systems Principles_ . 611–626.

- [29] Ruihang Lai, Junru Shao, Siyuan Feng, Steven Lyubomirsky, Bohan Hou, Wuwei Lin, Zihao Ye, Hongyi Jin, Yuchen Jin, Jiawei Liu, Lesheng Jin, Yaxing Cai, Ziheng Jiang, Yong Wu, Sunghyun Park, Prakalp Srivastava, Jared Roesch, Todd C. Mowry, and Tianqi Chen. 2025. Relax: Composable Abstractions for End-to-End Dynamic Machine Learning. In _Proceedings of the 30th ACM International Conference on Architectural Support for Programming Languages and Operating Systems, Volume 2_ (Rotterdam, Netherlands) _(ASPLOS’25)_ . Association for Computing Machinery, New York, NY, USA, 998–1013. https://doi.org/10.1145/3676641.3716249

- [30] Chris Lattner, Mehdi Amini, Uday Bondhugula, Albert Cohen, Andy Davis, Jacques Pienaar, River Riddle, Tatiana Shpeisman, Nicolas Vasilache, and Oleksandr Zinenko. 2020. MLIR: A compiler infrastructure for the end of Moore’s law. _arXiv preprint arXiv:2002.11054_ (2020).

- [31] Kuiliang Lin, Xiangpu Song, Yingpei Zeng, and Shanqing Guo. 2023. DeepDiffer: Find Deep Learning Compiler Bugs via Priority-guided Differential Fuzzing. In _2023 IEEE 23rd International Conference on Software Quality, Reliability, and Security (QRS)_ . 616–627. https://doi.org/10.1109/QRS60937.2023.00066

- [32] Jiawei Liu, Jinkun Lin, Fabian Ruffy, Cheng Tan, Jinyang Li, Aurojit Panda, and Lingming Zhang. 2023. NNSmith: Generating Diverse and Valid Test Cases for Deep Learning Compilers. In _Proceedings of the 28th ACM International Conference on Architectural Support for Programming Languages and Operating Systems, Volume 2_ (Vancouver, BC, Canada) _(ASPLOS 2023)_ . Association for Computing Machinery, New York, NY, USA, 530–543. https://doi.org/10.1145/3575693.3575707

- [33] Jiawei Liu, Jinjun Peng, Yuyao Wang, and Lingming Zhang. 2023. NeuRI: Diversifying DNN Generation via Inductive Rule Inference. In _Proceedings of the 31st ACM Joint European Software Engineering Conference and Symposium on the Foundations of Software Engineering_ (San Francisco, CA, USA) _(ESEC/FSE 2023)_ . Association for Computing Machinery, New York, NY, USA, 657–669. https://doi.org/10.1145/3611643.3616337

- [34] Jiawei Liu, Chunqiu Steven Xia, Yuyao Wang, and Lingming Zhang. 2024. Is your code generated by chatgpt really correct? rigorous evaluation of large language models for code generation. _Advances in Neural Information Processing Systems_ 36 (2024).

- [35] David Luebke. 2008. CUDA: Scalable parallel programming for high-performance scientific computing. In _2008 5th IEEE international symposium on biomedical imaging: from nano to macro_ . IEEE, 836–838.

- [36] Camillo Lugaresi, Jiuqiang Tang, Hadon Nash, Chris McClanahan, Esha Uboweja, Michael Hays, Fan Zhang, Chuo-Ling Chang, Ming Guang Yong, Juhyun Lee, et al. 2019. Mediapipe: A framework for building perception pipelines. _arXiv preprint arXiv:1906.08172_ (2019).

- [37] William M McKeeman. 1998. Differential testing for software. _Digital Technical Journal_ 10, 1 (1998), 100–107.

- [38] Barton P. Miller, Lars Fredriksen, and Bryan So. 1990. An Empirical Study of the Reliability of UNIX Utilities. _Commun. ACM_ 33, 12 (dec 1990), 32–44. https://doi.org/10.1145/96267.96279

- [39] MLC team. 2023-2025. _MLC-LLM_ . https://github.com/mlc-ai/mlc-llm

- [40] Aaftab Munshi. 2009. The opencl specification. In _2009 IEEE Hot Chips 21 Symposium (HCS)_ . IEEE, 1–314.

- [41] Anh Tuan Nguyen, Hoan Anh Nguyen, Tung Thanh Nguyen, and Tien N Nguyen. 2014. Statistical learning approach for mining API usage mappings for code migration. In _Proceedings of the 29th ACM/IEEE international conference on Automated software engineering_ . 457–468.

- [42] NVIDIA. [n. d.]. Polygraphy: A Deep Learning Inference Prototyping and Debugging Toolkit. https://github.com/NVIDIA/TensorRT/tree/main/tools/Polygraphy

- [43] NVIDIA. 2022. _NVIDIA TensorRT_ . https://developer.nvidia.com/tensorrt

- [44] NVIDIA. 2024. _TensorRT-LLM_ . https://github.com/NVIDIA/TensorRT-LLM

- [45] OpenAI. 2024. _Video generation models as world simulators_ . https://openai.com/research/video-generation-models-as-world-simulators

- [46] Orange Pi. 2024. Orange Pi - Orangepi. http://www.orangepi.org/html/hardWare/computerAndMicrocontrollers/details/Orange-Pi-5.html.

- [47] Adam Paszke, Sam Gross, Francisco Massa, Adam Lerer, James Bradbury, Gregory Chanan, Trevor Killeen, Zeming Lin, Natalia Gimelshein, Luca Antiga, et al. 2019. Pytorch: An imperative style, high-performance deep learning library. _Advances in neural information processing systems_ 32 (2019), 8026–8037.

- [48] Kexin Pei, Yinzhi Cao, Junfeng Yang, and Suman Jana. 2017. Deepxplore: Automated whitebox testing of deep learning systems. In _proceedings of the 26th Symposium on Operating Systems Principles_ . 1–18.

- [49] Bo Peng, Eric Alcaide, Quentin Anthony, Alon Albalak, Samuel Arcadinho, Huanqi Cao, Xin Cheng, Michael Chung, Matteo Grella, Kranthi Kiran GV, et al. 2023. RWKV: Reinventing RNNs for the Transformer Era. _arXiv preprint arXiv:2305.13048_ (2023).

- [50] Dustin Podell, Zion English, Kyle Lacey, Andreas Blattmann, Tim Dockhorn, Jonas Müller, Joe Penna, and Robin Rombach. 2023. Sdxl: Improving latent diffusion models for high-resolution image synthesis. _arXiv preprint arXiv:2307.01952_ (2023).

- [51] Xue Qin, Hao Zhong, and Xiaoyin Wang. 2019. Testmig: Migrating gui test cases from ios to android. In _Proceedings of the 28th ACM SIGSOFT International Symposium on Software Testing and Analysis_ . 284–295.

- [52] Chitwan Saharia, William Chan, Saurabh Saxena, Lala Li, Jay Whang, Emily L Denton, Kamyar Ghasemipour, Raphael Gontijo Lopes, Burcu Karagol Ayan, Tim Salimans, et al. 2022. Photorealistic text-to-image diffusion models with deep language understanding. _Advances in Neural Information Processing Systems_ 35 (2022), 36479–36494.

- [53] Graham Sellers and John Kessenich. 2016. _Vulkan programming guide: The official guide to learning vulkan_ . Addison-Wesley Professional.

- [54] Qidong Su, Chuqin Geng, Gennady Pekhimenko, and Xujie Si. 2023. TorchProbe: Fuzzing Dynamic Deep Learning Compilers. In _Asian Symposium on Programming Languages and Systems_ . Springer, 310–331.

- [55] Philippe Tillet, Hsiang-Tsung Kung, and David Cox. 2019. Triton: an intermediate language and compiler for tiled neural network computations. In _Proceedings of the 3rd ACM SIGPLAN International Workshop on Machine Learning and Programming Languages_ . 10–19.

- [56] Hugo Touvron, Louis Martin, Kevin Stone, Peter Albert, Amjad Almahairi, Yasmine Babaei, Nikolay Bashlykov, Soumya Batra, Prajjwal Bhargava, Shruti Bhosale, et al. 2023. Llama 2: Open foundation and fine-tuned chat models. _arXiv preprint arXiv:2307.09288_ (2023).

- [57] Haoyu Wang, Junjie Chen, Chuyue Xie, Shuang Liu, Zan Wang, Qingchao Shen, and Yingquan Zhao. 2023. MLIRSmith: Random Program Generation for Fuzzing MLIR Compiler Infrastructure. In _2023 38th IEEE/ACM International Conference on Automated Software Engineering (ASE)_ . IEEE, 1555–1566.

- [58] Jiannan Wang, Thibaud Lutellier, Shangshu Qian, Hung Viet Pham, and Lin Tan. 2022. EAGLE: creating equivalent graphs to test deep learning libraries. In _Proceedings of the 44th International Conference on Software Engineering_ . 798–810.

- [59] Zihan Wang, Pengbo Nie, Xinyuan Miao, Yuting Chen, Chengcheng Wan, Lei Bu, and Jianjun Zhao. 2023. GenCoG: A DSL-Based Approach to Generating Computation Graphs for TVM Testing. In _Proceedings of the 32nd ACM SIGSOFT International Symposium on Software Testing and Analysis_ . 904–916.

- [60] Anjiang Wei, Yinlin Deng, Chenyuan Yang, and Lingming Zhang. 2022. Free lunch for testing: Fuzzing deep-learning libraries from open source. In _Proceedings of the 44th International Conference on Software Engineering_ . 995–1007.

- [61] Thomas Wolf, Lysandre Debut, Victor Sanh, Julien Chaumond, Clement Delangue, Anthony Moi, Perric Cistac, Clara Ma, Yacine Jernite, Julien Plu, Canwen Xu, Teven Le Scao, Sylvain Gugger, Mariama Drame, Quentin Lhoest, and Alexander M. Rush. 2020. Transformers: State-of-the-Art Natural Language Processing. Association for Computational Linguistics, 38–45. https://www.aclweb.org/anthology/2020.emnlp-demos.6

- [62] Danning Xie, Yitong Li, Mijung Kim, Hung Viet Pham, Lin Tan, Xiangyu Zhang, and Michael W. Godfrey. 2022. DocTer: Documentation-Guided Fuzzing for Testing Deep Learning API Functions. In _Proceedings of the 31st ACM SIGSOFT International Symposium on Software Testing and Analysis_ (Virtual, South Korea) _(ISSTA 2022)_ . Association for Computing Machinery, New York, NY, USA, 176–188. https://doi.org/10.1145/3533767.3534220

- [63] Chenyuan Yang, Yinlin Deng, Jiayi Yao, Yuxing Tu, Hanchi Li, and Lingming Zhang. 2023. Fuzzing automatic differentiation in deep-learning libraries. In _2023 IEEE/ACM 45th International Conference on Software Engineering (ICSE)_ . IEEE, 1174–1186.

- [64] Andreas Zeller and Ralf Hildebrandt. 2002. Simplifying and isolating failure-inducing input. _IEEE Transactions on Software Engineering_ 28, 2 (2002), 183–200.

- [65] Lianmin Zheng, Liangsheng Yin, Zhiqiang Xie, Jeff Huang, Chuyue Sun, Cody Hao Yu, Shiyi Cao, Christos Kozyrakis, Ion Stoica, Joseph E Gonzalez, et al. 2023. Efficiently programming large language models using sglang. _arXiv e-prints_ (2023), arXiv–2312.

- [66] Hao Zhong, Suresh Thummalapenta, Tao Xie, Lu Zhang, and Qing Wang. 2010. Mining API mapping for language migration. In _Proceedings of the 32nd ACM/IEEE International Conference on Software Engineering-Volume 1_ . 195–204.
