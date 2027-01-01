# Coverage-Guided Tensor Compiler Fuzzing with Joint IR-Pass Mutation

> **Paper metadata**
>
> - **Authors:** Jiawei Liu, Yuxiang Wei, Sen Yang, Yinlin Deng, Lingming Zhang
> - **Published:** 2022-02-21
> - **Venue:** arXiv (no publication venue in its registry records)
> - **Identifier:** `arXiv:2202.09947v1`
> - **Source URL:** https://arxiv.org/abs/2202.09947v1
> - **Edition:** arxiv:2202.09947v1
> - **Ingest source:** `README/Papers/pdfs/2022-liu-coverage-guided-tensor-compiler-fuzzing-joint.pdf`
> - **PDF SHA-256:** `b9cc27733f0e9d86e4bb645bb52fc494cf1dcc6a7065aeab5f76d8dc15aacc6a`
> - **HTML SHA-256:** `9975b66d5833b78e98d4de874ed4c761593c9918edc83299e2ed4a3e97e024cb`
> - **Evidence Digest:** `093d9c4f3470bae4c4a19dc0c39e78b4f75f5b3fe8214aa712333a535d746000`
> - **Ingested:** 2027-01-01
> - **Transcription method:** arxiv-html-to-md.py (exact-version HTML5 AST, gated by check-cleanup.py --mode pdf-html --html-source)
> - **Published DOI:** `10.1145/3527317`
> - **Published Venue:** Proceedings of the ACM on Programming Languages
> - **Published Date:** 2022-04-29; first posted to arXiv 2022-02-21
> - **Published URL:** https://doi.org/10.1145/3527317

## Related repository material

- **Papers:** [NNSmith: Generating Diverse and Valid Test Cases for Deep Learning Compilers](./2022-liu-nnsmith-generating-diverse-valid-test-cases.md) — cites this paper (DOI 10.1145/3527317)
- **Papers:** [Fuzzing Deep Learning Compilers with HirGen](./2023-ma-fuzzing-deep-learning-compilers-hirgen.md) — cites this paper (DOI 10.1145/3527317)
- **Papers:** [Fuzzing Automatic Differentiation in Deep-Learning Libraries](./2023-yang-fuzzing-automatic-differentiation-deep-learning-libraries.md) — cites this paper (DOI 10.1145/3527317)
- **Papers:** [WhiteFox: White-Box Compiler Fuzzing Empowered by Large Language Models](./2024-yang-whitefox-white-box-compiler-fuzzing-empowered.md) — cites this paper (DOI 10.1145/3527317)
- **Papers:** [Exploring Robustness of Image Recognition Models on Hardware Accelerators](./2025-louloudakis-exploring-robustness-image-recognition-models-hardware.md) — cites this paper (DOI 10.1145/3527317)
- **Papers:** [Varia: Multi-Dimensional and Pass-Targeted Differential Testing of Machine Learning Compilers](./2026-hou-varia-multi-dimensional-pass-targeted-differential.md) — cites this paper (DOI 10.1145/3527317)
- **Papers:** [Tensor-Algebraic Property Skeletons: Guiding Agents to Construct Semantic Oracles for DL Compilers](./2026-qiu-tensor-algebraic-property-skeletons-guiding-agents.md) — cites this paper (DOI 10.1145/3527317)

- **Plan & brief:** [Plan 002 — Verification pipeline](../Plans/002-verification-pipeline-and-ergonomics-plan.md) · [Research brief](../Guides/.briefs/inference-verification-methodology-find-papers-brief.md) — this search collected the paper for its kernel, scheduler or measurement verification method.

---

Conference: ; ;

## Abstract.

In the past decade, Deep Learning (DL) systems have been widely deployed in various application domains to facilitate our daily life, e.g., natural language processing, healthcare, activity recognition, and autonomous driving. Meanwhile, it is extremely challenging to ensure the correctness of DL systems (e.g., due to their intrinsic nondeterminism), and bugs in DL systems can cause serious consequences and may even threaten human lives. In the literature, researchers have explored various techniques to test, analyze, and verify DL models, since their quality directly affects the corresponding system behaviors. Recently, researchers have also proposed novel techniques for testing the underlying operator-level DL libraries (such as TensorFlow and PyTorch), which provide general binary implementations for each high-level DL operator and are the foundation for running DL models on different hardware platforms. However, there is still limited work targeting the reliability of the emerging tensor compilers (also known as DL compilers), which aim to automatically compile high-level tensor computation graphs directly into high-performance binaries for better efficiency, portability, and scalability than traditional operator-level libraries. Therefore, in this paper, we target the important problem of tensor compiler testing, and have proposed Tzer, a practical fuzzing technique for the widely used TVM tensor compiler. Tzer focuses on mutating the low-level Intermediate Representation (IR) for TVM due to the limited mutation space for the high-level IR. More specifically, Tzer leverages both general-purpose and tensor-compiler-specific mutators guided by coverage feedback for diverse and evolutionary IR mutation; furthermore, since tensor compilers provide various _passes_ (i.e., transformations) for IR optimization, Tzer also performs pass mutation in tandem with IR mutation for more effective fuzzing. Our experimental results show that Tzer substantially outperforms existing fuzzing techniques on tensor compiler testing, with 75% higher coverage and 50% more valuable tests than the 2nd-best technique. Also, different components of Tzer have been validated via ablation study. To date, Tzer has detected 49 previously unknown bugs for TVM, with 37 bugs confirmed and 25 bugs fixed (PR merged).

###### Keywords:

Fuzzing, Compiler Testing, Machine Learning Systems

## 1. Introduction

With the recent advance of deep learning (DL), DL systems have been pervasively deployed in various application domains to facilitate our daily life, including natural language processing (Young et al., 2018; Devlin et al., 2018; Vaswani et al., 2017), healthcare (Miotto et al., 2018; Esteva et al., 2019), activity recognition (Cao et al., 2019; Kreiss et al., 2019; Guo et al., 2021), and autonomous driving (Rao and Frtunikj, 2018; Grigorescu et al., 2020). Meanwhile, it is extremely challenging to ensure the correctness of DL systems (e.g., due to their intrinsic nondeterminism), and any bug in such decision-making systems can potentially bring serious consequences or accidents (e.g., the life-threatening autonomous-driving failures (Garcia et al., 2020)).

To date, a large body of prior work has been dedicated to testing, analyzing, and verifying DL models since their quality directly affects the behaviors of DL systems. For example, various techniques have been designed to generate adversarial or edge-case model inputs for testing DL models, including DeepXplore (Pei et al., 2017), DeepTest (Tian et al., 2018), DeepRoad (Zhang et al., 2018), TensorFuzz (Odena et al., 2019), and DeepBillboard (Zhou et al., 2020). In recent years, in addition to the algorithmic/model aspect, researchers also realized the importance of ensuring the correctness of the underlying DL infrastructure supports, and have proposed novel techniques (Wang et al., 2020; Pham et al., 2019) specifically targeting operator-level DL libraries, such as TensorFlow (Abadi et al., 2016) and PyTorch (Paszke et al., 2019). Meanwhile, computation-intensive DL models are being developed everywhere nowadays; early operator-level libraries, which usually only provide a fixed binary for a limited number of platforms, are hardly generalizable and scalable. Therefore, DL engineers and researchers have been building an ultimate solution, tensor compilers (Chen et al., 2018; Lattner et al., 2020; Ragan-Kelley et al., 2013; Rotem et al., 2018) (also known as DL compilers), to essentially tackle the challenges in performance, portability, and flexibility. However, to our best knowledge, there is limited work specifically targeting the reliability of the emerging tensor compilers.

Ensuring the correctness and reliability of tensor compilers is essential for the rise of compilation-based DL infrastructure. Nonetheless, the complicated software stack of tensor compilers makes it non-trivial for writing hand-crafted unit tests. For example, in TVM (Chen et al., 2018) (one of the biggest and most widely used tensor compiler projects), there are over 117k lines of Python code specifically targeting unit testing!Designing automated testing techniques for tensor compilers is important but also quite challenging. First, the compiler stack is _deep_, meaning that an input model needs to be compiled through various phases (including numerous parsing, lowering, and optimization passes) to produce the final target code. Second, the compiler stack is _wide_, meaning that there are innumerable possibilities for composing a single intermediate representation (IR) file or an optimization sequence, let alone their combinations if taking various targets and execution backends into account.

Although some existing fuzzing techniques can potentially be adopted for testing tensor compilers, they are not able to handle the complex compiler infrastructure well. For example, general-purpose binary fuzzers (Zalewski, 2018; Serebryany, 2016) can hardly generate syntactically- and semantically-valid inputs, wasting the majority of time fuzzing the lexical parsing components. Prior operator-level DL-library testing techniques (Wang et al., 2020) systematically mutate on the input model seeds to generate diverse model architectures, and can potentially be generalized to most DL infrastructures; however, they are not tailored for tensor compiler testing as they do not consider triggering different optimizations and are also too coarse-grained to generate light-weight yet valuable inputs (as demonstrated by our experimental results in § 5.1). To our best knowledge, the only existing work specifically targeting tensor compiler fuzzing, TVMFuzz (Pankratz, 2020), employs a generation-based approachto automatically generate arbitrary low-level IRs for fuzzing TVM.However, it suffers from the common limitations of generation-based fuzzing techniques (Holler et al., 2012; Yang et al., 2011), e.g., it is challenging to simulate realistic programs to cover deep code paths and the fuzzing process lacks valid guidance; also, it fails to consider the rich search space of possible optimization pass sequences for tensor compilers. As a result, it could only find out very shallow front-end bugs and its coverage growth converges at an early stage (as also confirmed by our experimental results).

In this paper, we focus on practical tensor compiler fuzzing and have made the following design choices. First, we target low-level IR mutation due to the coarse-grained and limited mutation space for high-level IR mutation (Wang et al., 2020). Second, we propose the first coverage-guided fuzzing approach for testing tensor compilers, as coverage feedback has been demonstrated to be powerful for exploring deep code paths efficiently in general (Li et al., 2018). Following traditional coverage-guided fuzzers (Zalewski, 2018; Serebryany, 2016), in each iteration, we randomly choose an IR file from a seed pool for mutation and add the newly mutated IR file into the pool only when it triggers new coverage. Meanwhile, instead of relying on the bit-level mutators widely adopted in traditional fuzzers, we develop a set of general-purpose and tensor-compiler-specific mutators for more targeted and effective IR mutation. Third, since a large number of optimization passes can form a pass sequence and potentially be applied to the same IR file to trigger different compiler behaviors, we further build a novel coverage-guided fuzzing strategy to perform joint mutations of both IR and optimization passes for more exhaustive tensor compiler testing. Although our design is general for different tensor compilers, in this paper, we mainly focus on the TVM compiler and have implemented a practical TVM fuzzing technique named Tzer. To evaluate the effectiveness of Tzer, we have performed an extensive study to compare Tzer against LibFuzzer (Serebryany, 2016) (a state-of-the-art general-purpose fuzzer), LEMON (Wang et al., 2020) (a state-of-the-art high-level IR fuzzer for DL libraries), and TVMFuzz (Pankratz, 2020) (the only existing low-level IR fuzzer for TVM). Furthermore, we have rigorously evaluated the importance and necessity for all the design choices of Tzer. In summary, the primary contributions of this work go as follows:

- •

**Novelty**: This paper presents the first coverage-guided fuzzing technique specifically targeting tensor compilers. More specifically, we have designed various general-purpose and tensor-compiler-specific mutators as well as the joint mutation of both IR and optimization passes for effective tensor compiler fuzzing.

- •

**Implementation**: We have implemented the proposed technique as a practical fuzzer (named Tzer) for the TVM compiler. Tzer is mainly implemented by over 8.7k lines of Python code together with $\sim$150 lines of C++ code for extending the LLVM Coverage Sanitizer. Tzer has been open-sourced at: `https://github.com/Tzer-AnonBot/tzer`.

- •

**Study**: We have performed an extensive study to compare Tzer against existing fuzzers for testing TVM, and have also rigorously validated the contribution of each component of Tzer. The experimental results show that Tzer is able to substantially outperform state-of-the-art fuzzers with 75% higher coverage and 50% more valuable tests compared with the 2nd-best fuzzer. Furthermore, different components of Tzer all contribute to its final effectiveness. To date, among 49 unique new bugs (Footnote 1: We count the number of bugs by unique root fixes (see § 4.4).) found by Tzer, 37 bugs have been confirmed and 25 of them have been fixed and merged to the main branch of TVM.

## 2. Background and Related Work

### 2.1. Tensor Compilers

Figure 1. Compilation Flow of TVM.

The computation of deep learning models can be logically described in the dataflow model (Wongsuphasawat et al., 2017), which is commonly called the _computation graph_ (Jia et al., 2019). A computation graph consists of a number of operators (e.g., convolution, max pooling, and many other tensor operations), each of which transforms one or multiple input tensors (i.e., multi-dimensional arrays) into a series of output tensors. Given the computation graph description, there are mainly two approaches for existing DL software to compute it. Previously, for fast software delivery, ML engineers implemented various operator-level DL libraries, such as TensorFlow (Abadi et al., 2016) and PyTorch (Paszke et al., 2019), whose operators are implemented with fixed and hand-optimized kernel functions. However, hand-crafted optimization is time-consuming in the long run and a fixed binary cannot meet the ultimate performance requirements for all hardware vendors. Therefore, to fundamentally resolve those challenges, recently DL infrastructures have been focusing on developing tensor compilers (Chen et al., 2018; Google, 2016; Rotem et al., 2018; Intel, 2017; Jin et al., 2020; Zhao et al., 2021; Tillet et al., 2019) to automatically generate best-in-class target code for different vendors or even architectures.

Figure 1 illustrates the compilation flow of TVM (Chen et al., 2018), one of the most widely-used and advanced tensor compilers (other tensor compilers including XLA (Google, 2016) and Glow (Rotem et al., 2018) also follow such logical flow). First, tensor compilers will transform 3rd-party model files into their own graph representation (i.e., Relay IR in TVM). Furthermore, a sequence of optimizations (known as _passes_ or _transformations_) is applied for either high-level graph IRs and low-level Tensor IRs (TIR). Within a pass sequence, each pass iteratively transforms an IR to a new IR to either optimize the computation or propagate valuable information for upcoming optimizations. Once the low-level IR is ultimately optimized, the code generation component will produce corresponding binaries for different targets (i.e., NVIDIA GPU, X86 CPU, etc.)

Existing work on DL-library testing (Wang et al., 2020; Pham et al., 2019) mainly focuses on generation/mutation at the graph level. Contrastingly, for tensor compilers, we target the low-level representation since there are many limitations if the input files are simply constructed via such graph-level abstraction. First, low-level IRs are closer to code generation and optimization which can guide the fuzzers to find deeper compiler bugs. Second, there is a limited search space for graph-level construction since deep learning operators are too coarse-grained and it suffers from various shape constraints. Furthermore, graph-level representation can be lowered to concrete low-level IR but not vice versa. In this work, we have empirically compared our Tzer technique that operates on the low-level IRs with state-of-the-art DL-library fuzzer, LEMON (Wang et al., 2020), which performs graph-level model mutation. The evaluation results also confirm that LEMON generates 7.7x less valuable tests (i.e., the tests that are compilable and can trigger new compiler coverage) compared with Tzer.

### 2.2. Fuzzing

Fuzzing (Zalewski, 2018; Serebryany, 2016; Lemieux and Sen, 2018; Fioraldi et al., 2020; Böhme et al., 2017), known as an advanced automatic testing technique, has been widely employed to efficiently detect software bugs in the wild. The key features of fuzzing, is the extreme 1) _efficiency_: no heavy-weight analysis is required, and 2) _simplicity_: fuzzers are mostly general-purpose and could be as easily employed as compiling a program and then executing it.

The big idea of fuzzing, is to generate randomized inputs in sharp and explore unexpected behaviors (e.g., crashes) of the program under test. One of the most effective techniques of fuzzing is called the coverage-guided fuzzing (CGF), which is a _mutation-based_ approach that leverages coverage feedback to focus on test inputs (known as _seeds_) that have achieved new coverage, instead of doing so in a randomized fashion.

The idea of CGF has led to many existing general-purpose binary fuzzers both in industry and in research (Zalewski, 2018; Serebryany, 2016; Böhme et al., 2017; Fioraldi et al., 2020; Lemieux and Sen, 2018). AFL (Zalewski, 2018) is one of the pioneers among CGF tools that have found numerous vulnerabilities in diverse applications. The development of AFL has inspired many further enhancements and extensions. AFLFast (Böhme et al., 2017) further leverages the Markov chain to model CGF as a systematic exploration of its state space and develops a set of power schedules and search strategies to focus on low-frequency paths. FairFuzz (Lemieux and Sen, 2018), which outperforms AFLFast in its evaluation, prioritizes seeds that hit rare branches, instead of rare paths, and develops a mutation mask algorithm to bias mutation towards producing inputs that hit such rare branches. AFL++ (Fioraldi et al., 2020) further incorporates state-of-the-art fuzzing research ideas into one useful tool, which is prospective to be a new baseline tool for future research in Fuzzing. LibFuzzer (Serebryany, 2016) has been widely recognized as one of the most representative coverage-guided fuzzers that builds in-process fuzzing loop and powerful evolutionary fuzzing engine with its integration with the LLVM infrastructure (Lattner, 2002). It has been under active development and keeping adopting the most recent and influential research ideas (Böhme et al., 2020).

In addition to general-purpose fuzzers, CGF has also inspired many domain-specific fuzzers. Die (Park et al., 2020), an aspect-preserving evolutionary fuzzing technique for JavaScript, has been shown to outperform state-of-the-art JavaScript fuzzers in terms of both bug discovery and valid test input generation. Squirrel (Zhong et al., 2020) is a database management system (DBMS) fuzzer that takes language validity into consideration during fuzzing, which has found numerous bugs in DBMSs including SQLite, MySQL, PostgreSQL, and MariaDB. FuzzChick (Lampropoulos et al., 2019), an extension of QuickChick (Dénès et al., 2014), incorporates coverage guidance to perform property-based testing for Coq programs, and has been shown to perform far better than the vanilla QuickChick with the help of coverage guidance.

The existing general-purpose fuzzers cannot be simply applied here for tensor compilers like TVM because tensor compilers require structural IRs in specific form as input, which does not have a direct correspondence to the binary stream. Furthermore, many traditional compiler fuzzing techniques (Yang et al., 2011; Le et al., 2014; Zhang et al., 2017), though also theoretically general and applicable, are insufficient for tensor compiler fuzzing as they are not tailored for such purposes. For instance, the well-known EMI (Le et al., 2014) is general for any compilers supporting control flows. However, it is not suitable for DL computation as most existing DL models are static graphs (i.e., no control flows) mainly except for some RNN models. In addition, in TVM the de facto compilation mode (i.e., the “graph” mode) requires constant input tensor shape so that any control flows related to shape sizes can be statically inferred to allow maximum optimization (e.g., unrolling loops in an optimal way), making it unsuitable for applying EMI. To date, there are very few domain-specific fuzzers for tensor compilers, with TVMFuzz (Pankratz, 2020) being the only existing fuzzer specifically targeting TVM to our knowledge. Therefore, this paper aims to build a practical fuzzing technique specifically targeting modern tensor compilers.

## 3. Approach

In this section, we present the detailed design of Tzer, a practical tensor compiler fuzzer via coverage-guided joint IR-Pass mutation. Figure 2 illustrates the overview of Tzer. As shown in the figure, like traditional coverage-guided fuzzing work (Li et al., 2018), Tzer maintains a seed pool to store interesting seeds (i.e., the test inputs that can trigger new coverage) for further mutations. Different from prior work that mainly maintains the input files within the seed pool, Tzer maintains two dimensions of information in the seed pool (i.e., both IR files and their corresponding optimization pass sequences) for effective joint IR-pass mutation.

During the fuzzing process, for each pair of IR and pass sequence from the seed pool, Tzer will apply the corresponding mutation strategies to generate a new input pair in each iteration. For example, Tzer applies both general-purpose and tensor-compiler-specific mutators on IR files to generate new IR files, and applies pass mutation to randomly generate a new pass sequence. Then, for each newly generated IR-pass pair, Tzer leverages the tensor compiler under test (i.e., TVM in this work) to compile IR with the corresponding pass sequence and collect the compiler coverage information. Any input pairs that violate the test oracles are reported, while any input pairs that can help trigger new compiler coverage are further fed back to the seed pool for generating more valuable inputs. In this way, the generated inputs can cover more and more code for tensor compilers, and can detect more and more potential bugs. The fuzzing loop will terminate until the allowed time/resource budget runs out.

In the remainder of this section, we will first present the detailed algorithm design for our fuzzing loop (§ 3.1). Then, we will present the details for our general-purpose mutators (§ 3.2) and tensor-compiler-specific mutators (§ 3.3). Finally, we will briefly discuss the test oracle information used in this work (§ 3.4).

Figure 2. Overview of Tzer

### 3.1. Fuzzing Loop

**Algorithm 1** Tzer Fuzzing Loop

**1** **Function** _Fuzz(*set of initial seeds $S\_{0}$, time budget $T$, pass mutation frequency control $N\_{max}$*)_**:**

**2** $\mathcal{S}\leftarrow S_{0}$

**3** $C_{total}\leftarrow\bigcup_{i\in S_{0}}\textsc{Coverage}(i)$

**4** **while** _within time budget $T$_ **do**

**5** $\langle F,P,N\rangle\leftarrow\textsc{Select}(\mathcal{S})$

**6** **if** _$N=N\_{max}$_ **then**

**7** $P^{\prime}\leftarrow\textsc{MutatePass}(P)$

**8** $err,cov\leftarrow$ ExecuteTVM($F,P^{\prime}$)

**9** **if** _$\exists err$_ **then**

**10** Report($F,P^{\prime}$)

**11** **else if** _$cov\nsubseteq C\_{total}$_ **then**

**12** $C_{total}\leftarrow C_{total}\cup cov$

**13** Update($\mathcal{S},\langle F,P^{\prime},0\rangle$)

**14** **else**

**15** Update($\mathcal{S},\langle F,P,0\rangle$)

**16** Continue

**17** $F^{\prime}\leftarrow\textsc{MutateIR}(F)$

**18** $err,cov\leftarrow$ ExecuteTVM($F^{\prime},P$)

**19** **if** _$\exists err$_ **then**

**20** Report($F^{\prime},P$)

**21** **else if** _$cov\nsubseteq C\_{total}$_ **then**

**22** $\mathcal{S}\leftarrow\mathcal{S}\cup\langle F^{\prime},P,0\rangle$

**23** $C_{total}\leftarrow C_{total}\cup cov$

**24** Update($\mathcal{S},\langle F,P,0\rangle$)

**25** **else**

**26** Update($\mathcal{S},\langle F,P,N+1\rangle$)

Algorithm 1 presents the detailed design of our main Tzer fuzzing loop. The algorithm only takes three inputs, including the initial seed pool ($S_{0}$), the time budget ($T$), and the parameter for controlling the interleaving of IR and pass mutations ($N_{max}$). Different from all prior work on evolutionary coverage-guided fuzzing (Zalewski, 2018; Serebryany, 2016), the seed pool of Tzer maintains two dimensions of information for effective tensor-compiler fuzzing, i.e., both the IR files and their corresponding pass sequences. Thus, we can denote each input for Tzer as a pair $\langle F,P\rangle$, where $F$ represents an IR file while $P$ represents the corresponding pass sequence for the IR. In the algorithm, we further extend $\langle F,P\rangle$ into $\langle F,P,N\rangle$ to additionally consider the interleaving control $N$ for the join IR-pass mutation. With the interleaving control $N$, for each seed input IR file $F$, Tzer can 1) keep mutating $F$ with $P$ if such mutations were rewarding, and 2) also occasionally (controlled by $N$) seek a better $P^{\prime}$ to pair with $F$ when the current $P$ get stuck in local minima.

The main algorithm of Tzer is similar to traditional evolutionary fuzzers, except for the additional code logic added to handle the additional pass mutation (highlighted in colored boxes). Basically, Tzer first initializes the seed pool with pairs of IR files and pass sequences, as well as setting $N$=0 for all pairs (Line 1). For example, in this work, the initial seed pool consists of all possible model architectures in the TVM model zoo (Community, 2020) with randomly generated pass sequences. The coverage achieved by the initial seed inputs is also collected to evaluate newly generated inputs (Line 1). Then, Tzer will go through the main loop for generating new inputs (Lines 1-1).

In each iteration, Tzer will randomly fetch an input tuple from the seed pool. If the current $\langle F,P\rangle$ pair cannot trigger any new coverage during the past $N_{max}$ consecutive IR mutations (Line 1), Tzer will try to mutate the pass sequence $P$ into another random sequence $P^{\prime}$ in the hope that $P^{\prime}$ will bring this input pair to a better state for further mutations (Line 1). The coverage and error information will be recorded when compiling the input pair $\langle F,P^{\prime}\rangle$ with the compiler under test (Line 1). In case of any error, the input pair will be reported to the developers. If $P^{\prime}$ does help trigger new coverage, the total coverage information will be updated (Line 1); the input pair $\langle F,P,N\rangle$ in the seed pool will also be updated to $\langle F,P^{\prime},0\rangle$ since it is more promising to go with $P^{\prime}$ in future runs on mutating $F$ (Lines 1). If $P^{\prime}$ does not help trigger new coverage, Tzer simply clears the interleaving control counter to 0 to allow more file mutations with the current $P$ (Line 1). This indicates that we do not perform consecutive pass mutations for any seed input regardless of the coverage outcome. The reason is that mutating pass sequences is not as rewarding as mutating IR files in general, and we only need _occasional_ pass mutation (controlled via $N$) to guide the evolutionary process to more promising states to avoid local minima.

On the other hand, if the fetched input tuple has not failed to trigger new coverage for $N_{max}$ consecutive IR mutations, Tzer will go ahead to further mutate the IR file following a very similar process to traditional fuzzers. Tzer first mutates the IR $F$ into $F^{\prime}$ by selecting one mutator among the mutator pool (including 3 general-purpose and 3 domain-specific mutators), and then collects the result information for compiling the pair $\langle F^{\prime},P\rangle$ (Lines 1 and 1). In case of any error, the input pair will be reported. If $F^{\prime}$ does help trigger new coverage, the new IR file with the current $P$ will be inserted into the seed pool for future runs (Line 1). The total coverage information will also be updated (Line 1). Different from prior fuzzers, Tzer also needs to update the original seed pair to $\langle F,P,0\rangle$ since it helped trigger new coverage (Line 1); also, if $F^{\prime}$ did not help achieve new coverage, the original seed pair will be updated to $\langle F,P,N+1\rangle$ to record the current attempt that failed to trigger new coverage (Line 1).

Theoretically, some specific $\langle F,P\rangle$ might fail due to 1) lack of pass dependency, or 2) pass/IR incompatibility, resulting in waste of time for compiling invalid $\langle F,P\rangle$. Executing too many invalid compilations will make fuzzing process less efficient. The evolutionary joint IR-Pass mutation (Algorithm 1) can easily avoid such frequent invalid compilation by design. As is shown in Line 1, only valid $\langle F,P\rangle$ with new coverage will be added into the seed pool $\mathcal{S}$, whereas the invalid and ineffective ones will be ignored to keep seed pool filled with compilable samples during evolutionary fuzzing process.

In this way, after being launched, the algorithm can then continuously generate valuable IR and pass sequence pairs for triggering tensor-compiler bugs.

### 3.2. General-Purpose Mutation

Following prior work on fuzzing programming languages (Zhong et al., 2020; Holler et al., 2012; Lampropoulos et al., 2019), we design a general-purpose IR mutation approach.In addition, program analysis techniques are integrated into mutation to ensure syntax correctness and to mitigate semantic errors. This is because, to dig high-quality bugs in the code generation and optimization phases of a compiler, the produced IRs should be able to pass standard pre-condition checks (e.g., syntax checks and semantics checks). In the remainder of this section, we first introduce our definition of the low-level Tensor IR (TIR) of TVMand then elaborate on the the mutation details.

Figure 3. The process of IR mutation. Node types are differentiated using background colors, while expression types are differentiated using border colors. Each label around the node denotes a node type or an expression type. Each label on the node denotes a constructor or a primitive. The `VarInjection` constructor in Table 1 is illustrated by switching the background color of the `Var` node.

We first discuss the abstract syntax tree (AST) of TIR since it is the entry point of TVM’s compilation. Figure 3a depicts a simplified TIR AST sample. The AST tree contains different types of nodes, with the root node representing the input IR to the compiler. As is shown Figure 3a, the type of the root node is **PrimFunc** which stands for the basic function type in TIR. The `While` node is of type **Stmt** while the `EQ` and `GT` nodes are of type **PrimExpr**. The corpus of all node types can be defined as

$$
\mathbf{NodeTypes}=\{\mathit{NodeType}_{1},\mathit{NodeType}_{2},\dots,\mathit{NodeType}_{n}\}. \tag{1}
$$

We assume these types are disjoint (e.g., no subtype relation), but our implementation leverages the concept of _constructor_ to simulate the original subtype relations. For each type, there could be multiple _constructors_, which are functions/operators from one or more node types to one return node type, generally having the signature

$$
(\mathit{NodeType}_{i_{1}},\mathit{NodeType}_{i_{2}},\dots,\mathit{NodeType}_{i_{p}})\to\mathit{NodeType}_{i_{r}}. \tag{2}
$$

Some types also have _primitives_, which are values that cannot be broken down into subparts (i.e., leaf nodes).

Table 1 shows a detailed list of common TIR AST node types, constructors, and primitives. Note that `VarInjection`, one _constructor_ of **PrimExpr**, is added by us to switch the variable from type **Var** to **PrimExpr** without changing its internal value.This is required because **Var** is a _subtype_ of **PrimExpr** in the implementation of TIR by TVM, which means each **Var** is implicitly a **PrimExpr**, but in our definition, we assume no subtype relation. By using injective constructors, this could be easily expressed.

| Node Type                                                                                                                                                                                                                                                                                                                                                             | Constructors and Primitives                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **PrimFunc.** Function type, the input type of the compiler.                                                                                                                                                                                                                                                                                                          | $\begin{aligned} &\texttt{PrimFunc}:(\textbf{{Var}}^{_},\textbf{{Stmt}})\to\textbf{{PrimFunc}}\\ &\texttt{PrimFunc}:(\textbf{{Var}}^{_},\textbf{{Stmt}},\textbf{{Buffer}})\to\textbf{{PrimFunc}}\\ \end{aligned}$                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| **Buffer.** Buffer type, describing the storage of data.                                                                                                                                                                                                                                                                                                              | $\begin{aligned} &\texttt{decl\_buffer}:(\textbf{{Shape}},\textbf{{DataType}})\to\textbf{{Buffer}}\\ \end{aligned}$                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| **DataType.** Basic numeric data types for variables and expressions, including integer, boolean, floating point, etc.                                                                                                                                                                                                                                                | $\begin{aligned} &\texttt{float32}:\textbf{{DataType}}\\ &\texttt{int32}:\textbf{{DataType}}\\ &\texttt{uint32}:\textbf{{DataType}}\\ &\texttt{bool}:\textbf{{DataType}}\\ \end{aligned}$                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| **Var.** Variable type, used for variable declaration and as expressions.                                                                                                                                                                                                                                                                                             | $\begin{aligned} &\texttt{Var}:(\mathit{name}:\textbf{{String}},\textbf{{DataType}})\to\textbf{{Var}}\end{aligned}$                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| **Stmt.** Statement type, the fundamental building block to form a function. There are sequential statements, control flow statements, etc. Particularly, statements constructed by the `For` constructor are central to many low level optimizations.                                                                                                                | $\begin{aligned} &\texttt{While}:(\textbf{{PrimExpr}},\textbf{{Stmt}})\to\textbf{{Stmt}}\\ &\texttt{For}:(\textbf{{Var}},\mathit{min}:\textbf{{PrimExpr}},\mathit{extent}:\textbf{{PrimExpr}},\textbf{{ForKind}},\textbf{{Stmt}})\to\textbf{{Stmt}}\\ &\texttt{IfThenElse}:(\textbf{{PrimExpr}},\textbf{{Stmt}},\textbf{{Stmt}})\to\textbf{{Stmt}}\\ &\texttt{LetStmt}:(\textbf{{Var}},\textbf{{PrimExpr}},\textbf{{Stmt}})\to\textbf{{Stmt}}\\ &\texttt{SeqStmt}:(\textbf{{Stmt}}^{_})\to\textbf{{Stmt}}\\ &\texttt{BufferStore}:(\textbf{{Buffer}},\textbf{{PrimExpr}},\mathit{indices}:\textbf{{PrimExpr}}^{_})\to\textbf{{Stmt}}\\ \end{aligned}$                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| **PrimExpr.** Expression type, the fundamental building block to form a statement. The constructors include basic operators that handle numeric values, buffers, etc. The `Call` constructor is responsible for constructing pre-defined _intrinsics_ by TVM. Each **PrimExpr** has a corresponding **DataType**, either specified explicitly or inferred implicitly. | $\begin{aligned} &\texttt{VarInjection}:(\textbf{{Var}})\to\textbf{{PrimExpr}}\\ &\texttt{And}:(\textbf{{PrimExpr}},\textbf{{PrimExpr}})\to\textbf{{PrimExpr}}\\ &\texttt{Or}:(\textbf{{PrimExpr}},\textbf{{PrimExpr}})\to\textbf{{PrimExpr}}\\ &\texttt{EQ}:(\textbf{{PrimExpr}},\textbf{{PrimExpr}})\to\textbf{{PrimExpr}}\\ &\texttt{GT}:(\textbf{{PrimExpr}},\textbf{{PrimExpr}})\to\textbf{{PrimExpr}}\\ &\texttt{LT}:(\textbf{{PrimExpr}},\textbf{{PrimExpr}})\to\textbf{{PrimExpr}}\\ &\texttt{Add}:(\textbf{{PrimExpr}},\textbf{{PrimExpr}})\to\textbf{{PrimExpr}}\\ &\texttt{Call}:(\textbf{{DataType}},\textbf{{Op}},\mathit{args}:\textbf{{PrimExpr}}^{_})\to\textbf{{PrimExpr}}\\ &\texttt{Let}:(\textbf{{Var}},\textbf{{PrimExpr}},\textbf{{PrimExpr}})\to\textbf{{PrimExpr}}\\ &\texttt{BufferLoad}:(\textbf{{Buffer}},\mathit{indices}:\textbf{{PrimExpr}}^{_})\to\textbf{{PrimExpr}}\\ &\texttt{FloatImm}:(\textbf{{DataType}},\textbf{{Float}})\to\textbf{{PrimExpr}}\\ &\texttt{IntImm}:(\textbf{{DataType}},\textbf{{Int}})\to\textbf{{PrimExpr}}\\ \end{aligned}$ |

Table 1. Example node types, constructors, and primitives of the AST of TIR for Figure 3. Some constructor could be overloaded or have the same name as their node types. The asterisk ‘_’ means a list type (e.g., $\mathtt{Var}^{_}$ in the two $\mathtt{PrimFunc}$ constructors means a list of $\mathtt{Var}$, which serves as parameters of a function). We also put several auxiliary labels in front of some parameter types to help understand the meaning of the parameter (e.g., “$\mathit{name}:\mathtt{String}$” in the $\mathtt{Var}$ constructor signature).

Each AST node can be recursively defined as either a primitive (leaf node) or an application of some constructor to other nodes (e.g., branch node). For simplicity, in our implementation of mutation approaches, some trivial branch nodes are treated as leaf nodes, including `Var`, `IntImm`, `FloatImm`, etc.As an example, the root node of the input IR in Figure 3a can be formally defined as

$$
\texttt{PrimFunc}([\mathtt{a},\mathtt{b}],\texttt{While}(\texttt{And}(\texttt{EQ}(\texttt{a},\texttt{5}),\texttt{GT}(\texttt{b},\texttt{3})),\texttt{...})):\textbf{{PrimFunc}}. \tag{3}
$$

The first step of our mutation approach is to randomly pick out one of the AST nodes of the given IR and regard it as a hole, which can then be filled up to produce an IR mutant. We call an IR with a hole at some position a _context_. For instance, in Figure 3b, we pick out the `And` node as a hole (denoted by $\square{}$) so that the corresponding context is

$$
\texttt{PrimFunc}([\texttt{a},\texttt{b}],\texttt{While}(\square{},\texttt{...})):\mathit{Context}. \tag{4}
$$

Based on the context, we can derive the _constraints_ to be satisfied (e.g., accessible variables of the hole) when filling the hole so that the filled IR could be correct. Formally, the constraints are a tuple of necessary information that helps determine the requirements when constructing a sub-expression in the hole. Specifically, for TIR, we consider the following information:

- •

_Desired AST node type (e.g., **PrimExpr**, **Stmt**, **Var**)._

- •

_Desired expression type (e.g., `int32`, `float32`, `bool`)._

- •

_Accessible variables under the current scope._

- •

_Declared buffers._ TIR uses the notion of “buffer” to store and load data. When we access a buffer, we should ensure it is already declared.

- •

_A boolean indicating whether the variables need to be bound._ TIR only allows a commented expression to have free variables.

As an example, for the context in Equation 4, the hole represents a condition check for the `While` node. Hence, in order to fill the hole, at least a boolean expression is needed. Also, any variable used should be bound to some binding occurrence (e.g., parameter `a` and `b`). Therefore, the constraints should be

$$
(\textbf{{PrimExpr}},\texttt{bool},[\texttt{a},\texttt{b}],[],\mathtt{true}):\mathit{Constraints}. \tag{5}
$$

Based on the derived constraints and the picked node, we perform a series of _mutations_ using the corresponding _mutator_ on the node following the constraints. Formally, each mutator has the signature

$$
(\mathit{AnyNodeType},\mathit{Constraints})\to\mathit{AnyNodeType}, \tag{6}
$$

where $\mathit{AnyNodeType}$ is a disjoint union of all possible $\mathit{NodeType}\in\mathbf{NodeTypes}$, i.e.,

$$
\mathit{AnyNodeType}=\bigsqcup{\mathbf{NodeTypes}}. \tag{7}
$$

We use a disjoint union here because our mutator is designed to operate on nodes of any node type and different node types should not overlap with each other in our definition.

Basically, we designed the following three general-purpose mutators, namely _Insertion_, _Deletion_, and _Replacement_:

**Insertion.** Regardless of the input node, Tzer simply returns a new node generated from scratch that satisfies the given constraints. This is done by Tzer’s generator, which is inspired by the prior generators in the random testing community (Claessen et al., 2015; Lampropoulos et al., 2017). The functionality of the generator is to produce IR ingredients/snippets based on the constraints and a _size_ parameter which indicates the node size of generated sub-IR, as is described in Figure 3c.In the figure, Tzer generates a new boolean `Let` node of type **PrimExpr**, and ensures that all the variable references have their corresponding binding occurrences (e.g., in the node $\texttt{LT}(\texttt{b},\texttt{c})$, `b` is introduced by the parameter list, and `c` is introduced by `Let`).

**Deletion.** Tzer checks the child nodes of the input node, filters out those satisfying the constraints, and randomly returns one of them. For example, in Figure 3c, we perform deletion on the `And` node by returning its right-hand side $\texttt{GT}(\texttt{b},\texttt{3})$, the ‘greater than’ node, which is a boolean expression with all variable references bound.

**Replacement.** For a primitive node, Tzer simply modifies its value, or returns another primitive based on the constraints. For a node constructed by some constructor, in the simplest case, Tzer randomly selects a constructor to substitute the existing one, in the restriction that after the substitution the node should satisfy the constraints given. More generally, Tzer randomly selects a constructor, trying to use the child nodes of the input node as components to fill the parameter list of the selected constructor; if there are parameters unable to fill, Tzer randomly generates one using the generator. This strategy is inspired by the $\mathtt{mutate}_{g}^{T}$ constructor of FuzzChick (Lampropoulos et al., 2019) for testing Coq programs except that Tzer considers different constraints. Figure 3c gives the simplest form of replacement, which just replaces the `And` constructor with the `Or` constructor.

### 3.3. Domain-Specific Mutation

Tensor compilers focus on optimizing domain-specific programs, e.g., programs with dense loops in particular. To optimize those hot spot program structures, existing tensor compilers (Chen et al., 2018; Intel, 2017; Google, 2016; Jin et al., 2020) leverage the concept of _pass_ to optimize the given IR or insert annotations containing valuable information for further optimization. To trigger the complex logic behind those optimization passes, general-purpose mutators, though versatile to handle different types of expressions, are still inefficient and not tailored to the specific domain that tensor compilers are built for.

For domain-specific compiler testing, in addition to the general-purpose mutators, we argue that it is also important to navigate the mutation towards the core components that the compilers specifically target (e.g., loop-oriented optimization, memory allocation, memory latency hiding, and parallelization (Li et al., 2020)). For example, deep and wide nested loops can be optimized with tiling (Park et al., 2003), multi-threading (Smith et al., 2014), and vectorization (Bjørstad et al., 1992) by a series of related passes (e.g., `UnrollLoop` and `LoopPartition`). Those passes have complex optimization rules for different domain-specific code structures (e.g., big loops, large buffer allocation, and thread scheduling) that general-purpose mutators can hardly target. Hence, according to the hot spot program patterns targeted by existing tensor compilers (Li et al., 2020; Chen et al., 2018; Ragan-Kelley et al., 2013; Zhao et al., 2021; Tillet et al., 2019), Tzer specifically designed 3 types of mutators: 1) _loop-nesting_ mutator for creating multifarious dense loop structures; 2) _memory-operation_ mutator for various memory allocation/store/load patterns at the index level; and 3) _thread-binding_ mutator for diversifying the parallel computation flows to generate interesting code patterns that tensor compilers particularly care about.

**Loop Nesting.** Tensor computation usually consists of a large number of nested loops. Even for the simplest element-wise expression, e.g., `C=C+1` with broadcasting, the loop structure of a common image tensor (whose dimensions are [height, width, channels]) will consist of 3 nested loops. To mimic such dense loops, we introduce the loop-nesting mutator to transform IRs with different loop structures.

First, Tzer randomly picks an AST node as the innermost loop body. Tzer then selects one out of the five TVM loop types (`serial`, `vectorize`, `unroll`, etc.), where each of them represents different control flow semantics. Given the loop type, Tzer inserts several loops with either constant or variable loop sizes (constant loops are likely to trigger loop unrolling while variable loops will block such optimization). For example, in step ❶ of Figure 4, 2 nested loops of type `unrolled` are inserted after mutation. Furthermore, according to loop variables under the current context, a random expression will be used to form the indices (`[i*16+j]`). Notably, TVM also annotates loop attributes for concrete optimization in code generation. e.g., `unroll_max_steps`, and further tunes those integer attributes to trigger different optimization paths. Therefore, Tzer also mutates those attributes when creating/replacing the target loops.

**Memory Operations.** Apart from multifarious loop structures, another dimension to increasing the complexity of tensor computation is to introduce various memory operations, including memory store/load and allocation.

Tzer’s memory-operation mutator mimics complex memory patterns by inserting memory operations into existing IRs. Given a randomly selected node , Tzer first analyzes accessible memory buffers (represented with pointers) under the current scope. Next, Tzer randomly constructs a memory operation (i.e., a sub-expression) and inserts it into the target AST node. As is shown in Figure 4 (step ❷), Tzer inserts a sub-expression (i.e., `... = buf[i+j*16]`) to original IR so that a new memory access is created and the dataflow related to `buf` is changed.

**Thread Binding.** One thing that differentiates traditional compilers and tensor compilers is that tensor compilers leverage multiple threads (either CPU threads or threads of parallel hardware like NVIDIA GPU) to automatically parallelize the program. The thread scheduling, however, could have many different settings, as operations could be executed by different thread groups at different stages (manipulated by attributes, e.g., thread numbers and thread tags).

To explore the impact of different thread scheduling patterns, Tzer creates various thread-binding patterns and leverages them to mutate the multi-thread planning of given IRs. Precisely, as is shown in Figure 4 (step ❸), Tzer first selects an AST node (i.e., the 2 nested loops wrapped by the scope of `launch_thread`) and then initializes its threading parameters, e.g., virtual thread number (`virtual_thread` in TVM). In this way, `virtual_thread` is initialized by 2 which means this node will be executed by 2 virtual threads.

Figure 4. Example of Domain-Specific IR Mutation

### 3.4. Test Oracle

Test oracles are important for detecting potential bugs with fuzzing. In this paper, we consider the following ways to resolve the test oracle problem for finding bugs in tensor compilers:

**Result Inconsistency.** Tzer holds the hypothesis that an IR, whether it is optimized or not, should keep the output result consistent. For each generated IR, Tzer will compile it twice, where it first compiles the IR with the lowest optimization and then compiles it with given optimization passes. In this way, Tzer compares the output results by feeding 2 model binaries the same input data. We identify it as an inconsistency bug if the absolute or relative error exceeds the expectation.

**Performance Degradation.** The second hypothesis by Tzer is that after a series of optimization passes, the performance should not be degraded. Therefore, Tzer would instrument the running time of optimized and non-optimized executions. If the optimized code runs even slower than the non-optimized one, we consider it as a potential performance bug. Notably, to avoid false-positives, we set clear performance margin in the differential testing setting. The non-optimized version is compiled with lowest optimization level (`opt_level=0`) while the optimized one is compiled with highest optimization level (`opt_level=4`). Note that higher optimization level allows better and more aggressive optimization than lower levels given the same pass sequences. For example, level-3 graph fusion (i.e., `FuseOps`) allows more operator fusion patterns than the low-level one.

**Crash and Unexpected Exception.** Like most Python applications, throwing an exception is the default behavior of errors. Hence, Python/C++ projects (e.g., most tensor compilers) need to convert C++ exceptions into Python ones. For example, in TVM’s C++ codebase, any unexpected behavior (e.g., assertion failure) will result in C++ exceptions, where the top-level foreign function interface (FFI) handler will catch such C++ exceptions and pack the error message using the type `TVMError` for Python front-end. Therefore, though errors might occur, the symptom should be uncaught exceptions rather than crash.The compilation and execution phase of Tzer is done by forking a sub-process, Tzer observes such crash by checking the return code of sub-processes. Tzer also monitors exceptions thrown during compilation as potential bugs. To avoid false alarms, Tzer has made the best effort on constructing legal IRs and pass sequences.

## 4. Experimental Setup

### 4.1. Research Questions

In this paper, we study the following research questions to thoroughly evaluate Tzer:

- •

**RQ1:** How is the effectiveness of Tzer compared with state-of-the-art fuzzing techniques on testing the TVM tensor compiler?

- •

**RQ2:** Are all components of Tzer contributing positive improvements to its final effectiveness?

- •

**RQ3:** How do different parameter settings and experimental setups affect Tzer’s effectiveness?

- •

**RQ4:** How effective is Tzer in detecting previously unknown bugs?

The consideration of our experiment design largely follows suggestions made by Klees et al. (2018). The main differences are caused by the fuzzing targets, i.e., Klees et al. (2018) mainly studied binary fuzzing while we are working on tensor compiler fuzzing. For example, the paper suggested a 24-hour timeout, while we evaluate Tzer with a default 4h timeout since existing techniques tend to saturate within 4 hour. Meanwhile, we do evaluate Tzer with a 24-hour budget as well in RQ3.

### 4.2. Implementation

Tzer has been mainly implemented in 8.7k lines of Python code and $\sim$150 lines of C++ code for coverage extension with the following main components:

**Mutators.** We implemented all the 3 general-purpose mutators and 3 domain-specific mutators via directly operating on TIR in-memory objects (i.e., `tir.PrimFunc`) for fast mutation. More specifically, the mutation procedure is implemented by extending the visitor pattern of TIR’s recursive post-order traversal interface. In addition, the utility generator used by replacement and insertion is capable of constructing various sub-expressions based on 89 TIR operator APIs. When inserting/replacing sub-expressions into an existing TIR, we consider the syntactic/semantic correctness by maintaining IR constraints during the visiting process (e.g., preventing the use of variables that are undeclared or out of the scope). We further utilize casting nodes when generating intrinsic function calls. Although casting is not necessary theoretically due to our constraints-based approach, TVM provides more than 30 intrinsics whose detailed function signatures may vary and are not documented (e.g., `tir.cos` returns `float` whereas `tir.clz` returns `int`). To save manual efforts, we simply regard those intrinsics as opaque ones and cast them to satisfy the constraints.

**Executor.** Once Tzer generates a TIR file and pass sequence pair, they are sent to a sub-process for compilation and execution. The sub-process mechanism is to provide process-level isolation so that the fuzzing loop continues even though the TIR file and pass sequence make the sub-process crash.

**Coverage Collector.** We implemented `memcov`, our in-memory coverage instrumentation tool, by extending LLVM’s Coverage Sanitizer (i.e., injecting a customized function when entering each of CFG edges in the target program). Once a program is compiled along with `memcov`, we maintain a bit vector whose size is exactly the number of CFG edges of the instrumented program (i.e., TVM). When entering one edge, its corresponding position on the bit vector is set to `True`. As we implemented Tzer’s core components in Python, we also provide a Python interface to get the coverage state at that point by invoking C++ functions through `ctypes` (Foundation, 2021) (a Python-C++ FFI tool).

**Reporter.** Once a test violates our test oracle, the reporter would record necessary contextual data to reproduce the failure and debugging.

Consistent with Algorithm 1, the Tzer implementation takes three inputs, i.e., $S_{0}$, $T$, and $N_{max}$. For the initial seed pool $S_{0}$, by default Tzer uses 629 TIR functions converted from all possible official models from TVM’s model zoo (`tvm.relay.testing`); for the time budget $T$, by default Tzer sets it to 4 hours; for the IR-pass mutation control $N_{max}$, by default Tzer sets it to 5. We use such default setting for Tzer unless explicitly specified, e.g., we will present the detailed impacts of different parameter settings on Tzer in RQ2 (§ 5.2).

The main techniques behind Tzer are general to other tensor and even traditional compilers which model low-level IRs and optimization passes. To implement our approaches for a new compiler, one needs to implement language mutators following rules described in § 3.2 and § 3.3, as well as figuring out corresponding optimization passes. The syntactic and semantic correctness of mutated IRs and passes should also be maintained. After that, the main algorithm and skeleton of Tzer shall directly apply.

### 4.3. Compared Work

To faithfully evaluate the effectiveness of Tzer, we compare Tzer with both the state-of-the-art general-purpose fuzzers and domain-specific fuzzers that can be applied/adapted for TVM fuzzing. More specifically, we include the following representative techniques in our evaluation:

- •

TVMFuzz (Pankratz, 2020): This is the only existing fuzzer specifically targeting TVM to our knowledge. It follows a pure generation-based approach, which randomly generates TIR expressions by crafting valid expression ASTs of TIR. The generation approach is based on a user-defined probability table for different TIR nodes, while the validity is achieved by casting the input expressions to the parameter types of the operator.

- •

LibFuzzer (Serebryany, 2016): This is one of the state-of-the-art bit-level general-purpose binary fuzzers. It has been adopted as the first fuzzer supported by the famous Google OSS-Fuzz project (Serebryany, 2017), which has found thousands of security vulnerabilities and stability bugs; furthermore, it is also the officially used fuzzer for many popular projects including Chrome (Blog, 2016) and glibc (Wiki, 2016). In this work, for a fair comparison with Tzer, we also run LibFuzzer with the TVM official model files (exported in JSON) as seeds for fuzzing TVM.

- •

LEMON (Wang et al., 2020): LEMON is the state-of-the-art graph-level model generator for testing the operator-level DL libraries. At the graph level, different operators in a computation graph usually have various tensor shape constraints that are very complex to resolve. To resolve this difficulty, LEMON developed a series of mutators for shape-invariant operators and their compositions, by replacing operators with equivalent shape requirements or inserting/deleting element-wise operators. Since LEMON mutates the high-level computation graphs, its generated models can be directly applied to simulate TVM fuzzing at the high level. For a more fair comparison with LEMON, we also run a Tzer variant with LEMON’s model seeds (this is because LEMON leverages Keras (Google, 2015) model files which can be converted to TIR but cannot be done vice versa).

### 4.4. Metrics

We use the following metrics to evaluate the performance of Tzer and the compared techniques:

**Code Coverage.** Code coverage has been widely recognized as one of the most widely used metrics to evaluate software testing techniques (Gopinath et al., 2014). The reason is that it is impossible for testing techniques to detect bugs in a code portion without actually executing it. Surprisingly, although existing work on testing deep learning libraries (Pham et al., 2019; Wang et al., 2020) claimed to cover more library code, they failed to present the detailed code coverage information. In this work, we instrument the entire TVM code base by extending LLVM’s Coverage Sanitizer and collect the detailed code coverage information at the edge level for the studied techniques to thoroughly evaluate their test effectiveness. Note that since we are comparing techniques for fuzzing the TVM compilation process, to make the comparison fair, we omit the coverage brought by other irrelevant modules at the initialization phase (e.g., constructing TIR functions by converting input models).

**Number of Valuable Tests.** Following prior work on fuzzing (Park et al., 2020), for each compared technique, we also present the number of generated _valuable_ tests, i.e., the tests that are not only valid (i.e., compilable) but also contribute new coverage during the fuzzing process. This metric is essential since the number of syntactically/semantically valid tests with new coverage can largely indicate the number of unique system behaviors/paths covered/tested. Also, this metric can largely complement code coverage, because techniques that mostly generate invalid inputs can still achieve high coverage for the error-handling code but that is clearly not what we want.

**Number of Detected Bugs.** Following almost all prior work on software testing and fuzzing (Manès et al., 2019; Li et al., 2018), we further present the number of previously unknown bugs detected by all the studied techniques since bug detection is the ultimate goal for such techniques. In this work, we distinguish different bugs based on how they are fundamentally fixed. For instance, we found that 21 TIR operator functions (such as `tir.op.clz(None)`) will crash when given NULL inputs on a specific TVM version, but we only count this as 1 bug since all the crashes can be fixed by changing only one C++ macro statement.

### 4.5. Experimental Procedure

For a fair comparison, we collect coverage of all compared techniques with the default 4-hour time budget using the same in-memory coverage collector that we implemented based on LLVM Coverage Sanitizer. Note that for TVMFuzz and other baselines requiring no coverage feedback, we first run them on non-instrumented TVM binary for 4 hours to prevent unnecessary overhead introduced by coverage tracing. Then, we collect the generated TIR files and passes (if any) from them, and run compilation for them on instrumented TVM binary for offline coverage analysis. Notably, for LEMON, we collect the Keras (Google, 2015) models generated in 4 hours, and convert them to TIR functions. We then run the TIR functions on instrumented TVM to mimic the effectiveness of LEMON’s graph-level construction for fuzzing TVM. Of course, for those studied techniques requiring coverage feedback, we directly record the coverage within one run on instrumented TVM.

We conducted experiments on: 1) _GPU test-bed_: a test-bed with Intel i9-9900X CPU (10 physical cores), GeForce RTX 2080 Ti GPU, and 128GB RAM, running 64-bit Ubuntu 18.04 as the operating system; and 2) _CPU test-bed_: a virtual cloud server (Alibaba Cloud ecs.c6e instance) with 4 CPU cores and 8GB RAM, running 64-bit Ubuntu 20.04. Since one of the baselines, LEMON, requires a GPU environment, we did RQ1 (comparison with existing work) on the _GPU test-bed_ and all other RQs on the _CPU test-bed_. To ensure performance fairness, we made the system environment exclusive to the benchmarks so that the system average load is always around 1 during the process. For instrumentation, we compiled TVM v0.8-dev (`9b034d7`) with LLVM-12 and leveraged Coverage Sanitizer to trace edge coverage. TVM is compiled under optimization level `O2` and other configurations are set by the default value. Since TVM contains as many as 17 targets, 4 executors, and many other irrelevant utilities (e.g., debuggers and profilers), in our evaluation, we focused on the LLVM-X86 target and the graph executor as they are widely adopted in TVM’s tutorials and in practice.

## 5. Result Analysis

### 5.1. RQ1: Comparison with Existing Work

Figure 6 presents the _coverage trends_ for both Tzer and the compared existing work within the default 4-hour budget. To be specific, the $x$ axis presents the time costs and the $y$ axis shows the basic block coverage achieved. More powerful techniques are expected to achieve higher coverage at the same timestamp. As the figure shows, Tzer is able to beat other compared techniques at the very beginning and eventually achieves 75% higher coverage than the 2nd-best baseline (i.e., TVMFuzz). Notably, Tzer is able to keep visible coverage increase even at the late stage of the 4-hour budget while other techniques tend to converge very quickly. Another interesting observation is that Tzer with the same seeds as LEMON even achieves slightly higher coverage than the default Tzer, demonstrating the robustness of Tzer.

Table 3 further presents the number of _valuable tests_ (i.e., the tests that are both compilable and able to trigger new coverage) generated by all the compared techniques within 4 hours. Regarding the comparison of graph-level and low-level IR mutations, Tzer is able to generate 7.7x more valuable tests than the state-of-the-art graph-level mutator LEMON. Specifically, LEMON only generates 63 valuable tests when the models are lowered to TIR functions (one model can be lowered to multiple TIR functions); if we had considered valuable tests at its original model level, the number of valuable tests is merely 20 out of all the 2.6k models generated by LEMON (i.e., 0.7%). We can also observe that LibFuzzer can hardly generate valid tests since it is a bit-level fuzzer, not aware of the grammar and semantics behind. Lastly, among the low-level IR fuzzers, Tzer is still able to outperform TVMFuzz by 50% in terms of valuable tests. The main reason is that TVMFuzz follows a pure generation-based approach (which lacks coverage guidance and makes it challenging to simulate realistic IRs) and does not consider the mutual effect of IR and pass combinations.

Figure 5. Comparison with Existing Work

Figure 6. Ablation Study of Tzer’s Components

| Tools               | # Valuable Tests |
| ------------------- | ---------------- |
| Tzer                | **497**          |
| TVMFuzz             | 331              |
| LibFuzzer           | 38               |
| Tzer (LEMON seeds)  | **485**          |
| LEMON (LEMON seeds) | 63               |

Table 2. Number of Generated Valuable Tests (Footnote 3: If not specified, Tzer seeds (§ 4.5) are used by default. Initial seeds are not taken into account for fair comparison.)

### 5.2. RQ2: Ablation Study of Tzer

In this RQ, we further study the effectiveness of Tzer’s individual components:

1. (1)

**RQ2.1**: Is coverage feedback helpful for tensor compiler fuzzing? 2. (2)

**RQ2.2**: Can domain-specific mutations further improve tensor compiler fuzzing? 3. (3)

**RQ2.3**: Are pass mutations necessary for tensor compiler fuzzing? 4. (4)

**RQ2.4**: Can our evolutionary joint IR-pass mutation (described in § 3.1) outperform a baseline joint IR-pass mutation that mutates both IR and pass sequences simultaneously?

To answer the above questions, we first build a simplistic variant of Tzer that only applies general-purpose mutation (i.e., without coverage feedback, domain-specific mutation, or joint IR-pass mutation). Then, we incrementally add more components to the simplistic variant in the order of coverage feedback, domain-specific mutation, random joint IR-pass mutation, and evolutionary joint IR-pass mutation. Curves (1) to (5) in Figure 6 represent the coverage trends after adding each component progressively. From curves (1) and (2), we can see that coverage feedback has positive effects on tensor compiler fuzzing. Curves (2) and (3) confirm the effectiveness of domain-specific IR mutation in addition to general-purpose IR mutation. RQ2.3 can be answered by comparing curve (3) against curves (4) or (5), as extended pass sequence mutation could help trigger more interesting behaviors. Lastly, comparing curves (4) and (5), it can be shown that our evolutionary joint IR-Pass mutation is superior to the random joint IR-pass mutation, which performs coverage-guided fuzzing on IR files and supplies a randomly mutated pass sequence to each generated IR file. Hence, we can draw a conclusion that all the main components of Tzer contribute to tensor compiler fuzzing.

### 5.3. RQ3: Parameter Sensitivity

Figure 7. Impact of Seeds on Tzer

**Sensitivity to Seeds ($S\_{0}$)** The first sub-figure in Figure 7 shows how Tzer performs with and without the default initial seed pool. Surprisingly, the non-seed version has comparable (and even slightly better at some time stamps) effectiveness to the default Tzer with 629 TIR seeds in terms of the coverage trend. This is because, though each iteration Tzer with seeds could generate higher-quality tests (the yellow curve is higher than the blue one in the 2nd sub-figure of Figure 7), the non-seed version runs 24% faster than that with seeds on average (as shown in the 3rd sub-figure). The rationale behind is that if initial seeds are not given, Tzer has to start IR mutation from an empty TIR function (i.e., `PrimFunc([]) {0}`) so that mutated variant IR files are similarly simple. Hence, the overall compilation time of simple IRs will be smaller than the complex ones derived from real models.

Figure 8. Impact of Parameter $N_{max}$ on Peak Coverage

Figure 9. Impact of Parameter $N_{max}$ across Time

**Sensitivity to Pass Mutation Frequency ($N\_{max}$)** Compared with traditional fuzzing loop, Tzer has an extra parameter $N_{max}$ to control the IR-Pass mutation interleaving (see § 3.1). To study the impact of $N_{max}$, we conducted the experiment using different values from 1 to 10 for $N_{max}$. Figure 8 presents the final 4-hour coverage of different settings, while Figure 9 presents the corresponding detailed coverage trends. From the figures, we can see that $N_{max}=4$ demonstrates the best effectiveness. In addition, $N_{max}=1$ performs the worse in terms of the peak coverage and overall trend. This is because the coverage is mainly contributed by testing different IRs and the coverage growth will slow down if we frequently “freeze” the newly found IRs and mutate the pass sequences instead. We can also observe that the coverage does not keep growing if we keep increasing $N_{max}$ (i.e., decreasing the probability of pass mutation). The rationale behind is that though pass mutation contributes less than IR mutation in the early stage, it is still important to mutate the pass sequence for an “old” IR that is not very likely to derive new interesting IRs anymore with its current pass sequence. In conclusion, it is important to distribute the frequency of pass mutation reasonably.

Figure 10. 24-hour Coverage Trend of Tzer

**Sensitivity to Fuzzing Time ($T$)** Figure 10 shows the overall coverage trend achieved by the default Tzer across 24 hours. While the existing techniques already saturate within 4 hours (shown in RQ1), Tzer is able to successively keep coverage growth for the entire 24-hour period. Specifically, the first 4-hour window contributes the most coverage, i.e., 91.6%, while later 5 4-hour windows are still able to contribute 2.1%, 2.8%, 1.9%, 1.1%, and 0.5% coverage respectively, demonstrating the effectiveness of Tzer.

In terms of the total code coverage of TVM, at the source code level, Tzer can at best achieve 36.9% line coverage and 28% branch coverage with 4 CPU hours by only tracing the source files used in normal compilation. At the LLVM bitcode level, there are 482k CFG edges in total for our target, and Tzer achieves about 6% coverage within 4 CPU hours. This is because LLVM coverage sanitizer takes code bloating into account (C++ headers, templates and inlined functions are repeatedly considered) and thus can present underestimated coverage rates. Also, please note that modest overall coverage rates are quite common for fuzz testing of complicated software systems. For example, existing state-of-the-art Linux kernel fuzzers implement coverage collection with LLVM as well. Although they do not suffer from template code bloating in C++ as Linux is mostly implemented in C, the fuzzers can only achieve 0.8$\sim$10.5% coverage after 50-hour fuzzing by fully utilizing a 32-core high-end CPU (Kim et al., 2020).

### 5.4. RQ4: Bug Detection Effectiveness

To date, Tzer has found 49 previously unknown unique bugs. Table 3 shows the detailed information about the 37 bugs that have been confirmed by TVM’s developers, where 25 of them have already been fixed and merged to the main branch of TVM.

Tzer generates tests through pass mutation, IR mutation, and their combination. It is important to understand the necessity and effectiveness of each part. Table 4 further presents the overall statistics for the bugs and bug types (categorized based on bug root causes) found by different studied techniques. In terms of confirmed bugs, we can find that in addition to only mutating IRs (i.e., Column “Tzer-IR”), modelling IR/Pass jointly (i.e., Column “Tzer-Full”) could help detect 2.17x more bugs and 1.6x more bug types. Existing fuzzers for compilers, not limited to tensor compilers, only consider the compiler under test as a black box ingesting input source language texts and ignore the mutual effect of IRs and pass sequences internally applied together. Tzer demonstrates for the first time that it could be beneficial to perform evolutionary joint IR-Pass mutation for better and deeper bug detection.

From Table 4, we can also observe that bugs detected by Tzer can hardly be detected by other compared techniques, e.g., Tzer detects 6.16x more confirmed bugs compared with the 2nd-best technique, TVMFuzz. This is mainly because Tzer has a more complete modelling for both IR and pass sequences, as well as having a better fuzzing efficiency to quickly harness the large well-modelled search space (with coverage guidance). In addition, according to Figure 6, Tzer is able to consistently find uncovered CFG edge while other techniques converge at a very early stage, which explains why existing techniques fail to help discover more potential bugs.

| **API-I**: API Inconsistency (§ 5.5.5). **API-M**: API Misuse (§ 5.5.4). **AE**: Arithmetic Error (§ 5.5.9). **DL**: Driver Lifetime (§ 5.5.7). **FFI**: Foreign Function interface (§ 5.5.2). **IMA**: Invalid Memory Access (§ 5.5.1). **N/A**: (§ 5.5.10). **OOM**: Out Of Memory (§ 5.5.8). **PMI**: Pass-Module Immutability (§ 5.5.3). **TE**: Type Error (§ 5.5.6). |            |                       |      |         |               |           |
| -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------- | --------------------- | ---- | ------- | ------------- | --------- |
|                                                                                                                                                                                                                                                                                                                                                                            |            | Triggering Components |      |         |               |           |
| ID                                                                                                                                                                                                                                                                                                                                                                         | Root Cause | IR                    | Pass | Runtime | Symptom       | Status    |
| 1                                                                                                                                                                                                                                                                                                                                                                          | TE         | ✓                     |      |         | Crash         | Fixed     |
| 2                                                                                                                                                                                                                                                                                                                                                                          | IMA        | ✓                     |      |         | Crash         | Fixed     |
| 3                                                                                                                                                                                                                                                                                                                                                                          | IMA        | ✓                     |      |         | Crash         | Fixed     |
| 4                                                                                                                                                                                                                                                                                                                                                                          | TE         | ✓                     |      |         | Exception     | Fixed     |
| 5$\sim$7                                                                                                                                                                                                                                                                                                                                                                   | API-M      |                       | ✓    |         | Performance   | Fixed     |
| 8                                                                                                                                                                                                                                                                                                                                                                          | API-I      |                       | ✓    |         | Exception     | Fixed     |
| 9                                                                                                                                                                                                                                                                                                                                                                          | PMI        |                       | ✓    |         | Inconsistency | Confirmed |
| 10                                                                                                                                                                                                                                                                                                                                                                         | FFI        | ✓                     |      |         | Crash         | Fixed     |
| 11                                                                                                                                                                                                                                                                                                                                                                         | API-I      |                       | ✓    | ✓       | Crash         | Fixed     |
| 12                                                                                                                                                                                                                                                                                                                                                                         | API-I      | ✓                     | ✓    |         | Exception     | Fixed     |
| 13                                                                                                                                                                                                                                                                                                                                                                         | IMA        | ✓                     |      |         | Crash         | Fixed     |
| 14                                                                                                                                                                                                                                                                                                                                                                         | TE         | ✓                     |      |         | Crash         | Fixed     |
| 15                                                                                                                                                                                                                                                                                                                                                                         | IMA        | ✓                     | ✓    |         | Crash         | Fixed     |
| 16                                                                                                                                                                                                                                                                                                                                                                         | IMA        | ✓                     | ✓    |         | Crash         | Fixed     |
| 17                                                                                                                                                                                                                                                                                                                                                                         | FFI        | ✓                     |      |         | Crash         | Fixed     |
| 18                                                                                                                                                                                                                                                                                                                                                                         | FFI        | ✓                     |      |         | Crash         | Fixed     |
| 19                                                                                                                                                                                                                                                                                                                                                                         | IMA        | ✓                     | ✓    |         | Crash         | Fixed     |
| 20$\sim$23                                                                                                                                                                                                                                                                                                                                                                 | AE         | ✓                     | ✓    |         | Crash         | Fixed     |
| 24$\sim$26                                                                                                                                                                                                                                                                                                                                                                 | IMA        | ✓                     |      |         | Crash         | Confirmed |
| 27                                                                                                                                                                                                                                                                                                                                                                         | DL         |                       |      | ✓       | Crash         | Fixed     |
| 28                                                                                                                                                                                                                                                                                                                                                                         | OOM        |                       |      | ✓       | Crash         | Fixed     |
| 29                                                                                                                                                                                                                                                                                                                                                                         | N/A        |                       |      | ✓       | Exception     | Confirmed |
| 30                                                                                                                                                                                                                                                                                                                                                                         | IMA        |                       |      | ✓       | Crash         | Confirmed |
| 31$\sim$36                                                                                                                                                                                                                                                                                                                                                                 | AE         | ✓                     | ✓    |         | Crash         | Confirmed |
| 37                                                                                                                                                                                                                                                                                                                                                                         | AE         | ✓                     | ✓    |         | Crash         | Fixed     |

Table 3. Summary of Confirmed Bugs Detected by Tzer in TVM (v0.8-dev). Abbreviations like “31$\sim$36” represent multiple different bugs instead of one bug.

| Methods     | LEMON | TVMFuzz | LibFuzzer | Tzer-IR | Tzer-Full |
| ----------- | ----- | ------- | --------- | ------- | --------- |
| #Valid bugs | 3     | 6       | 3         | 17      | 37        |
| #Bug Type   | 3     | 5       | 3         | 6       | 10        |

Table 4. Detectable Confirmed Bugs by Different Methods and Tzer Components

### 5.5. Bug Root Causes and Case Study

To demonstrate the versatility of Tzer, we study all the 10 possible root causes of confirmed bugs detected by Tzer as shown in Table 3, and discuss representative bugs for each category:

#### 5.5.1. Invalid Memory Access

Since most tensor compilers leverage memory-unsafe languages (i.e., C/C++) to implement the core components, it is not surprising that they will suffer from various memory problems, like out-of-bound access or NULL pointer dereference. Invalid memory access is one of the most frequently detected bug types by Tzer. For example, Tzer discovered an out-of-bound access bug triggered by a specific combination of IR and pass. When applying pass `InjectVirtualThread` on an IR module, the IR would be converted to the SSA format first, traversing all expressions to create a variable-to-array mapping for recording variable status. Theoretically, an array might not exist by variable name or it is temporarily empty. However, Tzer found during visiting `Save` or `Load` expressions, the TVM compiler only checks the existence of corresponding array and then directly accesses the last element (i.e., `std::vector::back` in C++) without boundary checking, resulting in a crash. We illustrate a simplified fix to it in Listing 1.

Listing 1: Sample fix for Missing Boundary Checking

⬇

1 `PrimExpr``VisitExpr_``(``const``LoadNode``*``op``)``final``{`

2 `....`

3 `- if (scope_.count(v)) {`

4 `+ if (scope_.count(v)                   && !scope_[v].empty()   })`

5 `return``Load``(``op``->``dtype``,``scope_``[``v``].``back``(),``op``->``index``,``op``->``predicate``);`

In addition to an out-of-bound access to containers, a crash occurs if a NULL pointer is dereferenced. According to the TVM design, objects could be nullable (an optional type containing a NULL state) or non-nullable. In TVM, an object accesses its data members or member functions by the `->` operator in C++, which assumes any objects using operator `->` are not NULL objects. However, even for nullable objects, Tzer found over 44 functions (categorized as 3 unique bugs) do not check if a receiving nullable object is NULL or not, resulting in immediate crashes in case of NULL objects.

#### 5.5.2. Python-C++ FFI Handling

Same as most other deep learning software, TVM and most other tensor compilers provide a Python interface, i.e., Foreign Function Interface (FFI), to bind Python functions and objects to C++ functions and objects through the `ctypes` standard library (Foundation, 2021) and `cython` (Behnel et al., 2010). The motivation is that most deep learning practitioners are familiar with Python instead of C++. However, python requires objects to support numerous built-in functions. For example, Tzer found the `StringImm` object in TVM failed to provide a `__hash__` implementation and threw an unexpected exception when put into a map container.

#### 5.5.3. Pass-Module Immutability

TVM’s passes mark the input IR module as `const` object (i.e., `const IRModule`), meaning that member functions that mutate data members cannot be called by such objects. However, Tzer found a pass, i.e., `ToBasicBlockNormalForm`, violating this contract by permitting the input `const` IR object to call non-`const` methods using pointers (C++ codebase), resulting in inconsistency issues in Python front-end. We fixed this bug by forcing a copy at the beginning of the transformation. A simplified bug fix is shown in Listing 2.

Listing 2: Sample Fix for the Pass-Module Immutability Bug

⬇

1 `- IRModule ToBasicBlockNormalForm(const IRModule&                   mod   ) {`

2 `+ IRModule ToBasicBlockNormalForm(const IRModule&                   mod_   ) {`

3 `+ auto mod = IRModule(mod_->functions, mod_->type_definitions, ...); // Deep copy.`

#### 5.5.4. API Misuse

Tzer also surprisingly detected that sometimes O4 optimization performs even worse than O2 (default optimization). This is actually because we followed TVM’s official tutorial when building Tzer while their tutorial misused the API which failed to invoke the desired optimization. In TVM’s Python API, optimization level can be be identified within a scope called `PassContext` (Line 1 in Listing 3). In Listing 3, old tutorial code calls `.evaluate()` outside the `PassContext` scope. The `evaluate()` function, nevertheless, is where the optimizations are applied. Therefore, when calling `evaluate` out of the O4 scope, the default optimization (O2) will be applied so that when comparing with another O2-optimized binary (they are all equally optimized), it is possible to see one is slower than the other due to uncertainty.

Listing 3: Sample Fix to API Misuse

⬇

1 `with``tvm``.``transform``.``PassContext``(``opt_level``=4):`

2 `- executor = relay.build_module.create_executor("graph", mod, dev, target)`

3 `+ executor = relay.build_module.create_executor("graph", mod, dev, target                   , params).evaluate(   )`

4 `....`

5 `- tvm_out = executor                   .evaluate()   (tvm.nd.array(data.astype(dtype))                   , **params   )`

6 `+ tvm_out = executor(tvm.nd.array(data.astype(dtype)))`

#### 5.5.5. API Inconsistency

Inconsistency in API happens when a program does not act as what the API is specified. For example, when running programs on heterogeneous devices (e.g., run a program that requires both GPU and CPU), TVM splits the functions into either the host side or the device side. There is a parameter controlling the calling convention (i.e., `calling_conv`) for the heterogeneous compilation, which is set to `kDefault` by default. `kDefault` generally means that both host and device targets are CPUs (e.g., LLVM as the target). However, a pass called `DecorateDeviceScope` violates the calling convention by implicitly change `kDefault` into `kDeviceKernelLaunch` which is built for non-CPU device targets (i.e., the `DecorateDeviceScope` is not desired to change the calling convention). Such an inconsistency leads to a crash at runtime.

#### 5.5.6. Type Error

Tzer found an issue regarding TVM’s constant folding in integer conversion. For example, the expression `assert tir.const(1) == tir.const(True)` would throw unexpected exceptions, whereas we expected it to be a `True` after evaluation. The root cause is that conversion for signed/unsigned integers (int64 and boolean) is not well handled. Theoretically, since the range of boolean type is the subset of int64’s, we can convert the boolean value to an int64 value. We fundamentally fixed the issue by refining TVM’s type conversion for signed and unsigned integers.

#### 5.5.7. Driver Lifetime Error

Tzer found that when enabling CuDNN (Chetlur et al., 2014) as the target backend, TVM crashes after being stuck for a while when the program exits. This is because TVM made the CuDNN device handler of a whole-process lifetime by marking it with `thread_local` (a specifier in C++). Thus, according to the RAII rule (Stroustrup, 2017) of C++, the deconstructor to release the handler will be called during program exit. However, the CuDNN library context might have already been exited when such release handlers are being called, causing segmentation fault after a long suspension.

We further proposed 2 fixes to this problem: (1) we register the handler release function at exit time using `atexit`, and make sure that the destroyer of library context will be called after it; (2) we simply remove the handler release code and let it leak since we do not need to do recycling when a program is going to exit. The community finally accepted proposal (2) since proposal (1) is more advanced and complex, increasing the maintenance cost.

#### 5.5.8. Out-of-Memory

Tzer found an interesting out-of-memory (OOM) bug when using the virtual machine (VM) as TVM’s executor. The cause is that the previous VM memory allocator never releases occupied memory in the memory pool and leverages no memory defragmentation strategies. It only re-uses memory blocks in the pool if the incoming request size is smaller than the existing one. When the memory requests follow a monotonic pattern, it fails eventually since it cannot release previous memory blocks in the pool.

For example, as shown in Table 5, on a GPU of 8 GB memory, if for each time, we release $i$ GB memory and allocate $i+1$ GB memory ($i$ starts from 0), it will fail in the 4th step. The reason is that each time, after releasing $i$ GB memory, the released memory chunk is returned to the free list; when requesting $i+1$ GB next time, all chunks in the pool cannot be used since they are smaller than $i+1$ GB. Hence, in the 4th step, even though the GPU has 8 GB physical memory, it cannot allocate a 4 GB memory chunk.

We fixed this issue by simply releasing all cache blocks and re-attempting allocation if any OOM exceptions are caught.

| #Iter. | Next Action                 | Avai. System Mem. | Occupied Mem. | Free list (pool) |
| ------ | --------------------------- | ----------------- | ------------- | ---------------- |
| 1      | Alloc. 1 GB                 | 8 GB              | 0             | empty            |
| 2      | Free 1 & alloc. 2 GB        | 7 GB              | 1 GB          | empty            |
| 3      | Free 2 & alloc. 3 GB        | 5 GB              | 2 GB          | [1] GB           |
| 4      | Free 3 & alloc. 4 GB (Fail) | 2 GB              | 3 GB          | [1, 2] GB        |

Table 5. Example of How TVM’s VM Allocator Failed in Monotonic Allocation.

#### 5.5.9. Arithmetic Error

Tzer also found some functions in TVM fail to check the legality of arithmetic operations, such as division by zero. This bug lies in an optimization that simplifies the calculation of TIR. Specifically, when TVM tries to simplify a division expression whose two operands are of type Ramp and Broadcast, it will directly modulo two numbers without checking the divisor. This causes the program to crash when the divisor is 0.

#### 5.5.10. Unknown Failure

Among the bugs found by Tzer, there is one whose root cause is still unknown to date. The phenomenon of the bug is exception fleeing. For example, when the device is running out of memory, it is expected to throw an OOM exception throughout the call stack to form a failure trace logging. However, we found that sometimes, though thrown, the exception disappears during stack unwinding and allows the error program to continue the execution. Since the continued program is incorrect, it eventually fails elsewhere with another exception instead of the root exception. When debugging it with GNU Debugger (Gatliff, 1999) or LLVM Debugger (Lee, 2013) to monitor the exception path, it strangely skipped `__cxa_catch` (CodeSourcery et al., 2021) and just fled away. Though this strange bug can be reproduced on different operating systems and compilers and has been confirmed by TVM’s developers, it still remains unfixed at this moment.

## 6. Conclusion

The evolution of tensor compilers requires automated testing to achieve high maintainability and reliability. We demonstrate that existing fuzzing techniques are not tailored or effective enough to fulfill this mission. To this end, we present Tzer, a practical coverage-guided tensor compiler fuzzer with joint IR-Pass mutation. Unlike traditional compiler fuzzers, Tzer performs joint IR and pass mutation to explore various program states and introduces coverage guidance to navigate the mutation process. Specifically, in addition to general-purpose mutators, Tzer also leverages tailored domain-specific mutators to target the hotspot logics behind tensor compilers. The evaluation shows that Tzer substantially outperforms the state-of-the-art fuzzers including a general-purpose fuzzer (i.e., LibFuzzer), a graph-level DL model fuzzer (i.e., LEMON), and the only domain-specific fuzzer for TVM (i.e., TVMFuzz). As one of the practical contributions of Tzer, to date, we have helped the TVM community find 49 new unique bugs, with 37 confirmed and 25 of them already fixed in the current TVM version. Our effort has been highly recognized by the TVM community, and the leading author of Tzer has been nominated as a community reviewer for TVM.

## References

- Abadi et al. (2016) Martín Abadi, Paul Barham, Jianmin Chen, Zhifeng Chen, Andy Davis, Jeffrey Dean, Matthieu Devin, Sanjay Ghemawat, Geoffrey Irving, Michael Isard, et al. 2016. Tensorflow: A system for large-scale machine learning. In _12th USENIX symposium on operating systems design and implementation (OSDI 16)_. 265–283.
- Behnel et al. (2010) Stefan Behnel, Robert Bradshaw, Craig Citro, Lisandro Dalcin, Dag Sverre Seljebotn, and Kurt Smith. 2010. Cython: The best of both worlds. _Computing in Science & Engineering_ 13, 2 (2010), 31–39.
- Bjørstad et al. (1992) Petter Bjørstad, Fredrik Manne, Tor Sørevik, and Marian Vajteršic. 1992. Efficient matrix multiplication on SIMD computers. _SIAM J. Matrix Anal. Appl._ 13, 1 (1992), 386–401.
- Blog (2016) Google Security Blog. 2016. Guided in-process fuzzing of Chrome components. `https://security.googleblog.com/2016/08/guided-in-process-fuzzing-of-chrome.html`.
- Böhme et al. (2020) Marcel Böhme, Valentin JM Manès, and Sang Kil Cha. 2020. Boosting fuzzer efficiency: An information theoretic perspective. In _Proceedings of the 28th ACM Joint Meeting on European Software Engineering Conference and Symposium on the Foundations of Software Engineering_. 678–689.
- Böhme et al. (2017) Marcel Böhme, Van-Thuan Pham, and Abhik Roychoudhury. 2017. Coverage-based greybox fuzzing as markov chain. _IEEE Transactions on Software Engineering_ 45, 5 (2017), 489–506.
- Cao et al. (2019) Zhe Cao, Gines Hidalgo, Tomas Simon, Shih-En Wei, and Yaser Sheikh. 2019. OpenPose: realtime multi-person 2D pose estimation using Part Affinity Fields. _IEEE transactions on pattern analysis and machine intelligence_ 43, 1 (2019), 172–186.
- Chen et al. (2018) Tianqi Chen, Thierry Moreau, Ziheng Jiang, Lianmin Zheng, Eddie Yan, Haichen Shen, Meghan Cowan, Leyuan Wang, Yuwei Hu, Luis Ceze, et al. 2018. TVM: An automated end-to-end optimizing compiler for deep learning. In _13th USENIX Symposium on Operating Systems Design and Implementation (OSDI 18)_. 578–594.
- Chetlur et al. (2014) Sharan Chetlur, Cliff Woolley, Philippe Vandermersch, Jonathan Cohen, John Tran, Bryan Catanzaro, and Evan Shelhamer. 2014. cudnn: Efficient primitives for deep learning. _arXiv preprint arXiv:1410.0759_ (2014).
- Claessen et al. (2015) Koen Claessen, Jonas Duregård, and Michał H Pałka. 2015. Generating constrained random data with uniform distribution. _Journal of functional programming_ 25 (2015).
- CodeSourcery et al. (2021) CodeSourcery, Compaq, EDG, HP, IBM, Intel, Red Hat, and SGI. 2021. Itanium C++ ABI. `https://itanium-cxx-abi.github.io/cxx-abi/abi.html`.
- Community (2020) Apache TVM Community. 2020. tvm.relay.testing — tvm 0.8.dev0 documentation. `https://tvm.apache.org/docs/api/python/relay/testing.html`.
- Dénès et al. (2014) Maxime Dénès, Catalin Hritcu, Leonidas Lampropoulos, Zoe Paraskevopoulou, and Benjamin C Pierce. 2014. QuickChick: Property-based testing for Coq. In _The Coq Workshop_, Vol. 125. 126.
- Devlin et al. (2018) Jacob Devlin, Ming-Wei Chang, Kenton Lee, and Kristina Toutanova. 2018. Bert: Pre-training of deep bidirectional transformers for language understanding. _arXiv preprint arXiv:1810.04805_ (2018).
- Esteva et al. (2019) Andre Esteva, Alexandre Robicquet, Bharath Ramsundar, Volodymyr Kuleshov, Mark DePristo, Katherine Chou, Claire Cui, Greg Corrado, Sebastian Thrun, and Jeff Dean. 2019. A guide to deep learning in healthcare. _Nature medicine_ 25, 1 (2019), 24–29.
- Fioraldi et al. (2020) Andrea Fioraldi, Dominik Maier, Heiko Eißfeldt, and Marc Heuse. 2020. AFL++: Combining Incremental Steps of Fuzzing Research. In _14th USENIX Workshop on Offensive Technologies (WOOT 20)_. USENIX Association.
- Foundation (2021) Python Software Foundation. 2021. `https://docs.python.org/3/library/ctypes.html`.
- Garcia et al. (2020) Joshua Garcia, Yang Feng, Junjie Shen, Sumaya Almanee, Yuan Xia, and Qi Alfred Chen. 2020. A comprehensive study of autonomous vehicle bugs. In _Proceedings of the ACM/IEEE 42nd International Conference on Software Engineering_. 385–396.
- Gatliff (1999) Bill Gatliff. 1999. Embedding with GNU: GNU debugger. _Embedded Systems Programming_ 12 (1999), 80–95.
- Google (2015) Google. 2015. Keras. `https://keras.io`.
- Google (2016) Google. 2016. XLA: Optimizing Compiler for Machine Learning. `https://www.tensorflow.org/xla`.
- Gopinath et al. (2014) Rahul Gopinath, Carlos Jensen, and Alex Groce. 2014. Code coverage for suite evaluation by developers. In _Proceedings of the 36th International Conference on Software Engineering_. 72–82.
- Grigorescu et al. (2020) Sorin Grigorescu, Bogdan Trasnea, Tiberiu Cocias, and Gigel Macesanu. 2020. A survey of deep learning techniques for autonomous driving. _Journal of Field Robotics_ 37, 3 (2020), 362–386.
- Guo et al. (2021) Yixiao Guo, Jiawei Liu, Guo Li, Luo Mai, and Hao Dong. 2021. Fast and Flexible Human Pose Estimation with HyperPose. _arXiv preprint arXiv:2108.11826_ (2021).
- Holler et al. (2012) Christian Holler, Kim Herzig, and Andreas Zeller. 2012. Fuzzing with code fragments. In _21st USENIX Security Symposium (USENIX Security 12)_. 445–458.
- Intel (2017) Intel. 2017. PlaidML is a framework for making deep learning work everywhere. `https://github.com/plaidml/plaidml`.
- Jia et al. (2019) Zhihao Jia, Oded Padon, James Thomas, Todd Warszawski, Matei Zaharia, and Alex Aiken. 2019. TASO: optimizing deep learning computation with automatic generation of graph substitutions. In _Proceedings of the 27th ACM Symposium on Operating Systems Principles_. 47–62.
- Jin et al. (2020) Tian Jin, Gheorghe-Teodor Bercea, Tung D Le, Tong Chen, Gong Su, Haruki Imai, Yasushi Negishi, Anh Leu, Kevin O’Brien, Kiyokuni Kawachiya, et al. 2020. Compiling ONNX Neural Network Models Using MLIR. _arXiv preprint arXiv:2008.08272_ (2020).
- Kim et al. (2020) Kyungtae Kim, Dae R Jeong, Chung Hwan Kim, Yeongjin Jang, Insik Shin, and Byoungyoung Lee. 2020. HFL: Hybrid Fuzzing on the Linux Kernel.. In _NDSS_.
- Klees et al. (2018) George Klees, Andrew Ruef, Benji Cooper, Shiyi Wei, and Michael Hicks. 2018. Evaluating fuzz testing. In _Proceedings of the 2018 ACM SIGSAC Conference on Computer and Communications Security_. 2123–2138.
- Kreiss et al. (2019) Sven Kreiss, Lorenzo Bertoni, and Alexandre Alahi. 2019. Pifpaf: Composite fields for human pose estimation. In _Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition_. 11977–11986.
- Lampropoulos et al. (2019) Leonidas Lampropoulos, Michael Hicks, and Benjamin C Pierce. 2019. Coverage guided, property based testing. _Proceedings of the ACM on Programming Languages_ 3, OOPSLA (2019), 1–29.
- Lampropoulos et al. (2017) Leonidas Lampropoulos, Zoe Paraskevopoulou, and Benjamin C Pierce. 2017. Generating good generators for inductive relations. _Proceedings of the ACM on Programming Languages_ 2, POPL (2017), 1–30.
- Lattner et al. (2020) Chris Lattner, Mehdi Amini, Uday Bondhugula, Albert Cohen, Andy Davis, Jacques Pienaar, River Riddle, Tatiana Shpeisman, Nicolas Vasilache, and Oleksandr Zinenko. 2020. MLIR: A compiler infrastructure for the end of Moore’s law. _arXiv preprint arXiv:2002.11054_ (2020).
- Lattner (2002) Chris Arthur Lattner. 2002. _LLVM: An infrastructure for multi-stage optimization_. Ph.D. Dissertation. University of Illinois at Urbana-Champaign.
- Le et al. (2014) Vu Le, Mehrdad Afshari, and Zhendong Su. 2014. Compiler validation via equivalence modulo inputs. _ACM Sigplan Notices_ 49, 6 (2014), 216–226.
- Lee (2013) Keith Lee. 2013. Using LLDB. In _Pro Objective-C_. Springer, 415–434.
- Lemieux and Sen (2018) Caroline Lemieux and Koushik Sen. 2018. Fairfuzz: A targeted mutation strategy for increasing greybox fuzz testing coverage. In _Proceedings of the 33rd ACM/IEEE International Conference on Automated Software Engineering_. 475–485.
- Li et al. (2018) Jun Li, Bodong Zhao, and Chao Zhang. 2018. Fuzzing: a survey. _Cybersecurity_ 1, 1 (2018), 1–13.
- Li et al. (2020) Mingzhen Li, Yi Liu, Xiaoyan Liu, Qingxiao Sun, Xin You, Hailong Yang, Zhongzhi Luan, Lin Gan, Guangwen Yang, and Depei Qian. 2020. The deep learning compiler: A comprehensive survey. _IEEE Transactions on Parallel and Distributed Systems_ 32, 3 (2020), 708–727.
- Manès et al. (2019) Valentin Jean Marie Manès, HyungSeok Han, Choongwoo Han, Sang Kil Cha, Manuel Egele, Edward J Schwartz, and Maverick Woo. 2019. The art, science, and engineering of fuzzing: A survey. _IEEE Transactions on Software Engineering_ (2019).
- Miotto et al. (2018) Riccardo Miotto, Fei Wang, Shuang Wang, Xiaoqian Jiang, and Joel T Dudley. 2018. Deep learning for healthcare: review, opportunities and challenges. _Briefings in bioinformatics_ 19, 6 (2018), 1236–1246.
- Odena et al. (2019) Augustus Odena, Catherine Olsson, David Andersen, and Ian Goodfellow. 2019. Tensorfuzz: Debugging neural networks with coverage-guided fuzzing. In _International Conference on Machine Learning_. PMLR, 4901–4911.
- Pankratz (2020) David Pankratz. 2020. TVMFuzz: Fuzzing Tensor-level Intermediate Representation in TVM. `https://github.com/dpankratz/TVMFuzz`.
- Park et al. (2003) Neungsoo Park, Bo Hong, and Viktor K Prasanna. 2003. Tiling, block data layout, and memory hierarchy performance. _IEEE Transactions on Parallel and Distributed Systems_ 14, 7 (2003), 640–654.
- Park et al. (2020) Soyeon Park, Wen Xu, Insu Yun, Daehee Jang, and Taesoo Kim. 2020. Fuzzing javascript engines with aspect-preserving mutation. In _2020 IEEE Symposium on Security and Privacy (SP)_. IEEE, 1629–1642.
- Paszke et al. (2019) Adam Paszke, Sam Gross, Francisco Massa, Adam Lerer, James Bradbury, Gregory Chanan, Trevor Killeen, Zeming Lin, Natalia Gimelshein, Luca Antiga, et al. 2019. Pytorch: An imperative style, high-performance deep learning library. _Advances in neural information processing systems_ 32 (2019), 8026–8037.
- Pei et al. (2017) Kexin Pei, Yinzhi Cao, Junfeng Yang, and Suman Jana. 2017. Deepxplore: Automated whitebox testing of deep learning systems. In _proceedings of the 26th Symposium on Operating Systems Principles_. 1–18.
- Pham et al. (2019) Hung Viet Pham, Thibaud Lutellier, Weizhen Qi, and Lin Tan. 2019. CRADLE: Cross-Backend Validation to Detect and Localize Bugs in Deep Learning Libraries. In _2019 IEEE/ACM 41st International Conference on Software Engineering (ICSE)_. 1027–1038. `https://doi.org/10.1109/ICSE.2019.00107`
- Ragan-Kelley et al. (2013) Jonathan Ragan-Kelley, Connelly Barnes, Andrew Adams, Sylvain Paris, Frédo Durand, and Saman Amarasinghe. 2013. Halide: a language and compiler for optimizing parallelism, locality, and recomputation in image processing pipelines. _Acm Sigplan Notices_ 48, 6 (2013), 519–530.
- Rao and Frtunikj (2018) Qing Rao and Jelena Frtunikj. 2018. Deep learning for self-driving cars: Chances and challenges. In _Proceedings of the 1st International Workshop on Software Engineering for AI in Autonomous Systems_. 35–38.
- Rotem et al. (2018) Nadav Rotem, Jordan Fix, Saleem Abdulrasool, Garret Catron, Summer Deng, Roman Dzhabarov, Nick Gibson, James Hegeman, Meghan Lele, Roman Levenstein, et al. 2018. Glow: Graph lowering compiler techniques for neural networks. _arXiv preprint arXiv:1805.00907_ (2018).
- Serebryany (2016) Kosta Serebryany. 2016. Continuous fuzzing with libfuzzer and addresssanitizer. In _2016 IEEE Cybersecurity Development (SecDev)_. IEEE, 157–157.
- Serebryany (2017) Kostya Serebryany. 2017. OSS-Fuzz-Google’s continuous fuzzing service for open source software. (2017).
- Smith et al. (2014) Tyler M Smith, Robert Van De Geijn, Mikhail Smelyanskiy, Jeff R Hammond, and Field G Van Zee. 2014. Anatomy of high-performance many-threaded matrix multiplication. In _2014 IEEE 28th International Parallel and Distributed Processing Symposium_. IEEE, 1049–1059.
- Stroustrup (2017) Bjarne Stroustrup. 2017. Why doesn’t C++ provide a "finally" construct? `https://www.stroustrup.com/bs_faq2.html#finally`.
- Tian et al. (2018) Yuchi Tian, Kexin Pei, Suman Jana, and Baishakhi Ray. 2018. Deeptest: Automated testing of deep-neural-network-driven autonomous cars. In _Proceedings of the 40th international conference on software engineering_. 303–314.
- Tillet et al. (2019) Philippe Tillet, Hsiang-Tsung Kung, and David Cox. 2019. Triton: an intermediate language and compiler for tiled neural network computations. In _Proceedings of the 3rd ACM SIGPLAN International Workshop on Machine Learning and Programming Languages_. 10–19.
- Vaswani et al. (2017) Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N Gomez, Łukasz Kaiser, and Illia Polosukhin. 2017. Attention is all you need. In _Advances in neural information processing systems_. 5998–6008.
- Wang et al. (2020) Zan Wang, Ming Yan, Junjie Chen, Shuang Liu, and Dongdi Zhang. 2020. Deep learning library testing via effective model generation. In _Proceedings of the 28th ACM Joint Meeting on European Software Engineering Conference and Symposium on the Foundations of Software Engineering_. 788–799.
- Wiki (2016) Glibc Wiki. 2016. Fuzzing libc. `https://sourceware.org/glibc/wiki/FuzzingLibc`.
- Wongsuphasawat et al. (2017) Kanit Wongsuphasawat, Daniel Smilkov, James Wexler, Jimbo Wilson, Dandelion Mane, Doug Fritz, Dilip Krishnan, Fernanda B Viégas, and Martin Wattenberg. 2017. Visualizing dataflow graphs of deep learning models in tensorflow. _IEEE transactions on visualization and computer graphics_ 24, 1 (2017), 1–12.
- Yang et al. (2011) Xuejun Yang, Yang Chen, Eric Eide, and John Regehr. 2011. Finding and understanding bugs in C compilers. In _Proceedings of the 32nd ACM SIGPLAN conference on Programming language design and implementation_. 283–294.
- Young et al. (2018) Tom Young, Devamanyu Hazarika, Soujanya Poria, and Erik Cambria. 2018. Recent trends in deep learning based natural language processing. _ieee Computational intelligenCe magazine_ 13, 3 (2018), 55–75.
- Zalewski (2018) Michal Zalewski. 2018. American Fuzzing Lop (AFL). `https://lcamtuf.coredump.cx/afl/`.
- Zhang et al. (2018) Mengshi Zhang, Yuqun Zhang, Lingming Zhang, Cong Liu, and Sarfraz Khurshid. 2018. DeepRoad: GAN-based metamorphic testing and input validation framework for autonomous driving systems. In _2018 33rd IEEE/ACM International Conference on Automated Software Engineering (ASE)_. IEEE, 132–142.
- Zhang et al. (2017) Qirun Zhang, Chengnian Sun, and Zhendong Su. 2017. Skeletal program enumeration for rigorous compiler testing. In _Proceedings of the 38th ACM SIGPLAN Conference on Programming Language Design and Implementation_. 347–361.
- Zhao et al. (2021) Jie Zhao, Bojie Li, Wang Nie, Zhen Geng, Renwei Zhang, Xiong Gao, Bin Cheng, Chen Wu, Yun Cheng, Zheng Li, et al. 2021. AKG: automatic kernel generation for neural processing units using polyhedral transformations. In _Proceedings of the 42nd ACM SIGPLAN International Conference on Programming Language Design and Implementation_. 1233–1248.
- Zhong et al. (2020) Rui Zhong, Yongheng Chen, Hong Hu, Hangfan Zhang, Wenke Lee, and Dinghao Wu. 2020. Squirrel: Testing database management systems with language validity and coverage feedback. In _Proceedings of the 2020 ACM SIGSAC Conference on Computer and Communications Security_. 955–970.
- Zhou et al. (2020) Husheng Zhou, Wei Li, Zelun Kong, Junfeng Guo, Yuqun Zhang, Bei Yu, Lingming Zhang, and Cong Liu. 2020. Deepbillboard: Systematic physical-world testing of autonomous driving systems. In _2020 IEEE/ACM 42nd International Conference on Software Engineering (ICSE)_. IEEE, 347–358.
