# Benchmarking Deep Learning Fuzzers

> **Paper metadata**
>
> - **Authors:** Nima Shiri Harzevili, Hung Viet Pham, Song Wang
> - **Published:** 2023-10-10
> - **Venue:** arXiv (no publication venue in its registry records)
> - **Identifier:** `arXiv:2310.06912v1`
> - **Source URL:** https://arxiv.org/abs/2310.06912v1
> - **Edition:** arxiv:2310.06912v1
> - **Ingest source:** `README/Papers/pdfs/2023-harzevili-benchmarking-deep-learning-fuzzers.pdf`
> - **PDF SHA-256:** `62387115b8c7bf5cbd722b97acf16b6e8dbd774e679165969f0f89b1955b3fa7`
> - **Evidence Digest:** `79107aa24543db1f16ac0406e0601102d765b9b466c8846c213fa678d6c7b060`
> - **Ingested:** 2027-01-01
> - **Transcription method:** pymupdf4llm + clean-pdf-http.py (accounts/fireworks/routers/deepseek-v4p1-flash-1214-ultrafast, gated by check-cleanup.py)

## Related repository material

- **Papers:** [The Correctness Illusion in LLM-Generated GPU Kernels](./2026-sarkar-correctness-illusion-llm-generated-gpu-kernels.md) — cites this paper (arXiv:2310.06912)

- **Plan & brief:** [Plan 002 — Verification pipeline](../Plans/002-verification-pipeline-and-ergonomics-plan.md) · [Research brief](../Guides/.briefs/inference-verification-methodology-find-papers-brief.md) — this search collected the paper for its kernel, scheduler or measurement verification method.

---

# Benchmarking Deep Learning Fuzzers

Nima Shiri Harzevili, Hung Viet Pham, Song Wang Lassonde School of Engineering, York University Toronto, Canada

{nshiri,hvpham,wangsong}@yorku.ca

## ABSTRACT

In recent years, the practice of fuzzing Deep Learning (DL) libraries has garnered significant attention in the software engineering community. Many DL fuzzers have been proposed to generate malformed inputs to test DL APIs. Although most of these fuzzers have been demonstrated to be effective in detecting bugs and outperform their respective prior work in finding more or different bugs, there remains a gap in benchmarking these DL fuzzers regarding their effectiveness against ground-truth real-world bugs in DL libraries. Since the existing comparisons among these DL fuzzers mainly focus on comparing bugs detected by them, they cannot provide a direct, in-depth evaluation of different DL fuzzers.

In this work, we set out to conduct the first ground-truth empirical evaluation of state-of-the-art DL fuzzers. Specifically, we first manually created an extensive DL bug benchmark dataset, which includes 627 real-world DL bugs from TensorFlow and PyTorch libraries reported by users between 2020 and 2022. Then we run three state-of-the-art DL fuzzers, i.e., FreeFuzz, DeepRel, and DocTer, on the benchmark by following their instructions. We find that these fuzzers are unable to detect many real bugs collected in our benchmark dataset. Specifically, most (235) of the 257 applicable bugs cannot be detected by any fuzzer.

Our systematic analysis further identifies four major, broad, and common factors that affect these fuzzers’ ability to detect real bugs. These findings present opportunities to improve the performance of the fuzzers in future work. As a proof of concept, we propose a lightweight corner case generator as an extension to the three DL fuzzers, which simply covers several boundary values as well as DL-specific data types. It helps FreeFuzz, DeepRel, and DocTer detect 12, 12, and 14 more bugs, respectively, that were overlooked by the original fuzzers. Overall, this work complements prior studies on DL fuzzers with an extensive performance evaluation and provides a benchmark for future DL library fuzzing studies. Also, our proposed corner case generator proves that the fuzzers can be extended to detect more bugs by extending their internal fuzzing logic based on the insights provided in root cause analysis.

Permission to make digital or hard copies of all or part of this work for personal or classroom use is granted without fee provided that copies are not made or distributed for profit or commercial advantage and that copies bear this notice and the full citation on the first page. Copyrights for components of this work owned by others than ACM must be honored. Abstracting with credit is permitted. To copy otherwise, or republish, to post on servers or to redistribute to lists, requires prior specific permission and/or a fee. Request permissions from permissions@acm.org. _Conference’17, July 2017, Washington, DC, USA_

© 2018 Association for Computing Machinery. ACM ISBN 978-1-4503-XXXX-X/18/06...$15.00 https://doi.org/XXXXXXX.XXXXXXX

## CCS CONCEPTS

- **Software and its engineering** → **Software evolution**; **Software libraries and repositories**; • **Computing methodologies** → **Machine learning**.

## KEYWORDS

Deep learning, fuzz testing, benchmarking

**ACM Reference Format:**

Nima Shiri Harzevili, Hung Viet Pham, Song Wang. 2018. Benchmarking Deep Learning Fuzzers. In _Proceedings of ACM Conference (Conference’17)._ ACM, New York, NY, USA, 12 pages. https://doi.org/XXXXXXX.XXXXXXX

## 1 INTRODUCTION

In recent years, fuzz testing [48], which detects bugs via generating malformed inputs, has been adopted to test deep learning libraries [11, 55, 57]. Specifically, DocTer [57] is the first approach for API-level DL testing in which it extracts DL-specific input constraints from API documentation. Further, it creates rules from syntactic patterns found in API descriptions, which are then applied to a large number of API documents in popular DL libraries to extract their input parameter constraints. The extracted constraints are then used to automatically generate valid and invalid inputs to test DL API functions. FreeFuzz [55] is the second step toward finding bugs in DL libraries using fuzz testing; it generates random inputs and feeds them into the target DL library to see how it reacts. Along this line, DeepRel [11] extends FreeFuzz by using test inputs from one API to test other related APIs that share similar input parameters, with the assumption that APIs with similar input parameters can share input specifications. All three DL fuzzers have been evaluated to effectively detect crashes and logical bugs in DL libraries.

Although these tools have been demonstrated to be effective in detecting bugs in DL libraries and outperforming their prior work in finding more or different bugs, there remains a gap between the evaluated result and the tools’ practical effectiveness. Specifically, prior evaluation failed to completely evaluate the tools’ effectiveness, bug detection scope, and limitations against ground-truth DL library bugs. This leaves an unanswered question: _How effectively and thoroughly can these DL fuzzers find bugs in practice?_

To our knowledge, no effort exists in the literature to evaluate DL fuzzers for detecting real bugs from an extensive ground-truth bug dataset. In this paper, we conduct the first extensive and systematic empirical study to compare three well-known DL fuzzers, including DocTer [57], FreeFuzz [55], DeepRel [11] on two popular and opensource DL libraries (TensorFlow and PyTorch). The first important step is to collect a ground-truth benchmark with real-world bugs from DL libraries. Specifically, we manually created an extensive DL bug benchmark dataset that includes 627 real-world DL bugs from TensorFlow and PyTorch reported between 2020 and 2022. To

**Table 1: Characteristics of DL fuzzers used in this study.**

| Fuzzer   | Mutation Strategy |                |                     |             | Oracles |         |             |                     |
| -------- | ----------------- | -------------- | ------------------- | ----------- | ------- | ------- | ----------- | ------------------- |
|          | Boundary-input    | Shape mutation | Value/Type mutation | Valid value | Crash   | CPU/GPU | Performance | Value Inconsistency |
| FreeFuzz | Random            | ✓              | ✓                   | ×           | ✓       | ✓       | ✓           | ×                   |
| DeepRel  | Random            | ✓              | ✓                   | ×           | ✓       | ×       | ×           | ✓                   |
| DocTer   | Rule-based        | ✓              | ✓                   | ✓           | ✓       | ×       | ×           | ×                   |

collect the bugs, we automatically extracted GitHub bugs using a keyword-matching approach [60] from TensorFlow and PyTorch repositories. Since the automatic extraction may introduce false positives, we further conducted a manual analysis process to verify each bug collected. In the second step, we rigorously run the three DL fuzzers by following their instructions on the corresponding release versions of the collected bugs.

Our analysis explores the performance of each DL fuzzers (Section 4) from the following three aspects: the number of bugs it can theoretically find (i.e., scope), the number of bugs it actually detects (i.e., effectiveness), and how many inputs it generates to detect bugs on average (i.e., efficiency). Finally, we present a detailed quantitative and qualitative analysis of the detected bugs for each DL fuzzer and examine these fuzzers’ implementations to identify the challenges that existing tools face and the factors that affect their bug detection abilities. In this work, we investigate the following research questions:

**RQ1:** _What is the distribution of bugs extracted from DL libraries?_ **RQ2:** _How effectively and thoroughly can these fuzzers detect real-world DL bugs?_

**RQ3:** _What are the characteristics of detected DL bugs?_

**RQ4:** _What are the reasons for missing detecting bugs?_

Overall, we find that these fuzzers miss detecting a large number of the real bugs in our benchmark dataset, i.e., 235 out of the 257 applicable bugs cannot be detected by any fuzzer. Our analysis reveals that DocTer is effective in detecting crash bugs due to its strong crash oracle, while FreeFuzz and DeepRel are capable of detecting crashes and a limited number of logical bugs since they support both crash and precision oracles. Finally, we discuss implications that can improve future DL library fuzzers by analyzing the root cause of missing bugs that are outside of the detection scope of the studied fuzzers. As a proof of concept, we propose a lightweight corner case generator as an extension to the three DL fuzzers, which simply covers several boundary values as well as DL-specific data types. It helps FreeFuzz, DeepRel, and DocTer detect 12, 12, and 14 new bugs, respectively, that were overlooked by the original fuzzers. Overall, we believe this work complements prior studies on DL fuzzers with an extensive performance evaluation and provides a benchmark for future DL library fuzzing studies.

This paper makes the following contributions:

- We take the first step to conduct an empirical study against real-world DL library bugs to evaluate state-of-the-art DL fuzzers, which provides a complementary perspective on prior studies regarding the comparison among DL fuzzers.

- We create the first benchmarking dataset for evaluating DL fuzzers rigorously, which includes 627 reproducible bugs from TensorFlow and PyTorch.

- We conduct an in-depth quantitative and qualitative evaluation of DL fuzzers and present findings regarding the scope, effectiveness, and efficiency of these DL fuzzers.

- We release the dataset and source code of our experiments to help other researchers replicate and extend our study<sup>1</sup> .

The rest of this paper is organized as follows. Section 2 describes the methodology of our approach. Section 3 and Section 4 respectively show the experimental setup and the evaluation results. Section 5 discusses the threats to the validity of this work. Section 6 shows our corner case generator for improving DL fuzzers. Section 7 presents the related studies. Section 8 discuss the threats to the validity of this work. Section 9 concludes this paper.

## 2 APPROACH

In this section, we present our approach to constructing a benchmark to evaluate the effectiveness of the studied DL fuzzers. First, we explain the process of selecting DL fuzzers for our benchmark analysis (Section 2.1). We then discuss the selection of subject DL libraries (Section 2.2). Finally, we explain how we gathered real-world bugs using a combination of automatic filtering and manual analysis (Section 2.3).

## 2.1 Selection of DL fuzzers

The focus of our research is on the examination of three state-of-the-art DL fuzzers: FreeFuzz [55], DeepRel [11], and DocTer [57], which are currently being developed and freely available to the public. Even though there are multiple fuzzing tools proposed both in the academia [4, 16, 25, 28, 58] and the industry [15, 18, 46], in this paper, we give particular attention to fuzzers that concentrate on DL library fuzzing. There are a few reasons why we specifically concentrate on API-level fuzzing of high-level DL APIs written in Python. First, DL libraries are commonly used via their Python APIs from the front end, while the actual computations are performed in the DL backend (which is mainly programmed in C/C++). While some general fuzzers use C/C++ APIs for fuzzing, testing DL libraries in their typical usage (i.e., via Python APIs) is the most effective way to detect bugs that are important to users. Second, DL libraries differ significantly from traditional software systems [22, 47] primarily due to their use of tensors–a unique data structure in which all computations occur at the tensor level. We chose to focus on DL fuzzers because they can simulate the tensor data structure for fuzzing, whereas general fuzzers are only capable of modeling preemptive data structures.

Table 1 outlines the key characteristics of the three fuzzers analyzed in this paper. We performed a manual analysis of the source code and documentation for each fuzzing tool to assess its capabilities and limitations. We characterize DL fuzzers mainly based on their mutation strategies and types of oracles. This comprehensive analysis allows us to compare the effectiveness of each fuzzer. **DocTer [57]** is a fuzzing tool that uses two major techniques for testing DL APIs: _DL-specific constraint extraction_ and _DL-specific input generation_. Initially, DocTer extracted input constraints specific to DL libraries from API documentation. It generates rules from syntactic patterns found in API descriptions and applies them to a large number of API documents in popular DL libraries to extract their input parameter constraints. The constraints are then used to guide its fuzzer to generate conform, violate, and boundary inputs to DL APIs. Once the test cases are generated, DocTer executes them and performs stack trace analysis to look for crash bugs such as _Segmentation Fault_, _Bus Errors_, _Aborts_, and _Floating point exceptions_. **FreeFuzz [55]** is an API-level fuzz testing tool that performs test case generation using random value and type mutation. It also supports boundary input values to generate test cases that find edge cases in DL libraries. However, the boundary input generation is random, unlike DocTer, where rules are used to guide the boundary input generation. FreeFuzz uses three types of oracles: crash, cuda, and precision. Like DocTer, FreeFuzz also uses the same crash oracle, i.e., by analyzing the log message produced by the test case. In terms of Cuda Oracle, FreeFuzz runs the test case under two configurations: CPU and GPU. Then, using differential testing, it compares the output of APIs under two settings. Inconsistent outputs between these two settings indicate a potential bug. Regarding precision oracles, FreeFuzz considers the metamorphic relation between two APIs with the same input specification, e.g., Tensors with the same data type and dimensions, to determine which one is executing faster compared to the other one.

**DeepRel [11]** extends FreeFuzz by using test inputs from one API to test other related APIs that share similar input parameters. It hypothesizes that APIs with similar input parameters can share input specifications. Like FreeFuzz, it also supports type and value mutation of preemptive data structures as well as tensor data structures. Its major difference when compared to FreeFuzz and DocTer is the oracle where DeepRel compares two semantically related APIs in terms of equivalence value and status.

> 1https://anonymous.4open.science/r/Benchmarking-DL-Fuzzers-AED2/README.md

## 2.2 DL libraries selection

In this study, we chose TensorFlow [1] and PyTorch [39] which are both very popular DL frameworks that have been widely used in the literature [8, 30, 41, 54] for two main reasons. First, there are numerous usages of TensorFlow and PyTorch in various application domains, including image classification [2, 33], big data analysis [14], pattern recognition [32], self-driving [27, 42, 47] and Natural Language Processing [3, 35, 44]. Second, the three benchmark fuzzers used in this paper have used TensorFlow and PyTorch as their target DL libraries for fuzzing.

## 2.3 Automated collection of real-world DL bugs

This study aims to evaluate the efficacy of three state-of-the-art DL fuzzers in practice. To this end, we first need to collect a set of real-world bugs. In this paper, we use the term “bug” in a general sense to refer to any kind of software defect, including security vulnerabilities, logical bugs, and performance bugs. We first collect bugs from the GitHub repository of our subject libraries (i.e., TensorFlow and PyTorch)<sup>2</sup>. Since all the studied fuzzers require APIs with input parameters from DL libraries to conduct fuzzing testing, for each bug in our dataset, we identify and collect the corresponding buggy APIs and the library release in which the bug can be replicated.

We adopt the following two steps for automatic data collection: 1) We first filter bugs with the labels _bug_ and _bug-fix_ and 2) for each bug collected in step 1), we automatically analyze the title, body, and comments and search for bug-related keywords using the approach proposed in [60]. Specifically, we use the following keywords for different types of bugs:

**Security vulnerabilities**: _buffer overflow_, _integer overflow_, _cross-site scripting_, _remote code execution_, _memory leak_, _race condition_, _heap buffer overflow_, and _null pointer dereference_<sup>3</sup>. **Logical errors**: _wrong result_, _unexpected output_, _incorrect calculation_, _inconsistent behavior_, _unexpected behavior_, _incorrect logic_, _wrong calculation_, _logic error_.

**Performance errors**: _slow_, _high CPU usage_, _high memory usage_, _poor performance_, _slow response time_, _performance bottleneck_, _performance optimization_, _resource usage_.

At the end of this automated process, 2,459 issues from PyTorch and 334 issues from TensorFlow were collected for our manual validation. The reason behind this unbalanced number of reported issues is that PyTorch has a higher number of reported issues compared to TensorFlow. Additionally, the TensorFlow community also reports the security weaknesses in their security advisory<sup>4</sup>. That is why we also leveraged the security records reported in the advisory. Hence, we collect 179 security records that have already been analyzed and confirmed by the community as security vulnerabilities; hence, we exclude them from our manual analysis. While this automatic mining of GitHub repositories proved efficient in gathering a substantial number of issues, it also led to the inclusion of numerous unrelated or non-bug-related issues. To ensure the integrity of our manual analysis and focus solely on potential bugs, we chose to manually analyze the collected issues gathered from TensorFlow and PyTorch repositories. This thorough manual analysis helped us identify and validate actual bugs effectively.

## 2.4 Manual validation to create our benchmark dataset

_2.4.1 Manual Analysis Criteria._ Once we automatically collected the related bugs from the GitHub repository of TensorFlow and PyTorch, we performed manual analysis to filter false-positive instances. Here are the definitions of bugs that we used to guide our manual analysis:

**Security vulnerability** : A security vulnerability or weakness is a flaw in the source code of any general software or DL library that external attackers can exploit to take control of the software [10]. In our manual analysis, we are looking for weaknesses that are triggered by feeding malicious inputs to DL APIs.

2The GitHub repository can be considered a reliable source of bugs since the users often report bugs as issues

> 3Please note that due to brevity, we do not include all security keywords in the manuscript. We list all keywords in the GitHub repository of this paper.

4https://github.com/tensorflow/tensorflow/security/advisories

**Logical bug** : A logical bug [49] in a DL library refers to an error in the code that is not related to syntax or other obvious mistakes but rather to a flaw in the reasoning or logic behind the algorithm. In our benchmark, we include logical bugs that are triggered by malicious DL API inputs.

**Performance bug** : A performance bug [21] in a DL library refers to a bug that degrades the efficiency or speed of the DL model’s training or inference process. Performance bugs can occur for a variety of reasons, such as inefficient algorithm design, suboptimal hardware utilization, poor memory management, or excessive I/O operations. These bugs can negatively impact the scalability and usability of the DL model, making it harder to train and deploy at scale. In this study, we look for performance bugs that are caused by malicious inputs to DL APIs, e.g., feeding a very large input to trigger an Out of Memory (OOM) error.

For each bug, we examined its title, bug body, comments, linked PRs, and commits to determine whether the bug is related or not. We exclude the following types of unrelated bugs:

- Bugs that are specific to certain platforms, such as Windows, Apple M chips, Android, or IOS.

- Build and configuration bugs.

- Bugs in the backend, no high-level API is involved for triggering the bug.

- Bugs from external libraries such as torchvision.

- Bugs that do not require input parameters to be triggered.

For each collected bug, we retrieved the bug type, and release information for the involved APIs (the release in which the bugs can be replicated).

For each bug, the affected and patched releases are specified. In our experiments, we randomly chose one affected release that has not yet been patched. Users may report numerous releases affected by the bug, but we opt to consider only one affected release per bug when running the fuzzers. We also limit the data collection interval from 2020 to July 2022 (the time when the first fuzzer, i.e., DocTer [57], was released) to avoid bugs that were already identified and reported by the three studied fuzzers and maintain a fair evaluation.

_2.4.2 Manual Analysis Procedure._ Starting with the 2,459 and 334 automatically extracted bugs for PyTorch and TensorFlow repositories, respectively, the authors conducted a manual analysis with two rounds:

**Round 1** : Three authors independently reviewed PyTorch and TensorFlow and collected GitHub bugs. The authors extracted multiple pieces of information from each bug, i.e., the bug type, the involved APIs, and the affected release. Once the information is extracted, the authors cross-check the labeled bugs to mark possible disagreements (e.g., lack of consensus on the bug type). In this step, the disagreement rates were 27.3% and 19.1% for PyTorch and TensorFlow, respectively. In the end, 429 and 58 bugs (including disagreements) from PyTorch and TensorFlow are kept in the dataset.

**Round 2** : In this round, all authors were involved in the manual analysis of the 429 and 58 bugs in PyTorch and TensorFlow from Round 1, and disagreements were resolved with group discussions. The rate of disagreements at the end of this round was 0.02 and 0.01 for PyTorch and TensorFlow, respectively. At the end of the

**Table 2: Number of collected bugs**

| Library    | # Bugs | # Unique APIs | # Applicable Bugs | # Unique Applicable APIs |
| ---------- | ------ | ------------- | ----------------- | ------------------------ |
| PyTorch    | 393    | 278           | 201               | 152                      |
| TensorFlow | 234    | 194           | 56                | 58                       |
| Total      | 627    | 472           | 257               | 210                      |

round, we discarded any bug on which the authors could not reach a consensus. Finally, 393 and 55 bugs for PyTorch and TensorFlow are left in the dataset. Note that, in addition to these 55 TensorFlow bugs, we also collected 179 security records from the TensorFlow security advisories, resulting in 234 TensorFlow bugs in our benchmark.

## 3 EXPERIMENT SETUP

### 3.1 Experiment Data

Table 2 shows the number of collected bugs and unique APIs in our benchmark. The total number of bugs (# Bugs) we could get after our manual analysis is 393 and 234 for PyTorch and TensorFlow. Since the internal database of the fuzzers may not cover all APIs we collected, We consider a bug applicable if its buggy DL API exists in the internal database of the target fuzzer. Column _# Applicable Bugs_ shows the total number of applicable bugs that we collected which are also present in the internal database of the employed fuzzers, while column _# Unique Applicable APIs_ shows the total number of corresponding applicable unique APIs.

### 3.2 Configuring DL fuzzers

In this section, we describe the steps we took to set up the DL fuzzers used in our benchmark analysis. It should be noted that we followed the provided instructions in the replication documentation of each DL fuzzer.

**FreeFuzz [55]** : To run FreeFuzz, we enabled crash, cuda, and precision oracles. We also set the float difference cut-off value as its default value of 1 _𝑒_ − 2. We also set _max_time_bound_ and _time_thresold_ to the default values of 10 and 1 _𝑒_ − 3 respectively. Regarding the mutation strategies, we enabled value mutation, type mutation, and database mutation. We also set the number of times FreeFuzz performs testing for each API to 500.

**DeepRel [11]** : Compared to FreeFuzz, there are three more hyperparameters to be set for DeepRel. We set the test number (i.e., the number of times each API is executed to generate a test case) to 500 (meaning that for each API, 500 test cases are generated with different inputs), _top_k_ parameter to 3, and the number of iterations to 1 (as instructed). Note that for both FreeFuzz and DeepRel, we use the same internal database for both TensorFlow and PyTorch libraries.

**DocTer [57]** : There are multiple DocTer hyperparameters that we have to configure. The most important parameter is the fuzzing mode which we set as _violate_ . We also set _fuzz_optional_p=0.2_ , _mutate_p=0.4_ , and _timeout=10_ . We fuzz each API 500 times as suggested and use DocTer’s own rules and internal database for fuzzing.

We perform the experiment on a machine equipped with Intel(R) Core(TM) i7-10700F CPU @ 2.90GHz, NVIDIA GTX 1660 Ti GPU, 16GB of RAM, Ubuntu 22.04, Python 3.6 to 3.10 for different releases of PyTorch and TensorFlow. Using our machine configuration, the time cost of running the fuzzers is shown in Table. 3.

**Table 3: Time cost of running each fuzzer (in terms of CPU hours)**

| Tool     | PyTorch | TensorFlow | Total |
| -------- | ------- | ---------- | ----- |
| FreeFuzz | 20      | 30         | 50    |
| DeepRel  | 30      | 40         | 70    |
| DocTer   | 24      | 35         | 59    |

**Table 3: Time cost of running each fuzzer (in terms of CPU hours)**

**Figure 1: Top bug types in PyTorch and TensorFlow libraries**

## 3.3 Evaluation Metrics

In this study, we then use the following metrics to measure the performance of each DL fuzzer based on the number of detected bugs:

**Number of generated test cases** is a typical metric to assess the effectiveness of the studied DL fuzzers. This metric counts the number of distinct test cases generated by each fuzzer.

**Number of true bugs detected** determines the number of real-world bugs discovered by a fuzzer. To calculate this metric, we performed a manual cross-check between every potential bug in each PyTorch and TensorFlow release with bugs in our benchmark. This involves manually matching the log messages or stack traces of the generated test cases by a fuzzer under each release with the log messages or stack traces reported in real-world bugs. We considered a bug detected by a fuzzer to be true if there was a match between the log message or stack traces of any generated test case and the bug.

## 4 RESULTS AND ANALYSIS

## 4.1 RQ1: Distribution of Bugs Studied

**Approach:** In this RQ, we investigate the distribution of bug types extracted by mining issues from the GitHub repositories of PyTorch and TensorFlow. As the basic information of each bug has already been collected in our data collection (Section 2.3), we directly analyze our bug dataset for answering this RQ.

**Result:** Figure 1 shows the distribution of bug types in the PyTorch and TensorFlow libraries. The x-axis represents the different bug types, and the y-axis shows the number of issues reported for each bug type. The blue bars show the PyTorch distribution, while the red ones show the distribution of bugs in TensorFlow. _Runtime error_ is the most frequent bug type, accounting for 119 issues in the PyTorch library. _Inconsistent result_ , _Internal Assertion failure_ , and _Segmentation fault_ are also relatively high, indicating a significant number of issues reported for these bug types. Regarding the TensorFlow library, we can observe that _Internal Assertion failure_ is the most common type of bug in the TensorFlow library, with a total of 49 reported issues. _Nullptr dereference_ is the second most common type, with 36 reported issues, followed by _Division by zero_ with 30 issues.

**Answer to RQ1:** _Runtime error_ is the most frequent bug type, with 119 issues reported in the PyTorch library. _Internal Assertion Failure_ is the most common type of bug with 49 reported issues in the TensorFlow library, followed by _Nullptr dereference_ with 36 issues and _Division by zero_ with 30 issues.

## 4.2 RQ2: Performance of Fuzzers

**Approach:** To address this RQ, we first create an anaconda environment for the corresponding release of each applicable bug (either PyTorch or TensorFlow) with CUDA and the necessary dependencies of fuzzers enabled. After that, we run fuzzer to generate tests for the involved APIs of the bug. We ran all the test cases generated by the fuzzer and stored the stack trace logs and runtime error messages. Finally, we manually compared the reported bugs by fuzzers with the ground-truth real bugs to determine if the reported bugs overlapped with the real bugs.

**Result:** Table 4 and Table 5 present the detection results of three tools, i.e., FreeFuzz, DeepRel, and DocTer, on various releases of the PyTorch and TensorFlow libraries. The table is divided into three broad columns and two independent columns. The first column shows the release number of a DL library, and the second column shows the total number of issues collected that affect the release shown in the first column. There are three sub-columns under each fuzzer that indicate the total number of applicable issues for a specific fuzzer, the number of test cases generated by the fuzzer on each release, and finally, the last sub-column presents the number of hits, i.e., the number of detected bugs by the fuzzer that match the real-world applicable bug in our benchmark dataset.

We report the hit rate of the fuzzers on the different releases of PyTorch and TensorFlow based on the applicable bugs for each release.Then the hit rate of a fuzzer on a specific library refers to the total number of bugs that can be detected by the fuzzer on all releases of the target library. We can observe that FreeFuzz detected the most bugs with a hit rate of 4.55%, followed by DeepRel, i.e., the hit rate is 3.9% in the PyTorch library. DocTer is the weakest fuzzer in terms of hit rate in the PyTorch library, with only 0.7%. In TensorFlow, DocTer is the best fuzzer, detecting 7.3% of real-world bugs, followed by FreeFuzz and DeepRel, which detected 4.6% and 2% respectively.

On different releases of the PyTorch library, FreeFuzz and DeepRel generate 46,003 and 60,031 test cases, respectively, while DocTer only generates 4,461 test cases. The pattern is also present in the TensorFlow library, where FreeFuzz and DeepRel can jointly create 49,702 test cases, whereas DocTer generates only 1,220 test cases. The large number of test cases generated by FreeFuzz and DeepRel is due to the fact that they used more oracles and a larger input space than DocTer.

**Table 4: Results of FreeFuzz, DeepRel, and DocTer on different releases of PyTorch. We also show the total number of generated test cases. # Hit shows the number of bugs detected by a fuzzer on a release that matches the bugs in our benchmark dataset.**

| PyTorch |            | FreeFuzz        |              |       | DeepRel         |              |       | DocTer          |              |       |
| ------- | ---------- | --------------- | ------------ | ----- | --------------- | ------------ | ----- | --------------- | ------------ | ----- |
| Release | Total bugs | Applicable bugs | # test cases | # Hit | Applicable bugs | # test cases | # Hit | Applicable bugs | # test cases | # Hit |
| v1.0.0  | 3          | 1               | -            | -     | 1               | -            | -     | 2               | -            | -     |
| v1.4.0  | 1          | 1               | 295          | 0     | 1               | 2240         | 0     | -               | 36           | 0     |
| v1.5.0  | 2          | 2               | 5033         | 0     | 2               | 2896         | 0     | 1               | 13           | 0     |
| v1.6.0  | 2          | 2               | 1858         | 0     | 2               | 2880         | 0     | 1               | 342          | 0     |
| v1.7.0  | 26         | 9               | 0            | -     | 9               | 3142         | 0     | 8               | 352          | 1     |
| v1.7.1  | 31         | 11              | 2826         | 0     | 11              | 3123         | 0     | 11              | 357          | 0     |
| v1.8.0  | 23         | 6               | 5371         | 0     | 6               | 5563         | 1     | 7               | 355          | 0     |
| v1.8.1  | 21         | 9               | 70           | 0     | 9               | 5514         | 0     | 11              | 345          | 0     |
| v1.8.2  | 2          | -               | -            | -     | -               | -            | -     | 1               | 345          | 0     |
| v1.9.0  | 44         | 14              | 79           | 1     | 14              | 5529         | 0     | 9               | 393          | 0     |
| v1.9.1  | 15         | 6               | 59           | 0     | 6               | 5497         | 0     | 6               | 397          | 0     |
| v1.10.0 | 45         | 17              | 7196         | 0     | 17              | 5939         | 2     | 14              | 0            | 0     |
| v1.10.1 | 68         | 42              | 7313         | 7     | 42              | 5929         | 4     | 25              | 355          | 0     |
| v1.11.0 | 96         | 50              | 1796         | 0     | 50              | 0            | -     | 33              | 391          | 0     |
| v1.12.0 | 11         | 5               | 7367         | 0     | 5               | 5969         | 0     | 4               | 401          | 0     |
| v1.13.0 | 3          | 1               | 6740         | 0     | 1               | 5810         | 0     | 1               | 379          | 0     |
| Total   | 393        | 176             | 46003        | 8     | 176             | 60031        | 7     | 134             | 4461         | 1     |

**Table 5: Results of FreeFuzz, DeepRel, and DocTer on different releases of TensorFlow library.**

| TensorFlow |            | FreeFuzz        |              |       | DeepRel         |              |       | DocTer          |              |       |
| ---------- | ---------- | --------------- | ------------ | ----- | --------------- | ------------ | ----- | --------------- | ------------ | ----- |
| Release    | Total bugs | Applicable bugs | # test cases | # Hit | Applicable bugs | # test cases | # Hit | Applicable bugs | # Test cases | # Hit |
| v2.0.0     | 1          | -               | -            | -     | -               | -            | -     | -               | -            | -     |
| v2.2.0     | 1          | -               | -            | -     | -               | -            | -     | -               | -            | -     |
| v2.3.0     | 5          | 1               | 2414         | 0     | 1               | 5451         | 0     | 1               | 517          | 0     |
| v2.3.1     | 1          | -               | -            | -     | -               | -            | -     | -               | -            | -     |
| v2.4.0     | 126        | 13              | 3482         | 0     | 13              | 5554         | 1     | 6               | 436          | 2     |
| v2.5.0     | 1          | -               | -            | -     | -               | -            | -     | -               | -            | -     |
| v2.6.0     | 31         | 12              | 38           | 1     | 12              | 0            | 0     | 12              | 0            | -     |
| v2.7.0     | 16         | 2               | 5649         | 1     | 2               | 2843         | 0     | 2               | 124          | 0     |
| v2.8.0     | 22         | 4               | 5480         | 0     | 4               | 2850         | 0     | 6               | 137          | 1     |
| v2.9.0     | 14         | 6               | 4817         | 0     | 6               | 2830         | 0     | 8               | 6            | 0     |
| v2.9.1     | 1          | -               | -            | -     | -               | -            | -     | -               | -            | -     |
| v2.10.0    | 2          | -               | -            | -     | -               | -            | -     | 1               | 0            | -     |
| v2.11.0    | 13         | 5               | 5612         | 0     | 5               | 2682         | 0     | 5               | 0            | -     |
| Total      | 234        | 43              | 27492        | 2     | 43              | 22210        | 1     | 41              | 1220         | 3     |

**Answer to RQ2:** Out of the 627 bugs in the curated dataset, 34.92% of are applicable bugs for FreeFuzz and DeepRel, while 23.12% of bugs applicable for DocTer. FreeFuzz has the highest hit rate of 4.55%, followed by DeepRel with 3.9% in the PyTorch library. In contrast, in the TensorFlow library, DocTer is the best fuzzer with a hit rate of 7.3%.

impact the types of bugs that can be discovered during the testing process.

**Answer to RQ3:** The three DL fuzzers can detect a total of 22 real-world bugs, with _Runtime Error_ being the most frequently detected bug type, accounting for 9 bugs. The fuzzers are able to detect 22 real-world bugs since the input specification of the buggy APIs is within the scope of the fuzzers input boundaries.

## 4.3 RQ3: Characteristics of Detected Bugs

**Approach:** To address this RQ, We further manually check the detected bugs by each fuzzer and summarized them in Figure 2. **Result:** Figure 2 shows the summary of bugs detected by the studied fuzzers. _RuntimeError_ is the most common root cause among the bugs detected by all three fuzzers, with FreeFuzz and DeepRel detecting 5 and 4 bugs, respectively, while DocTer did not detect any "RuntimeError" bugs. _InconsistentResults_ is the second most common root cause, with both FreeFuzz and DeepRel detecting two bugs, while DocTer did not detect any. DocTer could detect the fewest bugs since it is only equipped with a crash oracle. Overall, the figure clearly illustrates the different bug detection capabilities of the three fuzzers, with FreeFuzz and DeepRel being more versatile due to their ability to detect bugs across multiple root causes, while DocTer focuses solely on crash bugs due to having a crash oracle. The results indicate that the choice of fuzzing tool can significantly impact the types of bugs that can be discovered during the testing process.

**Answer to RQ3:** The three DL fuzzers can detect a total of 22 real-world bugs, with Runtime Error being the most frequently detected bug type, accounting for 9 bugs. The fuzzers are able to detect 22 real-world bugs since the input specification of the buggy APIs is within the scope of the fuzzers input boundaries.

## 4.4 RQ4: Root Causes for Missing Bugs

**Approach:** To address this RQ, we first thoroughly analyzed the implementation and the documentation of DL fuzzers to understand how they perform fuzzing based on two broad aspects, i.e., mutation strategies and oracles. We then summarized the issues that were missed by the fuzzers and created taxonomies of root causes. In terms of mutation strategies, we analyzed the root causes of missing bugs in FreeFuzz and DeepRel together since they share the same mutation strategy.

**Result:** Table 6 shows the summary of the root causes of missing bugs. The table has six columns. The first column indicates the broad root cause category of missing bugs, while the second column shows the corresponding breakdowns for each broad category. The third column, scope, shows the scope of root causes. Within scope means the fuzzers are able to model the root cause, while, out of scope refers to situations where the root cause category cannot be adequately modeled or addressed by the fuzzers. We summarized the root causes int

Figure 2: Distribution of detected bugs by the three fuzzers.

**Figure 2: Distribution of detected bugs by the three fuzzers.**

scope refers to situations where the root cause category cannot be adequately modeled or addressed by the fuzzers. We summarized the root causes into four high-level categories, i.e., _Randomness_ , _API Behaviors Related_ , _Oracle related_ , and _Boundary related_ with the corresponding breakdowns. We categorized the rest, which does not belong to any other category, as _Others_ .

_4.4.1 Randomness._ The bugs in this category arise from the inherent randomness of the employed fuzzers. In fact, the studied fuzzers have the ability to generate inputs that fall into the subcategories listed in Table 6. However, this random behavior can pose a significant challenge in fuzz testing and may even be seen as a potential threat to the effectiveness of DL fuzz testing tools. In the following paragraphs, we explain the subcategories in detail. Please note that due to space limitations, we only elaborate on the top subcategory. **Specific Input Combinations:** Bugs in this category are triggered when specific inputs are fed into the DL APIs. For example, in this bug<sup>5</sup> , the API _tf.raw_ops.ReverseSequence_ there is a mismatch between _batch_dim_ and the rank of the input tensor.

_4.4.2 API Behaviors Related._ Bugs in DL libraries can emerge from both backend implementation and front-end use of DL APIs. Bugs in the backend might be caused by flaws in the implementation of the library’s algorithms, data structures (more specifically, tensors), or calculations (tensor level operations) [22]. These flaws can cause inaccurate results, memory leaks, and crashes. Misuse of the DL APIs might result in issues on the front end, such as erroneous parameter settings, mismatched data formats, or inaccurate input data. These issues might cause erroneous output or unexpected behavior from the DL models [22]. These bugs are difficult to identify, reproduce, and fix due to their intricate nature. There are two subcategories of this category, which are as follows.

**Lack of Modeling Complex API Context:** We find that some of the bugs require certain complex run-time contexts to be reproduced, while none of the DL fuzzers can provide even detailed API input specifications. Figure 3 depicts an example of _Internal Assertion Failure_ in the PyTorch library<sup>6</sup> . In this bug, the DL API _nn.functional.pad_ is vulnerable to boolean values when used under

> 5https://github.com/tensorflow/tensorflow/security/advisories/GHSA-6gmv-pjp9p8w8

> 6https://github.com/pytorch/pytorch/issues/77167

<mark>import torch from torch import nn</mark>

<mark>class MyModule(nn.Module): def forward(self, inputs): return nn.functional.pad( inputs, (0, inputs.size(1) + 1), value=False # works if value=0 ) torch.jit.trace_module(MyModule(), {"forward": torch.zeros(3, 4)})</mark>

**Figure 3: An example of** **_Inernal Assert Failure_ in PyTorch library occurs when** **_nn.functional.pad_ is used inside a class module that has a forward method which is compiled using PyTorch just-in-time compiler.**

the PyTorch just-in-time compiler. The reason for missing this bug by the three fuzzers is that they are not able to generate a test case with a call _nn.functional.pad_ under the context of PyTorch’s just-in-time compiler. These fuzzers do not have fuzzing operators to model just-in-time related code patterns inside a test case.

**Lack of Testing API Use Chains:** This root cause relates to bugs that are caused by multiple APIs being called together. While these fuzzers are designed to generate test cases by creating single usages for a specific API under test, Because of this intrinsic gap, these fuzzers cannot generate API usage chains, thus missing out on detecting bugs.

_4.4.3 Oracle Related._ When testing software, the _Oracle Problem_ refers to the challenge of determining the correct output for a given input [5, 12]. It is especially problematic in the case of fuzzing since fuzzers generate random or semi-random inputs and must assess whether the output produced by the program under test is valid or not. Test oracles are also essential in DL library testing. The accuracy of the library’s output is critical to ensuring that the programs that utilize it function as intended. It might be difficult to verify whether the library’s output is valid or not without dependable test oracles. In this study, we summarized two subcategories that are related to oracles.

**Lack of Checking Logic Bugs:** In DL libraries, a logical bug is a defect in the design or implementation of the backend that leads it to give inaccurate or unexpected results despite the code running without error. Often, these vulnerabilities are difficult to detect since they do not trigger a crash or error message but instead give results that are inconsistent with the desired outcome [31]. Because of the nature gap between this type of bug and the intrinsic design choices of these DL fuzzers, i.e., their inability to infer logic oracles from code, these DL fuzzers miss detecting logic bugs.

**Lack of Checking Memory Leak:** In DL libraries, A memory leak happens when the software fails to release memory that it no longer requires, causing the program to use more and more memory over time [22]. This can ultimately cause the software to run out of memory, crash, or cause other system problems. We

**Table 6: Summary of root causes of missing bugs of the three DL fuzzers.**

| Root Cause Categories | Breakdown                                      | Scope        | DocTer | FreeFuzz & DeepRel | Total |
| --------------------- | ---------------------------------------------- | ------------ | ------ | ------------------ | ----- |
| Randomness            | Specific Input Combinations                    | Within Scope | 16     | 30                 | 46    |
|                       | Others                                         | Within Scope | 16     | 18                 | 34    |
|                       | Zero Dimensional Tensor                        | Within Scope | 7      | 6                  | 13    |
|                       | Empty input Tensor                             | Within Scope | -      | 9                  | 9     |
|                       | Tensor With Specific Data Type                 | Within Scope | 2      | 4                  | 6     |
|                       | Zero Input Argument                            | Within Scope | 2      | 3                  | 5     |
|                       | Multidimensional Tensors                       | Within Scope | 1      | 1                  | 2     |
|                       | Negative Integer                               | Within Scope | 1      | 1                  | 2     |
|                       | Argument With Specific Data Type               | Within Scope | -      | 2                  | 2     |
| API Behaviors Related | Lack of Testing API Use Chains                 | Out of Scope | 17     | 23                 | 40    |
|                       | Lack of Modeling Complex API Context           | Out of Scope | 28     | 7                  | 35    |
|                       | Others                                         | Out of Scope | 14     | 11                 | 25    |
| Oracle Related        | Lack of Capturing Inconsistent Results         | Out of Scope | 29     | 43                 | 72    |
|                       | Lack of Capturing Execution Time               | Out of Scope | 7      | 9                  | 16    |
|                       | Lack of Capturing High Memory Usage            | Out of Scope | 5      | 5                  | 10    |
| Boundary Related      | Lack of Generating Very large Integer          | Out of Scope | 12     | 11                 | 23    |
|                       | Lack of Generating NaN Input                   | Out of Scope | 3      | 3                  | 6     |
|                       | Named Tensors                                  | Within Scope | 2      | 2                  | 4     |
|                       | Non Scalar Input                               | Within Scope | 2      | 1                  | 3     |
|                       | Lack of Generating Contiguous Permuted Tensors | Out of Scope | -      | 3                  | 3     |
|                       | Nested List of Tensors                         | Within Scope | 1      | 1                  | 2     |
|                       | Lack of Modeling Non ASCI Input                | Out of Scope | 2      | -                  | 2     |
|                       | Lack of Feeding Large Tensor                   | Within Scope | -      | 2                  | 2     |
|                       | Invalid Input String                           | Within Scope | 1      | -                  | 1     |
| Others                | -                                              | Out of Scope | -      | 4                  | 4     |

observed several instances of _Memory Leak_ in PyTorch and TensorFlow libraries in our curated benchmark dataset. For example, in this _Memory Leak_ example from the Pytorch library<sup>7</sup> , a memory leak is due to calling _torch.jit.trace_ . The log message in the bug description shows high memory usage as the number of iterations increases. Unfortunately, none of the employed fuzzers in this paper are able to detect _Memory Leak_ due to their oracle weaknesses. As mentioned earlier, DocTer is limited to crash oracles, and it cannot capture memory leaks since it only searches for specific crash bugs in the stack trace of the running generated test cases. Even though FreeFuzz and DeepRel are equipped with more oracles, they are still incapable of detecting high memory usage and memory leaks when the generated test cases are running.

_4.4.4 Boundary Related._ Our curated dataset shows that in DL libraries, the use of boundary input values is one of the primary root causes of bugs. This is consistent with findings from the DocTer study [57] and previous research such as [13, 19], which suggest that off-by-one errors are the root cause of this issue. A recent empirical study on DL security vulnerabilities [22] highlights that missing validation checks in the backend implementation of DL libraries are the main cause of security vulnerabilities. Typically, these validation checks are intended to prevent weaknesses that arise from edge cases or boundary inputs that are intentionally or unintentionally provided to high-level DL APIs. As shown in Table 6, we find three major root causes under this category, which are as follows.

**Lack of Generating Very Large Integer:** Figure 4 shows an example of _Crash_ bugs in the TensorFlow library when calling

> 7https://github.com/pytorch/pytorch/issues/58109

<mark>import tensorflow as tf tf.math.segment_max(data=np.ones((1,10,1)), segment_ids=[1676240524292489355])</mark>

**Figure 4: An example of** **_Crash_ in TensorFlow due to large segment id’s in** **_tf.math.segment_max_ as input parameters.**

_tf.math.segment_max_ with large segment ids. In this issue, the backend implementation of _tf.math.segment_max_ fails to do a validation check on large integer values coming to backend [22]. In the backend, the large values cause an _Integer Overflow_ . The three fuzzers examined are not able to detect bugs that are due to feeding large integer values to DL APIs. Specifically, DocTer does not support large integer values as its input boundary generation rules only focus on five generic boundary values, including _None_ , _zero_ , _zero dimension_ , _empty list_ , and _empty string_ . FreeFuzz and DeepRel are also incapable of generating very large integer values and only support the following values for their mutate integer rule: {−1024 _,_ −16 _,_ −1 _,_ 0 _,_ 1 _,_ 16 _,_ 1024}. The largest generated value in FreeFuzz and DeepRel is 1024 which is not big enough based on the large integer values we observed in our curated dataset.

**Lack of Generating NaN Input:** Figure 5 shows an example of a bug in the PyTorch library<sup>8</sup> due to feeding _NaN Input_ to _torch.unique_ , which results in inconsistent results as the nondeterministic output on GPU. We find that neither FreeFuzz nor DeepRel support _NaN_ as boundary values. DocTer supports _None_ as a boundary value while does not support _NaN_ . There are inherent differences between _NaN_

> 8https://github.com/pytorch/pytorch/issues/76571

| import torch                               |
| ------------------------------------------ |
| def unique(x):                             |
| return torch.unique(x, sorted=False,       |
| return_inverse=False, return_counts=True)  |
| s = torch.tensor(0.).cuda()                |
| x = torch.tensor(float('nan')).cuda()      |
| print(unique(s))                           |
| print(unique(x)) # <- these two calls have |
| different outputs                          |
| print(unique(x)) # <-                      |

### **Figure 5: A bug in PyTorch caused by feeding** **_NaN_ input which results in non-deterministic behavior on GPU.**

and _None_ in Python. The reason is that in numerical operations, _NaN_ can be considered a numerical value, while _None_ is a _Type_ .

**Lack of Generating Non-ASCII Input:** Some of the bugs are triggered by feeding _Non-ASCII Input_ . Unfortunately, none of the three DL fuzzers are able to generate Non-ASCII characters for test case generation. Even though the frequency of such bugs in our curated dataset is low, nonascii values can be considered a threat to DL libraries.

**Answer to RQ4:** There exist four main categories of root causes for missing bugs by the studied fuzzers. _Randomness_ highlights the random nature of fuzzers, leading them to overlook a large number of bugs. _API Behaviors Related_ points to the lack of context information modeling in the generated test cases. _Oracle Related_ reveals the limitations of the studied fuzzers in detecting non-crash bugs. Lastly, the _Boundary Related_ category addresses the root cause of missing bugs arising from the lack of modeling edge cases.

## 5 RECOMMENDATIONS

Our study reveals several interesting findings that can serve as practical guidelines for both industry and academic communities to improve the development of DL fuzzers.

**Wrap test cases with API context mined from open source:** For the purpose of improving the fuzzers’ detection performance, we recommend future work toward improving these DL fuzzers take into account the context of the API in test case generation. There are many existing studies that mine API usage scenarios to extract useful context information for specific tasks, e.g., API misuse detection [43] and API knowledge graph construction [29]. It is feasible to mine API context information from code examples on Stack Overflow or Github.

**Wrap test cases with API call chain:** We recommend that further improvements to the studied fuzzers leverage API call chains to improve detection performance because certain bugs are only detectable when several APIs are invoked simultaneously. For example, one can employ API usage sequence/pattern mining techniques to extract DL API usage patterns and reuse them for modeling API call chains during test case generation [52, 56, 59].

**Expanding the input space with adding critical boundary values:** The studied DL fuzzers are not able to generate some boundary

**Figure 6: overview of corner case generator**

values that are critical to finding edge cases in the backend implementation of DL libraries. To be able to find the edge cases, the studied fuzzers need to define new mutation operators. For example, the fuzzer can iterate over all input parameters and detect if the current input is an integer or not. If the input is an integer, the fuzzer can replace the existing values with a _Large Integer Number_.

**Expanding oracles with adding memory leak checks:** As reported in [22], _Memory Leak_ is a significant threat to DL libraries. In this study, we also find that _Memory Leak_ is also a prevalent bug in our curated dataset, as shown in Figure 1. While the studied three DL fuzzers are incapable of detecting _Memory Leak_ since their oracles are designed to identify crash and logical bugs only. One possible solution is to utilize memory profilers or memory checkers [7, 37, 38] in combination with the generated test cases. Specifically, after generating and executing a test case, a memory checker can be executed simultaneously to detect high memory usage. Once significant memory usage is detected, the profiler can signal the fuzzer to terminate the test case and consider it a potential bug. Although the operating system itself can indicate the termination of a test case due to memory bugs, external memory checkers are required since not all _Memory Leak_ bugs can cause the test cases to halt during their execution.

## 6 IMPROVING DL FUZZERS WITH A SIMPLE CORNER CASE GENERATOR

In Section 5, we recommend a set of guidelines to improve the fuzzers. As a proof of concept, in this section, we propose a corner case generator as an extension to the existing fuzzers, which efficiently encompasses multiple boundary values and DL-specific data types. This lightweight generator has the capability to produce test cases to identify bugs that might go unnoticed by the examined three DL fuzzers. The corner case is aimed at producing critical inputs that often elude conventional testing techniques. The proposed corner case generator, depicted in Figure 6, comprises two major phases.

**Sample Corner Case Extraction**: using the collected DL bugs in Section 2.3, we started to extract real-world malicious values for each specific corner case. For instance, when handling the scenario of _Generating Very Large Integer Value_, we collect values such as _[8968073515812833920, -1250999896764, 2\**31-1, 100000000, -1e+38, 1676240524292489355, 36028797018963968]_. Additionally, for _NonASCII Characters_, we instruct the corner case generator to mutate preemptive data type values using _0x110000_.

**Corner Case Value Injection**: In this phase, the corner case generator applies mutations to the values whenever they encounter an input argument with data types such as integer, float, or string values. The generators use these data types as the basis for identifying specific areas where mutations can be introduced, thereby exploring a broader range of inputs for potential corner cases. Mutation involves making alterations to data types and values using predefined rules in these fuzzers. For example, it includes transforming a small integer into a significantly larger integer value.

**Table 7: Newly detected bugs by of DL fuzzers integrated with our corner case generator**

| Extended Fuzzers | Type of corner inputs | # of bugs (# unique) |
| ---------------- | --------------------- | -------------------- |
| FreeFuzz/DeepRel | Very Large Integer    | 12 (3)               |
|                  | Non ASCII Characters  | 0                    |
| DocTer           | Very Large Integer    | 12 (3)               |
|                  | Non ASCII Characters  | 2                    |

Table 7 presents the results of newly detected bugs by the three DL fuzzers integrated with our corner case generator. The table outlines the type of corner inputs and provides the corresponding count of detected bugs. When integrating our corner case generator as an extension of the FreeFuzz and DeepRel tools, they can identify 12 bugs triggered by feeding _Very Large Integers_ values for each tool. Three bugs can only be detected by FreeFuzz and DeepRel, but not by DocTer, and vice versa. Regarding _NoN-ASCII Characters_, DocTer could detect two bugs while FreeFuzz and DeepRel could not detect them. Notably, among all the detected bugs, there were nine common bugs that were identified by all three fuzzers, which highlights the corner case generator’s effectiveness in detecting common bugs despite variations in the inherent nature of the fuzzers’ implementations.

## 7 RELATED WORK

In recent years, benchmarking studies in software engineering have attracted significant attention to assessing the efficiency and shortcoming of various software engineering methodologies, tools, or procedures in domains including but not limited to static bug detection [9, 20, 45, 50, 51, 61], reviewer recommendation system [17], API recommendation [40, 56], and automatic test case generation [53]. Also, there have been multiple studies on Benchmarking fuzz testing tools on general software [6, 23, 34, 36]. The reason behind multiple studies benchmarking fuzz testing tools is twofold. First, the evaluation of fuzzers is challenging since there is no solid metric to compare fuzzers. Crash oracles are the most straightforward technique, though they suffer from deduplication problem [24, 26]. Second, the lack of a benchmark dataset results in an unreliable comparison of fuzzers, which may introduce bias in the results. Magma [23] is one of the first steps towards benchmarking fuzzers for general software to tackle the aforementioned issues. It created a benchmark dataset that contains real bugs collected from general software to enable uniform fuzzer evaluation and comparison. Magma allows for the realistic evaluation of fuzzers against a broad set of targets and enables the collection of bug-centric performance metrics independent of the fuzzer. Metzman et al. [34] introduced FuzzBench as a free, open-source platform for fuzzer evaluation. Natella et al. [36] proposed a benchmark for stateful fuzzing of network protocols called ProFuzzBench. The benchmark consists of open-source programs that implement major network protocols, and tools for automating fuzzing experiments.

Unlike the previous line of research in which benchmarking fuzzers on general software has received significant attention, DL fuzzers [11, 55, 57] are a very new area of research, hence there have not been a lot of benchmarking studies on them yet. Furthermore, benchmarking studies necessitate a large and carefully curated dataset of bugs for evaluation [23], which is difficult to obtain for DL fuzzers. In this study, we take the first step toward benchmarking DL fuzzers. To accomplish this, we use a curated dataset of real-world bugs, which includes more bugs than previous studies, as we collected 627 bugs while existing studies have used 268 known bugs [6]. We run three recently introduced DL fuzzers, including DocTer [57], FreeFuzz [55], and DeepRel [11] on TensorFlow and PyTorch libraries with more than 4.3 million lines of code. The studied fuzzers could generate 161,417 test cases on the TensorFlow and PyTorch libraries. Based on the obtained results, our study performs an in-depth root-cause analysis of why the studied fuzzers miss real-world bugs. We then categorized the root causes into high-level and fine-grained root causes, which we believe are significant in improving the studied fuzzers. Based on the root cause analysis, our study provides a set of solid recommendations to improve the fuzzers in terms of detection effectiveness.

## 8 THREATS TO VALIDITY

**Internal Validity:** In this section of the paper, we elaborate on the possible threats to the validity of our findings by benchmarking DL fuzzers. In order to avoid internal validity regarding running the studied fuzzers, we followed the original papers of the studied fuzzers to set up and run the fuzzers on the PyTorch and TensorFlow libraries. Regarding our corner case generator, the rationale behind choosing to implement this extension is that it is the easiest and most straightforward extension of the existing fuzzers. We take this extension as an example, and in future directions of this paper, we plan to implement more extensions for the fuzzers to improve their effectiveness at bug detection.

**External validity:** Regarding our data collection and classification, three authors manually checked the collected data in two rounds and resolved the possible disagreements. To guard against external validity, we run the fuzzers on two widely used DL libraries with 4.3 million lines of code. We also collect a significant number of real-world bugs (627 bugs) from public and open source domains such as the GitHub repository of the studied DL libraries as well as the CVE website and TensorFlow security advisories.

## 9 CONCLUSION

In this work, we conduct the first empirical study to evaluate state-of-the-art DL fuzzers, i.e., DocTer, FreeFuzz, and DeepRel. Specifically, we first collected a curated dataset of real-world DL bugs, we then select three state- DL fuzzers (DocTer, FreeFuzz, and DeepRel) that were tested on TensorFlow and PyTorch libraries, which have more than 4.3M lines of code and generated 161,417 test cases. We conducted an in-depth root-cause analysis of why the studied fuzzers miss real-world bugs based on the obtained results. We then categorized the root causes into high-level and fine-grained root causes that are significant in improving the studied fuzzers. Based on the root cause analysis, we provided solid recommendations to improve the fuzzers’ detection effectiveness. As a proof of concept, we also proposed a corner case generator as an extension of the three fuzzers which help them detected 17 more bugs that were overlooked by the original fuzzers.

## REFERENCES

[1] Martín Abadi, Paul Barham, Jianmin Chen, Zhifeng Chen, Andy Davis, Jeffrey Dean, Matthieu Devin, Sanjay Ghemawat, Geoffrey Irving, Michael Isard, et al. 2016. Tensorflow: a system for large-scale machine learning.. In _Osdi_ , Vol. 16. Savannah, GA, USA, 265–283.

[2] Görkem Algan and Ilkay Ulusoy. 2021. Image classification with deep learning in the presence of noisy labels: A survey. _Knowledge-Based Systems_ 215 (2021), 106771.

[3] Ram G Athreya, Srividya K Bansal, Axel-Cyrille Ngonga Ngomo, and Ricardo Usbeck. 2021. Template-based question answering using recursive neural networks. In _2021 IEEE 15th International Conference on Semantic Computing (ICSC)_ . IEEE, 195–198.

[4] Jinsheng Ba, Gregory J Duck, and Abhik Roychoudhury. 2022. Efficient Greybox Fuzzing to Detect Memory Errors. In _37th IEEE/ACM International Conference on Automated Software Engineering_ . 1–12.

[5] Earl T Barr, Mark Harman, Phil McMinn, Muzammil Shahbaz, and Shin Yoo. 2014. The oracle problem in software testing: A survey. _IEEE transactions on software engineering_ 41, 5 (2014), 507–525.

[6] Marcel Böhme, László Szekeres, and Jonathan Metzman. 2022. On the reliability of coverage-based fuzzer benchmarking. In _Proceedings of the 44th International Conference on Software Engineering_ . 1621–1633.

[7] Michael D Bond, Nicholas Nethercote, Stephen W Kent, Samuel Z Guyer, and Kathryn S McKinley. 2007. Tracking bad apples: reporting the origin of null and undefined value errors. In _Proceedings of the 22nd annual ACM SIGPLAN conference on Object-oriented programming systems, languages and applications_ . 405–422.

[8] Sicong Cao, Xiaobing Sun, Lili Bo, Rongxin Wu, Bin Li, and Chuanqi Tao. 2022. MVD: Memory-Related Vulnerability Detection Based on Flow-Sensitive Graph Neural Networks. _arXiv preprint arXiv:2203.02660_ (2022).

[9] George Chatzieleftheriou and Panagiotis Katsaros. 2011. Test-driving static analysis tools in search of C code vulnerabilities. In _2011 IEEE 35th annual computer software and applications conference workshops_ . IEEE, 96–103.

[10] Brian Chess and Jacob West. 2007. _Secure programming with static analysis_ . Pearson Education.

[11] Yinlin Deng, Chenyuan Yang, Anjiang Wei, and Lingming Zhang. 2022. Fuzzing deep-learning libraries via automated relational API inference. In _Proceedings of the 30th ACM Joint European Software Engineering Conference and Symposium on the Foundations of Software Engineering_ . 44–56.

[12] Wensheng Dou, Ziyu Cui, Qianwang Dai, Jiansen Song, Dong Wang, Yu Gao, Wei Wang, Jun Wei, Lei Chen, Hanmo Wang, et al. 2023. Detecting isolation bugs via transaction oracle construction. In _Proceedings of International Conference on Software Engineering (ICSE)_ .

[13] Saikat Dutta, Owolabi Legunsen, Zixin Huang, and Sasa Misailovic. 2018. Testing probabilistic programming systems. In _Proceedings of the 2018 26th ACM Joint Meeting on European Software Engineering Conference and Symposium on the Foundations of Software Engineering_ . 574–586.

[14] Fatih Ertam and Galip Aydın. 2017. Data classification with deep learning using Tensorflow. In _2017 international conference on computer science and engineering (UBMK)_ . IEEE, 755–758.

[15] Facebook. 2019. _American Fuzzy Lop_ . https://github.com/google/AFL/releases

[16] Jingzhou Fu, Jie Liang, Zhiyong Wu, Mingzhe Wang, and Yu Jiang. 2022. Griffin: Grammar-Free DBMS Fuzzing. In _37th IEEE/ACM International Conference on Automated Software Engineering_ . 1–12.

[17] Ian X Gauthier, Maxime Lamothe, Gunter Mussbacher, and Shane McIntosh. 2021. Is Historical Data an Appropriate Benchmark for Reviewer Recommendation Systems?: A Case Study of the Gerrit Community. In _2021 36th IEEE/ACM International Conference on Automated Software Engineering (ASE)_ . IEEE, 30–41.

[18] Samuel Groß. 2019. _coverage-guided fuzzer for dynamic language interpreters based on a custom intermediate language_ . https://github.com/googleprojectzero/fuzzilli

[19] Qianyu Guo, Xiaofei Xie, Yi Li, Xiaoyu Zhang, Yang Liu, Xiaohong Li, and Chao Shen. 2020. Audee: Automated testing for deep learning frameworks. In _Proceedings of the 35th IEEE/ACM International Conference on Automated Software Engineering_ . 486–498.

[20] Andrew Habib and Michael Pradel. 2018. How many of all bugs do we find? a study of static bug detectors. In _2018 33rd IEEE/ACM International Conference on Automated Software Engineering (ASE)_ . IEEE, 317–328.

[21] Xue Han and Tingting Yu. 2016. An empirical study on performance bugs for highly configurable software systems. In _Proceedings of the 10th ACM/IEEE International Symposium on Empirical Software Engineering and Measurement_ . 1–10.

[22] Nima Shiri Harzevili, Jiho Shin, Junjie Wang, and Song Wang. 2022. Characterizing and Understanding Software Security Vulnerabilities in Machine Learning Libraries. _arXiv preprint arXiv:2203.06502_ (2022).

[23] Ahmad Hazimeh, Adrian Herrera, and Mathias Payer. 2020. Magma: A groundtruth fuzzing benchmark. _Proceedings of the ACM on Measurement and Analysis of Computing Systems_ 4, 3 (2020), 1–29.

[24] Zhiyuan Jiang, Xiyue Jiang, Ahmad Hazimeh, Chaojing Tang, Chao Zhang, and Mathias Payer. 2021. Igor: Crash Deduplication Through Root-Cause Clustering. In _Proceedings of the 2021 ACM SIGSAC Conference on Computer and Communications Security_ . 3318–3336.

[25] Ashwin Kallingal Joshy and Wei Le. 2022. FuzzerAid: Grouping Fuzzed Crashes Based On Fault Signatures. In _Proceedings of the 37th IEEE/ACM International Conference on Automated Software Engineering_ . 1–12.

[26] George Klees, Andrew Ruef, Benji Cooper, Shiyi Wei, and Michael Hicks. 2018. Evaluating fuzz testing. In _Proceedings of the 2018 ACM SIGSAC conference on computer and communications security_ . 2123–2138.

[27] Ruturaj Kulkarni, Shruti Dhavalikar, and Sonal Bangar. 2018. Traffic light detection and recognition for self driving cars using deep learning. In _2018 Fourth International Conference on Computing Communication Control and Automation (ICCUBEA)_ . IEEE, 1–4.

[28] Haeun Lee, Soomin Kim, and Sang Kil Cha. 2022. Fuzzle: Making a Puzzle for Fuzzers. In _37th IEEE/ACM International Conference on Automated Software Engineering_ . 1–12.

[29] Hongwei Li, Sirui Li, Jiamou Sun, Zhenchang Xing, Xin Peng, Mingwei Liu, and Xuejiao Zhao. 2018. Improving api caveats accessibility by mining api caveats knowledge graph. In _2018 IEEE International Conference on Software Maintenance and Evolution (ICSME)_ . IEEE, 183–193.

[30] Yi Li, Shaohua Wang, and Tien N Nguyen. 2022. Dear: A novel deep learningbased approach for automated program repair. In _Proceedings of the 44th International Conference on Software Engineering_ . 511–523.

[31] Yu Liang, Song Liu, and Hong Hu. 2022. Detecting Logical Bugs of {DBMS} with Coverage-based Guidance. In _31st USENIX Security Symposium (USENIX Security 22)_ . 4309–4326.

[32] Yunqiu Lv, Bowen Liu, Jing Zhang, Yuchao Dai, Aixuan Li, and Tong Zhang. 2022. Semi-supervised Active Salient Object Detection. _Pattern Recognition_ 123 (2022), 108364.

[33] Farzaneh Mahdisoltani, Guillaume Berger, Waseem Gharbieh, David Fleet, and Roland Memisevic. 2018. Fine-grained video classification and captioning. _arXiv preprint arXiv:1804.09235_ 5, 6 (2018).

- [34] Jonathan Metzman, László Szekeres, Laurent Simon, Read Sprabery, and Abhishek Arya. 2021. Fuzzbench: an open fuzzer benchmarking platform and service. In _Proceedings of the 29th ACM joint meeting on European software engineering conference and symposium on the foundations of software engineering_ . 1393–1403.

- [35] Shervin Minaee and Zhu Liu. 2017. Automatic question-answering using a deep similarity neural network. In _2017 IEEE Global Conference on Signal and Information Processing (GlobalSIP)_ . IEEE, 923–927.

- [36] Roberto Natella and Van-Thuan Pham. 2021. Profuzzbench: A benchmark for stateful protocol fuzzing. In _Proceedings of the 30th ACM SIGSOFT international symposium on software testing and analysis_ . 662–665.

- [37] Nicholas Nethercote. 2004. _Dynamic binary analysis and instrumentation_ . Technical Report. University of Cambridge, Computer Laboratory.

- [38] Nicholas Nethercote and Julian Seward. 2007. Valgrind: a framework for heavyweight dynamic binary instrumentation. _ACM Sigplan notices_ 42, 6 (2007), 89–100.

- [39] Adam Paszke, Sam Gross, Soumith Chintala, Gregory Chanan, Edward Yang, Zachary DeVito, Zeming Lin, Alban Desmaison, Luca Antiga, and Adam Lerer. 2017. Automatic differentiation in PyTorch. (2017).

- [40] Yun Peng, Shuqing Li, Wenwei Gu, Yichen Li, Wenxuan Wang, Cuiyun Gao, and Michael R Lyu. 2022. Revisiting, benchmarking and exploring API recommendation: How far are we? _IEEE Transactions on Software Engineering_ 49, 4 (2022), 1876–1897.

- [41] Hung Viet Pham, Thibaud Lutellier, Weizhen Qi, and Lin Tan. 2019. CRADLE: cross-backend validation to detect and localize bugs in deep learning libraries. In _2019 IEEE/ACM 41st International Conference on Software Engineering (ICSE)_ . IEEE, 1027–1038.

- [42] Sebastian Ramos, Stefan Gehrig, Peter Pinggera, Uwe Franke, and Carsten Rother. 2017. Detecting unexpected obstacles for self-driving cars: Fusing deep learning and geometric modeling. In _2017 IEEE Intelligent Vehicles Symposium (IV)_ . IEEE, 1025–1032.

- [43] Xiaoxue Ren, Xinyuan Ye, Zhenchang Xing, Xin Xia, Xiwei Xu, Liming Zhu, and Jianling Sun. 2020. API-misuse detection driven by fine-grained API-constraint knowledge graph. In _Proceedings of the 35th IEEE/ACM International Conference on Automated Software Engineering_ . 461–472.

- [44] Pradeep Kumar Roy. 2021. Deep Neural Network to Predict Answer Votes on Community Question Answering Sites. _Neural Processing Letters_ 53, 2 (2021), 1633–1646.

- [45] Nick Rutar, Christian B Almazan, and Jeffrey S Foster. 2004. A comparison of bug finding tools for java. In _15th International symposium on software reliability engineering_ . IEEE, 245–256.

- [46] K. Serebryany. 2015. _libFuzzer a library for coverage-guided fuzz testing_ . https://llvm.org/docs/LibFuzzer.html

- [47] Ramesh Simhambhatla, Kevin Okiah, Shravan Kuchkula, and Robert Slater. 2019. Self-driving cars: Evaluation of deep learning techniques for object detection in different driving conditions. _SMU Data Science Review_ 2, 1 (2019), 23.

- [48] Ari Takanen, Jared D Demott, Charles Miller, and Atte Kettunen. 2018. _Fuzzing for software security testing and quality assurance_ . Artech House.

- [49] Lin Tan, Chen Liu, Zhenmin Li, Xuanhui Wang, Yuanyuan Zhou, and Chengxiang Zhai. 2014. Bug characteristics in open source software. _Empirical software engineering_ 19 (2014), 1665–1705.

- [50] David A Tomassi. 2018. Bugs in the wild: examining the effectiveness of static analyzers at finding real-world bugs. In _Proceedings of the 2018 26th ACM Joint Meeting on European Software Engineering Conference and Symposium on the Foundations of Software Engineering_ . 980–982.

- [51] David A Tomassi and Cindy Rubio-González. 2021. On the Real-World Effectiveness of Static Bug Detectors at Finding Null Pointer Exceptions. In _2021 36th IEEE/ACM International Conference on Automated Software Engineering (ASE)_ . IEEE, 292–303.

- [52] Jue Wang, Yingnong Dang, Hongyu Zhang, Kai Chen, Tao Xie, and Dongmei Zhang. 2013. Mining succinct and high-coverage API usage patterns from source code. In _2013 10th Working Conference on Mining Software Repositories (MSR)_ . IEEE, 319–328.

- [53] Song Wang, Nishtha Shrestha, Abarna Kucheri Subburaman, Junjie Wang, Moshi Wei, and Nachiappan Nagappan. 2021. Automatic unit test generation for machine learning libraries: How far are we?. In _2021 IEEE/ACM 43rd International Conference on Software Engineering (ICSE)_ . IEEE, 1548–1560.

- [54] Zan Wang, Ming Yan, Junjie Chen, Shuang Liu, and Dongdi Zhang. 2020. Deep Learning Library Testing via Effective Model Generation. In _Proceedings of the 28th ACM Joint Meeting on European Software Engineering Conference and Symposium on the Foundations of Software Engineering_ (Virtual Event, USA) _(ESEC/FSE 2020)_ . Association for Computing Machinery, New York, NY, USA, 788–799. https://doi.org/10.1145/3368089.3409761

- [55] Anjiang Wei, Yinlin Deng, Chenyuan Yang, and Lingming Zhang. 2022. Free lunch for testing: Fuzzing deep-learning libraries from open source. _arXiv preprint arXiv:2201.06589_ (2022).

- [56] Moshi Wei, Yuchao Huang, Junjie Wang, Jiho Shin, Nima Shiri Harzevili, and Song Wang. 2022. API recommendation for machine learning libraries: how far are we?. In _Proceedings of the 30th ACM Joint European Software Engineering Conference and Symposium on the Foundations of Software Engineering_ . 370–381.

- [57] Danning Xie, Yitong Li, Mijung Kim, Hung Viet Pham, Lin Tan, Xiangyu Zhang, and Michael W Godfrey. 2022. DocTer: documentation-guided fuzzing for testing deep learning API functions. In _Proceedings of the 31st ACM SIGSOFT International Symposium on Software Testing and Analysis_ . 176–188.

- [58] Yuanping Yu, Xiangkun Jia, Yuwei Liu, Yanhao Wang, Qian Sang, Chao Zhang, and Purui Su. 2022. HTFuzz: Heap Operation Sequence Sensitive Fuzzing. In _Proceedings of the 37th IEEE/ACM International Conference on Automated Software Engineering_ . 1–13.

- [59] Hao Zhong, Tao Xie, Lu Zhang, Jian Pei, and Hong Mei. 2009. MAPO: Mining and recommending API usage patterns. In _ECOOP 2009–Object-Oriented Programming: 23rd European Conference, Genoa, Italy, July 6-10, 2009. Proceedings 23_ . Springer, 318–343.

- [60] Yaqin Zhou and Asankhaya Sharma. 2017. Automated identification of security issues from commit messages and bug reports. In _Proceedings of the 2017 11th joint meeting on foundations of software engineering_ . 914–919.

- [61] Misha Zitser, Richard Lippmann, and Tim Leek. 2004. Testing static analysis tools using exploitable buffer overflows from open source code. In _Proceedings of the 12th ACM SIGSOFT twelfth international symposium on Foundations of software engineering_ . 97–106.

Received 20 February 2007; revised 12 March 2009; accepted 5 June 2009
