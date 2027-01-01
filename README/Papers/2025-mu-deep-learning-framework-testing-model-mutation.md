# Deep Learning Framework Testing via Model Mutation: How Far Are We?

> **Paper metadata**
>
> - **Authors:** Yanzhou Mu, Rong Wang, Juan Zhai, Chunrong Fang, Xiang Chen, Zhiyuan Peng, Peiran Yang, Ruixiang Qian, Shaoyu Yang, Zhenyu Chen
> - **Published:** 2025-06-21
> - **Venue:** arXiv (no publication venue in its registry records)
> - **Identifier:** `arXiv:2506.17638v2`
> - **Source URL:** https://arxiv.org/abs/2506.17638v2
> - **Edition:** arxiv:2506.17638v2
> - **Ingest source:** `README/Papers/pdfs/2025-mu-deep-learning-framework-testing-model-mutation.pdf`
> - **PDF SHA-256:** `a9b25bc2746e6bbe7951dfea0be4d9e317e5aafc40aa6b7278e0fea7d43df4dc`
> - **HTML SHA-256:** `38b27aee7c3eda14c4834172af0a61d7cdaf7b6034195e22ab62479362eec314`
> - **Evidence Digest:** `1040a1dba8340d54dca19cd9494c991e4fe41e1cbdaef6779e13a0b03182f90a`
> - **Ingested:** 2027-01-01
> - **Transcription method:** arxiv-html-to-md.py (exact-version HTML5 AST, gated by check-cleanup.py --mode pdf-html --html-source)

## Related repository material

- **Papers:** [DocTer: Documentation Guided Fuzzing for Testing Deep Learning API Functions](./2021-xie-docter-documentation-guided-fuzzing-testing-deep.md) — cited in references (arXiv:2109.01002)

- **Plan & brief:** [Plan 002 — Verification pipeline](../Plans/002-verification-pipeline-and-ergonomics-plan.md) · [Research brief](../Guides/.briefs/inference-verification-methodology-find-papers-brief.md) — this search collected the paper for its kernel, scheduler or measurement verification method.

---

DOI: XXXXXXX.XXXXXXXCCS: Software and its engineeringCCS: Software and its engineering Software testing and debugging

## Abstract.

Deep Learning (DL) frameworks are a fundamental component of DL development. Therefore, the detection of DL framework defects is important and challenging. As one of the most widely adopted DL testing techniques, model mutation has recently gained significant attention. In this study, we revisit the defect detection ability of existing mutation-based testing methods and investigate the factors that influence their effectiveness. To begin with, we reviewed existing methods and observed that many of them mutate DL models (e.g., changing their parameters) without any customization, ignoring the unique challenges in framework testing. Another issue with these methods is their limited effectiveness, characterized by a high rate of false positives caused by illegal mutations arising from the use of generic, non-customized mutation operators. Moreover, we tracked the defects identified by these methods and discovered that most of them were ignored by developers. Motivated by these observations, we investigate the effectiveness of existing mutation-based testing methods in detecting important defects that have been authenticated by framework developers. We begin by collecting defect reports from three popular frameworks and classifying them based on framework developers’ ratings to build a comprehensive dataset. We then perform an in-depth analysis to uncover valuable insights. Based on our findings, we propose optimization strategies to address the shortcomings of existing approaches. Following these optimizations, we identified seven new defects, four of which were confirmed by developers as high-priority issues, with three resolved. In summary, we identified 39 unique defects across just 23 models, of which 31 were confirmed by developers, and eight have been fixed.

###### Keywords:

Deep Learning Framework, Software Testing, Differential Testing

## 1. Introduction

Deep learning (DL) software systems gradually undertake indispensable tasks in many life-critical fields, such as medical diagnosis (Obermeyer and Emanuel, 2016), autonomous driving (Chen et al., 2015), speech recognition (Ian et al., 2017; LeCun et al., 2015), and software engineering (Chen et al., 2019a; Chen et al., 2019b; Li et al., 2019; Zhang et al., 2019). The quality issues of DL software systems can cause huge economic losses and threaten people’s life safety (teslanews, 2023). The development, deployment, and execution of DL models deeply rely on DL frameworks, and the defects of the DL framework will incur quality risks in DL models and lead to undesired consequences. Therefore, the quality assurance of DL frameworks has become a hot research topic in recent years (Zou et al., 2023; Wang et al., 2022; Guo et al., 2020; Pham et al., 2019; Luo et al., 2021; Li et al., 2022; Park et al., 2023; Han et al., 2020; Yan et al., 2021; Xie et al., 2021; Deng et al., 2022; Yang et al., 2023; Wei et al., 2022; Chen et al., 2022; Zhang et al., 2020a; Makkouk et al., 2022a; Tambon et al., 2021).

Some researchers  (Pham et al., 2019; Wang et al., 2020; Guo et al., 2020; Li et al., 2023) adopt various mutation operators, such as modifying the model structure and editing layer parameters, on the DL models to generate model mutants and leverage the mutants as the test inputs for validating DL frameworks. To unveil potential defects, researchers analyze whether the generated mutants have inconsistent outputs, crashes, and NAN symptoms across different DL frameworks and report defects. In our study, such methods are called mutation-based testing methods. Despite being effective in many cases, we found that **most of these methods use naive mutation operators**. The test input of frameworks is DL models and their mutants. Promoting the diversity of test input to cover richer framework interfaces and more complex invocations of interfaces is critical for improving testing effectiveness. However, most existing methods ignore this characteristic during model mutation. Another downside is the **high false positives caused by illegal mutants.** Existing methods lack sufficient constraints during mutation, resulting in many generated mutants crashing or the outputs exceeding the effective accuracy range, which is not caused by framework defects. Illegal mutants are generated models that crash or produce outputs beyond the effective accuracy range for the lack of insufficient constraints during mutation, which is not caused by framework defects. These are false positives and are rare in real-world scenarios, specifically in the deployment environments of DL models for industrial applications (e.g., face recognition), leading to huge manual inspection costs and limiting test efficiency. Last but not least, **the defects detected by existing methods are often ignored by developers or rated as trivial.** The developers find the defects reported by existing methods are far from the real user practice and consider the defects “low priority”. Fig. 1 shows an example of a PyTorch developer’s response to a defect submitted by existing methods. It indicated that the developers are more concerned about real-world defects.

Figure 1. An example of developer response on defect report

Motivated by these observations, this paper aims to optimize existing mutation-based testing methods and further promote the quality of DL frameworks. We achieve this by investigating the following three research questions:

$\bullet$ **RQ1: What types of defects are developers concerned about?** Since developers prioritize important defects, this RQ aims to identify the types of framework defects that developers consider important.

To answer RQ1, we collect the issue reports from MindSpore, PyTorch, and TensorFlow up to the end of 2023, select 3,000 defect reports of “High Priority” based on the marked tags of developers, and note them as HP defects. Then, six volunteers label them and ultimately determine seven major types and 21 sub-types, achieving three key findings: (1) the defects of managing resources like GPU, and memory are the most common sub-type of HP defects; (2) compared to accuracy defects, which can be caused by randomness in training, developers are more concerned about performance defects, such as abnormal loss and evaluation metrics in model training and inference; (3) crash defects are the most common type of HP defects, especially those about complex invocations of framework interfaces.

$\bullet$ **RQ2: How effective are the existing mutation-based testing methods in detecting defects?** This RQ aims to evaluate defect detection ability, especially the HP defects of existing mutation-based testing methods, based on the classification results of RQ1. We apply these methods on a more comprehensive benchmark with more DL models from various industry applications (e.g., object detection models in autonomous driving systems).

To answer RQ2, we apply existing mutation-based testing methods on three widely-used DL frameworks, i.e., TensorFlow, ONNX, and PyTorch. Then, we analyze the newly detected defects and the previously reported defects in their studies, especially analyzing the count and type of HP defects that existing methods can detect. Finally, we obtain three key findings: (1) existing methods rarely report inconsistency defects during execution while reporting many duplicate crash defects and NAN defects; (2) existing methods can detect HP defects in five major types and eight sub-types, mainly including framework interface implementation defects and NAN defects; (3) among missing sub-types of HP defects, the detection ability of existing methods for performance defects related to model training is the weakest.

$\bullet$ **RQ3: What factors affect the generated mutants of existing mutation-based testing methods?** This RQ aims to investigate the specific effects of the factors that affect the generated mutants since the mutants are the key to detecting defects. Furthermore, analyzing their impact factors can help to understand the causes of the shortcomings of existing methods.

To answer RQ3, we identify three factors: mutation type, mutation order, and mutation position. Then we conduct the following experiments to investigate their specific effects on model mutation: (1) compare the output inconsistency of the mutants generated by different types of mutation operators; (2) compare the output inconsistency of mutants generated by low-order and high-order mutation; (3) compare the output inconsistency of mutants generated by mutating middle layers from different parts of models. We make four key observations for this RQ: (1) the structure-mutation operators outperform others in model mutation; (2) the input-mutation operators can detect defects related to efficiency and resource allocation; (3) Low-order mutation outperforms high-order mutation and considering higher mutation orders tend to introduce more false positives; (4) mutating the layers of the backbone of models outperforms mutating in the task head of models.

Based on the above analysis, we conclude three aspects of optimization suggestions: (1) design new mutation operators that are similar to the real practice of developers; (2) enhance the mutation constraints to avoid generating invalid models; (3) cover more defect types, such as performance defects and resource scheduling defects exposed in model training. Our naive implementation of several improvements detects seven new defects, out of which, two are new types of defects, i.e., efficiency defects and memory management defects. This proves the practical value of our suggestions. We show detailed experimental results on our website (sharelink, 2024) for replication.

Our key contributions are as follows:

- •

**Comprehensive Benchmark.** We collect 11 DL models widely used in eight industry tasks and 12 from existing work. The 11 models can support the practical significance of this study, while the 12 most commonly used models from existing work ensure fairness.

- •

**Innovative Perspective.** We leverage developers’ expertise to categorize defects into different groups and further evaluate the defect detection ability of existing mutation-based testing methods based on the defect classification.

- •

**Practical Optimizations.** We conclude effective optimization strategies for mutation-based testing methods from three aspects: mutation innovation, constraint enhancement, and detection extension.

- •

**New Findings**. We detected 39 new framework defects during our study, of which 31 have been confirmed, and eight have been fixed. Notably, seven defects were detected with the help of our optimization strategies, and 32 defects were detected with our newly constructed benchmark and profound analysis.

The organization of this paper is as follows. Section 1 introduces the background of DL framework testing, analyzes the shortcomings of existing work and then briefly presents how we conduct this study and our experimental findings. Section 2 introduces the basic knowledge of the model-level DL framework methods. Section 3 presents the entire details of our study, while Section 4 introduces the experimental settings, and Section 5 shows the results and findings, respectively. We further discuss the optimization suggestions of existing methods based on the findings and present the typical bug cases after optimization in Section 6. Section 7 introduces the threats to the validity of our work. Section 8 presents the related work of DL framework testing, and Section 9 briefly summarizes our work.

## 2. Background

### 2.1. Testing DL Frameworks via DL Models

Researchers adopt DL models as test inputs for DL frameworks, with model generation as the core of testing. Existing methods are divided into (1) mutation-based testing and (2) template-based testing. Our research focuses on the first type.

**Mutation-based Testing Methods.** These methods introduce mutation operators to modify the weight, parameter setting, and structure of models to generate mutants as the new test inputs. As shown in Fig. 2, the inputs of these methods are two pools consisting of different types of mutation operators and seed models or mutants, respectively. They select one seed model from the model pool and one mutation operator from the operator pool, and then randomly select one middle layer of the model to mutate. After getting the generated mutants, they input the test data to the mutants and conduct differential testing on the result of the inferred calculation across different frameworks. Specifically, they focus on detecting three kinds of defects (Wang et al., 2020; Gu et al., 2022; Guo et al., 2020; Pham et al., 2019): (1) Crash Defects. It manifests as the crash or exception appearing in the testing process and does not appear in all frameworks. (2) NAN Defects. It manifests as the output of the mutant containing NAN or INF and does not appear in all frameworks. (3) Inconsistency Defects. It manifests the output inconsistency exceeding the preset threshold across different frameworks.

Figure 2. Workflow of mutation-based DL framework testing methods

The details of the state-of-the-art mutation-based testing methods (Pham et al., 2019; Wang et al., 2020; Guo et al., 2020; Li et al., 2023) are as follows. CRADLE (Pham et al., 2019) is the earliest method to adopt public DL models and analyze their inference result inconsistency across different DL frameworks to detect defects. The subsequent methods LEMON (Wang et al., 2020) and AUDEE (Guo et al., 2020) are two methods that mutate the original model to generate mutants for testing the framework. LEMON adopts structure-mutation and weight-mutation and combines MCMC (Andrieu et al., 2003) strategy to guide model mutation. AUDEE adopts input-mutation and weight-mutation and combines GA strategy to guide model mutation. COMET (Li et al., 2023) is the latest method and covers all types of mutation operators used in LEMON and AUDEE, and combines three coverage metrics: layer sequence, layer input, and layer parameter to guide model mutation.

**Template-based Testing Methods.** These methods focus on abstracting constraints or model structural templates to generate new models without mutating publicly available models and then detect framework defects across different DL frameworks. The key difference between these methods and mutation-based testing methods is whether using publicly available models. Gu et al. (Gu et al., 2022) proposed Muffin based on the directed acyclic graph theory to generate new models. It detects the defects during three processes of DL model execution: forward propagation, loss calculation, and reverse calculation. Liu et al. (Liu et al., 2023a) proposed Gandalf to generate diverse models by adopting context syntax constraints and combining the DQN strategy. Besides, Gandalf introduced 15 metamorphic relationships to enhance the framework testing effectiveness. Liu et al. (Liu et al., 2023b) proposed Neuri, which generates models via inductive rule inference. It first collects the invoking relationships of framework APIs to generate new models that can explore the deeper execution behavior of DL frameworks. Compared with mutation-based testing methods, template-based testing methods can cover more framework interfaces and generate more diverse model structures, but they also face the same challenges: many generated models contain random structures that are rare in real industry applications and cannot trigger defects that developers are concerned about.

### 2.2. Mutation Testing

This technology was initially proposed by Lipton et al. (Bennetts and Lewin, 1971) in 1971 and further expanded by DeMillo et al. (DeMillo et al., 1978) in 1978. It is applied early to evaluate the effectiveness of test inputs. Specifically, it injects common bugs made by programmers into the test program to generate defective versions of the test program and evaluates the quality of test input based on execution results. Recently, It has also been expanded to generate more new test inputs and widely adopted in several fields (Fioraldi et al., 2020; Padhye et al., 2018; Feng et al., 2021; Arora et al., 2016; Habibi and Mirian-Hosseinabadi, 2015; Chen et al., 2016; Andrieu et al., 2003): Arora et al. (Arora et al., 2016) generated test inputs through mutations to fully cover the execution paths of the concurrent programs, alleviating the challenges of low testing adequacy. Feng et al. (Feng et al., 2021) analyzed the input messages of IoT applications to design mutation operators and then mutated the existing input messages to generate new test inputs. The Java class fuzz tool proposed by Chen et al. (Chen et al., 2016) mutates candidate Java class files and combines them with MCTS algorithm(Coulom, 2006) to guide the mutation process.

Meanwhile, mutation testing has also been migrated to DL framework testing. Specifically, researchers (Pham et al., 2019; Wang et al., 2020; Guo et al., 2020; Li et al., 2023) have introduced mutation technologies to generate more diverse DL models by changing the model structure, modifying the parameter setting, and editing neuron weights. In our work, we conclude the practical expertise of developers on DL model development to design new mutation operators and constraints for guiding mutation and filtering meaningless mutants. The fundamental difference between existing methods and our work is the motivation of the mutation operators: they aim to enhance test input diversity (e.g., structure diversity), whereas we focus on simulating the common operations of developers and detecting the defects close to real scenes.

## 3. Methodology

### 3.1. Overview

This study aims to investigate the limitations of defect detection abilities of existing mutation-based testing methods and explore the relevant impact factors. Specifically, we investigate the defects considered important by the developers, evaluate the defect detection ability of existing methods, and further investigate the factors that affect the mutants since the mutants are key to existing methods for detecting framework defects. To achieve the above goals, our study is divided into three parts as shown in Fig. 3: (1) collect defect reports from DL framework communities and categorize them into different groups based on the expertise of developers; (2) investigate defect reports exposed in running existing methods on new DL frameworks together with the previous defect reports based on the HP defect taxonomy constructed in the last part. (3) analyze the output inconsistency of mutants generated under the different settings of the investigated factors. Specifically, the first part constructs the evaluation criteria for the second part, which evaluates the defect detection abilities of existing methods. The third part further investigates the factors that affect the generated model and their specific effects, which can be used for designing our optimization strategies.

Figure 3. Overview of our methodology

### 3.2. High priority defect classification

This section presents how to collect defect reports and label HP defects (i.e. Part 1 of Fig. 3). Specifically, we first crawl the issue reports from the framework communities and then select the HP defect reports based on specific tags. We recruit six volunteers to label the selected HP defect reports separately.

**Issue Collection and Tag Filtering.** We first collect issue reports from GitHub for ONNX (ONNX, 2019), TensorFlow (TensorFlowDefect, 2016) and PyTorch (PytorchDefect, 2018), and Gitee for MindSpore (MindSporeDfect, 2020). We notice that the developers often label the defect reports with specific tags (e.g., “Serious”, “type bug”, “high priority”) to distinguish whether it is a defect and assign the priority for solving. Therefore, we adopt the tags to exclude the issue reports irrelevant to framework defects, such as questioning, and filter the HP defect reports. Volunteers independently select defect tags from the three DL framework communities, then discuss and choose tags that reflect developers’ high fix priorities. The selected tags are sent to developers for confirmation to ensure they can accurately represent priority. Specifically, we use “type bug” as the filtering label for TensorFlow; use “high priority” and “bug” for PyTorch; use “Main”, “Serious”, and “kind/bug” for MindSpore. Notice that we manually check 1,500 defect reports tagged as “type bug” in TensorFlow based on symptom descriptions and developer comments, finding that over 90% are considered high priority by developers. This proves the reliability of the collected defect reports. The total counts of HP defects, all the defects, and all the issue reports are shown in Fig. 4.

**Volunteers Training.** To ensure the reliability of the labeling results and reduce the expensive label efforts 1,000 HP defect reports for each framework are sampled for volunteers to label. Volunteers consist of five master’s students and one Ph.D. student. They have engaged in testing DL frameworks like PyTorch, TensorFlow, and MindSpore and have been familiar with analyzing the framework defects for at least one year. To minimize misunderstandings and ensure accuracy, all volunteers are trained before labeling. One volunteer first selects 200 defects from each framework to construct a preliminary HP defect classification and labels the defects based on the major type (i.e., the primary objects appearing in defect reports, such as functionality, performance, and resources) and the symptom description. This is because defect symptoms are more practical for classification as they are relevant to the testing process and often analyzed by testers. They provide observable information for quick and accurate identification, while root causes are rarely detailed in reports and require extensive developer analysis efforts. Then all the volunteers hold an offline meeting to discuss the typical examples of each type and reach a consensus about the preliminary defect classification list. The typical examples help volunteers unify their understanding of each defect type in the preliminary list. These examples should (1) include keywords similar to the defect type in the symptom description and (2) contain explicit root cause analysis. The top 5% of the most relevant examples, uniformly labeled by all volunteers, are then selected for discussion.

Figure 4. The statistics of collected issue reports

**Individual Annotation and Label Classification.** All the HP defects are randomly and evenly allocated to the volunteers. To minimize the potential subjectivity that affects the reliability of results, all the volunteers conduct a cross-validation labeling process for all the HP defects and discuss when necessary to resolve disagreements between each other. They first identify the general type of defects based on the major types (e.g., functionality, performance, and resource). Then they determine the specific type of defect based on the symptom descriptions. For example, when the volunteers identify keywords such as “CPU”, “GPU”, and “Memory”, they determine that the defect belongs to resource scheduling. Then, the volunteers further label the final type based on the symptom description like “Core Dumped”. When a volunteer encounters new types of defects not covered in the initial classification, he will inform others for discussion. The new type is added only when all the volunteers reach an agreement. All volunteers discuss the controversial or uncertain labeling results again, eliminate differences in these defects, and determine the final type. After achieving the labeling results, we calculate the $Kappa$ metric (Fleiss, 1971) to measure the labeling consistency of volunteers. The value reaches 0.804 on all labeled data, while it reaches 0.817, 0.777, and 0.815 on MindSpore, PyTorch, and TensorFlow data, respectively. All the values of the $Kappa$ metric exceed 0.7, proving the reliability of the labeling results (Fleiss, 1971). After completing the labeling processes, we conduct manual inspections to check the correctness. Among the labeled 3,000 defect reports, the accuracy of HP defect reports is 95% after manual inspection. We collect the major type and brief symptom description of the HP defect types based on the labeling results after excluding the 5% false positives as shown in Table 1. We send the HP defect types to developers to check whether they are of high priority from their perspective.

We ultimately obtained HP defect types for seven major types and 21 sub-types, referring to the installation, deployment, functionality, document, and execution of the framework. Specifically, the first column represents the summarized major types of HP defects, and the second column shows the specific symptom descriptions. Compared to the existing taxonomy, which includes three defect types (introduced in Section 2), our taxonomy classifies defects by more fine-grained symptom types (e.g., training crashes, compile crashes) and covers additional detection subjects such as resource scheduling and model performance, which the existing taxonomy ignores. Besides, defect types in our taxonomy are of high priority from the perspective of developers, this can provide more diverse references for researchers to understand framework defects.

Table 1. HP defect types, corresponding descriptions, and their IDs

| **Defect Type**                     | **Detailed Description**                    | **ID** |
| ----------------------------------- | ------------------------------------------- | ------ |
| Installation and deployment Defects | PIP/Conda installation failure              | A1     |
| Installation and deployment Defects | Docker installation/deployment failed       | A2     |
| Installation and deployment Defects | Compatibility and dependency errors         | A3     |
| Installation and deployment Defects | Lack of necessary environment support       | A4     |
| Resource scheduling Defect          | Memory/GPU resources error                  | B1     |
| Resource scheduling Defect          | CPU underutilized                           | B2     |
| Resource scheduling Defect          | Process/thread blocking or hanging          | B3     |
| Functional Defect                   | Implementation errors or need optimize      | C1     |
| Functional Defect                   | Lack functionalities or Version conflict    | C2     |
| Wrong Description Defect            | Description error leads to failure          | D1     |
| Wrong Description Defect            | Missing tutorial/explanation                | D2     |
| Performance Defect                  | Slow execution,delay,timeout                | E1     |
| Performance Defect                  | Abnormal loss value change                  | E2     |
| Performance Defect                  | Infer metric deteriorate                    | E3     |
| Accuracy Defect                     | Output inconsistency                        | F1     |
| Accuracy Defect                     | The returned result is incorrect or outlier | F2     |
| Crash Defect                        | Model construction, compilation failed      | G1     |
| Crash Defect                        | Model Training/inferring errors             | G2     |
| Crash Defect                        | Model Load/export error                     | G3     |
| Crash Defect                        | Interface Execution failed                  | G4     |
| Crash Defect                        | Complex framework program crash             | G5     |

### 3.3. Defect detection ability of existing methods

This section introduces how we evaluate the defect detection ability of existing methods (i.e., Part 2 of Fig. 3). We first present how to collect the defects reported by existing methods and then show how we analyze them.

**Existing Methods Running and Defects Collection.** We run the existing methods on new DL frameworks with DL models and relevant test sets as introduced in Section 4.1 under the default settings as previous studies recommended, including the internal parameters of methods (e.g., the size of the generated model pool), test oracles with specific value settings of threshold, and the data processing strategies. We collect the detected defects during the execution and the previous defects reported in their studies.

**Defect Inspection.** We manually check the collected defects to exclude the false positives. Specifically, for the defects reported during the execution, we analyze the mutants that expose defects and eliminate those caused by illegal mutations. For the previous defects, we check their current status, i.e., whether some of them have been rejected till now. Then we further investigate the type and counts of the defects, especially the HP defects among them.

### 3.4. Investigation about the factors that affect mutants

This section presents how we investigate the specific effects of the factors on the mutants (i.e., Part 3 of Fig. 3). We first introduce the details of the factors and then present the experiment about how to analyze the effects of these factors.

As shown in Fig. 2, each round of mutation starts from selecting mutation operators, one seed model, and one middle layer of the selected seed model. Then the mutation operator is adopted on the middle layer to conduct mutation. After finishing mutations, a new model is generated at each mutation round. By analyzing the mutation process, we can find the generation of mutants refers to three factors: mutation type (i.e. the type of mutation operators), mutation order (i.e., the order of mutation operators applied to the mutants), and the mutation position (i.e., the selected middle layer of the mutants to mutate). They all affect the generation of mutants and further affect the output inconsistency of the mutants across different frameworks, thus affecting defect detection. Therefore, we design the following comparative experiments to explore their specific effects.

**Factor Influence.** For the factor of mutation type, we conduct two experiments: (1) separately adopt each mutation operator for model mutation; (2) adopt all mutation operators together as candidates for model mutation. For the factor of mutation order, we analyze the mutants generated in different mutation orders based on the result of “mutation type”; For the factor of mutation position, we divide the model structure into the “backbone” part and “task head” part based on the functionalities. The middle layers of the backbone are close to input data and extract data features while those of the task head are close to output data and execute specific tasks (e.g., image classification of face recognition) such as classification. We adopt each mutation operator separately on the middle layers of these two parts for model mutation. Notice that mutation rounds use different settings for each type of mutation operator due to their varied effects on models. Specifically, parameter mutation alters feature learning in the middle layers, weight mutation affects the output range of middle layers, input mutation changes the output scale, and structure mutation modifies the model’s width and depth. Different mutation rounds are necessary to avoid generating empty models (e.g., LR deletes all layers) or invalid models (e.g., crashes or outputs beyond the effective accuracy range).

**Mutant Analysis and Effects Summary.** Finally, we analyze the output inconsistency of the mutants generated by different experiment settings and summarize how to control the factors for generating mutants that can effectively expose inconsistencies, thus contributing to defect detection, as shown in the last two steps of the third part in Fig. 3.

## 4. Experiment Design

### 4.1. Experimental Subjects

**DL Frameworks.** We collect the latest stable releases of 4 popular DL frameworks, i.e., PyTorch 1.13.1, MindSpore 2.2.0, TensorFlow 2.10.0, and ONNX 1.16.0 as the test objects. Among them, ONNX (ONNX, 2019), TensorFlow (Tensorflow, 2019), and PyTorch (PyTorch, 2019) are most commonly adopted among existing methods (Pham et al., 2019; Wang et al., 2020; Guo et al., 2020; Li et al., 2023), while MindSpore (MindSpore, 2020) is a recently popular framework and widely welcomed by DL developers.

**DL Models and Datasets.** To ensure the fairness and practical significance of our studies, we collect 23 DL models and corresponding test sets for eight types of tasks (e.g., image classification for face recognition and object detection for autonomous driving). The task type, model name, and the relevant test set name are shown in Table 2. Among them, 12 models and test sets are commonly adopted in existing methods (Pham et al., 2019; Wang et al., 2020; Guo et al., 2020; Li et al., 2023), and the other 11 popular models and test sets marked with “*” are collected from the MindSpore and PyTorch communities and all widely used in industrial tasks such as autonomous driving (Obermeyer and Emanuel, 2016) and medical diagnosis (Chen et al., 2015). We check these original models to ensure that their output differences under different frameworks are within 1e-4, which can ensure the correctness of our study.

Table 2. Statistics of DL models and test sets

| **Task Type**         | **Model**         | **Test Set**      |
| --------------------- | ----------------- | ----------------- |
| Image Classification  | ResNet50-1*       | CIFAR-10          |
| Image Classification  | VGG16-1*          | CIFAR-10          |
| Image Classification  | AlexNet           | CIFAR-10          |
| Image Classification  | LeNet5-1          | Fashion-MNIST     |
| Image Classification  | LeNet5-2          | MNIST             |
| Image Classification  | ResNet50-2        | ImageNet          |
| Image Classification  | VGG19             | ImageNet          |
| Image Classification  | InceptionV3       | ImageNet          |
| Image Classification  | DenseNet121       | ImageNet          |
| Image Classification  | VGG16-2           | ImageNet          |
| Image Classification  | Xception          | ImageNet          |
| Image Classification  | MobileNetV2       | ImageNet          |
| Regression Prediction | LSTM-1            | Sine-Wave         |
| Regression Prediction | LSTM-2            | Stock-Price       |
| Object Detection      | SSD-resnet50-fpn* | COCO2017          |
| Object Detection      | SSD-mobilenetv1*  | COCO2017          |
| Object Detection      | YoloV3*           | COCO2014          |
| Semantic Segmentation | DeeplabV3*        | Pascal VOC        |
| Semantic Segmentation | Unet*             | isbi_challenge    |
| NLP                   | TextCNN*          | Movie Review Data |
| Anomaly Detection     | PatchCore*        | MVTec AD          |
| Defect Detection      | SSIM-AE*          | MVTec AD          |
| Key Point detection   | OpenPose*         | COCO 2017         |

### 4.2. Mutation-based testing methods

In our empirical study, we consider the following methods:

- •

**CRADLE.** It is proposed by Pham et al. (Pham et al., 2019) and is the earliest work to detect framework defects by analyzing the DL models across different frameworks.

- •

**AUDEE.** It is proposed by Guo et al. (Guo et al., 2020) and adopts the genetic evolution strategy and mutates the inputs, parameters, and weights of the models to generate mutants.

- •

**LEMON.** It is proposed by Wang et al. (Wang et al., 2020) and adopts the mutation operators in DeepMutation (Ma et al., 2018) and DeepMutation++ (Hu et al., 2019) and combines MCMC (Andrieu et al., 2003) strategy to guide the mutation.

- •

**COMET.** It is proposed by Li et al. (Li et al., 2023) and adds new mutation methods such as parameter mutation, tensor mutation, and outlier mutation based on LEMON.

These methods are state-of-the-art mutation-based testing methods. To evaluate the defect detection abilities of these methods, we first gather defects detected in their previous studies. Then, we execute CRADLE, LEMON, and COMET on our benchmark to investigate whether they can detect new defects, as AUDEE is not open-source.

Moreover, we identify the main types of previous mutation operators, including input mutation, structural mutation, parameter mutation, and weight mutation, to investigate how they affect the model mutation of existing methods. The input-mutation includes changing the dimension and shape of layer input; the structural-mutation includes adding, deleting, exchanging, and replacing the layer; the parameter-mutation and weight-mutation include changing the parameters and weight values of the layer, as detailed in Table 3.

Table 3. Mutation operators adopted in our study

| **Mutation Type**  | **Mutation Operators** | **Description**                               |
| ------------------ | ---------------------- | --------------------------------------------- |
| structure-mutation | LA/LR                  | Add/Delete one layer (inactive)               |
| structure-mutation | LC/LS                  | Copy one layer/Switch two layers (inactive)   |
| structure-mutation | ARFm/ARFp              | Delete/replace an activation layer            |
| input-mutation     | SM/DM                  | Change the input shape/dimension of a layer   |
| parameter-mutation | PM                     | Changing the parameter value of a layer       |
| weight-mutation    | WS/NS                  | Shuflle/Switch partial weights of a layer     |
| weight-mutation    | GF                     | Add Gaussian noise to the one layer           |
| weight-mutation    | NAI/NEB                | Invert/eliminate partial weights of one layer |

### 4.3. Measurements and Test Oracles

We measure the inconsistency degree by calculating the output distances of generated models across different DL frameworks since it is suitable for all DL models with different kinds of industry applications as recommended in previous work (Gu et al., 2022). The details are as follows: Given a DL model with $n$ layers $f=\langle L_{1},L_{2},\cdots,L_{n}\rangle$ and an input tensor $x$, the output of the $i$-th layer is recorded as $f_{L_{i}}(x)$. The formula for calculating the distance $D^{M,N}_{f_{L_{i}}}(x)$ between DL framework $M$ and DL framework $N$ on layer $i$ of DL model $f$ is:

$$
D^{M,N}_{f_{L_{i}}}(x)=mean(|M_{f_{L_{i}}}(x)-N_{f_{L_{i}}}(x)|) \tag{1}
$$

Then, to capture inconsistency defects that may be exposed in the middle layer of the model, we use the inconsistency change rate of two consecutive layers as follows:

$$
R^{M,N}_{f_{L_{i}}}(x)=|\frac{D^{M,N}_{f_{L_{i}}}(x)-D^{M,N}_{pre}(x)}{D^{M,N}_{pre}(x)+\epsilon}| \tag{2}
$$

$D^{M,N}_{pre}(x)$ is the output of the direct precursor layer of the $i$ layer. The $\epsilon$ is set to 1e-7 to avoid the denominator being 0. Please note that we apply absolute calculations to capture both increases and decreases in middle-layer output inconsistencies.

**Test Oracle.** This study focuses on detecting crash defects, NAN defects, and inconsistency defects followed by the mutation-based testing methods selected. Specifically, we use the crash defect oracles and NAN defect oracles as recommended by previous studies (Pham et al., 2019; Wang et al., 2020; Guo et al., 2020; Li et al., 2023) as shown in the following content (i.e., the **Test Oracle 1** and **Test Oracle 2**). However, we adopt one new test oracle to detect inconsistency defects instead of following the default oracles of previous studies (Pham et al., 2019; Wang et al., 2020; Guo et al., 2020; Li et al., 2023) since there expand new DL models with diverse tasks like object detection in our study. Models collected from various tasks (marked with “*” in Table 2) differ from those classification ones in existing work in terms of structural complexity, parameter scale, and task type (e.g., image classification). Therefore, the test oracle used in previous studies (Pham et al., 2019; Wang et al., 2020; Guo et al., 2020; Li et al., 2023) that adopts the metric $D\_MAD$ (Pham et al., 2019) to measure inconsistency and the threshold for detecting defects is not suitable for these new collected models since it may cause large amounts of false positives. We adopt the **Test Oracle 3** for the models newly collected, as it can effectively detect inconsistency defects regardless of task type, structural complexity, or parameter scale in other studies (Gu et al., 2022).

_Test Oracle 1:_ A NAN defect has been detected when some frameworks generate outliers such as “NAN” and “INF” while loading or executing models and other frameworks do not.

_Test Oracle 2:_ A crash defect is detected when some frameworks throw exceptions when loading or executing models and others do not.

_Test Oracle 3:_ For the second type of model, we use the $R^{M,N}_{f_{L_{i}}}(x)$ and when its value exceeds the preset threshold $t$, it is considered to detect a defect. Based on our experimental results, $t$ is set to 1e3 for low false positives.

We manually review and remove false positives from reported defects, submitting the remaining ones to developers for further analysis.

### 4.4. Platform

This part describes the execution parameter settings and environment information of our study. All existing methods (Pham et al., 2019; Wang et al., 2020; Li et al., 2023) are downloaded from their open-source repositories and no changes are made to the source code. We control the model and the test set of each experimental run by modifying the configuration file, and the other parameters are set according to their recommendation and the default settings of the origin repositories. Our experiment is run on Ubuntu 20.04.4 LTS (GNU/Linux 5.4.0-152 generic x86_64), with Intel (R) Xeon (R) Gold 6226R CPU @2.90GHz and CUDA V11.1.105 NVIDIA Geforce RTX 3090 and 24GB of memory size.

## 5. Result Analysis

### 5.1. HP Defect Classification

We first calculate the proportion of HP defects and investigate their general features. Fig. 5 shows the counts of each type of HP defect with the $x$-axis representing the sub-types of each HP defect and the $y$-axis representing the defect count. The detailed analysis of HP defects is as follows.

Figure 5. The distribution of labelled HP defect type

**Installation and Deployment Defects (A)**. This type of defect includes four types of failure when installing or deploying frameworks. The failure of downloading (A1) and installing the framework using pip/conda and the failure of using framework docker (A2) account for 2.6%. and 1.3%, respectively. The defects related to the following failures: framework cannot be imported, conflicts with other Python tools (A3), and execution failures on specific operating systems and hardware devices (A4) account for 4.0% and 3.8%, respectively.

**Resource Scheduling Defects (B).** This type of defect mainly involves the wrong use of resources like memory, GPU, CPU, or other hardware resources. The defects related to the wrong use of memory, GPU, or other resources (B1) account for a total of 13%. The specific symptoms of these defects are memory leaks, segmentation faults caused by the wrong allocation of memory or GPU resources, memory or GPU abnormal increases, untimely releases, and overflow or access errors. The defects about low utilization, even idle, or unreasonable scheduling of CPU that lead to execution exceptions (B2) account for 0.97%. The defects that cause blocking or hanging of framework programs (B3) account for 1.6%.

**Finding 1.** The most common sub-type of HP defects are the defects of managing resources like GPU and memory.

**Functional Defects (C)**. This type of defect mainly involves the mechanism level and interface level of the framework functionality. The interface defects mainly involve design and implementation errors and build failures on specific hardware devices. Besides, it also includes interface vulnerabilities that do not affect the normal execution but may be attacked (C1). These defects account for 8.67%. The function defects of the framework mechanism include incomplete implementation of existing functions, need for optimization, conflicts between the old version and the latest version, or lack of specific functions compared to other frameworks (C2), accounting for 8.7%.

**Wrong Description Defect (D).** This type of defect mainly involves description errors in the documentation or missing necessary tutorials for users (D1), accounting for 3.63%. The wrong description defect mainly includes cases where the users fail to build or run programs or obtain the wrong results due to wrong document descriptions, accounting for 2.73%. The missing tutorial errors mainly include users requesting to provide necessary tutorial examples to solve common technical challenges that frequently occur (D2), accounting for 0.9%.

**Performance Defects (E).** These defects include abnormal efficiency or evaluation metric values. The efficiency defects are related to the blocking, time out, or delaying during model training/inference or other framework programs or slow speeds compared to other frameworks (E1), accounting for 9.37%. The evaluation metric defects are about the loss (E2), evaluation metrics like accuracy cannot reach the expected standards or are weaker than other frameworks (E3), accounting for 6.67%.

**Accuracy Defects (F).** This type of defect mainly includes DL models and single interfaces. The defects on DL models mainly involve the output, losses are abnormal (F1), accounting for 5.83%. The defects on single interfaces include the interface output outliers such as NAN or the accuracy of the interface outputs that cannot meet the preset standard and expose a significant inconsistency in different operating environments or hardware devices (F2), accounting for 4.17%.

**Finding 2.** Compared to accuracy defects, developers are more concerned about performance defects, such as loss and infer metric in model training and inferring.

**Crash Defects (G).** This type of defect includes various crashes that cannot locate the root causes. The failure in build, compilation, save, and load of DL models (G1 and G3) accounts for 5.1%. 7.4% defects are related to unexpected crashes after running normally for a while in model training or inference (G2). The remaining 13.2% defects are those complex framework program execution failures related to complex invocation scenarios (G4 and G5).

**Finding 3.** Crash defects are the most common major type of HP defects, especially the defects about complex invocations of framework interfaces.

**Summary.** From the perspective of the main types, crash defects account for the highest proportion, especially those related to the construction, deployment, and execution of DL models. From the perspective of sub-types, defects related to GPUs and memory are the HP defects with the highest proportion. This suggests that researchers should focus on the behavior of DL models in more diverse execution scenarios and pay attention to defects in execution processes such as resource scheduling. The A, C, and D types of HP defects indicate the user experience: whether the framework can be easily installed and deployed and whether the functions meet the expectations are concerned about by developers. Finally, both the accuracy and performance defects are related to the execution results, but the proportion of these two types of defects shows that developers are more concerned about the performance defects.

### 5.2. Defect Detection Evaluation of Existing Methods

This section reports the defect detection results of existing methods, especially the HP defects. The detection results for existing methods include (1) defects detected in previous studies and (2) defects detected during their execution of our new benchmark. Please note that the detected defects of AUDEE only include the previous ones since it is not open-source and cannot execute on our benchmark. For the first kind of defects, we collect defects reported in previous studies and check their current status (i.e., whether the defect is confirmed or fixed) if there are open-source links available. For the second kind of defects, we run CRADLE, LEMON, and COMET for 100 rounds of mutation on all models followed by the settings of previous study (Wang et al., 2020) and analyze the defects reported by mutants generated in each round. To measure the output distance of generated mutants across different DL frameworks, we generate new mutants on MindSpore 2.2.0 and PyTorch 1.13.1 and adopt third-party tools TF2ONNX 1.16.0 and ONNX2Torch 1.5.13 to convert them to TensorFlow, and ONNX. Please notice that the execution configuration and defect detection process follow the default settings of existing methods (Pham et al., 2019; Wang et al., 2020; Li et al., 2023). After excluding false positives, we further submit the defects to developers for confirmation. After gathering all collected defects, we analyze the total numbers of reported, confirmed, fixed, and HP defects identified by existing methods.

Figure 6. The number of defects detected by existing methods

- Please note that the defects counted in this figure consist of two parts: (1) defects detected in previous studies and (2) defects detected during the experiments on our benchmark.

Figure 7. The number of HP defects detected by existing methods

- Please note that we only list the HP defects of each method in this figure. The total HP defects detected by one method in this figure correspond to the blue bar count for the same method in Fig. 6.

**General Defect Detection Results.** Fig. 6 shows the detected defect numbers of methods, with the $x$-axis representing the names of existing methods, and the $y$-axis representing the number of defects detected, confirmed, fixed, and HP defects. Please note that the blue bar in Fig. 6 shows the total number of HP defects among the confirmed defects (i.e., the green bar in Fig. 6) after our analysis, and the details are in the next paragraph. CRADLE does not report any defects during running on the new DL frameworks with new DL models, while it reports seven inconsistency defects across CNTK, Theano, and TensorFlow, and five model crashes in their studies. LEMON reports no inconsistency defects, two NAN defects, and two crash defects. Only one NAN defect has been confirmed by developers while another one is false positive. The two crash defects are false positives after the manual check. Besides, LEMON reports 13 inconsistency defects, one efficiency defect, six interface implementation defects, and four NAN defects in their studies, and only seven defects are confirmed by the developers. AUDEE detects 26 defects in their studies, of which 16 are confirmed, namely four inconsistency defects, five NAN defects, two model construction failure defects, and five interface implementation defects. COMET reports no inconsistency defects, seven NAN defects, and 320 crash defects in our study. Among them, seven NAN defects are defects in “Conv2d”, “pad”, “mul”, and “depthwise” interfaces, so we submitted four defects, all of which are confirmed. After manual inspection, only six unique crash defects remain, of which three have been confirmed and one has been fixed. Besides, COMET reports 28 defects, of which 20 are confirmed by developers, including five inconsistency defects, three wrong output defects, one NAN defect, seven interface functional defects, two conversion failure defects, and two “Core Dump” defects.

**Finding 4.** Existing methods rarely detect inconsistency defects, while reporting many duplicate crash defects and NAN defects.

As discussed in Section 3.2, the crash defects, NAN defects, and inconsistency defects focused by existing work cover more coarse-grained symptoms while only part of such three kinds of defects belong to the HP defects. Therefore, we further investigate how many defects reported in the last part are HP ones based on the HP defect types identified in RQ1 to evaluate their ability to detect HP defects.

**HP Defect Detection Results.** Fig. 7 shows the distribution of different kinds of HP defects detected by each method. The $x$-axis represents the sub-types of HP defects, and the $y$-axis represents the count of HP defects detected by existing methods. The confirmation process for HP defects detected by existing methods involves the following steps. We first analyze defects reported and confirmed by existing methods against the HP defect types in Table 1 to collect potential HP defects. Then, we consult with industry partners experienced in framework testing to evaluate these identified HP defects. Finally, we contact developers to confirm whether these HP defects are considered as of high priority. To date, developers have confirmed 13 defects are of high priority, with five already fixed. Among the 34 detected defects, the two resource defects B1 involve Keras and ONNX interfaces throwing “Core Dump” exceptions. 13 interface defects C1 expose incorrect parameter settings in framework interfaces, leading to crashes, while one interface defect C2 related to missing functionalities in framework interfaces. The construction and execution defects, i.e., G1 and G4, cause the failure of the GRU model and “ConvLSTM2D” interface on the CNTK framework. The efficiency defect E1 involves repeated calls to the Keras “clone” function, causing slower execution. Five inconsistency defects F1 result from interface and model output inconsistency on different platforms (e.g., CPU and GPU). Finally, six outlier defects F2 involve NAN outputs from framework interfaces, and four defects produce incorrect outputs.

**Finding 5.** Existing methods can detect HP defects in 5 major types and 8 sub-types, mainly including framework interface implementation defects and NAN defects.

We also analyze the missing HP defect types not reported by existing methods, i.e., those HP defects that they cannot detect. Firstly, existing methods cannot detect HP defects of types A (i.e. deployment defect) and D (i.e. wrong description defect) because they cannot be deployed in new environments, such as new hardware (e.g., Ascend), devices (e.g., autonomous driving systems), or operating systems (e.g., macOS). This limitation is due to their inability to perform model transformation and parameter adaptation in these environments. Additionally, existing methods focus on modifying seed model structures, overlooking the specific requirements of new environments (e.g., higher computing efficiency in autonomous driving systems), preventing them from triggering framework defects in these environments. Secondly, existing methods cannot detect performance defects during training or inference processes or scheduling defects related to the CPU because they focus primarily on the correctness of execution results. Finally, existing methods can detect crash defects of G2, G3, and G5 types that may cause failures in loading weights or execution during model inference but cannot detect those in model training.

**Finding 6.** Among missing sub-types of HP defect, the detection ability of existing methods for performance defects related to model training is the weakest.

### 5.3. Investigation about Mutation Influence Factors

We conduct three types of experiments and use the metric $D^{M,N}_{f_{L_{i}}}(x)$ defined in Section 4.3 to measure output inconsistency across different frameworks. We investigate three factors: mutation type, order, and position. The key experimental parameter is the number of mutation rounds. Please note that the experimental settings of RQ2 cannot be directly migrated, as its experiments use a mixed selection of mutation operators guided by external strategies like MCMC (Andrieu et al., 2003) while we individually apply single mutation operators on seed models in the current RQ. we conduct experiments with different settings of mutation rounds since unsuitable mutation rounds may lead to the generation of invalid models. For example, if the mutation rounds exceed the depth of seed models, the “LR” operator will generate empty models since it will delete all the middle layers. Besides, the “AFRm” and “AFRp” operators cannot be applied too many times since activation layers are rare in the seed models (e.g., activation layers only account for 28.3% of all the middle layers in the “VGG16-1” model). Furthermore, we find that the mutants generated by specific mutation operators after too many rounds (e.g., the “DeeplabV3” model after executing 50 rounds of the “LA” mutation) may produce too large outputs that exceed the effective accuracy range (e.g., 1e36 of the float32 in MindSPore) and become invalid models. Therefore, we set the mutation rounds based on the large-scale experiment results to reduce the generation of invalid mutants.

Specifically, weight-mutation operators have 100 mutation rounds across all models. Input-mutation, parameter-mutation, and most structure-mutation operators (except LR and AFRm) have 10, 40, or 100 rounds, depending on the seed model. LR has 5, 20, or 50 rounds, and AFRm has 5, 10, or 20 rounds, based on seed model depth. More details about the mutation rounds for different models can be found on our website (sharelink, 2024).

**Result for Mutation Type.** We conclude the results about the proportion of illegal models, average execution time on all models, and the average output inconsistency of each mutation operator after excluding outliers as shown in the third to fifth column in Table 4. The values of each cell in the fifth column represent the average output inconsistency of the generated models across MindSpore and PyTorch, ONNX and PyTorch frameworks, and Mindpore and ONNX. Besides, Fig. 8 shows the most representative results of each type of mutation operator across three frameworks. The $x$ axis represents the mutation rounds, and the $y$ axis represents the output inconsistency of the generated models. The “Group” curve represents the mutants generated by multiple types of mutation operators. Regarding the average output inconsistency, the structure-mutation operators outperform other mutation operators (e.g., the red curve of the structure-mutation operator AFRp in Fig. 8(b)), while the weight-mutation operators perform worse (e.g., the orange curve of the structure-mutation operator GF in Fig. 8(b)). Besides, the structure-mutation operators can generate models that expose larger output inconsistency earlier (about 20 rounds) than others with an average output inconsistency as shown in  8(b). However, the parameter-mutation, i.e., the PM operator, tends to generate more false positives, i.e., illegal models, with a rate of 36.3% higher than other mutation operators due to unreasonable changes in layer parameters. Besides, input-mutation operators require more time than others with a maximum average time of 1836.59 seconds, while the average time of all other mutation operators is less than 1000 seconds. Using the ResNet50-1 model as an example, we observe that more input mutations increase the middle layer output size (54 rounds in SM and 57 in DM experiments). Overall, the total middle layer output size of the 100th mutant is 34.13% larger than the original model. This introduces a larger scale of input data calculation, which needs more resources (e.g., GPU resources) and execution time. Such operators can be applied to detect efficiency defects, i.e., the efficiency defect E1 in Table 1 since the mutants generated by the input-mutation operators refer to the calculation of large-scale tensor data and can obviously reflect the execution efficiency of the framework interfaces in DL models. The weight-mutation operators WS, NS, and NEB do not change the value range of the model weights (i.e, they do not adjust the maximum and minimum values of the weights) and can not generate mutants that can trigger larger output inconsistency than other kinds of mutation operators. However, the GF mutation operator tends to generate models that produce outliers like NAN since it can enlarge the value of model weights with the increase of mutation rounds, which can be applied to detect outlier defect F2 in Table 1.

Table 4. Statistic results about mutation type

| **Mutation Type**           | **Mutation Operator** | **Illegal Rate** | **Execution Time (s)** | **Average Output Inconsistency** |
| --------------------------- | --------------------- | ---------------- | ---------------------- | -------------------------------- |
| structure-mutation          | LA                    | 24.20%           | 586.818                | (409.489,195.694,336.967)        |
| structure-mutation          | LR                    | 15.90%           | 264.818                | (0.296,0.814,0.826)              |
| structure-mutation          | LC                    | 17.50%           | 583.909                | (68.411,20.000,104.313)          |
| structure-mutation          | LS                    | 15.90%           | 360.273                | (2.556,16.317,16.175)            |
| structure-mutation          | AFRm                  | 17.80%           | 164.200                | (215.331,167.590,333.939)        |
| structure-mutation          | ARFp                  | 15.90%           | 464.182                | (0.658,1.982,1.935)              |
| input-mutation              | SM                    | 15.90%           | 1540.636               | (0.795,0.784,1.117)              |
| input-mutation              | DM                    | 26.70%           | 2132.545               | (0.467,0.985,0.890)              |
| parameter-mutation          | PM                    | 36.30%           | 550.750                | (37.303,352.990,22.780)          |
| weight-mutation             | WS                    | 18.20%           | 642.091                | (0.527,0.748,1.010)              |
| weight-mutation             | NS                    | 18.20%           | 362.000                | (0.842,2.124,1.997)              |
| weight-mutation             | GF                    | 30.90%           | 944.545                | (0.994,2.751,2.725)              |
| weight-mutation             | NAI                   | 18.20%           | 358.818                | (5.833,5.352,6.541)              |
| weight-mutation             | NEB                   | 18.20%           | 399.455                | (0.899,1.670,2.080)              |
| multiple kinds of mutations | Group                 | 27.20%           | 994.100                | (118.634,70.401,153.320)         |

**Finding 7.** The structure-mutation operators outperform others in model mutation. **Finding 8.** The input-mutation operators can detect defects related to efficiency and resource allocation.

(a) MindSpore and PyTorch

(b) ONNX and PyTorch

(c) MindSpore and ONNX

Figure 8. Output inconsistency of ResNet50-1 mutants generated by different types of mutation operators

- Please note that the lines in the above three subfigures represent the output inconsistency (it is calculated by the Formula 2) of mutants generated by specific mutation operators across two DL frameworks under different mutation rounds. For instance, in Fig. 8(b), the red line highlights the output inconsistencies of ResNet50-1 mutants with the RA mutation operator under 100 mutation rounds across ONNX and PyTorch. We do not show the result of TensorFlow since the mutants of MindSpore, PyTorch, and ONNX all fail to convert to that of TensorFlow.

**Results for Mutation Order.** Except for the result of the single kind of mutation in the last part, we also carry out 100 rounds of mutation with multiple mutation operators as candidates on seed model. We analyze the output inconsistency between high-order or low-order mutation of the models generated by the single mutation and multiple kinds of mutations.

Compared with different kinds of a single mutation, multiple kinds of mutations can reach higher peaks of output inconsistency as shown in Fig. 8(b). However, it eventually decreases or even reaches zero caused by adopting mutation operators that reduce the model structure complexity like the LR operator as shown in Fig. 8(a) and Fig. 8(c). Meanwhile, the effect of using multiple mutation operators may not be better than using a single mutation operator during early mutation stages. However, as the mutation order increases, using multiple mutation operators is more likely to produce mutants that can effectively expose output inconsistency compared to a single mutation operator, as shown in Fig. 8(b). This shows multiple mutation types can generate mutants with larger output inconsistency faster than single mutation operators in most models. Furthermore, high-order mutations are more likely to produce mutants that can lead to false positives. For instance, 66.6% of the results show that all NAN mutants are generated in the last 50% of mutations, and they are all false positives after manual inspection.

**Finding 9.** Low-order mutation outperforms high-order mutation and considering higher mutation orders tend to introduce more false positives.

**Results for Mutation Position.** We separately adopt 14 mutation operators on the middle layers of the backbone and task head and compare the output inconsistency of generated models, respectively. Due to the clearest backbone and task head range division of the “VGG16-1”, “OpenPose”, “DeeplabV3”, and “SSIM-AE”, we conduct experiments on these models and show the result of “SSIM-AE” in Fig. 9 due to the paper limitation. The $x$ axis represents the best one in different kinds of mutation operators, and the $y$ axis represents the output inconsistency of the models generated by mutating in the backbone or task head. We divide the box in Fig. 9 into three parts with different value ranges due to the significant output inconsistencies across models generated in different mutation orders. As shown in Fig. 9, the average output inconsistency of “backbone” is higher than that of “task head” in ten groups and only loses in two groups. Specifically, mutating in the backbone shows a higher rate of 61.54% in total results than in the task head. This reveals mutating in the backbone part can trigger greater output inconsistency than those in the task head parts. Besides, we can also find the distribution range of the backbone is larger than that of the task head, which means that mutating in the backbone can generate more diverse models with varying degrees of exposure inconsistency.

**Finding 10.** Mutating the layers of the backbone of models outperforms mutating in the task head of models.

(a) MindSpore and PyTorch

(b) ONNX and PyTorch

(c) MindSpore and ONNX

Figure 9. Comparison results about the output inconsistency of SSIM-AE mutants generated in different mutation positions

- Please note that the boxes in the above three subfigures represent the output inconsistency (it is calculated by the Formula 2) of mutants generated by specific mutation operators across two DL frameworks. For instance, in Fig. 9(a), the red box highlights the output inconsistencies of SSIM-AE mutants with mutations (GF, SM, AFRM, and PM) in the backbone’s middle layers across MindSpore and PyTorch, while the blue box indicates inconsistencies for mutants with mutations (GF, SM, AFRM, and PM) in the task head’s middle layers. We do not show the result of TensorFlow since the mutants of MindSpore, PyTorch, and ONNX all fail to convert to that of TensorFlow.

## 6. Discussion

### 6.1. Optimization Strategies on Existing Methods

As shown in Fig. 2, the executing process of existing mutation-based testing methods can be divided into two parts: (1) model mutation and (2) defect detection. We propose optimization strategies for these two parts separately.

**Model Mutation.** Humbatova et al. (Humbatova et al., 2021) simulate real faults in DL models using mutation operators. Motivated by this, we propose new mutation operators to simulate common developer operations and enhance constraints to reduce illegal mutants combined with Findings 7-10. This strategy aims to explore more valuable test input spaces and detect defects closer to real industry scenarios. We present two specific optimization strategies. Researchers first need to summarize the common operations of users when developing DL models based on frameworks, and then abstract them into specific mutation operators. Besides, researchers need to analyze the development expertise of developers that help to identify illegal models and design new constraints to avoid generating and filtering them. They must also design new constraints to select mutation operators and positions and control the mutation orders.

**Defect Detection.** Based on Findings 1-6, we propose to expand the scope both for the detection process and detection subjects. The process includes more stages in the DL model lifecycle, including model construction, execution, and deployment. The subjects refer to state parameters during the model lifecycle, like resource usage, execution time, and loss values. This strategy aims to test more scenarios for the framework and enrich the types of framework defects detected. Specifically, researchers should focus on more subjects (e.g., resource usage) and defect types that are frequently exposed in real scenes and have severe impacts on framework users during model lifecycles to design corresponding test oracles and detect diverse defects.

Table 5. Details about Defects Detected after Optimization

| Id  | Description                                                     | Confirmed    | Fixed        | Type |
| --- | --------------------------------------------------------------- | ------------ | ------------ | ---- |
| 1   | The “Relu6” interface cannot correctly deal with “NAN” values.  | $\checkmark$ | $\times$     | F2   |
| 2   | Relu6 operator processing nan value logic error                 | $\checkmark$ | $\times$     |      |
| 3   | nn.Batchnorm2d interface outputs with nan                       | $\checkmark$ | $\times$     |      |
| 4   | Defect about the output of Conv2d interface is nan              | $\checkmark$ | $\checkmark$ |      |
| 5   | Defects in the “Add” interface and “Mul” operators of MindSpore | $\checkmark$ | $\times$     | F1   |
| 6   | nn.pad execution failed                                         | $\checkmark$ | $\checkmark$ | E1   |
| 7   | nn.Flatten operator memory allocation failure defect            | $\checkmark$ | $\checkmark$ | B1   |

### 6.2. Defect Detection after Optimization

Based on the optimization findings, we modify the settings of COMET and execute the new version on the benchmarks since COMET is the latest mutation-based testing method now. Finally, we detect seven new defects of four types, including four NAN defects (that is, the F2 type in Table 1), one resource scheduling defect (i.e., the B1 type in Table 1), one efficiency defect (i.e., the E1 type in Table 1), and one inconsistency defect (i.e., the F1 type in Table 1). All of them are confirmed by developers and three are fixed. Details about these defects are shown in Table 5 and can also be found on our website (sharelink, 2024). Next, we present three typical defect cases to show how we detect new defects.

**Case 1.** We conduct 50 mutations on VGG16 using SM and DM mutation operators to amplify data shape and dimension. During execution, the generated mutant of MindSpore encounters a memory allocation failure, while the equivalent PyTorch model can run normally. This is because the DM mutation expands the input data dimension in the backbone’s final layer of VGG16, causing execution errors in the “Pad” interface (it is inserted to ensure the correctness of the input data shape of the middle layers during mutation). Developers have confirmed that it is caused by the implementation error of the MindSpore Pad” operator on the secure memory setting.

**Case 2.** We select the GF operator and perform 100 mutations on the structure “ResNet” which is the backbone part of the model PatchCore. In the 6th generation mutation, we find that the output of the mutants has already changed to NAN for both MindSpore and PyTorch. However, when the running environment is changed from GPU v100 to GPU A100, the output changes from “NAN” to “inf”. During the reproduction process, developers discover that when running the mutant on the Ascend 910, the output becomes a normal number, and the underlying framework mechanism’s output design is incorrect.

**Case 3.** We select SM and perform 50 mutations on the “Openpose” and find that the calculation process of the MindSpore mutant after the execution is significantly slower than that of the PyTorch. After preliminary analysis, the calculation time is mainly spent on the “Flatten” operator introduced by SM. After confirmation by the developers, it is because the “Flatten” operator of MindSpore executes 45.86% slower than that of PyTorch. The reason is that the implementation of the “Flatten” operator in MindSpore lacks the necessary optimization, and the current version does not support this ability. It is confirmed by developers that it will be fixed in future versions.

## 7. Threats to Validity

**Internal Threats to Validity.** This kind of threat comes from the correctness of our manual labeling and the implementation of existing mutation-based methods. To reduce the bias introduced by the subjectivity of volunteers, six volunteers with at least one year of development experience individually label the defect reports. Besides, we adopt the $Kappa$ metric (Fleiss, 1971) metric to measure the consistency of the label results while the average value on three DL frameworks reaches 0.803, representing the high consistency among them. We further send the typical cases of each kind of HP defect to developers for further confirmation and to achieve a positive response. To investigate the real performance of existing methods, we collect the public version of baseline methods and execute them under default parameter settings without any modification.

**External Threats to Validity.** This kind of threat comes from the collected defect reports from different DL frameworks and the benchmark we used, including the DL frameworks to be tested and the DL models with relevant test data. To address this, we systematically collect data from three DL frameworks, covering all defect reports from their initial release to the present, ensuring comprehensive analysis. Besides, we adopt three popular DL frameworks as targets and collect 23 DL models that have been widely used in previous studies (12 models) or applied in real industry applications (11 models). We plan to extend more diverse DL frameworks (e.g., Jittor (Jittor, 2022)) and introduce more new kinds of DL models with different tasks (e.g., speech recognition) to validate the generality of our findings.

**Construct Threats to Validity.** This kind of threat mainly comes from the reliability of selected HP defect reports. To alleviate this threat, we adopt the specific defect tags to conduct filtering since the crawled issue reports contain noise data like questions, demands, and other reports that are not defect reports. All volunteers independently select defect tags from the three DL framework communities, after which they discuss and agree on the tags that reflect the developers’ high fix priority. The selected tags are then confirmed by developers to ensure they accurately represent the priority. Besides, the volunteers further conduct manual inspections to check whether the selected defect reports are of high priority based on the predetermined list.

## 8. Related Work

### 8.1. API-Level DL Framework Testing Methods

DL frameworks encapsulate a large number of complex functionalities into operators for users. Therefore, researchers also conduct studies on testing these framework interfaces. Based on the kinds of how to detect defects, existing methods can be divided into (1) differential testing methods, (2) metamorphic testing methods, (3) and LLM-based testing methods.

**Differential Testing Methods.** This kind of method generates new test inputs by adjusting parameter settings or data, then analyzes execution results across modes (e.g., CPU and GPU) to detect bugs. It also aligns different framework interfaces with specific parameter settings or reimplements them to ensure consistent outputs, integrating them into new test inputs for detecting bugs. Deng et al. (Deng et al., 2022) test those framework interfaces with high input/output parameter similarity by automatically inferring their relationships based on the semantics and then analyzing the consistency of the execution state of interfaces. Yang et al. (Yang et al., 2023) focus on testing those interfaces related to automatic differential calculation. They abstract such interfaces as the functions for processing tensors and then compare the accuracy of their gradient calculation results to detect bugs. Wei et al. (Wei et al., 2022) propose Freefuzz, which mines the input of the framework interface from technical communities and wild code fragments. Then, it mutates the collected original input and tests the target framework interface by checking the consistency between the CPU execution result and that of the GPU. Zhang et al. (Zhang et al., 2021b) propose Predoo, a DL operator accuracy testing method that mutates the test input of DL operators to extend the numerical accuracy to maximize the detection of accuracy errors in DL frameworks across CPU and GPU. Duo (Zhang et al., 2021a) optimizes test input generation and testing with two mutation methods and strategic algorithms. It combines differential and fuzz testing, using nine mutation operators to evaluate DL framework interfaces on TensorFlow, PyTorch, MNN, and MXNet for detecting bugs.

**Metamorphic Testing Methods.** These methods (Wang et al., 2022; Ding et al., 2017; Chen et al., 2024) analyze individual framework interfaces to design metamorphic relations (MRs) that constrain generated test inputs, focusing on parameter settings and inputs to detect bugs within a single framework. Wang et al. (Wang et al., 2022) proposed EAGLE, which generates equivalent test inputs based on 16 equivalent rules for framework interfaces, and then detects bugs by analyzing the consistency of the execution results between equivalent test inputs. Chen et al. (Chen et al., 2024) proposed Meta, a framework interface testing method, which can efficiently detect interface implementation errors and accuracy bugs guided with 18 MRs designed for modifying interface parameters and input tensors. Ding et al. (Ding et al., 2017) proposed 11 MRs related to data transformation from the train/validation/test set. The MRs require that the classification accuracy of DL models remain consistent after training or inference using the modified data.

**LLM-Based Testing Methods.** With the rapid development of large language models (LLM), researchers also have attempted to apply LLMs (Deng et al., 2023a; Deng et al., 2023b) for generating new test inputs. Deng et al. (Deng et al., 2023a) propose the first LLM-based testing method, TitanFuzz. It produces the test cases and then mutates them based on the generative-style and infill-style prompts to LLMs, respectively. Lately, they find that TitanFuzz tends to generate test cases that are already existing and cannot explore newer state space. To solve this, Deng et al. (Deng et al., 2023b) subsequently proposed FuzzGPT, which adopts prompt or fine-tuning to make LLMs learn from historical test inputs automatically.

Compared with the model-level testing methods, the above API-level testing methods focus on testing single framework interfaces, including the data, parameter setting of interfaces. They can thoroughly analyze the execution behaviours of single interfaces while ignore the combinations of multiple interfaces, thus failing to detect defects exposed in the interactions between interfaces.

### 8.2. Empirical Studies On DL Framework Bugs

Framework users often report issues to communities, including the defect reports and technical questions. Some researchers (Chen et al., 2022; Jia et al., 2021; Makkouk et al., 2022a) mine the data from different communities to conclude findings for optimize DL frameworks.

Some researchers summarize the symptoms, root causes, and repair patterns of framework defects to provide suggestions for investigating the defects (Chen et al., 2022; Jia et al., 2021; Makkouk et al., 2022a). They often mine the framework community’s defect reports and technical blogs for their study. Chen et al. (Chen et al., 2022) identify 800 typical defects from 4 popular DL frameworks. Then they analyze their common features and provide important references for DL framework defect repair. Li et al. (Jia et al., 2021) collect defect reports from TensorFlow and analyze their distribution in real DL applications. Then they give guidance for the detection and localization of common framework defects. Tarek Makkouk et al. (Makkouk et al., 2022a) focus on performance defects closely correlated to immediate feedback tasks and explore factors that affect the execution cost.

Besides, researchers also reproduce the triggering conditions of defect reports from communities to analyze their internal causes and propagation processes, thus designing specific detection methods for different kinds of defects. Tambon et al. (Tambon et al., 2024) conducts empirical research on “silent” defects on Keras and TensorFlow, which are difficult for detection and causes more concealed damage since it displaies no error messages and may not lead to crashing or hanging. Makkouk et al. (Makkouk et al., 2022b) focus on performance defects closely related to real-time feedback tasks (e.g., autonomous driving) in DL frameworks. They collect performance defect reports of PyTorch and TensorFlow and then explore the factors that affect the computational execution cost. Zhang et al. (Zhang et al., 2020b) focus on the defects that cause DL applications (e.g., medical diagnosis systems) to crash after long term execution, analyze their distribution and root causes, and provide directions for repairing such defects.

Prior work aims to provide suggestions for detecting and repairing defects by investigating the symptoms, root causes, and characteristics of framework defects. In contrast, we focus on evaluating the defect detection ability of mutation-based testing methods and factors affecting their performance by analyzing the defects detected by existing mutation-based testing methods. Besides, we further propose a new defect taxonomy from the perspective of the developers’ fixing priority on defects and then provide feasible optimization suggestions, which can detect seven defects of four new types that existing methods cannot detect.

## 9. Conclusion

This paper studies the status of DL frameworks. Using this benchmark, we built a more practical benchmark based on developers’ ratings and identified the limitations of existing methods. Through our analysis, we propose further optimizations, which can be achieved by: (1) design new mutation operators that can simulate the real practice of users; (2) enhance the mutation constraints for generating more mutants that are more common in real scenes; (3) detect more types of defects by analyzing more tasks such as model training and focusing on more subjects like efficiency, performance of models, and GPU/CPU management.

## acknowlegement

This work is supported partially by the National Natural Science Foundation of China (62372228), the Fundamental Research Funds for the Central Universities (14380029), and the Open Project of State Key Laboratory for Novel Software Technology at Nanjing University under (Grant No. KFKT2024B21).

## References

- Andrieu et al. (2003) Christophe Andrieu, Nando De Freitas, Arnaud Doucet, and Michael I Jordan. 2003. An introduction to MCMC for machine learning. _Machine learning_ 50 (2003), 5–43.
- Arora et al. (2016) Vinay Arora, Rajesh Kumar Bhatia, and Maninder Pal Singh. 2016. A systematic review of approaches for testing concurrent programs. _Concurrency and Computation: Practice and Experience_ 28 (2016), 1572 – 1611. `https://api.semanticscholar.org/CorpusID:45879522`
- Bennetts and Lewin (1971) RG Bennetts and DW Lewin. 1971. Fault diagnosis of digital systems-a review. _Computer_ 4, 4 (1971), 12–20.
- Chen et al. (2015) Chenyi Chen, Ari Seff, Alain Kornhauser, and Jianxiong Xiao. 2015. Deepdriving: Learning affordance for direct perception in autonomous driving. In _Proceedings of the IEEE international conference on computer vision_. 2722–2730.
- Chen et al. (2019a) Junjie Chen, Xiaoting He, Qingwei Lin, Yong Xu, Hongyu Zhang, Dan Hao, Feng Gao, Zhangwei Xu, Yingnong Dang, and Dongmei Zhang. 2019a. An empirical investigation of incident triage for online service systems. In _2019 IEEE/ACM 41st International Conference on Software Engineering: Software Engineering in Practice (ICSE-SEIP)_. IEEE, 111–120.
- Chen et al. (2019b) Junjie Chen, Xiaoting He, Qingwei Lin, Hongyu Zhang, Dan Hao, Feng Gao, Zhangwei Xu, Yingnong Dang, and Dongmei Zhang. 2019b. Continuous incident triage for large-scale online service systems. In _2019 34th IEEE/ACM International Conference on Automated Software Engineering (ASE)_. IEEE, 364–375.
- Chen et al. (2024) Jinyin Chen, Chengyu Jia, Yunjie Yan, Jie Ge, Haibin Zheng, and Yao Cheng. 2024. A Miss Is as Good as A Mile: Metamorphic Testing for Deep Learning Operators. _Proceedings of the ACM on Software Engineering_ 1, FSE (2024), 2005–2027.
- Chen et al. (2022) Junjie Chen, Yihua Liang, Qingchao Shen, and Jiajun Jiang. 2022. Toward Understanding Deep Learning Framework Bugs. _ACM Transactions on Software Engineering and Methodology_ (2022). `https://api.semanticscholar.org/CorpusID:247315490`
- Chen et al. (2016) Yuting Chen, Ting Su, Chengnian Sun, Zhendong Su, and Jianjun Zhao. 2016. Coverage-directed differential testing of JVM implementations. _Proceedings of the 37th ACM SIGPLAN Conference on Programming Language Design and Implementation_ (2016). `https://api.semanticscholar.org/CorpusID:1335572`
- Coulom (2006) Rémi Coulom. 2006. Efficient Selectivity and Backup Operators in Monte-Carlo Tree Search. In _Computers and Games_. `https://api.semanticscholar.org/CorpusID:16724115`
- DeMillo et al. (1978) Richard A. DeMillo, Richard J. Lipton, and Frederick G. Sayward. 1978. Hints on Test Data Selection: Help for the Practicing Programmer. _Computer_ 11 (1978), 34–41. `https://api.semanticscholar.org/CorpusID:342522`
- Deng et al. (2023a) Yinlin Deng, Chunqiu Steven Xia, Haoran Peng, Chenyuan Yang, and Lingming Zhang. 2023a. Large language models are zero-shot fuzzers: Fuzzing deep-learning libraries via large language models. In _Proceedings of the 32nd ACM SIGSOFT international symposium on software testing and analysis_. 423–435.
- Deng et al. (2023b) Yinlin Deng, Chunqiu Steven Xia, Chenyuan Yang, Shizhuo Dylan Zhang, Shujing Yang, and Lingming Zhang. 2023b. Large language models are edge-case fuzzers: Testing deep learning libraries via fuzzgpt. _arXiv preprint arXiv:2304.02014_ (2023).
- Deng et al. (2022) Yinlin Deng, Chenyuan Yang, Anjiang Wei, and Lingming Zhang. 2022. Fuzzing deep-learning libraries via automated relational API inference. _Proceedings of the 30th ACM Joint European Software Engineering Conference and Symposium on the Foundations of Software Engineering_ (2022). `https://api.semanticscholar.org/CorpusID:250451527`
- Ding et al. (2017) Junhua Ding, Xiaojun Kang, and Xin-Hua Hu. 2017. Validating a deep learning framework by metamorphic testing. In _2017 IEEE/ACM 2nd International Workshop on Metamorphic Testing (MET)_. IEEE, 28–34.
- Feng et al. (2021) Xiaotao Feng, Ruoxi Sun, Xiaogang Zhu, Minghui Xue, Sheng Wen, Dongxi Liu, Surya Nepal, and Yang Xiang. 2021. Snipuzz: Black-box Fuzzing of IoT Firmware via Message Snippet Inference. _Proceedings of the 2021 ACM SIGSAC Conference on Computer and Communications Security_ (2021). `https://api.semanticscholar.org/CorpusID:234469655`
- Fioraldi et al. (2020) Andrea Fioraldi, Dominik Christian Maier, Heiko Eißfeldt, and Marc Heuse. 2020. AFL++ : Combining Incremental Steps of Fuzzing Research. In _WOOT @ USENIX Security Symposium_. `https://api.semanticscholar.org/CorpusID:221178641`
- Fleiss (1971) Joseph L Fleiss. 1971. Measuring nominal scale agreement among many raters. _Psychological bulletin_ 76, 5 (1971), 378.
- Gu et al. (2022) Jiazhen Gu, Xuchuan Luo, Yangfan Zhou, and Xin Wang. 2022. Muffin: Testing deep learning libraries via neural architecture fuzzing. In _Proceedings of the 44th International Conference on Software Engineering_. 1418–1430.
- Guo et al. (2020) Qianyu Guo, Xiaofei Xie, Yi Li, Xiaoyu Zhang, Yang Liu, Xiaohong Li, and Chao Shen. 2020. Audee: Automated testing for deep learning frameworks. In _Proceedings of the 35th IEEE/ACM International Conference on Automated Software Engineering_. 486–498.
- Habibi and Mirian-Hosseinabadi (2015) Elahe Habibi and Seyed-Hassan Mirian-Hosseinabadi. 2015. Event-driven web application testing based on model-based mutation testing. _Inf. Softw. Technol._ 67 (2015), 159–179. `https://api.semanticscholar.org/CorpusID:39301616`
- Han et al. (2020) Junxiao Han, Emad Shihab, Zhiyuan Wan, Shuiguang Deng, and Xin Xia. 2020. What do Programmers Discuss about Deep Learning Frameworks. _Empirical Software Engineering_ 25 (2020), 2694 – 2747. `https://api.semanticscholar.org/CorpusID:208522886`
- Hu et al. (2019) Qiang Hu, Lei Ma, Xiaofei Xie, Bing Yu, Yang Liu, and Jianjun Zhao. 2019. Deepmutation++: A mutation testing framework for deep learning systems. In _2019 34th IEEE/ACM International Conference on Automated Software Engineering (ASE)_. IEEE, 1158–1161.
- Humbatova et al. (2021) Nargiz Humbatova, Gunel Jahangirova, and Paolo Tonella. 2021. Deepcrime: mutation testing of deep learning systems based on real faults. In _Proceedings of the 30th ACM SIGSOFT International Symposium on Software Testing and Analysis_. 67–78.
- Ian et al. (2017) Goodfellow Ian, Bengio Yoshua, and Courville Aaron. 2017. Deep learning: Adaptive computation and machine learning.
- Jia et al. (2021) Li Jia, Hao Zhong, Xiaoyin Wang, Linpeng Huang, and Xuansheng Lu. 2021. The symptoms, causes, and repairs of bugs inside a deep learning library. _Journal of Systems and Software_ 177 (2021), 110935.
- Jittor (2022) Jittor Accessed: 2022. Jittor. `https://cg.cs.tsinghua.edu.cn/jittor/`.
- LeCun et al. (2015) Yann LeCun, Yoshua Bengio, and Geoffrey Hinton. 2015. Deep learning. _nature_ 521, 7553 (2015), 436–444.
- Li et al. (2022) Junqiang Li, Senyi Li, Jiawei Wu, Long Luo, Yang Bai, and Hongfang Yu. 2022. MMOS: Multi-Staged Mutation Operator Scheduling for Deep Learning Library Testing. In _GLOBECOM 2022-2022 IEEE Global Communications Conference_. IEEE, 6103–6108.
- Li et al. (2023) Meiziniu Li, Jialun Cao, Yongqiang Tian, Tsz On Li, Ming Wen*, and Shing-Chi Cheung*. 2023. COMET: Coverage-guided Model Generation For Deep Learning Library Testing. _ACM Transactions on Software Engineering and Methodology_ (2023).
- Li et al. (2019) Xia Li, Wei Li, Yuqun Zhang, and Lingming Zhang. 2019. Deepfl: Integrating multiple fault diagnosis dimensions for deep fault localization. In _Proceedings of the 28th ACM SIGSOFT International Symposium on Software Testing and Analysis_. 169–180.
- Liu et al. (2023a) Jiawei Liu, Yuheng Huang, Zhijie Wang, Lei Ma, Chunrong Fang, Mingzheng Gu, Xufan Zhang, and Zhenyu Chen. 2023a. Generation-based Differential Fuzzing for Deep Learning Libraries. _ACM Transactions on Software Engineering and Methodology_ 33, 2 (2023), 1–28.
- Liu et al. (2023b) Jiawei Liu, Jinjun Peng, Yuyao Wang, and Lingming Zhang. 2023b. Neuri: Diversifying dnn generation via inductive rule inference. _arXiv preprint arXiv:2302.02261_ (2023).
- Luo et al. (2021) Weisi Luo, Dong Chai, Xiaoyue Ruan, Jiang Wang, Chunrong Fang, and Zhenyu Chen. 2021. Graph-based fuzz testing for deep learning inference engines. In _2021 IEEE/ACM 43rd International Conference on Software Engineering (ICSE)_. IEEE, 288–299.
- Ma et al. (2018) Lei Ma, Fuyuan Zhang, Jiyuan Sun, Minhui Xue, Bo Li, Felix Juefei-Xu, Chao Xie, Li Li, Yang Liu, Jianjun Zhao, et al. 2018. Deepmutation: Mutation testing of deep learning systems. In _2018 IEEE 29th international symposium on software reliability engineering (ISSRE)_. IEEE, 100–111.
- Makkouk et al. (2022a) Tarek Makkouk, Dong Jae Kim, and Tse-Hsun Peter Chen. 2022a. An Empirical Study on Performance Bugs in Deep Learning Frameworks. _2022 IEEE International Conference on Software Maintenance and Evolution (ICSME)_ (2022), 35–46. `https://api.semanticscholar.org/CorpusID:254903881`
- Makkouk et al. (2022b) Tarek Makkouk, Dong Jae Kim, and Tse-Hsun Peter Chen. 2022b. An empirical study on performance bugs in deep learning frameworks. In _2022 ieee international conference on software maintenance and evolution (icsme)_. IEEE, 35–46.
- MindSpore (2020) MindSpore Accessed: 2020. MindSpore. `https://www.mindspore.cn/`.
- MindSporeDfect (2020) MindSporeDfect Accessed: 2020. MindSpore issue report. `https://gitee.com/mindspore/mindspore/issues`.
- Obermeyer and Emanuel (2016) Ziad Obermeyer and Ezekiel J Emanuel. 2016. Predicting the future—big data, machine learning, and clinical medicine. _The New England journal of medicine_ 375, 13 (2016), 1216.
- ONNX (2019) ONNX Accessed: 2019. ONNX. `https://onnx.ai/`.
- Padhye et al. (2018) Rohan Padhye, Caroline Lemieux, Koushik Sen, Mike Papadakis, and Yves Le Traon. 2018. Semantic fuzzing with zest. _Proceedings of the 28th ACM SIGSOFT International Symposium on Software Testing and Analysis_ (2018). `https://api.semanticscholar.org/CorpusID:143423391`
- Park et al. (2023) Leo Hyun Park, Soochang Chung, Jaeuk Kim, and Taekyoung Kwon. 2023. GradFuzz: Fuzzing deep neural networks with gradient vector coverage for adversarial examples. _Neurocomputing_ 522 (2023), 165–180.
- Pham et al. (2019) Hung Viet Pham, Thibaud Lutellier, Weizhen Qi, and Lin Tan. 2019. CRADLE: cross-backend validation to detect and localize bugs in deep learning libraries. In _2019 IEEE/ACM 41st International Conference on Software Engineering (ICSE)_. IEEE, 1027–1038.
- PyTorch (2019) PyTorch Accessed: 2019. Pytorch. `https://pytorch.org/`.
- PytorchDefect (2018) PytorchDefect Accessed: 2018. PyTorch issue report. `https://github.com/pytorch/pytorch/issues`.
- sharelink (2024) sharelink Accessed: 2024. Data Avaiable. `https://github.com/icse2024DLFrameworkempirical/icse2024DLFrameworkempirical`.
- Tambon et al. (2021) Florian Tambon, Amin Nikanjam, Le An, Foutse Khomh, and Giuliano Antoniol. 2021. Silent Bugs in Deep Learning Frameworks: An Empirical Study of Keras and TensorFlow. _ArXiv_ abs/2112.13314 (2021). `https://api.semanticscholar.org/CorpusID:245502137`
- Tambon et al. (2024) Florian Tambon, Amin Nikanjam, Le An, Foutse Khomh, and Giuliano Antoniol. 2024. Silent bugs in deep learning frameworks: an empirical study of keras and tensorflow. _Empirical Software Engineering_ 29, 1 (2024), 10.
- Tensorflow (2019) Tensorflow Accessed: 2019. Tensorflow. `https://www.tensorflow.org/`.
- TensorFlowDefect (2016) TensorFlowDefect Accessed: 2016. TensorFlow issue report. `https://github.com/tensorflow/tensorflow/issues`.
- teslanews (2023) teslanews Accessed: 2023. teslanews. `https://www.tesladeaths.com/`.
- Wang et al. (2022) Jiannan Wang, Thibaud Lutellier, Shangshu Qian, Hung Viet Pham, and Lin Tan. 2022. EAGLE: creating equivalent graphs to test deep learning libraries. In _Proceedings of the 44th International Conference on Software Engineering_. 798–810.
- Wang et al. (2020) Zan Wang, Ming Yan, Junjie Chen, Shuang Liu, and Dongdi Zhang. 2020. Deep learning library testing via effective model generation. In _Proceedings of the 28th ACM Joint Meeting on European Software Engineering Conference and Symposium on the Foundations of Software Engineering_. 788–799.
- Wei et al. (2022) Anjiang Wei, Y. Deng, Chenyuan Yang, and Lingming Zhang. 2022. Free Lunch for Testing: Fuzzing Deep-Learning Libraries from Open Source. _2022 IEEE/ACM 44th International Conference on Software Engineering (ICSE)_ (2022), 995–1007. `https://api.semanticscholar.org/CorpusID:246016475`
- Xie et al. (2021) Danning Xie, Yitong Li, Mijung Kim, Hung Viet Pham, Lin Tan, X. Zhang, and Michael W. Godfrey. 2021. Leveraging Documentation to Test Deep Learning Library Functions. _ArXiv_ abs/2109.01002 (2021). `https://api.semanticscholar.org/CorpusID:237386423`
- Yan et al. (2021) Ming Yan, Junjie Chen, X. Zhang, Lin Tan, Gang Wang, and Zan Wang. 2021. Exposing numerical bugs in deep learning via gradient back-propagation. _Proceedings of the 29th ACM Joint Meeting on European Software Engineering Conference and Symposium on the Foundations of Software Engineering_ (2021). `https://api.semanticscholar.org/CorpusID:237205524`
- Yang et al. (2023) Chenyuan Yang, Yinlin Deng, Jiayi Yao, Yuxing Tu, Hanchi Li, and Lingming Zhang. 2023. Fuzzing Automatic Differentiation in Deep-Learning Libraries. _2023 IEEE/ACM 45th International Conference on Software Engineering (ICSE)_ (2023), 1174–1186. `https://api.semanticscholar.org/CorpusID:256697147`
- Zhang et al. (2020a) Ru Zhang, Wencong Xiao, Hongyu Zhang, Yu Liu, Haoxiang Lin, and Mao Yang. 2020a. An Empirical Study on Program Failures of Deep Learning Jobs. _2020 IEEE/ACM 42nd International Conference on Software Engineering (ICSE)_ (2020), 1159–1170. `https://api.semanticscholar.org/CorpusID:213222025`
- Zhang et al. (2020b) Ru Zhang, Wencong Xiao, Hongyu Zhang, Yu Liu, Haoxiang Lin, and Mao Yang. 2020b. An empirical study on program failures of deep learning jobs. In _Proceedings of the ACM/IEEE 42nd international conference on software engineering_. 1159–1170.
- Zhang et al. (2021a) Xufan Zhang, Jiawei Liu, Ning Sun, Chunrong Fang, Jia Liu, Jiang Wang, Dong Chai, and Zhenyu Chen. 2021a. Duo: Differential fuzzing for deep learning operators. _IEEE Transactions on Reliability_ 70, 4 (2021), 1671–1685.
- Zhang et al. (2021b) Xufan Zhang, Ning Sun, Chunrong Fang, Jiawei Liu, Jia Liu, Dong Chai, Jiang Wang, and Zhenyu Chen. 2021b. Predoo: precision testing of deep learning operators. In _Proceedings of the 30th ACM SIGSOFT International Symposium on Software Testing and Analysis_. 400–412.
- Zhang et al. (2019) Xu Zhang, Yong Xu, Qingwei Lin, Bo Qiao, Hongyu Zhang, Yingnong Dang, Chunyu Xie, Xinsheng Yang, Qian Cheng, Ze Li, et al. 2019. Robust log-based anomaly detection on unstable log data. In _Proceedings of the 2019 27th ACM Joint Meeting on European Software Engineering Conference and Symposium on the Foundations of Software Engineering_. 807–817.
- Zou et al. (2023) Yinglong Zou, Haofeng Sun, Chunrong Fang, Jiawei Liu, and Zhenping Zhang. 2023. Deep learning framework testing via hierarchical and heuristic model generation. _Journal of Systems and Software_ 201 (2023), 111681.
