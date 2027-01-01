# MoCo: Fuzzing Deep Learning Libraries via Assembling Code

> **Paper metadata**
>
> - **Authors:** Pin Ji, Yang Feng, Duo Wu, Lingyue Yan, Penglin Chen, Jia Liu, Zhihong Zhao
> - **Published:** 2025-02; first posted to arXiv 2024-05-13
> - **Venue:** IEEE Transactions on Software Engineering
> - **Identifier:** `DOI 10.1109/tse.2024.3509975; arXiv:2405.07744v1`
> - **Source URL:** https://doi.org/10.1109/tse.2024.3509975
> - **Edition:** doi:10.1109/tse.2024.3509975+arxiv:2405.07744v1
> - **Ingest source:** `README/Papers/pdfs/2025-ji-moco-fuzzing-deep-learning-libraries-assembling.pdf`
> - **PDF SHA-256:** `1e003633ea2ce58b776f6b891179f98aef7cf8d5ada689d22c32296c830028bf`
> - **HTML SHA-256:** `8e5ec5b4e783104a1c31fadf0416f62ab3f117ec41d440aa91c2d0587752a01c`
> - **Evidence Digest:** `eef25254fad68089628b2e2b0aa78b53380a9f2340596adfc0cecb2ca3da18d3`
> - **Ingested:** 2027-01-01
> - **Transcription method:** arxiv-html-to-md.py (exact-version HTML5 AST, gated by check-cleanup.py --mode pdf-html --html-source)

## Related repository material

- **Papers:** [DocTer: Documentation Guided Fuzzing for Testing Deep Learning API Functions](./2021-xie-docter-documentation-guided-fuzzing-testing-deep.md) — cited in references (DOI 10.1145/3533767.3534220)

- **Plan & brief:** [Plan 002 — Verification pipeline](../Plans/002-verification-pipeline-and-ergonomics-plan.md) · [Research brief](../Guides/.briefs/inference-verification-methodology-find-papers-brief.md) — this search collected the paper for its kernel, scheduler or measurement verification method.

---

## Abstract

The rapidly developing deep learning (DL) techniques have been applied in software systems with various application scenarios. However, they could also pose new safety threats with potentially serious consequences, especially in safety-critical domains. While researchers are focusing on how to test DL models or domain-specific DL applications, only a little attention has been paid to testing DL libraries. DL libraries serve as the underlying foundation for DL systems, and bugs in them can have unpredictable impacts that directly affect the behaviors of DL systems. Previous research on fuzzing DL libraries still has limitations in the diversity of test inputs, the construction of test oracles, and the precision of detection. In this paper, we propose `MoCo`, a novel fuzzing testing method for DL libraries via assembling code. The seed tests used by `MoCo` are code files that implement DL models, including constructing, training, and evaluating DL models in the most common real-world user scenarios. `MoCo` first disassembles the seed code file to obtain the template and code blocks, and then employs code block mutation operators (e.g., API replacement, random generation, and boundary checking) to generate more new code blocks adapted to the template. By inserting context-appropriate code blocks into the template step by step, `MoCo` can generate a tree of code files with intergenerational relations. According to the derivation relations in this tree and the applied mutation operators, we construct the test oracle based on the execution state consistency. Since the granularity of code assembly and mutation is controlled rather than randomly divergent, we can quickly pinpoint the lines of code where the bugs are located and the corresponding triggering conditions. We conduct a comprehensive experiment to evaluate the efficiency and effectiveness of `MoCo` using three widely-used DL libraries (i.e., TensorFlow, PyTorch, and Jittor). During the experiment, `MoCo` detects 64 new bugs of four types in three DL libraries, where 51 bugs have been confirmed, and 13 bugs have been fixed by developers. The experimental results demonstrate that `MoCo` is capable of generating high-quality tests and detecting different types of bugs, which helps developers improve the reliability of DL libraries.

###### Index Terms:

Deep learning libraries, Deep learning testing, Bug detection, Fuzzing

## I Introduction

Nowadays, increasingly mature DL techniques have been applied to various types of software systems, and these DL systems have been used in safety and security critical application scenarios, such as autonomous driving [1], intelligent security systems [2], and surgical robots [3]. Typically, DL libraries are the basis for building DL systems, making it easier and more efficient to design, train, and deploy their core components—DL models. However, DL libraries are essentially software systems. They may suffer from software defects that result in serious consequences, such as models producing incorrect predictions, security vulnerabilities in the system, and leakage of private data.

To date, some model-level and API-level DL library testing methods have been proposed. The model-level methods generate new DL models as test inputs, while the API-level methods generate new calling codes about a single or pair of APIs. Both LEMON [4] and Muffin [5] represent model-level methods that detect bugs by comparing the outputs or the computational processes of generated DL models. They differ in that LEMON generates new DL models by adding or removing layers of the seed model and changing the value of the weight, and Muffin relies on a randomly generated abstract structure to select the appropriate layers for creating new DL models. For API-level methods, Wei et al. propose an API-level method, FreeFuzz [6], which extracts information from official documents and open-source code to identify common parameter settings and constraint rules. Deng et al. propose DeepREL, which infers relational APIs and compares their output values or execution states in order to identify inconsistencies [7]. The experimental results show that FreeFuzz and DeepREL perform well in testing TensorFlow and PyTorch.

Despite the promising progress, existing DL library fuzzing technologies still have the following limitations. First, the test input generation requires further improvement. The structures of the seed models or the abstract model structures greatly limit model-level methods. For example, LEMON can only add or remove existing layers of the seed model. Hence, the structure of the seed model limits the number of APIs tested and the number of generated models. Muffin restricts the available layer types for model construction to ensure the validity of the generated models. For API-level methods, the granularity of fuzzing is either a single API or a pair of APIs. The code they generated lacks the common context of the tested API and cannot closely resemble real application scenarios for DL libraries. Second, the reliability of the test oracle needs further exploration. Most current testing technologies perform cross-library or cross-API differential testing to address the test oracle problem. However, the implementation of difference testing presupposes that the DL libraries under test use the same front-end (e.g., Keras), and relational APIs have similar behaviors, resulting in limited libraries and APIs for adaptation. They also often share code logic (which may contain similar bugs) that make differential testing ineffective [6]. Furthermore, only a few existing studies have reported the false positive rate of the proposed methods. Therefore, the time to verify the testing results and locate bugs is unpredictable.

To alleviate the limitations mentioned above, we propose `MoCo`, a novel DL library fuzzing testing method via assembling code. `MoCo` employs the code files for implementing DL models as seed tests, which are easier to modify and contain complete and rich semantics compared to both DL models and the calling code of API. `MoCo` first disassembles the seed into the template and multiple code blocks and then applies a series of code block mutation operators (e.g., API replacement, boundary checking, and random generation) to generate more context-appropriate code blocks. After that, `MoCo` inserts them into the corresponding slots of the original code block in the template to ultimately produce a tree of code files for implementing various DL models. Based on the derivation relations in the tree and the mutation operators used, we define execution state consistency as the metamorphic relation for solving the test oracle problem. The execution states consistency relation means that, guided by the derivation template, the execution state of the newly generated code file should be consistent with that of the inserted code block. Once a node in the code file tree violates this relation, we can quickly locate the line of code that may contain bugs and corresponding triggering conditions according to the derivation relation and the mutated portion.

To validate `MoCo`, we experiment with three widely-used DL libraries, i.e., TensorFlow [8], PyTorch [9] , and Jittor [10]. We select 9 code files for building different DL models as seed tests, which cover RNN (Recurrent Neural Network) and CNN (Convolutional Neural Network) models with various parameter sizes. In total, `MoCo` detects 64 new bugs in the new stable versions of three DL libraries. To date, we have submitted these bugs to the developers of each DL library, 51 of which have been confirmed and 13 of which have been fixed by developers. The experimental results demonstrate that `MoCo` has excellent testing efficiency and effectiveness. Compared with existing model-level methods, `MoCo` can make full use of existing seed tests to cover more APIs and lines of code under test. Compared with existing API-level methods, `MoCo` can report bugs with higher precision by constructing a more reliable test oracle. In addition, due to the feature of code assembly, `MoCo` allows developers to locate bugs and identify the triggering conditions quickly. The main contributions of this paper can be summarized as follows:

1. 1.

**Method.** We propose `MoCo`, a novel DL library fuzzing testing method via assembling code. `MoCo` can generate a tree of code files from one seed and detect bugs in DL libraries based on derivation relations. 2. 2.

**Tool.** We implement the proposed method in an open-source tool [11]. This tool can fully tap the potential of seed tests to solve existing challenges and assist developers in effectively and efficiently improving the reliability of various types of DL libraries. 3. 3.

**Study.** We conduct a comprehensive experiment to evaluate `MoCo`. The experimental results demonstrate that `MoCo` detects 64 new bugs in the stable version of three DL libraries in total, 51 of which have been confirmed and 13 of which have been fixed by developers.

## II Background

### II-A _Deep Learning Model_

A DL model is composed of many layers, each containing multiple neurons. A neuron is the individual computing unit within the model, applying an activation function to its input and passing the result to other connected neurons. A DL model has at least three layers: an input layer, an output layer, and one or more hidden layers [12]. Each neuron in a layer has direct connections to neurons in the next layer. Each connection is bound to a weight parameter that represents the strength of the connection between neurons, learned from the training set given by the developers [4]. While the settings of the input and output layers are often related to the inputs and outputs of the selected dataset, the hidden layers are the focus of developers when designing their models. Typically, developers design appropriate model structures based on actual requirements. For example, Convolutional Neural Networks (CNNs) extract features that focus more on local areas and have parameter-sharing characteristics that can greatly reduce computation costs, making them commonly used in image processing applications [13]. Recurrent Neural Networks (RNNs) have memory capabilities and are often used for sequential feature learning, such as speech recognition and machine translation [14]. Long-Short-Term Memory (LSTM) networks can retain important information from long sequences while ignoring irrelevant information, solving the gradient vanishing and exploding problems of RNNs and providing further performance improvements in various application scenarios [15]. The application of the DL model has greatly improved the advanced levels of speech recognition, computer vision, natural language processing, and other fields [16].

### II-B _Deep Learning Libraries_

DL libraries have emerged as indispensable tools in artificial intelligence, enabling researchers and practitioners to implement and explore complex neural network architectures efficiently. A DL library typically offers a wide range of predefined layers, activation functions [17], various optimization algorithms [18, 19], and loss functions [20], allowing developers to construct and customize DL models quickly. The research and industrial communities have developed and maintained numerous DL libraries. Well-known libraries include TensorFlow [21], PyTorch [22], and Jittor [23], which have gained widespread adoption and support due to their flexibility, scalability, and extensive community contributions.

Fig. 1: The architecture of DL library (TensorFlow)

We use TensorFlow as an example to illustrate the architecture of DL libraries in Figure 1. The system architecture of TensorFlow is delineated by its C API, partitioning the entire system into two subsystems: the front end and the back end. The front-end subsystem encompasses the programming model for constructing the computational graph. The back-end subsystem provides the running environment for executing the computational graph. The most common application scenario for developers to leverage the various APIs provided by DL libraries is to implement a DL model, which includes model construction, dataset loading, model training, and model inference. During the model construction, developers can easily specify the types and shapes of the input layer, hidden layers, and output layer by invoking the APIs. Therefore, the quality of code related to model implementation in DL libraries is crucial for the performance of DL systems.

## III Approach

This section introduces the design and implementation of `MoCo`, which aims to detect bugs in DL libraries by assembling code. Figure 2 presents the overview of `MoCo`. `MoCo` first disassembles the seed code file for implementing the DL model into the initial template and original code blocks. Then, `MoCo` employs three code block mutation operators (i.e., API replacement, random generation, and boundary checking) to generate more context-sensitive code blocks and generates the code derivation tree via assembling code. Finally, `MoCo` sequentially confirms the execution state of each node and identifies the code block where the bug is located according to the derivation relation and the mutation portion.

### III-A _The Design Of_`MoCo`

Currently, there are two challenges in DL library testing: (1) lack of valid test inputs that cover more input space to trigger bugs and (2) lack of test oracles to reveal the bugs in DL libraries. To address these challenges, we propose `MoCo`, a novel fuzzing testing approach for DL libraries. The key idea of `MoCo` is to regard the seed code file as consisting of unchangeable skeleton code and multiple changeable code blocks related to specific requirements. The skeleton code is bare-bones but fully functional code containing all crucial elements, while the code blocks are used to enrich the semantics of the code file, and omitting them cannot affect the semantics and syntax correctness of the code file. Therefore, new code files can be generated by adding, deleting, and modifying the code blocks. Obviously, whether the newly generated code files can be executed properly is closely related to whether the inserted or modified code blocks are contextually and semantically syntactically correct. In this paper, we select the code files that implement the DL models as the seed tests. Implementing the DL model is the most common application scenario of DL libraries, so the APIs involved are the most widely used and important. The potential bugs in these APIs can cause a huge negative impact on DL systems. To address the lack of valid test inputs, we design code disassembly and assembly methods and multiple suitable code mutation operators to improve the coverage of the input space. According to the derivation relation generated by mutating code blocks and assembling code, `MoCo` can easily solve the test oracle absence to achieve the detection and the location of bugs.

Fig. 2: The Overview of `MoCo`

#### III-A1 Code Disassembly

Based on the functional requirements for implementing DL models and the specific usages of DL libraries, we design a code disassembly method $\mathbf{D}$ for the code files that implement the DL models. The above code files consist of three parts: model construction, model training, and model evaluation. This method disassembles the runnable code file into an initial template $t_{0}$ that guides the generation of new code files and a set of code blocks $B_{0}$ that can be inserted into the template without affecting the semantic and syntactic correctness. Figure 3 shows the input and outputs of the code disassembly method.

Fig. 3: The process of code disassembly

We define the initial template $t_{0}$ as the foundation for subsequent code assembly, consisting of the construction code corresponding to the input and output layers, slots where the code block can be inserted, and basic code for model training and validation. Therefore, the initial template for restricting the most basic context can be considered as derived from determining the suitable positions as slots in the skeleton code. Further, we define the code block $b$ as the assembly component, and the content is retrieved from the construction code corresponding to one hidden layer in the model construction. The code block retains rich semantic information about the original code, including API names and parameter values. Together with the template, code blocks provide a basis and guidelines for subsequent code derivation to ensure the validity of the generated tests. Given the seed code file $\mathbf{C}$, the code disassembly process can be formulated as:

$$
\mathbf{C}\stackrel{{\scriptstyle\mathbf{D}}}{{\longrightarrow}}t_{0},\mathbb{B}=\left\{b_{1},b_{2},\ldots,b_{n}\right\}
$$

#### III-A2 Code Derivation

After disassembling code, we can obtain the initial template $t_{0}$, a set of original code blocks $\mathbb{B}$. We define code assembly as the insertion of a code block into the corresponding slot of the initial template $t_{0}$ to generate a new code file. To improve the test adequacy, we design three code block mutation operators: API replacement, boundary value check, and random generation. These mutation operators can improve the diversity of the APIs and parameter value combinations covered by generated tests and check whether the DL libraries handle abnormal parameter values reasonably well. When code assembly is combined with code block mutation, the assembly path can be realized to evolve from a line to a tree diagram. Given the initial template $t_{0}$ and a set of original code blocks $\mathbb{B}$, we can obtain the derivation chain $\mathbb{C}_{0}\stackrel{{\scriptstyle t_{0}+\mathbf{M}\left(b_{1}\right)}}{{\Rightarrow}}\mathbb{C}_{1}\stackrel{{\scriptstyle T_{1}+\mathbf{M}\left(b_{2}\right)}}{{\Rightarrow}}\mathbb{C}_{2}\ldots\mathbb{C}_{m-1}\stackrel{{\scriptstyle T_{m-1}+\mathbf{M}\left(b_{m}\right)}}{{\Rightarrow}}\mathbb{C}_{m}$. We define the output of the code assembly $\mathbf{A}$ is a derivation tree $\mathbb{MT}$, and the whole process can be formulated as:

$$
\mathbb{MT} =\mathbf{A}\left(t_{0},\mathbb{B}\right)=t_{0}+\mathbf{M}\left(b_{1}\right)+\ldots+\mathbf{M}\left(b_{n}\right)
$$

$$
=\mathbb{C}_{0}\cup\mathbb{C}_{1}\cup\mathbb{C}_{2}\ldots\mathbb{C}_{m-1}\cup\mathbb{C}_{m}
$$

Each node in the tree $\mathbb{MT}$ is a new code file to implement a DL model. During the derivation, `MoCo` generates new code files level by level and executes them sequentially at the end of each level generation. If a node at the $i_{th}$ level does not work correctly, it no longer has any children nodes. Therefore, the final number of tests generated by `MoCo` is related to the execution state of each node.

#### III-A3 Test Oracle Construction

Depending on the mutation operator used, we classify the nodes in the derivation tree $\mathbb{MT}$ into _positive_ type and _negative_ type, indicating whether the corresponding code file should or should not execute successfully without triggering any exceptions. Specifically, positive nodes are those where the semantics and syntax of the inserted code block are correct, such as those derived using random generation and API replacement; Negative nodes are those where the semantics and syntax of the inserted code block are incorrect, such as those where boundary value checking is used to generate parameter values that are out of the legal range of values. Since the premise of node derivation is that its parent node can execute normally, and the derivation process is controlled by the template, which ensures that the insertion position of the code block is contextually appropriate, the expected execution state of each node should be consistent with the execution state of the inserted code block. We formalize this execution state consistency relation as the metamorphic relation to address the test oracle problem:

$$
\mathbf{S}(b)\stackrel{{\scriptstyle\mathbf{S}(t)=\textit{true}}}{{\Rightarrow}}\mathbf{S}(\mathbf{A}(t,b))
$$

where $\mathbf{S}$ denotes the execution state of the code, $t$ denotes the template used for this code derivation, and $b$ denotes the code block inserted into the template $t$. We set $\mathbf{S}(c)$ to _true_ if the code $c$ can be executed normally and set $\mathbf{S}(c)$ to _false_ if not. By predicting the execution state of each node, we can easily detect bugs in the DL libraries. Moreover, we can quickly locate the line of code where the bug is located and clarify the trigger conditions according to the derivation relation between nodes with parent-child relations and the mutation portion in the inserted code block.

### III-B _Template Generation_

To ensure the effectiveness of the code disassembly method $\mathbf{D}$, we first collect the code files using representative DL libraries (e.g., TensorFlow [8], PyTorch [9], and Jittor [10]) to implement various DL models for analysis. After investigation, we find two common approaches for implementing DL models: (1) serially calling functional APIs and (2) customing classes to inherit from parent classes in DL libraries (e.g., torch.nn.Module). For these two programming implementation modes, `MoCo` adopts distinct treatment methods. The first implementation approach combines the definition of the model structure and the computation process into one, and the order of API calls corresponds to the model structure, so the code of the first approach can be directly disassembled by line in order. The second approach divides the initialization definitions of the layers and the building of the model structure into two functions, so `MoCo` first completes the mapping between the code defining the layer and the code calling the corresponding variables before disassembling the code. To ensure that the generated templates and code blocks are syntactically compliant and correct, `MoCo` inserts the seed code blocks into the slots of the initial template in order and verifies that the generated code file works after each assembly step.

### III-C _Code Block Mutation Operators_

To improve the diversity of tests generated by `MoCo`, we design the following three mutation operators to mutate code blocks for fuzzing DL libraries thoroughly:

1. 1.

API Replacement (AR): AR belongs to the API mutation, which means replacing the original API with a new API that can be used in the same context. We define API functional similarity to mean that after replacing API $A_{1}$ with API $A_{2}$ in a code file, the code file will still work properly. This definition indicates that $A_{1}$ and $A_{2}$ have similar semantics and can implement similar functions. This operator can effectively increase the number of APIs covered by generated tests. 2. 2.

Random Generation (RG): RG belongs to the parameter mutation, meaning a parameter value in the API is randomly changed. The new value is generated at random within the legal range. This operator can increase the probability of triggering bugs by covering more combinations of parameters. Compared to the other methods that assign random values for each parameter in the API, this operator only changes one parameter value, making it easier to pinpoint what triggered the bug. 3. 3.

Boundary Checking (BC): BC belongs to the parameter mutation, which means replacing the original parameter value with an illegal value near the legal value boundary. This operator can check whether the DL library has detected and processed abnormal parameter values. In DL, handling illegal values in the inputs of API is crucial to ensure the stability, robustness, and security of the DL models. Therefore, it is necessary to use this operator in DL library testing.

Prompts for parsing the official documents

**Round 1** - You are an expert in the field of deep learning. Next, I’ll give you information about the parameters of the _[API name]_ from the official documentation of the deep learning library _[DL Library name]_. Please read the text I give you next and answer the questions I ask you. Once you understand the requirements, please answer only ’Yes.’ Then, I will continuously ask you several questions. - _[information]_ **Round 2** - Please give me the dtype and the range for each parameter in the following format. The type indicates the data type of each parameter, such as int, float, boolean, and string. The range indicates the legal range of values for each parameter. The specific ranges are represented in Python code. If not mentioned in the text, it is marked as “No mention.” { Parameter name: dtype: range: } **Round 3** - Please provide the structure and shape for each parameter in the following format. The structure indicates the type of data structure that stores a collection of values for the input parameter, such as integer, list, tuple, and n-dimensional array (i.e., tensor). Shape indicates the shape or number of dimensions of the parameter, and it is related to the number of integers contained in the tuple or the list. It is marked as “No mention” if not mentioned in the text. { Parameter name: structure: shape: } **Round 4** - Please provide the constraints between the parameters in the following format. Parameter 1 and parameter 2 refer to the two parameters for which a constraint relationship exists. The specific constraints are represented in Python code. The Constrain NO is auto-incremental. { Constrain NO: Parameter 1: Parameter 2: Constrain: }

Implementing three mutation operators depends on the definitions of APIs, the parameter lists of APIs, and the definitions and the legal value ranges of API parameters. We employ the crawler tool _Beautiful Soup_ [24] to obtain the detailed descriptions of the APIs from the official documentation, which includes the definition of the API, the initialisation code of the API and the parameter information. However, the required information is not directly available from official documents, especially the data type, value range, structure and shape of the parameters, and the possible constraints between them. Therefore, we employ the large language model _GPT-4_ to parse the crawled documents, and the prompts used in this process are shown in the text box above. After many attempts, we find that multiple rounds of interrogation with GPT performed significantly better than extracting all the information at once. Therefore, we go through four rounds to obtain the data type, range, shape, structure, and constraints of each parameter. We require _GPT-4_ to express the constraints between parameters and the legal value ranges in Python, which is more beneficial to the accurate implementations of mutation operators.

The RG and BC operators only require the parameter list and the corresponding value ranges, but the AR operator also requires functional similarity between APIs. We design a measurement method $\tau$ to calculate the functional similarity. $\tau$ measures the similarity between two APIs in two dimensions: the definitions of APIs and the parameter lists of APIs. First, $\tau$ employs the transformer [25] model to convert the definitions of API $A_{1}$ and API $A_{2}$ into sentence embeddings [26] $V_{1}$ and $V_{2}$, and then calculates the cosine similarity of $V_{1}$ and $V_{2}$ according to the following formula [27]:

$$
CosSim(V_{1},V_{2})=\frac{V_{1}\cdot V_{2}}{\|V_{1}\|\|V_{2}\|}=\frac{\sum_{i=1}^{n}V_{1_{i}}\times V_{2_{i}}}{\sqrt{\sum_{i=1}^{n}\left(V_{1_{i}}\right)^{2}}\times\sqrt{\sum_{i=1}^{n}\left(V_{2_{i}}\right)^{2}}}
$$

The similarity $Sim_{def}$ between the definitions of API $A_{1}$ and API $A_{2}$ is equal to the cosine similarity of $V_{1}$ and $V_{2}$. Then, $\tau$ treats each parameter in the parameter lists $P_{1}$ and $P_{2}$ as separate words and selects the Word Correctness Rate ($WCR$) to measure the similarity $Sim_{para}$ between the parameter lists of API $A_{1}$ and API $A_{2}$. The calculation of $Sim_{para}$ is related to the _Levenshtein_ distance, which indicates the minimum number of substitutions, deletions, or insertions required to change a sequence into another sequence [28]. As shown in the following formulation, we define $Sim_{para}$ as equal to the percentage of parameters in the hypothesis parameter list $P_{2}$ whose position and data type match the reference parameter list $P_{1}$:

$$
WCR(P_{1},P_{2})=\frac{(N_{1}-D-S)}{N_{1}}=\frac{C}{(S+D+C)}
$$

where $N_{1}$ is the number of parameters in $P_{1}$, $D$ is the number of deletions, $S$ is the number of substitutions, and $C$ is the number of identical parameters. The above procedure for calculating the functional similarity between API $A_{1}$ and API $A_{2}$ can be formulated as:

$$
Sim_{A_{1}A_{2}}=\frac{Sim_{def}+Sim_{para}}{2}=\frac{CosSin(V_{1},V_{2})+WCR(P_{1},P_{2})}{2}
$$

After the above steps, as shown in the text box below, we can obtain the list of functional similarities, the list of parameter information, and the list of constraint information for each API. Based on the information obtained, the AR operator needs to determine which API to replace the original API. We use the roulette wheel selection [29] based on probabilistic selection in the field of genetic algorithms as the API selection strategy. The roulette wheel method is a random selection method used in optimization algorithms, which emulates the process of natural selection. In this method, individuals with higher fitness are more likely to be selected, similar to the survival of the fittest principle in biological evolution. In this study, the perimeter of the roulette wheel is set as the sum of all similarity values, and each API occupies the interval corresponding to its similarity value in random order. Compared with simply using the similarity threshold to select APIs, this method can exhibit a high probability of selecting APIs with higher similarity to ensure the validity of generated tests and cover more APIs to improve the diversity of generated tests. After that, the AR operator randomly generates a number between zero and the sum of similarity and selects the API as the target API in whichever interval it falls. During the code derivation, we randomly select one of the AR and RG operators to mutate the original code block, after which we perform the BC operator based on the newly generated code block to produce multiple code blocks required for negative nodes. We set the parameter $times_{mt}$ to determine the number of times the AR and RG operators can mutate one code block.

tf.keras.layers.LSTM.yaml

**Similarity:** - tf.keras.layers.LSTMCell: 0.7150709480047226 - tf.keras.layers.SimpleRNN: 0.644281268119812 - tf.keras.layers.GRU: 0.6300555363945339 - …… **Parameters:** - activation: default: tanh dtype: tf.string enum: - tanh - None - activity_regularizer: default: None dtype: tf.string - …… **Constrains:** - Parameter 1: unit_forget_bias, - Parameter 2: bias_initializer, - Constrain: if unit_forget_bias is True: bias_initializer = ’zeros’ - ……

### III-D _Tree Pruning And Bug Detection_

From Figure 4, we infer that each increase in the number of code block mutations can produce an exponential increase in the number of nodes in the derivation tree, which can also result in a high time cost for testing. Therefore, we design a code tree pruning strategy based on code diversity to improve testing efficiency while ensuring test adequacy. This strategy is inspired by beam search, an algorithm to optimize the outputs and constrain the search space [30]. When the nodes in each level finish executing, we categorize the nodes that have run properly into equivalence classes and then retain 50% of each class for further derivation. Since negative nodes should not have child nodes, this pruning strategy is designed for the subsequent derivation of positive nodes. In this strategy, we measure the code diversity from two aspects: API diversity and parameter diversity. Therefore, we combine the mutation operators to classify the equivalence classes from the names of APIs and the values of parameters. Specifically, for the API mutation operator, we group nodes based on the replacement API in the inserted code block. If the same API is used to replace the original API, then they are grouped into the same equivalence class. For the parameter mutation operators, we divide the different classification rules according to the types of parameters to be mutated. For example, equivalence classes of numeric types can be divided into mutated values that belong to the legal range, the illegal range, or equal to the boundary value; equivalence classes of _boolean_ types are divided into _TRUE_ and _FALSE_; equivalence classes of enumeration types are divided into all options. If we do not adopt the pruning strategy, the tree generated by `MoCo` is similar to an n-ary tree. The number of positive nodes in this tree is approximately equal to $1+n+n^{2}+...+n^{(m-1)}+n^{m}$, where $n$ is the mutation times of the code block, and $m$ is the number of original code blocks.

Fig. 4: pruning the code derivation tree

## IV Evaluation

We implement the above approach upon Python and experiment with three commonly used DL libraries (i.e., TensorFlow, PyTorch, and Jittor), 9 seed code files for building DL models, and 4 datasets to evaluate `MoCo`. Furthermore, we conduct a bug study to analyze the characteristics of `MoCo` and the bugs in the tested DL libraries. We have made `MoCo` and all raw data open source [11]. All experiments are performed on a Ubuntu 18.04, one 12-core CPU processor with 2.40 GHz, and one NVIDIA GeForce RTX 3090 GPU. In this study, we address the following research questions:

- •

**Efficiency.** In a specific time, how many tests can `MoCo` generate? How does `MoCo` perform in terms of covered APIs and code lines?

- •

**Effectiveness.** How many bugs are detected by `MoCo`? How precise is `MoCo` in reporting bugs? Where do false positives come from?

- •

**Bug Study**. What types of bugs does `MoCo` detect in commonly used DL libraries?

### IV-A _Deep Learning Libraries_

In this paper, we select three widely used DL libraries, i.e., TensorFlow, PyTorch, and Jittor, as our subjects under test. TensorFlow is developed by Google Brain’s Machine Intelligence team for studying machine learning and neural networks [8]. The main feature of TensorFlow is the use of a data flow diagram to complete the numerical calculation [21]. PyTorch is developed by Facebook [9], and it can offer two advanced functionalities: (1) powerful tensor computations with GPU acceleration and (2) deep neural networks built on a tape-based automatic differentiation system [22]. Jittor is developed by a research team at Tsinghua University. The distinctive feature of Jittor lies in its utilization of just-in-time compilation and meta-operators, enabling the generation of customized high-performance code for models [23]. As a new DL library, it has great applications and development potential [10]. Table I shows more statistics information about these three DL libraries. The column **#SLOC** presents the number of source code lines, and **#Star** presents the number of stars in their official GitHub repositories.

TABLE I: Statistics information of DL libraries under test

| **DL Library** | **Version** | **#SLOC** | **#Star** | **Language**  |
| -------------- | ----------- | --------- | --------- | ------------- |
| TensorFlow     | 2.12.0      | 954,440   | 176k      | C/C++, Python |
| PyTorch        | 2.0.0       | 707,635   | 68.2k     | C/C++, Python |
| Jittor         | 1.3.7.16    | 77,978    | 2.8k      | C/C++, Python |

### IV-B _Models And Datasets_

In our experiments, we use two methods to collect the code for implementing DL models: (1) collecting the code files from GitHub and (2) collecting the DL models and then using MMdnn [31] to transform them. In the end, we select 9 code files as the seed tests to test three DL libraries. The models to be implemented by these code files have been widely used in much existing research [32, 33, 4]. These nine models enhance the diversity of the seed data by covering different structures of DL models (e.g., CNN model and RNN model), the scales of models (e.g., small and large model in terms of the number of layers and weights), and various types of input sets (e.g., images, and sequential data). Table II shows the statistics information of the DL models corresponding to the code files.

TABLE II: Statistics information of seed tests

| **Model**  | **Dataset** | **#Weights** | **#Layers** | **Type** |
| ---------- | ----------- | ------------ | ----------- | -------- |
| LeNet      | MNIST       | 75k          | 10          | CNN      |
| SqueezeNet | ImageNet    | 744k         | 14          | CNN      |
| PointNet   | Stock-Price | 2,899k       | 15          | CNN      |
| AlexNet    | CIFAR-10    | 20,345k      | 17          | CNN      |
| VGG19      | CIFAR-10    | 143,667k     | 26          | CNN      |
| MobileNet  | CIFAR-10    | 4,221k       | 32          | CNN      |
| ResNet18   | ImageNet    | 11,685k      | 71          | CNN      |
| GoogleNet  | ImageNet    | 6,999k       | 153         | CNN      |
| LSTM       | Stock-Price | 3k           | 5           | RNN      |

### IV-C _Baseline Selection_

We select two types of DL library testing methods as baselines: a model-level method, Muffin [5], and an API-level method, DeepREL [7]. Muffin can generate diverse DL models as test inputs and relies on data analysis in the training phase for differential testing to detect bugs, representing the advanced level of model-level fuzzing methods. Muffin employs a top-down generation algorithm that first generates the abstract model structure and then generates each layer based on predefined supported APIs. Muffin also supports testing with seed models, but it just loads the seed model without using any mutation operators. Muffin can be used to test DL libraries with Keras as a front-end, such as TensorFlow [8], Theano [34], and CNTK [35]. DeepREL infers potential API relations based on their syntactic/semantic information and then performs fuzzing on the verified relational APIs to find inconsistencies. The potential API relations are the value equivalence (given the same inputs, two APIs can output the same result) and the state equivalence (given the same input, the running states of two APIs are the same). The experimental results have demonstrated that DeepREL has better testing performance than FreeFuzz [6] on previous versions of TensorFlow and PyTorch.

Since Muffin is a cross-library differential testing tool, running it on at least two DL libraries is essential to complete the bug detection. However, the version of TensorFlow we chose to test is 2.12.0, and its adapted Keras does not have a corresponding version for Theano [34] and CNTK [35]. Compared to DeepREL, `MoCo` is closer to Muffin in terms of generating tests, both of which aim to cover DL models with more diverse structures. Therefore, we compare the test case generation ability between Muffin and `MoCo` to evaluate the testing efficiency of `MoCo`, and analyze the bug detection ability of Muffin based on the information provided by its repository. From the perspective of fuzzing, the goal of DeepREL is the same as the goal of `MoCo`, which is to cover as much input space as possible to trigger bugs. Therefore, we select DeepREL as the baseline to compare the effectiveness of detecting bugs based on seeds with `MoCo`.

### IV-D _Evaluation Metrics_

To evaluate `MoCo`, we use the following metrics:

**Number of Covered APIs:** There are a large number of APIs in existing DL libraries, so it is important to show the number of covered APIs as a measure of test adequacy, especially whether those commonly used APIs in the application level of DL libraries can be covered. We use $\#Cov_{API}$ to represent this metric.

**Number of Covered Code Lines:** The number of covered code lines is a widely used test adequacy metric for testing traditional software systems. It refers to the total number of covered code lines in the C/C++ source code of each DL library during the execution of tests. We use $\#Cov_{line}$ to represent this metric. $\#Cov_{line}$ and $\#Cov_{API}$ are used to evaluate the efficiency of `MoCo`. We use LCOV [36] and Bazel [37] to calculate the $\#Cov_{line}$ when testing TensorFlow and use the tool provided in the repository of PyTorch when testing PyTorch [38].

**Number of Detected Bugs and Precision:** We use the number of bug-related reports $\mathbb{R}_{bug}$, the number of detected bugs #$Bug$, and the precision of `MoCo` to evaluate the effectiveness of `MoCo`. We calculate the precision of `MoCo` employing the following formula:

$$
\text{P}_{\text{bug}}=\frac{\sum_{r\in R}\{\operatorname{Check}(r)\}}{|R|} \tag{1}
$$

where $R$ is the set of suspected bug reports output by the testing tool, and $|R|$ is the size of $R$. We set $Check(r)$ to true if the suspected bug report $r$ is related to the bug of the DL library and set $Check(r)$ to false if it is not. In previous studies, the precision of DL library testing methods has received little attention.

## V Results Analysis And Discussion

### V-A _The Efficiency Of_`MoCo`

Based on the seed code files and datasets described above, we employ `MoCo` to perform fuzzing testing on three DL libraries. Firstly, we set the number of mutation times for one code block $times_{mt}$ to three, four and five to conduct the test case generation three times, and compare the types and numbers of equivalence classes in the generated code file trees. Considering the testing adequacy and efficiency, we select four for the complete experiment. To reduce the effect of randomness on the experimental results, we run `MoCo` five times with the same configuration and take the rounded results of the average values as the final experimental results. Table III shows the number of new tests for each DL library generated by `MoCo`, denoted as #$Test$, and the average running time cost for each test generation and execution denoted as $Avg_{t}$. Table IV shows the number of covered APIs and the number of covered code lines in the C/C++ source code of each DL Library during the execution of the tests generated by `MoCo` and Muffin. Since we focus on using DL Libraries to construct DL models, the covered APIs we count in Table IV are those in the modules that are most relevant to neural networks, i.e., _tf.keras.layer_, _torch.nn_, and _jittor.nn_, which have 169 APIs, 144 APIs, and 72 APIs, respectively.

TABLE III: Test generation summary for each seed

| **Model**  | **TensorFlow** |           | **PyTorch** |           | **Jittor**  |           |
| ---------- | -------------- | --------- | ----------- | --------- | ----------- | --------- |
| **Model**  | **#$Test$**    | $Avg_{t}$ | **#$Test$** | $Avg_{t}$ | **#$Test$** | $Avg_{t}$ |
| LeNet      | 27,690         | 0.25      | 16,147      | 0.03      | 20,250      | 0.60      |
| SqueezeNet | 48,864         | 0.12      | 2,616,341   | 0.03      | 1,967,305   | 0.01      |
| PointNet   | 10,549         | 0.44      | 4,613       | 0.13      | 51,910      | 0.93      |
| AlexNet    | 33,286         | 0.31      | 164,068     | 0.24      | 313,682     | 0.11      |
| VGG19      | 300,663        | 0.30      | 972,442     | 0.06      | 205,378     | 0.04      |
| MobileNet  | 108,619        | 0.28      | 1,761,359   | 0.02      | 3,548,863   | 0.01      |
| ResNet18   | 87,596         | 0.47      | 122,490     | 0.57      | 45,915      | 0.71      |
| GoogleNet  | 29,676         | 0.18      | 77,208      | 0.07      | 38,866      | 0.16      |
| LSTM       | 1,233          | 2.90      | 632         | 0.08      | 1,665       | 0.24      |

As seen from Table III, `MoCo` can generate a tremendous number of code files for implementing new DL models based on a seed code file. `MoCo` generates an average of 72,020 new tests on TensorFlow, 637,256 new tests on PyTorch, and 688,204 new tests on Jittor based on each seed. `MoCo` generates more tests on PyTorch and Jittor than Tensorflow because PyTorch and Jittor require more lines of code when constructing the same model, leading to an increase in the number of original code blocks that can cause the derivation tree to have more levels and nodes. The running time of the tests mainly includes the time for code generation, model construction, and training the model. Since we do not require the precision of the model, `MoCo` only randomly selects 100 data from the training set and sets the epoch to once during the training phase to control the running time of the entire testing process. The running time of a test is related to the structural complexity of the constructed model, the number of weights included, the training data, and the execution state of each node. Therefore, there is a difference between the running time of tests generated based on seed code files that implement different types and sizes of DL models. The characteristics of DL libraries can also make a difference in the running time of tests. For example, PyTorch is a DL library based on dynamic graphs and dynamically allocates and frees memory as needed, which makes it faster than TensorFlow.

TABLE IV: Test coverage for each DL library

| **Tool**   | **TensorFlow** |               | **PyTorch**  |               |
| ---------- | -------------- | ------------- | ------------ | ------------- |
| **Tool**   | #$Cov_{API}$   | #$Cov_{line}$ | #$Cov_{API}$ | #$Cov_{line}$ |
| seed       | 12             | 15,540        | 13           | 43,554        |
| `MoCo`     | **95**         | **19,016**    | **72**       | **50,533**    |
| Muffin-ran | 59             | 18,053        | \            | \             |

As shown in Table IV, the code block mutation operators implemented in `MoCo` can effectively increase the number of covered APIs. The code coverage of tests generated by `MoCo` does not increase as significantly as the API coverage because the API and the primitive operator are in a one-to-many relation, i.e., different APIs can employ the same primitive operator to perform the computation. Muffin, which uses a random generation algorithm, selects an appropriate API from a predefined API pool, so the number of APIs covered is limited by the number and diversity of APIs in this pool. By reading the source code, we find that this predefined API pool contains 59 APIs. Thus, the data in Table IV shows the test generation ability of Muffin in the ideal situation. We reproduce the experiments of Muffin on four datasets (e.g., MNIST, ImageNet, Stock-Price, and CIFAR-10) using the docker image provided by its GitHub repository. When the number of generated models is set to 50, the total running time of Muffin is 292 minutes, and the average execution time for one testing round is 87.6 seconds, significantly slower than `MoCo`. The other model-level fuzzing methods, such as LEMON, generate new models by removing and adding layers already in the seed models and require that the input shape and the output shape of the selected layer be the same. Therefore, the number of APIs covered by the generated tests is closely related to the number of APIs covered by the seed models. Compared with them, `MoCo` employs multiple mutation operators and the code assembly method to enrich the semantics of generated tests, which are designed to effectively address the limitations of the existing test input generation methods and improve testing efficiency.

### V-B _The Effectiveness Of_`MoCo`

We employ the number of bugs detected and the precision to clearly demonstrate the effectiveness of `MoCo` in detecting bugs. Table V shows the number of bug-related reports output by `MoCo` and the precision when using different seed code files. We use DeepREL to test all the APIs in the modules most commonly used to build neural networks, i.e., _tf.keras.layer_ and _torch.nn_, which have 169 APIs and 144 APIs, respectively. The APIs tested by `MoCo` are also in the above modules. Since DeepREL does not support Jittor, we do not compare the performance of DeepREL with `MoCo` when testing Jittor. The key configuration parameter of DeepREL is the number of times each API pair is tested. We use the optimal configuration provided by its authors to conduct the first round experiment. In the second round experiment, we increase the number of tested times to 30,000 for TensorFlow and 60,000 for PyTorch, and control its total running time to be the same as the total running time of `MoCo`.

TABLE V: Reported error summary for each seed

| **Model**  | **TensorFlow**     |           | **PyTorch**        |           | **Jittor**         |           |
| ---------- | ------------------ | --------- | ------------------ | --------- | ------------------ | --------- |
| **Model**  | $\mathbb{R}_{bug}$ | $P_{bug}$ | $\mathbb{R}_{bug}$ | $P_{bug}$ | $\mathbb{R}_{bug}$ | $P_{bug}$ |
| LeNet      | 8                  | 57.1%     | 5                  | 71.4%     | 3                  | 75.0%     |
| SqueezeNet | 3                  | 60.0%     | 7                  | 63.6%     | 7                  | 77.8%     |
| PointNet   | 5                  | 62.5%     | 5                  | 71.4%     | 6                  | 75.0%     |
| AlexNet    | 13                 | 76.4%     | 6                  | 54.5%     | 6                  | 85.7%     |
| VGG19      | 5                  | 55.6%     | 6                  | 66.7%     | 4                  | 80.0%     |
| MobileNet  | 6                  | 60.0%     | 5                  | 71.4%     | 4                  | 80.0%     |
| ResNet18   | 4                  | 66.7%     | 6                  | 54.5%     | 7                  | 77.8%     |
| GoogleNet  | 7                  | 58.3%     | 5                  | 62.5%     | 7                  | 70.0%     |
| LSTM       | 14                 | 77.8%     | 2                  | 66.7%     | 3                  | 75.0%     |
| **Avg**    | 7.2                | 65.6%     | 5.2                | 63.5%     | 5.2                | 77.0%     |

We deduplicate the outputs of both `MoCo` and DeepREL, merging reports with the same API and similar exception information. In the first round experiment, DeepREL outputs 18 bug reports about TensorFlow, 4 of which are related to bugs, and outputs 71 bug reports about PyTorch, 1 of which are related to bugs. On the same testing time budget with `MoCo`, DeepREL outputs 35 more reports about TensorFlow than in the first round, but no new bugs are detected, and outputs 10 more reports about PyTorch, which contain 5 new bugs. Both `MoCo` and DeepREL detect two bugs about _tf.keras.layers.LayerNormalization_, and the remaining bugs detected by DeepREL do not overlap with the bugs detected by `MoCo`. The experimental results in Table V and Table VII show that `MoCo` outperforms DeepREL in terms of the number of bugs detected, the types of bugs detected, and the precision. The performance difference between `MoCo` and DeepREL is discussed further in Section V-C. For the effectiveness of Muffin, we analyse the outputs of Muffin when testing TensorFlow 2.0.0 with four datasets by using the scripts provided in its GitHub repository. The results show that Muffin only detects one bug of TensorFlow about _BinaryCrossentropy_. Despite using the same parameter settings, other bugs mentioned in its paper have not been detected. Also, we find that models generated by Muffin suffer from incompatibility with TensorFlow 2.0.0 and later versions. For example, _tf.placeholder_ has been removed in TensorFlow 2.0.0 and later versions.

As shown in Table VI, we further analyze the source and the corresponding number of false positives in the error reports output by `MoCo`. Specifically, this situation is mainly caused by the following four reasons: (1) wrong training configuration, (2) syntax errors in the code, (3) semantic errors in the code, and (4) exhausted resources such as RAM or video memory. Of these, syntax errors and semantic errors account for the largest proportion, reaching 77.4%. This is because `MoCo` generates parameter values of APIs according to the official documentation, which can ensure that they are syntactically correct when running alone but does not guarantee that they can always fit the context when inserted into the template.

TABLE VI: Number of different types of false positives

| **DL**      | **Training**      | **Synatx** | **Semantic** | **Lack of**   |
| ----------- | ----------------- | ---------- | ------------ | ------------- |
| **Library** | **Configuration** | **Error**  | **Error**    | **Resources** |
| TensorFlow  | 11(16.9%)         | 26(40.0%)  | 20(30.8%)    | 8(12.3%)      |
| PyTorch     | 0(0.0%)           | 7(25.9%)   | 16(59.3%)    | 4 14.8%)      |
| Jittor      | 0(0.0%)           | 4(28.6%)   | 9(64.3%)     | 1(7.1%)       |
| Total       | 11(10.4%)         | 37(34.9%)  | 45(42.5%)    | 13(12.3%)     |

### V-C _Bug Study_

Table VII shows the bug type and corresponding quantities detected by `MoCo` and DeepREL. We categorize the bugs detected by `MoCo` and DeepREL into the following four types: (1) If the code implementation is inconsistent with the official documentation, we define it as an inconsistency bug and denote the number of bugs of this type as **#ICBug**. (2) If the DL library has unreasonable allocation and reclamation of resources such as graphics memory, we define it as a performance bug and denote the number of bugs of this type as **#PerBug**. (3) If the DL library does not throw an exception to an illegal parameter value of the API and the code still continues to run or even crash, we define it as a boundary check bug and denote the number of bugs of this type as **#BouBug**. (4) If the source code of the DL library has implementation errors (such as logic errors, API misuse, etc.), we define it as an implementation bug and denote the number of bugs of this type as **#ImpBug**. The bugs detected by `MoCo` have been submitted to the developers of each DL library, and these issues can be viewed on our project website [11]. We sent bug reports directly to the developers of Jittor through email and have received their responses to confirm the bugs. Next, we select some representative bugs and analyze them in detail.

TABLE VII: The number of various types of bugs detected by `MoCo` and DeepREL

| **Library** | **#ICBug** |         | **#PerBug** |         | **#BouBug** |         | **#ImpBug** |         | **#Total** |         |
| ----------- | ---------- | ------- | ----------- | ------- | ----------- | ------- | ----------- | ------- | ---------- | ------- |
| Jittor      | MoCo       | DeepREL | MoCo        | DeepREL | MoCo        | DeepREL | MoCo        | DeepREL | MoCo       | DeepREL |
| Jittor      | 1          |         | 1           |         | 27          |         | 10          |         | 39         |         |
| TensorFlow  | MoCo       | DeepREL | MoCo        | DeepREL | MoCo        | DeepREL | MoCo        | DeepREL | MoCo       | DeepREL |
| TensorFlow  | 2          | 2       | 1           | 0       | 7           | 2       | 1           | 0       | 11         | 4       |
| PyTorch     | MoCo       | DeepREL | MoCo        | DeepREL | MoCo        | DeepREL | MoCo        | DeepREL | MoCo       | DeepREL |
| PyTorch     | 6          | 1       | 0           | 0       | 6           | 4       | 2           | 1       | 14         | 6       |

**Boundary Checking Bug.** As shown from the code snippet using TensorFlow in Figure 5, `MoCo` mutates _x= keras.layers.Dropout(rate=-0.1)_ in the seed to _x = keras.layers.LeakyReLU(alpha=-0.2044)_. By running the generated code, `MoCo` finds that even if the value of _alpha_ is less than 0, the code still completes the model construction, which is contrary to the legal value range of this parameter. TensorFlow should perform boundary value checks for parameters of _LeakyReLU_ and throw the correct exception in time when the value is illegal. After we submitted this bug, it has been fixed by the developers.

Fig. 5: Boundary check bug in tf.keras.layers.LeakyReLU

As shown from the code snippet in Figure 6, the same type of bug presented in _jittor.nn.Pool_ causes serious consequences. Jittor does not perform boundary value checks for the value of _kernel_size_, resulting in the primitive computation operator crashing. The number of boundary bugs detected by DeepREL is significantly lower than `MoCo` because DeepREL has a high probability of randomly generating parameter values from a defined range of legal values, making it difficult to trigger this type of bug. DeepREL can only detect bugs of this type if a parameter takes an illegal value and the API used for comparison performs a value check on this parameter.

Fig. 6: Boundary check bug in jittor.nn.Pool

**Implementation Bug.** As shown from the code snippet using Jittor in Figure 7, `MoCo` mutates _jittor.nn.MaxPool2d()_ in the seed to _jittor.nn.Upsample()_. The code fails to run properly and throws a TypeError, indicating “an unsupported operation type(s) for int and NoneType.” This bug occurs because Jittor does not set a legal value as the default value of _scale_factor_, does not determine whether the value of _scale_factor_ is empty, or even uses _None_ for subsequent operations. PyTorch can prompt users to set this parameter in _Upsample_ to keep the program running properly.

Fig. 7: Implementation bug in jittor.nn.Upsample

As shown from the code snippet using PyTorch in Figure 8, when using the random generation operator on _torch.nn.Conv2d_, `MoCo` detects that 3-dim input cannot work properly when _padding_mode_ is set to _circular_. The developer confirms that this bug is due to the logic of the circular padding not taking into account the case of no-batch-dim. To date, this bug has been fixed. While testing with the PointNet model, we find that _torch.nn.Conv1d_ has the same bug when feeding the 2-dim input. The reasons why DeepREL cannot detect this bug may be as follows: (1) the inputs of tested APIs are generated randomly rather than from flow dependency, so the input dimension and characteristics of the datasets in real application scenarios are not considered, resulting in the triggering conditions of this bug not being met. (2) Relational APIs are likely to use the same primitive computation operators, so when they have the same potential bug, that bug cannot be detected.

Fig. 8: Implementation bug in torch.nn.Conv2d

**Performance Bug.** `MoCo` employs dynamic packetization to import newly generated code for implementing DL models in the same testing process, indicating that multiple DL models are constructed and trained one after the other. During this process, TensorFlow throws the error _ResourceExhaustedError: failed to allocate memory_. After analysis, we find that TensorFlow does not clean up the graphics memory and other system resources occupied by building and training the DL model when a single model is trained, resulting in the graphics memory growing and causing the _OOM_ issue. We have tried several performance optimizations, such as using _tf.keras.backend.clear_session()_, but none of them worked. PyTorch and Jittor have no similar issues. We have submitted this performance bug, and the developers are trying to fix it. Since API-level fuzzing methods do not involve training, it is difficult to identify the performance bug that requires training the model to expose.

### V-D _Discussion_

Currently, there are two main types of test case generation methods in model-level DL library testing methods: (1) removing and adding layers in seed models and (2) generating models based on highly abstract model structures. The former requires the input shape and the output shape of the selected layer to be consistent, which is limited by the structures of the seed model [4]. The latter only supports a certain range of APIs to ensure the generated models can work properly. Therefore, they both are limited by the predefined configurations. Unlike model-level fuzzing testing methods that mutate DL models, `MoCo` takes the code as the mutation object to generate complete code files that implement models of various structures. Template-based code assembly has more maneuverable space than directly mutating a trained model and provides more guidance information that can ensure the quality of tests than using randomly generated abstract structures. The combination of code assembly and well-designed mutation operators can effectively improve testing efficiency and achieve high testing adequacy.

In contrast to API-level fuzzing methods, the tests generated by `MoCo` are not just a few lines of code but a complete code file for implementing the DL model that is rich in semantics and supports testing with inputs in real application scenarios. Moreover, we find that API-level fuzzing methods still need to be improved in terms of test oracle construction and precision. Even though we use the optimal parameter values provided by the authors, DeepREL still outputs many false positives, which are caused by incorrectly matched relational APIs, incorrect parameter values, mismatched input dimensions, etc. As shown in Figure 9, many of the false positives output by DeepREL are due to the wrong shape of input data generated for testing the API. The example given in Figure 9 is where DeepREL incorrectly assumes that the input shapes for _torch.nn.AdaptiveAvgPool1D_ and _torch.nn.AdaptiveAvgPool2D_ should be the same. Therefore, when checking the outputs of DeepREL, it is imperative to allocate a substantial amount of time to verify the validity of the relation in the API pair, confirm that there is no issue with the syntax and semantics of the generated test cases, identify which API in the pair has a potential bug, confirm which parameter value triggers the bug, and so on. This problem also exists in the application of Muffin. Because the test cases generated by Muffin are independent of each other and have low readability, too little information can be provided for bug localization, and only a few lines of the error information in the log can be used for manual reasoning and review.

Fig. 9: The example of false positives output by DeepREL

Although we cannot guarantee that the generated code files are 100% syntactically and semantically correct, the precision of `MoCo` is 68.7% after manual review. After the experimental analysis and performance comparison, we have reasons to believe that the validity of tests generated by `MoCo` is acceptable. In this study, we focus on APIs of DL libraries related to implementing DL models. Implementing the DL model in a DL project involves crucial steps such as selecting appropriate layers, activation functions, parameter settings, etc. Therefore, from the user requirements perspective, focusing on testing these core APIs ensures that the critical functionality used to support the DL model implementation is effectively validated to meet the actual needs of the majority of users. `MoCo` uses code files as seed tests, making it highly extensible. The API mutation operators of `MoCo` are implemented based on information provided by the document, so as long as there is a document that can give the definition of the API, the parameter list of the API, the definitions, and the legal value ranges of API parameters, we can quickly implement the mutation methods suitable for various APIs. Due to the flexibility and extensibility of `MoCo`, we believe `MoCo` can be easily adapted to seed code files for other application scenarios of DL libraries (e.g., data preprocessing and augmentation, model deployment and optimization, etc.) to cover more APIs in deep learning libraries. This is also our future work.

### V-E _Threats to Validity_

#### V-E1 The threats to internal validity

The threats to internal validity of `MoCo` mainly come from the test generation and ground-truth construction. We obtain useful information from official documents to implement the code mutation operators. However, in the official documentation, the legal value range of some parameters is very vague. For example, for some parameters of integer type, the documentation does not give a clear legal minimum or maximum value. This causes `MoCo` to occasionally generate legitimate but illogical parameter values, resulting in mutated code blocks that cannot work properly when placed in context. In the phase of ground-truth construction, each error report is assigned to three authors and carefully reviewed to determine whether it contains a bug, the type of bug it contains, or the type of false positive. When disagreements arise, the authors discuss them together to resolve them.

#### V-E2 The threats to external validity

The threats to external validity of `MoCo` mainly come from the tested DL libraries and used seed tests. We select three commonly-used DL libraries, i.e., TensorFlow, PyTorch, and Jittor, as subjects. In contrast to Muffin, `MoCo` is not limited by the need for the front-end of the subject to be Keras, and PyTorch and Jittor are also supported. Also, the fuzzing method we proposed is general for other types of code files. As long as the mutation operators are re-implemented based on the corresponding official documentation and then re-implement the code disassembly and assembly methods according to the code style, `MoCo` can be used to test any other DL libraries and any code files for other purposes.

## VI Related Work

### VI-A _Deep Learning Library Testing_

Currently, testing methods for DL libraries can be mainly classified into two categories: model-level testing methods and API-level testing methods. They primarily employ fuzzing testing techniques, with the former utilizing DL models as seed data and the latter using code that calls the APIs as seed data. LEMON [4], AUDEE [39], and Muffin [5] represent the state-of-the-art model-level testing methods. LEMON generates new models based on the seed model by adding/removing layers of the seed and changing the value of the weight tensor. AUDEE implements three distinct mutation strategies to explore combinations of model structures, parameters, weights, and inputs to generate diverse tests. They both employ differential testing methods to construct test oracles, such as comparing the outputs of the same structural model on different libraries. This test oracle imposes requirements on the accuracy of newly generated models and can also inversely constrain test input generation. To ensure that the generated models work, Muffin selects layers that adapt the randomly generated abstract structure from the predefined supported APIs to generate the model. Thus, the diversity of test inputs is limited by the number of supported APIs. FreeFuzz [6] and DocTer [40] are API-level fuzz testing methods that extract information from official documents and open-source code. DeepREL [7] further improves FreeFuzz by inferring relational APIs automatically and fuzzing the DL libraries based on their relations. However, they cannot fully evaluate how well the DL Library handles illegal inputs because of the supporting data source, and they still need to improve precision. In addition, there are some works that test specific components of deep learning libraries. For example, Yang et al. propose the testing tool $\nabla$Fuzz for automatic differentiation components [41], and Liu et al. propose the testing tool NNsmith for deep learning compilers [42].

### VI-B _Deep Learning Model Testing_

DL model testing is mainly concerned with whether the output of the model is correct. Currently, many studies have proposed effective methods for detecting erroneous outputs of DL models in various application domains, e.g., natural language processing [43, 44], speech recognition [45, 46], image recognition [47, 48], object detection [49, 50], and autonomous driving [51, 52]. In addition, some studies focus on measuring test adequacy [12, 53, 54, 55] and prioritizing test cases for the DL model [56, 57], aiming to improve testing efficiency further. Unlike them, we test the fundamental component that significantly influences the quality of DL systems rather than focusing on their application level. Therefor, DL models are intermediates in the execution of `MoCo` rather than the direct subject under test.

## VII Conclusion

In this paper, we propose `MoCo`, a novel fuzzing testing method for DL libraries, which can generate new code files for implementing DL models with different structures via assembling code. The code files generated by `MoCo` are related to the process of constructing, training and evaluating DL models, which are the most common real-world user scenarios of DL libraries. `MoCo` first disassembles the seed into the initial template and multiple code blocks and then uses code block mutation operators to generate more code blocks that can be adapted to the template. With the generation guidance provided by the template, `MoCo` can eventually produce a derivation tree of code files. We construct the test oracle based on the derivation relation in this tree. By executing the newly generated code files, `MoCo` can detect and locate bugs. During the experiment, `MoCo` detects 64 new bugs of four types in the latest release versions of three DL libraries (e.g., TensorFlow, PyTorch, and Jittor), where 51 bugs have been confirmed, and 13 bugs have been fixed by developers. The experimental results demonstrate that `MoCo` has excellent capabilities for generating high-quality tests and detecting different types of bugs in multiple DL libraries.

## References

[1] S. Grigorescu, B. Trasnea, T. Cocias, and G. Macesanu, “A survey of deep learning techniques for autonomous driving,” _Journal of Field Robotics_, vol. 37, no. 3, pp. 362–386, 2020.
[2] R. Hasan, S. A. Hussain, S. A. Nizamuddin, and S. Mahmood, “An autonomous robot for intelligent security systems,” in _2018 9th IEEE Control and System Graduate Research Colloquium (ICSGRC)_. IEEE, 2018, pp. 201–206.
[3] A. Esteva, A. Robicquet, B. Ramsundar, V. Kuleshov, M. DePristo, K. Chou, C. Cui, G. Corrado, S. Thrun, and J. Dean, “A guide to deep learning in healthcare,” _Nature medicine_, vol. 25, no. 1, pp. 24–29, 2019.
[4] Z. Wang, M. Yan, J. Chen, S. Liu, and D. Zhang, “Deep learning library testing via effective model generation,” in _Proceedings of the 28th ACM Joint Meeting on European Software Engineering Conference and Symposium on the Foundations of Software Engineering_, 2020, pp. 788–799.
[5] J. Gu, X. Luo, Y. Zhou, and X. Wang, “Muffin: Testing deep learning libraries via neural architecture fuzzing,” in _Proceedings of the 44th International Conference on Software Engineering_, 2022, pp. 1418–1430.
[6] A. Wei, Y. Deng, C. Yang, and L. Zhang, “Free lunch for testing: Fuzzing deep-learning libraries from open source,” in _Proceedings of the 44th International Conference on Software Engineering_, ser. ICSE ’22. New York, NY, USA: Association for Computing Machinery, 2022, p. 995–1007. [Online]. Available: `https://doi.org/10.1145/3510003.3510041`
[7] Y. Deng, C. Yang, A. Wei, and L. Zhang, “Fuzzing deep-learning libraries via automated relational api inference,” in _Proceedings of the 30th ACM Joint European Software Engineering Conference and Symposium on the Foundations of Software Engineering_, 2022, pp. 44–56.
[8] Google, “The github repository of tensorflow,” `https://github.com/tensorflow/tensorflow`, 2023.
[9] Facebook, “The github repository of pytorch,” `https://github.com/pytorch/pytorch`, 2023.
[10] Tsinghua CSCG Group, “The github repository of jittor,” `https://github.com/Jittor/jittor`, 2023.
[11] “The github repository of moco,” `https://github.com/SSCT-Lab/MoCoAssembler`, 2023.
[12] K. Pei, Y. Cao, J. Yang, and S. Jana, “Deepxplore: Automated whitebox testing of deep learning systems,” in _proceedings of the 26th Symposium on Operating Systems Principles_, 2017, pp. 1–18.
[13] Z. Li, F. Liu, W. Yang, S. Peng, and J. Zhou, “A survey of convolutional neural networks: analysis, applications, and prospects,” _IEEE transactions on neural networks and learning systems_, 2021.
[14] H. Salehinejad, S. Sankar, J. Barfett, E. Colak, and S. Valaee, “Recent advances in recurrent neural networks,” _arXiv preprint arXiv:1801.01078_, 2017.
[15] G. Van Houdt, C. Mosquera, and G. Nápoles, “A review on the long short-term memory model,” _Artificial Intelligence Review_, vol. 53, pp. 5929–5955, 2020.
[16] Y. LeCun, Y. Bengio, and G. Hinton, “Deep learning,” _nature_, vol. 521, no. 7553, pp. 436–444, 2015.
[17] S. Sharma, S. Sharma, and A. Athaiya, “Activation functions in neural networks,” _Towards Data Sci_, vol. 6, no. 12, pp. 310–316, 2017.
[18] L. Bottou, “Stochastic gradient descent tricks,” _Neural Networks: Tricks of the Trade: Second Edition_, pp. 421–436, 2012.
[19] D. P. Kingma and J. Ba, “Adam: A method for stochastic optimization,” _arXiv preprint arXiv:1412.6980_, 2014.
[20] Q. Wang, Y. Ma, K. Zhao, and Y. Tian, “A comprehensive survey of loss functions in machine learning,” _Annals of Data Science_, pp. 1–26, 2020.
[21] M. Abadi, P. Barham, J. Chen, Z. Chen, A. Davis, J. Dean, M. Devin, S. Ghemawat, G. Irving, M. Isard _et al._, “Tensorflow: a system for large-scale machine learning.” in _Osdi_, vol. 16, no. 2016. Savannah, GA, USA, 2016, pp. 265–283.
[22] A. Paszke, S. Gross, F. Massa, A. Lerer, J. Bradbury, G. Chanan, T. Killeen, Z. Lin, N. Gimelshein, L. Antiga _et al._, “Pytorch: An imperative style, high-performance deep learning library,” _Advances in neural information processing systems_, vol. 32, 2019.
[23] S.-M. Hu, D. Liang, G.-Y. Yang, G.-W. Yang, and W.-Y. Zhou, “Jittor: a novel deep learning framework with meta-operators and unified graph execution,” _Science China Information Sciences_, vol. 63, pp. 1–21, 2020.
[24] “Beautiful soup documentation,” `https://beautiful-soup-4.readthedocs.io/en/latest/`, 2024.
[25] K. Han, A. Xiao, E. Wu, J. Guo, C. Xu, and Y. Wang, “Transformer in transformer,” _Advances in Neural Information Processing Systems_, vol. 34, pp. 15 908–15 919, 2021.
[26] Y. Li and T. Yang, “Word embedding for understanding natural language: a survey,” _Guide to big data applications_, pp. 83–104, 2018.
[27] A. R. Lahitani, A. E. Permanasari, and N. A. Setiawan, “Cosine similarity to determine similarity measure: Study case in online essay assessment,” in _2016 4th International Conference on Cyber and IT Service Management_. IEEE, 2016, pp. 1–6.
[28] L. Yujian and L. Bo, “A normalized levenshtein distance metric,” _IEEE transactions on pattern analysis and machine intelligence_, vol. 29, no. 6, pp. 1091–1095, 2007.
[29] A. Shukla, H. M. Pandey, and D. Mehrotra, “Comparative review of selection techniques in genetic algorithm,” in _2015 international conference on futuristic trends on computational analysis and knowledge management (ABLAZE)_. IEEE, 2015, pp. 515–519.
[30] M. Djukanovic, G. R. Raidl, and C. Blum, “A beam search for the longest common subsequence problem guided by a novel approximate expected length calculation,” in _International Conference on Machine Learning, Optimization, and Data Science_. Springer, 2019, pp. 154–167.
[31] “The github repository of mmdnn,” `https://github.com/microsoft/MMdnn`, 2023.
[32] Z. Li, X. Ma, C. Xu, C. Cao, J. Xu, and J. Lü, “Boosting operational dnn testing efficiency through conditioning,” in _Proceedings of the 2019 27th ACM Joint Meeting on European Software Engineering Conference and Symposium on the Foundations of Software Engineering_, 2019, pp. 499–509.
[33] H. V. Pham, T. Lutellier, W. Qi, and L. Tan, “Cradle: cross-backend validation to detect and localize bugs in deep learning libraries,” in _2019 IEEE/ACM 41st International Conference on Software Engineering (ICSE)_. IEEE, 2019, pp. 1027–1038.
[34] “The github repository of theano,” https://github.com/Theano/Theano?tab=readme-ov-file, 2023.
[35] “The github repository of cntk,” `https://github.com/microsoft/CNTK`, 2023.
[36] “The github repository of lcov,” `https://github.com/linux-test-project/lcov`, 2023.
[37] “The official website of bazel,” `https://bazel.build/`, 2023.
[38] “The code coverage tool for pytorch,” `https://github.com/pytorch/pytorch/tree/main/tools/code_coverage`, 2023.
[39] Q. Guo, X. Xie, Y. Li, X. Zhang, Y. Liu, X. Li, and C. Shen, “Audee: Automated testing for deep learning frameworks,” in _Proceedings of the 35th IEEE/ACM International Conference on Automated Software Engineering_, 2020, pp. 486–498.
[40] D. Xie, Y. Li, M. Kim, H. V. Pham, L. Tan, X. Zhang, and M. W. Godfrey, “Docter: Documentation-guided fuzzing for testing deep learning api functions,” in _Proceedings of the 31st ACM SIGSOFT International Symposium on Software Testing and Analysis_, ser. ISSTA 2022. New York, NY, USA: Association for Computing Machinery, 2022, p. 176–188. [Online]. Available: `https://doi.org/10.1145/3533767.3534220`
[41] C. Yang, Y. Deng, J. Yao, Y. Tu, H. Li, and L. Zhang, “Fuzzing automatic differentiation in deep-learning libraries,” in _2023 IEEE/ACM 45th International Conference on Software Engineering (ICSE)_. IEEE, 2023, pp. 1174–1186.
[42] J. Liu, J. Lin, F. Ruffy, C. Tan, J. Li, A. Panda, and L. Zhang, “Nnsmith: Generating diverse and valid test cases for deep learning compilers,” in _Proceedings of the 28th ACM International Conference on Architectural Support for Programming Languages and Operating Systems, Volume 2_, 2023, pp. 530–543.
[43] P. Ji, Y. Feng, J. Liu, Z. Zhao, and B. Xu, “Automated testing for machine translation via constituency invariance,” ser. ASE ’21. IEEE Press, 2022, p. 468–479. [Online]. Available: `https://doi.org/10.1109/ASE51524.2021.9678715`
[44] S. Chen, S. Jin, and X. Xie, “Testing your question answering software via asking recursively,” in _2021 36th IEEE/ACM International Conference on Automated Software Engineering (ASE)_. IEEE, 2021, pp. 104–116.
[45] P. Ji, Y. Feng, J. Liu, Z. Zhao, and Z. Chen, “Asrtest: automated testing for deep-neural-network-driven speech recognition systems,” in _Proceedings of the 31st ACM SIGSOFT International Symposium on Software Testing and Analysis_, 2022, pp. 189–201.
[46] D. H. X. Yuen, A. Y. C. Pang, Z. Yang, C. Y. Chong, M. K. Lim, and D. Lo, “Asdf: A differential testing framework for automatic speech recognition systems,” in _2023 IEEE Conference on Software Testing, Verification and Validation (ICST)_. IEEE, 2023, pp. 461–463.
[47] Y. Tian, Z. Zhong, V. Ordonez, G. Kaiser, and B. Ray, “Testing dnn image classifiers for confusion & bias errors,” in _Proceedings of the acm/ieee 42nd international conference on software engineering_, 2020, pp. 1122–1134.
[48] P. Wang, Z. Zhang, Y. Zhou, and Z. Huang, “Test data augmentation for image recognition software,” in _2020 IEEE 20th International Conference on Software Quality, Reliability and Security Companion (QRS-C)_. IEEE, 2020, pp. 280–284.
[49] S. Wang and Z. Su, “Metamorphic object insertion for testing object detection systems,” in _Proceedings of the 35th IEEE/ACM International Conference on Automated Software Engineering_, 2020, pp. 1053–1065.
[50] A. Guo, Y. Feng, and Z. Chen, “Lirtest: augmenting lidar point clouds for automated testing of autonomous driving systems,” in _Proceedings of the 31st ACM SIGSOFT International Symposium on Software Testing and Analysis_, 2022, pp. 480–492.
[51] C. Li, C.-H. Cheng, T. Sun, Y. Chen, and R. Yan, “Comopt: Combination and optimization for testing autonomous driving systems,” in _2022 International Conference on Robotics and Automation (ICRA)_. IEEE, 2022, pp. 7738–7744.
[52] V. Nguyen, S. Huber, and A. Gambi, “Salvo: Automated generation of diversified tests for self-driving cars from existing maps,” in _2021 IEEE International Conference on Artificial Intelligence Testing (AITest)_. IEEE, 2021, pp. 128–135.
[53] L. Ma, F. Juefei-Xu, F. Zhang, J. Sun, M. Xue, B. Li, C. Chen, T. Su, L. Li, Y. Liu _et al._, “Deepgauge: Multi-granularity testing criteria for deep learning systems,” in _Proceedings of the 33rd ACM/IEEE international conference on automated software engineering_, 2018, pp. 120–131.
[54] Y. Sun, X. Huang, D. Kroening, J. Sharp, M. Hill, and R. Ashmore, “Structural test coverage criteria for deep neural networks,” _ACM Transactions on Embedded Computing Systems (TECS)_, vol. 18, no. 5s, pp. 1–23, 2019.
[55] L. Ma, F. Juefei-Xu, M. Xue, B. Li, L. Li, Y. Liu, and J. Zhao, “Deepct: Tomographic combinatorial testing for deep learning systems,” in _2019 IEEE 26th International Conference on Software Analysis, Evolution and Reengineering (SANER)_. IEEE, 2019, pp. 614–618.
[56] J. Kim, R. Feldt, and S. Yoo, “Guiding deep learning system testing using surprise adequacy,” in _2019 IEEE/ACM 41st International Conference on Software Engineering (ICSE)_. IEEE, 2019, pp. 1039–1049.
[57] Y. Feng, Q. Shi, X. Gao, J. Wan, C. Fang, and Z. Chen, “Deepgini: prioritizing massive tests to enhance the robustness of deep neural networks,” in _Proceedings of the 29th ACM SIGSOFT International Symposium on Software Testing and Analysis_, 2020, pp. 177–188.
