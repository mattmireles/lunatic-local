# ConFL: Constraint-guided Fuzzing for Machine Learning Framework

> **Paper metadata**
>
> - **Authors:** Zhao Liu, Quanchen Zou, Tian Yu, Xuan Wang, Guozhu Meng, Kai Chen, Deyue Zhang
> - **Published:** 2023-07-11
> - **Venue:** arXiv (no publication venue in its registry records)
> - **Identifier:** `arXiv:2307.05642v1`
> - **Source URL:** https://arxiv.org/abs/2307.05642v1
> - **Edition:** arxiv:2307.05642v1
> - **Ingest source:** `README/Papers/pdfs/2023-liu-confl-constraint-guided-fuzzing-machine-learning.pdf`
> - **PDF SHA-256:** `e120b162321355c9731a7619bbceb90e9b6064136c699b6bf1e420a8834b7a82`
> - **Evidence Digest:** `ea94de9b520bbecd33de03d4c15c93dfcd71a345d10199ea6d6c97ae9388b5d9`
> - **Ingested:** 2027-01-01
> - **Transcription method:** pymupdf4llm + clean-pdf-http.py (accounts/fireworks/routers/deepseek-v4p1-flash-1214-ultrafast, gated by check-cleanup.py)

## Related repository material

- **Plan & brief:** [Plan 002 — Verification pipeline](../Plans/002-verification-pipeline-and-ergonomics-plan.md) · [Research brief](../Guides/.briefs/inference-verification-methodology-find-papers-brief.md) — this search collected the paper for its kernel, scheduler or measurement verification method.

---

# ConFL: Constraint-guided Fuzzing for Machine Learning Framework

Zhao Liu 360 AI Security Lab China liuzhao3@360.cn

Xuan Wang 360 AI Security Lab China wangxuan3@360.cn

Quanchen Zou<sup>∗</sup> 360 AI Security Lab China zouquanchen@360.cn

Guozhu Meng

SKLOIS, Institute of Information Engineering, Chinese Academy of Sciences

China mengguozhu@iie.ac.cn

Tian Yu 360 AI Security Lab China yutian@360.cn

Kai Chen SKLOIS, Institute of Information Engineering, Chinese Academy of Sciences China chenkai@iie.ac.cn

Deyue Zhang 360 AI Security Lab China zhangdeyue@360.cn

# ABSTRACT

As machine learning gains prominence in various sectors of society for automated decision-making, concerns have risen regarding potential vulnerabilities in machine learning (ML) frameworks. Nevertheless, testing these frameworks is a daunting task due to their intricate implementation. Previous research on fuzzing ML frameworks has struggled to effectively extract input constraints and generate valid inputs, leading to extended fuzzing durations for deep execution or revealing the target crash.

In this paper, we propose ConFL, a constraint-guided fuzzer for ML frameworks. ConFL automatically extracting constraints from kernel codes without the need for any prior knowledge. Guided by the constraints, ConFL is able to generate valid inputs that can pass the verification and explore deeper paths of kernel codes. In addition, we design a grouping technique to boost the fuzzing efficiency.

To demonstrate the effectiveness of ConFL, we evaluated its performance mainly on Tensorflow. We find that ConFL is able to cover more code lines, and generate more valid inputs than state-of-the-art (SOTA) fuzzers. More importantly, ConFL found 84 previously unknown vulnerabilities in different versions of Tensorflow, all of which were assigned with new CVE ids, of which 3 were critical-severity and 13 were high-severity. We also extended ConFL to test PyTorch and Paddle, 7 vulnerabilities are found to date.

# CCS CONCEPTS

• **Software and its engineering** → **Software testing and debugging; Software reliability**.

# KEYWORDS

machine learning framework, operator collection, constraints extraction, constraint-guided fuzzing

∗Corresponding author

# 1 INTRODUCTION

Machine learning (ML) has transformed modern technology by offering efficient solutions for tasks such as image classification, speech recognition, and natural language processing. Alongside advanced algorithms, ML frameworks like TensorFlow, PyTorch, and Caffe serve as essential building blocks for machine learning services. These frameworks equip developers with comprehensive APIs for data processing, model training, and inference, thereby simplifying and expediting the creation of ML applications. As the most widely utilized machine learning framework, TensorFlow has been embraced by millions of developers and underpins machine learning systems at thousands of companies. This includes many of the world’s largest machine learning users, such as Google, Apple, ByteDance, Netflix, Tencent, Twitter, and numerous others [14].

Despite their popularity, ML frameworks are not immune to common software vulnerabilities such as stack overflow, heap overflow, and memory corruption issues. For example, TensorFlow has had 432 CVE vulnerabilities to date. Such security problems can lead to the leakage of sensitive information, arbitrary code execution, and the potential compromise of ML systems. As the use of ML applications continues to increase, the risks associated with ML frameworks can be significantly amplified. Therefore, it is essential to identify vulnerabilities in ML frameworks to mitigate these risks.

However, finding vulnerabilities in ML frameworks is challenging due to their complex implementation. A typical ML framework consists of a _frontend_ that provides APIs for developers to ease model development and a _backend_ that performs tasks such as matrix computation, model optimization, or hardware adaptation. _Operators_, which enable communication between the frontend and backend, lie in the backend but can be invoked from the frontend. As the computation unit for ML frameworks, operators are the main target for vulnerability hunting. However, identifying these operators can be a laborious task. Furthermore, operators may have multiple parameters of arbitrary types and unclear constraints, increasing the difficulty of test input generation. Regular fuzzers, such as Peach [20], AFL [11], and libFuzzer [18], either require significant engineering efforts to translate input grammar or lack knowledge of input constraints, which makes them limited in testing ML frameworks.

Recently, a line of work has made progress in fuzzing ML frameworks. For instance, DocTer [26] extract input constraints from API documentation and uses them to guide the test input generation for fuzzing machine learning API functions. FreeFuzz [24] executes collected code or models from open source with instrumentation to trace dynamic information for each covered operator, then leverages this information to perform fuzz testing. DeepRel [9] builds on FreeFuzz to share mined valid inputs between similar functions. However, DocTer, FreeFuzz, and DeepRel partially or entirely depend on API documentation, which may not always be available or well-maintained. As a result, these approaches might not cover all functions in a library’s APIs. Furthermore, not every function may be invoked in open-source code, highlighting the need for new input constraint inference techniques that do not rely on documentation or high-quality sample usages. Since API documentation can be incomplete, outdated, or inconsistent with code, the derived constraints may not be comprehensive enough, leading to less efficient testing. For instance, DocTer achieves only a 33% valid input generation rate. IvySyn [7] automatically identify DL kernel code implementations and adding fuzzing hooks to perform mutation-based fuzzing with type-aware mutations. Once a set of crashing kernels is obtained, IvySyn synthesizes high-level code snippets that can propagate the offending inputs through high-level APIs. However, IvySyn’s approach of synthesizing code snippets may not always be effective in producing evidence of the vulnerability, especially if the code is complex or the vulnerability is deeply embedded in the system.

In this work, we introduce ConFL, an approach that addresses the limitations of previous methods by automatically extracting operator constraints from source code. We choose the Python frontend as the entry point to test operators in backend C/C++ kernel code. ConFL first traverses all the operators in the source code, collecting information such as operator name, operator call chain, and parameter names. Next, ConFL extracts constraints from the source code using static taint analysis, which can be categorized into four types: environmental constraints, dependency constraints, validation constraints, and logical constraints. ConFL then constructs two types of fuzzing templates using the operator information and constraints: data templates specify the shape, type, and value of an operator’s parameters, while control templates determine the control flow of the operator. Guided by these constraints, ConFL generates high-quality, structurally and semantically valid test inputs to examine operators.

To demonstrate the effectiveness of our approach, we primarily evaluate its performance on TensorFlow. ConFL outperforms DocTer, FreeFuzz, DeepRel, and IvySyn in various aspects. ConFL demonstrates a higher code coverage, indicating its effectiveness in generating valid inputs and exploring a broader range of code paths. Furthermore, the success rate of ConFL is consistently higher, as it is able to execute more test cases without parameter errors or exceptions, ultimately leading to better vulnerability detection. Most notably, ConFL discovers 84 previously unknown vulnerabilities in different versions of TensorFlow, all of which have been assigned new CVE IDs, including 3 critical-severity and 13 high-severity vulnerabilities. We have also extended ConFL to test PyTorch and Paddle, uncovering 7 vulnerabilities to date.

**Contributions.** We make the following contributions.

- Efficient operator collection and constraint extraction: ConFL effectively collects operators from machine learning frameworks, extracting environmental constraints, dependency constraints, validation constraints, and logical constraints to build comprehensive constraint trees.

- Enhanced test data generation: Utilizing the extracted constraints, ConFL generates test input in a more guided and efficient manner, leading to a higher number of successful executions and improved code coverage compared to random generation or state-of-the-art fuzzers.

- Increased vulnerability detection: By efficiently generating valid inputs, ConFL effectively identifies vulnerabilities in ML frameworks, enhancing the security and robustness of machine learning frameworks.

# 2 BACKGROUND & PROBLEM STATEMENT

## 2.1 Typical Architecture of ML Framework

An ML framework serves as a platform that simplifies the process of creating, training, and deploying machine learning models by providing pre-built libraries and tools for developers. The core functions of an ML framework, which involve mathematical algorithms for processing data and making predictions, are implemented in the kernels. Kernels are the central components of an ML framework that handle the low-level operations required for the framework, and developers access these functions through frontend interfaces.

For instance, TensorFlow, a popular ML framework, comprises a frontend and a backend. The frontend offers programming interfaces such as Python, Java, and C++, and constructs the computation graph. The backend, on the other hand, provides the runtime environment and executes the computation graph. It comprises four layers, namely the runtime layer, computation layer, network layer, and device layer. The runtime layer receives, constructs, and orchestrates the computation graph, while the computation layer offers kernel implementations of operators. The network layer implements inter-component communication, and the device layer supports various devices such as CPU, GPU, TPU, among others.

## 2.2 Operators of Machine Learning Libraries

In this paper, our focus is on detecting vulnerabilities in operators used within machine learning frameworks. Operators serve as functions or operations that perform mathematical calculations on tensors or arrays of data, and are utilized to construct machine learning models. These operators form the building blocks of such models, and are responsible for performing tasks such as Conv3D for convolution or MaxPool for pooling. For efficient computation, operators are often developed and implemented in C/C++, while providing a Python interface to users.

We take the operator named LoadAndRemapMatrix(LARM) [13] and BoostedTreesCalculateBestFeatureSplit(BTCBFS) [12] provided in TensorFlow as examples. After analyze the description file in source code, We found that the operator LARM takes 9 parameters to load a tensor with name old_tensor_name from the

**Figure 1: Workflow of ConFL**

checkpoint and BTCBFS takes 9 parameters to calculate gains for each feature and return the best possible split information for the feature.

**Table 1: Illustrative examples of operators in Tensorflow**

| Operator | Parameter                                                                                                              |
| -------- | ---------------------------------------------------------------------------------------------------------------------- |
| LARM     | ckpt_path,old_tensor_name,row_remapping,col_remapping,initializing_values, num_rows, max_rows_in_memory,num_cols ,name |
| BTCBFS   | node_id_range,stats_summary,l1,l2,tree_complexity,min_node_weight,logits_dimension,split_type,name                     |

## 2.3 Problem Statement

Fuzzing operators pose numerous challenges, making the process significantly more intricate than fuzzing conventional software systems. One key challenge is the complexity of operator functions, which include various tasks such as file management and computation. Additionally, implementations of operators differ across architectures (e.g., CPU, GPU), which further complicates testing against all operators. Another challenge lies in the complexity of input spaces for operators. They often deal with high-dimensional input spaces, like images or text sequences, making it difficult to generate meaningful and diverse inputs for fuzz testing within these spaces.

**Motivating Example.** Table 1 lists two operators that require multiple parameters, and these parameters have different types. The primary parameter type is called Tensor, which is a multidimensional array with a uniform type, such as int, float, or string.

We manually wrote the fuzzing templates to test these operators with random data. We spent a considerable amount of time collecting the data type of the operator parameters, which include float, int, char, string, and bool. We also considered the computing characteristics of the ML framework, including the list type and the Tensor type. An example of how to fill the BTCBFS operator with test data is given below:

```
1 tensorflow.raw_ops.BoostedTreesCalculateBestFeatureSplit(
2 node_id_range=[1,7],
3 stats_summary=[[[[2.0]], [[3.]], [[3.]]]],
4 l1=[0.0],
5 l2=[0.0],
6 tree_complexity=[1.0],
7 min_node_weight=[0.7],
8 logits_dimension = 2,
9 split_type = 'equality'
10 )
```

**Figure 2: Cases for testing BTCBFS.**

However, upon running the BTCBFS test script, we encountered a type error message ‘InvalidArgumentError: hessian dim should be < 0, got -1.’

When testing BTCBFS, we narrowed the range of random data generation by analyzing the range of operator parameters in the document. For example, stats_summary is four-dimensional, and logits_dimension is an integer larger than 0. Although relatively normalized test data is generated, it still cannot be executed because valid data cannot be generated. Once the test input is invalid, the computing process will be terminated in the Python frontend, making it difficult to deeply test the specific code of the operator.At the same time, the word hessian in the error message is not in the operator parameter name list, which makes it more difficult to adjust the test data.

## 2.4 System Overview

In this paper, we focus on generating semantically valid test inputs for operators. Since extracting constraints from API documentation is incomplete and requires domain knowledge, we opt to automatically extract operator constraints from the source code. Our goal is to generate valid test inputs by leveraging constraints to pass parameter validation detection successfully in the C++ backend. To achieve this, we have developed a prototype tool called ConFL, which consists of three modules, as shown in Figure 1.

**Operator Collection.** ConFL aims to test operators, so the first step is to collect operator information. This module automatically traverses all the operators of an ML framework and collects information including operator name, operator call chain, and parameter names. Additionally, it can construct call chains to be used in fuzzing. This module is further explained in section 3.1.

**Constraints Extraction.** In this module, we extract constraints from the source code and categorize them into four categories: environmental constraints, dependency constraints, validation constraints, and logical constraints. Environmental and dependency constraints are used to restrict the execution context of operators to ensure they have access to the necessary resources for execution. Validation and logical constraints are used to generate valid and diverse test inputs to enable execution of the deeper code of the operator. We will provide a detailed description of this module in Section 3.2.

**Template Generation.** Using operator information and constraints, ConFL generates fuzzing templates, which provide an abstract representation of the operator before specific testing. There are two types of templates: data templates and control templates. Data templates specify the shape, type, and value of parameters, while control templates specify the control flow of the operator. By using the operator information, ConFL builds a skeleton for the template, and then relies on constraint information to build dependencies for different parameters. This module will be described in detail in section 3.3.

# 3 METHODOLOGY

## 3.1 Operator Collection

**Rationale for collecting operators in Python front-end code.** As previously mentioned, ML frameworks like TensorFlow can be logically divided into two parts: the frontend, which provides interfaces in various programming languages for developers, and the C/C++ backend, which aims to enhance computing efficiency. We have selected the Python frontend as the entry point for testing the backend C/C++ code for several reasons:

- (1) It is consistent with the practical scene. Most developers build neural networks for model training and inference with the Python frontend interfaces.

- (2) Python offers excellent language features. Unlike IvySyn, which tests from the C++ side, ConFL chooses the Python side as the operator’s input. The Python frontend has rich types, such as int, float, tensor, etc., which can guide the generation of valid parameters. Additionally, writing C/C++ harnesses for each operator is challenging, whereas generating operator templates automatically with Python’s reflection mechanism saves a considerable amount of time.

ML frameworks connect Python code with C/C++ code using pybind11, SWIG [21], and other methods, which are loaded into the Python runtime as modules. By selecting the Python frontend as the entry point, ConFL automatically traverses functions, classes, and modules with the help of Python’s reflection mechanism, obtaining operator package directories. With operator names and package directories, ConFL analyzes the operator’s signature and extracts parameter names, and generates an operator test template by concatenating this information.

**Algorithm.** Algorithm 1 demonstrates how ConFL collects operators and generates the test templates in detail. In the process of collecting operators, a tree structure of Module-Operator is constructed in line 1, which represents the call path of an operator from a leaf node to the root. ConFL collects modules in getMods. From line 5, we iteratively traverse all available modules. First, get modules from the parent module in line 6. Then, modules are added to the tree in lines 9-15 to obtain the full call path for each operator. Since there may be multiple call paths for an operator or a module, when a duplicate operator is detected, the one with the shortest call path is preserved, as shown in lines 10-12. Finally, return modules which contains all modules in the ML library. After collecting modules, ConFL gathers operators from modules with function getOps. It traverses modules from line 18, gets operators from each module in line 20, and adds operators to the tree in lines 22-27. Similar to getMods, duplicated operators are taken into consideration in lines 23-25. Eventually, after collecting all operators, traverse the Module-Operator tree and generate harness for each operator.

As a result, there are 9689 operators in total after the initial collection. Without any omission or manual writing, ConFL can automatically generate test templates for all interfaces in TensorFlow.

**Further selection and deduplication.** ConFL automatically analyses the security of C/C++ backend through the Python frontend interface. Therefore, ConFL will remove the operators whose computation can be accomplished in the frontend. For example, tensorflow.experimental.dtensor.job_name() doesn’t execute codes in C/C++ backend, so it will not be tested later.

With the Python’s id function, we obtain unique interfaces identified by the memory addresses. However, we have observed that even when different Python interfaces possess distinct implementations, their corresponding C function call chains might be identical. To address this, ConFL further deduplicates operators by considering both the operator parameters and their call chain. As illustrated in Figure 3, the three interfaces shown share the same parameters, and the second and third interfaces have identical call chains. Consequently, we only generate test templates for the first two interfaces.

1 OP: tensorflow.reshape(tensor=[1,2],shape=[1,2])
2 Path: Dispatch -> TFE_Py_FastPathExecute -> TFE_Py_Execute
3
4 OP: tensorflow.raw_ops.Reshape(tensor=[1,2],shape=[1,2])
5 Path: TFE_Py_FastPathExecute -> TFE_Py_Execute
6
7 OP: tensorflow._compat.readers.array_ops.gen_array_ops.reshape(
8 tensor=[1,2],shape=[1,2])
9 Path: TFE_Py_FastPathExecute -> TFE_Py_Execute

Figure 3: Function call chain in C++

### **Figure 3: Function call chain in C++**

**Adaptility.** In the process of generating operator test templates, different ML framework frontends may have different implementation types. Taking the Python frontend as an example, there are functions or classes. For functions, the calling statements will be automatically constructed. For classes, an instance of the class will be generated first, and then the calling codes.

# **3.2 Operator Constraints Extraction**

The runtime behavior of an operator is dependent on the input data and the environment in which it is executed. ConFL meticulously extracts constraints within operators to ensure comprehensive coverage. We define the conditions necessary for an operator’s successful execution as constraints and classify them into four types, including environmental constraints, dependency constraints, validation constraints and logical constraints. By thoroughly examining these constraints, ConFL achieves higher code coverage and uncovers vulnerabilities hidden in deep execution paths (described in detail in Section 4).

_3.2.1 Environmental Constraints._ In ML framework, there are various execution options available, and we refer to the constraints that determine the choice of execution mode as environmental constraints. For example, TensorFlow primarily offers two modes of executing operations: Eager Execution and Graph Execution. Eager execution is an imperative programming mode in which TensorFlow operations are executed immediately as they are called from Python. This mode is more intuitive and flexible, allowing for

| **Alg**          | **orithm 1:**Operators Collection                                        |
| ---------------- | ------------------------------------------------------------------------ |
| **In**<br>       | **put:**A specific ML library:_𝑚𝑙𝐿𝑖𝑏_<br>                                |
| **O**            | **utput:**A Module-Operator Tree:_𝑡𝑟𝑒𝑒_                                  |
| **1** tr         | ee.init(mlLib)                                                           |
| **2 Fu**         | **nction**getMods(_𝑝𝑎𝑟𝑒𝑛𝑡𝑀𝑜𝑑_)**:**<br>                                  |
| **3**            | modules = Queue()                                                        |
| **4**            | modules.put(mlLib)                                                       |
| **5**            | **while**_modules not empty_**do**                                       |
| **6**            | parentMod = modules.get()                                                |
| **7**            | mods = getModMembers(parentMod)                                          |
| **8**            | parentModPath = getModInfo(parentMod)                                    |
| **9**            | **for**_mod in mods_**do**                                               |
| **10**           | **if** _mod is duplicated_ **then**                                      |
|                  | // preserve the shortest call path when                                  |
|                  | the same modules exists                                                  |
| **11**           | **if** _len(path(mod)) >_<br>_len(path(parentModPath+mod.name))_**then** |
| **12**           | tree.moveNode(mod, parentMod)                                            |
| **13**           | modules.put(mod)                                                         |
| **14**           | tree.addNode(mod, parentMod)                                             |
| **15**           | **return**_modules_                                                      |
| **16 Fu**        | **nction**getOps(_𝑚𝑜𝑑𝑢𝑙𝑒𝑠_)**:**                                         |
| **17**           | **while**_modules not empty_**do**                                       |
| **18**           | parentMod = modules.get()                                                |
| **19**           | ops = getOpMembers(parentMod)                                            |
| **20**           | parentModPath = getModInfo(parentMod)                                    |
| **21**           | **for**_op in ops_**do**                                                 |
| **22**           | **if** _op is duplicated_ **then**                                       |
|                  | // preserve the shortest call path when                                  |
|                  | the same ops exists                                                      |
| **23**           | **if** _len(path(op)) >_                                                 |
|                  | _len(path(parentModPath+op.name))_**then**                               |
| **24**           | tree.moveNode(op, parentMod)                                             |
| **25**<br>**26** | tree.addNode(op, parentMod)<br>**return**tree                            |

easier debugging and experimentation. With eager execution, users can work with TensorFlow operations just like any other Python operations, and there is no need to explicitly build a computational graph before executing it. Graph execution, also known as static computation graph, is the traditional mode of execution in TensorFlow. In this mode, users first define a computational graph that represents their model or algorithm, and then TensorFlow executes the graph in an optimized manner using a session. Graph execution offers performance benefits through various optimizations like parallelism, distributed execution, and efficient memory allocation.

Since TensorFlow 2.0, eager execution is the default mode, but users can still use graph execution through the tf.function decorator, which converts user’s Python code into a static graph. This allows users to leverage the benefits of graph optimizations while keeping the flexibility of eager execution.

Besides, Tensorflow use a domain-specific compiler named Accelerated Linear Algebra(XLA) for linear algebra to accelerate computaion.

**Table 2: Environmental Constraints**

| Category          | Type            | Constraints                     |
| ----------------- | --------------- | ------------------------------- |
| Execution Mode    | Eager execution | -                               |
|                   | Graph execution | @tf.function                    |
|                   | XLA             | @tf.function(jit_compiler=True) |
| Architecture Mode | CPU             | -                               |
|                   | GPU             | with tf.device(’/device:GPU:2’) |
|                   | TPU             | TPUClusterResolver(tpu=”)       |

_3.2.2 Dependency Constraints._ Dependency constraints refer to the parameter constraints that an operator must satisfy before actual execution. If the types and data of the parameters do not meet the operator’s requirements, the execution of the operator will not commence. We divide dependency constraints into resourcedependent constraints and operation-dependent constraints.

**Resource-dependent constraints.** Various types of parameters are required during the computation process of ML framework operators. In TensorFlow, besides simple types such as int and float, there are also special types like resource and variant. The resource type represents a handle to a mutable, dynamically allocated resource, while the variant type represents data of an arbitrary type[10]. Based on the composition characteristics of operator parameters, we classify the types into two categories according to their complexity. All types in TensorFlow are shown in Table 3.

- (1) Basic types: Scalar like int, float, complex, char and string.

- (2) Composite types: Basic tensor, which is a combination of basic types. Resource tensor, such as a file handler or a series of codes.

**Table 3: Operator Types.**

| Basic Type | Composite Type    |                 |
| ---------- | ----------------- | --------------- |
|            | Basic Tensor      | Resource Tensor |
| bool       | DT_INT8/16/32/64  | DT_RESOURCE     |
| int        | DT_UINT8/16/32/64 | DT_VARIANT      |
| float      | DT_BOOL           | CODE            |
| string     | DT_COMPLEX64/128  | FILE            |
| char       | DT_QINT8/16/32    |                 |
|            | DT_QUINT8/16      |                 |
|            | DT_HALF           |                 |
|            | DT_FLOAT          |                 |
|            | DT_DOUBLE         |                 |
|            | DT_BFLOAT16       |                 |
|            | DT_STRING         |                 |

In the code repositories of ML frameworks like TensorFlow and Paddle[18], operator description files are typically used to dynamically generate code at compile time or track historical changes in operator code. TensorFlow’s operator description file is called ops.pbtxt (located in source code), which contains the operator name, parameter name, and type. By parsing the aforementioned parameter information, ConFL can obtain the types of all parameters. For example, ckpt_path is a tensor of DT_STRING type, and num_rows is a tensor of DT_FLOAT type. Additionally, the return value types can be extracted, such as the result of LoadAndRemapMatrix being a tensor of DT_FLOAT type.

After parsing the type and value information of each parameter of LoadAndRemapMatrix, ConFL generates the following intermediate description:

- 1 'ckpt_path': ['DT_STRING'],

- 2 'old_tensor_name': ['DT_STRING'],

- 3 'row_remapping': ['DT_INT64'],

- 4 'col_remapping': ['DT_INT64'],

- 5 'initializing_values': ['DT_FLOAT'],

- 6 'num_rows': ['int'],

- 7 'num_cols': ['int'], 8 'max_rows_in_memory': ['int']

### Figure 4: The parameters’ type of LoadAndRemapMatrix.

We find that there are dependencies between different operators, which means the output of one operator is used as the input of another operator. However, such construction of parameters is not reflected in the documentation or source code. We call this constraint as resource-dependent constraints. and we save the output type of the successfully executed operators. By analyzing the operator type, we can abstract the resource-dependent constraints to construct correct parameters.

Different operators may depend on various types of file data, making manual generation a labor-intensive task. For instance, LoadAndRemapMatrix requires loading a model file in ckpt format during the execution process. Since the input parameter data type is string, it represents the storage path of the model file. If the data of the string type is mutated, the operator cannot read the model file data during execution, resulting in execution failure.

To address this issue, we propose to automatically extract relevant file pre-constraints with the assistance of test cases. TensorFlow contains an extensive collection of test cases. When testing a specific operator, the test case will include the code for the predeployment environment, such as generating the specified file. The code for the LoadAndRemapMatrix test is stored in checkpoint_ops_test.py, which contains the following code:

- 1 class LoadAndRemapMatrixTest(test.TestCase): 2 def setUp(self): 3 ... 4 matrix = variable_scope.get_variable( 5 'matrix', 6 dtype=dtypes.float32, 7 ...)

- 8 save = saver.Saver([matrix]) 9 save.save(...)

### Figure 5: LARM’s testcase.

By instrumenting the LoadAndRemapMatrix operator and monitoring the execution path of the drive letter, we can identify the corresponding file generated when the test case is executed.

**Operation-dependent constraints.** Operators are the smallest computing units in ML frameworks. According to our analysis, most operators have few calling dependencies, allowing for individual testing. However, some parameters may be of special types that require results generated by other operators as their inputs. ConFL identifies operators such as pop, push, and close through keyword matching, extracts the operator entity, and tests the operators with the same entity as a single group. For instance, Stack-related operators, like StackPop, StackPush, and StackClose, all share the Stack main body and construct relevant data for testing through built-in test sequences.

Different operators may operate on the same entity, such as Stack. If testing is performed only for a single operator, the operation dependency might not be satisfied. For example, the Push operation first requires initializing a Stack, while the Pop operation needs both the initialized stack as a parameter and data in the Stack, requiring the execution of the Push operation. We refer to the preceding operations that ensure the smooth execution of operators as operation-dependent constraints.

Operator names typically describe their functions semantically, such as StackClose, StackPush, and StackPop. By conducting part-of-speech analysis, we can identify the operations and entities within the operator name and consider different operators acting on the same entity as a set. In terms of operator execution sequence, if a test case detects that operators in the set are called in a specific order through the hook method, the relevant sequence is saved. If no relevant test exists in the test case, operation dependencies are determined through random execution.

During part-of-speech determination, since the position of a word affects the part-of-speech judgment, we shift the sequence after word segmentation to the left and save the verb part-of-speech tokens identified in all operators. After excluding the verb tokens, we assess the operator’s name, and ultimately cluster the operators of the same subject.

- 2 LookupTableRemove ['Remove'] 3 4 ReaderReadUpTo ['Read'] 5 ReaderRestoreState ['Restore'] 6

- 7 Stack ['Stack']

- 8 StackClose ['Stack', 'Close'] 9 StackPush ['Push']

**Figure 6: The operator’s name and operation.**

### 3.2.3 Validation Constraints

Environmental constraints and dependency constraints are mainly used to arrange the execution environment of the operator, so that the operator can have executable resources, but the execution conditions of the operator is also related to the constraints of input parameters. For example, the explicit shape, type and value constraints of every parameter in BTCBFS are obtained with the above methods. However, we find that there are dependencies between parameters. For example, the third value of stats_summary in operator BTCBFS needs to be larger than logits_dimension.

Validation constraints in operators refer to the parameter’s conditions or rules that must be satisfied for the code to execute correctly and produce the expected output. These constraints play a crucial role in ensuring data integrity, maintaining API stability, and preventing errors or exceptions during the execution of a operator. If input parameters do not satisfy semantic rules, test cases often fail the semantic checks and falter in the shallow code of the operator. Consequently, only a small portion of inputs generated from generic generation-based fuzzing reaches the operator execution stage, where deep bugs typically hide, leaving a large part of the operator code unreached.

In this section, we propose a constraint extraction technique for operators. It can analyze the source code of operators, locate semantic checking statements, extract specific values compared with parameters, and ultimately perform as validation constraints. The validation constraints can be categorized into type constraints and numerical constraints, which serve as a guide for generating valid parameters in the subsequent stages of testing. The process consists of three main steps: first, compiling the source code into LLVM’s[16] intermediate representation (IR) using clang[17].; second, specifying taint sources, propagations, and sinks; and finally, extracting constraints at the taint sinks.

In Tensorflow, operators are implemented by extending OpKernel and overriding the compute method. Operator parameters are divided into input and attr, as indicated by the ① symbol in Figure 8. Inputs are tensors with mutable values, while attrs remain constant from step to step. The operator receives the attr parameter in the constructor, and the input parameter in the compute method. As a result, we select context->GetAttr (dotted box in Figure 8) and context->input (solid box in Figure 8) as sources. The first parameter of the function is the name of the Python positional parameter, while the second parameter represents the specific parameter name. We have identified seven types of source points:

- 1 context->input(INDEX) 2 context->input("VARNAME", &VAR) 3 context->input_list("VARNAME", &VAR));

- 4 context->mutable_input(INDEX, _);

- 5 context->mutable_input(VARNAME, &VAR, _));

- 6 context->mutable_input_list("VARNAME", &VAR)); 7 context->GetAttr("VARNAME", &VAR));

### Figure 7: The operator’s name and operation.

As the operator primarily computes using input parameters, the return value of the function that retrieves inputs is designated as the taint source. Instructions such as load, store, and getelementptr act as the primary targets for taint propagation analysis. When a tainted variable is present in the operands of an instruction, the return variable of that instruction is marked as tainted. Taint propagations are denoted by ② in Figure 8.

## Figure 8: BTCBFS Constraints Extraction Example

Identifying taint sinks is a critical aspect of the taint analysis method used in this approach. After extensive analysis, it was found that most machine learning frameworks utilize macros to evaluate the validity of operator parameters within the source code. Examples include OP_REQUIRES in TensorFlow, TORCH_CHECK in PyTorch, and PADDLE_ENFORCE_EQ in Paddle. The operator BTCBFS employs the OP_REQUIRES macro to determine the relationship between the stats_summary and logits_dimension parameters. If the test data fails to meet the constraints, an error is reported and the process is terminated.

The macro’s second parameter is an expression, as indicated by the red background in Figure 8, while the third parameter is an error output statement. When the expression is false, an output function is called to print the error statement. In reality, the evaluation of an expression in IR is represented as a conditional jump instruction, with its jump target basic block containing an error output function or a check function. As a result, taint sinks are identified based on the following three characteristics:

(1) It is a conditional jump instruction.

(2) The jump condition contains tainted variables.

(3) There is either an error output function or a check function in the jump target basic block.

At taint sinks that satisfy the above characteristics, the jump conditions are extracted as operator constraints. Finally, simplify and revise the extracted constraints to a readable form.

| **Algorithm 2:** Constraints Extraction             |
| --------------------------------------------------- |
| **Input:** taint and statement                      |
| **Output:** constraints of parameters: C            |
| **1 Function** HandleFor(_𝑡𝑎𝑖𝑛𝑡, 𝑠𝑡𝑚𝑡_)**:**        |
| // If taint in ForStmt’s body, and the condition in |
| taints, add the condition to tree                   |
| **2 if** _taint in stmt.body.sink_ **then**         |
| **3** C.add(convertToCons(stmt.body.sink))          |
| **4 Function** HandleIf(_𝑡𝑎𝑖𝑛𝑡, 𝑠𝑡𝑚𝑡_)**:**         |
| // If taint in IfStmt’s body, add the condition and |
| the sink to tree                                    |
| **5 if** _stmt.body.sink_ **then**                  |
| **6** C.add(convertToCons(stmt.body.sink))          |
| **7** C.add(convertToCons(stmt.cond))               |

Validation constraints, as indicated by the red background in Figure 8, are related to parameter’ validation checking. As demonstrated in the example in Figure 8, ③ represents validity detection. If the detection fails, the subsequent calculation functions cannot proceed as expected.

For validation constraints, ConFL not only extracts the topmost linear sequence but also analyzes the loop structure, as demonstrated in Algorithm 2. When it is determined that the loop body contains only valid detection statements, these validity statements are extracted as constraints.

_3.2.4 Logical Constraints._ We refer to the constraints derived from an if-else branch statement in operators as logical constraints. Logical constraints(brown background in Figure 8) are more present in branch judgment. For example, The detection at _○_ II is a logical judgment and is located within the branch judgment, which is related to the specific code logic function.

ConFL adds support for logical constraints by constructing a constraint tree. As in the case of _○_ II in the example, ConFL first determines whether there is a taint in the if statement. If so, it adds the constraint to the constraint tree and then analyzes the legal judgment statement within the if statement block.

Using a constraint tree, ConFL can choose one of the branches to generate fuzzing templates. However, the extracted constraints are at the IR level, which corresponds to the backend C/C++ code. Since ConFL directly calls the Python frontend interface, Python-level constraints are needed as guidance for data generation. In other words, there is a gap between IR constraints and Python parameters. Therefore, it is crucial to elevate the IR constraints to the Python frontend form, making them easily recognizable during fuzzing.

Consider the LARM operator as an example; constraints generated by ConFL are illustrated in Figure 9.

1 len(ckpt_path_t) == 1

2 len(row_remapping.shape()) == 1

3 len(row_remapping) == num_rows

4 len(col_remapping) == num_cols

### Figure 9: Constraint information of the operator LARM.

The constraints above include both shape requirements of parameters and dependencies between parameters. For instance, row_remapping must be one-dimensional, and its length should equal the value of num_rows.

## 3.3 Fuzzing Template Generation

Based on operator information and operator constraints, ConFL generates operator fuzzing templates. These templates do not contain specific fuzzing data for the operator parameters but instead build a test skeleton. In the actual test process, ConFL selects corresponding test data according to the template. The templates are divided into control templates and data templates based on their functions.

**Control Template.** The control template primarily sets the operator’s executable environment, parameter position, parameter type, and other information. By performing topological sorting according to the constraint tree, ConFL first generates a single-parameter template and then creates other parameter templates that depend on this parameter.

Furthermore, when generating control templates, we propose a grouping test for data multiplexing. This is because different Python interfaces may share the same C/C++ backend in TensorFlow. For example, both ArgMax and ArgMin in Python correspond to ArgOp in C++. This is due to the registration mechanism in ML frameworks, which adds various operators, such as REGISTER_OPERATOR for PaddlePaddle, REGISTER_PRIMITIVE_EVAL_IMPL for MindSpore, and REGISTER_KERNEL_BUILDER for TensorFlow. With such a registration method, ConFL establishes correspondence between operators in different languages, enabling parameter data reuse. As previously mentioned, ArgMax and ArgMin share the same parameters: input, dimension, and output_type.

**Data Template.** First, ConFL generates a data template and fills it with parameter information in the form of name-value pairs. ConFL replaces the placeholder with a symbol of the corresponding shape or type according to the explicit information extracted and generates specific values based on the symbol.

By saving the shape and type symbols representing the data, we categorize the generated data to prevent creating too many duplicate parameters. Given the numerous computational steps in ML frameworks, ConFL selects values from a special value set (e.g., boundary value, zero, big integer) when generating specific values. This approach reduces the range of generated parameters and prevents different data from executing the same path while preserving vulnerability detection capability. ConFL then verifies if the parameters satisfy the constraints. If not, it takes targeted modification measures, making simple modifications to the shape or value while retaining the original data characteristics. This lightweight approach saves effort compared to regenerating. Since parameters are checked and modified by explicit and implicit constraints, the operator execution success rate significantly improves.

Based on the constraints in Figure 9, ConFL generates a template containing "’col_remapping’: [DI]*num_rows". "DI" is a data template conforming to the parameter col_remapping type, representing the use of integer numbers in specific tests. The length of this parameter must equal num_rows. By applying this template, the following test data in Figure 10 can be generated.

| 1<br>2 | para = {<br>'ckpt_path': 'bundle_checkpoint', |
| ------ | --------------------------------------------- |
| 3      | 'old_tensor_name': 'some_scope/matrix',       |
| 4      | 'row_remapping': [1],                         |
| 5      | 'col_remapping': [2147483649]*1073741824,     |
| 6      | 'initializing_values': [],                    |
| 7      | 'num_rows': 1,                                |
| 8      | 'num_cols': 1073741824,                       |
| 9      | 'max_rows_in_memory': -1,                     |
| 10     | }                                             |

**Figure 10: Parameters generated for the operator LARM based on the constraints.**

# 4 EVALUATION

## 4.1 Implementation

The operator collection is implemented using 1K lines of Python code, which parses the operator description and analyzes the source code. In the process of obtaining interfaces, we modified the Python interpreter - CPython, to monitor the function call chain and determine whether the interface calls C functions. We chose to modify CPython to determine if a C function is called rather than analyzing pybind11 because some interfaces use SWIG, and different function names can be passed to the same C interface, such as the function TFE_Py_FastPathExecute.

In the constraint extraction part, we use 500 lines of Python code to extract environmental constraints and dependency constraints. To extract validation constraints and logical constraints, we use 1K lines of C++ code to implement path-insensitive taint analysis based on LLVM.

Additionally, we use 2K lines of Python code to implement operator test template generation and operator test input generation.

This section evaluates TensorFlow 2.8 using the method introduced in Chapter 3, primarily focusing on the following four aspects:

**RQ1.** How effective is ConFL in collecting operators? **RQ2.** Are operator constraints helpful for parameter generation? **RQ3.** Can ConFL find vulnerabilities in real-world applications?

The machine used for running the experiments is equipped with Intel Xeon E5-2630 2.20 GHz CPU, Tesla P4 GPU, 128GB RAM, Ubuntu 20.04 LTS, and Python3.8.

## 4.2 Effectiveness of Operator Collection

Unlike collecting operator information from documents, ConFL collects operators by analyzing the codes of ML framework itself, and the operator can be directly called for fuzzing. When adapting to the newest version, ConFL automatically extracts operators of the version without re-collect public code segments or re-analyze operator documents.

ConFL primarily tests the raw_ops module, consisting of 1,355 operators. Out of these, 24 operators are deprecated or meaningless, like the Abort operator, leaving 1,331 valid operators in the raw_ops module for testing.

Out of the remaining 1,331 operators, 65 depend on TPU, including operators like SendTPUEmbeddingGradients. Although ConFL is theoretically capable of detecting these operators, hardware limitations prevented their inclusion in our experiment. Consequently, we selected 1,266 non-TPU-dependent operators as test targets.

Additionally, other modules can be tested by ConFL, such as the IO module, where CVE-2020-26269 was found.

**Figure 11: Statistics of operator parameters**

Figure 11 displays the distribution of operator parameter counts, with 976 operators having 2 to 6 parameters. The most common count is 3 parameters, found in 232 operators. Four operators have over 20 parameters, and on average, each operator has 5 parameters.

**Answer to RQ1:** ConFL collects operators with a total number of 1,355, of which 1,331 operators are valid. After excluding operators that rely on hardware, We randomly select 400 of the 1,266 operators as test targets.

# 4.3 Effectiveness of Operator Constraints Extraction

**Table 4: Constraints Counts**

| Constraints               | Counts |
| ------------------------- | ------ |
| Environmental Constraints | 6      |
| Dependency Constraints    | 23     |
| Validation Constraints    | 1,519  |
| Logical Constraints       | 98     |

We collect 6 environmental constraints through expert experience. Although the number of environmental constraints is relatively small, they are very effective. When compared to tests that do not apply these constraints, more new code can be executed, and vulnerabilities can be found. ConFL extracts 23 dependency constraints after analyzing the operator’s information. By using dependency constraints, some operators can be executed successfully. The success of an operator’s execution is directly related to whether the parameters can pass validation verification. Due to the complexity of the types and numbers of operators, 1519 validation constraints are extracted. Similarly, the introduction of functional constraints allows us to build a complete constraint tree that covers a sufficient amount of code.

**Table 5: Validation Constraints Classification of a Single Parameter**

| ndim | shape | size | value | dtype |
| ---- | ----- | ---- | ----- | ----- |
| 837  | 92    | 202  | 92    | 15    |

**Table 6: Validation Constraints Classification among Parameters**

|       | ndim | shape | size | value |
| ----- | ---- | ----- | ---- | ----- |
| ndim  | 1    |       |      |       |
| shape | 10   | 199   |      |       |
| size  | 3    | 16    | 12   |       |
| value | 11   | 17    | -    | 12    |

We classify the validation constraints into two types: constraints related to a single parameter and constraints among parameters. Moreover, we describe a parameter from various perspectives. ndim represents the number of dimensions, shape refers to each dimension of a tensor, size is the number of elements, value describes the specific value, while dtype indicates the type of a parameter. As shown in Table 5, the ndim-type has the largest proportion of single parameter constraints. For example, in ArgMax, we obtain the constraint “dimension.ndim == 0" to restrict the ndim of parameter dimension. In Table 6, the rows and columns specify the attribute constraints among parameters. For instance, the “10" indicates that there are 10 constraints between shape and ndim, such as “input.ndim > block_shape.shape[0]" for operator BatchToSpaceND.

# 4.4 Effectiveness of Constraint-guided operator input Generation

In this experiment, we set up two comparison on code coverage: Compared with random generation (Atheris) and compared with state-of-the-art(SOTA) fuzzers. With the consideration of various SOTA fuzzers can not cover all opertors, we first conduct a experiment on comparison with Atheris in 1,266 operators. Then we select 400 operators that all the SOTA fuzzers can cover commonly, then conduct another experiment on comparison with SOTA fuzzers. **Compared with random generation.** We separately employ Atheris and ConFL to generate 10,000 test inputs for each operator, and record the number of successful executions. We define a successful execution as one that triggers either a crash or normal exit, while an unsuccessful execution is one that fails due to a parameter error, such as a Python code exception. The test result show that Atheris achieves a total of 669,249 successful execution times for all tested operators, while ConFL reaches 3,534,170 times. The increase rate amounts to 428.08%, demonstrating that ConFL significantly improves the validity of the generated inputs.

Furthermore, we examined the relationship between the increase rate and the number of parameters. We organized the operators based on their parameter count and assigned an ID to each. Figure 12 illustrates the increase rate of ConFL compared to Atheris. The average increase rate for all operators is 625.94%; operators with 5 parameters experience the highest growth rate at 1,417.94%. Although the increase rate declines as the number of parameters grows, ConFL still outperforms Atheris significantly. This suggests that when an operator has few parameters, it can be successfully executed using random data generation. However, as the number of parameters rises, the limitations of random generation become more evident, and the benefits of constraint-based generation grow more pronounced.

**Figure 12: Average Growth Rate**

**Figure 13: Coverage with constraint**

Concerning code coverage, Figure 13 displays the results. We fuzzed 1,266 operators for 20 minutes. Through the code coverage analysis, we discovered that the coverage state stabilizes at 20 minutes, with Atheris covering only 4,929 lines of code. This suggests that the majority of inputs are invalid, causing stagnation in the validation checking. In contrast, using constraints, ConFL’s code coverage not only increased rapidly in the first 5 minutes but also sustained steady growth during the subsequent testing. Within the limited time, ConFL increased the coverage by 228.83% compared to Atheris, demonstrating the efficiency of ConFL in generating valid inputs.

**Compared with state-of-the-art fuzzers.** We compare ConFL with state-of-the-art (SOTA) fuzzers, including DocTer, FreeFuzz, DeepRel, and IvySyn. Since some SOTA fuzzers cannot cover all 1,226 operators, we select 400 operators that all the SOTA fuzzers can commonly cover for fairness as the benchmark, using Atheris as the baseline. Regarding test time settings, we utilize all the fuzzers to test each operator in the benchmark for 20 minutes. Subsequently, we record the total code coverage of all operators in the benchmark. As depicted in the figure14, the results of the testing show that ConFL consistently outperforms DocTer, FreeFuzz, DeepRel, and IvySyn in code coverage metrics. The figure illustrates the code coverage achieved by each fuzzer, with ConFL achieving significantly higher coverage compared to its counterparts. This indicates that ConFL is more effective in generating valid inputs and exploring a broader range of code paths.

**Figure 14: Comparison on Code Coverage with SOTA Fuzzers**

**Answer to RQ2:** Constraints are helpful for generating valid inputs of operators, and largely improve the success rate of execution. Additionally, our constraint-based approach significantly increases code coverage of operators compared with state-of-the-art fuzzers.

# 4.5 Effectiveness of Vulnerability Detection

The vulnerability detection results of ConFL when applied to the TensorFlow framework are presented in Table 7. ConFL successfully identified a total of 84 vulnerabilities within the TensorFlow framework, all of which have been confirmed and assigned CVE numbers. A selection of representative vulnerabilities is detailed in the table, while a comprehensive list can be found in [2].

**Table 7: TOP 5 vulnerability type of TensorFlow Framework**

| Framweork  | Type | Example Operator           | Example CVE    |
| ---------- | ---- | -------------------------- | -------------- |
| Tensorflow | OOB  | SparseBincount             | CVE-2021-41226 |
|            | NPE  | Conv2D                     | CVE-2021-41209 |
|            | FPE  | AvgPoolGrad                | CVE-2022-21725 |
|            | IOF  | StringNGrams               | CVE-2022-21733 |
|            | UAF  | BoostedTreesCreateEnsemble | CVE-2021-37652 |

**Vulnerability Type Analysis.** As depicted in Table 7, the 84 discovered vulnerabilities are classified according to their types, with the top five types being Out of Bound (OOB), Null Pointer Exception (NPE), Floating Point Exception (FPE), Integer Overflow (IOF), and Use After Free (UAF). Here, we provide a brief overview of each vulnerability type along with corresponding examples:

- Out of Bound (OOB): OOB vulnerabilities occur when an operation accesses memory outside of its intended bounds, potentially leading to data corruption, crashes, or security breaches. One such example is CVE-2021-41226, which corresponds to the TensorFlow operator SparseBincount.

- Null Pointer Exception (NPE): NPE vulnerabilities arise when a program attempts to access or manipulate an object via a null pointer reference, potentially causing unexpected behavior, crashes, or security issues. A notable instance is CVE-2021-41209, associated with the TensorFlow operator Conv2D.

- Floating Point Exception (FPE): FPE vulnerabilities involve errors in floating-point operations, such as division by zero or overflow, which can result in crashes or incorrect calculations, impacting the system’s reliability. An example of an FPE vulnerability is CVE-2022-21725, related to the TensorFlow operator AvgPoolGrad.

- Integer Overflow (IOF): IOF vulnerabilities occur when an integer operation produces a value too large or too small to be represented by the integer type, potentially leading to data corruption, crashes, or other unintended consequences. An instance of an IOF vulnerability is CVE-2022-21733, corresponding to the TensorFlow operator StringNGrams.

- Use After Free (UAF): UAF vulnerabilities happen when a program continues to use a memory object after it has been freed, potentially resulting in crashes, data corruption, or security exploits. An example of a UAF vulnerability is CVE-2021-37652, linked to the TensorFlow operator BoostedTreesCreateEnsemble.

In summary, the application of ConFL to the TensorFlow framework led to the identification of 84 vulnerabilities, spanning a range of types. By understanding and addressing these vulnerabilities, developers can work towards enhancing the security, stability, and reliability of the TensorFlow framework.

**Causality Analysis.** By analyzing 84 vulnerabilities detected by ConFL in TensorFlow, we have identified the causality of these vulnerabilities and classified them into three categories: shape, type, and value, as displayed in Table 8.

Regarding shape, a zero-dimensional vector may lead to NPE, OOB, and FPE vulnerabilities, such as CVE-2021-37672. Alternatively, a large value may cause OOB and NPE vulnerabilities, exemplified by CVE-2021-37655. In terms of type, an incorrect tensor type value can trigger Denial of Service (DoS) vulnerabilities, as seen in CVE-2020-26268. Concerning value, tensor data or parameter values of zero can result in FPE and OOB vulnerabilities, such as CVE-2022-21725; large integer values can lead to OOB, IOF, and Type Confusion (TC) vulnerabilities, as in the case of CVE-2022-21727; and negative values can cause OOB and IOF vulnerabilities, as demonstrated by CVE-2022-21733.

**Table 8: Causality of Vulnerabilities**

| Category | PoC Input | Vulnerability Type | Example CVE    |
| -------- | --------- | ------------------ | -------------- |
| Shape    | zero dim  | NPE, FPE, OOB      | CVE-2021-37672 |
|          | big index | OOB, NPE           | CVE-2021-37655 |
| Type     | string    | DoS                | CVE-2020-26268 |
| Value    | zero      | FPE, OOB           | CVE-2022-21725 |
|          | big int   | OOB, IOF, TC       | CVE-2022-21727 |
|          | negative  | OOB, IOF           | CVE-2022-21733 |

We find that current ML frameworks prioritize performance and functionality over security, lacking comprehensive user input validation, particularly for empty arrays and empty handlers. Additionally, the computational nature of machine learning algorithms results in frequent floating-point and integer overflow issues. Lastly, the interdependent relationships between ML framework operator parameters may generate valid parameters that still impact other parameters and cause computational problems.

**Case Study.** In the following, we discuss a vulnerability example to illustrate how ConFL can effectively generate valid inputs, enabling efficient detection of vulnerabilities in real-world ML frameworks.

ConFL identified an out-of-bound read vulnerability in the BTCBFS operator. The vulnerability Proof of Concept (PoC) demonstrates that the parameter split_type is a string with only two valid values: inequality or equality. Simultaneously, there is a validation constraint between the stats_summary and logits_dimension parameters: the dimension of stats_summary is related to the value of logits_dimension. ConFL continually generates valid parameters based on operator constraints to probe deeper vulnerabilities in the code. In this example, considering shape, type, and value constraints, the parameter range of split_type is limited. ConFL also generates valid data for stats_summary and logits_dimension parameters, utilizing the constraints. These methods help avoid wasting time and computational resources on shallow code.

```
1 tensorflow.raw_ops.BoostedTreesCalculateBestFeatureSplit(
2 node_id_range=[0x400000,0x400001],
3 stats_summary=[
4 [[[2.0, 3.0]], [[3., 3.]], [[3., 3.]]],
5 [[[3., 4.]], [[5., 6.]], [[6., 6.]]]
6 ],
7 l1=[0.0],
8 l2=[0.0],
9 tree_complexity=[1.0],
10 min_node_weight=[0.7],
11 logits_dimension = 1,
12 split_type = 'equality'
13 )
```

**Figure 15: PoC for BTCBFS.**

### Figure 15: PoC for BTCBFS.

Finally, ConFL dicovers this vulnerability located in BTCBFS operator with a boundary value of the parameters, which leads to an out-of-bound access. As shown in the source code below, the parameter node_id takes the value of the input parameter node_id_range , which may exceed the range of stats_summary. Then, the pointer of stats_mat will point to an out-of-control address.

- 1 ConstMatrixMap stats_mat(&stats_summary(node_id, 0, 0, 0), ...);

- 2

- 3 const Eigen::VectorXf total_grad =

- 4 stats_mat.leftCols(logits_dim).colwise().sum();

### Figure 16: Source code that cause the vulnerability in BTCBFS.

**Table 8: Causality of Vulnerabilities**

| **Category** | **PoC Input**         | **Vulnerability Type**    | **Example CVE**                  |
| ------------ | --------------------- | ------------------------- | -------------------------------- |
| Shape        | zero dim<br>big index | NPE, FPE, OOB<br>OOB, NPE | CVE-2021-37672<br>CVE-2021-37655 |
| Type         | string                | DoS                       | CVE-2020-26268                   |
|              | zero                  | FPE, OOB                  | CVE-2022-21725                   |
| Value        | big int               | OOB, IOF, TC              | CVE-2022-21727                   |
|              | negative              | OOB, IOF                  | CVE-2022-21733                   |

We find that current ML frameworks prioritize performance and functionality over security, lacking comprehensive user input validation, particularly for empty arrays and empty handlers. Additionally, the computational nature of machine learning algorithms

**Vulnerabilites in Other ML Frameworks.** Despite being in its early prototype stage, we have attempted to extend ConFL to test other ML frameworks, including PyTorch and PaddlePaddle. To date, ConFL has discovered 7 vulnerabilities across these platforms. In PaddlePaddle, ConFL identified a total of 4 vulnerabilities, while in PyTorch, it detected 3 out-of-bound (OOB) vulnerabilities. These results demonstrate that ConFL exhibits strong adaptability to other ML frameworks.

**Answer to RQ3:** ConFL can extract the constraints between multiple parameters, and generate valid parameters, which is effective for discovering vulnerabilities of ML frameworks in the real world.

**Table 9: Detected Vulnerabilities in other ML Frameworks**

| Framework    | Type | Operator            | ISSUE-ID |
| ------------ | ---- | ------------------- | -------- |
| PaddlePaddle | OOB  | gather_tree         | 33382    |
|              |      | strided_slice       | 33006    |
|              | FPE  | Pool3d              | 33036    |
|              | DF   | split               | 32942    |
| Pytorch      | OOB  | quantized_lstm_cell |          |

**Table 9: Detected Vulnerabilities in other ML Frameworks**

| Framework    | Type | Operator            | ISSUE-ID |
| ------------ | ---- | ------------------- | -------- |
| PaddlePaddle | OOB  | gather_tree         | 33382    |
|              |      | strided_slice       | 33006    |
|              | FPE  | Pool3d              | 33036    |
|              | DF   | split               | 32942    |
| Pytorch      | OOB  | quantized_lstm_cell | 50037    |
|              |      | _remove_batch_dim   | 50038    |
|              |      | native_layer_norm   | 50090    |

# 5 DISCUSSION

In this section, we present the limitations and possible solutions of improvement in future.

**Adaptability to other ML frameworks.** The design of ConFL can be effortlessly adapted to other ML frameworks with minimal modifications. For constraint extraction, ML frameworks like PyTorch and PaddlePaddle employ macros for parameter validation in the source code, similar to TensorFlow. For instance, PyTorch defines operators in native_functions.yaml and Declarations.cwrap, and verifies parameter validity in the source code using TORCH_CHECK. These files can be parsed to extract constraints as well.

Since the reflection mechanism is compatible with all frameworks featuring a Python frontend, ConFL can automatically generate templates for such frameworks. Moreover, ConFL can produce parameters tailored to the specific characteristics of each ML framework, such as custom types. This adaptability allows ConFL to be a versatile solution for various machine learning frameworks.

**Optimization of constraint solving.** With the extracted constraints, efficient constraint solving techniques can be employed to generate valid test inputs more effectively. This can potentially lead to a higher coverage of the operator code and an increased likelihood of finding deep bugs.

**Integration with other fuzzing techniques.** The constraint extraction technique can be combined with other fuzzing techniques, such as grammar-based fuzzing or coverage-guided fuzzing, to achieve a more comprehensive and effective fuzz testing process.

**Operator Optimization.** ML frameworks also focus on the optimization such as operator fusion [1] in the practical computation process, which aims to reduce the occupation of memory and improve the efficiency. At present, ConFL tests operators separately and the fused operator should be considered in the future.

**File mutation.** Some operators require specific file formats as parameters, such as an image file for DecodeJEPG or an audio file for DecodeWAV. To support complex operators with composite types, we plan to add file format mutation in future work.

# 6 RELATED WORK

## 6.1 Fuzzing System and Application Interfaces

Some previous work focusing on fuzzing various system and interfaces, including cloud service APIs [3] , OS kernel interfaces [5, 8, 15], and native library interfaces [4]. For example, NTFuzz [6] is a type-aware Windows kernel fuzzing framework, which can automatically infer system call types on Windows on a large scale. APICRAFT [28] utilizes static and dynamic information to gather control and data dependencies of API functions. And it employs a multi-objective genetic algorithm to combine the collected dependencies and build a high-quality fuzzy driver.

Although there are similarities between system interfaces and machine learning APIs, previous fuzzing tools are not directly applicable to fuzzing machine learning APIs for two main reasons. First, machine learning APIs utilize domain-specific data types, such as tensors, which necessitate specialized fuzzing techniques. Second, machine learning APIs exhibit unique constraints and interdependencies between parameters, which general system interface fuzzing tools may not effectively handle.

## 6.2 Fuzzing ML Framework

In recent years, researchers have made major strides in the fuzzing ML frameworks. Q. Xiao et al. [25], X. Tan et al. [22] studied the security issues in the third-party dependency libraries of ML frameworks, but did not pay more attention to the security of the source code of ML frameworks in depth.

Xie et al. [27] proposed DeepHunter, a general-purpose fuzz testing tool for deep learning frameworks, using scalable coverage criteria and a seed selection strategy. However, their random mutation at the operator level lacks constraint or verification, reducing the legitimacy of samples and automation efficiency. Luo et al. [19] proposed operator-level automated testing for deep learning frameworks using the Monte Carlo tree search algorithm and combining model-level and source-level mutation. Wang et al. [23] studied the effectiveness of unit test generation techniques for machine learning libraries, finding that most existing libraries lack high-quality unit test suites. The uncovered code is primarily due to insufficient valid parameters for tests, leading them to propose a future direction combining test generation and parameter analysis.

DocTer [26] analyzes API documentation to extract input constraints for machine learning API functions. While this approach can provide constraints for some functions, its effectiveness is limited by the completeness and accuracy of the documentation.

FreeFuzz [24] fuzzes DL libraries by mining open-source code/models, automatically running them with instrumentation, and using the traced dynamic information for fuzz testing. However, it lacks systematic testing procedures for operators.

DeepRel [9] extends FreeFuzz by leveraging function similarity to transfer inputs between test cases. It uses function signatures and documentation to generate valid inputs for some functions, but may be limited when documentation is lacking.

IvySyn [7] is a specialized tool for detecting vulnerabilities in DL kernel code. It identifies DL kernel implementations and performs mutation-based fuzzing with type-aware mutations. IvySyn uses developer test suites as initial test cases, sharing similar limitations with FreeFuzz and DeepRel.

Our approach not only focuses on achieving higher code coverage but also ensures that the generated test inputs are valid and conform to the constraints of the target ML frameworks. By automatically extracting input constraints from the source code of operators, ConFL can generate a more comprehensive and accurate set of test inputs. This, in turn, improves the efficiency and effectiveness of the fuzzing process in identifying vulnerabilities.

# 7 CONCLUSION

In this paper, we introduce ConFL, an innovative tool designed to generate valid operator parameters for uncovering hidden security vulnerabilities in ML frameworks. Initially, ConFL analyzes the source code to collect operators. It then extracts constraints from the operators’ source codes. Finally, ConFL automatically constructs operator test templates and generates test inputs guided by the extracted constraints.Through our evaluation, ConFL demonstrates remarkable proficiency in generating valid parameters. Furthermore, our approach has successfully identified 84 vulnerabilities in TensorFlow and 7 in PyTorch and PaddlePaddle.

# ACKNOWLEDGMENTS

This work is supported by the National Key R&D Program of China with No.2020AAA0104300.

# REFERENCES

[1] Aravind Acharya, Uday Bondhugula, and Albert Cohen. 2020. Effective Loop Fusion in Polyhedral Compilation Using Fusion Conflict Graphs. _ACM Trans. Archit. Code Optim._ 17, 4 (2020), 26:1–26:26.

[2] AIVul. 2022. vulsinfo. https://sites.google.com/view/aivul/.

[3] Vaggelis Atlidakis, Patrice Godefroid, and Marina Polishchuk. 2019. Restler: Stateful rest api fuzzing. In _2019 IEEE/ACM 41st International Conference on Software Engineering (ICSE)_ . IEEE, 748–758.

[4] Domagoj Babić, Stefan Bucur, Yaohui Chen, Franjo Ivančić, Tim King, Markus Kusano, Caroline Lemieux, László Szekeres, and Wei Wang. 2019. Fudge: fuzz driver generation at scale. In _Proceedings of the 2019 27th ACM Joint Meeting on European Software Engineering Conference and Symposium on the Foundations of Software Engineering_ . 975–985.

[5] Jaeseung Choi, Kangsu Kim, Daejin Lee, and Sang Kil Cha. 2021. NTFuzz: Enabling type-aware kernel fuzzing on windows with static binary analysis. In _2021 IEEE Symposium on Security and Privacy (SP)_ . IEEE, 677–693.

[6] Jaeseung Choi, Kangsu Kim, Daejin Lee, and Sang Kil Cha. 2021. NtFuzz: Enabling Type-Aware Kernel Fuzzing on Windows with Static Binary Analysis. In _2021 IEEE Symposium on Security and Privacy (SP)_ . 677–693. https://doi.org/10.1109/SP40001.2021.00114

[7] Neophytos Christou, Di Jin, Vaggelis Atlidakis, Baishakhi Ray, and Vasileios P. Kemerlis. 2023. IvySyn: Automated Vulnerability Discovery in Deep Learning Frameworks. In _USENIX Security Symposium (SEC)_ .

[8] Jake Corina, Aravind Machiry, Christopher Salls, Yan Shoshitaishvili, Shuang Hao, Christopher Kruegel, and Giovanni Vigna. 2017. Difuze: Interface aware fuzzing for kernel drivers. In _Proceedings of the 2017 ACM SIGSAC Conference on Computer and Communications Security_ . 2123–2138.

[9] Yinlin Deng, Chenyuan Yang, Anjiang Wei, and Lingming Zhang. 2022. Fuzzing deep-learning libraries via automated relational API inference. In _Proceedings of the 30th ACM Joint European Software Engineering Conference and Symposium on the Foundations of Software Engineering_ . 44–56.

[10] Google. 2021. Tensorflow. https://www.tensorflow.org/api_docs/python/tf/dtypes.

[11] Google. 2022. AFL. https://github.com/google/AFL.

[12] Google. 2022. BoostedTreesCalculateBestFeatureSplit. https://www.tensorflow.org/api_docs/python/tf/raw_ops/BoostedTreesCalculateBestFeatureSplit.

[13] Google. 2022. BoostedTreesCreateQuantileStreamResource. https://www.tensorflow.org/api_docs/python/tf/raw_ops/BoostedTreesCreateQuantileStreamResource.

[14] Google. 2022. Building the Future of TensorFlow. https://blog.tensorflow.org/2022/10/building-the-future-of-tensorflow.html.

[15] HyungSeok Han and Sang Kil Cha. 2017. Imf: Inferred model-based fuzzer. In _Proceedings of the 2017 ACM SIGSAC Conference on Computer and Communications Security_ . 2345–2358.

[16] Chris Lattner and Vikram Adve. 2004. LLVM: A compilation framework for lifelong program analysis & transformation. In _International Symposium on Code Generation and Optimization, 2004. CGO 2004._ IEEE, 75–86.

[17] LLVM. 2022. Clang. https://clang.llvm.org.

[18] LLVM. 2022. libfuzzer. https://llvm.org/docs/LibFuzzer.html.

[19] Weisi Luo, Dong Chai, Xiaoyue Ruan, Jiang Wang, Chunrong Fang, and Zhenyu Chen. 2021. Graph-Based Fuzz Testing for Deep Learning Inference Engines. In _2021 IEEE/ACM 43rd International Conference on Software Engineering (ICSE)_ . 288–299. https://doi.org/10.1109/ICSE43902.2021.00037

[20] PeachTech. 2022. peach. https://www.peach.tech/.

[21] SWIG. 2022. SWIG. https://github.com/swig/swig/.

[22] Xin Tan, Kai Gao, Minghui Zhou, and Li Zhang. 2022. An exploratory study of deep learning supply chain. In _Proceedings of the 44th International Conference on Software Engineering_ . 86–98.

[23] Song Wang, Nishtha Shrestha, Abarna Kucheri Subburaman, Junjie Wang, Moshi Wei, and Nachiappan Nagappan. 2021. Automatic Unit Test Generation for Machine Learning Libraries: How Far Are We?. In _Proceedings of the 43rd International Conference on Software Engineering_ (Madrid, Spain) _(ICSE ’21)_ . IEEE Press, 1548–1560. https://doi.org/10.1109/ICSE43902.2021.00138

[24] Anjiang Wei, Yinlin Deng, Chenyuan Yang, and Lingming Zhang. 2022. Free lunch for testing: Fuzzing deep-learning libraries from open source. _arXiv preprint arXiv:2201.06589_ (2022).

[25] Qixue Xiao, Kang Li, Deyue Zhang, and Weilin Xu. 2018. Security risks in deep learning implementations. In _2018 IEEE Security and privacy workshops (SPW)_ . IEEE, 123–128.

[26] Danning Xie, Yitong Li, Mijung Kim, Hung Viet Pham, Lin Tan, Xiangyu Zhang, and Michael W Godfrey. 2022. Docter: Documentation-guided fuzzing for testing deep learning api functions. In _Proceedings of the 31st ACM SIGSOFT International Symposium on Software Testing and Analysis_ . 176–188.

[27] Xiaofei Xie, Lei Ma, Felix Juefei-Xu, Minhui Xue, Hongxu Chen, Yang Liu, Jianjun Zhao, Bo Li, Jianxiong Yin, and Simon See. 2019. DeepHunter: A Coverage-Guided Fuzz Testing Framework for Deep Neural Networks. In _Proceedings of the 28th ACM SIGSOFT International Symposium on Software Testing and Analysis_ (Beijing, China) _(ISSTA 2019)_ . Association for Computing Machinery, New York, NY, USA, 146–157. https://doi.org/10.1145/3293882.3330579

[28] Cen Zhang, Xingwei Lin, Yuekang Li, Yinxing Xue, Jundong Xie, Hongxu Chen, Xinlei Ying, Jiashui Wang, and Yang Liu. 2021. APICraft: Fuzz Driver Generation for Closed-source SDK Libraries. In _30th USENIX Security Symposium, USENIX Security 2021, August 11-13, 2021_ , Michael Bailey and Rachel Greenstadt (Eds.). USENIX Association, 2811–2828. https://www.usenix.org/conference/usenixsecurity21/presentation/zhang-cen
