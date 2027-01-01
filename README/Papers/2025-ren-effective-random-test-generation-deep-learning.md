# Effective random test generation for deep learning compilers

> **Paper metadata**
>
> - **Authors:** Luyao Ren, Ziheng Wang, Li Zhang, Guoyue Jiang, Yingfei Xiong, Tao Xie
> - **Published:** 2025-08-18; first posted to arXiv 2023-02-02
> - **Venue:** Science China Information Sciences
> - **Identifier:** `DOI 10.1007/s11432-023-4301-6; arXiv:2302.00842v3`
> - **Source URL:** https://doi.org/10.1007/s11432-023-4301-6
> - **Edition:** doi:10.1007/s11432-023-4301-6+arxiv:2302.00842v3
> - **Ingest source:** `README/Papers/pdfs/2025-ren-effective-random-test-generation-deep-learning.pdf`
> - **PDF SHA-256:** `07b22caaa1e7b10a0c1e7576515a20b2d1b167c0676450fb62d335cce6716e6c`
> - **HTML SHA-256:** `09d7796998a04e49b79f4ec70b2aec25aad1277607d5a69df863bb5679a825e8`
> - **Evidence Digest:** `b02bd5e69200331a2884b96c6579571b3a95f04685cf73bc0146ec86e5f7a1b8`
> - **Ingested:** 2027-01-01
> - **Transcription method:** arxiv-html-to-md.py (exact-version HTML5 AST, gated by check-cleanup.py --mode pdf-html --html-source)

## Related repository material

- **Plan & brief:** [Plan 002 — Verification pipeline](../Plans/002-verification-pipeline-and-ergonomics-plan.md) · [Research brief](../Guides/.briefs/inference-verification-methodology-find-papers-brief.md) — this search collected the paper for its kernel, scheduler or measurement verification method.

---

## Abstract

Deep learning compilers help address the difficulties of deploying deep learning models on diverse types of hardware. Testing deep learning compilers is highly crucial, because they are impacting countless AI applications that use them for model optimization and deployment. To test deep learning compilers, random testing, the testing method popularly used for compiler testing practices, faces the challenge of generating semantically valid test inputs, i.e., deep learning models that satisfy the semantic model specifications (in short as semantic specifications). To tackle this challenge, in this paper, we propose a novel approach named Isra, including a domain-specific constraint solver that resolves the constraints from the semantic specifications without backtracking. We implement and apply our approach to three popular real-world deep learning compilers including TVM, Glow, and a commercial compiler named SophGo. The evaluation results show that Isra is more effective than the state-of-the-art approaches and the baseline approaches on constructing valid test inputs for compiler-bug detection, and Isra successfully finds 24 previously unknown bugs in released versions of the three compilers. These results indicate Isra’s effectiveness and practical value.

###### Index Terms:

random testing, test generation, deep learning compilers, compiler testing, constraint solving

## I Introduction

In recent years, deep learning has been widely used in software systems from various domains, such as autonomous driving, e-commerce, and smart cities. Given that deep learning models become increasingly large and complicated, there are emerging needs to deploy versatile deep learning models on different types of hardware such as GPU, FPGA, and TPU [18]. To reduce the burden of optimizing deep learning models and to address the difficulty of model deployment on hardware, deep learning compilers have been developed, such as TVM [4], Glow [35], and XLA [20]. These deep learning compilers have been widely used for the optimization and deployment of deep learning models, especially those with critical performance requirements.

Testing a deep learning compiler is vital for two main reasons. First, if a deep learning compiler used by AI applications contains bugs, the deployed AI applications can exhibit serious failing behaviors. For example, a critical bug of TVM’s SPIRV codegen led to incorrect results for a TVM-optimized model’s output, which affected all users who use TVM for their model deployment on the Nvidia Vulkan backend (Footnote 1: `https://github.com/apache/tvm/pull/8102`). Second, the highly sophisticated compilation process in a deep learning compiler is error-prone. According to a very recent study [36], during a time period of 15 months, there are 845 bug-fixing pull requests on the TVM project, including 318 bugs in total.

A deep learning model, as the input of a deep learning compiler, needs to satisfy semantic specifications in two aspects; otherwise, it will be rejected by the deep learning compilers at an early stage before invoking the actual core functionality of the compilers. First, a deep learning model is a neural network arranged as a directed and acyclic graph. Second, the model also needs to satisfy certain constraints, which are required by the operations in the model. For example, within a model, a `MatMul` operation (denoting matrix multiplication) with two input matrices (2-D tensors) requires that the number of columns in the first matrix is equal to the number of rows in the second matrix.

To test core compiler parts (achievable by only valid inputs), one can indeed adopt random testing (the most popularly used technology for compiler testing practices [3]) in a straightforward way: generating possible inputs and filtering them by checking against the semantic specifications (Footnote 2: Checking against the semantic specifications can be in the form of a boolean checker such as `repOK` [2], etc.), also called as declarative-style random test generation [2, 10, 13]; however, this style suffers from two main issues. First, random testing in the declarative style has a fairly low probability of satisfying the semantic specifications, especially for complicated operations (as shown in our experimental results in Section IV), wasting testing the budget on generating and checking many invalid inputs. Second, valid inputs generated by this random testing strategy tend to be simple, as complex inputs have an even lower probability of satisfying the semantic specifications, whereas it is highly critical to also generate complicated models in order to achieve various testing goals.

To better conduct random testing on a deep learning compiler, we take the semantic specifications of a deep learning model as logic constraints; in this way, test generation is equivalent to finding solutions to the constraints. However, we face a challenge due to complex constraints, i.e., those related to both the graph structure of the model and operations within the model. Furthermore, within the constraints, the involved first-order/second-order logic (as shown in Section II) is undecidable in general [39] and causes existing solvers not to be able to encode, or perform efficiently  [9, 15].

To address the preceding challenge, we propose a novel approach named Isra based on the following insight: the constraints on a deep learning model have certain properties, allowing us to iteratively resolve and simplify the constraints to effectively find solutions, by following a proper instantiation order. We design two strategies in the core part of Isra, a novel domain-specific constraint solver. Our solver conducts instantiation with an order for gradually resolving and simplifying constraints. Based on the consistency among the constraints, Isra, with our domain-specific constraint solver, is able to find semantically valid inputs without backtracking, while ensuring both soundness (the generated inputs are semantically valid) and completeness (no loss for the probability of generating any valid model).

To evaluate Isra, we implement it and empirically compare it with five baselines: (1) the aforementioned approach of random test generation, named as declarative-style generation, (2) test generation based on the idea of feedback-guided test generation [27], named Randoop-like generation, (3) a state-of-the-art tool named Muffin [16] implementing a generation-based approach for deep learning models, and (4) a mutation-based approach, TVMFuzz [36], toward testing deep learning compilers , (5) a state-of-the-art generation-based approach named NNSmith [21] toward testing deep learning compilers. Our evaluation results show that our Isra approach substantially outperforms the baselines on the metrics of generated valid test inputs under the same setting, for demonstrating our approach’s effectiveness. Furthermore, to investigate the bug detection capability, when used to test the same benchmark (TVM, Glow, and SophGo), Isra detects 33 unique bugs in total (with 18 on TVM, 4 on Glow, and 11 on SophGo), performing better or as well than the baselines.

In addition, among the bugs found by Isra, there are 24 previously unknown bugs. After these previously unknown bugs were reported to compiler developers, 19 were confirmed and 16 were already fixed upon our bug reporting so far. The positive feedback from the developers also shows Isra’s high value in practice. The source code, experimental results, and bug reports are publicly available at `https://github.com/israProj/isra`.

In summary, this paper makes the following contributions:

- •

An effective test generation approach named Isra for testing deep learning compilers, based on instantiation-based constraint solving, working in a backtrack-free way, with the guarantee of soundness and completeness.

- •

A domain-specific constraint solver toward finding solutions to the constraints specified from the semantic specifications of a deep learning model, with two novel strategies for resolving complex constraints.

- •

Implementation and evaluation of our approach for showing its high effectiveness and high practical value, including outperforming state-of-the-art approaches on coverage metrics, achieving comparable and complementary results on the bug detection, and successfully finding 33 unique bugs in three popular real-world deep learning compilers.

## II Background and Overview

Figure 1 shows our overall pipeline of random testing for deep learning compilers. In the stage of test generation, we use our test program generator to generate random computation graphs that are semantically valid. For the test oracle, we use both differential testing and the crash status of the compiler under test [3]. Before formally describing our approach in detail (as shown in Section  III), we first take an overview of background with specific examples, then illustrate our approach in a nutshell.

Fig. 1: The Pipeline of Testing Deep Learning Compilers

### II-A _Computational Graph for Deep Learning_

A deep learning model, as the input of deep learning compiler, can be regarded as a computation graph, where an edge represents a tensor (an N-D array), denoting the flow of data between nodes, and a node represents (1) an operation (denotes a mathematical function) whose inputs are the incoming edge(s) and outputs are the outcoming edge(s), or (2) a tensor placeholder where we need to represent creation of a user-defined variable such as the input tensor of computational graph. The computation graph can be executed by feeding the specific data into tensor placeholders. The formal definitions of the computation graph are shown in Section III.

As an example, Figure 2 shows a deep learning model with two operations. The first operation is `Add`. It takes two tensors $p$ and $q$ as its input and outputs a tensor $r$ as their sum. The second operation is `Concat`. It accompanies an attribute $axis$ (denoting the dimension of the axis to concatenate on) and takes two tensors $r$ and $s$ as its input, and outputs a tensor $t$ as their concatenated results. The edge in the computation graph represents the dataflow that gets transferred between the nodes. For example, $r$, as the output of `Add` operation, could be transferred to the input of `Concat` operation.

A computation graph is directed and acyclic, specifying the order of computation. In the example, you need to compute `Add` first in order to compute `Concat` because the output of `Add` (i.e., tensor $r$) flows to the input of `Concat`. Except for the acyclicity of the graph, for each operation, the number of incoming edges should be aligned with the number of input arguments defined by corresponding mathematical function that operation denotes. For example, `Concat` requires two or more input arguments, so the number of incoming edges should be more than or equal to two. We called those semantic specification of computation graphs as **graph-level constraints**.

Besides graph-level constraints, each operations in the computation graph holds its internal semantic specification, specified from the definition of mathematical function that operation denotes, which we called **operation-level constraints**. In our example, as the input of `Add` operation, tensor $p$ and $q$ should have the same shape. Similarly, as for `Concat` operation, tensor $r$ and $s$ must have the same shape, except for the dimension of the axis to concatenate on (defined by an operation’s attribute $axis$). Particularly, by explicitly denoting the structure of tensors, operation-level constraints of the computation graph in Figure 2 could be specified as follows ($dim_{a}$ denotes the dimension size of tensor $a$, and $a[i]$ denotes the length of the i-th dimension of tensor $a$) :

$$
dim_{p}=dim_{q}=dim_{r} \tag{1}
$$

$$
\forall i\in[1,2,...,dim_{p}],p[i]=q[i]=r[i] \tag{2}
$$

$$
dim_{r}=dim_{s}=dim_{t} \tag{3}
$$

$$
\forall i\in[1,2,...,dim_{r}]\wedge i\neq axis,r[i]=s[i]=t[i] \tag{4}
$$

$$
t[axis]=r[axis]+s[axis] \tag{5}
$$

$$
1\leq axis\leq dim_{r} \tag{6}
$$

Fig. 2: An Example of a Computation Graph.

### II-B _Challenges_

The complicated semantic specifications of the computation graph, which consist of both the graph-level constraints and operation-level constraints, result in the sparsity of semantically valid inputs (compared to syntactically valid inputs). Thus, random test generation suffers the issues on effectiveness. Specifically, the approach that randomly generates possible computation graphs, and then filters invalid ones by checking against the semantic specification, holds fairly low possibility to satisfy the semantic specification. As our previous example, for two tensors of the input of an `Add` operation, assume that the range of the tensor’s dimension size is $O(D)$ and the length of each dimension is $O(L)$, the generation holds $O(L^{-D})$ possibility of producing valid ones due to Equation 2. The possibility diminishes with larger deep learning model, wider range, or more complex specifications.

In order to better conduct random testing on deep learning compilers, instead of taking semantic specification as a blackbox checker, we explicitly specify the semantic specifications of computation graph as constraints, i.e., take semantic specification as an whitebox, and test generation is equivalent to find solutions that satisfies those constraints.

However, existing practices of constraint solving are limited due to our complex constraints which are expressed in first-order/second-order logic instead of propositional logic due to following reasons: (1) the acyclicity of computation graph; (2) the existence of quantifiers such as $\forall i\in[1,2,...,dim_{p}]$ in Equation 2; (3) the existence of unknown functions such as $r[axis]$ in Equation 5 (it is called unknown function because we actually need to construct a function that maps to the length of each dimension of a tensor that we may not know the dimension size). Compared with propositional logic that is decidable, solving first-order/second-order logic (with quantifiers and unknown functions) is challenging because theoretically the first-order/second-order logic is undecidable in general [39] and also, in practice, quantifiers and unknown functions cause existing solvers unable to encode, or perform inefficiently  [15, 34, 9].

### II-C _Instantiation-based Constraint Solving_

Instantiation  [1, 19, 30, 32, 33] is a widely used technique for solving constraint satisfaction problem (CSP) such as satisfiability modulo theories (SMT). By assigning the values to the variables in the constraints, we could get an instantiation of the constraints.

An instantiation-based solver starts from an empty instantiation and extends instantiation (mostly in an iterative way) to find solutions. An instantiation could be extended by assigning the values to the variables that are not assigned in the instantiation before. In the meanwhile, by replacing the variables with their assigned specific values in the constraints, also, with the help of solver, it is possible to simplify constraints and reduce the domain of unassigned variables (it is called as constraint propagation [1]). For example, for the constraint $S\subset T$ ($S$ and $T$ are set variables), if we first instantiate $T$ as $\{1,2\}$, then it is easy to simplify the constraints by solving constraints and simultaneously deducing the domain of $S$, i.e., $S\subset T\Rightarrow S\subset\{1,2\}\Rightarrow S\in\{\emptyset,\{1\},\{2\}\}$.

With instantiation, the elimination technique has a chance to be applied for the simplification on constraints which are originally encoded in first-order logic (or higher-order logic). Inspired by quantifier elimination [6, 15], if we already determine the domains of quantifiers or unknown functions in constraints according to the instantiation, we could then simplify the constraint by rewriting the constraints to an quantifier-free and unknown-function-free form. For example, assume $S$ is a set variable, for the constraint $\forall x\in S,P(x)$, if we already instantiate the domain of the universal quantifier $x$ as $S:\{1,2,3\}$, then we could eliminate the quantifier by rewriting the constraints as follows: $\forall x\in S,P(x)\Longrightarrow P(1)\wedge P(2)\wedge P(3)$.

We call an instantiation consistent if it could be extended to a solution, otherwise it is inconsistent. For example, in the constraint $S\subset T$, if we first instantiate $T$ as $\emptyset$, then the instantiation is inconsistent. Generally, instantiation-based solvers may backtrack to try other instantiations if it finds instantiations are inconsistent. Backtracking decreases the solver’s efficiency on finding solutions.

### II-D _Isra in a Nutshell_

To effectively generate semantically valid computation graphs, we propose an effective random test generation approach, named Isra, including a domain-specific constraint solver with two strategies: graph-level and operation-level constraint resolving, based on our key idea that constraints are able to be simplified with a well-designed instantiation order. Next, we introduce a running example to briefly illustrate how Isra works.

Fig. 3: A running example of Isra

#### II-D1 Graph-level constraint resolving

Our generation follows a topological order of operations in computation graph. We say node a precedes node b, or b succeeds a, if there exists a path, where a appears earlier than b in the path. Each time we generate a node, this node does not precedes any existing node. For example, as the graph shown in Figure 2, followed by a topological order, i.e., operation $Add$ then operation $Concat$, our approach instantiates operations one by one. For each operations, we first instantiate its type and the number of incoming edges.

In this way, our approach resolves the constraints by partitioning them into several subparts. Each subpart corresponds to a single operation and its related edges. Furthermore, because the output of operations could be determined only by the input and attributes, we rewrite the constraints by substituting the output as a function of the input and attributes. In our example, the constraints are as follows, where $Spec_{op}(V)$ is defined as a set of constraints on $V$ that specifies from the specification of an operation with type $op$, $f_{op}$ denotes the mathematical function of the operation with type $op$:

$$
S_{1}:Spec_{Add}(p,q)\wedge(r=f_{Add}(p,q)) \tag{7}
$$

$$
S_{2}:Spec_{Concat}(axis,r,s)\wedge(t=f_{Concat}(axis,r,s)) \tag{8}
$$

After resolving constraints with instantiating operations in the graph by their topological order, our goal turns to instantiate each single operation by solving constraints related to the operation (in our example, they are $Spec_{Add}(p,q)$ and $Spec_{Concat}(axis,r,s)$), as shown in the next part.

#### II-D2 Operation-level constraint resolving

The instantiation of a new operation includes assigning the value to its operation type, attributes, input (incoming edge(s)) (output of the operation is excluded as explained before). As a concrete example, assume we already instantiate a computation graph with a single `Add` operation (with $p$ and $q$ as its input as shown in the red part of Figure 3), now we extend the instantiation by appending a new operation into the computation graph.

Assume we instantiate type of the new operation as `Concat`, and the number of incoming edges of the new operation as two in our example. We now set symbol variables for the input and attributes of the operation. In the example of `Concat`, we denote variable $ax$ for the attribute $axis$, and variable $x$ and $y$ as two incoming edges (note, $ax$, $x$ and $y$ are just symbol variables, which will be assigned with values later, such as assigning $r$ to $x$).

For each incoming edge, i.e., each tensor in the input, instead of instantiating the whole tensor, we focus on instantiating the structure of the tensor first due to that the semantic specifications are only related to tensor structure. For an edge $x$, we setup a set of symbol variables to substitute $x$ in the constraints, including $d_{x}$ (denoting the dimension size of $x$, i.e., $dim_{x}$) and $x_{i}$ (denoting each dimension’s length of $x$, i.e., $x[i]$). In this way, the constraints could be further specified as follows:

$$
\bigwedge_{k\in\{1,2,3\}}C_{k}(ax,d_{x},d_{y},x_{i},y_{i}) \tag{9}
$$

$$
C_{1}:d_{x}=d_{y} \tag{10}
$$

$$
C_{2}:\forall i\in[1,2,...,d_{x}]\wedge(i\neq ax),x_{i}=y_{i} \tag{11}
$$

$$
C_{3}:1\leq ax\leq d_{x} \tag{12}
$$

To sample a random solution to the above constraints, our approach instantiates variables in a well-designed order: first are variables related to $x$; then attribute $axis$; finally variables related to $y$. In our example, the order is as follows: $d_{x}$; $x_{i}$; $axis$; $d_{y}$; $y_{i}$. Note, in the order, variables related to the same tensor are ordered together in a group, also, within the group, instantiation of the dimension size (e.g., $d_{x}$) is ahead of the length of each dimension (e.g., $x_{i}$). The detailed illustration and explanation of the order are shown in Section III-C.

Followed by this order, we are able to simplify the constraints to quantifier-free and unknown-function-free by the elimination technique mentioned in Section II-C; also controllably choose ways for instantiating unassigned tensors, i.e., instantiating the tensor as an instantiated one such as $r$ for $x$; or as the output from a tensor placeholder such as $s$ for $y$. Details are shown in Section III.

With above simplification, the constraints belong to propagation logic which is decidable. Thus, we are able to conduct constraint solving by constraint propagation [1] to find solutions. In addition, the constraint propagation will not produce an empty domain (which causes the instantiation inconsistent) due to the good property as explained in next part, resulting in the overall process being backtrack-free.

#### II-D3 Properties of Isra

Based on the graph theory and the theory of constraint satisfaction problem (CSP) [1], our instantiation-based solver holds some good properties due to characteristics of constraints on deep learning models. We draw main conclusions here, formal definitions and detailed explanations are shown in Section III.

The first property is called graph-level directional consistency. For any semantically valid computation graph with a topological order on operations as $(O_{1},O_{2},...,O_{i})$, we can consistently extend the instantiation to include $O_{i+1}$ (with topological order as $(O_{1},O_{2},...,O_{i},O_{i+1})$) as long as ensuring satisfaction of constraints related to $O_{i+1}$.

The second property is called operation-level global consistency. For constraints related to each single operation, after determining operation’s type and the number of tensors in the input, by taking attributes as a variable and each tensor in the input of the operation as a variable, this CSP, which consists of constraints on the operation level, is globally consistent: any consistent instantiation of a subset of the variables can be extended to a consistent instantiation of all of the variables without backtracking [7].

## III Detailed Approach Description

### III-A _Notations and Definitions_

#### III-A1 Concepts in the Computation Graph

A tensor $t$ is a generalized vector, like N-D array (N is a positive integer). The structure of tensor $t$ is defined as a set $Str_{t}$, denoting the structural information of the tensor. $Str_{t}$ includes (1) a numerical value $dim_{t}$ that denotes $t$’s dimension size and (2) a variable-length array that denotes each dimension’s length of tensor $t$ (i.e., $t[i]$ as the i-st dimension’s length).

An operation $n$ is defined as a function with tensor(s) as input and output. It has some parameters: we denote $Op_{n}$ as its type ($Op_{n}\in AllOps$, $AllOps$ is a unverisal set which contains all types of operations), $Attr_{n}$ as a set which contains attributes of the operation (such as _strides_ in `Conv` operation, and _axis_ in `SoftMax` operation). Also, $Input_{n}=\{in_{1},in_{2},...\}$ is a set which contains one or more tensors as the input of $n$, and $Output_{n}=\{out_{1},out_{2},...\}$ as the output of $n$. Specially, $Attr_{n}$ contains a special attribute $Indegree_{n}$ as the number of tensors in $Input_{n}$, i.e., $Indegree_{n}=|Input_{n}|$.

A tensor placeholder $tp$ is simply a variable, denoting a tensor to which the specific data will be assigned later. A tensor placeholder that denotes tensor $p$ could be created with merely $Str_{p}$, without need of specific data.

A computation graph $G$ is defined as an ordered triple $(V_{G},E_{G},\psi_{G})$, where the set $V_{G}$ denotes the nodes, the set $E_{G}$ denotes the edges. An element in $V_{G}$ is either an operation or a tensor placeholder. An element in $E_{G}$ is a tensor. $\psi_{G}$ is called an incidence function which maps an edge into a pair of nodes (i.e., a mapping from $E(G)\rightarrow V(G)\times V(G)$), denoting the structure of the graph.

#### III-A2 Constraint Satisfaction Problem

A constraint $C$ is a limitation placed on the values of variables. Consider a finite sequence of variables $S:=\{x_{1},x_{2},...,x_{k}\}$, with respective domains $D(x_{1})$, . . ., $D(x_{k})$ associated with them. So each variable $x_{i}$ ranges over the domain $D(x_{i})$. By a constraint $C$ on $S$ we mean a subset of $D(x_{1})\times D(x_{2})...\times D(x_{k})$.

An instantiation $Q$ is defined as a set of tuples, written as $\left\langle x_{1}=v_{1},x_{2}=v_{2},...,x_{m}=v_{m}\right\rangle$, denoting that a specific value $v_{i}$ that has been assigned to the variable $x_{i}$.

A constraint satisfaction problem (CSP) $P:(V,D,C)$, where $V$ is a set of variables, $D$ is the set of domains of values for each variable, $C$ is a set of constraints. A solution to a problem $P$ is an instantiation $Q$, containing the assignment of all variables in $V$, which satisfies all of constraints in $SC$. Namely, an instantiation $Q$ is a solution of $P:(V,D,C)$ only if it satisfies with all of constraints in $C$.

#### III-A3 Local Consistency and Global Consistency

Let $X=(X_{1},X_{2},...,X_{n})$ be a set of variables in a CSP, and let $X^{{}^{\prime}}=(X^{{}^{\prime}}_{1},X^{{}^{\prime}}_{2},...,X^{{}^{\prime}}_{m})$ be a subset of variables from $X$. A partial instantiation of variables $\left\langle X^{{}^{\prime}}_{1}=x_{1},X^{{}^{\prime}}_{2}=x_{2},...,X^{{}^{\prime}}_{m}=x_{m}\right\rangle$ is locally consistent if it satisfies all the constraints in $X^{{}^{\prime}}$. A globally consistent CSP is one in which any locally consistent partial instantiation of variables can be extended to a consistent full instantiation. Globally consistent CSPs have the property that a solution can be found without backtracking  [7].

### III-B _Graph-level constraint resolving_

Based on the acyclic trait of the computation graph, for any computation graph, there always exists a topological order of operations, i.e., for every two operation $x$ and $y$ in computation graph, if there is a tensor that is both the output tensor of $x$ and the input of $y$, then operation $x$ comes before operation $y$ in the ordering.

Our approach works as a top-down way to incrementally instantiate a computation graph by iteratively instantiate a new operation and appending it into the computation graph, as shown in Figure 3. Specifically, we follow the topological order of operations to generate them in the computation graph. When to generate a new operation $x$, we need to instantiate $OP_{x}$, $Attr_{x}$ and $Input_{x}$, with ensuring the satisfaction $Spec_{OP_{x}}(Attr_{x},Input_{x})$ (the same with the definition in Section II-D). We leave the instantiation of edges in $Output_{x}$ later (when we instantiate another operation $y$ with an edge from $x$ to $y$) because the value of $Output_{x}$ could be determined only by $OP_{x}$, $Attr_{x}$ and $Input_{x}$, i.e., $Output_{x}=f_{OP_{x}}(Attr_{x},Input_{x})$.

After finishing the instantiation for current the operation (with its attributes and incoming edges), we iterate the same process for instantiating the next operation if the number of operations in the computation graph has not exceeded to the parameter we set (named $numop_{G}$ as the number of operations in generated computation graph).

#### III-B1 Property of graph-level directional consistency

Taking each operation as a variable (a set variable $V_{x}$, containing $Op_{x}$, $Input_{x}$, $Attr_{x}$), constraints of the computation graph could be rewritten as a binary CSP, consisting of two kinds of constraints: first are unary constraints on each variable, and second are binary constraints between two variables (i.e., the output of an operation equals to the input of another operation). According to the definition, an instantiation $Q$ is locally consistent on $V_{x}$ if $Q$ satisfies all the constraints in $V_{x}$.

Because our instantiation follows the topological order of a computation graph, with only instantiating edges which are from previous nodes (variables that are ahead of $V_{x}$ in the order) to current variable $V_{x}$, the instantiation on $V_{x}$ will not affect local consistency of previous variables (based on the property of topological order). Thus, for each $x$, as long as we are able to instantiate $Q$ with its local consistency on $V_{x}$ every time, then we could include $V_{x}$ in the end of topological order, and instantiation is still consistent. Also, because we instantiate edges with the direction followed by the topological order, the overall graph is loop-free. Thus, following with the topological order, ensuring local consistency on each operation leads to bracktrack-free instantiation on the graph level.

### III-C _Operation-level constraint resolving_

To instantiate a new operation $x$ and append it in the existing computation graph, we need to instantiate (1) $OP_{x}$, (2) $Attr_{x}$, (3) $Input_{x}$ (i.e., incoming edges). We take the instantiation of these items into following steps.

We first determine the $OP_{x}$ by random sampling from $AllOps$. Thereafter, the constraints can be specified. To model constraints as a CSP as $P_{x}(V,D,C)$, we define a variable set $V_{x}$ which contains all the numerical items from $Attr_{x}$ and $Input_{x}$, i.e., $V_{x}=Attr_{x}\cup\bigcup_{t\in Input_{x}}Str_{t}$, and also, specify the semantic specification of the operation $Spec_{OP_{x}}(Attr_{x},Input_{x})$ as a set of constraints $C$ on the variables. A specific example is shown in Equation 10-12.

To solve the above CSP, based on constraint propagation [1], our approach works as follows: iteratively extending the instantiation by picking an unassigned variable and assigning the value to the variable from its domains; after each turn’s instantiation on a variable, with the help of the solver, our approach will conduct constraint propagation among unassigned variables throughout the constraints to reduce the domain of unassigned variables.

During the above process, there are three main issues as follows.

First, the existence of quantifiers and unknown functions in the constraints introduces the difficulty of conducting constraint propagation. For example, in Equation 11: $C_{2}:\forall i\in[1,2,...,d_{x}]\wedge(i\neq axis),x_{i}=y_{i}$, without instantiating the value of $axis$, we do not know whether $C_{2}$ implies $x_{1}=y_{1}$.

Second, how to instantiates $\psi_{G}$ (the structure of the graph) during the solving process. A straightforward way (in a ‘generate-then-match’ style) works as follows: first instantiate all symbol variables in $Input_{x}$, and then matches each tensor in $Input_{x}$ with instantiated tensors (i.e., outcoming edges of instantiated nodes) by comparing their structures. However, because the domain of the tensors under instantiation is large, the probability of exactly matching instantiated tensors is fairly small. For example, in the example of Section II, to instantiate tensor $x$ and $y$ (i.e., incoming edges of `Concat`), the number of possible solutions is exploded, which leads to fairly low probability of the equivalence between $Str_{x}$/$Str_{y}$ and structures of instantiated tensors (such as $Str_{p}$). Thus, this straightforward way will lead to the result that generated computation graph tends to be simple and scattered.

Third, constraint propagation might produce an empty domain, causing backtracking of the solver (i.e., inconsistence of the instantiation), which affects the effectiveness of constraint solving. For example, for the constraint $(x=y)\wedge(x=z)\wedge(y\neq z)$, if the instantiation is $\left\langle x=1\right\rangle$, after constraint propagation, $y$ holds an empty domain.

To address those issues, we tailor a well order that successfully (1) simplifies the constraints to be quantifier-free and unknown-function-free, and (2) enables to controllably select choices for instantiating unassigned tensors; with the guarantee that our propagation-based instantiation is backtrack-free (keeps consistency during the whole process).

In the following parts, we will first describe the order, and then explain our reasons for that, finally, illustrate the property of operation-level constraint resolving in our approach.

#### III-C1 The order of the instantiation

For an operation $x$, our order contains several groups, arranged as follows: $G_{1},G_{2},G_{3},...,G_{|Indegree_{x}|+2}$. First group consists of one variable: $G_{1}=\{Indegree_{x}\}$. Second group is the variables related to the first tensor in the input (first incoming edge of this operation), i.e., $G_{2}=Str_{in_{1}}(in_{1}\in Input_{x}$). Third group is the attributes of operations (except for $Indegree_{x}$), i.e., $G_{3}=Attr_{x}\setminus\{Indegree_{x}\}$. For the rest, each group is variables related to the next tensor in the input (next incoming edge of this operation), i.e., $G_{i+2}=Str_{in_{i}}(in_{i}\in Input_{x})$. In the groups related to each tensor (assume the tensor is $t$), the variable that denotes the dimension size of the tensor is ahead of the variables that denote the length of each dimension of the tensor, i.e., $d_{t}$ (denotes $dim_{t}$) is ahead of $t_{i}$ (denotes $t[i]$).

#### III-C2 Reason I: Quantifier and unknown function elimination

Specifically, there are two forms which cause the existing constraint solving or sampling approaches [5, 9] hard to handle. First is the quantifier in the constraints, which hold the forms as $\forall i\in f(x),C(i)$, where $f$ is a function returns a set, $x$ is a variable, $C(i)$ is a constraint whose form is dependent on the value of $i$. Second is the unknown function. Constraints may contain terms such as $t_{f(x)}$, where $f(x)$ is a function that returns an integer number and $t_{f(x)}$ is the variable that denotes the $t[f(x)]$ (f(x)-st dimension’s length of tensor $t$).

Our instantiation could eliminate the quantifiers and unknown functions in constraints with the following reason. As quantifiers in form of $\forall i\in f(x),C(i)$, for all of variable $v$ whose existence in $C(i)$ depends on the domain of $f(x)$, we call that $v$ depend on $x$. As constraints with unknown function such as $t_{f(x)}$, we call $t_{i}$ depends on $x$. For constraints on deep learning models, the above dependencies among constraints are loop-free. Our instantiation order is actually a topological order satisfying those dependencies, i.e., ensuring that for any dependencies that $x$ depends on $y$, $y$ is ahead of $x$ in the order. Thus, followed by the instantiation order, with satisfying the precondition of eliminating quantifiers and unknown functions by instantiation, we could simplify the constraints to a decidable propositional logic for constraint propagation.

#### III-C3 Reason II: On-demand instantiation

The reason why we put the variables related to the same tensor in a group, i.e., instantiate the tensor(s) one by one, is due to the consideration of instantiating $\psi_{G}$.

We design an on-demand policy for instantiating the tensor, with consideration of the instantiation for $\psi_{G}$ in the meanwhile. For each tensor $t$ in the input of $x$ ($t\in Input_{x}$), our on-demand policy instantiates $Str_{t}$ with two choices: (1) reusing the structure $Str_{s}$ of an existing tensor $s$ as long as they are consistent with the instantiation, in other words, we set $t$’s structure the same as an instantiated tensor $s$, which is from the output of an instantiated node $ex$, i.e., instantiating $t=s$ with $\psi_{G}(t)=(ex,x)$ (if there are more than one satisfied tensor, we will randomly pick one of them; if no such tensor, we choose the second way); (2) creating a new tensor placeholder as a node $n$, and set its output as $t$, in other words, instantiating a tensor $t$ with $t\in Output_{n}$ as well as $\psi_{G}(t)=(n,x)$.

We select the choice of instantiating tensors according to a Bernoulli distribution, as a common way to produce random boolean decisions. Any other distributions are also allowed. The distribution is controlled by a parameter $picking\ rate$. The higher $picking\ rate$ is, the higher chance that our approach would select the first choice (i.e., reusing an existing tensor). To favor generating more complicated computation graphs, we set $picking\ rate$ relatively high in practice. We will further explain the effect of this parameter in Section IV.

#### III-C4 Property of operation-level global consistency

We illustrate that our propagation-based instantiation will not lead to inconsistence due to the property we called operation-level global consistency. For the constraints related to each single operation such as $x$, after determining the type ($OP_{x}$) and the number of tensors in the input ($Indegree_{x}$), we could take attributes as a variable and each tensor in the input of the operation as a variable. With good properties of specification on deep learning operations, this CSP is globally consistent [7]. Thus, any order for instantiation, including our delicately-designed instantiation order in our approach, will not lead to inconsistence.

### III-D _Properties of Isra_

Overall, Isra in our approach is backtrack-free, sound and complete. Based on the property of graph-level directional consistency and opertional-level global consistency, we are able to instantiate without backtracking. And also, soundness is guaranteed because the instantiation is always consistent, leading to the satisfaction of final solutions. Completeness is due to that we do not lose probability of generation of any instantiation during the whole process, in other words, any instantiation that satisfies the constraints has the possibility to be generated.

## IV Evaluation

To evaluate the effectiveness of our approach, we compare our approach with five baselines, including three state-of-the-art approaches Muffin [16], TVMFuzz [36], and NNSmith [21]. Also, we evaluate them on three popular real-world deep learning compilers to investigate their bug detection capability. We construct the computation graph based on the ONNX [25] standard. Our implementation is on Python 3, supporting generation of 65 operations in total  [31]. We address the following three research questions with an evaluation conducted on Ubuntu 20.04 of a laptop computer with Intel® Core™ i5-1135G7 CPU @ 2.40GHz and memory of 8GB. More details are included on our project website [31].

RQ1: Is Isra effective for generating test inputs for testing deep learning compilers?

RQ2: How effective and practical are the generated tests in revealing bugs in popular real-world deep learning compilers?

RQ3: Does our approach outperform state-of-art approaches in terms of testing deep learning compilers in terms of coverage and bug detection capability?

### IV-A _Compared Work_

To assess the effectiveness of Isra, we first design and implement two baselines as the representative of another two types of test generation techniques, named DeclGen and Randoop-Gen. In addition, we also compare Isra with three state-of-the-art approaches that can be applied for testing deep learning compilers. More specifically, we include the following representative techniques in our evaluation:

#### IV-A1 DeclGen

Declarative-style generation constructs deep learning models only based on the syntax grammar, in short as DeclGen. When determining the shape of tensors, it just randomly generates from all choices. After the construction of the input, i.e., a whole computation graph, this approach directly feeds input into the compiler under test, and relies on the compiler’s running to check whether the model is satisfied with its semantic specifications.

#### IV-A2 Randoop-like generation

Inspired by feedback-directed random test generation [27], this approach conducts random generation for operation construction, i.e., randomly constructs a new operation to append it into the model, and checks whether the model satisfies the semantic specifications or not. This generation way can avoid generating invalid models at early stages, leading to the improvement of overall effectiveness, while the generation for a single operation to satisfy its semantic specifications is still ineffective.

#### IV-A3 Muffin

Muffin [16] is a state-of-the-art generation-based testing approach, proposed originally to test deep learning libraries such as Keras [37], generating models based on two model structure templates (chain structure with skips and cell-based structure) with deep learning library APIs. To satisfy with tensor structural constraints, Muffin hardcodes additional `Reshaping` layers to reshape the input/output tensors for the connection between layers. Though Muffin is not designed for testing deep learning compilers, we can retrofit it to barely achieve the goal by converting the models constructed by high-level APIs into computation graphs with existing tools [38].

#### IV-A4 TVMFuzz

TVMFuzz [36] is a fuzzer which specifically targets testing TVM [4]. It randomly generates and mutates Tensor-level IR(TIR) expressions (the intermediary language of TVM) for fuzzing test, mainly towards the type-related bug detection.

#### IV-A5 NNSmith

NNSmith [21] is a generation-based approach for testing deep learning compilers, as a parallel research work with ours. NNSmith constructs the computation graphs based on the specifications of deep learning models: it tries possible choices for types, attributes, and input/output of operations by iteratively adding constraints from specifications and leveraging existing constraint solver Z3 [5] to check the satisfaction; if constraints are not satisfied, it will backtrack and try different choices to pick.

### IV-B _Study Subjects and Settings_

We choose TVM , Glow (two popular open-source compilers), and SophGo (a state-of-practice commercial compiler) as our study subjects. For TVM and Glow, we download their official released versions from GitHub: TVM as v0.7 (commit id 728b829), Glow (Footnote 3: Glow does not have release version on GitHub. Thus we directly download its latest version.) (commit id a2036bd). For SophGo, we attain its latest released version from the company that develops it.

For test oracles, we use two types of oracles: (1) runtime failure (including error/crash behaviors) of compilers, i.e., when a computation graph causes the exception of compilers (excluding invalid inputs that violate the specifications); (2) differential testing by feeding the same random inputs and comparing the outputs of compiled models from different compilers. In differential testing, we set the relative error as 10% (we set this value relatively large in order to avoid many false positives) for automatically comparing results from different compilers under the same input.

For Isra, we set the upper bound on the tensor dimension as 5, and the upper bound on the length of each dimension as 5 (which is aligned with default settings of Muffin). For $picking\ rate$, we set it with $0.97$ based on our sensitivity experiments, as shown in Table II. Except for above parameters which keep the same among all of experiments, we set the lower bound and upper bound of operation number in the graphs (named $lb$ and $ub$) according to the experiments, the $numop_{G}$ is uniform sampling between $lb$ and $ub$.

For Muffin, we obey its default settings. For alignment with comparsions on coverage metrics, we convert the Keras models generated by Muffin to ONNX format with TF2ONNX [38]. Because Keras API is more higher level than ONNX, the converting leads to the growth of model size. For fairness, in the experiment on coverage measurement, for every model Muffin generated, we adopt Isra to generate a model with the number of operations same as Muffin, named Isra*. Also, we ensure that both approaches have a same operation set (of size 36, which is the number of overlapped operations).

For TVMFuzz, we obey its default parameters. Due to the difference on the type of generated inputs (Isra generates computation graphs, while TVMFuzz generates programs in TIR, an IR for the TVM compiler), the metrics that we design for the work in this paper are not applicable for TVMFuzz. So we are unable to measure our coverage metrics on TVMFuzz. TVMFuzz is compiler-dependent, so we are unable to test TVMFuzz on compilers except for TVM.

For NNSmith, we obey its default parameters. For fairness, in the experiment on coverage measurement, we align the settings of Isra with those from NNSmith, named Isra**. For every model NNSmith generated, Isra** generates a model with the same number of operations. Also, we ensure that both approaches have a same operation set (of size 40, which is the number of overlapped operations).

For the experiment on coverage measurement, we run each approach to generate a fixed number of models, as 10000. For the parameters of operation number in the graphs, we set $lb$ as 1 and $ub$ as 200 for Isra as well as DeclGen and Randoop-Gen in the experiment. To eliminate randomness, We run our approach and baselines separately for five times and calculate the average number. According to our results of the experiments, the coverage metrics of the three approaches are all saturated or converged, so it is a reasonable setting for our evaluations.

For investigating bug detection capability, aligned with the setting in  [16], for each method, we generate 300 computation graphs for testing compilers. Due to the difference of supported operations for each compiler, we run the generators with filtering the generated graphs that contain unsupported operations until the graph number reaches to 300. To reduce manual work on deduplication, we set the generated model relatively small with $lb$ as 1 and $ub$ as 10.

To save manual effort for checking duplicated bugs, we automatically check and filter the bugs with the same error messages and stack traces as produced before. For the rest of the bugs, two authors manually check their root causes through error messages, stack traces, and generated inputs to further eliminate duplicated bugs and false positives.

### IV-C _Metrics_

In order to evaluate the effectiveness and practicability of different approaches, we investigate on their bug-detection capability, by counting the number of distinct bugs they detect within a fixed number of test inputs when used to test real-world deep learning compilers.

Furthermore, to better measure various aspects of generated inputs, we inherit the coverage criteria from previous research work [23] and expand upon them to measure the diversity of computation graphs, including types, tensor shapes, and attributes of operations as well as connections between operations. The design of these coverage criteria is motivated by the fact that (1) existing traditional code coverage criteria are ineffective in deep learning testing [23], and neuron coverage criteria [29] are also invalid in our evaluation because compiler testing involves different input models, and (2) type and shape problems are major root causes of deep learning compiler bugs as demonstrated in a recent study [36], also, (3) a lot of high-level optimizations in deep learning compilers, which are error-prone due to continuous and frequent development and modifications [36, 8], could only be triggered by different types of specific connections between operations in the computation graphs [24].

Specifically, we design 11 types of metrics for measuring coverage among input space. The metrics are of two major categories: graph-level metrics and operation-level metrics. For operation-level metrics, we mainly follow the work by  [23]. For graph-level metrics, we design them with analogy of concepts in structural code coverage and combinatorial testing. Besides the preceding metrics, we also count the frequency of occurrences for operations and calculate the distribution of operations.

#### IV-C1 Graph-level metrics

Graph-level metrics are designed for measuring various aspects of a single generated model. Let a **test set** be the set of models generated by an approach. Given a test set $I$, which contains $n_{I}$ graphs, the graph-level metrics are defined as follows.

**Number of Operations (NOO)** of a graph $g$ is defined as the total number of operations in $g$. **Number of Operation Types (NOT)** of a graph $g$ is defined as the number of different types of operations in $g$. **Number of Operation Pairs (NOP)** of a graph $g$ is defined as the number of different edges in $g$ that connect two operations together. **Number of Operation Triples (NTR)** of a graph $g$ is defined as the number of different pairs of adjacent edges that connect three operations together in $g$. **Number of Shapes and Attributes (NSA)** of a graph $g$ is defined as the total number of different shapes of input tensors and attributes (except for its input dgrees) for each operation in graph $g$. These graph-level metrics for test set $I$ are defined as the average of each of them among all the graphs in $I$: $GLM(I)=\frac{\Sigma_{g}{GLM_{g}(g)}}{n_{I}}$, where $GLM\in\{NOO,NOT,NOP,NTR,NSA\}$.

#### IV-C2 Operation-level metrics

Operation-level metrics are designed for measuring various aspects of operations among the whole test set. An **operation corpus** is a set of operations with their attributes including the operation name and the possible number of different input degrees. Given an operation corpus $C$ containing $n_{C}$ different operations and a test set $I$, we first calculate the metric on each type of operator $o$ in $I$, denoted as $XXC_{op}(o)$, then we have the operation-level metric of $I$ as the average of the operation-level metric on different operators, i.e., $XXC(I)=\frac{\Sigma_{o}{XXC_{op}(o)}}{n_{C}}$, where $XXC\in\{OTC,IDC,ODC,SEC,DEC,SAC\}$. We simply explain the meanings of these six metrics as below, and detailed definitions of these operation-level metrics are shown in our project website [31].

**Operation Type Coverage (OTC)**, **Input Degree Coverage (IDC)**, **Output Degree Coverage (ODC)** show the diversity of operations types, and the diversity of the input and output degrees of them in the test set $I$ respectively. **Single Edge Coverage (SEC)** shows the diversity of edges between the operations in $I$. **Double Edge Coverage (DEC)** shows the diversity of pairs of edges that are adjacent, which is actually the coverage of different triples of operations that are connected in a graph in the test set. **Shapes and Attributes Coverage (SAC)** indicates the diversity of attributes of the operations (except for input degrees) and their input tensor shapes in the test set.

TABLE I: Results on Graph-level and Operation-level Metrics

|            | **Isra**     | **DeclGen** | **Randoop-** **Gen** | **Isra***   | **Muffin**  | **Isra****   | **NNSmith** |
| ---------- | ------------ | ----------- | -------------------- | ----------- | ----------- | ------------ | ----------- |
| **time/s** | **320.1713** | 9011.9172   | 4721.8233            | **20.1031** | 25847.6804  | **111.8615** | 880.7737    |
| **OTC**    | **100%**     | 97.536%     | 98.46%               | **100%**    | **100%**    | **100%**     | **100%**    |
| **IDC**    | **92.95%**   | 90.178%     | 89.966%              | **91.85%**  | 88.52%      | **89.54%**   | 88.71%      |
| **ODC**    | **11.848**   | 4.928       | 10.616               | **8.75**    | 4.22        | **6.925**    | 6.225       |
| **SEC**    | **98.27%**   | 67.804%     | 88.08%               | **98.15%**  | 35.49%      | **99.38%**   | 78.50%      |
| **DEC**    | **90.208%**  | 2.126%      | 45.324%              | **57.7%**   | 4.95%       | **84.30%**   | 28.70%      |
| **SPC**    | **3001.938** | 227.018     | 1509.356             | **1192.22** | 556.44      | **2822.9**   | 1641.725    |
| **NOO**    | **100.8766** | 2.8783      | 100.1231             | **10.4236** | **10.4236** | **16.3999**  | **16.3999** |
| **NOT**    | **45.237**   | 2.76        | 33.0021              | **8.6589**  | 5.3289      | **13.1333**  | 10.5113     |
| **NOP**    | **103.7621** | 1.4856      | 98.6460              | **7.8243**  | 6.399       | **14.5851**  | 10.4880     |
| **NTR**    | 102.9130     | 0.6042      | **105.5774**         | 4.6481      | **6.0766**  | **13.065**   | 7.6740      |
| **NSA**    | **26.6252**  | 1.5533      | 10.0211              | 5.9253      | **11.3604** | **10.8192**  | 10.1459     |

### IV-D _RQ1: Evaluation Results of Generated Inputs_

#### IV-D1 Operation-level metrics

The result of experiment on coverage measurement is shown in Table I. Firstly, with alignment on the number of generated inputs, we can find that Isra outperforms the baselines greatly with respect to the amount of time, showing the efficiency of our approach.

For operation-level metrics, we find that Isra is able to cover all kinds of operations that we have chosen and all kinds of input degrees of each type of operation. Compared with the two baselines, Isra has higher coverage on all of operation-level metrics, especially for $SEC$, $DEC$, and $SAC$.

#### IV-D2 Graph-level metrics

We find that the $NOO$ (Number of Operations) of our approach and Randoop-Gen are closer to the average of the lower bound and upper bound of the operation numbers that we set (consistent with our uniform sampling for the number of operations), while DeclGen’s $NOO$ remains at a significantly lower level. The reason is that DeclGen holds less probability to satisfy the semantic specifications, which leads to generating rather simple models and bad performance on the graph-level metrics. Randoop-Gen’s $NOP$ and $NTR$ are comparable with our approach, however, the operation types ($NOT$) of Isra are more diverse, making it outperform Randoop-Gen at coverage of operation pairs ($SEC$) and triples ($DEC$). The results of graph-level metrics indicate that Isra are capable of generating diverse, large and complex models.

#### IV-D3 Distribution of Operation Frequency

As shown in Figure 4, Figure 6, and Figure 6, Isra is able to generate different operations in a relatively uniform distribution, which is consistent with our uniform sampling for picking the type of operation. As a contrast, all of baselines fail to generate a sufficient number of operations with relatively complicated semantic specifications such as `Conv` and `Gemm`. It shows that all of baselines have a limitation that the diversity of models generated by them is weak. This is because the constraints of some operations are relatively complicated and less possible to satisfy. Those complex operations are less possible to be chosen in the valid output by the filter of the iterative checking process. Besides, among models generated by Muffin, `reshape` operation appears most frequently because Muffin forces the insertions of `reshape` operation before many operations to ensure semantic specifications.

Fig. 4: Distribution of Operation Frequency of Isra , DeclGen, and Randoop-Gen (captioning only parts of operations in x-axis for a clear presentation, numbers at y-axis are normalized with the total number).

Fig. 5: Distribution of Operation Frequency of Isra* and Muffin.

Fig. 6: Distribution of Operation Frequency of Isra** and NNSmith.

TABLE II: Results of Sensitivity Experiment of $picking\ rate$

| **Picking-** **Rate** | **time/s** | **NOP**    | **NTR**    | **NSA**   |
| --------------------- | ---------- | ---------- | ---------- | --------- |
| **0.5**               | **215.29** | 51.07      | 23.73      | **62.86** |
| **0.8**               | 260.47     | 82.91      | 63.99      | 42.05     |
| **0.9**               | 269.98     | 94.34      | 83.30      | 33.84     |
| **0.95**              | 270.01     | 100.17     | 94.19      | 29.54     |
| **0.97**              | **267.24** | **102.56** | **98.77**  | **27.77** |
| **0.99**              | 266.36     | **104.94** | **103.57** | 25.93     |

#### IV-D4 $picking\ rate$

To evaluate the effect of $picking\ rate$ parameter, we also compare the results of Isra with the setting of different $picking\ rates$. The settings are the same as the experiment on coverage measurement, except that we set the operation number in the graphs as a fixed number 100. The result is shown in Table II. If the $picking\ rate$ is relatively high, the operations are more likely to be matched with existing tensors, leading to $NOP$, $NTR$ going high. In the meanwhile, the shape of newly created tensors is more likely to be equal to the shape of previous tensors, leading to the result that $NSA$ goes down as the $picking\ rate$ increases. We finally choose its value as 0.97, as a trade-off.

|        | Isra   | DeclGen | Randoop- Gen | Muffin | TVMFuzz | NNSmith (Footnote 4: The number of NNSmith’s detected unique bugs on TVM is different from the results in the NNSmith’s paper [21] due to the different settings on the compiler versions and testing amount.) |
| ------ | ------ | ------- | ------------ | ------ | ------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| TVM    | **18** | 8       | 14           | 12     | 5       | **21**                                                                                                                                                                                                         |
| Glow   | **4**  | 2       | 2            | 2      | -       | **4**                                                                                                                                                                                                          |
| SophGo | **11** | 3       | 3            | 9      | -       | 7                                                                                                                                                                                                              |
| Total  | **33** | 13      | 19           | 23     | 5       | **32**                                                                                                                                                                                                         |

TABLE III: # unique bugs detected on different compilers.

Fig. 7: The overlaps of detected bugs among different approaches on testing three compilers (red for TVM, green for Glow, blue for SophGo).

### IV-E _RQ2: Evalution Results on Bug-Detection Capability_

We investigate the effectiveness of Isra and baselines in terms of distinct bugs detected in the same version of compiler subjects. After analysis of deduplication, Isra detects 33 unique bugs in total, as shown in Table III, performing better or as well than baselines on all of three benchmarks. The capability on bug detection shows the high effectiveness of Isra. To further evaluate bug-detection capability of Isra, we conduct a study on the bugs Isra detected.

#### IV-E1 Bug Study

Among all of unique bugs detected by  Isra, we categorize them into two types based on the test oracles detecting them: (1) _error bug_ (29 of 33) : the given input triggers an error, crash or unexpected exception during compilation; (2) _inconsistency bug_ (4 of 33): the compiler executes the given input and terminates normally but the compiled model produces different outputs according to differential testing.

After we report found bugs to the corresponding community, compiler developers give responses for most of them, all with positive feedback. Among all of bugs found by Isra, there are 24 previously unknown bugs. Until now, a majority of our detected bugs (27 of 33) have already been fixed by developers, with 16 bugs directly owing to our bug reporting/pull requests, benefiting all the compiler users and their applications. One of TVM core developers replies with the following message for bugs reported by us (Footnote 5: `https://github.com/apache/tvm/pull/7208#issuecomment-754406762`): “These two errors that you generated were excellent real bugs with the importer and were very easy to understand and replicate with your post. If they’re being auto-generated they look excellent!” The feedback from real-world developers is also strong evidence showing that Isra is practical for testing real-world deep learning compilers and able to detect critical bugs in practice.

We list 24 previously unknown bugs (as well as bug reports) detected by Isra in Table IV, including the stage of root causes, the time it takes to have the bug confirmed and fixed, and the GitHub issue ID  (Footnote 6: For reference, the URLs of TVM’s and Glow’s bug reports are https://github.com/apache/tvm/issues/#IssueID, and https://github.com/pytorch/glow/issues/#IssueID. The URLs for SophGo’s bug reports are internal and not publicly accessible.) for reference. The details of confirmed/fixed bugs are as follows.

**TVM-1** is a bug in the compiler backend, caused by a pass named `DynamicToStatic` which should not be defined at optimization level 3. It will lead the internal error when the deep learning model contains operations such as `MatMul`, `Dropout`. After our reporting, developers reordered passes in the backend and lowered `DynamicToStatic` optimization level to fix it  (Footnote 7: `https://github.com/apache/tvm/pull/7213`).

**TVM-2** is a bug in the compiler frontend. The TVM developer has explained the cause of the bug and fixed it (Footnote 8: `https://github.com/apache/tvm/issues/7202#issuecomment-754372403`): “It’s due to a bad assumption made in `PRelu` conversion about the input layout……Our current PRelu converter assumes that incoming data is in NCHW format and that the slope will have C total elements. Neither of these are actual requirements for ONNX `PReLu`.”

**TVM-3** and **TVM-4** are bugs in the compiler frontend. Some of parameters in `LpPool` and `LeakyRelu` operation in ONNX standard allow default value but it was not supported in TVM.

TABLE IV: Previously unknown bugs detected by Isra.

| ID        | Type          | Location | Confirmed | Fixed     | Issue ID |
| --------- | ------------- | -------- | --------- | --------- | -------- |
| TVM-1     | error         | backend  | <1 day    | 10 days   | 7200     |
| TVM-2     | error         | frontend | <1 day    | <1 day    | 7202     |
| TVM-3     | error         | frontend | <1 day    | 6 months  | 7241     |
| TVM-4     | error         | frontend | <1 day    | <1 day    | 7244     |
| TVM-5     | error         | backend  | 7 months  | 7 months  | 7262     |
| TVM-6     | error         | frontend | 42 days   | 42 days   | 7263     |
| TVM-7     | error         | frontend | <2 days   | 10 months | 8889     |
| TVM-8     | error         | backend  | <2 days   | 10 months | 8890     |
| TVM-9     | inconsistency | backend  | N/A       | 10 months | 7270     |
| TVM-10    | inconsistency | unknown  | N/A       | N/A       | 12734    |
| TVM-11    | error         | unknown  | N/A       | N/A       | 12735    |
| Glow-1    | error         | backend  | 13 days   | N/A       | 5995     |
| Glow-2    | error         | unknown  | N/A       | N/A       | 5991     |
| SophGo-1  | error         | frontend | <3 days   | N/A       | *        |
| SophGo-2  | error         | backend  | <3 days   | <7 days   | *        |
| SophGo-3  | error         | backend  | <3 days   | <7 days   | *        |
| SophGo-4  | error         | frontend | <3 days   | <7 days   | *        |
| SophGo-5  | error         | backend  | <3 days   | <7 days   | *        |
| SophGo-6  | error         | backend  | <3 days   | <7 days   | *        |
| SophGo-7  | inconsistency | backend  | <3 days   | <7 days   | *        |
| SophGo-8  | error         | frontend | <3 days   | <7 days   | *        |
| SophGo-9  | error         | frontend | <3 days   | <7 days   | *        |
| SophGo-10 | error         | frontend | <3 days   | N/A       | *        |
| SophGo-11 | error         | backend  | <3 days   | <7 days   | *        |

**TVM-5** is a bug in the compiler backend, which catches an edge case of the compiler’s type checker as explained by a TVM developer (Footnote 9: `https://github.com/apache/tvm/issues/7262#issuecomment-911968074`).

**TVM-6** and **TVM-7** are bugs in the compiler frontend. The former is due to that one of input tensors in `Gemm` operation can be optional by the standard but the TVM doesn’t allow that behavior. The latter is due to the fact that “`Split` operation is not dynamic inputs” as explained by the compiler developer.

**TVM-8** is a bug in the compiler backend due to inconsistent specifications between different versions on `Squeeze` operation, causing erroneous implementation in the compiler.

**TVM-9** is a bug in the compiler backend. The erroneous backend implementation causes the inconsistent outputs on a model containing `Flatten` and `ReduceL1` operation. Developers have not confirmed this bug, but it has been fixed in the next released version of the compiler.

**Glow-1** is a bug in the compiler backend due to that `ReduceSum` operation in the input model contains multi axis inputs and attributes.

**SophGo-1** is a bug in the compiler frontend. The compiler does not support that the weight tensor of `Conv` operation is an input tensor. Developers do not fix this bug due to the reason that they suppose users take this parameter as a constant because this parameter usually does not change after deployment.

**SophGo-2** is a bug in the compiler backend. If the inputs of `Mean` operation are the same tensor, then the calculation of mean operation will throw exception due to the naming error.

**SophGo-3** is a bug in the compiler backend. `ReduceProd` operation will register a buffer, but buffer size has not been assigned which leads to the incorrect parameters in calculation and further causes the final result wrong.

**SophGo-4** is a bug in the compiler frontend due to erroneous parsing for `Pooling` operation.

**SophGo-5** is a bug in the compiler backend due to incorrect implementation on `Split` operation.

**SophGo-6** is a bug in the compiler backend. The compiler assumes the second input of `PRelu` holds a specific shape which is not consistent with the specification.

**SophGo-7** is a bug in the compiler backend. The compiler backend incorrectly covers the input data for the calculation on `Cos` operation, causing the wrong results of model’s output.

**SophGo-8**, **SophGo-9**, and **SophGo-10** are bugs in the compiler frontend due to erroneous parsing for `Unsqueeze` operation, `Split` operation and `Gemm` operation. ONNX standard of some operations has changed after version 13. The compiler only implements old version and is not compatible with latest standard. Developers do not fix **SophGo-10** due to the same reason as **SophGo-1**.

**SophGo-11** is a bug in the compiler backend due to incorrect implementation on `Resize` operation.

#### IV-E2 False positives

Though our test generation approach is sound (i.e., the models generated by our approach ensures the validity), false positives may be introduced by floating point errors [42, 41]. For differential testing, one of test oracles we used, when it comes to checking output equivalence, false alarms may be produced due to floating point errors/inaccuracies. To reduce false alarms, we use a high error tolerance in comparison of models’ outputs (the relative error is set to 10% as mentioned in Section IV-B), which is similar to a parallel work [21]. In our evaluation, Isra did not find false positives caused by the floating-point errors.

### IV-F _RQ3: Comparison with State-of-the-art Approaches_

We compare Isra with three state-of-the-art approaches (i.e., Muffin [16], TVMFuzz [36] and NNSmith [21]) in terms of coverage and bug detection capability.

For the comparison on coverage, as result shown in Table I, (1) under the same settings, Isra* outperforms Muffin on most of coverage metrics except for only $NTR$ and $NSA$, and (2) under the same settings, Isra** consistently outperforms NNSmith on all of coverage metrics. The reasons why Muffin achieves higher $NTR$ and $NSA$ than Isra* are as follows. For $NTR$, this is mainly because Muffin contains a cells mode, which will favor generating dense graph structure which contains many triples, but its $DEC$ is still significantly low compared with Isra*, due to the fewer types of operations in per graph ($NOT$). Muffin’s higher coverage on $NSA$ is because Muffin inserts `Reshape` layers between adjacent layers for patching tensor structural constraints in a hardcode way, leads to change tensor shape frequently. However, Muffin is still significantly lower than Isra on $SAC$, which is the coverage of $NSA$ among the whole test set.

For the comparison on bug detection capability, as shown in Table III, Isra detects more bugs than Muffin on three compilers, with 1.5x, 2x, 1.22x respectively, in total 33 versus 23. Also, Isra significantly outperforms TVMFuzz on detecting bugs on TVM with 18 versus 5. Isra achieves comparable results compared to NNSmith (33 versus 32) on three compilers. In addition, we also investigate the overlaps of detected bugs among Isra, Muffin, TVMFuzz, and NNSmith as shown in Figure 7. There are overlapping bugs among them as well as distinct non-overlapping bugs, indicating that these approaches are complementary. There is no overlapping bug between TVMFuzz and other approaches, primarily because TVMFuzz fuzzes on low-level Relay IR instead of computational graphs.

Overall, as shown in evaluation results, compared to state-of-the-art approaches under the same settings, Isra outperforms those approaches on various coverage metrics, and also achieves comparable and complementary results on bug detection. The results indicates that (1) Isra is more effective and more efficient than existing approaches for test generation, (2) Isra is effective and complementary to existing approaches for detecting bugs in real-world compilers.

## V Related Work

_Random Testing and Test Generation_. Random testing [26] simply constructs test inputs in a random manner. For example, Randoop [27] and EvoSuite [11] aim to generate JUnit tests for classes by incrementally combining sequences of method calls. Besides many aspects of advantages, random testing still faces problems including inefficiency, imprecision, and lack of available information to guide test generation. To test deep learning compilers, our work conducts random testing by enhancing the effectiveness of test generation. Another test generation way is bounded-exhaustive testing. For example, UDITA [12] uses bounded-exhaustive testing to enumerate the paths through the generator with various optimizations. For deep learning models, the space of computation graph and the shape of tensors in it can be super large, and the valid space is very sparse; thus, it is intolerable to enumerate all kinds of the inputs by searching.

_Grammar-based Fuzzing_. Fuzzing is a common approach for randomly generating inputs to test software. It may generate inputs from scratch, or do mutation on a series of valid seed inputs. Without any knowledge of the input of the software under test, generating valid inputs randomly is ineffective, especially for the software such as compilers whose inputs are highly-structured. To improve it, grammar-based fuzzing [14, 17] is proposed, which relies on a grammar specification to generate structured inputs, usually in context-free forms. Deep learning models with semantic specifications fail to be represented as a context-free grammar. Recently Padhye et al. [28] propose Zest, which is based on coverage-guided fuzzing, targeting at producing semantically valid inputs. However, Zest still requires developers to manually design a generator that can construct syntactically valid test programs. Different implementations for the generator could highly affect the effectiveness of test generation, especially for languages with complicated specifications such as deep learning models.

_Testing Deep Learning Toolkits_. Deep learning toolkits include deep learning libraries (frameworks) and deep learning compilers. The differences between them lie in their primary functions and interfaces provided to users, which result in divergent emphases in designing corresponding testing approaches.

Deep learning libraries, such as Keras and TensorFlow, are primarily used for simplifying the implementation of deep learning models, they provide high-level APIs and abstractions of pre-defined layers/models as well as optimizers, loss functions and other utilities that allow users to easily define and train deep learning models. To test deep learning libraries, LEMON [40] and Muffin [16] focus on generating parameters and call sequences of high-level APIs.

Deep learning compilers, such as TVM, are designed to transform deep learning models into efficient low-level code for deployment and execution on different hardware devices, and they focus on optimizing the computational graph of the models to improve execution efficiency. To test deep learning compilers, one direction is to directly generate inputs of deep learning compilers, i.e., computation graphs, including research work GraphFuzzer [23] and MT-DLComp [41]; another direction is to fuzz low-level intermediate representation of the compiler (e.g., TVM’s compiler-specific intermediate representation), including research work TVMFuzz [36] and Tzer [22]. Our approach, Isra, as well as its two parallel works NNSmith [21] and HirGen [24] belong to the former, i.e. test generation of computation graphs.

To generate test inputs for deep learning toolkits, the validity of test inputs is a critical challenge: invalid test inputs will largely diminish effectiveness and efficiency of testing. To address it, different techniques are proposed by existing research work. For example, Muffin [16], GraphFuzzer [23] and HirGen [24] are all restricted to certain types of operations and connections for generating computation graphs, which will bias the generated graphs. Specifically, Muffin [16] ensures the semantic specification by inserting the reshape layers between adjacent layers in origin models. Unfortunately, doing so biases the generated computation graphs to include many `Reshape` operations as shown in our evaluation. GraphFuzzer [23] and HirGen [24] try to adjust mismatched tensor shapes through slicing and padding. They will also bias the generated computation graphs to include many `Slice` and `Padding` operations.

NNSmith [21], as a parallel work with  Isra, addresses the validity challenge by leveraging the existing constraint solver Z3 [5]. However, it leads to a further problem which is lack of diversity due to that existing constraint solvers tend to pick boundary values for constraints. To relieve this problem, NNSmith tries to iteratively add extra constraints (named “attribute binning” [21]). When extra constraints produce an unsatisfiable one, NNSmith will randomly drop some of the constraints and retry, until it succeeds. It results in following disadvantages: (1) extra overhead for constraint solving due to the iteratively retrying; (2) a biased distribution of operations and parameters in the generated models, the models tend to contain more “simple” operations such as `Add` and `Sub`, and less “complicated” operations such as `Conv` and `Gemm` (as seen in both of the results in NNSmith’s paper [21] and our evaluation).

Compared with related work, our test generation approach overcomes the validity challenge by the domain-specific constraint solver proposed in this paper. It offers several advantages as follows:

- •

The computation graphs generated by our approach are more diverse because our domain-specific constraint solver can sample diverse operations/parameters without bias, as evidenced in our evaluation.

- •

Our approach is more efficient due to lower computational costs compared to other solutions such as repeatedly calling the external constraint solver (as NNSmith did), as evidenced in our evaluation.

- •

Our approach is more scalable because our domain-specific constraint solver is lightweight and backtrack-free, without inherent limitations on the type and the size of generated computation graphs, which is potentially beneficial for other scenarios such as generating extreme test cases for stress testing.

Besides test generation for valid computation graphs, existing research work also proposes other techniques to enhance the effectiveness of deep learning compiler testing, which are orthometric to our approach. NNSmith [21] conducts value searching for improving numeric validity with gradients. HirGen [24] proposes “disruptive generation” to generate computation graphs containing obvious breaks of specifications for detecting incorrect exception handling bugs. In addition, mutation-based approaches such as TVMFuzz [36] and Tzer [22], conduct a series of heuristic-based mutation rules on seed inputs (i.e., existing models) at the compiler’s low-level intermediate representation. Our approach is complementary to these techniques.

## VI Conclusion

In this paper, to construct diverse and semantically valid computation graphs for testing deep learning compilers, we proposed a new approach named Isra, including a novel domain-specific solver for effectively resolving constraints on computation graphs. We have implemented and evaluated our approach against five baselines, and also applied Isra to test three real-world deep learning compilers. The evaluation results show that (1) Isra outperforms the baselines including two state-of-the-art approaches (Muffin [16] and NNSmith [21]) on coverage metrics, demonstrating Isra’s effectiveness in generating diverse computation graphs; (2) Isra performs better or as well than state-of-the-art approaches on bug detection, the result of Isra is also complementary to those from existing approaches; (3) Isra detects 24 previously unknown bugs in the released versions of the three compilers, demonstrating its high value in practice.

## VII Acknowledgments

This work was partially supported by National Natural Science Foundation of China under Grant No. 62161146003, and the Tencent Foundation/XPLORER PRIZE.

We would like to thank Haiyue Ma, Zhengkai Wu, Chenxi Li for their help with improving the presentation of this work.

## References

[1] Krzysztof R. Apt. _Principles of constraint programming_. Cambridge University Press, 2003.
[2] Chandrasekhar Boyapati, Sarfraz Khurshid, and Darko Marinov. Korat: Automated testing based on java predicates. ISSTA ’02, page 123–133, New York, NY, USA, 2002. Association for Computing Machinery.
[3] Junjie Chen, Jibesh Patra, Michael Pradel, Yingfei Xiong, Hongyu Zhang, Dan Hao, and Lu Zhang. A survey of compiler testing. _ACM Comput. Surv._, 53(1):4:1–4:36, 2020.
[4] Tianqi Chen, Thierry Moreau, Ziheng Jiang, Lianmin Zheng, Eddie Q. Yan, Haichen Shen, Meghan Cowan, Leyuan Wang, Yuwei Hu, Luis Ceze, Carlos Guestrin, and Arvind Krishnamurthy. TVM: an automated end-to-end optimizing compiler for deep learning. In Andrea C. Arpaci-Dusseau and Geoff Voelker, editors, _13th USENIX Symposium on Operating Systems Design and Implementation, OSDI 2018, Carlsbad, CA, USA, October 8-10, 2018_, pages 578–594. USENIX Association, 2018.
[5] Leonardo Mendonça de Moura and Nikolaj Bjørner. Z3: an efficient SMT solver. In C. R. Ramakrishnan and Jakob Rehof, editors, _Tools and Algorithms for the Construction and Analysis of Systems, 14th International Conference, TACAS 2008, Held as Part of the Joint European Conferences on Theory and Practice of Software, ETAPS 2008, Budapest, Hungary, March 29-April 6, 2008. Proceedings_, volume 4963 of _Lecture Notes in Computer Science_, pages 337–340. Springer, 2008.
[6] Leonardo Mendonça de Moura and Nikolaj S. Bjørner. Efficient e-matching for SMT solvers. In Frank Pfenning, editor, _Automated Deduction - CADE-21, 21st International Conference on Automated Deduction, Bremen, Germany, July 17-20, 2007, Proceedings_, volume 4603 of _Lecture Notes in Computer Science_, pages 183–198. Springer, 2007.
[7] Rina Dechter. From local to global consistency. _Artificial intelligence_, 55(1):87–107, 1992.
[8] Xiaoting Du, Zheng Zheng, Lei Ma, and Jianjun Zhao. An empirical study on common bugs in deep learning compilers. In _2021 IEEE 32nd International Symposium on Software Reliability Engineering (ISSRE)_, pages 184–195. IEEE, 2021.
[9] Rafael Dutra, Jonathan Bachrach, and Koushik Sen. Smtsampler: efficient stimulus generation from complex SMT constraints. In Iris Bahar, editor, _Proceedings of the International Conference on Computer-Aided Design, ICCAD 2018, San Diego, CA, USA, November 05-08, 2018_, page 30. ACM, 2018.
[10] Bassem Elkarablieh, Darko Marinov, and Sarfraz Khurshid. Efficient solving of structural constraints. In Barbara G. Ryder and Andreas Zeller, editors, _Proceedings of the ACM/SIGSOFT International Symposium on Software Testing and Analysis, ISSTA 2008, Seattle, WA, USA, July 20-24, 2008_, pages 39–50. ACM, 2008.
[11] Gordon Fraser and Andrea Arcuri. Evosuite: automatic test suite generation for object-oriented software. In _Proceedings of the 19th ACM SIGSOFT symposium and the 13th European conference on Foundations of software engineering_, pages 416–419, 2011.
[12] Milos Gligoric, Tihomir Gvero, Vilas Jagannath, Sarfraz Khurshid, Viktor Kuncak, and Darko Marinov. Test generation through programming in udita. In _Proceedings of the 32nd ACM/IEEE International Conference on Software Engineering-Volume 1_, pages 225–234, 2010.
[13] Milos Gligoric, Tihomir Gvero, Steven Lauterburg, Darko Marinov, and Sarfraz Khurshid. Optimizing generation of object graphs in java pathfinder. In _Second International Conference on Software Testing Verification and Validation, ICST 2009, Denver, Colorado, USA, April 1-4, 2009_, pages 51–60. IEEE Computer Society, 2009.
[14] Patrice Godefroid, Adam Kiezun, and Michael Y Levin. Grammar-based whitebox fuzzing. In _Proceedings of the 29th ACM SIGPLAN conference on programming language design and implementation_, pages 206–215, 2008.
[15] Erich Grädel, Phokion G Kolaitis, Leonid Libkin, Maarten Marx, Joel Spencer, Moshe Y Vardi, Yde Venema, Scott Weinstein, et al. _Finite Model Theory and its applications_. Springer, 2007.
[16] Jiazhen Gu, Xuchuan Luo, Yangfan Zhou, and Xin Wang. Muffin: Testing deep learning libraries via neural architecture fuzzing. In _44th IEEE/ACM 44th International Conference on Software Engineering, ICSE 2022, Pittsburgh, PA, USA, May 25-27, 2022_, pages 1418–1430. ACM, 2022.
[17] Christian Holler, Kim Herzig, and Andreas Zeller. Fuzzing with code fragments. In Tadayoshi Kohno, editor, _Proceedings of the 21th USENIX Security Symposium, Bellevue, WA, USA, August 8-10, 2012_, pages 445–458. USENIX Association, 2012.
[18] Norman P. Jouppi, Cliff Young, Nishant Patil, David A. Patterson, Gaurav Agrawal, Raminder Bajwa, Sarah Bates, Suresh Bhatia, Nan Boden, Al Borchers, Rick Boyle, Pierre-luc Cantin, Clifford Chao, Chris Clark, Jeremy Coriell, Mike Daley, Matt Dau, Jeffrey Dean, Ben Gelb, Tara Vazir Ghaemmaghami, Rajendra Gottipati, William Gulland, Robert Hagmann, C. Richard Ho, Doug Hogberg, John Hu, Robert Hundt, Dan Hurt, Julian Ibarz, Aaron Jaffey, Alek Jaworski, Alexander Kaplan, Harshit Khaitan, Daniel Killebrew, Andy Koch, Naveen Kumar, Steve Lacy, James Laudon, James Law, Diemthu Le, Chris Leary, Zhuyuan Liu, Kyle Lucke, Alan Lundin, Gordon MacKean, Adriana Maggiore, Maire Mahony, Kieran Miller, Rahul Nagarajan, Ravi Narayanaswami, Ray Ni, Kathy Nix, Thomas Norrie, Mark Omernick, Narayana Penukonda, Andy Phelps, Jonathan Ross, Matt Ross, Amir Salek, Emad Samadiani, Chris Severn, Gregory Sizikov, Matthew Snelham, Jed Souter, Dan Steinberg, Andy Swing, Mercedes Tan, Gregory Thorson, Bo Tian, Horia Toma, Erick Tuttle, Vijay Vasudevan, Richard Walter, Walter Wang, Eric Wilcox, and Doe Hyun Yoon. In-datacenter performance analysis of a tensor processing unit. In _Proceedings of the 44th Annual International Symposium on Computer Architecture, ISCA 2017, Toronto, ON, Canada, June 24-28, 2017_, pages 1–12. ACM, 2017.
[19] Vipin Kumar. Algorithms for constraint-satisfaction problems: A survey. _AI magazine_, 13(1):32–32, 1992.
[20] Chris Leary and Todd Wang. Xla - tensorflow, compiled, 2017. Accessed: 2020-04-22.
[21] Jiawei Liu, Jinkun Lin, Fabian Ruffy, Cheng Tan, Jinyang Li, Aurojit Panda, and Lingming Zhang. Nnsmith: Generating diverse and valid test cases for deep learning compilers. In Tor M. Aamodt, Natalie D. Enright Jerger, and Michael M. Swift, editors, _Proceedings of the 28th ACM International Conference on Architectural Support for Programming Languages and Operating Systems, Volume 2, ASPLOS 2023, Vancouver, BC, Canada, March 25-29, 2023_, pages 530–543. ACM, 2023.
[22] Jiawei Liu, Yuxiang Wei, Sen Yang, Yinlin Deng, and Lingming Zhang. Coverage-guided tensor compiler fuzzing with joint ir-pass mutation. _Proc. ACM Program. Lang._, 6(OOPSLA1):1–26, 2022.
[23] Weisi Luo, Dong Chai, Xiaoyue Run, Jiang Wang, Chunrong Fang, and Zhenyu Chen. Graph-based fuzz testing for deep learning inference engines. In _43rd IEEE/ACM International Conference on Software Engineering, ICSE 2021, Madrid, Spain, 22-30 May 2021_, pages 288–299. IEEE, 2021.
[24] Haoyang Ma, Qingchao Shen, Yongqiang Tian, Junjie Chen, and Shing-Chi Cheung. Fuzzing deep learning compilers with hirgen. In René Just and Gordon Fraser, editors, _Proceedings of the 32nd ACM SIGSOFT International Symposium on Software Testing and Analysis, ISSTA 2023, Seattle, WA, USA, July 17-21, 2023_, pages 248–260. ACM, 2023.
[25] Microsoft. Onnx github repository, 2017. Accessed: 2020-04-16.
[26] Alessandro Orso and Gregg Rothermel. Software testing: a research travelogue (2000–2014). In _Future of Software Engineering Proceedings_, pages 117–132. 2014.
[27] Carlos Pacheco, Shuvendu K Lahiri, Michael D Ernst, and Thomas Ball. Feedback-directed random test generation. In _29th International Conference on Software Engineering (ICSE’07)_, pages 75–84. IEEE, 2007.
[28] Rohan Padhye, Caroline Lemieux, Koushik Sen, Mike Papadakis, and Yves Le Traon. Semantic fuzzing with zest. In _Proceedings of the 28th ACM SIGSOFT International Symposium on Software Testing and Analysis_, pages 329–340, 2019.
[29] Kexin Pei, Yinzhi Cao, Junfeng Yang, and Suman Jana. Deepxplore: Automated whitebox testing of deep learning systems. In _Proceedings of the 26th Symposium on Operating Systems Principles, Shanghai, China, October 28-31, 2017_, pages 1–18. ACM, 2017.
[30] Patrick Prosser. Hybrid algorithms for the constraint satisfaction problem. _Computational intelligence_, 9(3):268–299, 1993.
[31] Luyao Ren. Isra project repository, https://github.com/israproj/isra, 2022.
[32] Andrew Reynolds, Cesare Tinelli, and Leonardo De Moura. Finding conflicting instances of quantified formulas in smt. In _2014 Formal Methods in Computer-Aided Design (FMCAD)_, pages 195–202. IEEE, 2014.
[33] Andrew Reynolds, Cesare Tinelli, Amit Goel, Sava Krstić, Morgan Deters, and Clark Barrett. Quantifier instantiation techniques for finite model finding in smt. In _International Conference on Automated Deduction_, pages 377–391. Springer, 2013.
[34] Andrew Reynolds, Cesare Tinelli, Amit Goel, Sava Krstic, Morgan Deters, and Clark W. Barrett. Quantifier instantiation techniques for finite model finding in SMT. In Maria Paola Bonacina, editor, _Automated Deduction - CADE-24 - 24th International Conference on Automated Deduction, Lake Placid, NY, USA, June 9-14, 2013. Proceedings_, volume 7898 of _Lecture Notes in Computer Science_, pages 377–391. Springer, 2013.
[35] Nadav Rotem, Jordan Fix, Saleem Abdulrasool, Summer Deng, Roman Dzhabarov, James Hegeman, Roman Levenstein, Bert Maher, Nadathur Satish, Jakob Olesen, Jongsoo Park, Artem Rakhov, and Misha Smelyanskiy. Glow: Graph lowering compiler techniques for neural networks. _CoRR_, abs/1805.00907, 2018.
[36] Qingchao Shen, Haoyang Ma, Junjie Chen, Yongqiang Tian, Shing-Chi Cheung, and Xiang Chen. A comprehensive study of deep learning compiler bugs. In Diomidis Spinellis, Georgios Gousios, Marsha Chechik, and Massimiliano Di Penta, editors, _ESEC/FSE ’21: 29th ACM Joint European Software Engineering Conference and Symposium on the Foundations of Software Engineering, Athens, Greece, August 23-28, 2021_, pages 968–980. ACM, 2021.
[37] Keras Team. Keras project repository, 2022.
[38] ONNX Team. Tensorflow-onnx project repository, 2022.
[39] Alan Mathison Turing et al. On computable numbers, with an application to the entscheidungsproblem. _J. of Math_, 58(345-363):5, 1936.
[40] Zan Wang, Ming Yan, Junjie Chen, Shuang Liu, and Dongdi Zhang. Deep learning library testing via effective model generation. In Prem Devanbu, Myra B. Cohen, and Thomas Zimmermann, editors, _ESEC/FSE ’20: 28th ACM Joint European Software Engineering Conference and Symposium on the Foundations of Software Engineering, Virtual Event, USA, November 8-13, 2020_, pages 788–799. ACM, 2020.
[41] Dongwei Xiao, Zhibo Liu, Yuanyuan Yuan, Qi Pang, and Shuai Wang. Metamorphic testing of deep learning compilers. _Proc. ACM Meas. Anal. Comput. Syst._, 6(1):15:1–15:28, 2022.
[42] Daming Zou, Ran Wang, Yingfei Xiong, Lu Zhang, Zhendong Su, and Hong Mei. A genetic algorithm for detecting significant floating-point inaccuracies. In _2015 IEEE/ACM 37th IEEE International Conference on Software Engineering_, volume 1, pages 529–539, 2015.
