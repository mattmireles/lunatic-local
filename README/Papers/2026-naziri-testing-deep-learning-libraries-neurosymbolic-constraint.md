# Testing Deep Learning Libraries via Neurosymbolic Constraint Learning

> **Paper metadata**
>
> - **Authors:** M M Abid Naziri, Shinhae Kim, Feiran Qin, Marcelo d'Amorim, Saikat Dutta
> - **Published:** 2026-01-21
> - **Venue:** arXiv (no publication venue in its registry records)
> - **Identifier:** `arXiv:2601.15493v1`
> - **Source URL:** https://arxiv.org/abs/2601.15493v1
> - **Edition:** arxiv:2601.15493v1
> - **Ingest source:** `README/Papers/pdfs/2026-naziri-testing-deep-learning-libraries-neurosymbolic-constraint.pdf`
> - **PDF SHA-256:** `c16e03f8de89afd1e6cbc3e6870ae64daebb4f152baffac917ab8ee7a5bcdba1`
> - **HTML SHA-256:** `2ef691e7ac24945865cb581ca2d28a51b2671b2024865ee159346ec4de6179ed`
> - **Evidence Digest:** `841343b67f99b1cf648cf45ab5adb3fbfbd5cf431fc882c05fcbdf4d86ffc358`
> - **Ingested:** 2027-01-01
> - **Transcription method:** arxiv-html-to-md.py (exact-version HTML5 AST, gated by check-cleanup.py --mode pdf-html --html-source)

## Related repository material

- **Papers:** [NNSmith: Generating Diverse and Valid Test Cases for Deep Learning Compilers](./2022-liu-nnsmith-generating-diverse-valid-test-cases.md) — cited in references (DOI 10.1145/3575693.3575707)
- **Papers:** [ACETest: Automated Constraint Extraction for Testing Deep Learning Operators](./2023-shi-acetest-automated-constraint-extraction-testing-deep.md) — cited in references (DOI 10.1145/3597926.3598088)

- **Plan & brief:** [Plan 002 — Verification pipeline](../Plans/002-verification-pipeline-and-ergonomics-plan.md) · [Research brief](../Guides/.briefs/inference-verification-methodology-find-papers-brief.md) — this search collected the paper for its kernel, scheduler or measurement verification method.

---

Conference: 2026 IEEE/ACM 48th International Conference on Software Engineering; April 12–18, 2026; Rio de Janeiro, Brazil2026 IEEE/ACM 48th International Conference on Software Engineering (ICSE ’26), April 12–18, 2026, Rio de Janeiro, BrazilDOI: 10.1145/3744916.3787800ISBN: 979-8-4007-2025-3/2026/04

## Abstract.

Deep Learning (DL) libraries (e.g., Pytorch) are popular in the development of AI applications. These libraries are complex and contain bugs. Researchers have proposed various bug-finding techniques for such libraries. Yet, there is much room for improvement. A key challenge in testing DL libraries is the lack of API specifications. Prior testing approaches often inaccurately model the input specifications of DL APIs, resulting in missed valid inputs that could reveal bugs or false alarms due to invalid inputs.

To address this challenge, we develop Centaur– the _first_ neurosymbolic technique to test DL library APIs using dynamically learned input constraints. Centaur leverages the key idea that formal API constraints can be _learned_ from a small number of automatically generated seed inputs, and that the learned constraints can be solved using SMT solvers to generate valid and diverse test inputs to test the API.

We develop a novel grammar that represents first-order logic formulae over API parameters and expresses tensor-related properties (e.g., shape, tensor data types, etc.) as well as relational properties between parameters. We use the grammar to guide a Large Language Model (LLM) to enumerate syntactically correct candidate rules, which we then validate using the seed inputs. Further, we develop a custom refinement strategy to prune the set of learned rules to eliminate spurious or redundant rules. We use the learned constraints to systematically generate valid and diverse inputs for the API by integrating SMT-based solving with randomized sampling.

We evaluate Centaur for testing PyTorch and TensorFlow. Our results show that Centaur’s constraints have a recall of 94.0% and a precision of 94.0% on average. In terms of coverage, Centaur covers 203, 150, and 9,608 more branches than TitanFuzz, ACETest and Pathfinder, respectively. Using Centaur, we also detect 26 new bugs in PyTorch and TensorFlow, 18 of which are confirmed.

###### Keywords:

Deep Learning Libraries, Software Testing, Specification Inference, Large Language Models

(Footnote †: cc-license: by)

## 1. Introduction

AI-enabled applications are prolific today. Deep Learning (DL) libraries, such as TensorFlow (Abadi et al., 2016), and Pytorch (Paszke et al., 2019) provide the learning components to build these applications. DL libraries are very complex systems and prone to bugs. Finding bugs in DL libraries is an important and challenging problem that recent prior work has tackled (Jia et al., 2021; Xie et al., 2022; Wei et al., 2022; Chen et al., 2023).

Despite the impressive advances of recent testing techniques, there still is much room to improve their ability to find _deep bugs_, i.e., bugs associated with the core functionality of the APIs. DL library APIs often do not come with formal input specifications. Hence, most existing techniques are either oblivious to the input constraints of the APIs under test (e.g., DeepREL (Deng et al., 2022) and FreeFuzz (Wei et al., 2022)) or are imprecise in modeling input constraints (e.g., DocTer (Xie et al., 2022) and ACETest (Shi et al., 2023a)). Prior techniques for mining API input constraints use either API documentation (e.g., DocTer) or symbolic code analysis (e.g., ACETest and Pathfinder (Kim et al., 2025)). Mining constraints from either source can be challenging. API documentation is often incomplete and sometimes specifications can be scattered across multiple documents. On the other hand, symbolic techniques (e.g., by analyzing path conditions) can be costly and imprecise. Due to these challenges, such techniques often mostly reveal shallow bugs, i.e., bugs associated with input validity checkers of the APIs as opposed to bugs related to the deeper functionality of the API. To reveal deep (semantic) bugs, it is important to accurately model the input constraints for each API in DL library.

`torch.add(input, other, *, alpha=1, out=None) → Tensor` Adds `other`, scaled by `alpha`, to `input`. `out[i] = input[i] + alpha × other[i]` Supports **broadcasting** to a common shape, type promotion, and integer, float, and complex inputs. **Parameters** • `input (Tensor)` – the input tensor. • `other (Tensor or Number)` – the tensor or number to add to input. **Keyword Arguments** • `alpha (Number)` – the multiplier for `other`. • `out (Tensor, optional)` – the output tensor.

(a) API documentation (`torch.add`)

**Many PyTorch operations** support NumPy’s broadcasting semantics. See NumPy Broadcasting for details. **General Semantics:** Two tensors are _broadcastable_ if: • Each tensor has at least one dimension. • When iterating over dimensions from the trailing end,  the sizes must either be equal,  one is 1, or  one is missing. `>>>x = torch.empty(5, 3, 4, 1) >>> y = torch.empty( 3, 1, 1) # x and y are broadcastable. # 1st trailing dimension: both have size 1 # 2nd trailing dimension: y has size 1 # 3rd trailing dimension: x size == y size # 4th trailing dimension: y dimension doesn’t exist`

(b) Broadcasting semantics (`torch.add`)

Figure 1. Documentation for PyTorch API and broadcasting semantics.

**Our Work.** We propose Centaur, the first _neurosymbolic_ technique to test DL APIs using dynamically-learned input constraints. Centaur takes as input (1) a DL API, (2) a set of valid inputs for that API and (3) a budget on the number of inputs to generate, and reports likely bugs as output. The approach works in three steps. First, Centaur uses a grammar characterizing DL library API constraints related to input parameters. A _rule_ is a candidate of a constraint for a combination of API parameters, e.g., the last dimensions of two tensor parameters should match. Second, Centaur learns input _constraints_ for an API by mining valid inputs, identifying which of the candidate rules obtained in the previous phase hold. Third, Centaur uses an SMT solver (e.g., Z3 (De Moura and Bjørner, 2008)) to generate models for abstract API inputs and a sampling strategy to generate concrete values from the abstract inputs.

Centaur needs to overcome several key challenges to be effective. First, the space of candidate rules is prohibitively large, which makes simple enumeration and validation of rules impractical. Second, it is difficult to obtain a sizeable number of inputs for each API (e.g., PyTorch has several hundreds of APIs) for learning input constraints. Ideally we need multiple and diverse valid inputs to obtain high quality constraints. Third, the constraints learned from a sample of inputs may not be generalizable to the entire API, and include spurious or incorrect rules. Fourth, typically SMT solvers only output one concrete solution for a given set of constraints, which limits the diversity of inputs and is also time-consuming if we want to generate multiple inputs.

Centaur addresses these challenges as follows. First, we design a novel grammar that represents first-order logic formulae and tensor-related properties (such as shape and data type). Then, we use a Large Language Model (LLM) to take this grammar specification and API documentation as inputs and generate candidate rules. Our intuition is that LLMs embody DL API-specific domain knowledge and can generate more relevant properties compared with a simple enumerator like grammarinator (Hodován et al., 2018). Further, by using a grammar, we can constrain the LLM outputs to syntactically valid rules. Second, we use LLMs to generate a small set of valid inputs for each API for constraint learning, and use custom mutators to diversify the inputs. Third, we develop a refinement strategy to systematically eliminate spurious or redundant rules. Finally, we show how we can use SMT solvers to generate abstract inputs that satisfy the learned constraints. The abstract inputs represent valid input sub-spaces that can be efficiently sampled from. We also develop optimizations to diversify the solver-generated abstract inputs.

**Results.** We conduct three experiments to evaluate Centaur. First, we evaluate the constraints that Centaur generates quantitatively and qualitatively. We find that Centaur generates more accurate and more precise constraints than prior approaches. Second, we show that Centaur outperforms ACETest (Shi et al., 2023b), Pathfinder (Kim et al., 2025), and TitanFuzz (Deng et al., 2023) on both branch coverage and validity ratio (i.e., ratio of generated inputs that satisfy API-specific validity constraints) – two established metrics adopted in the literature to compare DL API-level fuzzers. For example, Centaur achieves a validity ratio of 98.2% for Pytorch and of 99.24% for TensorFlow; these numbers are at least 28.2 and at most 77.7 percentage points higher than the validity ratio of the other comparison baselines. Third, Centaur finds 26 bugs in Pytorch and TensorFlow. Of these, 18 bugs have been confirmed by developers, and one has been fixed at the time of writing this paper.

**Contributions.** We make the following contributions:

- $\star$

**Idea.** We propose Centaur, the first neurosymbolic API-level fuzzer for DL libraries that combines grammar-driven LLM-assisted constraint learning (the neural part) with SMT-based test input generation (the symbolic part);

- $\star$

**Evaluation.** We comprehensively evaluate Centaur using standard metrics from the literature and compare Centaur against SoTA techniques (e.g., ACETest, Pathfinder, and TitanFuzz). Results indicate the superiority of Centaur and its ability to reveal deep bugs in DL libraries;

- $\star$

**Bugs.** Using Centaur, we found 26 previously unknown bugs in Pytorch and TensorFlow, 18 of which have been confirmed by developers;

- $\star$

**Tool.** Centaur is publicly-available at `https://github.com/ncsu-swat/centaur`.

Figure 2. Native code for `torch.add` API.

**Rule 15.** (Check that the tensors either have the same shape, or are broadcastable) $\{\texttt{v\_1}:\texttt{tensor},\texttt{v\_2}:\texttt{tensor}\}\models\texttt{if}\ \texttt{ndim}(\texttt{v\_1})=\texttt{ndim}(\texttt{v\_2})\ \texttt{then}$ $\forall\ \texttt{i}\in[0,\texttt{ndim}(\texttt{v\_1}){-}1]:\raisebox{1.37775pt}{\includegraphics[height=6.54442pt]{images/number1.png}}~\texttt{shape}(\texttt{v\_1},\texttt{i})=\texttt{shape}(\texttt{v\_2},\texttt{i})$ $\lor\ \raisebox{1.37775pt}{\includegraphics[height=6.54442pt]{images/number2.png}}~\texttt{shape}(\texttt{v\_1},\texttt{i})=1\lor\raisebox{1.37775pt}{\includegraphics[height=6.54442pt]{images/number2.png}}~\texttt{shape}(\texttt{v\_2},\texttt{i})=1$  `else if` $\texttt{ndim}(\texttt{v\_1})>\texttt{ndim}(\texttt{v\_2})\ \texttt{then}\ \forall\ \texttt{i}\in[0,\texttt{ndim}(\texttt{v\_2}){-}1]:$    $\texttt{shape}(\texttt{v\_1},\texttt{ndim}(\texttt{v\_1}){-}\texttt{ndim}(\texttt{v\_2}){+}\texttt{i})=\texttt{shape}(\texttt{v\_2},\texttt{i})$    $\lor\ \texttt{shape}(\texttt{v\_1},\texttt{ndim}(\texttt{v\_1}){-}\texttt{ndim}(\texttt{v\_2}){+}\texttt{i})=1\lor\texttt{shape}(\texttt{v\_2},\texttt{i})=1$  `else$\,\forall\ \texttt{i}\in[0,\texttt{ndim}(\texttt{v\_1}){-}1]:$`   $\texttt{shape}(\texttt{v\_2},\texttt{ndim}(\texttt{v\_2}){-}\texttt{ndim}(\texttt{v\_1}){+}\texttt{i})=\texttt{shape}(\texttt{v\_1},\texttt{i})$    $\lor\ \texttt{shape}(\texttt{v\_2},\texttt{ndim}(\texttt{v\_2}){-}\texttt{ndim}(\texttt{v\_1}){+}\texttt{i})=1\lor\texttt{shape}(\texttt{v\_1},\texttt{i})=1$ **Rule 4.** (Input and other tensors should have compatible sizes to avoid broadcasting errors ..) $\{\texttt{v\_1}:\texttt{tensor},\texttt{v\_2}:\texttt{tensor}\}\models\texttt{if}\ \texttt{ndim}(\texttt{v\_1})<\texttt{ndim}(\texttt{v\_2})\ \texttt{then}$ $\forall\ \texttt{i}\in[0,\texttt{ndim}(\texttt{v\_1}){-}1]:$ $\big(\texttt{shape}(\texttt{v\_1},\texttt{i})=\texttt{shape}(\texttt{v\_2},\texttt{i}+(\texttt{ndim}(\texttt{v\_2})-\texttt{ndim}(\texttt{v\_1})))$ $\lor\ \texttt{shape}(\texttt{v\_1},\texttt{i})=1\lor\texttt{shape}(\texttt{v\_2},\texttt{i}+(\texttt{ndim}(\texttt{v\_2})-\texttt{ndim}(\texttt{v\_1})))=1\big)$ ..

Figure 3. Formal rules Centaur learned for broadcasting semantics.

## 2. Motivating Example

We present a motivating example of how Centaur can be used to generate valid inputs for PyTorch’s `torch.add` API. Figure 1(a) presents the documentation for PyTorch’s `torch.add` API. The API takes two tensors as input–`input` and `other`–and adds them. The `other` tensor can be multiplied by `alpha`, if that parameter is provided. The resulting tensor can be optionally returned as `out` variable. The two input tensors should satisfy the _broadcasting_ semantics (PyTorch Developers, 2024a), which is described by the documentation that Figure 1(b) shows. Intuitively, we say that two tensors are broadcastable if, starting from the trailing dimension, one of the three conditions is met for all dimensions (see ❶, ❷, and ❸). For example, tensors with shape $\mathtt{(5,3,4,1)}$ and $\mathtt{(3,1,1)}$ are broadcastable as explained in comments. Inputs that do not satisfy this property lead to a runtime error, and notably, this semantics applies to _many_ APIs (e.g., `torch.mul`, `torch.sub`, and `torch.div`). For example, if $\mathtt{torch.randn(3,4)}$ and $\mathtt{torch.randn(2,4)}$ are passed to $\mathtt{torch.mul}$, it raises an error “size of tensor $\mathtt{a}$ (3) must match the size of tensor $\mathtt{b}$ (2) at non-singleton dimension 0”.

Testing this API is challenging for two reasons. First, the description of properties can be _scattered_ throughout the documentation. Note that the API documentation briefly mentions broadcasting semantics; the definition of the actual property appears in a separate documentation. More often, the property may not be explicitly described in any documentation, i.e., properties can be _implicit_. For example, `torch.nn.ConvTranspose2d` has an implicit constraint that `output_padding` should be less than `stride`, which is not described in documentation. Second, properties are described in natural/informal language and often include multiple parameters of an API.

In prior work, Xie et al. (Xie et al., 2022) extracted constraints from documentation of DL APIs. However, they extracted constraints only from parameter descriptions in API documentation; their approach cannot extract properties that are scattered in the documentation or are implicit Also, their constraint extraction is based on syntactic patterns and each constraint only involves a _single_ parameter at a time. For example, the following shows their constraints for `torch.add` API:

| **input**: _tensor_t_=`torch.tensor` | **other**: _tensor_t_=`torch.tensor` |
| ------------------------------------ | ------------------------------------ |
| **alpha**: _dtype_=int, _ndim_=0     | **out**: _tensor_t_=`torch.tensor`   |

Each italicized keyword corresponds to a constraint: _tensor_t_ constrains a tensor type, and _dtype_ and _ndim_ constrain the data type and number of dimensions of tensor. In total, they have five constraints for the API. As the example shows, they only capture simple tensor type constraints that are explicit in parameter descriptions. Also, their constraints are often imprecise (e.g., wrong _ndim_ constraint for the number-typed **alpha** parameter) as based on syntactic patterns, and cannot express relational properties over multiple parameters, like broadcasting semantics.

To address the challenges of using only documentation, recent work proposed source code-based constraint extraction (Shi et al., 2023a; Kim et al., 2025). However, their constraints are not as _precise_. ACETest (Shi et al., 2023a) identifies input validation path by traversing backward from error-handling function calls. For each identified path, ACETest incrementally builds constraints based on pre-defined rules. However, as Figure 2 shows, error handling code can often be reached after a long sequence of function calls. Also, in this example, the `build` function has multiple function calls internally, and both the `compute_shape` and `infer_size_impl` functions have a loop. This leads to a potential path explosion, and ACETest fails at identifying any constraints for `torch.abs` API. Pathfinder (Kim et al., 2025) uses lightweight concolic testing; it inductively refines path conditions by input executions. However, for the same explosion reason, Pathfinder fails to construct precise path conditions for broadcasting semantics.

Centaur addresses these challenges by leveraging the knowledge of LLMs. Due to the popularity of DL libraries, LLM has sufficient knowledge of valid API usages. We leverage it to generate formal constraints which include those from scattered documentations and implicit properties (§ 3.1). Also, Centaur defines a novel grammar (§ 3.1.1) that can express relational properties over an arbitrary number of parameters. Using this novel combination, Centaur effectively generates a rule for broadcasting semantics as shown in Rule 15 of Figure 3. As the example shows, the rule precisely captures all three conditions. It not only checks for the cases where two tensors have the same number of dimensions (❶ and ❷), but also check for the cases where one tensor has more number of dimensions (❸). Further, Centaur eliminates redundant LLM-generated rules to improve precision. Rule 4 in Figure 3 shows another generated rule that is essentially the same as Rule 15, but in a different representation. Centaur dynamically checks redundancy based on validity ratio and filters out such rules (M M Abid Naziri, Shinhae Kim, Feiran Qin, Marcelo d’Amorim, and Saikat Dutta(2025a), Alex).

Figure 4. Centaur’s workflow.

$\mathcal{R}::=\{\overline{v:\tau}\}\models e \tau::=\texttt{int}\mid\texttt{float}\mid\texttt{bool}\mid\texttt{dtype}\mid\texttt{str}$

$\mid\texttt{tensor}\mid\texttt{list}(\tau)\mid\texttt{tuple}(\tau)\mid\tau\uplus\tau$

$e$ ::= $l\mid v_{\texttt{prim}}\mid f(v_{\texttt{tensor}}[,e])\mid v_{\texttt{tuple}}[\texttt{[}e\texttt{]}\mid\texttt{.len}]\mid e_{\texttt{b}}\mid(e)\mid e\mathbin{\circleddash}e$

$\mid\texttt{if}\ e\ \texttt{then}\ e\ [\texttt{else}\ e]$

$e_{\texttt{b}}$ ::= $\texttt{true}\mid\texttt{false}\mid e\mathbin{\circledcirc}e\mid e\wedge e\mid e\vee e\mid\forall v\in\texttt{[}e,e\texttt{]}:e(v)$

$\mid\exists v\in\texttt{[}e,e\texttt{]}:e(v)$

$f\in\{\texttt{ndim},\texttt{shape},\texttt{dtype\_},\texttt{min},\texttt{max}\},$

$\mathbin{\circleddash}\in\{+,-,\times,/\}, \mathbin{\circledcirc}\in\{=,\neq,>,<,\geq,\leq\},$

$l\in\mathbb{R}\cup\texttt{Bool}\cup\texttt{String}, v\in\text{Var}=\{\texttt{i},\texttt{v}_{1},\texttt{v}_{2},\ldots\}$

($v_{\texttt{prim}}:$ primitive,   $v_{\texttt{tuple}}$: tuple/list,   $v_{\texttt{tensor}}$: tensor variables)

(a) Grammar of API constraints

$$
\frac{\Gamma(v)\in\{\texttt{int},\texttt{float},\texttt{bool},\texttt{str},\texttt{dtype}\}}{\Gamma\vdash v:\Gamma(v)}{\quad\small\text{[T-PrimAccess]}}
$$

$$
\frac{\Gamma(v)=\tau_{1}\uplus\tau_{2},\quad\tau_{1},\tau_{2}\in\{\texttt{int},\texttt{float},\texttt{bool},\texttt{str},\texttt{dtype}\}}{\Gamma\vdash v:\tau_{1}\uplus\tau_{2}}{\quad\small\text{[T-UnionAccess]}}
$$

$$
\frac{\Gamma(v)=\texttt{tuple}(\tau)\text{ or }\texttt{list}(\tau),\quad\Gamma(e)=\texttt{int}}{\Gamma\vdash v[[e]]:\tau}{\quad\small\text{[T-TupleAccess]}}
$$

$$
\frac{\Gamma(v)=\texttt{tuple}(\tau)\text{ or }\texttt{list}(\tau)}{\Gamma\vdash v.\texttt{len}:\texttt{int}}{\quad\small\text{[T-TupleLen]}}
$$

$$
\frac{\Gamma(v)=\texttt{tensor},\quad f\in\{\texttt{ndim},\texttt{dtype\_},\texttt{min},\texttt{max}\}}{\Gamma\vdash f(v):\texttt{int}}{\quad\small\text{[T-FuncCall-0]}}
$$

$$
\frac{\Gamma(v)=\texttt{tensor},\quad\Gamma(e)=\texttt{int},\quad f=\texttt{shape}}{\Gamma\vdash f(v,e):\texttt{int}}{\quad\small\text{[T-FuncCall-1]}}
$$

(b) Typing rules for expressions and constraints

Figure 5. Grammar and typing rules of Centaur.

**Algorithm 1** Grammar-based Rule Generation

0:   $a$: API, $\mathcal{G}$: grammar, $\mathcal{R}_{\small\texttt{ex}}$: example rules,

0:   $\mathcal{M}$: mutators to augment inputs, $T$: max num. of trials

0:   $\mathcal{R}_{a}$: ruleset for API $a$

1:  **procedure** GenerateRules

2:    $\mathcal{R}_{a}\leftarrow\emptyset$, $c\leftarrow 0$, $F\leftarrow\epsilon$ {ruleset, failure count, feedback}

3:    $\mathcal{E}_{a}\leftarrow\textsc{CollectErrors}(a,\mathcal{M})$

4:    **while** $c<T$ **and not** timed out **do**

5:     $r\leftarrow$ LLM(`PROMPT_RULE_GEN`, $\mathcal{G},F,{\small\texttt{DOC}}(a),\mathcal{E}_{a},\mathcal{R}_{\small\texttt{ex}}$)

6:     $\textit{error}\leftarrow\textsc{Check}(r)$

7:     **if** $\textit{error}\neq\emptyset$ **then**

8:      $F\leftarrow$ _error_; $c\leftarrow c+1$

9:     **else**

10:      $\mathcal{R}_{a}\leftarrow\mathcal{R}_{a}\cup\{r\}$

11:    **return** $\mathcal{R}_{a}$

0:   $a$: API, $\mathcal{M}$: mutators to augment inputs

0:   $\mathcal{E}$: error messages for API $a$

1:  **procedure** CollectErrors

2:    $\mathcal{E}\leftarrow\emptyset$

3:    $V_{a}^{\text{valid}}\leftarrow\textsc{LLM}({\small\texttt{PROMPT\_INPUT\_GEN}},a,{\small\texttt{DOC}}(a))$

4:    $V_{a}^{\text{mut}}\leftarrow\textsc{Mutate}(V_{a}^{\text{valid}},\mathcal{M},a)$

5:    $V_{a}^{\text{rand}}\leftarrow\textsc{Random\_Invalid}(a)$

6:    **for** $v\in V_{a}^{\text{mut}}\cup V_{a}^{\text{rand}}$ **do**

7:     $\textit{outputs},\textit{error}\leftarrow\textsc{Run}(a,v)$

8:     **if** $\textit{error}\neq\emptyset$ **then**

9:      $\mathcal{E}\leftarrow\mathcal{E}\cup\{\textit{error}\}$

10:    **return** $\mathcal{E}$

Using refined rules, Centaur automatically converts the grammar-based definitions to Python code that encodes the rules as SMT formulae. Centaur uses the Python code to dynamically identify constraints (pairs of a rule and a subset of API parameters that the rule applies to) from the rules. Centaur tests whether the generated rules are satisfied by a set of automatically generated valid inputs. If so, Centaur saves the pair as a constraint (§ 3.2). Next, Centaur uses the learned constraints to generate diverse valid inputs by solving the SMT formulae (§ 3.3.1). With this approach, Centaur can generate valid inputs efficiently (8.9 milliseconds on average per input), and achieves near 100% validity ratio with no runtime errors.

## 3. Centaur

Centaur is a neuro-symbolic API-level fuzzer for DL libraries that takes an API as input and returns a set of potential bug-revealing inputs for that API. Centaur uses 1) LLMs for grammar-based constraint learning (the neural part) and 2) SMT solvers for valid test input generation by solving learned constraints per API (the symbolic part).

Figure 4 shows the workflow of Centaur. The technique has three stages: Rule Generation (§ 3.1), Constraint Learning (§ 3.2), and Fuzzing (§ 3.3). In the Rule Generation phase, Centaur uses an LLM to generate a set of candidate rules for a given API based on a novel grammar representing first-order logic formulae over API input parameters. In the Constraint Learning phase, Centaur learns likely constraints by testing the candidate rules on a set of valid API inputs. Each rule represents a first-order logic formula, whereas a constraint is an instantiation of the formula with (a subset of) API parameters. In the Fuzzing phase, Centaur executes the API on inputs obtained by solving the learned constraints using an SMT solver. Centaur monitors the executions for likely bugs (such as crashes or inconsistent outputs) and reports them to the user.

### 3.1. Rule Generation

In the rule generation phase, Centaur uses the domain knowledge of LLMs for valid DL library API usages. More precisely, Centaur prompts an LLM with a novel grammar to generate candidate rules for a given API. The grammar represents first-order logic formulae that capture constraints over API input parameters. Sections 3.1.1 and 3.1.2 describe, respectively, the grammar and the rule-generation algorithm.

#### 3.1.1. Grammar for API Input Constraints

To constrain the responses of the LLM and extract information more precisely, Centaur provides a grammar of API constraints to the LLM. Figure 5(a) shows the grammar that Centaur uses. The grammar can express first-order logic formulae over multiple input parameters. It is designed to capture relational rules of diverse kinds. A rule $\mathcal{R}$ consists of a set of variable bindings $\{\overline{v:\tau}\}$ and an expression $e$ over those variables. The variable bindings specify to which parameter types the rule applies. For example, the following rule specifies that the second parameter of the API ($v_{2}$), of integer type, should be a valid dimension of the first parameter ($v_{1}$), of tensor type: $\{v_{1}\!:\!{\small\texttt{tensor}},\,v_{2}\!:\!{\small\texttt{int}}\}\models(-1\times{\small\texttt{ndim}}(v_{1})\leq v_{2})\wedge(v_{2}\leq{\small\texttt{ndim}}(v_{1})-1)$ Note that DL libraries like PyTorch allows negative indexing (PyTorch Team, 2024). The grammar supports primitive types, compound types, and union of types ($\tau\uplus\tau$). The union type is necessary to specify constraints for API inputs that admit multiple data types, e.g., `torch.clamp` allows both “number or tensor” types for its parameters (PyTorch Developers, 2024b). The grammar can express properties for tuple and list types, including indexed access and length. For simplicity, $v_{\small\texttt{tuple}}$ denotes variables of such types. To support tensor-related properties, the grammar uses five functions: `ndim` denoting number of dimensions in tensor, `shape` denoting the shape of the tensor (e.g., $\mathtt{(3,1,1)}$), `dtype_` denoting the library-specific data type (e.g., `float32` in Pytorch), `min`, and `max`. Finally, the grammar supports first-order logical operators (e.g., quantifiers), arithmetic operators, and conditionals.

#### 3.1.2. Algorithm

Algorithm 1 shows how Centaur prompts an LLM to generate candidate rules for a given API. The algorithm takes as input an API $a$, a grammar $\mathcal{G}$ (§ 3.1.1), example rules in the grammar $\mathcal{R}_{\text{ex}}$, a set of mutators $\mathcal{M}$, and the number of trials $T$ for rule generation. It returns candidate rules for the given API as output.

The utility function CollectErrors finds a set of _runtime_ errors that can be observed by running the API on invalid inputs. The invalid inputs are generated by 1) querying LLM for valid inputs ($V_{a}^{\text{valid}}$) (Line 3) and then applying nine kinds of mutations ($V_{a}^{\text{mut}}$). For example, we convert to empty tensors or some of the values to zero or other int/float values (Line 4), and 2) generating random values ($V_{a}^{\text{rand}}$) (Line 5). The random generation was conducted with 30 seconds per API. In total, we curate a database of 2,642 and 2,822 error messages for 759 PyTorch APIs and 718 TensorFlow APIs, respectively. In addition, we use few-shot learning (Brown et al., 2020) to improve performance of the LLM (Ma et al., 2025); we manually define example rules that span every parameter type and property at least once, and provide to the LLM as few-shot examples.

**Algorithm 2** Constraint Learning of Centaur

0:   $\mathcal{R}_{a}$: rules for API $a$,  $V_{a}^{\text{valid}}$: valid inputs for $a$,

0:   $T$: num. of trials

0:   $\mathcal{I}_{a}$: constraints for $a$

1:  **procedure** LearnConstraints

2:    $\mathcal{I}_{a}\leftarrow\emptyset$

3:    **for** $r\in\mathcal{R}(a)$ **do**

4:     **if** $\textsc{TypeCheck}(r)=\bot$ **then**

5:      **continue**

6:     $k\leftarrow|\textsc{Vars}(r)|$

7:     **for** $P\in\{(p_{1},\ldots,p_{k})|p_{i}\in\textsc{Params}(a)\}$ **do**

8:      **if** $\textsc{IsConstraint }((r,P),V_{a}^{\text{valid}})$ **then**

9:        $\mathcal{I}_{a}\leftarrow\mathcal{I}_{a}\cup\{(r,P)\}$ {See Def. 3.1}

10:    $\mathcal{I}_{a}^{\text{final}}\leftarrow\emptyset$, $v_{\text{orig}}\leftarrow 0$, $I_{a}^{r}\leftarrow\emptyset$

11:    **for** $t=1$ **to** $T$ **do**

12:     $x\leftarrow$ Concretize(a, Z3GetModel($\mathcal{I}_{a}$))

13:     **if** IsValid($a,x$) **then**

14:      $v_{\text{orig}}\leftarrow v_{\text{orig}}+1$

15:    **for** $(r,P)\in\mathcal{I}_{a}$ **do**

16:     $\mathcal{I}_{a}^{\text{test}}\leftarrow\mathcal{I}_{a}\setminus\{(r,P)\}\setminus I_{a}^{r}$

17:     $v_{\text{test}}\leftarrow 0$

18:     **for** $t=1$ **to** $T$ **do**

19:      $x\leftarrow$ Concretize(a, Z3GetModel($\mathcal{I}_{a}^{\text{test}}$))

20:      **if** IsValid($a,x$) **then**

21:        $v_{\text{test}}\leftarrow v_{\text{test}}+1$

22:     **if** $v_{\text{test}}<v_{\text{orig}}$ **then**

23:      $\mathcal{I}_{a}^{\text{final}}\leftarrow\mathcal{I}_{a}^{\text{final}}\cup\{(r,P)\}$

24:     **else**

25:      $I_{a}^{r}\leftarrow I_{a}^{r}\cup\{(r,P)\}$

26:    **return** $\mathcal{I}_{a}^{\text{final}}$

The function GenerateRules is responsible for generating rules for the input API $a$. It does so by iteratively querying an LLM with adjusted prompts until it reaches the maximum number of failures or it times out. We use 100 as the failure bound and a one-minute timeout in our evaluation. Centaur provides the grammar, API documentation, error messages, and example rules to the LLM. Centaur includes all available error messages of the API in a database, which contains an average of 2.54 error messages per API. For each iteration, Centaur adjusts the LLM prompt with one of five types of feedback (Line 6,8): 1) format error (e.g., no rule description), 2) redundant variable bindings, 3) duplicated rule, 4) parsing error, or 5) success. If successful, the rule is added to the set of candidate rules (Line 10). When given a one-minute time budget, the average number of iterations is 18.4. Notably, Centaur improves efficiency by asking the LLM to return multiple rules in a single iteration. This enables the generation of 93.37 rules on average (max: 213) per API within a minute.

**Syntactic Validation.**  Our grammar uses a parser implemented in Lark (Elias, 20). So, Centaur precisely validates the _syntactic_ correctness of LLM-generated rules. Also, Centaur checks for type errors where operators and expected variable types do not match. For example, a rule can define tensor-specific operation on primitive type variables. Figure 5(b) shows the typing rules that Centaur uses to discard the rules with type errors. We implement the type checking as an extension of the Lark Transformer (Elias, 20).

### 3.2. Constraint Learning

Even if a rule is grammatically correct with no type error, it should be checked 1) if the rule is an actual constraint; LLM can generate _semantically_-incorrect rules, and 2) which API parameters the rule applies to. We call a rule applied to specific API parameter(s), a _constraint_. Algorithm 2 shows how Centaur learns constraints $\mathcal{I}_{a}$ for the input API $a$ (LearnConstraints). If all valid values of some parameter(s) satisfy a rule, it is likely to be a constraint (Ernst et al., 2007). So, we implement a translator which automatically converts the grammar-based rule definition to Python code. The code encodes constraints as Z3 formulae (De Moura and Bjørner, 2008) and checks satisfiability. Then, Centaur checks the number of parameters ($k$) in the rule definition. For each ordered subset of $k$ parameters, Centaur runs the satisfiability check by supplying valid values for the parameters. If the rule is satisfied with all the values, Centaur adds it as a constraint.

###### Definition 3.1 (Constraint).

Let $a$ be an API with parameter set $\textsc{params}(a)$, and let $r$ be a rule with $k$ variables. We say that $(r,P)$ is an _constraint_ for $a$, where $P=(p_{1},\ldots,p_{k})$ is an ordered list of parameters in $\textsc{params}(a)$, if the rule $r$ holds for all valid inputs of $a$, when the variables in $r$ are assigned to the corresponding values of $p_{1},\ldots,p_{k}$: $\forall v\in V_{a}^{\text{valid}}~.~r(v[p_{1}],\ldots,v[p_{k}])$.

In the set of learned constraints, there can be redundant ones. For example, a constraint can imply another, and LLM can generate semantically-equivalent rules in different representations. Redundant constraints can over-constrain the input space and potentially limit the effectiveness of fuzzer. However, exhaustively checking all redundant rules can be prohibitively expensive (for instance, by checking for implication among all pairs of constraints). So, we implement a heuristic to iteratively eliminate redundant constraints.

Centaur iteratively refines the set $\mathcal{I}_{a}^{\text{final}}$. Centaur first generates inputs and computes the validity ratio ($v_{\text{orig}}$) (Line 10–14). As we explain in Sec. 3.3, the translated Python code not only enables satisfiability checks but also the generation of satisfiable values. Then, Centaur removes each constraint, one at a time, while keeping all the others ($\mathcal{I}_{a}^{\text{test}}$), and checks the validity ratio without the constraint ($v_{\text{test}}$) (Line 19). If the ratio decreases, it likely implies that the constraint is an essential one. So, Centaur keeps it in the final constraint set (Line 23), otherwise, discards it (Line 25). Finally, Centaur returns the refined set of constraints (Line 26). This heuristic-based refinement is fully automated and can be easily applied to any library and API.

**Algorithm 3** Abstract Input Generation

0:   $\mathcal{I}_{a}$: constraints for API $a$,  $N$: num. of abstract inputs,

0:   $p$: sampling ratio

0:   $\mathcal{C}_{a}$: corpus of abstract inputs for API $a$

1:  **procedure** GenerateAbstractInputs:

2:    $\mathcal{V}\leftarrow\emptyset$, $\mathcal{C}_{a}\leftarrow\emptyset$

3:    **while** not Timeout **do**

4:     $Z\leftarrow{\small\texttt{GLOBAL\_CONSTRAINTS}}$

5:     **for all** $(r,P)\in\mathcal{I}_{a}$ **do**

6:      add $r(P)$ to $Z$

7:     $S\leftarrow\textsc{Sample}(\textsc{Variables}(Z),p)$

8:     **for all** $v_{i}:\tau_{i}\in S$ **do**

9:      **if** $\mathcal{V}[v_{i}]\neq\emptyset$ **then**

10:        $val\leftarrow\textsc{Sample}(\mathcal{V}[v_{i}],1)$

11:        $Z\leftarrow Z\cup\Big\{\{v_{i}:\tau_{i}\}\models v_{i}\neq val\Big\}$

12:      $[l,u]\leftarrow\textsc{Sample}(\textsc{Buckets}(\tau_{i}),1)$

13:      $Z\leftarrow Z\cup\Big\{\{v_{i}:\tau_{i}\}\models l\leq v_{i}\leq u\Big\}$

14:     **if** Z3Solver($Z$) $=$ `SAT` **then**

15:      $\mu\leftarrow\textsc{Z3GetModel}(Z)$

16:      $x\leftarrow\textsc{Concretize}(a,\mu)$

17:      **if** IsValid($a$, $x$) **then**

18:        **for all** $v\in\textsc{Variables}(\mu)$ **do**

19:       $\mathcal{V}[v]\leftarrow\mathcal{V}[v]\cup\{\mu[v]\}$

20:        $\mathcal{C}(a)\leftarrow\mathcal{C}(a)\cup\{\mu\}$

21:    **return** $\mathcal{C}(a)$

### 3.3. Fuzzing

After Centaur learns constraints, the fuzzing phase begins. For efficiency, instead of concrete inputs directly, Centaur generates _abstract inputs_ using Z3 and saves them in a corpus. In each fuzzing iteration, Centaur randomly selects an abstract input, generates a concrete input, and executes the target API with the concrete input.

#### 3.3.1. Abstract Input Generation

Intuitively, an _abstract input_ defines an input sub-space that satisfies all the constraints, from which multiple concrete inputs can be generated. For example, if an API has a single constraint $\{v_{1}:{\small\texttt{tensor}}\}\models{\small\texttt{ndim}}(v_{1})=1$, the abstract input can generate any one-dimensional tensor. Algorithm 3 shows how Centaur generates a corpus of abstract inputs: $\mathcal{C}(a)$ for the input API $a$ (GenerateModels). User can set a timeout and sampling ratio $p$. For our experiments, we use an 1-hour timeout and sampling ratio of 0.3.

Centaur first creates a constraint set ($Z$) and adds initial global constraints, which are universal across all APIs. Examples include the maximum numbers of dimensions and their sizes (to suppress unrealistic tensors) and maximum size of tensors in bytes (to avoid memory issue). Also, we constrain the data types and string values to be chosen from predefined sets. Then, Centaur checks each constraint and adds the corresponding logical constraints. This process can be easily done due to how our Python code is designed: it reuses the logical constraints used during constraint learning phase. Centaur first obtains an abstract input $\mu$ that satisfies the accumulated constraints by SMT solving. Since an abstract input is an abstraction, it has a chance to be invalid when concretized; the concretization involves randomness (§ 3.3.2) or the constraints may be incomplete. So, Centaur generates a concrete input, and if the input is valid, adds $\mu$ to the corpus. This process is repeated until the counter $n$ reaches the target number or the process reaches timeout. The abstract inputs are serialized into JSON format to be stored in and efficiently loaded from the corpus during fuzzing.

###### Definition 3.2 (Abstract Input).

Let $a$ be an API with constraint set $\mathcal{I}_{a}=\{(r_{i},P_{i})\}_{i=1}^{n}$, where each $r_{i}(P_{i})$ denotes the Z3 formula obtained by applying rule $r_{i}$ to an ordered parameter subset $P_{i}\subseteq\textsc{params}(a)$. A model $\mu$ is a total assignment to the symbolic variables referenced in the formulas $\{r_{i}(P_{i})\}$, such that: $\forall(r_{i},P_{i})\in\mathcal{I}_{a}~.~r_{i}(P_{i})(\mu).$

Figure 6. Example abstract input.

**Optimizations.** By default, Z3 returns the same solution (i.e., abstract input for Centaur) given the same constraints. To improve the input diversity, we develop two tactics. **(1) Blocking:** Centaur adds _blocking_ constraints to prevent the same value in the subsequent abstract inputs. For every abstract input generated, Centaur records the value of every Z3 variable ($\mathcal{V}$). It samples a subset of the values (using a sampling ratio $p$), and adds constraints that block the corresponding variables from being assigned the same values in future iterations (Algorithm 3, Line 11). **(2) Bucketing:** Even with the blocking mechanism, Z3 often returns values closer to the limits specified in the constraint, which limits diversity of inputs (such as tensors). So, to further improve input diversity, we implement a bucketing technique in Centaur. For each data type (integers, floating point, tensors, and booleans), we partition the input space into buckets $[b_{1},b_{2},\ldots,b_{k}]$, and add additional constraints $\phi:b_{i}\leq v\leq b_{i+1}$ that limit the values of a variable $v$ of that type. This approach allows Centaur to uniformly explore the input space. Lines 12 and 13 in Algorithm 3 show how Centaur implements bucketing.

Figure 6 shows an example abstract input for an `input` tensor. A tensor is abstracted based on dimension, shape, data type, and range properties. For the dimension property, a bucket of size four is selected (simplified). As three values are blocked from previous abstract inputs (colored in orange), $x^{n}$ is chosen for the property.

Table 1. Number of APIs Centaur supports and number of APIs in common between Centaur and each baseline.

|            | Centaur | $\cap$ ACETest | $\cap$ Pathfinder | $\cap$ TitanFuzz |
| ---------- | ------- | -------------- | ----------------- | ---------------- |
| Pytorch    | 512     | 124            | 192               | 350              |
| TensorFlow | 522     | 145            | 157               | 333              |

#### 3.3.2. Concrete Input Generation

Once the corpus of abstract inputs are constructed, Centaur begins fuzzing. Centaur randomly selects an abstract input from the corpus and constructs a concrete input using the values assigned to symbolic variables in the abstract input. These variables represent structural and semantic properties of input parameters and constrain the generation of valid inputs. For instance, Centaur uses the four tensor properties to construct a tensor of the specified dimension, shape, and type, while uniformly sampling its contents from the value range.

This is a repetitive, and notably, the only online phase of Centaur: the rule generation, constraint learning, and abstract input generation are all offline phases which need to be done only once per API. This brings efficiency benefits compared to Pathfinder (Kim et al., 2025) that computes and solves the path conditions to generate every input. Also, the inputs generated by Centaur have a validity ratio of near 100%. Centaur’s separation of stages enables a systematic and balanced exploration of input space: abstract input generation expands the breadth, while concrete input generation explores depth. As a result, Centaur achieves similar or higher coverage compared to previous approaches in most cases.

Table 2. Comparison of constraints against ground truth (#E: num. of error messages, $V^{R}$: validity ratio of random generation, $I^{G}$ and $I^{S}$: constraints of ground truth and Centaur, $M^{G}$ and $M^{S}$: avg. model generation time of ground truth and Centaur).

| **PyTorch**            |        |                      |                                    |                             |                                       |                             |     | **TensorFlow**         |        |                      |                                    |                             |                                       |                             |     |
| ---------------------- | ------ | -------------------- | ---------------------------------- | --------------------------- | ------------------------------------- | --------------------------- | --- | ---------------------- | ------ | -------------------- | ---------------------------------- | --------------------------- | ------------------------------------- | --------------------------- | --- |
| **API**                | **#E** | $\boldsymbol{V^{R}}$ | $\boldsymbol{I^{G}}$**(Recall %)** | $\boldsymbol{M^{G}}$**(s)** | $\boldsymbol{I^{S}}$**(Precision %)** | $\boldsymbol{M^{S}}$**(s)** |     | **API**                | **#E** | $\boldsymbol{V^{R}}$ | $\boldsymbol{I^{G}}$**(Recall %)** | $\boldsymbol{M^{G}}$**(s)** | $\boldsymbol{I^{S}}$**(Precision %)** | $\boldsymbol{M^{S}}$**(s)** |     |
| _abs_                  | 5      | 11.3%                | 2/2 (100.0%)^_†_                   | 0.22                        | 3/3 (100.0%)^_†_                      | 0.08                        |     | _experimental.numpy.-_ | 2      | 0.0%                 | 1/1 (100.0%)^_†_                   | 0.03                        | 4/5 (80.0%)                           | 0.02                        |     |
| _argmax_               | 4      | 32.0%                | 3/3 (100.0%)^_†_                   | 0.05                        | 6/6 (100.0%)^_†_                      | 0.03                        |     | _eye_                  | 2      | 0.0%                 | 3/3 (100.0%)^_†_                   | 0.05                        | 8/8 (100.0%)^_†_                      | 0.61                        |     |
| _channel_shuffle_      | 4      | 2.0%                 | 3/3 (100.0%)^_†_                   | 0.08                        | 1/1 (100.0%)^_†_                      | 0.02                        |     | _image.ssim_           | 3      | 0.0%                 | 6/6 (100.0%)^_†_                   | 0.10                        | 9/10 (90.0%)                          | 0.22                        |     |
| _floor_                | 4      | 4.1%                 | 1/3 (33.3%)                        | 0.18                        | 1/1 (100.0%)^_†_                      | 0.02                        |     | _image.transpose_      | 4      | 46.0%                | 2/2 (100.0%)^_†_                   | 0.03                        | 4/4 (100.0%)^_†_                      | 0.04                        |     |
| _lcm_                  | 5      | 0.0%                 | 2/2 (100.0%)^_†_                   | 0.07                        | 9/9 (100.0%)^_†_                      | 0.04                        |     | _linalg.inv_           | 3      | 0.0%                 | 3/3 (100.0%)^_†_                   | 0.02                        | 13/13 (100.0%)^_†_                    | 0.02                        |     |
| _linalg.solve_ex_      | 6      | 0.0%                 | 5/6 (83.3%)                        | 0.64                        | 9/9 (100.0%)^_†_                      | 0.70                        |     | _math.invert_permut-_  | 2      | 0.0%                 | 3/3 (100.0%)^_†_                   | 0.18                        | 6/6 (100.0%)^_†_                      | 0.05                        |     |
| _narrow_               | 4      | 0.0%                 | 3/3 (100.0%)^_†_                   | 0.75                        | 11/11 (100.0%)^_†_                    | 0.05                        |     | _math.sigmoid_         | 2      | 48.0%                | 1/1 (100.0%)^_†_                   | 0.02                        | 4/4 (100.0%)^_†_                      | 0.03                        |     |
| _nn.ReLU_              | 3      | 66.0%                | 1/1 (100.0%)^_†_                   | 0.04                        | 1/1 (100.0%)^_†_                      | 0.04                        |     | _nn.crelu_             | 3      | 0.0%                 | 3/3 (100.0%)^_†_                   | 0.03                        | 8/10 (80.0%)                          | 0.02                        |     |
| _nn.Softplus_          | 2      | 23.0%                | 1/1 (100.0%)^_†_                   | 0.09                        | 4/4 (100.0%)^_†_                      | 0.02                        |     | _nn.isotonic_regres-_  | 2      | 2.0%                 | 1/1 (100.0%)^_†_                   | 0.05                        | 3/3 (100.0%)^_†_                      | 0.02                        |     |
| _nn.functional.alpha-_ | 3      | 0.0%                 | 2/2 (100.0%)^_†_                   | 0.03                        | 7/7 (100.0%)^_†_                      | 0.03                        |     | _signal.fft_           | 5      | 24.0%                | 2/2 (100.0%)^_†_                   | 0.02                        | 2/3 (66.7%)                           | 0.02                        |     |
| _nn.init.sparse__      | 5      | 2.0%                 | 2/2 (100.0%)^_†_                   | 0.04                        | 3/4 (75.0%)                           | 0.50                        |     | _linalg.matrix_rank_   | 2      | 13.0%                | 1/1 (100.0%)^_†_                   | 0.38                        | 1/1 (100.0%)^_†_                      | 0.38                        |     |
| _linalg.householder_   | 5      | 0.0%                 | 3/4 (75.0%)                        | 0.18                        | 12/12 (100.0%)^_†_                    | 0.09                        |     | _sparse.eye_           | 2      | 35.4%                | 2/2 (100.0%)^_†_                   | 0.01                        | 4/4 (100.0%)^_†_                      | 0.01                        |     |
| _nn.init.eye__         | 2      | 17.0%                | 1/1 (100.0%)^_†_                   | 0.01                        | 4/4 (100.0%)^_†_                      | 0.01                        |     | _make_tensor_proto_    | 3      | 6.0%                 | 2/2 (100.0%)^_†_                   | 2.02                        | 5/6 (83.3%)                           | 0.21                        |     |
| _view_as_real_         | 2      | 24.0%                | 1/1 (100.0%)^_†_                   | 0.01                        | 7/7 (100.0%)^_†_                      | 0.01                        |     | _unique_               | 2      | 10.0%                | 1/1 (100.0%)^_†_                   | 0.06                        | 5/6 (83.3%)                           | 0.01                        |     |
| _special.expit_        | 2      | 42.4%                | 1/1 (100.0%)^_†_                   | 0.15                        | 1/1 (100.0%)^_†_                      | 0.15                        |     | _unique_with_counts_   | 2      | 10.0%                | 1/1 (100.0%)^_†_                   | 0.16                        | 3/5 (60.0%)                           | 0.14                        |     |
| **Total**              | 56     | -                    | **31/35 (88.6%)**                  | 2.55                        | **79/80 (98.8%)**                     | 1.80                        |     | **Total**              | 39     | -                    | **32/32 (100.0%)**                 | 3.15                        | **79/88 (89.8%)**                     | 1.80                        |     |

^_∗_ Validity ratio is 97% at minimum for both ground truth and Centaur in all APIs.

(a) PyTorch validity ratios

(b) TensorFlow validity ratios

| **Tool**   | **Valid Inputs**   |                    | **Coverage**     |                  |
| ---------- | ------------------ | ------------------ | ---------------- | ---------------- |
| **Tool**   | PyTorch            | TensorFlow         | PyTorch          | TensorFlow       |
| TitanFuzz  | 123k               | 34k                | 10,012           | 4,427            |
| Centaur    | 48,320k            | 56,248k            | 10,080           | 4,562            |
| $\Delta$   | $\uparrow$ 48,197k | $\uparrow$ 56,214k | $\uparrow$ 68    | $\uparrow$ 135   |
| ACETest    | 2,092k             | 10,556k            | 9,969            | 4,414            |
| Centaur    | 34,822k            | 14,061k            | 10,129           | 4,404            |
| $\Delta$   | $\uparrow$ 32,730k | $\uparrow$ 3,505k  | $\uparrow$ 160   | $\downarrow$ 10  |
| Pathfinder | 5,658k             | 105k               | 3,090            | 1,905            |
| Centaur    | 65,479k            | 13,367k            | 10,183           | 4,420            |
| $\Delta$   | $\uparrow$ 59,820k | $\uparrow$ 13,262k | $\uparrow$ 7,093 | $\uparrow$ 2,515 |

(c) Numbers of valid inputs and coverage

Figure 7. Comparison of avg. validity ratios, total valid inputs, and avg. branch coverage (three minutes per API). For each pair of tools, we only consider the common APIs they both support.

## 4. Experimental Setup

**Implementation Details.** Our tool Centaur is implemented in Python 3.12. We use the Z3 SMT Solver (De Moura and Bjørner, 2008), particularly the Python package (z3-solver version 4.14.1) that allows us to construct the constraints and to generate inputs by solving the constraints. We use LLMs to generate the candidate rules, a list of valid inputs for each API to use for validating the constraints and to generate the signatures of the APIs. We use Google Gemini 2.0 Flash (Team et al., 2023) via the Google Cloud Platform (GCP) as the LLM in our experiments. For syntactic validation, of the generated rules, we use Lark version 1.2.2. We also use GPT-5, Claude Sonnet 4.5, Gemma 3 27B, and Qwen3-Coder-30B for further analysis (§ 6).

**Baselines.** For evaluation, we compare with two state-of-the-art constraint-based approaches: ACETest (Shi et al., 2023a) and Pathfinder (starlab-unist, 2025). They both use constraints, but unlike Centaur which is based on API parameters, their constraints are path conditions for a specific input. We also include a technique that is not constraint-based, but uses LLMs to generate inputs: TitanFuzz (Deng et al., 2023). We compare with these tools based on standard metrics such as coverage and validity ratio. Table 1 presents the number of APIs we can support along with the number of APIs common with each SoTA.

**Experimental Setup.** Our experiments target Pytorch and TensorFlow, the most popular DL libraries. We evaluated Centaur against three state-of-the-art baselines: ACETest (Shi et al., 2023a), TitanFuzz (Deng et al., 2023), and Pathfinder (Kim et al., 2025). While Centaur is compatible with the latest library versions (2.7.1 and 2.19.0), all coverage comparisons were performed on instrumented versions of Pytorch 2.2.0 and TensorFlow 2.16.1 to ensure a fair comparison, as porting the Pathfinder artifact is non-trivial. Table 1 reports the number of APIs we support and the overlap with each baseline. To ensure a fair and uniform evaluation, we use llvm-cov (LLVM Project, 2024) to measure branch coverage for all tools. For ACETest and TitanFuzz, we used monkey patching (Hunt and Hunt, 2019) to isolate the coverage of only the target APIs. For validity ratio computation, we only consider an input valid if it does not raise an exception within the framework, determined using scripts from each tool’s artifact.

For bug detection, we use oracles that are standard across the baselines (Wei et al., 2022; Deng et al., 2023; Deng et al., 2022). These are 1) crash oracle: detecting when an input raises a signal (e.g. segmentation fault, aborted) and 2) differential oracle: detecting inconsistencies between outputs by running on different devices (CPU and GPU). Centaur logs any oracle violation, and after manually reviewing the logs, we submit bug reports that are determined by the authors to be true positives. During the review process, we further classify the inconsistencies into three categories: (i) _NaN_ when only one platform generates a “Not a Number” value, (ii) _overflow_ when only one platform encounters an arithmetic overflow, and (iii) _inconsistent_ when there is numerical inconsistency in the outputs indicating potential bugs in implementation.

All experiments were conducted on an Ubuntu 22.04 server with dual AMD EPYC 9684X CPUs and 768GB of RAM. To ensure consistency, we run techniques in Docker containers. We allocate a 180-second time budget per API per tool. We use 30 and 0.3 for the number of trials and sampling ratio in Algorithms 2–3, respectively.

## 5. Evaluation

We pose the following research questions (**RQs**):

- **RQ1: How effective is the constraint learning of Centaur?**
- **RQ2: How does Centaur compare with the SoTA in terms of validity rate and coverage?**
- **RQ3: How effective is Centaur in detecting new bugs?**

The first question evaluates the quality of constraints Centaur learns based on manually written ground truth. The second question compares Centaur against SoTA fuzzing tools using the standard metrics in the field. The third question evaluates the ability of Centaur to reveal deep bugs in DL APIs.

### 5.1. RQ1: Effectiveness of Constraint Learning

To evaluate the quality of Centaur-learned constraints, we select 15 APIs from PyTorch and TensorFlow each, and manually extract ground truth constraints. We refer to the API documentation and error messages (#E) to understand the input constraints for a given API and build the ground truth. We randomly selected the APIs under the conditions that 1) at least 25% of random inputs are invalid (the average validity ratio is 13.9% across all APIs), and that 2) Centaur generates less than 15 constraints. The former is to ensure that we can compare interesting constraints and the latter is to balance manual effort. To validate the ground truth correctness, we write rules in our grammar and use the translator to generate Python code. This allows us to check if 1) all valid inputs pass the rules, and 2) the ground truth enables valid input generation. We confirm that all the constraints pass with valid inputs, and improve the low validity ratio to 97% at minimum. For the same sets of APIs, Centaur generates 80 and 88 constraints, respectively. We conduct manual analysis to evaluate the recall and precision of these constraints against the ground truth.

Table 2 shows how many of the ground truth constraints Centaur covers ($I^{G}$), and how many of Centaur-generated constraints are correct ($I^{S}$). Across PyTorch and TensorFlow, Centaur is accurate and precise: it has a recall of 100% for 27 APIs and a precision of 100% for 22 APIs ($\dagger$). Centaur covers 31 (88.6%) and 32 (100.0%) of the ground truth constraints. For the four missed constraints, we find that Centaur either removes the constraints as they do not affect validity ratio, or is unable to generate the rule due to the string literals not supported in the grammar. Overall, we find that 98.8% (Pytorch) and 89.8% (TensorFlow) of the generated constraints are correct, demonstrating that Centaur can generate high quality constraints for DL APIs. Further, we observe that Centaur’s model generation is efficient: they require only few seconds to generate models for each API (columns $M^{G}$ and $M^{S}$).

### 5.2. Comparison with SoTA DL Library Fuzzers

#### 5.2.1. Answering RQ2.1: How does Centaur compare with the SoTA in terms of validity ratio?

Figures 7(a) and 7(b) show avg. validity ratios for Centaur and the baselines considering all common supported APIs. The validity ratio is calculated as the ratio of valid inputs to the total number of inputs generated by each tool. The results show that Centaur achieves a significantly higher validity ratio compared to SoTA tools across both libraries. For example, Centaur achieves a validity ratio of 97.87% for Pytorch, while TitanFuzz only achieves 43.21%. The closest any approach gets to Centaur’s validity ratio is Pathfinder’s 64.16% for Pytorch and ACETest’s 57.85% for TensorFlow. It is no surprise that both techniques are constraint-based and they do much better than TitanFuzz. This result further demonstrates the quality of Centaur’s constraints compared to ACETest and Pathfinder.

In addition to the overall validity ratio, we also analyze the statistical significance of the differences between the validity ratio distributions of Centaur and each baseline. We use the same standard statistical tests as in the coverage comparison (§ 5.2.2). The p-values we obtain reject the null hypothesis that the distributions have no significant statistical difference. The p-values are 4.12e-153, 4.91e-37, and 2.24e-96 for TitanFuzz, ACETest, and Pathfinder on Pytorch, respectively. For TensorFlow, the p-values are 0, 2.02e-06, and 7.22e-07 for TitanFuzz, ACETest, and Pathfinder, respectively. We also calculate the Cohen’s d values to measure the effect size between the distributions. The effect sizes are very large for all comparisons in Pytorch, and large to medium in TensorFlow. Cohen’s d values of 3.90, 1.81, and 2.43 for Pytorch, and 5.11, 0.53, and 0.55 for TensorFlow, for TitanFuzz, ACETest, and Pathfinder, respectively.

The second and third columns in Figure 7(c) show the numbers of valid inputs generated across all APIs. Centaur generates significantly more valid inputs than the baselines for both libraries. For example, Centaur generates 65,479k and 56,248k inputs, whereas the baselines generate 5,658k and 34k inputs for PyTorch and TensorFlow, respectively. TitanFuzz makes an LLM request for every input generation, and the path conditions for ACETest and Pathfinder enable only one abstract input. In contrast, Centaur’s constraints are based on API parameters, which enable the generation of multiple abstract inputs. In summary, Centaur’s constraints are not only accurate—achieving high validity ratios—but also efficient in enabling input generation.

#### 5.2.2. Answering RQ2.2: How does Centaur compare with the SoTA in terms of coverage?

We collect branch coverage for each SoTA per API and compare corresponding distributions. Table 1 contains information on the number of APIs on which we ran this evaluation on Centaur and the number of APIs that intersect with each comparison baseline. The last two columns in Figure 7(c) present the average number of branches covered by each technique across all APIs using a time budget of 180 seconds. Comparing Centaur with Pathfinder, the differences between the distributions are statistically significant with p-values 0 and 6e-128 for Pytorch and TensorFlow respectively. The effect size is very large, with Cohen’s $d$ values of 17.05 and 4.76 for Pytorch and TensorFlow. Pathfinder only focuses on a limited component of the backend, which prevents it from covering branches in other parts of the DL libraries that Centaur can explore. However, for ACETest and TitanFuzz, we do not observe statistical significance between the distributions. The coverage distribution from Centaur have a small effect size when compared to TitanFuzz (0.14 and TitanFuzz 0.16 for Pytorch and TensorFlow), but no measurable differences when compared to ACETest. On average, Centaur demonstrates a slight advantage over ACETest and TitanFuzz, covering 150 and 203 more branches on average per API than ACETest and TitanFuzz, respectively.

Table 3. Summary of reported bugs.

| **Library** | **Submitted** | **Confirmed** | **Rejected** | **Duplicates** | **Pending** | **Fixed** |
| ----------- | ------------- | ------------- | ------------ | -------------- | ----------- | --------- |
| Pytorch     | 13            | 8             | 3            | 2              | 2           | 1         |
| TensorFlow  | 13            | 10            | 1            | 0              | 2           | 0         |
| $\Sigma$    | 26            | 18            | 4            | 2              | 4           | 1         |

Table 4. Categorization of the reported bugs.

| **Category** | **Bugs in Pytorch** | **Bugs in TensorFlow** | $\Sigma$ |
| ------------ | ------------------- | ---------------------- | -------- |
| Crash        | 1                   | 6                      | 7        |
| Inconsistent | 9                   | 6                      | 15       |
| Overflow     | 2                   | 1                      | 3        |
| NaN          | 1                   | 0                      | 1        |
| $\Sigma$     | 13                  | 13                     | 26       |

### 5.3. RQ3: Detecting New Bugs in DL Libraries

⬇

1 `import``torch``as``pt`

2 `input``=``pt``.``ones``(1,``2,``3,``4)`

3 `output``=``pt``.``native_channel_shuffle``(``input``,``groups``=3)`

4 `# Floating point exception (core dumped)`

Listing 1: Bug in Pytorch (PyTorch Community, 2025a).

⬇

1 `import``torch``as``pt``,``tensorflow``as``tf`

2 `a``=``tf``.``random``.``uniform``((1,1,3,1),``0,``1,``tf``.``float32``)`

3 `depth_radius``,``alpha``,``beta``=``5,``10,``-1`

4 `pt_cpu``=``pt``.``nn``.``functional``.``local_response_norm``(`

5 `pt``.``tensor``(``a``.``numpy``()),``depth_radius``,``alpha``,``beta``)`

6 `# tensor([[[[2.7409],[0.6304],[0.7823]]]])`

7 `pt_gpu``=``pt``.``nn``.``functional``.``local_response_norm``(`

8 `pt``.``tensor``(``a``.``numpy``()).``cuda``(),``depth_radius``,`

9 `alpha``,``beta``)`

10 `# tensor([[[[2.7409],[0.6304],[0.7823]]]])`

11 `with``tf``.``device``(``’/cpu:0’``):`

12 `tf_cpu``=``tf``.``nn``.``local_response_normalization``(`

13 `a``,``depth_radius``,``alpha``,``beta``)`

14 `# tf.Tensor([[[[9.8576],[1.3555],[1.8605]]]])`

15 `with``tf``.``device``(``’/gpu:0’``):`

16 `tf_gpu``=``tf``.``nn``.``local_response_normalization``(`

17 `a``,``depth_radius``,``alpha``,``beta``)`

18 `# InvalidArgumentError: {{function_node...`

19 `#``cuDNN``requires``beta``>=``0.01,``got:``-1``[Op:LRN]`

Listing 2: Example of a deep bug in TensorFlow (TensorFlow Community, 2025).

Table 3 summarizes bugs we report in Pytorch and TensorFlow. So far, we found 26 bugs in total, of which 18 were confirmed. We relied on crash and differential oracles (i.e., the output difference between CPU and GPU) to find bugs. Results demonstrate the effectiveness of Centaur in finding bugs in DL libraries.

Centaur was successful in finding deep bugs in Pytorch and TensorFlow. The issue $\mathtt{\#158154}$ (PyTorch Community, 2025a) shows one of such cases in the API `torch.native_channel_shuffle` (Listing 1). The bug is caused by passing a value to the $\mathtt{groups}$ parameter that is greater than the size of the second dimension of the input tensor. The input appears valid according to the API documentation. Execution of the test causes a crash causes by a floating point exception. Our artifact (M M Abid Naziri, Shinhae Kim, Feiran Qin, Marcelo d’Amorim, and Saikat Dutta(2025b), Alex) includes the entire list of bugs we reported.

Issue $\mathtt{\#97105}$ (TensorFlow Community, 2025) (Listing 2) shows another example. The issue demonstrates a discrepancy where a negative $\mathtt{beta}$ value passed on CPU but triggered a cuDNN-related (Chetlur et al., 2014) $\mathtt{InvalidArgumentError}$ on TensorFlow GPU. Since Pytorch also uses the cuDNN backend yet yielded consistent, error-free results across devices, we concluded the fault lies in TensorFlow’s implementation rather than the underlying library and reported the bug.

We note that some bug reports that developers rejected are not false positives. One such example is issue $\mathtt{\#158208}$ (PyTorch Community, 2025b) in Pytorch. We report a difference of $1.0737e+09$ between the CPU and GPU outputs. The developers rejected the bug report citing expected behavior due to floating point arithmetic differences between numerical libraries like LAPACK (Anderson et al., 1999) and cuSOLVER (NVIDIA Corporation, 2023).

Table 4 shows the categories of the bugs we report with Centaur. We find 7 bugs in Pytorch and TensorFlow that caused the program to crash by raising a signal (e.g. Floating Point Exception, Aborted etc.). These bugs are generally more critical since they can crash existing AI-based applications without any meaningful logs to help developers debug. We also find a bug that triggers $\mathtt{NaN}$ values in the output of the API. This is the only bug that was fixed by the developers at the time of writing. We also found 3 overflow bugs. These cases are typically considered less critical and can be handled by revising input validation checkers in code.

## 6. Discussion

Figure 8. Coverage trend over 10 minutes for Centaur vs SoTA tools

**Generalizability.** To evaluate Centaur’s generalizability across different LLMs, we choose four additional popular LLMs from different families: two closed source models (GPT-5 and Claude Sonnet 4.5) and two open source models (Gemma 3 27B and Qwen3-Coder-30B). We randomly sample 100 APIs from Pytorch and 100 APIs from TensorFlow and apply Centaur with each LLM to keep the experiment cost-effective. Table 5 shows the number of APIs successfully executed, avg. branch coverage, and avg. validity ratio. For comparison, numbers in parentheses show results for the default LLM, Gemini 2.0 Flash. Results show that Gemini 2.0 Flash outperforms other LLMs in terms of successful execution and that all LLMs but Qwen3-Coder-30B perform well considering the metrics. We find that while Centaur is compatible with multiple LLMs, the choice of LLM has a moderate impact on effectiveness.

Table 5. Performance of Centaur using different LLMs.

| **Library** | **Model**         | **# APIs** | **Coverage**       | **Validity Ratio** |
| ----------- | ----------------- | ---------- | ------------------ | ------------------ |
| PyTorch     | GPT-5             | 79 (88)    | 9928.40 (9910.34)  | 96.39% (95.62%)    |
|             | Claude Sonnet 4.5 | 68 (88)    | 9946.51 (9922.33)  | 96.58% (96.62%)    |
|             | Gemma 3 27B       | 70 (88)    | 9968.88 (10001.22) | 96.70% (96.72%)    |
|             | Qwen3-Coder-30B   | 39 (88)    | 9950.06 (9965.36)  | 96.97% (96.97%)    |
| TensorFlow  | GPT-5             | 54 (93)    | 4600.85 (4509.09)  | 93.64% (92.94%)    |
|             | Claude Sonnet 4.5 | 43 (93)    | 4410.81 (4548.11)  | 99.93% (95.39%)    |
|             | Gemma 3 27B       | 72 (93)    | 4339.52 (4411.10)  | 92.52% (94.20%)    |
|             | Qwen3-Coder-30B   | 33 (93)    | 4496.65 (4482.26)  | 96.82% (96.79%)    |

**Ablation Study.** To evaluate necessity of each component of Centaur, we conduct an ablation study that systematically removes one component and evaluates impact on performance. We select three components of rule generation without which the technique still produces results: (1) feedback to the LLM on semantic validity of the rules (w/o Feedback), (2) supplemental information on constraints such as documentation, error messages (w/o DocErr), and (3) example rules to include with the prompt for rule generation (w/o ExRules). We also remove all three together to measure the effect of a technique where rule generation is performed without any assistance (w/o All). We randomly sample 100 APIs each from Pytorch and TensorFlow to run the ablation configurations on these apis. Table 6 shows that each of these components is essential for Centaur considering the average reduction in measurements of “# APIs” and “Coverage”.

Table 6. Results of ablation study.

| **Library** | **Ablation** | # **APIs** | **Coverage** | **Validity Ratio** |
| ----------- | ------------ | ---------- | ------------ | ------------------ |
| PyTorch     | w/o DocErr   | 74/100     | 9,947.65     | 94.57%             |
|             | w/o Feedback | 77/100     | 9,954.31     | 94.79%             |
|             | w/o ExRules  | 81/100     | 9,978.32     | 97.50%             |
|             | w/o All      | 82/100     | 9,948.33     | 95.18%             |
|             | **Centaur**  | 88/100     | 9,983.99     | 96.48%             |
| TensorFlow  | w/o DocErr   | 43/100     | 4,379.47     | 92.21%             |
|             | w/o Feedback | 55/100     | 4,298.61     | 95.40%             |
|             | w/o ExRules  | 45/100     | 4,510.29     | 97.76%             |
|             | w/o All      | 48/100     | 4,341.12     | 89.93%             |
|             | **Centaur**  | 93/100     | 4,462.66     | 94.24%             |

**Correctness of Rule Refinement.** Centaur’s refinement based on validity ratio may potentially discard true constraints. To check its correctness, we select five widely used APIs: $\mathtt{torch.argmax}$, $\mathtt{torch.nn.functional.alpha\_dropout}$, $\mathtt{torch.nn.ReLU}$, $\mathtt{tf.math.sigmoid}$, and $\mathtt{tf.image.transpose}$, and manually validate the discarded constraints. In total, Centaur generated 141 constraints for all five APIs and then discarded 119 among them. Our manual analysis confirms that all 119 are correctly excluded and fall into three categories: (1) duplicates, (2) default constraints provided by Centaur (e.g., parameter types), and (3) incorrect constraints.

**Time and Monetary Costs.** Centaur uses LLM to generate API signatures, valid inputs, and candidate rules. To compute the time and monetary costs of using LLM, we run Centaur’s default model (Gemini 2.0 Flash) for the 100 APIs used in ablation. For signature and input generation, Centaur takes 64.28 and 79.25 seconds, and uses 94k and 61k tokens on average per API for Pytorch and TensorFlow, respectively. This costs an average of $0.013 and $0.009 per API for Pytorch and TensorFlow. Similarly, for rule generation, time limit is configurable. We use one minute per API, and Centaur generates 93.37 rules on average during the time limit (§ 3.1.2). Centaur uses 2,872.5k and 2,234.1k tokens on average per API, which costs an average of $0.30 and $0.23 per API for Pytorch and TensorFlow, respectively. The results show that both time and monetary costs of using LLM are nominal. More importantly, the generation is a one-time offline process, and the LLM’s outputs can be reused later for fuzzing.

**Selection of time budget for fuzzing.** We chose 180s as our time budget to balance the cost of running a total of 1,034 APIs across all baselines. Centaur can generate tens of millions of inputs in 180 seconds, allowing it to achieve high coverage in a short period. In contrast, in the same time frame, the other approaches generate 100x or 1000x fewer (and less diverse) inputs, and hence achieve lower coverage. For further validation, we calculated the cumulative coverage achieved by Centaur vs SoTA tools over a longer time budget of 10 minutes. Figure 8 shows the coverage trend with a snapshot taken every minute. The results show that Centaur outperforms all SoTA tools over both Pytorch and TensorFlow on completion except TitanFuzz on TensorFlow. On manual analysis, we found that TitanFuzz implicitly knows about hardware optimized kernel-specific memory format propagation rules for certain APIs in TensorFlow due to its usage of LLMs. For example, in oneDNN (Li et al., 2024b), if $\mathtt{dtype=int8}$; then the "channel" dimension of a $\mathtt{NCHW}$ formatted tensor is expected to be aligned to 16 bytes (Intel, 2025). Such optimization-specific rules are not captured by Centaur’s inferred input invariants, leading to lower coverage.

## 7. Threats to Validity

**External Validity.** The generality of Centaur is limited by our selection of APIs, the expressiveness of our grammar, and the sample size used in the qualitative study. Considering API selection, we chose APIs from Pytorch and TensorFlow based on their popularity and usage in prior work (Shi et al., 2023a; Deng et al., 2023; Kim et al., 2025). It is also worth noting that our tool is extensible; by running the offline phases of Centaur with scripts provided in our replication package (M M Abid Naziri, Shinhae Kim, Feiran Qin, Marcelo d’Amorim, and Saikat Dutta(2025b), Alex), users can easily apply Centaur to other APIs in these libraries. Considering our grammar, there may be rules that it cannot express, e.g., when a constraint is conditioned on an optional argument. One example is: “if an argument for the $\mathtt{axis}$ parameter is given, the value must be a valid dimension of the $\mathtt{input}$ tensor” concerning the API $\mathtt{tf.reduce\_sum}$. We designed our grammar to express a variety of constructs and cover invariants of a large number of APIs. Also, our grammar is based on the Lark format (Elias, 20) and can be easily extended. Considering the qualitative analysis of learned constraints, the small sample size of APIs and potential errors may have impacted precision and recall. To mitigate this threat, we carefully selected the APIs to cover different functionalities (e.g., $\mathtt{nn}$, $\mathtt{math}$, $\mathtt{linalg}$, and $\mathtt{experimental}$ modules) and only considered the APIs with clear error messages to facilitate ground truth definition.

**Internal Validity.** Centaur’s oracles may report false positive bugs. So, we conduct rigorous manual validation for every reported bug and create minimized test cases to reproduce bugs. Using a small set of inputs can cause wrong candidate rules less effectively pruned. To mitigate this, we first obtain a small number of inputs using an LLM and apply nine types of carefully-designed mutations to enrich the set. In the end, we use 117 valid inputs on average per API. Lastly, the LLM’s randomness may lead to different results for different runs. However, we believe that its impact is minimized because Centaur (1) uses an iterative approach to generate rules, and (2) applies the approach across all APIs of both libraries. Also, during implementation, we ran the rule generation multiple times and did not observe significant differences in quality.

## 8. Related Work

**Model-level Testing of Deep Learning Libraries.** CRADLE (Pham et al., 2019) was one of the first approaches for testing DL libraries using differential testing by comparing outputs from different execution backends (e.g., CPU vs. GPU) within the same library. More recently, Li et al. (Li et al., 2024a) used Large Language Models (LLMs) to translate APIs, enabling differential testing between different DL libraries. Similarly, many other approaches have been proposed to test DL libraries using differential testing at the model level (Guo et al., 2021; Wang et al., 2020; Gu et al., 2022; Liu et al., 2023a; Liu et al., 2023b). Model-level testing is more limited because the number of APIs that can construct a model by being used together is a small subset of all APIs available in the DL libraries. Thus, Centaur focuses on API-Level testing to cover a larger set of APIs.

**API-level Testing of Deep Learning Libraries.** API-level testing (Wei et al., 2022; Deng et al., 2022; Christou et al., 2023; Deng et al., 2023) is another complementary approach to model-level testing. It works by generating inputs only for the given API and checking correctness of the outputs via differential testing and checking for crashes or exceptions. Because API-level specifications are incomplete, these tools employ various techniques to generate valid inputs. FreeFuzz (Wei et al., 2022) addresses this by mining open-source projects to infer API argument types and create valid inputs for mutation. DocTer (Xie et al., 2022) complements this by extracting API constraints (e.g., types, tensor shapes) directly from technical documentation. To improve testing efficiency, DeepREL (Deng et al., 2022) identifies APIs with similar behaviors to share test inputs across them, increasing coverage. More recent approaches leverage LLMs. In contrast to these approaches, IvySyn (Christou et al., 2023) leverages this with a type-aware, black-box mutator and can map low-level C++ crashes back to high-level Python API calls. Unlike Centaur these approaches do not rely on concrete specifications and are hence prone to generating many invalid inputs. While DocTer and DeepREL also use constraints, they are much simpler and do not capture the relational constraints between API parameters that Centaur can infer.

Pathfinder (Kim et al., 2025) is a gray-box fuzzer that uses program synthesis to approximate path conditions, guiding input generation toward new code paths. ACETest (Shi et al., 2023a) extracts precise API input constraints by analyzing the library’s internal validation code, tracing backward from error-handling functions. It then uses an SMT solver to generate valid inputs that satisfy these constraints. While Centaur also uses SMT solving, it does so by analyzing inputs and outputs; it does not require analyzing code and path constraints, which can be computationally expensive.

**LLM-based Testing Approaches.** Titanfuzz (Deng et al., 2023) uses LLMs to generate and mutate seed programs for fuzzing, while FuzzGPT (Deng et al., 2024) generates test code from bug reports and existing code snippets. Unlike these approaches, Centaur uses LLMs to generate API constraints instead of inputs for fuzzing, enabling us to develop a _input generator_ that generates valid and diverse inputs systematically.

**Invariant Learning.** Centaur is inspired by Daikon (Ernst et al., 2007; Ernst et al., 2001; Ernst et al., 1999), a dynamic detection technique to infer likely invariants. Daikon infers invariants from a set of pre-defined patterns and by using a fixed set of execution traces. In contrast, Centaur uses a domain-specific grammar and validates candidate rules using dynamically generated inputs. Conceptually, this enables learning more precise, relevant, and complete constraints. Also, unlike Daikon, Centaur refines the constraints. DySy (Csallner et al., 2008) leverages dynamic symbolic execution and infers invariants based on path conditions. But, Centaur’s invariants result in higher validity ratio than those based on path conditions (Sec. 5.2.1). ISLearn (Steinhöfel and Zeller, 2022) is another Daikon-style invariant inference approach for system inputs. However, in constrast to Centaur, ISLearn needs manual template definition and cannot express complex constraints of DL library APIs. Lastly, none of the approaches use LLMs – an essential source of implicit invariants.

## 9. Conclusion

We presented Centaur – the first neurosymbolic technique that combines LLMs with SMT constraint solving to learn API input constraints and generate valid test inputs. We showed that Centaur generates high quality constraints for numerous PyTorch and TensorFlow APIs and achieves higher coverage and validity ratio compared to SoTA DL fuzzers. Finally, we showed that Centaur can find new bugs in Pytorch and TensorFlow libraries. We believe that such neurosymbolic techniques for constraint learning are quite promising and general. Such approaches can be further enhanced to find deeper and more diverse set of bugs not only in DL libraries but also other domains when input specifications are sparse. Our replication package is publicly available at `https://github.com/ncsu-swat/centaur`.

###### Acknowledgements.

This work is partially supported by the United States National Science Foundation (NSF) under Grant Nos. CCF-2349961 and CCF-2319472. We thank Google for the Google Cloud Platform credits and Meta for the Meta LLM Evaluation Research Grant. We also thank the anonymous reviewers for their valuable feedback.

## References

- Abadi et al. (2016) Martín Abadi, Paul Barham, Jianmin Chen, Zhifeng Chen, Andy Davis, Jeffrey Dean, Matthieu Devin, Sanjay Ghemawat, Geoffrey Irving, Michael Isard, et al. 2016. $\{$TensorFlow$\}$: a system for $\{$Large-Scale$\}$ machine learning. In _12th USENIX symposium on operating systems design and implementation (OSDI 16)_. 265–283.
- Anderson et al. (1999) E. Anderson, Z. Bai, C. Bischof, S. Blackford, J. Demmel, J. Dongarra, J. Du Croz, A. Greenbaum, S. Hammarling, A. McKenney, and D. Sorensen. 1999. LAPACK Users’ guide. _Society for Industrial and Applied Mathematics_ (1999).
- Brown et al. (2020) Tom B. Brown, Benjamin Mann, Nick Ryder, Melanie Subbiah, Jared Kaplan, Prafulla Dhariwal, Arvind Neelakantan, Pranav Shyam, Girish Sastry, Amanda Askell, et al. 2020. Language Models are Few-Shot Learners. In _Advances in Neural Information Processing Systems (NeurIPS)_, Vol. 33. 1877–1901.
- Chen et al. (2023) Junjie Chen, Yihua Liang, Qingchao Shen, Jiajun Jiang, and Shuochuan Li. 2023. Toward Understanding Deep Learning Framework Bugs. _ACM Trans. Softw. Eng. Methodol._ 32, 6, Article 135 (sep 2023), 31 pages. doi:10.1145/3587155
- Chetlur et al. (2014) Sharan Chetlur, Cliff Woolley, Philippe Vandermersch, Jonathan Cohen, John Tran, Bryan Catanzaro, and Evan Shelhamer. 2014. cudnn: Efficient primitives for deep learning. _arXiv preprint arXiv:1410.0759_ (2014).
- Christou et al. (2023) Neophytos Christou, Di Jin, Vaggelis Atlidakis, Baishakhi Ray, and Vasileios P. Kemerlis. 2023. IvySyn: Automated Vulnerability Discovery in Deep Learning Frameworks. In _32nd USENIX Security Symposium (USENIX Security 23)_. USENIX Association, Anaheim, CA, 2383–2400. `https://www.usenix.org/conference/usenixsecurity23/presentation/christou`
- Csallner et al. (2008) Christoph Csallner, Nikolai Tillmann, and Yannis Smaragdakis. 2008. DySy: Dynamic symbolic execution for invariant inference. In _Proceedings of the 30th International Conference on Software Engineering (ICSE)_. 281–290. doi:10.1145/1368088.1368128
- De Moura and Bjørner (2008) Leonardo De Moura and Nikolaj Bjørner. 2008. Z3: An efficient SMT solver. In _International conference on Tools and Algorithms for the Construction and Analysis of Systems_. 337–340.
- Deng et al. (2023) Yinlin Deng, Chunqiu Steven Xia, Haoran Peng, Chenyuan Yang, and Lingming Zhang. 2023. Large Language Models Are Zero-Shot Fuzzers: Fuzzing Deep-Learning Libraries via Large Language Models. In _Proceedings of the 32nd ACM SIGSOFT International Symposium on Software Testing and Analysis_ (Seattle, WA, USA) _(ISSTA 2023)_. Association for Computing Machinery, New York, NY, USA, 423–435. doi:10.1145/3597926.3598067
- Deng et al. (2024) Yinlin Deng, Chunqiu Steven Xia, Chenyuan Yang, Shizhuo Dylan Zhang, Shujing Yang, and Lingming Zhang. 2024. Large language models are edge-case generators: Crafting unusual programs for fuzzing deep learning libraries. In _Proceedings of the 46th IEEE/ACM International Conference on Software Engineering_. 1–13.
- Deng et al. (2022) Yinlin Deng, Chenyuan Yang, Anjiang Wei, and Lingming Zhang. 2022. Fuzzing deep-learning libraries via automated relational API inference. In _Proceedings of the 30th ACM Joint European Software Engineering Conference and Symposium on the Foundations of Software Engineering_ (Singapore, Singapore) _(ESEC/FSE 2022)_. Association for Computing Machinery, New York, NY, USA, 44–56. doi:10.1145/3540250.3549085
- Elias (20 ) Noam Elias. 2020–. Lark: Modern Parsing Toolkit for Python. `https://github.com/lark-parser/lark`. Accessed in July 2025.
- Ernst et al. (1999) Michael D. Ernst, Jake Cockrell, William G. Griswold, and David Notkin. 1999. Dynamically discovering likely program invariants to support program evolution. In _Proceedings of the 21st International Conference on Software Engineering (ICSE)_. 213–224. doi:10.1145/302405.302467
- Ernst et al. (2001) Michael D. Ernst, Jake Cockrell, William G. Griswold, and David Notkin. 2001. Dynamically discovering likely program invariants. _IEEE Transactions on Software Engineering_ 27, 2 (2001), 99–123. doi:10.1109/32.908957
- Ernst et al. (2007) Michael D. Ernst, Jeff H. Perkins, Philip J. Guo, Stephen McCamant, Carlos Pacheco, Matthew S. Tschantz, and Chen Xiao. 2007. The Daikon system for dynamic detection of likely invariants. _Science of Computer Programming_ 69, 1–3 (Dec. 2007), 35–45. doi:10.1016/j.scico.2007.01.015
- Gu et al. (2022) Jiazhen Gu, Xuchuan Luo, Yangfan Zhou, and Xin Wang. 2022. Muffin: testing deep learning libraries via neural architecture fuzzing. In _Proceedings of the 44th International Conference on Software Engineering_ (Pittsburgh, Pennsylvania) _(ICSE ’22)_. Association for Computing Machinery, New York, NY, USA, 1418–1430. doi:10.1145/3510003.3510092
- Guo et al. (2021) Qianyu Guo, Xiaofei Xie, Yi Li, Xiaoyu Zhang, Yang Liu, Xiaohong Li, and Chao Shen. 2021. Audee: automated testing for deep learning frameworks. In _Proceedings of the 35th IEEE/ACM International Conference on Automated Software Engineering_ (Virtual Event, Australia) _(ASE ’20)_. Association for Computing Machinery, New York, NY, USA, 486–498. doi:10.1145/3324884.3416571
- Hodován et al. (2018) Renáta Hodován, Ákos Kiss, and Tibor Gyimóthy. 2018. Grammarinator: a grammar-based open source fuzzer. In _Proceedings of the 9th ACM SIGSOFT international workshop on automating TEST case design, selection, and evaluation_. 45–48.
- Hunt and Hunt (2019) John Hunt and John Hunt. 2019. Monkey patching and attribute lookup. _A Beginners Guide to Python 3 Programming_ (2019), 325–336.
- Intel (2025) Intel. 2025. oneDNN Memory Formats. `https://www.intel.com/content/www/us/en/docs/onednn/developer-guide-reference/2025-1/understanding-memory-formats.html`. oneDNN Documentation.
- Jia et al. (2021) Li Jia, Hao Zhong, Xiaoyin Wang, Linpeng Huang, and Xuansheng Lu. 2021. The symptoms, causes, and repairs of bugs inside a deep learning library. _Journal of Systems and Software_ 177 (2021), 110935. doi:10.1016/j.jss.2021.110935
- Kim et al. (2025) Sehoon Kim, Yonghyeon Kim, Dahyeon Park, Yuseok Jeon, Jooyong Yi, and Mijung Kim. 2025. Lightweight Concolic Testing via Path-Condition Synthesis for Deep Learning Libraries. In _Proceedings of the 2025 International Conference on Software Engineering (ICSE)_ (Ottawa, Canada). IEEE/ACM.
- Li et al. (2024b) Jianhui Li, Zhennan Qin, Yijie Mei, Jingze Cui, Yunfei Song, Ciyong Chen, Yifei Zhang, Longsheng Du, Xianhang Cheng, Baihui Jin, et al. 2024b. onednn graph compiler: A hybrid approach for high-performance deep learning compilation. In _2024 IEEE/ACM International Symposium on Code Generation and Optimization (CGO)_. IEEE, 460–470.
- Li et al. (2024a) Meiziniu Li, Dongze Li, Jianmeng Liu, Jialun Cao, Yongqiang Tian, and Shing-Chi Cheung. 2024a. DLLens: Testing Deep Learning Libraries via LLM-aided Synthesis. _arXiv preprint arXiv:2406.07944_ (2024).
- Liu et al. (2023a) Jiawei Liu, Jinkun Lin, Fabian Ruffy, Cheng Tan, Jinyang Li, Aurojit Panda, and Lingming Zhang. 2023a. NNSmith: Generating Diverse and Valid Test Cases for Deep Learning Compilers. In _Proceedings of the 28th ACM International Conference on Architectural Support for Programming Languages and Operating Systems, Volume 2_ _(ASPLOS ’23)_. ACM. doi:10.1145/3575693.3575707
- Liu et al. (2023b) Jiawei Liu, Jinjun Peng, Yuyao Wang, and Lingming Zhang. 2023b. NeuRI: Diversifying DNN Generation via Inductive Rule Inference. In _Proceedings of the 31st ACM Joint European Software Engineering Conference and Symposium on the Foundations of Software Engineering_ (San Francisco, CA, USA) _(ESEC/FSE 2023)_. Association for Computing Machinery, New York, NY, USA, 657–669. doi:10.1145/3611643.3616337
- LLVM Project (2024) LLVM Project. 2024. LLVM Coverage Mapping Format. https://llvm.org/docs/CommandGuide/llvm-cov.html.
- M M Abid Naziri, Shinhae Kim, Feiran Qin, Marcelo d’Amorim, and Saikat Dutta(2025b) (Alex) M M Abid Naziri, Shinhae Kim, Feiran (Alex) Qin, Marcelo d’Amorim, and Saikat Dutta. 2025b. Centaur Artifact. `https://github.com/ncsu-swat/centaur`. GitHub repository, accessed in July 2025.
- M M Abid Naziri, Shinhae Kim, Feiran Qin, Marcelo d’Amorim, and Saikat Dutta(2025a) (Alex) M M Abid Naziri, Shinhae Kim, Feiran (Alex) Qin, Marcelo d’Amorim, and Saikat Dutta. 2025a. Centaur: Candidate Rule (torch.add). `https://github.com/ncsu-swat/centaur/blob/f9cb27c005dbf938ce884913163febf35fb67514/rules-torch/torch.add/rules-ebnf`. GitHub repository, accessed in June 2025.
- Ma et al. (2025) Lezhi Ma, Shangqing Liu, Yi Li, Xiaofei Xie, and Lei Bu. 2025. SpecGen: Automated Generation of Formal Program Specifications via Large Language Models. In _Proceedings of the 47th International Conference on Software Engineering (ICSE)_ (Ottawa, Canada). To appear.
- NVIDIA Corporation (2023) NVIDIA Corporation. 2023. cuSOLVER Library. `https://docs.nvidia.com/cuda/cusolver/`. NVIDIA CUDA Toolkit Documentation.
- Paszke et al. (2019) Adam Paszke, Sam Gross, Francisco Massa, Adam Lerer, James Bradbury, Gregory Chanan, Trevor Killeen, Zeming Lin, Natalia Gimelshein, Luca Antiga, et al. 2019. Pytorch: An imperative style, high-performance deep learning library. _Advances in neural information processing systems_ 32 (2019).
- Pham et al. (2019) Hung Viet Pham, Thibaud Lutellier, Weizhen Qi, and Lin Tan. 2019. CRADLE: Cross-Backend Validation to Detect and Localize Bugs in Deep Learning Libraries. In _2019 IEEE/ACM 41st International Conference on Software Engineering (ICSE)_. 1027–1038. doi:10.1109/ICSE.2019.00107
- PyTorch Community (2025a) PyTorch Community. 2025a. PyTorch Issue #158154: torch.native_channel_shuffle throws FPE when groups   size of the second dimension of the input tensor. `https://github.com/pytorch/pytorch/issues/158154`. GitHub Issue.
- PyTorch Community (2025b) PyTorch Community. 2025b. PyTorch Issue #158208: torch.det returns inconsistent results for complex tensor on CPU vs GPU. `https://github.com/pytorch/pytorch/issues/158208`. GitHub Issue.
- PyTorch Developers (2024a) PyTorch Developers. 2024a. Broadcasting semantics — PyTorch Documentation. `https://pytorch.org/docs/stable/notes/broadcasting.html`. Accessed in July 2025.
- PyTorch Developers (2024b) PyTorch Developers. 2024b. torch.clamp — PyTorch Documentation. `https://pytorch.org/docs/stable/generated/torch.clamp.html`. Accessed in July 2025.
- PyTorch Team (2024) PyTorch Team. 2024. PyTorch Documentation. `https://pytorch.org/docs/stable/tensors.html#torch.Tensor.size` Accessed in July 2025.
- Shi et al. (2023a) Jingyi Shi, Yang Xiao, Yuekang Li, Yeting Li, Dongsong Yu, Chendong Yu, Hui Su, Yufeng Chen, and Wei Huo. 2023a. ACETest: Automated Constraint Extraction for Testing Deep Learning Operators. In _Proceedings of the 32nd ACM SIGSOFT International Symposium on Software Testing and Analysis_ (Seattle, WA, USA) _(ISSTA 2023)_. Association for Computing Machinery, New York, NY, USA, 690–702. doi:10.1145/3597926.3598088
- Shi et al. (2023b) Jingyi Shi, Yang Xiao, Yuekang Li, Yeting Li, Dongsong Yu, Chendong Yu, Hui Su, Yufeng Chen, and Wei Huo. 2023b. ACETest: Automated Constraint Extraction for Testing Deep Learning Operators. In _Proceedings of the 32nd ACM SIGSOFT International Symposium on Software Testing and Analysis (ISSTA)_ (Seattle, WA, USA). ACM, 690–702. doi:10.1145/3597926.3598088
- starlab-unist (2025) starlab-unist. 2025. PathFinder. `https://github.com/starlab-unist/pathfinder-artifact`. GitHub repository, accessed in July 2025.
- Steinhöfel and Zeller (2022) Dominic Steinhöfel and Andreas Zeller. 2022. Input invariants. In _Proceedings of the 30th ACM Joint European Software Engineering Conference and Symposium on the Foundations of Software Engineering (ESEC/FSE)_. 276–288. doi:10.1145/3540250.3549124
- Team et al. (2023) Gemini Team, Rohan Anil, Sebastian Borgeaud, Jean-Baptiste Alayrac, Jiahui Yu, Radu Soricut, Johan Schalkwyk, Andrew M Dai, Anja Hauth, Katie Millican, et al. 2023. Gemini: a family of highly capable multimodal models. _arXiv preprint arXiv:2312.11805_ (2023).
- TensorFlow Community (2025) TensorFlow Community. 2025. TensorFlow Issue #97105: tf.nn.local_response_normalization returns incorrect output. `https://github.com/tensorflow/tensorflow/issues/97105`. GitHub Issue.
- Wang et al. (2020) Zan Wang, Ming Yan, Junjie Chen, Shuang Liu, and Dongdi Zhang. 2020. Deep learning library testing via effective model generation. In _Proceedings of the 28th ACM Joint Meeting on European Software Engineering Conference and Symposium on the Foundations of Software Engineering_ (Virtual Event, USA) _(ESEC/FSE 2020)_. Association for Computing Machinery, New York, NY, USA, 788–799. doi:10.1145/3368089.3409761
- Wei et al. (2022) Anjiang Wei, Yinlin Deng, Chenyuan Yang, and Lingming Zhang. 2022. Free Lunch for Testing: Fuzzing Deep-Learning Libraries from Open Source. In _Proceedings - International Conference on Software Engineering_, Vol. 2022-May. doi:10.1145/3510003.3510041
- Xie et al. (2022) Danning Xie, Yitong Li, Mijung Kim, Hung Viet Pham, Lin Tan, Xiangyu Zhang, and Michael W Godfrey. 2022. Docter: Documentation-guided fuzzing for testing deep learning api functions. In _Proceedings of the 31st ACM SIGSOFT international symposium on software testing and analysis_. 176–188.
