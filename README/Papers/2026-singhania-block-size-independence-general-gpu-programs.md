# Block-size Independence of general GPU programs

> **Paper metadata**
>
> - **Authors:** Nimit Singhania
> - **Published:** 2026-12-01
> - **Venue:** UNAVAILABLE
> - **Identifier:** `DOI 10.21203/rs.3.rs-11471910/v1`
> - **Source URL:** https://doi.org/10.21203/rs.3.rs-11471910/v1
> - **Edition:** doi:10.21203/rs.3.rs-11471910/v1
> - **Ingest source:** `README/Papers/pdfs/2026-singhania-block-size-independence-general-gpu-programs.pdf`
> - **PDF SHA-256:** `6e13a3eccb75ada68d5a02d9f2be8b317460f7c4767c60c89d15bd8ad43eb551`
> - **Evidence Digest:** `8206f07c11ab4aeb2ebcc6bc452e3b606dabca7ef442089ed2f27f41c3097414`
> - **Ingested:** 2027-01-01
> - **Transcription method:** pymupdf4llm + clean-pdf-http.py (accounts/fireworks/routers/deepseek-v4p1-flash-1214-ultrafast, gated by check-cleanup.py)

## Related repository material

- **Plan & brief:** [Plan 002 — Verification pipeline](../Plans/002-verification-pipeline-and-ergonomics-plan.md) · [Research brief](../Guides/.briefs/inference-verification-methodology-find-papers-brief.md) — this search collected the paper for its kernel, scheduler or measurement verification method.

---

# Block-size Independence of general GPU programs

### Nimit Singhania

### Research Article

**Keywords:**

**Posted Date:** December 1st, 2026

**DOI:** https://doi.org/10.21203/rs.3.rs-11471910/v1

**License:**   This work is licensed under a Creative Commons Attribution 4.0 International License. Read Full License

**Additional Declarations:** No competing interests reported.

## Block-size independence of general GPU programs

Nimit Singhania

Unaffiliated, San Rafael CA 94903, USA singhania.nimit@gmail.com ORCID ID: 0000-0003-1345-0505

**Abstract.** GPU programming has gained wide-spread adoption owing to its applicability to AI, block-chain and bioinformatics. The GPU architecture is variable across vendors and requires programs to be tuned to a specific platform. The tuning is valid if the program functionality is not impacted. This work presents analysis to prove independence of programs from tuning block-size which controls the number of threads that are scheduled per GPU core. The analysis works for general programs that allow sharing of data between threads and iterate over threads within a block or blocks over a grid, accumulating data in local and global variables. The analysis tracks global context for shared memory accesses in closures, thereby enabling shared accesses to be mapped back to global accesses. It further tracks data-flow and control-flow of block-size dependent loops via loop iterators and loop iterator sets, and accumulations in loops via accumulation tuples. A manual analysis on benchmarks from Rodinia and Nvidia CUDA SDK 8.0 shows that this approach is applicable to common GPU programs and can be used to establish block-size independence.

**Keywords** GPU Programming, Verification, Auto-tuning, translation validation

### 1 Introduction

GPU programming has gained wide-spread adoption owing to its applicability to machine learning, block-chain computation, bio-informatics, and generally, the wide-spread use in AI. The GPU architecture and platform is widely variable across vendors and versions, which requires programs to be tuned to specific platforms. The tuning is valid only if the progam functionality is not affected, and this is often verified manually. This can be tedious and subtle errors can occur during the process of tuning these parameters.

This work focuses on a specific parameter: block-size, which controls the number of threads within a block (a block is a group of threads that are often scheduled together and can share data via on-chip memories). Modifying block-size impacts the organization of threads that run a GPU program. A GPU program is run by a large number of light-weight threads that distinguish their execution by a unique thread-id. The threads leverage their id to access specific locations in memory, to both read and write to these locations and also run different branches of code which directly impacts the outcomes of the threads.

Ensuring that the program outcome is not impacted when the thread configuration is modified is essential to allow automatic tuning of parameters for performance. This property requires that the writes to the global variables remain identical in the new thread configuration. A prior work [2] has shown that the property can be proven for synchronization-free GPU programs. In a synchronization-free program, the threads do not share data or synchronize with each other. For these programs, proving block-size independence is simply ensuring that the thread-local computation and the writes to the output by each thread are independent of block-size. This is a simple taint-tracking analysis that tracks the data flow and control flow of block-size dependent constants into the program output for each thread.

This work extends that analysis for general GPU programs. The threads can share data with each other via shared memory and also iterate over data in shared memory within block-size dependent loops. We ensure that the global output is not impacted by a change in thread-configuration by ensuring a one-to-one mapping from data in shared variables to the data in global memory variables. This is done by creating closures during the initialization that map shared variable accesses back to data in global variables. This one-to-one correspondence helps simulate the program with global variables (while the original program leverages shared memory to optimize performance).

Further, programs that leverage shared memory often iterate over shared memory data in block-size dependent loops and accumulate computations in shared or local variables. We further track the dependence on block-size (both control and data-flow dependence) through the shared memory accesses via the loop iterators. The control flow is checked by ensuring proper nesting of block-level and thread-level block-size dependent loops and data flow is checked by recreating block-size independent values from block and thread-level iterator values. Accumulations within loops are also addressed by tracking the initialization and accumulation operations on accumulators, thereby ensuring the accumulated value is block-size independent.

Overall the analysis is reasoned for correctness via informal proofs, presented via a simple matrix-multiplication example, and supported via manual analysis of block-size independence on Rodinia and Nvidia CUDA SDK 8.0 benchmarks.

## 2 Preliminaries

We first present some preliminaries that formalize the notion of block-size independence. We define a simple programming model for GPU and leverage this model to define block-size independence. A GPU program consists of a sequential program that is executed by a large number of threads. The threads are organized in a two-level hierarchy where a group of threads form a block and a set of blocks forms the thread-grid. The threads within a block can synchronize with each other and share data via shared memory while the blocks execute independently. The threads have access to three types of memory: local memory (that is private to each thread), shared memory (that is shared between threads of a block), and global memory (that is global and available to all threads). The inputs and outputs of a GPU program are defined via global variables and the program is run for threads given by the thread-configuration. The thread-configuration consists of block-size which is the number of threads per block and the total number of blocks.

We let a GPU program be represented by the tuple ⟨K, V, C, d⟩, where the kernel K is the sequential program that is run by all threads, the set V refers to global, shared and local variables that a thread has access to during the program execution, the set C refers to the constants that identify a thread uniquely, and the number of dimensions of a thread-grid is d. The threads can be organized in a multi-dimensional thread-grid that allows mapping threads to the problem space more efficiently. The GPU program is run by each thread and the execution is distinguished by a unique initialization of each thread’s id.

The kernel consists of assignments x := e, where the variables in the program are assigned a specific expression value, conditional branches ite(⟨ cond ⟩, S, S), where the execution can branch based on conditional check ⟨ cond ⟩, and loops while(⟨ cond ⟩, S) where the loop body can be repeated for a specific number of iterations until the condition ⟨ cond ⟩ is false. The variables themselves can be local VL, shared VS or global VG, corresponding to the memory space they reside in. Each local variable vl has a replicated instance for each thread, a shared variable vs has a single instance per block, but is replicated across blocks, while each global variable vg has a unique instance across threads. The constants C available to a thread consist of { **tid** , **bid** , **bdim** , **gdim** }, where **tid** is the unique id of the thread within the block, **bid** is the block’s id within the grid (coresponding to the block that the thread resides in), and **bdim** and **gdim** are the block-size and the number of blocks in the thread-configuration. The thread-grid can be multi-dimensional with a dimensionality d, and therefore, each of the constants in C are vectors in d dimensions.

The execution of a GPU program is defined next. We associate a state σ with the program execution. The state consists of the local state, which maps local variables in each thread to their values. Let VL be the set of local variables, T be the set of all threads, and Val be the set of valuations. The local state σl is a mapping VL × T → Val. Similarly, the shared state, σs is a mapping from shared variables VS in each block to their values, i.e. σs = VS × B → Val, where B is the set of blocks. The global variables are unique across threads, and the global state σg is a direct mapping from global variables VG to their valuations, i.e. σg = VG → Val. Note that the variables can be both scalar and arrays. For simplicity, we assume that the local variables are always scalar, while the shared and global variables are arrays.

During an assignment, the value of the assigned variable is updated with the current value of the expression being evaluated. For scalar assigments, we directly update the value of the local variable in each thread with the corresponding valuation of the expression. For shared and global arrays, each thread computes the index at which the value is written and value for the expression which is assigned, and writes the value at the corresponding index. Note that if two writes by threads write to the same index for a global variable, then there is a write-write conflict which leads to a data-race. Data races can occur when independent threads access the same memory location (shared or global) while one of the accesses is a write. We assume that the program does not have any data-races and can be checked via an orthogonal analysis for data-race detection.

During a conditional branch ite(⟨ cond ⟩, S1, S2), each thread computes the conditional ⟨ cond ⟩ and the threads where the conditional is true take the true-branch S1, while the threads where the conditional is false, take the other branch S2. The execution of the conditional consists of simultaneously executing the two branches for the respective set of threads, and the execution is merged when the threads complete their respective branches. We assume that the branches write to distinct memory locations, therefore there is no data-race and the merged state is valid.

Finally, the loops while(⟨ cond ⟩, S) are executed similarly to conditionals, except we repeat the loop body for threads where the execution is valid (i.e. the loop condition ⟨ cond ⟩ is true), and the remaining threads wait for the loop execution to complete. The above semantics are followed for threads within a block, while the blocks can execute independently from each other. We now define the block-size independence of GPU programs. Let the execution of a GPU program ⟨K, V, C, d⟩ for a thread-grid configuration (B, T ) where B is the set of blocks, while T is the set of threads within the thread-grid, be represented by Exec(K, V, C, d)(B, T ). A program is considered block-size independent, if modifying B or the block-size does not impact the execution of the program. Let B′ be a new set of blocks for the new block-size |B′|. The block-size independence property states:

Note that the semantics for the program execution consists of global variables initialized with the input data and the constants initialized with thread-specific ids and thread-configuration. The shared and local variables are uninitialized and must be initialized within the program execution. The output of the program is written to global variables, while the shared and local variables are discarded.

### 3 Example

We next illustrate an example matrix multiplication program for block-size independence, where two matrices are multiplied together to generate the resultant matrix as output. The program first initializes global arrays A and B with the input data. Note that, A and B are two-dimensional arrays. To make it easier to perform the computation, we create a two-dimensional thread-grid. Let the size of the inputs be N × N respectively. The thread-grid consists of N × N threads where each thread computes the output for the specific cell in the N × N output matrix. Therefore, a thread (i, j) computes the output for the cell (i, j) in the result, by iterating over the row i in matrix A and column j in matrix B. The simple program is shown in Figure 1.

**Fig. 1.** Simple Matrix multiply. Matrices A, B and C are global and C accumulates the matrix multiply result for A and B. Constants **tid** 0 and **tid** 1 represent the thread-id along the two dimensions representing the row and column of output C.

This program does not require reasoning about block-size independence, since each thread is assigned work independently and not impacted by block-size in any way. Each thread operates independently from the other, thereby the reasoning for block-size independence is a simple thread-local check as described in [2]. However, this program is often underperforming and needs to be optimized with the use of shared memory to cache input data. In the optimized variant, the threads in a block collaborate to fetch a small block of data from A and B and cache them in shared variables a and b. The threads then use the data in a and b to accumulate partial output in another variable c. Once the partial output is written to c, the threads update the output in their respective output cells. The use of shared memory makes it non-trivial to prove block-size independence and ensure that the output of each thread is not impacted by a modification of the thread-grid configuration. The optimized program is shown in Figure 2.

We observe that the cached data in shared memory variables a and b can be mapped back to the global variables A and B. We can define closures

that allow translating accesses to shared memory variables back to accesses to global memory variables. Next, the optimized variant consists of two nested loops where the first nested loop iterates over blocks, while the second nested loop iterates over the threads within a block. Together the two loops iterate over all threads within the thread-grid which is not impacted by a modification of block-size (as long as the total number of threads remains unchanged). Also, the thread and block-level iterators are combined together to generate an iterator that is independent of block-size. Lastly, the accumulation in c could actually be done away with by directly accumulating the result value in C which can be shown to be block-size independent.

**Fig. 2.** Optimized Matrix multiply. Matrices A, B and C are global and C accumulates the matrix multiply result for A and B. Expression **bid** 0 ∗ **bdim** 0 + **tid** 0 and **bid** 1 ∗ **bdim** 1 + **tid** 1 represent the thread-id along the two dimensions representing the row and column of output C. The program caches data blocks from A and B in shared variables a and b. These are then iterated upon to compute the output for cells in the output block (cached in c). The partial output is finally written back to the cells in the main output C.

To reason about the block-size independence when shared memory is used, we leverage closures mapping shared memory accesses to global memory accesses. This is the key to the analysis that allows the analysis to work for generic GPU programs with usage of shared memory. We illustrate the analysis to check blocksize independence of GPU programs.

### 4 Analysis

While the analysis in the previous work [2] emphasizes tracking block-size dependent constants through the local thread variables, this is insufficient for programs with use of shared memory. Specifically, shared memory variables are often initialized from global variables and are accessed by all threads in a block. So, changing the thread-configuration impacts the set of threads sharing data in shared memory. This analysis requires reasoning about the data in shared memory which can be represented symbolically by closures. A closure lifts the function and its valuation on specific parameters to a generalized representation where the parameters are abstracted via symbolic variables. For example, in the following initialization:

$$s[\mathbf{tid}0] = G[\mathbf{tid}0 + \mathbf{bdim}0 * \mathbf{bid}0],$$

we create a closure $\lambda(x).G[\mathbf{tid}0 + \mathbf{bid}0 * \mathbf{bdim}0](\mathbf{tid}0 \mapsto x)$. This closure abstracts $\mathbf{tid}0$ input to the shared memory access $s$ with a symbolic value $x$. By abstracting the input parameter value, we are able to represent the content of the shared memory variable via the closure. The closure maps new accesses to shared memory via new bindings for the symbolic parameters.

This abstraction of the shared memory write and representation as closures is helpful to analyze block-size dependence. Specifically, when the shared memory array is read again, for example during an accumulation operation, we can map it back to a global memory access via the closure associated with the shared variable. Note that we create only one closure per shared memory write, and can not associate multiple closures with a shared variable. This requires the shared memory variables to be initialized in a single write statement (or accumulation operation in the program). Most programs can be transformed to satisfy this property (SSA representation of the programs consists of a unique definition for every use of the variable).

To create a closure for a specific write to a shared variable, we must abstract the indices of the shared memory array access. The abstraction can be done by associating a symbolic variable with each index expression. Note that an index might be a complex expression, in which case a direct substitution of the captured values may not be feasible. We only address scenarios where a direct substitution is feasible. We now define our abstraction of the concrete state via an abstract domain.

#### 4.1 Abstract Domain

We first define an abstract domain for the analysis that abstracts the values across threads, thereby tracking block-size dependence. We first define abstract constants that represent different dependences on block-size, $\hat{C} = \{\hat{\mathbf{tid}}, \hat{\mathbf{bid}}, \hat{\mathbf{bdim}}\}$. We track the abstract constants through program variables and if a global memory write has a dependence on any of the abstract constants, we report block-size dependence. We further note, that the expression $\mathbf{tid} + \mathbf{bid} * \mathbf{bdim}$ is a block-size independent value and represents the global id for a thread. When the thread configuration is modified, the expression remains unchanged for each thread. To address this, we associate the following abstract domain for the scalar values:

$$\hat{\nu} ::= c \mid \hat{\mathbf{tid}} \mid \hat{\mathbf{bid}} \mid \hat{\mathbf{bdim}} \mid \hat{\mathbf{bid}} * \hat{\mathbf{bdim}} \mid \top,$$

where $c$ is a block-size independent constant. Abstract semantics are defined to propagate dependence via the abstract values to variables in an abstract state later. More details can be found in [2].

We next model the abstract representation of shared memory variables. A shared variable access: $s[e0] := e1$, where $s$ is a shared variable, $e0$ and $e1$ are the expressions that represent the index and the assigned expressions respectively, is modeled by associating a closure: $(\lambda(x).e1)(e0 \to x)$. Note, the index expression $e0$ is abstracted via a symbolic variable $x$, which allows generalized representation of the shared memory access. To represent closures, we associate the corresponding values in the abstract domain:

$$(\lambda(x).\hat{\nu})(\hat{\mu} \to x),$$

where $\mu$ and $\nu$ are the abstract representation for $e0$ and $e1$ respectively. Note that if the index expression is simple, and represents a constant in $\hat{C}$, we can extract an anonymous function from the closure by simplifying the expression and rewriting the instances of the original index expression with the symbolic parameter in the assigned expression i.e. $(\lambda(x).\hat{\nu})(\hat{\mu} \to x)$ where $\hat{\mu} \in \hat{C}$ can be simplified as $\lambda(x).\hat{\nu}'$ where $\hat{\nu}' = \hat{\nu}[\hat{\mu} \to x]$ which is obtained by substituting all instances of $\hat{\mu}$ with $x$. The overall abstract domain is:

$$\hat{\nu} = c \mid \hat{\mathbf{tid}} \mid \hat{\mathbf{bid}} \mid \hat{\mathbf{bdim}} \mid \hat{\mathbf{bid}} * \hat{\mathbf{bdim}} \mid \lambda(x).\hat{\nu} \mid \top$$

The abstraction for each of the values is informally defined here:

1. $c$: a block-size independent value.
2. $\hat{\mathbf{tid}}$: a value with unit dependence on $\mathbf{tid}$ across threads.
3. $\hat{\mathbf{bid}}$: a value with unit dependence on $\mathbf{bid}$ across threads.
4. $\hat{\mathbf{bdim}}$: a value with unit dependence on $\mathbf{bdim}$ across threads.
5. $\hat{\mathbf{bid}} * \hat{\mathbf{bdim}}$: a value with unit dependence on $\mathbf{bid.bdim}$ across threads.
6. $\lambda(x).\hat{\nu}$: an anonymous function that maps formal parameter $x$ to the expression $\hat{\nu}$ on abstract values. Used to represent the block-size dependence of the shared memory contents in the abstract domain.
7. $\top$: a value with arbitrary block-size dependence.

#### 4.2 Abstract Semantics

We now associate abstract semantics with the abstract domain to define the abstract analysis. We define an abstract state that tracks the abstract value of each variable in the program. Note that, only one instance of each variable in the abstract state represents the behavior of the variable across threads. We do not model global arrays and assume that the data in global arrays is always block-size independent. To run the analysis, the abstract state is initialized with undefined values for local and shared variables and a constant value for global variables. The state is then propagated through the program using abstract semantics, and for each global access, if the access is dependent on block-size, i.e. the accessed location and the value assigned are block-size dependent, the access is reported as block-size dependent.

We specifically define semantics for shared memory accesses. During a shared memory write, we associate a closure with the shared memory variable that abstracts the write as a function on variable indices represented by symbolic variables along with the binding to the actual index expressions assigned. To keep things simple, if the index expressions to the shared memory variable in the write are one of the constants in $\hat{C}$, we substitute the constants with symbolic parameters to create an anonymous function representing the closure, otherwise we assume that the shared memory variable can have arbitrary data and any access to the shared memory variable returns arbitrary dependence on block-size, $\top$. During a shared memory variable read, $s[e0]$, we fetch the abstract value for $s$, which is an anonymous function $\hat{f}_s$, and apply it on $\hat{\nu}_0$, the abstract value for the read index $e0$, i.e. $\hat{f}_s(\hat{\nu}_0)$, to obtain the desired block-size dependence for the access.

Example: Consider a simple example on abstract semantics for shared memory accesses:

During the shared memory write, we associate a closure with shared variable a as $\lambda(x).(\hat{tid}_0 + \hat{bid}_1 * \hat{bdim}_1)(\hat{tid}_0 \to x)$. We then substitute $\hat{tid}_0$ with x in the closure to get the closure function: $\lambda(x).(x + \hat{bid}_1 * \hat{bdim}_1)$. This function can now be used to access the abstract value for the shared memory variable a during the subsequent access a[tid1], which results in the abstract value: $\hat{tid}_1 + \hat{bid}_1 * \hat{bdim}_1$. This refers to a global id for a thread and is block-size independent. By associating the closure with the shared memory write, we are able to track the behavior of the shared array accesses and its dependence on block-size. This would be otherwise infeasible with scalar abstract values alone.

The analysis consists of leveraging the abstract semantics to check if any of the global variable writes are block-size dependent. If we observe an access to be block-size dependent (i.e. have an accessed location or the assigned expression with a block-size dependent value), then the access is reported to the user. We assume the data in global variables is block-size independent and every access to the global variables is checked to ensure that a block-size dependent value is not written to global arrays.

### 4.3 Conditionals and Loops

During a conditional branch, we propagate the abstract state across both branches and merge the abstract state subsequent to the branches via a join operation on abstract values of variables in the two incoming states. The join operation considers the incoming values for a variable and if the abstract values are identical and the path-condition is block-size independent, then the join retains the value for the variable, otherwise sets to block-size dependent value $\top$. The analysis can be extended similarly to loops with a fixpoint computation on the loop. Note that for a statement in the kernel to be block-size independent, the path condition or the condition under which the statement is executed should also be block-size independent. The path condition is block-size independent if all the conditionals that are executed along the path to the current statement are block-size independent, otherwise there is a control-flow dependence on block-size since modifying the block-size causes the conditional to be evaluated differently for a thread leading to a different outcome for the statement.

We note that for specific computations where the loop iterates over threads within a block or the blocks within the grid, a fixpoint analysis would conservatively mark the loop block-size dependent and all computations within the loops would be marked block-size dependent. This would make a large number of common GPU programs block-size dependent, where block-size independence can be reasoned via careful analysis.

Consider the following loop where there are two nested loops, the first iterates over ids in a block, while the latter iterates over the block-ids in the grid. The two iterators together iterate over all threads in the grid.

Such nesting of loops leads to a block-size independent path condition (within the nested loop), even though the path condition for both loops are block-size dependent. Further, by treating the block-level iterator similar to block-id, and the thread-level iterator similar to thread-id, the expression i * bdim + j where i is block-level iterator and j is thread-level iterator, is identical to a block-size independent value $\hat{bid} * \hat{bdim} + \hat{tid}$, as the loops iterate over all global thread-ids within the thread-grid. This expression is not impacted by change in block-size, and is deemed block-size independent.

To support this analysis, we extend the abstract domain with two iterator abstract values, that correspond to block-level and thread-level iterators. Let $\hat{li}_b$ and $\hat{li}_t$ be corresponding abstract values. We note that $\hat{li}_b * \hat{bdim} + \hat{li}_t$ is block-size independent. The extended abstract domain is as follows:

$$\hat{\nu} = c \mid \hat{tid} \mid \hat{bid} \mid \hat{bdim} \mid \hat{bid} * \hat{bdim} \mid \lambda(x).\hat{\nu} \mid \hat{li}_b \mid \hat{li}_t \mid \top$$

Further to address block-size dependence via control flow, we track a path-condition, $\hat{\pi}$, during the analysis that tracks the control-flow dependence on block-size along the path of execution. We represent the path-condition by a set of abstract values, that correspond to the block-size dependence of different conditionals observed on the path. Let the path condition be the following multiset of abstract values.

$$\hat{\pi} = P(\{c, \top, \hat{li}_b, \hat{li}_t\}),$$

where c and $\top$ correspond to block-size independent and dependent values respectively, while $\hat{li}_b$ and $\hat{li}_t$ correspond to block-level and thread-level loop conditions for loops that iterate over the set of all threads or blocks. Note, the path condition $\hat{\pi}$ is block-size independent if (a) it does not consist of any block-size dependent abstract values $\top$, (b) every block-level iterator $\hat{li}_b$ is matched with a corresponding thread-level iterator $\hat{li}_t$. If both these conditions are met, then the path condition for the current statement is block-size independent.

### 4.4 Analysis with Accumulators

Next, we consider loops where there is accumulation of values. This is often the case when an accumulator accumulates value within a loop-nest in a GPU program (for example, an accumulator is used to store the partial sum of vector product during matrix multiplication). If the accumulated value is block-size independent and the path-condition for accumulation is block-size independent, then the accumulation is trivially block-size independent. However, if either the path-condition or the accumulated value is block-size dependent, then the analysis is non-trivial.

To represent such accumulations, we represent an abstraction for accumulator variables. For each accumulator, we associate (a) the abstract value $\hat{\nu}$ that is accumulated into the accumulator, (b) the initialization path condition $\hat{\pi}_{init}$ (that corresponds to the block-level or thread-level loop that the accumulator is initialized with), and (c) the accumulation path condition $\hat{\pi}_{acc}$ corresponding to the statement where the accumulation occurs. Note that the accumulation should occur in an inner loop of the loop nest where the accumulator is initialized. We also note that we assume that an accumulator accumulates value in a single statement, and we can trivially split multiple accumulations into accumulations on separate accumulators. The abstraction for an accumulator is represented as the tuple $(\hat{\nu}, \hat{\pi}_{init}, \hat{\pi}_{acc})$.

We consider the special case where the accumulation occurs in two stages. First, a local / shared variable accumulates value within a thread-level loop. Then the accumulated value is used for accumulation in a subsequent block-level loop into a global variable. The two accumulations can be conjoined and the overall accumulation can be shown to be block-size independent. We note that the path condition for both accumulation in the local variable, and subsequent accumulation in the global variable is block-size dependent, however the overall accumulation is block-size independent.

We now describe the accumulation where a block-level accumulator accumulates value from a thread-local accumulator allowing the overall accumulation to be block-size independent. Let the block-level accumulator be $(\hat{\nu}^b, \hat{\pi}_{\text{init}}^b, \hat{\pi}_{\text{acc}}^b)$. Let the thread-level accumulator be $(\hat{\nu}^t, \hat{\pi}_{\text{init}}^t, \hat{\pi}_{\text{acc}}^t)$. When the block-level accumulator accumulates the thread-level accumulator value, we observe that the initialization path condition for block-level iterator should be block-size independent, $\hat{\pi}_{\text{init}}^b = c$, the accumulation path condition should have a block-level loop dependence, $\hat{\pi}_{\text{acc}}^b = \{\hat{l}_{ib}\}^1$. Similarly, the initialization for the thread-level loop should be in the block-level loop: $\hat{\pi}_{\text{init}}^t = \{\hat{l}_{ib}\}$ while accumulation in a path independent loop: $\hat{\pi}_{\text{acc}}^t = c$.

The accumulated value in the thread-level loop is block-size independent, i.e. $\hat{\nu}^t = c$. The accumulator at the block-level should accumulate the thread-level accumulator, i.e. $\hat{\nu}^b = (\hat{\nu}^t, \hat{\pi}_{\text{init}}^t, \hat{\pi}_{\text{acc}}^t)$. The accumulation within the block-level accumulator maps to the accumulation in the thread-level accumulator, and the overall accumulation is block-size independent. We can similarly reason when the thread-level accumulator accumulates value from a block-level accumulator.

**Example** We now present the analysis for the example in Figure 2. The execution of the program with the abstract semantics is also shown in Figure 3. Initially, the global variables are assigned a block-size independent value, while the shared and local variables are uninitialized. The first statement initializes the accumulator C[id0, id1], where id0 and id1 correspond to the global ids for the threads in two dimensions (both are block-size independent). The initialization path condition for C is therefore block-size independent, i.e. $\pi_{\text{init}}^C = c$. Next, we begin a block-level iteration and therefore assign loop iterator i the abstract value $\hat{l}_{ib}$. We next initialize shared memory variables a and b with data in A and B respectively.

We initialize closures for a and b that represent the writes. Since the index expressions for a and b are trivial, we can initialize the closure directly via an anonymous function. We initialize both a and b with closure functions $\lambda(x, y).A[bid_0 * bdim_0 + x][i * bdim_0 + y]$ and $\lambda(x, y).B[i * bdim_0 + x][bid_1 * bdim_1 + y]$, respectively. Since we only consider the abstract representation for the values, the abstract closure functions for the shared variables a and b are $\lambda(x, y)[(\hat{bid}_0 * \hat{bdim}_0 + x), (\hat{l}_{ib} * \hat{bdim}_0 + y)]$ and $\lambda(x, y)[(\hat{l}_{ib} * \hat{bdim}_0 + x), (\hat{bid}_1 * \hat{bdim}_1 + y)]$, respectively. Note, we only track the block-size dependence of global memory indices as a function of the shared array indices in the abstract closure functions. Also, the program assumes that the thread-block dimensions are identical, i.e. bdim0 = bdim1 and they can be used interchangeably.

We next initialize another accumulator c that accumulates the data for the multiplication of blocks in a and b. We note that the _syncthreads_ operation, before we initialize shared variable c, is used to synchronize threads so that all data is loaded in a and b before any use in computation for c. This is to prevent data-races which is orthogonal to block-size independence. We therefore focus on initialization of variable c. We note that the variable c in initialized in loop with iterator i, and the initialization path condition for c consists of the loop condition for iterator i, which corresponds to $\hat{l}_{ib}$, and therefore, $\hat{\pi}_{\text{init}}^c = \{\hat{l}_{ib}\}$. Next we begin a loop at thread-level, so the iterator j is initialized as $\hat{l}_{it}$. We now accumulate the product of data in a and b to c. The product indexes both a and b using thread-level indicies. First the access to a[tid0][j] can be expanded as $\lambda(x, y)[(\hat{bid}_0 * \hat{bdim}_0 + x), (\hat{l}_{ib} * \hat{bdim}_0 + y)](x \mapsto \hat{tid}_0, y \mapsto \hat{l}_{it}) = [(\hat{bid}_0 * \hat{bdim}_0 + \hat{tid}*0), (\hat{l}*{ib} * \hat{bdim}*0 + \hat{l}*{it})]$. Both resolved indices to access are block-size independent. i.e. $(\hat{bid}*0 * \hat{bdim}*0 + \hat{tid}*0)$ is the global id for the thread, while $\hat{l}*{ib} * \hat{bdim}*0 + \hat{l}*{it}$ represents a global iterator that iterates over global ids of all threads in the grid (which is independent of block-size). Therefore the access is not impacted by modification in block-size. Also, the path condition for the accumulation statement $\hat{\pi}*{\text{acc}}^c = \{\hat{l}*{ib}, \hat{l}_{it}\}$ forms a pair of matching abstract values and is block-size independent. We note that the initialization of c is in a block-size dependent loop nest, however the accumulated value in c is used for accumulation in C. Finally, the global accumulator C accumulates the value in local accumulator c which leads to an overall block-size independent value for the accumulation. The detailed trace on the abstract analysis is shown in Figure 3.

> 1 Note the path condition is represented as a set of abstract values of conditionals, where we elide all block-size independent values and any matching pairs of block-level and thread-level loop iterators, to emphasize on factors that contribute to block-size dependence.

## 4.5 Correctness

We next reason about the correctness of the block-size independence analysis. The key to the analysis is associating functions with shared memory variables to ensure that there is one-to-one mapping from access to shared variable to the corresponding global variable that was used to write to the shared memory variable. We show the correctness via following Lemmas.

**Lemma 1.** The closure associated with a shared memory write correctly abstracts the value of the shared variables.

Proof Sketch The proof follows from the fact that shared variables are initially uninitialized and only initialized from global data provided as input to the program. We can build a closure that maps the block-size dependence of data written in shared memory to block-size dependence of the data in global memory. When the shared memory variable is accessed again, the access is translated to the global memory access that initialized the shared memory variable in the first place. We note that the closure (or the anonymous function) can be instantiated to obtain the access to global memory (simulated). Since global variables contain block-size independent data, we only track the abstract values for the accessed global memory locations while initializing the shared memory closures, which are later instantiated to check the block-size dependence of the access. Note, we assume the path condition for the shared memory read is identical or more restrictive than the shared memory write, so that the data accessed is always initialized by a prior write (and a unique write). This can be established via an orthogonal analysis.

$$\hat{\pi}^{C}_{\text{init}} = \{c\}$$
$$\hat{\sigma}(i) = \hat{lib} * \hat{bdim}$$
$$\hat{\sigma}(a) = \lambda(x, y).[\hat{bid}_0 * \hat{bdim} + x][\hat{lib} * \hat{bdim} + y]$$
$$\hat{\sigma}(b) = \lambda(x, y).[\hat{lib} * \hat{bdim} + x][\hat{bid}_1 * \hat{bdim} + y]$$
$$\hat{\pi}^{c}_{\text{init}} = \{\hat{lib}\}$$
$$\hat{\sigma}(j) = \hat{lit}$$
$$\hat{\sigma}(a[tid_0][j]) = \lambda(x, y).[\hat{bid}_0 * \hat{bdim}_0 + x][\hat{lib} * \hat{bdim}_0 + y](x \mapsto \hat{\sigma}(tid_0), y \mapsto \hat{\sigma}(j)]$$
$$= \lambda(x, y).[\hat{bid}_0 * \hat{bdim}_0 + x][\hat{lib} * \hat{bdim}_0 + y](x \mapsto \hat{tid}_0, y \mapsto \hat{lit}]$$
$$= [\hat{bid}_0 * \hat{bdim} + \hat{tid}_0][\hat{lib} * \hat{bdim} + \hat{lit}]$$
$$= [c][c] = c$$
$$\hat{\sigma}(b[j][tid_1]) = \lambda(x, y).[\hat{lib} * \hat{bdim} + x][\hat{bid}_1 * \hat{bdim} + y](x \mapsto \hat{lit}, y \mapsto \hat{tid}_1]$$
$$= [\hat{lib} * \hat{bdim} + \hat{lit}][\hat{bid}_1 * \hat{bdim} + \hat{tid}_1]$$
$$= [c][c] = c$$
$$\hat{\pi}^{c}_{\text{acc}} = \{\hat{lib}, \hat{lit}\} = c$$
$$\hat{\sigma}(c) = (\hat{\sigma}(a[tid_0][j] * \hat{\sigma}(b[j][tid_1]), \hat{\pi}^{c}_{\text{init}}, \hat{\pi}^{c}_{\text{acc}})$$
$$= (c, \{\hat{lib}\}, c)$$
$$\hat{\pi}^{C}_{\text{acc}} = \{\hat{lib}\}$$
$$\hat{\sigma}(C) = (\hat{\sigma}(c), \hat{\pi}^{C}_{\text{init}}, \hat{\pi}^{C}_{\text{acc}}))$$
$$= ((c, \{\hat{lib}\}, c), c, \{\hat{lib}\})$$
$$= c$$

**Fig. 3.** Analysis for block-size independence of program in Figure 2. Note that the program assumes bdim0 = bdim1 = bdim. These are used interchangeably. The abstract state that tracks the values of variables across threads for block-size independence is given by $\hat{\sigma}$, while the path condition for a specific statement is given by $\hat{\pi}$.

**Lemma 2.** A loop-nest consisting of a block-level iterator (that iterates over all blocks in the thread-grid) and a thread-level iterator (that iterates over all threads in the block) is block-size independent.

Proof Sketch A loop nest that consists of a block-level iterator and a thread-level iterator iterates over global ids of all threads within the thread-grid. The first block-level iterator iterates over all blocks in the grid. The second thread-level iterator iterates over all threads within the block. So, cumulatively, the two loops together iterate over all the threads within the grid. When the thread-grid configuration for block-size is modified, the total number of threads remain unmodified and the global ids remain unchanged, hence the iteration space remains identical. Therefore, the loop nest is block-size independent.

**Lemma 3.** An accumulator variable that is either

(a) initialized in a block-size independent loop and accumulates values in a block-size independent loop, where the accumulated value is block-size independent, or (b) initialized in a block-size independent loop and accumulates values in a block-size dependent loop, where the accumulated value is value of another accumulator that conjoins with the current accumulator, can be shown to be block-size independent.

Proof Sketch It is trivial to show that the value of an accumulator is block-size independent if it is both initialized in a block-size independent loop, and also accumulates a block-size independent value in a block-size independent loop. That is because block-size does not impact the accumulation in the variable. For second scenario, where the current accumulator is conjoined with another accumulator, we show that the cumulative accumulation is performed in block-size independent loop nest. We can replace the conjoining accumulator with direct accumulation of the value in the first accumulator, to show that overall accumulation is block-size independent. Note that the initialization of the conjoining operator should be a block-size independent value that can be elided when we replace the conjoining accumulator with the first accumulator.

**Theorem 1.** A program is block-size independent if the analysis determines the program to be block-size independent.

Proof Sketch The analysis shows block-size independence by ensuring that all global writes are block-size independent. A global write is block-size independent, if the accessed location and the data written are block-size independent. Also, the path condition under which the write is executed is block-size independent. To ensure that the accessed location and data written are independent, we perform a data-flow analysis, where we track the flow of block-size dependent constants through scalars. Shared memory data is checked by representing them via closures which can be instantiated to check for block-size dependence. The closures associated with shared memory variables provide a thread-independent way of mapping data in shared memory to global memory data which helps reason about the block-size independence. Further during accumulations, we can ensure that the accumulation is independent of block-size by careful reasoning about the initialization and accumulation. Finally, we ensure that the path condition under which the write is executed is also independent by ensuring that the write is executed within block-size independent conditionals or loop nests that consist of a block-level iterator conjoined with a thread-level iterator.

## 5 Evaluation

We evaluate the proposed approach via manual analysis of benchmarks from the Rodinia benchmark suite [4] and the Nvidia CUDA SDK 8.0 [12]. The Rodinia benchmark suite consists of benchmarks from various fields like medical imaging, tensor computations etc and is widely used for research evaluation. The Nvidia CUDA SDK provides libraries that are used by developers to implement common functionality on GPUs. We manually analyze a few non-trivial kernels in the benchmarks from the two suites that are either block-size independent or can be trivially made block-size independent. These benchmarks leverage shared memory to optimize performance of the program. They however require careful reasoning for block-size independence which is feasible using the techniques presented in this paper.

Matrix Multiplication (Nvidia CUDA SDK 8.0: category 0_Simple) This is direct implementation of the matrix multiplication shown in Figure 2, and is similarly reasoned for block-size independence. We note that the block-level loop (shown with iterator i in Figure 2) is implemented indirectly, so annotation on the loop might be required to identify that it is a block-level iterator.

NBody (Nvidia CUDA SDK 8.0: category: 5_Simulations) This kernel implements N-Body simulation. It leverages a shared memory array, sharedPos, that is initialized from a global variable, positions, in a block-level loop and later accessed via a thread-level iterator. The snippet of code is shown below:

```
// ∗∗∗Block−l e v e l loop ∗∗∗
for ( int t i l e = 0; t i l e < numTiles ; t i l e ++) {
sharedPos [ threadIdx . x ] = p o s i t i o n s [ t i l e ∗blockDim . x + threadIdx . x ] ;
__syncthreads ( ) ;
// ∗∗∗Thread−l e v e l loop ∗∗∗
for (unsigned int counter = 0; counter < blockDim . x ; counter++) {
acc = bodyBodyInteraction<T>( acc , bodyPos , sharedPos [ counter ] ) ;
}
__syncthreads ( ) ;
}
```

Here, we first initialize the abstract value for sharedPos as an closure function $\lambda(x).(\hat{lib} * \hat{bdim0} + x)$. Note the block-size in first dimension is represented by blockDim.x. Next, in the thread-level loop, we instantiate the function with abstract value for the thread-level iterator in the access sharedPos[counter] as $\lambda(x).(\hat{lib} * \hat{bdim0} + x)(x \mapsto \hat{lit}) = \hat{lib} * \hat{bdim0} + \hat{lit}$. The latter expression iterates over global ids of all threads within the thread-grid and is therefore block-size independent. We note that it was slightly non-trivial to identify that the first loop is a block-level loop, since the loop bound numTiles is initialized outside the kernel in the instantiation of the kernel in CPU code. This can be trivially fixed by sending the global number of tiles or annotating the loop as block-level.

Particles (Nvidia CUDA SDK 8.0: category 5_Simulations) This kernel again initializes a shared memory array, namely sharedHash, that is initialized from global memory variable gridParticleHash and accessed later for a global write. The reasoning for the kernel follows similarly. The initialization is shown in the code snippet:

```
// index = blockDim . x∗blockIdx . x + threadIdx . x .
i f ( index < numParticles ) {
hash = gridParticleHash [ index ] ;
sharedHash [ threadIdx . x+1] = hash ;
i f ( index > 0 && threadIdx . x == 0) {
sharedHash [ 0 ] = gridParticleHash [ index −1];
}
}
```

The shared memory array sharedHash is mapped to the anonymous function

$$\lambda(x).(\hat{bdim0} * \hat{bid0} + x),$$

where x is always greater than 0. Note, that this is not directly constructed, since the index to the shared memory access to sharedHash is non-trivial (threadIdx.x + 1) and the path-condition for assignment to thread 0 is block-size dependent (index > 0 & threadIdx.x == 0). The shared memory variable is used in a global access to cellEnd at sharedHash[tid0]. We can show that this resolves to a block-size independent access. The accessed location sharedHash[tid0] resolves to $\lambda(x).(\hat{bdim0} * \hat{bid0} + x)(x \mapsto \hat{tid0}) = \hat{bid0} * \hat{bdim0} + \hat{tid0}$, which is block-size independent. Hence the access to cellEnd with the resolved shared memory value is block-size independent.

SRAD_v2 (Rodinia) This benchmark is an optimization to another benchmark SRAD_v1 that leverages shared memory to improve performance. Here each thread is mapped to a unique cell in the matrix, and each thread leverages the neighborhood cells to compute the desired result. A temporary array is initialized within each block to store data in shared memory with the data from global memory. This array is accessed while computing values of cells by the threads from the block and especially to access neighborhood cached data. The computation for cells in the interior of the block can be easily shown to be block-size independent. The computation on the boundary of the block uses a separate array to obtain the neighbor values. For example, the array tempw is initialized as follows:

```
tempw[tid1][tid0] = Jcuda[cols ∗ (bdim1 ∗ bid1 + tid1) + bdim0 ∗ bid0 − 1]
```

We instantiate a closure function for tempw: $\lambda(x, y).(cols * (\hat{bdim1} * \hat{bid1} + x) + \hat{bdim0} * \hat{bid0})$. This array is accessed by indexing with (tid1, tid0). During the access, the closure is instantiated as follows: $\lambda(x, y).(cols * (\hat{bdim1} * \hat{bid1} + x) + \hat{bdim0} * \hat{bid0})(x \mapsto \hat{tid1}, y \mapsto \hat{tid0})$. This is equivalent to $(cols * (\hat{bdim1} * \hat{bid1} + \hat{tid1}) + \hat{bdim0} * \hat{bid0})$. Note that the first expression in the sum is block-size independent, since cols is also block-size independent. We observe that this array is only accessed by threads on the boundary where tid0 = 0, which makes it a special case. In particular, adding tid0 to this expression is a no-op (since it is accessed by threads where the value is 0), and the access can be trivially shown to be block-size independent by slight modification of the access as below.

```
tempw[tid1][tid0] = Jcuda[cols ∗ (bdim1 ∗ bid1 + tid1) + bdim0 ∗ bid0 + tid0 − 1]
```

Also, the kernel uses a constant BLOCK_SIZE to represent the block-size in the two dimensions of the thread-grid, which could be instead represented via thread-specific constants for block-size. Overall, even without these modifications, the kernel can be shown to be block-size independent.

We further observed a large number of benchmarks mapped a thread to the computation of multiple elements in the output, which led to non-trivial mapping from thread-id to the accessed location in both shared and global memory accesses. For example, the benchmark ConvolutionSeperable (Nvidia CUDA SDK 8.0: category 3_Imaging) mapped each thread along the first dimension to computation of multiple values in that dimension. The shared memory access is defined as:

$$s[tid1][tid0 + i * bdim0] = \ldots,$$

where i is the iterator that iterates upon the number of elements that are computed by each thread. This computation occurs often but is non-trivial to prove block-size independent. The scaling of the index with the number of elements processed per thread does not impact the behavior of an individual thread, except change the set of elements that are computed by each thread, and computation is block-size independent. We can address this by increasing the number of blocks to reduce the number of elements processed by each thread which would simplify the code and allow simpler reasoning for correctness and block-size independence.

We have shown the correctness of four benchmarks (1 from Rodinia, 3 from Nvidia CUDA SDK 8.0) and how our approach to block-size independence is applicable. We have evidence that shared memory is often used to cache data from global memory to expedite the subsequent computation, where representing the shared memory data statically via closures (or symbolic functions) can be useful. Further, block-level and thread-level loops are often used to iterate over data in shared memory and to iterate over the threads across the grid which can be shown to be block-size independent. Proving block-size independence for these kernels allows direct auto-tuning and reasoning about the correctness when the block-size parameter is tuned for performance.

## 6 Related Work

We now discuss some related work where similar analysis is used to prove correctness of GPU programs or transform program for optimized performance. Kim et al [5] propose a compiler transformation that throttles the number of threads scheduled per core to improve performance by leveraging per-thread cache reuse in the face of excessive memory contention between threads. Luz et al [10] propose a structural testing paradigm for CUDA programming model. CUDA is a popular language for programming GPU (that leverages similar constructs as proposed in the paper). The approach leverages static and dynamic analysis of control flow and data flow information in the parallel control flow graph (PCFG) representation of GPU programs, to identify programming faults not found by traditional testing approaches. Muller and Hoffmann [11] present an extensive model for analyzing the performance of GPU kernels accounting for various well-known performance issues in GPU programs. Finally, Liew et al [9] present a sound and partially complete static analysis for data-race detection in GPU programs that extracts memory access protocols from GPU programs and analyzes the protocols for data-race detection.

There has been extensive work on GPU verification that laid the foundation of GPU program analysis: GKLEE [8] extends KLEE symbolic execution engine for analyzing GPU programs, GPU-Verify [3] leverages predicated execution semantics to reason about the program for data-races, and PUG [7] abstracts GPU programs with two symbolic threads that are used to analyze the program for data-races.

Numerous compile-time/hardware approaches have been presented to identify performance bugs at runtime and optimize program execution including: CCWS [14] (cache-conscious wavefront scheduling) observes cache usage by threads and schedules warps to reduce cache contention, Halide [13] presents a DSL to specify image computations which are automatically checked and mapped to GPU variants for compute-acceleration, and Pluto+ [1] supports polyhedral representation of kernels in LLVM [6] that is automatically transformed for improved performance. These approaches automatically generate optimized code or improve performance at runtime. These approaches are orthogonal to manual optimization and hence analysis for block-size independence, however manual optimization is still used extensively where our approach is relevant.

## 7 Conclusion

Block-size independence is an essential property for tuning block-size or the number of blocks per thread in a GPU program that allows improved performance across GPU architectures. This paper presents a general analysis technique for block-size independence that enables analysis of GPU programs that leverage sharing of data between threads via shared memory to improve performance. The analysis relies on defining closures that map data in shared memory spaces to global memory (via simulation) and tracking block-size dependence through loop iterators and accumulations. We present manual analysis on three benchmarks from NVIDIA CUDA SDK 8.0 and a benchmark from Rodidia benchmark suite where block-size independence can be asserted with minor modification of the kernels.

## 8 Acknowledgements

This work has not been funded by any organization or institution. The work has been carried out through self-funding and all credit for the work belongs to the authors.

Ethics and Consent to Participate declarations: not applicable

## References

1. Acharya, A., Bondhugula, U.: Pluto+: Near-complete modeling of affine transformations for parallelism and locality. ACM SIGPLAN Notices **50** (8), 54–64 (2015)

2. Alur, R., Devietti, J., Singhania, N.: Block-size independence for GPU programs. In: International Static Analysis Symposium. pp. 107–126. Springer (2018)

3. Betts, A., Chong, N., Donaldson, A., Qadeer, S., Thomson, P.: GPUVerify: a verifier for GPU kernels. In: Proceedings of the ACM international conference on Object oriented programming systems languages and applications. pp. 113–132 (2012)

4. Che, S., Boyer, M., Meng, J., Tarjan, D., Sheaffer, J.W., Lee, S.H., Skadron, K.: Rodinia: A benchmark suite for heterogeneous computing. In: 2009 IEEE international symposium on workload characterization (IISWC). pp. 44–54. Ieee (2009)

5. Kim, H., Hong, S., Lee, H., Seo, E., Han, H.: Compiler-assisted GPU thread throttling for reduced cache contention. In: Proceedings of the 48th International Conference on Parallel Processing. pp. 1–10 (2019)

6. Lattner, C., Adve, V.: LLVM: A compilation framework for lifelong program analysis & transformation. In: International symposium on code generation and optimization, 2004. CGO 2004. pp. 75–86. IEEE (2004)

7. Li, G., Gopalakrishnan, G.: Scalable SMT-based verification of GPU kernel functions. In: Proceedings of the eighteenth ACM SIGSOFT international symposium on Foundations of software engineering. pp. 187–196 (2010)

8. Li, G., Li, P., Sawaya, G., Gopalakrishnan, G., Ghosh, I., Rajan, S.P.: GKLEE: concolic verification and test generation for GPUs. In: Proceedings of the 17th ACM SIGPLAN symposium on Principles and Practice of Parallel Programming. pp. 215–224 (2012)

9. Liew, D., Cogumbreiro, T., Lange, J.: Sound and partially-complete static analysis of data-races in GPU programs. Proceedings of the ACM on Programming Languages **8** (OOPSLA2), 2434–2461 (2024)

10. Luz, H.J., Souza, P.S., Souza, S.R.: Structural testing for CUDA programming model. Concurrency and Computation: Practice and Experience **36** (14), e8105 (2024)

11. Muller, S.K., Hoffmann, J.: Modeling and analyzing evaluation cost of CUDA kernels. Proceedings of the ACM on Programming Languages **5** (POPL), 1–31 (2021)

12. Https://developer.nvidia.com/cuda-80-ga2-download-archive

13. Ragan-Kelley, J., Barnes, C., Adams, A., Paris, S., Durand, F., Amarasinghe, S.: Halide: a language and compiler for optimizing parallelism, locality, and recomputation in image processing pipelines. Acm Sigplan Notices **48** (6), 519–530 (2013)

14. Rogers, T.G., O’Connor, M., Aamodt, T.M.: Cache-conscious wavefront scheduling. In: 2012 45th Annual IEEE/ACM International Symposium on Microarchitecture. pp. 72–83. IEEE (2012)
