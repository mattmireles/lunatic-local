# Towards an Accurate GPU Data Race Detector

> **Paper metadata**
>
> - **Authors:** Ajay Nayak, Anubhab Ghosh, Arkaprava Basu
> - **Published:** 2026-04-02
> - **Venue:** arXiv (no publication venue in its registry records)
> - **Identifier:** `arXiv:2604.02106v2`
> - **Source URL:** https://arxiv.org/abs/2604.02106v2
> - **Edition:** arxiv:2604.02106v2
> - **Ingest source:** `README/Papers/pdfs/2026-nayak-towards-accurate-gpu-data-race-detector.pdf`
> - **PDF SHA-256:** `b6711f888c2b6d1a2d1dc4f77307f4414fc6a5acbd4ca3ceb11564f53f87b84a`
> - **Evidence Digest:** `be38ff4cf4b78f0aabe24e1f11c2c8b0b43379e5b257a45cf3e8cba026235836`
> - **Ingested:** 2027-01-01
> - **Transcription method:** pymupdf4llm + clean-pdf-http.py (accounts/fireworks/routers/deepseek-v4p1-flash-1214-ultrafast, gated by check-cleanup.py)

## Related repository material

- **Papers:** [TensorRace: Verifying Data-Race Freedom of Modern GPU Kernels](./2026-yang-tensorrace-verifying-data-race-freedom-modern.md) — cites this paper (arXiv:2604.02106)

- **Plan & brief:** [Plan 002 — Verification pipeline](../Plans/002-verification-pipeline-and-ergonomics-plan.md) · [Research brief](../Guides/.briefs/inference-verification-methodology-find-papers-brief.md) — this search collected the paper for its kernel, scheduler or measurement verification method.

---

# Towards an Accurate GPU Data Race Detector

Ajay Nayak _Indian Institute of Science_

Anubhab Ghosh _Indian Institute of Science_

Arkaprava Basu _Indian Institute of Science_

## Abstract

Data races in GPU programs pose a threat to the reliability of GPU-accelerated software stacks. Prior works proposed various dynamic (runtime) and static (compile-time) techniques to detect races in GPU programs. However, dynamic techniques often miss critical races, as they require the races to manifest during testing. While static ones can catch such races, they often generate numerous false alarms by conservatively assuming values of variables/parameters that cannot ever occur during any execution of the program.

We make a key observation that the host (CPU) code that launches GPU kernels contains crucial semantic information about the values that the GPU kernel’s parameters can take during execution. Harnessing this hitherto overlooked information helps accurately detect data races in GPU kernel code. We create HGRD, a new state-of-the-art static analysis technique that performs a holistic analysis of _both_ CPU and GPU code to accurately detect a broad set of true races while minimizing false alarms. While SOTA dynamic techniques, such as iGUARD, miss many true races, HGRD misses none. On the other hand, static techniques such as GPUVerify and FaialAA raise tens of false alarms, where HGRD raises none.

## 1 Introduction

Modern software, from AI and HPC to graph processing, relies on Graphics Processing Units (GPUs) for its primary computing needs [2, 19, 42]. Consequently, bugs (errors) in GPU-accelerated programs can significantly impact the reliability of a large section of today’s software ecosystem.

Data races in GPU programs (kernels) pose a critical threat to the reliability of GPU-accelerated programs [16, 24, 56]. These are synchronization bugs that occur when two or more threads access shared data with at least one of them writing it, and the accesses are not separated by synchronization. Races may manifest _only_ under specific inputs and/or under certain non-deterministic events (_e.g.,_ order of loads and stores).

Even when a data race exists in a buggy program, it _may not_ manifest in many or most of its executions, and thus can escape software testing. However, when races manifest in software during deployment, it can crash the program or produce erroneous results [36, 54, 55, 57].

Detecting data races in GPU programs is challenging due to their massive parallelism, hierarchical programming, and a synchronization model that is unique to GPUs [24, 25]. Thus, several recent research works have proposed various techniques to detect races in GPU programs [11, 16, 20, 24, 25, 30–32, 47, 56, 58, 59]. These broadly fall into two categories: **1** dynamic techniques that trace memory and synchronization accesses _at runtime_ to report races [16, 20, 22, 24, 25, 47], and **2** static ones that report races through source code analysis while _compiling_ the GPU program [6, 9, 11, 30, 53]. However, both suffer from critical shortcomings in their current incarnations.

Dynamic tools can detect races during an execution of a program _only if the races manifest during that execution_ [17, 50]. They can _fail_ to detect races even if race(s) exist in a program and are fundamentally prone to miss races that manifest infrequently. Unfortunately, such races are more likely to escape testing and pose a critical reliability threat to software in deployment. In addition, these tools must trace memory accesses and synchronization operations during execution, adding significant runtime (_e.g.,_ 60× for iGUARD [24]) and memory overheads (_e.g.,_ at least 4× for iGUARD). Such overheads prevent them from deployment in production, limiting their usefulness to smaller programs with limited inputs.

In contrast, static (compile-time) analysis of source code can detect the presence of data races that may _not_ have been manifested in any execution yet [6, 11]. It can catch infrequently manifesting critical races. Unfortunately, these techniques are prone to reporting false positives, _i.e.,_ false alarms of races when none exist.

In the absence of runtime information on concrete values of the program’s variables and parameters, static techniques must analyze programs considering _all possible_ values the variables (parameters) can assume during any execution. Unfortunately, it is common to conservatively consider values of a program’s variables/parameters that can _never_ occur in any execution in practice. As a consequence, they report false positives. The usefulness of a race detector quickly diminishes with an increasing propensity to report false positives. Thus, a key challenge is to accurately estimate the set of possible values of variables and parameters – the primary focus of this work.

**_A case for host code guided GPU race detection_:** Our key insight is that crucial _semantic information_ about the values that the variables and parameters in a GPU kernel can assume during execution is often _embedded in the associated host (CPU) code_. A GPU-accelerated program consists of one or more GPU kernels and the host code which allocates memory for data structures, sets the arguments to pass to the kernels, specifies the number of GPU threads (thread grid dimension) to spawn, and launches the kernels.

In hindsight, it is no surprise that valuable information can be gleaned from the host code to _accurately_ detect races in GPU kernels. An accurate race detector must report true races and minimize false positives. Unfortunately, existing static techniques are myopic, _i.e.,_ they analyze _only_ the GPU kernels to detect races in them. We discovered _five classes_ of semantic information in the host code of real-world programs that can help accurately detect races:

**1** Programmers often embed constraints on the kernel parameters as ‘asserts’ in the host code. For example, programs from Kaldi [49], a popular toolkit for speech recognition, launch certain GPU kernels only for square matrices (_i.e.,_ the number of rows and columns are equal). Ignoring this information could make static analysis techniques report potential races in the GPU kernel. However, such a race can _never_ happen in _any execution_ of the program.

**2** At times, the host code launches GPU kernels with _one_ group of related GPU threads (threadblock in CUDA) for certain computations. For example, while performing a parallel reduction [45] for a large array over multiple rounds in a hierarchical fashion, a single threadblock is tasked with computing the final result in the _last_ round. Ignoring this information in the host code would lead to _false alarms_ that threads from concurrent threadblocks can race.

**3** We observed that different kernel parameters can be semantically related. For example, it is typical for host code to set the number of GPU threads (thread grid dimension) based on the dimensions of an input image or matrix that the kernel would compute. Such relationships among seemingly independent parameters are _not_ discernible by analyzing the kernel code but are easily fathomable from the host code.

**4** The range of values that a kernel parameter may assume can be limited by a loop (_e.g.,_ for) iterator variable in the host code. For example, it is typical for the host code to iteratively launch a kernel to compute on distinct parts (offsets) of a large matrix or image. The offset parameter passed to the kernel is limited by the bounds of the loop iterator variable in the host code (_e.g.,_ the dimension of the matrix it must process).

**5** Often, the variables passed to kernels during launch are _also_ used to determine the size of data structures (memory allocations). For example, the host code typically sets the sizes based on the problem (_e.g.,_ input matrix size). The variables that set the size _must_ have a _positive_ value. These variable(s) are often passed as kernel parameter(s) to bound the computations in the kernel code. The values of such parameters are _implicitly_ limited to only positive values due to their use in sizing memory allocations.

**_Key observation_:** _We identified five classes of semantic information embedded in the_ _<u>host code</u> that limit the set of values that variables in the kernel code can assume during any execution. It is imperative to leverage this knowledge to accurately detect data races in GPU kernels_.

**_Broadening the ambit of race detection_:** Further, we observe that existing static analyses cannot detect data races due to advanced synchronization features in GPUs, _e.g.,_ intrawarp races (Section 2). Many are oblivious to fine-grain acquire-release synchronization (_e.g.,_ GPUVerify [6], FaialAA [34]) and/or require invasive rewriting of programs (_e.g.,_ GPUMC [9]). These fundamental shortcomings limit the usefulness of existing techniques, especially with the growing use of fine-grain synchronization for improving utilization [25, 41]. A deeper analysis of the kernel code can circumvent these limitations. For example, it is possible to accurately detect races in the presence of lock acquire/release by relating the acquire-release to the data accesses that it intend to guard.

**_HGRD_:** We create a new state-of-the-art static analysis tool called HGRD (Host code <u>Guided GPU Race Detector) to de-</u> tect data races in GPU kernels. It is the _first to leverage a holistic analysis of host (CPU) and kernel (GPU) code to accurately detect true races while minimizing false positives._ It also broadens the ambit of types of races detected in GPU kernels by current static techniques. It detects intra-warp data races and races in the presence of acquire-release synchronization. Being a static technique, it is _not_ limited by the shortcomings of dynamic techniques, _i.e.,_ it reliably catches hard-to-find data races that manifest infrequently and adds no runtime overheads.

On a diverse set of 22 GPU-accelerated programs [6, 10, 18, 23, 45, 49], HGRD accurately detected fifteen true data races _without_ any false positives. Dynamic analysis tools like iGUARD [24] failed to detect nine races as they did not manifest during execution. On the other hand, up to _∼_ 79% of the reported races by static analysis tools like GPUVerify [6] and FaialAA [34] were false positives.

**<u>Contributions:</u>** HGRD is the new state-of-the-art for detecting data races in GPU-accelerated programs that uses static analysis. It makes two primary contributions: **1** It is the first to demonstrate the need to analyze host code to glean crucial semantic information for accurate race detection in the GPU kernel code. **2** It broadens the types of fine-grain data races, _e.g.,_ intra-warp race, that no current static analysis detects.

## 2 Background

To support thousands of concurrent threads, GPU hardware resources are organized in a hierarchy. The basic execution block on GPUs is a Streaming Multiprocessor (SM) consisting of multiple Single Instruction Multiple Data (SIMD) units and a scratchpad (shared memory). SIMD units have multiple execution lanes ( _e.g.,_ 32) that execute the same instruction on different data items in parallel. Threads executing on the same SM can efficiently communicate via the SM’s scratchpad, which is typically tens of KBs in size. All GPU threads can access and communicate via the global memory, which consists of the GPU’s onboard GDDR or HBM memory. It is typically tens to a couple of hundreds of GBs in size.

The GPU programming model mimics the underlying hardware, with the smallest unit of execution being a thread that occupies a single SIMD lane. A group of threads ( _e.g.,_ 32) form a warp that can be scheduled on a SIMD unit and typically executes in lockstep. A threadblock is a collection of warps that reside on the _same_ SM and can communicate among themselves via shared memory. A grid consists of all the threadblocks used to execute a GPU kernel.

_•_ **GPU kernel launch and kernel parameters:** GPU-accelerated programs consist of GPU kernels that execute on the GPU, and a CPU program (host code) responsible for the overall execution, including launching these GPU kernels.

The GPU kernel contains instructions that _each_ GPU thread should execute, while the host code launches the kernel with thousands of such GPU threads (called a thread grid). The host code sets up thread grid dimensions using 3-dimensional built-in variables gridDim and blockDim. Dimensions from these variables are accessed by the x, y, and z axes. The host code specifies sizes of the thread grid (through gridDim) and the threadblock (through blockDim) while launching a GPU kernel for execution. For example, launching a kernel with gridDim.x as 2, and blockDim.x as 128 creates a thread grid with 2 threadblocks, each with 128 threads, _i.e.,_ a total of 256 GPU threads.

Each thread in the launched grid has corresponding 3D built-in variables threadIdx and blockIdx with x, y, and z axes. A thread is uniquely identified using the values of these variables. For example, in a 1-dimensional grid (y and z dimensions of gridDim and blockDim is 1), a threadblock is uniquely identified by the value of its blockIdx.x. The value of ‘blockDim.x * blockIdx.x + threadIdx.x’ uniquely identifies a thread. This method to identify threads and threadblocks can be extended to 2 and 3-dimensional grids.

The host code is also responsible for allocating memory ( _e.g.,_ using cudaMalloc) and setting up kernel arguments. This includes pointers to data structures and scalar values.

_•_ **Synchronizations:** Traditionally, GPU programs relied on bulk-synchronous parallelism. For example, a block barrier (syncthreads) synchronizes all threads of a threadblock. However, emerging programs ( _e.g.,_ graph processing) require fine-grain synchronization using fences and atomic operations. A fence ( _e.g.,_ threadfence) ensures that the calling thread is blocked until its writes are visible to other threads. Atomic operations ( _e.g.,_ atomicCAS) perform read-modify-write updates on an address. These primitives allow programmers to build acquire-release synchronization patterns ( _e.g.,_ locks). An acquire consists of an atomicCAS followed by a fence, while a release consists of a fence followed by an atomicExch [44].

Traditionally, threads within a warp executed in lockstep, _i.e.,_ there is an implicit barrier across threads of a warp after every instruction. However, since NVIDIA’s Volta architecture, a hardware feature called Independent Thread Scheduling can cause threads in a warp to diverge from their lockstep [46]. This feature was introduced to avoid possible deadlocks due to the lockstep execution in programs that use fine-grain locking. CUDA also introduced warp barrier (syncwarp) for programmers to synchronize threads within a warp when needed [46].

_•_ **Data races on GPUs:** A data race occurs when memory accesses from two threads alias to the same address, at least one is a write, and they are not synchronized. Data races on GPUs can occur in shared (among threads of a threadblock) and/or global memory (across any thread on the GPU).

Many prior works efficiently detect races that occur within the threads of a threadblock via the shared memory [8, 43, 58, 59]. However, they ignore the races that can occur across all the threads on the GPU via the global memory. Thus, we focus on the challenging global memory races due to the sheer scale ( _e.g.,_ number of threads involved, size of the global memory) at which they can occur.

**_Types of data races in GPU kernels_ :** Three types of races can occur in global memory: inter-, intra-threadblock, and intra-warp. An inter-threadblock race occurs when the threads involved belong to different threadblocks. An intra-threadblock race occurs when the threads involved belong to the same threadblock but different warps. Finally, an intra-warp race occurs when the threads involved belong to the same warp.

## 3 Prior Works and HGRD’s Goals

Prior works have proposed both dynamic (runtime) and static (compile-time) techniques to detect races in GPU programs. We discuss the primary challenges in these techniques to put the goals of our work in the right context.

**_Dynamic analysis_ :** Prior works [16, 22, 24, 47] have used instrumentation based methods to detect races at runtime, _i.e.,_ dynamic analysis. A key advantage of this technique is that it reports only true races, _i.e.,_ no false positives. However, its fundamental limitation is that it _reports races only if they manifest during execution_ . State-of-the-art dynamic techniques [22, 24] fail to report races in programs with true races, _i.e.,_ false negatives (Section 7.1). This limits the usefulness of race detectors since most hard-to-find races manifest infrequently. Furthermore, dynamic analysis incurs significant runtime overhead (up to 60 _×_ for iGUARD [24]) and memory overhead (at least 4 _×_ for iGUARD).

**Figure 2:** Host code setting thread grid dimensions.

**Figure 1:** Asserts in host code limiting kernel variable values.

**_Static analysis_ :** Prior works [6, 9, 11, 30, 34] have proposed analyzing source code to detect races without executing the program, _i.e.,_ static analysis. The primary advantage of this technique is that it can detect races that are _yet to manifest_ during execution ( _e.g.,_ testing). This attribute is highly desirable for detecting races as such bugs manifest under specific inputs and/or non-deterministic ordering of memory events [17, 50]. Additionally, they do not incur runtime overheads.

However, static analysis must consider all possible input values a program _may_ witness during execution. Thus, a key limitation is their _propensity to report false positives_ . It occurs due to the conservative estimation of variable values that can never happen in any execution. A race detector that raises many false positives loses its worth. Existing techniques also miss different types of races ( _e.g.,_ intra-warp races [9, 30, 34], or are oblivious to acquire-release synchronization [6, 34]). **<u>Goals:</u>** Our goal is to _accurately_ detect data races in GPU kernels using static (compile-time) analysis. An accurate race detector captures true races and must minimize/eliminate false positives. Further, we aim to detect a broad range of races, _i.e.,_ intra-, inter-threadblock, intra-warp, and be aware of acquire-release synchronization. In short, we strive to bring the best of both dynamic ( _e.g.,_ no false positives) and static ( _e.g.,_ detect infrequently manifesting races) analysis techniques.

## 4 A Case for Host Code Guided Race Detection

We make a key observation that crucial semantic information about the values that a kernel’s parameters can assume during its execution is often _embedded in the host code_ . GPU kernels do not execute in isolation – the host (CPU) code allocates memory for the kernels, sets up the kernel’s parameters, and launches the kernel with a grid of threads. Harnessing this hitherto ignored semantic information is critical for accurately detecting races in GPU-accelerated programs. We discover _five classes_ of information commonly found in the host code that can aid race detection for the kernels.

**_1 Asserts in the host code_ :** Programmers often add assert statements to ensure that specific conditions are met in every execution of the program. We demonstrate how leveraging assert conditions can improve the accuracy of race detection with an example. Figure 1 shows a simplified snippet of copyUppToLow program, from Kaldi [49], a widely used library for speech recognition. In the kernel (copyUppLowKernel), each GPU thread copies a value from the upper half of the matrix to the lower half (line 7). This is valid only for square matrices, _i.e.,_ rows and cols of a matrix have the same value. This constraint is _not_ encoded in the kernel but is _embedded in the host code_ in the form of an assert condition (line 13).

A host code-agnostic static analysis of the kernel code will report false positives, as is the case with all prior works. For example, if the values of rows and cols are 32 and 1, respectively, a data race could occur among threads of different threadblocks on line 7. However, the assert condition in the host code ensures that this race is _not_ possible in any execution of the program. We notice similar patterns in other programs such as copyLowToUpp [49] and copyFromTp [49].

**_2 Thread grid dimensions_ :** The host code sets the thread grid dimensions during the kernel launch. The grid dimension put bounds on the values of thread identifiers ( _e.g.,_ threadIdx.x, blockIdx.x). We illustrate the usefulness of this information in race detection with the reduction program from NVIDIA [45] (Figure 2) as an example. The host launches two kernels blockReduce (line 9) and reduceFinal (line 10). The former reduces array A by partitioning it into multiple chunks, which are assigned to different threadblocks (not shown). Each threadblock reduces the values in its partition to a single value and writes to the partialReduce array. Next, the reduceFinal kernel reduces the partialReduce array to a single value. One thread in the threadblock writes the final value to the 0<sup>_th_</sup> index of the array (line 5).

Note that the host code _always_ launches the reduceFinal kernel with _one_ threadblock (line 10). An analysis that ignores this information may assume that the kernel can be launched with multiple threadblocks. Threads from _different_ threadblocks with threadIdx.x as 0 will satisfy the condition on line 5, leading to a data race. However, such a race is _not_ possible in any execution. We observed a similar pattern in other programs, _e.g.,_ expDistance [23] and randomAccess [23].

- 1 _`// Kernel code`_ 2 `__global__` 3 `void toneMapping(..., int width, int channels, int output) {` 4 `x = blockIdx.x * blockDim.x + threadIdx.x;` 5 `y = blockIdx.y * blockDim.y + threadIdx.y;` 6 _`// compute val`_ 7 `output[width * channels * y + (x * channels)] = val;` 8 `}` 9 _`// Host code`_

- 10 `void compress(..., int hWidth, int hHeight, ...) {` 11 _`// hWidth setting grid dimension and width kern. parameter`_ 12 `dim3 grid(hWidth/16, hHeight/16);` 13 `toneMapping<<<grid, ...>>>(..., hWidth, 4, ...);` 14 `}`

**Figure 3:** Host code creating kernel parameter relations.

- 1 _`// Kernel code`_ 2 `__global__` 3 `void ludInternal(float *m, int dim, int offset) {` 4 `rid = offset + (blockIdx.y + 1) * BLOCK_SIZE;` 5 `cid = offset + (blockIdx.x + 1) * BLOCK_SIZE;` 6 _`// compute value of sum`_ 7 `m[(rid + threadIdx.y) * dim + cid + threadIdx.x] = sum;` 8 `}` 9 _`// Host code`_

- 10 `void lud(float *m, int hMatrixDim, ...) {` 11 _`// hOffset controlling values of offset kern. parameter`_ 12 `for (hOffset = 0; hOffset < hMatrixDim; ...)` 13 `ludInternal<<<...>>>(m, hMatrixDim, hOffset);` 14 `}`

**Figure 4:** Host code adding bounds to kernel parameters.

**_3 Relation among kernel parameters_ :** It is typical for the host code to derive different kernel parameters from the same variable, thereby implicitly creating a relation between the otherwise seemingly independent parameters. We illustrate this with the toneMapping program from HeCBench [23] (Figure 3). It compresses a high dynamic range image to a lower range. In the toneMapping kernel, each GPU thread performs computations on RGB values of an input image (not shown) and writes the result to the output (line 7). The number of threadblocks launched depends on the dimensions of the image, _i.e.,_ variables hWidth and hHeight. The host computes the thread grid dimension’s x-axis using hWidth (line 12). It also sets the value of the kernel parameter width with the same hWidth variable (line 13). This relation is encoded in the host code, but is _not_ discernible from the kernel code.

An analysis agnostic to the relations among the kernel parameters can consider possible values of the grid dimension’s x-axis and width as 2 and 16, respectively. These values could lead to a data race among threads of different threadblocks on line 7. However, the grid dimension and width are computed from the same host variable (hWidth). When the grid dimension is 2, width must be at least 32 (line 12). Consequently, the above perceived race is not possible. Many other programs, _e.g.,_ convSeparable [23], have a similar pattern.

**_4 Loop bounds on parameters_ :** It is not uncommon for values of kernel parameters to be bounded by loop ( _e.g.,_ for) iterator variables in the host code. Let us take the example of the luDecomposition program (Figure 4) from the Rodinia bench-

- 1 _`// kernel code`_ 2 `__global__` 3 `void shift(float *matrix, int rowSize, ..., texture* tex) {` 4 `int xid = blockIdx.x * blockDim.x + threadIdx.x;` 5 `int yid = blockIdx.y * blockDim.y + threadIdx.y;` 6 `matrix[yid * (rowSize / 4) + xid] = tex[...];` 7 `}` 8 _`// host code`_ 9 `int main() {`

- 10 `int *matrix, hRowSize;` 11 `cudaMallocPitch(&matrix, &hRowSize, rowBytes, numRows);` 12 _`// hRowSize is always greater than zero, i.e., positive`_ 13 `shift<<<...>>>(matrix, hRowSize, ..., texture);` 14 `}`

**Figure 5:** Allocation size in host code set as kernel parameter.

mark suite [10]. It factors a matrix into the product of lower and upper triangular matrices. In the kernel (ludInternal), each thread factorizes entries of the matrix (not shown) and writes the result to the array (line 7). The host iteratively launches the kernel based on the value of hOffset. It ranges from 0 to the value of hMatrixDim (line 12). The host also sets the value of kernel parameter offset with hOffset (line 13). While this information on the bounds on the values of offset is _not_ available in the kernel, it is in the host code.

Ignoring the bounds on offset values (set by hOffset) controlled by the for loop in line 12 can generate avoidable false positives. For example, a host-agnostic analysis may consider negative values for offset ( _e.g., −_ 47). Thus, a data race could occur among threads of different threadblock on line 7. However, the minimum value of offset is 0 thanks to the loop bound. Thus, such a race is infeasible. We observe similar behavior in other programs too, _e.g.,_ needlemanWunsch [23].

**_5 Relation between allocation size and parameters_ :** The host code typically sizes data structures based on the problem size ( _e.g.,_ input matrix). It is also common to pass the size or aspects of it ( _e.g.,_ number of columns of the matrix) as kernel parameters. The size argument of a memory allocation request ( _e.g.,_ cudaMalloc, cudaMallocPitch) must _always_ be a positive value. If the size variable or its derivative is passed as kernel parameters, the set of values these parameters can assume in any execution is _implicitly bounded_ .

We illustrate this observation with the pitchLinear program from NVIDIA [45] (Figure 5). In the kernel code (shift), each thread reads from texture memory and writes to a matrix in the global memory (line 6). Threads index into the matrix using thread identifiers ( _e.g.,_ threadIdx.x) and the kernel parameter, rowSize. The host code allocates memory for the matrix using cudaMallocPitch, a specialized API for allocating matrices (line 11). It requests rowBytes size of memory (third argument) for each of numRows rows (fourth argument). This request allocates hRowSize bytes (second argument) of aligned memory (§6 _._ 2 _._ 2 in [44]) for each row. This argument must _always_ have a positive value. The host code then sets the value of kernel parameter rowSize with hRowSize (line 13). Thus, the value of rowSize must also be positive.

Ignoring such implicit semantic information can cause a static analysis technique to report false positives. For example, if it assumes that rowSize can take any possible values, including 0, it would find a possible data race among threads from different threadblocks on line 6. However, such a race _cannot_ occur in any execution of the program. We observed a similar pattern in other programs too, _e.g.,_ copyFromVec [49].

**Summary:** We discover five classes of semantic information in the host code that affect the values that kernel parameters can assume during any execution: **1** Assert conditions in the host code, **2** Values of thread grid dimensions set in the host code, **3** Relation among kernel parameters, **4** Bounds on the values due to loops in the host code, and **5** Relation between allocation size and kernel parameters. We find that leveraging these classes is imperative for accurate race detection in GPU kernels.

## 5 Design Principles behind HGRD

We design HGRD, a static analysis technique, to accurately detect a broad range of data races in GPU programs. It analyzes the kernel code to create pairs of memory access instructions that are _not_ separated by barrier synchronization operations ( _e.g.,_ syncthreads). It then creates constraints that must be satisfied for such instruction pairs to conflict, _i.e.,_ access the same address from different issuing threads, and at least one of them is a write. Next, it adds several new constraints that limit the possible values of kernel parameters by analyzing the _host_ code. These constraints must hold true in every execution of the program ( _e.g.,_ assert conditions, relations among parameters). HGRD invokes a SAT solver [14, 48] to check the satisfiability of these constraints for finding pairs of memory instructions that may race under some program input.

Next, HGRD checks which of these access pairs cannot race thanks to fine-grain synchronization, _i.e.,_ acquire-release operations as in locks. The access pairs that remain are true data races. Finally, HGRD reports the file name, line numbers of the instructions involved in the race, and the type of race ( _e.g.,_ inter-, intra-threadblock, intra-warp) to the programmer.

We next detail our key contributions: **1** Analyzing the host code to constrain possible values of kernel parameters for accurately guiding the detection of data races in the kernel code. **2** Enhanced analysis of the kernel code and introduction of new techniques to broaden the types of data races that a static technique can detect.

## 5.1 Host-code guided constraint generation

HGRD analyzes the host code to extract five classes of semantic information that could limit the possible values of kernel parameters. It encodes them as constraints that the SAT solver must satisfy while identifying pairs of conflicting memory instructions. In effect, this limits the solver’s search space, which allows accurate race detection.

**_1 Asserts in the host code_ :** HGRD analyzes every operation in the host code in the path from the beginning of the program, _i.e.,_ the main function, till the launch of a GPU kernel. On encountering an assert, it extracts the associated condition. It captures the variables used in the condition, the expression of how these variables are computed, and the condition ( _e.g.,_ ==) among them. It represents these conditions as constraints that must always be satisfied. For example, for the kernel in Figure 1, HGRD adds an equality constraint between the variables rows and cols to limit the SAT solver’s search space.

**_2 Thread grid dimensions_ :** For every kernel launch, HGRD extracts the grid dimensions from the launch parameters ( _e.g.,_ each axis of gridDim). It then traces how the host code computes values of these parameters. It adds these as constraints to the SAT solver for limiting the values of thread identifiers ( _e.g.,_ blockIdx.x). For example, to analyze the reduceFinal kernel in Figure 2, HGRD adds the ‘blockIdx.x _<_ 1’ constraint. Here, blockIdx.x is the block identifier of a GPU thread, and the value for gridDim.x is set to 1 by the host code. This constrains the values blockIdx.x can assume in the SAT solver’s search space.

**_3 Relation among kernel parameters_ :** For every variable in the host code used in computing kernel parameters, HGRD instantiates a solver variable. A solver variable represents values that a program variable can take during an execution in the SAT solver’s search space. For every unique program variable, it instantiates a unique solver variable. Thus, if multiple kernel parameters depend on the same host variable, the relation among them is captured in the solver’s search space. For example, for the kernel in Figure 3, HGRD creates a solver variable for hWidth. It reuses the same solver variable to create the grid dimension’s x-axis and width parameter in the solver, _preserving_ their relation as the solver explores the satisfiability of the constraints.

**_4 Loop bounds on parameters_ :** HGRD traces all host variables that any of the kernel parameters depend on. Suppose there is a loop iterator among them. It then adds constraints to limit the values of the corresponding kernel parameter by the loop bounds. For example, for the kernel in Figure 4, HGRD adds ‘offset _≥_ 0’ and ‘offset _<_ hMatrixDim’ constraints to the SAT solver. These constraints bound the values that offset can assume in the SAT solver’s search space.

**_5 Allocation size and parameters_ :** HGRD identifies the host variables used in both sizing memory allocations and passed as kernel parameters. For each memory allocation ( _e.g.,_ cudaMalloc, cudaMallocPitch), it extracts the host variables that determine the size of the allocation. If the same variable is passed as a kernel parameter, it constrains the possible values of the parameter to be positive. For example, for the kernel in Figure 5, HGRD adds ‘rowSize _>_ 0’ constraint. This ensures that rowSize is positive in the solver’s search space.

## 5.2 Broadening the ambit of race detection

HGRD analyzes the kernel code and adds constraints to detect the presence (or absence) of intra-warp races. Further, it adds constraints and invokes a SAT solver to find the conflicting memory accesses that are adequately guarded by acquire-release synchronization and those that are _not_ (true races). **_Intra-warp races_ :** HGRD checks if memory instructions in a pair are separated by a warp barrier instruction (syncwarp) in all program paths. Specifically, it checks if: **1** A barrier post-dominates [1, 12, 29] the first instruction, and **2** The barrier dominates the second instruction. If true, the pair can never participate in an _intra_-warp race. Otherwise, it adds constraints to the SAT solver to check if the pair of instructions can be issued by different threads belonging to the same warp. If yes, it declares an intra-warp race.

**_Acquire-release synchronization_ :** For every pair of conflicting memory access instructions identified by the SAT solver, HGRD checks if acquire-release synchronization operations avoid a race between the instructions. Specifically, it checks if the conflicting accesses are encompassed within the lock acquire and lock release operations. If not, it further checks if the accesses are part of producer-consumer communication.

For each instruction (data access) in the conflicting pair, HGRD back-traces the kernel code to find the acquire that dominates the instruction (if it exists). Similarly, it forward-traces to find the release operation that post-dominates it.

If HGRD fails to find an encompassing lock acquire and release, it checks for the producer-consumer-based pattern. Here, the conflicting pair consists of a producer of data (write instruction) and a consumer of data (read instruction). However, they cannot race if a release operation follows the producer write while a matching acquire precedes the consumer.

The existence of an encompassing lock acquire and release or producer-consumer pattern, by itself, does _not_ guarantee the absence of race among the conflicting pair of memory instructions. A race can still exist if the address of the acquire and release fail to match (_e.g.,_ different lock addresses). HGRD relies on the SAT solver to determine if addresses of the acquire and release can mismatch under any possible program input. If yes, it declares a race. Otherwise, not.

**Figure 6:** High-level components of HGRD. Colored (blue, green and orange) elements are introduced by HGRD.

race, _i.e.,_ they may access the same address and can be issued by different threads. **C3** Uniquely, HGRD also analyzes host code to generate additional constraints that must be satisfied in all program executions (_e.g.,_ relation among kernel parameters). **C4** It uses Google OR-Tools’ CP-SAT solver [48] to find if these constraints are satisfiable, thereby identifying conflicting access pairs that _may_ race. **C5** Finally, HGRD checks if the kernel contains acquire-release synchronization and if that prevents potential races. Otherwise, it reports every racey memory access pair with the corresponding filename, line number, and the type of race to the programmer.

## 6 Implementation of HGRD

Figure 6 depicts the high-level working of HGRD, highlighting our key contributions with _colored elements_ . It compiles a CUDA program consisting of the host and GPU kernel code using CGeist [40] to MLIR intermediate representation [28]. MLIR enables easy analysis of the code.

HGRD has five major components: **C1** It analyzes kernel code’s MLIR to find pairs of memory access instructions that can never race ( _e.g.,_ pairs of loads or atomics). **C2** For the pairs that pass this preliminary check, HGRD generates constraints that must be satisfied for its constituent instructions to

In this section, we emphasize HGRD’s key contributions, as described in Section 5. **1** Host-code guided constraint generation is in **C3** . **2** The enhancement for detecting intra-warp races is spread between **C1** and **C2** . The support for race detection in the presence of acquire-release synchronization is encapsulated in **C5** .

HGRD also supports scoped-synchronization operations [24, 25]. For brevity, we describe its implementation considering the default scope (device) for those operations. We discuss the support of scopes in the Appendix.

**Table 1:** Methods HGRD uses to detect races. Highlighted methods are introduced by HGRD.

| **Method** | **Expectation**                                                       |
| ---------- | --------------------------------------------------------------------- |
| addr(A)    | possible addresses for access A                                       |
| tb(A)      | threadblock identifier of a thread issuing access A                   |
| id(A)      | thread identifier of a thread within its threadblock issuing access A |
| wp(A)      | warp identifier of a thread issuing access A                          |
| syn(A)     | acquire/release access for access A                                   |

## 6.1 Preliminary race check

Even in programs with races, most pairs of memory access instructions do not conflict and thus, cannot race [24, 25]. For efficiency, HGRD performs preliminary checks to ascertain if an instruction pair can conflict or if they are _trivially_ race-free [24] ( **C1** in Figure 6).

**_Generating access pairs_ :** We denote every static memory access instruction (loads, stores, and atomics) as an access. HGRD generates a list of access pairs from all memory instructions in the kernel code that access the same data structure using Kernel CGeist (the top of Figure 6).

**_Avoiding race checks_ :** Races occur when accesses issued by different threads alias to the same address, at least one is write, and there is no intervening synchronization. HGRD examines three conditions to decide if an access pair can participate in any of the three types of race or is trivially race-free.

_•_ **Avoiding intra-warp check.** HGRD introduces this condition (green in **C1** , Figure 6). An access pair cannot participate in an intra-warp race if a warp barrier (syncwarp) is present in _all_ program paths between them. Suppose the access pair consists of instructions Ai and Aj (Aj follows Ai in program order). HGRD checks if a warp barrier in kernel code’s MLIR post-dominates Ai ( _i.e.,_ all program paths from Ai to the end of kernel code) _and_ dominates Aj ( _i.e.,_ all program paths from the beginning of the kernel code to Aj). We use MLIR’s standard routines to check the dominance relations [38]. If such a barrier is present, HGRD performs inter- and intra-threadblock race checks for the pair.

_•_ **Avoiding intra-threadblock and intra-warp checks.** An access pair cannot participate in an intra-threadblock and intra-warp race if a block barrier (syncthreads) is present in _all_ program paths between the constituent accesses. A block barrier synchronizes all the threads of a threadblock, which includes threads of a warp. Thus, it prevents intra-warp races too. For this, HGRD uses a method similar to the one described earlier, _i.e.,_ dominance relation between access pair and a block barrier. If such a barrier is present, HGRD performs only inter-threadblock race check for the pair.

_•_ **Trivially race-free.** An access pair can never race if the constituent accesses are both either load or atomic instructions. HGRD performs no further race checks for the pair.

After this step, HGRD is left with a subset of pairs that _may_ conflict, and types of race(s) they may participate in.

## 6.2 Generate constraints from kernel code

HGRD analyzes each access pair that passes preliminary race checks to determine if it can conflict (**C2** in Figure 6). Specifically, it creates two sets of constraints for each access pair. The first set checks the possibility of addresses of the instructions in the pair to alias, _i.e., addr(Ai) == addr(Aj)_ (notations in Table 1). The second set checks if different threads can issue the constituent instructions.

If preliminary checks determined that the given pair can potentially participate in an intra-warp race, HGRD adds a constraint to check if the pair can be issued by different threads belonging to the same warp (_wp_(_A_ i) == _wp_(_A_ j)). This constraint is newly introduced by HGRD (green in **C2**, Figure 6). HGRD creates solver variables that represent the warp identifiers of the access pair (say, _solver_ WpAi and _solver_ WpAj). It adds an equality constraint between them, _i.e., solver_ WpAi == _solver_ WpAj. Further, the threads issuing the pair must belong to the same threadblock (_id_(_A_ i) _̸_ = _id_(_A_ j), _tb_(_A_ i) == _tb_(_A_ j)). HGRD also adds constraints to ensure this condition.

Similarly, suppose the preliminary checks determined that the given pair can potentially participate in an interthreadblock race. HGRD adds a constraint to check if the instructions can be issued by threads from different threadblocks (_tb_(_A_ i) _̸_ = _tb_(_A_ j)). If intra-threadblock race is possible, the constraints check if the pair of instructions can be issued by different threads belonging to the same threadblock (_id_(_A_ i) _̸_ = _id_(_A_ j), _tb_(_A_ i) == _tb_(_A_ j), _wp_(_A_ i) _̸_ = _wp_(_A_ j)). These constraints are then provided to the SAT solver (**C4**).

## 6.3 Generate constraints from host code

HGRD analyzes the host code’s MLIR to generate new constraints that limit the range of values that kernel parameters can assume (**C3** in Figure 6) – a first-of-its-kind feature in this space. It does so in two steps. First, it generates expression trees (ET) [21] that involve host variables affecting the values of kernel parameters. Next, it converts the ETs to constraints that must simultaneously hold true in every execution of the program and that the SAT solver must satisfy while finding conflicting access pairs.

_• Extract semantic information_ in the form of ET. An ET captures the expressions (equations) that compute an operation (_e.g.,_ conditions) or the values a variable can assume during execution. ETs are organized as binary trees, where the leaf nodes represent variables (_e.g.,_ constants, user inputs) and internal nodes consist of binary operations (_e.g.,_ ‘+’) on their children. The root of the tree captures how an operation is computed or a variable is initialized. Nodes in ET also track the MLIR Value objects [39] – a unique identifier for variables in MLIR representation of the code.

As an example, Figure 7 shows the ET for the assert condition in Figure 1, line 13. Here, rows and cols must be equal. The leaf nodes capture information about rows and cols, _i.e.,_

**Figure 7:** Expression tree for assert condition in Figure 1.

| 1        | `ET createET(Op operation) {`                                           |
| -------- | ----------------------------------------------------------------------- |
| 2        | _`// recursively create ET for operation and its constituents`_<br><br> |
| 3        | `if (isConstantOperation(operation)) {`<br>_`// constant ET`_<br>       |
| 4        | `return ET { operation.ConstantValue };`                                |
| 5        | `} else if (isUserInput(operation)) {`<br>_`// unknown ET`_<br>         |
| 6        | `return ET { Unknown };`                                                |
| 7        | `} else if (isBinaryOperation(operation)) {`<br>_`// binary ET`_<br>    |
| 8        | `leftET = createET(operation.lhs);`<br>                                 |
| 9        | `rightET = createET(operation.rhs);`<br>                                |
| 10       | `return ET { leftET operation.op rightET };`<br><br>                    |
| 11       | `} else if (isForOperation(operation)) {`<br>_`// bounds ET`_<br>       |
| 12       | `minET = createET(operation.getLowerBound());`<br>                      |
| 13       | `maxET = createET(operation.getUpperBound());`                          |
| 14       | `return ET { minET maxET };`                                            |
| 15<br>16 | `} else if (`_`/* other possibilities */`_`) { ... }`<br>`}`            |

|     | **(a)**Simplified code snippet to create expression trees.       |
| --- | ---------------------------------------------------------------- |
| 1   | `vector<ET> asserts;`<br>_`// tracking asserts`_                 |
| 2   | _`// tracking a kernel's grid dimension and arguments`_          |
| 3   | `tuple<Kernel, vector<ET>, vector<ET>> kernelInfo;`              |
| 4   | `vector<Value> allocVars;`<br>_`// allocations`_                 |
| 5   | `if (operation == Assert) {`<br>_`// assert conditions`_         |
| 6   | `asserts.push_back(createET(operation.condition()));`            |
| 7   | `} else if (operation == KernelLaunch) {`                        |
| 8   | `for (dim in operation.GridDim())`<br>_`// kernel dimensions`_   |
| 9   | `gridDims.push_back(createET(dim));`                             |
| 10  | `for (arg in operation.KernelArgs())`<br>_`// kernel arguments`_ |
| 11  | `args.push_back(createET(arg));`                                 |
| 12  | `kernelInfo = { operation.KernelName, gridDims, args };`         |
| 13  | `} else if (operation == AllocOp) {`<br>_`// memory allocation`_ |
| 14  | `sizeVar = backTrace(operation.arg[sizeArg]);`                   |
| 15  | `allocVars.push_back(sizeVar.Value);`                            |
| 16  | `} else if (`_`/* other host code operations */`_`) { ... }`     |
|     | **(b)**Simplified code snippet for host code analysis.           |

**Figure 8:** Creating expression trees from host code analysis.

they have _Unknown_ value as they are user inputs. The root node captures the condition among the two leaf nodes (==).

Figure 8a shows the simplified code snippet that creates ETs (createET) for an MLIR operation (_e.g.,_ a condition). It recursively creates ETs for its constituents, _e.g.,_ the left and right operands of a binary operation (lines 8-9), until it encounters a constant or _Unknown_ (_i.e.,_ user input). Figure 8b shows the simplified code snippet that analyzes the host code’s MLIR to capture ETs by invoking createET upon encountering operations of interest (_e.g.,_ asserts, kernel launch, memory allocations).

_• Generate constraints from ETs_ for the SAT solver. HGRD expresses constraints in the form of equalities or inequalities among _solver variables_ and/or constants. The solver variables represent program variables in the SAT solver’s search space.

We now elaborate these two steps for each class of semantic information extracted from the host code (Section 4).

**_1 Asserts in host code_:** For every assert in the host code, HGRD creates an ET for the assert condition. We describe this step by tracing Figure 8a with the assert from Figure 1, line 13. Asserts are typically binary relations (_e.g.,_ ==). HGRD recursively creates ETs for the left and right operands of the binary relation of the assert’s condition (lines 7-10). The left operand rows is a user input. Thus, it returns an ET of _Unknown_ type, _i.e.,_ any value (line 6). Similarly, the right operand cols is an _Unknown_ type. Finally, HGRD returns an ET for the condition, which can be visualized as ‘ _Unknown_ Rows == _Unknown_ Cols.’ While the actual values of rows and cols are not known during compilation, their relation (equality) is the key information that HGRD harnesses. It then adds this ET to the list of asserts (Figure 8b, line 6).

To generate constraints for the SAT solver from the ET, HGRD creates solver variables for the corresponding program variables in the assert condition, _i.e., solver_ Rows and _solver_ Cols here. To preserve the condition, it creates an equality constraint between the solver variables, _i.e., solver_ Rows == _solver_ Cols, that the solver must satisfy.

**2 Thread grid dimension set by host:** When HGRD encounters a kernel launch (LaunchOp in MLIR), it creates ETs for each axis of the grid and block dimensions. For explanation, we trace the snippet from Figure 8a with the grid dimensions for the kernel launch in Figure 2, line 10 (block dimensions are captured similarly). A kernel’s grid dimensions are typically integers (_e.g.,_ constants) or binary arithmetic operations (_e.g.,_ +). Here, the x-axis is a constant with value 1, satisfying the condition on line 3. HGRD returns an ET which can be visualized as ‘_Constant_ with value 1.’ It similarly creates an ET for the y and z axes (Figure 8b, lines 8-9).

HGRD uses grid dimensions to constrain the values of thread identifiers that each thread in a kernel can assume during execution. For example, the threadblock identifier (_i.e.,_ blockIdx.x) of each thread must be less than the grid dimension. Thus, it creates three solver variables, one for gridDim.x (1, constant here), and one for each access (_solver_ BlockA1 and _solver_ BlockA2). It then generates less than constraints between the corresponding solver variables, _e.g., solver_ BlockA1 _<_ 1, that the SAT solver must satisfy.

**3 Relation among kernel parameters:** While creating an ET for a kernel parameter, HGRD captures all the variables in the host code used in computing the parameter through their unique MLIR Value object. For example, for Figure 3, HGRD tracks the variable hWidth (line 10) with its Value object (say, _Val_ HWidth). While creating ETs for width kernel parameter and grid dimension’s x-axis, it observes that they both use hWidth. HGRD captures this information in both the ETs. The ETs for width and grid dimension’s x-axis can be visualized as ‘_Val_ HWidth’ and ‘_Val_ HWidth / 16,’ respectively.

While creating a solver variable for a kernel parameter, HGRD creates solver variables for each variable in the parameter’s ET. It maintains a _map_ for each variable to its corresponding solver variable. All parameters share this map. If a variable is absent from the map (_i.e.,_ first use), it creates a corresponding solver variable and adds it to the map. Otherwise, it _reuses_ the corresponding solver variable. This reflects the relation among the parameters on the corresponding solver variables. For example, the ETs of width and grid dimension’s x-axis in Figure 3 have hWidth in them. While creating a solver variable for width, the variable hWidth is absent from the map. HGRD then creates a solver variable for hWidth and adds it to the map. While creating a solver variable from the ET of the grid dimension’s x-axis, it finds hWidth in the map and reuses it, preserving the relation among parameters.

**4 Loop bounds on parameters:** While creating an ET for a kernel parameter, HGRD checks if it depends on the iterator variable of a loop (_e.g.,_ forOp in MLIR). If yes, it creates an ET for the iterator’s bounds, _i.e.,_ minimum and maximum values that the iterator can assume. It associates these bounds with the kernel parameter. For explanation, we trace the snippet from Figure 8a with the offset kernel parameter from Figure 4. HGRD observes that offset is the iterator variable (hOffset) of a for loop, satisfying the condition on line 11. It creates an ET for the minimum and maximum values of hOffset, and associates them with offset. The ET for offset can be visualized as ‘minET maxET’ where minET and maxET are ‘_Constant_ with value 0,’ and ‘_Unknown_ HMatrixDim’ respectively (hMatrixDim is a user input, thus, unknown). HGRD captures this ET as part of kernel arguments (Figure 8b, lines 10-11).

HGRD constrains the value that offset can assume due to loop bounds. It creates three solver variables, one for the kernel parameter (_solver_ Offset), and one each for minimum (0, constant here) and maximum values (_solver_ HMatDim) of the loop. Here, _solver_ HMatDim is the solver variable associated with the variable hMatrixDim. It then generates constraints that bound the values of the kernel parameter, _i.e., solver_ Offset _≥_ 0 and _solver_ Offset _< solver_ HMatDim.

**5 Relation between allocation size and parameters:** For every memory allocation operation in the host code’s MLIR (_e.g.,_ cudaMallocPitch), HGRD captures the variable that contains the size of the allocation. We describe this procedure by tracing the snippet in Figure 8b with the memory allocation on line 11 in Figure 5. The allocation satisfies the condition on line 13. HGRD then back traces the size argument to find the variable involved in computing the argument. In this case, the variable is hRowSize on line 14. It captures this variable by adding the corresponding MLIR Value object to the allocVars list (line 15).

While creating solver variables for kernel parameters, HGRD checks if it uses a variable in the allocVars list. For this, it compares the variables (_i.e.,_ Value) in the parameter’s ET with each Value in the allocVars list. If present, HGRD adds a constraint on the corresponding solver variable that it must be greater than zero (positive). For example, in Figure 5, the rowSize kernel parameter is set using hRowSize, which is present in the allocVars list. HGRD then creates a solver variable for rowSize and adds a greater than zero constraint

- 1 `def syn(access):` _`# return acquire/release for access`_ 2 _`# STEP1. check for lock-based synchronization`_ 3 `acquire = getAcquire(access)` 4 `release = getRelease(access)` 5 _`# acquire, release must map to same address`_ 6 `if match(acquire, release):` 7 `return acquire` _`# or release for lock`_ 8 _`# STEP2. check for producer consumer pattern`_ 9 `if access is WRITE and release is found:` _`# from line 4`_

- 10 `return release` _`# release for producer`_ 11 `if access is READ and acquire is found:` _`# from line 3`_ 12 `return acquire` _`# acquire for consumer`_ 13 `return NULL` _`# not guarded by acquire-release`_

**Figure 9:** Getting acquire/release for an access.

**Table 2:** Constraints to detect races among memory accesses Ai, Aj, using methods from Table 1. Highlighted constraints are the ones introduced by HGRD.

| **Type of race**  | **Constraints**                                                                                                |
| ----------------- | -------------------------------------------------------------------------------------------------------------- |
| Inter-threadblock | addr(Ai) == addr(Aj), tb(Ai)_̸_=tb(Aj),<br>addr(syn(Ai))_̸_=addr(syn(Aj))                                        |
| Intra-threadblock | addr(Ai) == addr(Aj), tb(Ai) == tb(Aj),<br>id(Ai)_̸_=id(Aj), wp(Ai)_̸_=wp(Aj),<br>addr(syn(Ai))_̸_=addr(syn(Aj))  |
| Intra-warp        | addr(Ai) == addr(Aj), tb(Ai) == tb(Aj),<br>id(Ai)_̸_=id(Aj), wp(Ai) == wp(Aj),<br>addr(syn(Ai))_̸_=addr(syn(Aj)) |

on it, _i.e., solver_ RowSize _>_ 0.

All additional constraints generated by analyzing the host code’s MLIR are provided to the SAT solver (**C4**).

## 6.4 Check constraints using SAT solver

HGRD invokes the SAT solver (**C4** in Figure 6) to check the satisfiability of the the constraints provided from kernel code analysis (**C2**) and host code analysis (**C3**). It performs this for each access pair that passed preliminary checks.

Any access pair whose constraints are found satisfiable is declared as a conflicting pair of memory instructions that may participate in races. Otherwise, the access pair cannot race.

## 6.5 Support acquire-release synchronization

Finally, HGRD checks if the conflicting access pair identified by the SAT solver (**C4**) can truly race (**C5** in Figure 6). Note that the constraints discussed so far are agnostic to acquire-release synchronization (_e.g.,_ locks). Thus, the access pair may not race if it is adequately guarded by acquire-release.

HGRD checks if the conflicting access pair truly races in two steps: **1** For each access in a pair, it finds corresponding acquire-release operations in the kernel (if they exist). **2** It creates constraints for the SAT solver to check if the address of the acquire/release may _mismatch_.

**_Lock/unlock_:** For each (data) access in a conflicting pair, HGRD invokes _syn_ (Figure 9, listed in Table 1) to find the corresponding acquire/release synchronization operation (NULL if not present). First, it checks if the access is encompassed within lock acquire and lock release operations. It invokes getAcquire (line 3) to find an acquire that dominates the data access. In CUDA, an acquire is formed by an atomicCAS instruction followed by a fence [44]. The method (not shown) back-traces from the access to find a fence and then an atomicCAS that both dominate the access. Similarly, getRelease (line 4) looks for a release that post-dominates the access. In CUDA, a release is a fence followed by an atomicExch [44]. The method (not shown) forward-traces kernel code MLIR from the access to find a fence and then an atomicExch that post-dominate the access. HGRD then checks whether the acquire and release match (line 6), _i.e.,_ they have the same address. On a match, it returns the identity of the acquire operation (line 7).

**_Producer/consumer_:** If accesses are not encompassed by lock acquire and release, HGRD checks if they participate in a synchronized producer-consumer pattern. Here, the conflicting access pair consists of write (producer) and read (consumer) accesses. For the write access, if a release access is found (line 9), it returns the release (line 10). For the read access, if the acquire access is found (line 11), it returns the acquire (line 12). Otherwise, the syn method returns a NULL. This return value indicates that the access is not guarded by acquire-release (line 13).

**_Matching synchronization address_:** Existence of acquire-release does not guarantee freedom from races. The address of acquire/release of the conflicting accesses must match (_e.g.,_ same lock address). Otherwise, the pair can still race. HGRD checks this by invoking the SAT solver again.

Let Si and Sj be acquire/release returned by the syn method for the accesses Ai and Aj of a conflicting access pair. If either of Si or Sj is NULL, the access pair can participate in a race. Otherwise, it uses the SAT solver to ascertain if the addresses of Si and Sj may _not_ match (alias) under some input. Specifically, HGRD creates solver variables from the indices of Si (_solver_ Synci) and Sj (_solver_ Syncj) that represent the addresses they can assume. It then creates an inequality constraint between them, _i.e., solver_ Synci _̸_ = _solver_ Syncj.

If the SAT solver finds this constraint feasible, HGRD declares the access pair to be racey. Otherwise, not. Table 2 lists all the constraints for detecting each type of data race.

## 7 Evaluation

Our evaluation has the following objectives: **1** Understand HGRD’s ability to accurately detect data races in GPU programs and quantitatively compare it with closely related works, **2** Analyze the usefulness of host code-guided analysis in improving the accuracy of race detection, and **3** Understand the overheads of HGRD.

Our evaluation uses programs from popular open-source repositories such as Kaldi [49], HeCBench [23], NVIDIA samples [45], and Indigo [35], Rodinia [10], ScoR [18] benchmark suites. They cover a wide range of memory access ( _e.g.,_ iterative, graph-based, random) and synchronization patterns

**Table 3:** Race detection results of multiple tools (NS - not supported). Each cell mentions races reported with false negatives, false positives in brackets (separated by “:”).

| **Program Name**     | **iGUARD**  | **GKLEE**   | **GPUVerify** | **FaialAA**   | **HGRD**     |
| -------------------- | ----------- | ----------- | ------------- | ------------- | ------------ |
| pathCompression [35] | 0 [2:0]     | 2 [0:0]     | 2 [0:0]       | 1 [0:0]       | 2 [0:0]      |
| condNeighbor [35]    | 0 [2:0]     | 0 [2:0]     | 1 [0:0]       | 1 [0:0]       | 2 [0:0]      |
| pushNode [35]        | 0 [2:0]     | 0 [2:0]     | 1 [0:0]       | 1 [0:0]       | 2 [0:0]      |
| conel [31]           | 2 [0:0]     | 2 [0:0]     | 1 [0:0]       | 1 [0:0]       | 2 [0:0]      |
| warpCommunicate [52] | 2 [0:0]     | NS          | NS            | 0 [2:0]       | 2 [0:0]      |
| tissue [23]          | 1 [3:0]     | NS          | 3 [0:0]       | 0 [4:0]       | 4 [0:0]      |
| 1dconv [18]          | 1 [0:0]     | 2 [0:1]     | 1 [0:0]       | 1 [0:0]       | 1 [0:0]      |
| bilateralFilter [23] | 0 [0:0]     | NS          | 1 [0:1]       | 0 [0:0]       | 0 [0:0]      |
| copyUppToLow [49]    | 0 [0:0]     | 0 [0:0]     | 2 [0:2]       | 1 [0:1]       | 0 [0:0]      |
| copyLowToUpp [49]    | 0 [0:0]     | 0 [0:0]     | 2 [0:2]       | 1 [0:1]       | 0 [0:0]      |
| copyFromTp [49]      | 0 [0:0]     | 1 [0:1]     | 2 [0:2]       | 1 [0:1]       | 0 [0:0]      |
| reduction [45]       | 0 [0:0]     | 1 [0:1]     | 1 [0:1]       | 1 [0:1]       | 0 [0:0]      |
| randomAccess [26]    | 0 [0:0]     | NS          | 4 [0:4]       | 1 [0:1]       | 0 [0:0]      |
| expDistance [23]     | 0 [0:0]     | 1 [0:1]     | 1 [0:1]       | 1 [0:1]       | 0 [0:0]      |
| toneMapping [23]     | 0 [0:0]     | 0 [0:0]     | 4 [0:4]       | 1 [0:1]       | 0 [0:0]      |
| convSeparable [45]   | 0 [0:0]     | 0 [0:0]     | 1 [0:1]       | 1 [0:1]       | 0 [0:0]      |
| luDecomposition [10] | 0 [0:0]     | NS          | 2 [0:2]       | 1 [0:1]       | 0 [0:0]      |
| needlemanWunsch [23] | 0 [0:0]     | NS          | 2 [0:2]       | 2 [0:2]       | 0 [0:0]      |
| pitchLinear [45]     | 0 [0:0]     | 0 [0:0]     | 2 [0:2]       | 2 [0:2]       | 0 [0:0]      |
| copyFromVec [49]     | 0 [0:0]     | 0 [0:0]     | 1 [0:1]       | 1 [0:1]       | 0 [0:0]      |
| matMul [18]          | 0 [0:0]     | NS          | 5 [0:5]       | 1 [0:1]       | 0 [0:0]      |
| rule110 [18]         | 0 [0:0]     | NS          | 5 [0:5]       | 1 [0:1]       | 0 [0:0]      |
| **Summary**          | **6 [9:0]** | **9 [4:4]** | **44 [0:35]** | **21 [6:16]** | **15 [0:0]** |

( _e.g.,_ acquire-release, atomics, and barriers). We quantitatively compare against iGUARD [24], a dynamic tool to detect races, and static analysis tools GPUVerify [6], FaialAA [34]. We also compare against GKLEE [31] [52], a dynamic tool that selectively employs symbolic execution (static).

Our experimental platform has an AMD Ryzen 9 CPU with 128GB DRAM and an NVIDIA RTX 3090 GPU. The software stack consisted of Ubuntu 20.04 OS, CUDA version 11.2, and NVIDIA driver 470. We will open-source HGRD.

## 7.1 Analyzing GPU race detection accuracy

Table 3 presents the number of races reported on a diverse set of programs by different tools – iGUARD, GKLEE, GPUVerify, FaialAA, and HGRD. The top part of the table contains (racey) programs containing true data races, while the second part contains programs with no race. The racey programs help evaluate a tool’s ability to detect true races, while the ones without races help understand the propensity of different tools to report false positives. Each cell of the table also reports the number of false negatives (say, “x”) and false positives (“y”) reported by a given tool for a given program in the “[x:y]” format. The last row of the table summarizes the total number of races reported by a given tool along with its accuracy, _i.e.,_ the total number of false negatives and positives. A lower number of both false negatives and false positives indicates better accuracy in race detection and is desirable.

iGUARD, a dynamic analysis tool, misses true races in four programs, _i.e.,_ false negatives (nine in total). It misses true races as the race did not manifest during execution, _e.g.,_ in pushNode. Often, the hard-to-find races manifest upon specific inputs and/or event interleaving, causing dynamic techniques

**Table 4:** Programs benefiting from host code information.

| Class of semantic information from host code    | Programs benefited                         |
| ----------------------------------------------- | ------------------------------------------ |
| Asserts in host code                            | copyUppToLow<br>copyLowToUpp<br>copyFromTp |
| Thread grid dimensions set by host              | reduction<br>randomAccess<br>expDistance   |
| Relation among kernel parameters                | toneMapping<br>convSeparable               |
| Bounds on kernel parameters                     | luDecomposition<br>needlemanWunsch         |
| Relation between allocation size and parameters | pitchLinear<br>copyFromVec                 |

The kernels in randomAccess and expDistance are always launched with one threadblock. The kernel in convSeparable is launched with thread grid dimensions derived from the image width, a kernel parameter. The needlemanWunsch kernel performs tiled computation, where the tile kernel parameter is bound by a loop iterator variable in the host code. The copyFromVec kernel receives the size of memory allocation as a kernel parameter and uses it to access data structures. HGRD analyzes host code to generate additional constraints for the SAT solver, enabling accurate detection of races.

such as iGUARD to miss them. However, it does not report false positives, as a race must manifest for iGUARD to report. Overall, it reports six races and nine false negatives.

GKLEE selectively employs symbolic execution for simple programs (_e.g.,_ fixed kernel parameters). Otherwise, it falls back to dynamic analysis as in many of the programs (_e.g.,_ condNeighbor). Consequently, it misses several true races. It also reports four false positives due to the conservative nature of symbolic execution. Further, it cannot run many programs for various reasons, _e.g.,_ lack of support for acquire-release (NS in Table 3). Overall, GKLEE reports nine races, four false negatives, and four false positives.

GPUVerify, a static analysis tool, does not generate false negatives as expected. However, it reports many false positives. For example, it reports false positives for copyUppToLow, as it ignores asserts in the host code and the thread grid dimension in reduce. It ignores the relation among kernel parameters in toneMapping, bounds information in luDecomposition, and the relation between kernel parameters and the memory allocation sizes in pitchLinear, generating false positives. It is agnostic to acquire-release synchronization (_e.g.,_ matMul) and intra-warp barriers (_e.g.,_ warpCommunicate). In total, GPUVerify reports 35 false positives – _∼_ 79% of the reported races! Ignorance of semantic information available in the host code causes most of these (24)

FaialAA, a static analysis tool, unfortunately reports _one_ race per kernel (if it exists) even if the kernel has multiple races (_e.g.,_ pathCompression). It reports _both_ false negatives and positives. False negatives occur because it cannot detect intra-warp races (_e.g.,_ warpCommunicate). It reports many false positives for the same reasons as GPUVerify, _i.e.,_ agnostic of semantic information in the host code and acquire-release. In total, FaialAA reports 6 false negatives and 16 false positives. Most of these false positives (14) occur as it ignores the semantic information in the host code.

HGRD provides the most accurate race detection. It detects 15 true races but does _not_ report any false negatives or positives in the evaluated programs. Table 4 lists the programs that benefit from each class of semantic information (Section 4). For example, copyFromTp copies one matrix to another. Asserts ensure that rows and cols of both matrices are related.

## 7.2 Overhead analysis

HGRD adds _no_ runtime overheads since it only performs compile-time analysis. It needs to run only _once_ for a program, and if the program is modified. The compilation took between a few milliseconds and five minutes (copyFromVec took the longest). The SAT solver accounted for most of this time, and not the analysis itself. However, this is a one-time cost during the debugging phase and does not affect deployment.

In contrast, iGUARD, a dynamic tool, adds runtime overheads ranging from 1.5 _×_ to 60 _×_ . Ideally, it should run with every execution of a program to detect data races that may manifest in that execution. However, high runtime overheads preclude it from production deployment. GKLEE either performs symbolic execution or executes with concrete (actual) inputs. For many programs, _e.g.,_ matMul, rule110, it did not terminate even after a day. For programs where it terminates, the analysis took 1-43 seconds. Like HGRD, GPUVerify and FaialAA perform compile-time analysis that adds no runtime overhead. GPUVerify takes 1-90 seconds to compile the programs. While FaialAA is faster – taking only 1-7 seconds, it misses many true races and also reports many false positives.

## 8 Related work

Many recent works have proposed techniques to detect data races in GPU code [3, 4, 6, 8, 9, 11, 16, 20, 25, 30, 32, 34, 43, 47, 53,56,58,59]. However, these either miss true races, _i.e.,_ false negatives [22, 24], and/or generate many false positives [6, 31], and/or are designed to detect only a subset of types of race [6, 9, 22, 34], and/or need extensive modification to the program’s source [9, 22]. HGRD avoids these limitations by accurately detecting a broad class of data races without false positives and needing no application modification.

Several prior works have proposed dynamic (runtime) analysis to detect data races in GPU programs [8, 16, 20, 25, 32, 43, 47, 56, 58, 59]. Unfortunately, they all need races to manifest during testing and are thus vulnerable to missing hard-to-find critical races. They also incur large runtime overheads ( _e.g.,_ 60 _×_ for iGUARD [24]), precluding their from use in production. Several of these techniques are also oblivious to acquire-release synchronization [16, 32, 47, 56] or ignore data races in global memory [8, 43, 58, 59]. A few require changes to the hardware [20,25]. Unlike them, HGRD misses no races, incurs no runtime overhead, requires no hardware changes, and detects all types of races in global memory.

Many static analysis techniques have been proposed to detect potential data races during compilation [3, 4, 6, 9, 11, 30, 53]. These works are susceptible to reporting many false positives as they analyze only kernel code, adversely affecting their race detection accuracy. Unlike them, HGRD is the first to harness semantic information in the host code to avoid false positives. Furthermore, none of the prior static analyses can detect intra-warp races [9, 11, 34, 53], and many are oblivious to acquire-release in GPU programs [3, 4, 6, 11, 30, 34]. GPUMC [9] requires GPU programs to be manually converted to CPU programs since it leverages CPU model checkers [13, 27] for its analysis. In contrast, HGRD accurately detects a wide range of data races while limiting/eliminating false positives and needs no programmer intervention.

Finally, race detection has been extensively studied for multi-threaded CPU programs [5, 7, 15, 17, 33, 37, 50, 51, 60]. While they provide inspiration, they cannot be directly applied to GPU programs due to the massive parallelism and advanced synchronization primitives present in GPUs.

## 9 Conclusion

Existing tools to detect data races for GPU-accelerated programs are not accurate, _i.e.,_ they miss true races or report false positives. We observe that the host (CPU) code that launches GPU kernels contains crucial semantic information about the values that GPU kernel parameters can assume during execution. We build HGRD, which leverages this observation to accurately detect broad types of data races in GPU kernels.

## References

- [1] Alfred V. Aho, Monica S. Lam, Ravi Sethi, and Jeffrey D. Ullman. _Compilers: Principles, Techniques, and Tools_ . Addison-Wesley, Boston, MA, 2 edition, 2006.

- [2] Amazon. P3 instances with v100. https://aws.amazon.com/ec2/instance-types/p3/, 2020.

- [3] Ethel Bardsley, Adam Betts, Nathan Chong, Peter Collingbourne, Pantazis Deligiannis, Alastair F. Donaldson, Jeroen Ketema, Daniel Liew, and Shaz Qadeer. Engineering a static verification tool for gpu kernels. In Armin Biere and Roderick Bloem, editors, _Computer Aided Verification_ , pages 226–242, Cham, 2014. Springer International Publishing.

- [4] Ethel Bardsley and Alastair F. Donaldson. Warps and atomics: Beyond barrier synchronization in the verification of gpu kernels. In Julia M. Badger and Kristin Yvonne Rozier, editors, _NASA Formal Methods_ , pages 230–245, Cham, 2014. Springer International Publishing.

- [5] Michael A. Bender, Jeremy T. Fineman, Seth Gilbert, and Charles E. Leiserson. On-the-fly maintenance of series-parallel relationships in fork-join multithreaded programs. In _Proceedings of the Sixteenth Annual ACM Symposium on Parallelism in Algorithms and Architectures_ , SPAA ’04, page 133–144, New York, NY, USA, 2004. Association for Computing Machinery.

- [6] Adam Betts, Nathan Chong, Alastair Donaldson, Shaz Qadeer, and Paul Thomson. Gpuverify: a verifier for gpu kernels. _SIGPLAN Not._ , 47(10):113–132, October 2012.

- [7] Michael D. Bond, Katherine E. Coons, and Kathryn S. McKinley. Pacer: proportional detection of data races. In _Proceedings of the 31st ACM SIGPLAN Conference on Programming Language Design and Implementation_ , PLDI ’10, page 255–268, New York, NY, USA, 2010. Association for Computing Machinery.

- [8] M. Boyer, K. Skadron, and W. Weimer. Automated dynamic analysis of cuda programs. In _Third Workshop on Software Tools for MultiCore Systems_ , 2008.

- [9] Soham Chakraborty, S. Krishna, Andreas Pavlogiannis, and Omkar Tuppe. Gpumc: A stateless model checker for gpu weak memory concurrency. In _Computer Aided Verification: 37th International Conference, CAV 2025, Zagreb, Croatia, July 23-25, 2025, Proceedings, Part III_ , page 321–346, Berlin, Heidelberg, 2025. Springer-Verlag.

- [10] Shuai Che, Michael Boyer, Jiayuan Meng, David Tarjan, Jeremy W. Sheaffer, Sang-Ha Lee, and Kevin Skadron. Rodinia: A benchmark suite for heterogeneous computing. In _2009 IEEE International Symposium on Workload Characterization (IISWC)_ , 2009.

- [11] Tiago Cogumbreiro, Julien Lange, Dennis Liew Zhen Rong, and Hannah Zicarelli. Checking data-race freedom of gpu kernels, compositionally. In _Computer Aided Verification: 33rd International Conference, CAV 2021, Virtual Event, July 20–23, 2021, Proceedings, Part I_ , page 403–426, Berlin, Heidelberg, 2021. Springer-Verlag.

- [12] Keith D. Cooper, Timothy J. Harvey, and Ken Kennedy. A simple, fast dominance algorithm, 2001. Technical report, Rice University; widely cited implementation-oriented treatment.

- [13] Lucas Cordeiro and Bernd Fischer. Verifying multithreaded software using smt-based context-bounded model checking. In _Proceedings of the 33rd International Conference on Software Engineering_ , ICSE ’11, page 331–340, New York, NY, USA, 2011. Association for Computing Machinery.

- [14] Leonardo De Moura and Nikolaj Bjørner. Z3: an efficient smt solver. In _Proceedings of the Theory and Practice of Software, 14th International Conference on Tools and Algorithms for the Construction and Analysis of Systems_ , TACAS’08/ETAPS’08, page 337–340, Berlin, Heidelberg, 2008. Springer-Verlag.

- [15] Laura Effinger-Dean, Brandon Lucia, Luis Ceze, Dan Grossman, and Hans-J. Boehm. Ifrit: interference-free regions for dynamic data-race detection. In _Proceedings of the ACM International Conference on Object Oriented Programming Systems Languages and Applications_ , OOPSLA ’12, page 467–484, New York, NY, USA, 2012. Association for Computing Machinery.

- [16] Ariel Eizenberg, Yuanfeng Peng, Toma Pigli, William Mansky, and Joseph Devietti. Barracuda: binary-level analysis of runtime races in cuda programs. In _Proceedings of the 38th ACM SIGPLAN Conference on Programming Language Design and Implementation_ , PLDI 2017, page 126–140, New York, NY, USA, 2017. Association for Computing Machinery.

- [17] Cormac Flanagan and Stephen N. Freund. Fasttrack: efficient and precise dynamic race detection. In _Proceedings of the 30th ACM SIGPLAN Conference on Programming Language Design and Implementation_ , PLDI ’09, page 121–133, New York, NY, USA, 2009. Association for Computing Machinery.

- [18] Github. Scoped racey (scor) benchmark suite. https://github.com/csl-iisc/ScoR/tree/master, 2020.

- [19] Google. Cloud gpus. https://cloud.google.com/gpu/, 2019.

- [20] Anup Holey, Vineeth Mekkat, and Antonia Zhai. Haccrg: Hardware-accelerated data race detection in gpus. In _Proceedings of the 2013 42nd International Conference on Parallel Processing_ , ICPP ’13, page 60–69, USA, 2013. IEEE Computer Society.

- [21] IBM. Expression trees. https://www.ibm.com/docs/en/zos/3.1.0?topic=example-expression-trees, 2023.

- [22] John Jacobson, Martin Burtscher, and Ganesh Gopalakrishnan. Hirace: Accurate and fast data race checking for gpu programs. In _Proceedings of the International Conference for High Performance Computing, Networking, Storage, and Analysis_ , SC ’24. IEEE Press, 2024.

- [23] Zheming Jin and Jeffrey S. Vetter. A benchmark suite for improving performance portability of the sycl programming model. In _2023 IEEE International Symposium on Performance Analysis of Systems and Software (ISPASS)_ , pages 325–327, 2023.

- [24] Aditya K. Kamath and Arkaprava Basu. iguard: In-gpu advanced race detection. In _Proceedings of the ACM SIGOPS 28th Symposium on Operating Systems Principles_ , SOSP ’21, page 49–65, New York, NY, USA, 2021. Association for Computing Machinery.

- [25] Aditya K. Kamath, Alvin A. George, and Arkaprava Basu. Scord: a scoped race detector for gpus. In _Proceedings of the ACM/IEEE 47th Annual International Symposium on Computer Architecture_ , ISCA ’20, page 1036–1049. IEEE Press, 2020.

- [26] David Koester and Bob Lucas. Random access. https://icl.utk.edu/projectsfiles/hpcc/RandomAccess/.

- [27] Michalis Kokologiannakis, Iason Marmanis, Vladimir Gladstein, and Viktor Vafeiadis. Truly stateless, optimal dynamic partial order reduction. _Proc. ACM Program. Lang._ , 6(POPL), January 2022.

- [28] Chris Lattner, Mehdi Amini, Uday Bondhugula, Albert Cohen, Andy Davis, Jacques Pienaar, River Riddle, Tatiana Shpeisman, Nicolas Vasilache, and Oleksandr Zinenko. Mlir: scaling compiler infrastructure for domain specific computation. In _Proceedings of the 2021 IEEE/ACM International Symposium on Code Generation and Optimization_ , CGO ’21, page 2–14. IEEE Press, 2021.

- [29] Thomas Lengauer and Robert E. Tarjan. A fast algorithm for finding dominators in a flowgraph. _ACM Transactions on Programming Languages and Systems_ , 1(1):121–141, 1979.

- [30] Guodong Li and Ganesh Gopalakrishnan. Scalable smtbased verification of gpu kernel functions. In _Proceedings of the Eighteenth ACM SIGSOFT International Symposium on Foundations of Software Engineering_, FSE ’10, page 187–196, New York, NY, USA, 2010. Association for Computing Machinery.

- [31] Guodong Li, Peng Li, Geof Sawaya, Ganesh Gopalakrishnan, Indradeep Ghosh, and Sreeranga P. Rajan. Gklee: concolic verification and test generation for gpus. In _Proceedings of the 17th ACM SIGPLAN Symposium on Principles and Practice of Parallel Programming_, PPoPP ’12, page 215–224, New York, NY, USA, 2012. Association for Computing Machinery.

- [32] Pengcheng Li, Xiaoyu Hu, Dong Chen, Jacob Brock, Hao Luo, Eddy Z. Zhang, and Chen Ding. Ld: Lowoverhead gpu race detection without access monitoring. _ACM Trans. Archit. Code Optim._, 14(1), March 2017.

- [33] Christopher Lidbury and Alastair F. Donaldson. Dynamic race detection for c++11. In _Proceedings of the 44th ACM SIGPLAN Symposium on Principles of Programming Languages_, POPL ’17, page 443–457, New York, NY, USA, 2017. Association for Computing Machinery.

- [34] Dennis Liew, Tiago Cogumbreiro, and Julien Lange. Sound and partially-complete static analysis of dataraces in gpu programs. _Proc. ACM Program. Lang._, 8(OOPSLA2), October 2024.

- [35] Yiqian Liu, Noushin Azami, Corbin Walters, and Martin Burtscher. The indigo program-verification microbenchmark suite of irregular parallel code patterns. In _2022 IEEE International Symposium on Performance Analysis of Systems and Software (ISPASS)_, pages 24–34, 2022.

- [36] Shan Lu, Soyeon Park, Eunsoo Seo, and Yuanyuan Zhou. Learning from mistakes: a comprehensive study on real world concurrency bug characteristics. _SIGOPS Oper. Syst. Rev._, 42(2):329–339, March 2008.

- [37] Shan Lu, Joseph Tucek, Feng Qin, and Yuanyuan Zhou. Avio: detecting atomicity violations via access interleaving invariants. In _Proceedings of the 12th International Conference on Architectural Support for Programming Languages and Operating Systems_, ASPLOS XII, page 37–48, New York, NY, USA, 2006. Association for Computing Machinery.

- [38] LLVM MLIR. Mlir mlir::dominanceinfo class reference. https://mlir.llvm.org/doxygen/classmlir_1_1DominanceInfo.html, 2025.

- [39] LLVM MLIR. Mlir mlir::value class reference. https://mlir.llvm.org/doxygen/classmlir_1_1Value.html, 2025.

- [40] William S. Moses, Lorenzo Chelini, Ruizhe Zhao, and Oleksandr Zinenko. Polygeist: Raising c to polyhedral mlir. In _Proceedings of the ACM International Conference on Parallel Architectures and Compilation Techniques_, PACT ’21, New York, NY, USA, 2021. Association for Computing Machinery.

- [41] Ajay Nayak and Arkaprava Basu. Over-synchronization in gpu programs. In _2024 57th IEEE/ACM International Symposium on Microarchitecture (MICRO)_, pages 795–809, 2024.

- [42] NVIDIA. Gpus everywhere. https://blogs.nvidia.com/blog/2017/05/08/microsoft-azure-gpu-instances/, 2019.

- [43] NVIDIA. Compute sanitizer. https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html, 2025.

- [44] NVIDIA. Cuda c++ programming guide. https://docs.nvidia.com/cuda/cuda-c-programming-guide/, 2025.

- [45] NVIDIA. Cuda samples. https://docs.nvidia.com/cuda/cuda-samples/, 2025.

- [46] NVIDIA. Tuning cuda applications for volta. https://docs.nvidia.com/cuda/volta-tuning-guide/index.html, 2025.

- [47] Yuanfeng Peng, Vinod Grover, and Joseph Devietti. Curd: a dynamic cuda race detector. _SIGPLAN Not._, 53(4):390–403, June 2018.

- [48] Laurent Perron and Frédéric Didier. Cp-sat. https://developers.google.com/optimization/cp/cp_solver/, 2024.

- [49] Mirco Ravanelli, Titouan Parcollet, and Yoshua Bengio. The pytorch-kaldi speech recognition toolkit. In _ICASSP 2019 - 2019 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)_, pages 6465–6469, 2019.

- [50] Stefan Savage, Michael Burrows, Greg Nelson, Patrick Sobalvarro, and Thomas Anderson. Eraser: a dynamic data race detector for multithreaded programs. _ACM Trans. Comput. Syst._, 15(4):391–411, November 1997.

- [51] Konstantin Serebryany and Timur Iskhodzhanov. Threadsanitizer: data race detection in practice. In _Proceedings of the Workshop on Binary Instrumentation and Applications_, WBIA ’09, page 62–71, New York, NY, USA, 2009. Association for Computing Machinery.

- [52] Tyler Sorensen. Gklee tests. https://github.com/Geof23/Gklee/blob/master/Gklee/CUDA/Benchmarks/Misc_Test/Tyler, 2013.

- [53] Haining Tong, Natalia Gavrilenko, Hernan Ponce de Leon, and Keijo Heljanko. Towards unified analysis of gpu consistency. In _Proceedings of the 29th ACM International Conference on Architectural Support for Programming Languages and Operating Systems, Volume 4_, ASPLOS ’24, page 329–344, New York, NY, USA, 2025. Association for Computing Machinery.

- [54] Haris Volos, Andres Jaan Tack, Michael M. Swift, and Shan Lu. Applying transactional memory to concurrency bugs. _SIGPLAN Not._, 47(4):211–222, March 2012.

- [55] Benjamin P. Wood, Luis Ceze, and Dan Grossman. Lowlevel detection of language-level data races with lard. In _Proceedings of the 19th International Conference on Architectural Support for Programming Languages and Operating Systems_, ASPLOS ’14, page 671–686, New York, NY, USA, 2014. Association for Computing Machinery.

- [56] Mingyuan Wu, Yicheng Ouyang, Husheng Zhou, Lingming Zhang, Cong Liu, and Yuqun Zhang. Simulee: detecting cuda synchronization bugs via memory-access modeling. In _Proceedings of the ACM/IEEE 42nd International Conference on Software Engineering_, ICSE ’20, page 937–948, New York, NY, USA, 2020. Association for Computing Machinery.

- [57] Wei Zhang, Junghee Lim, Ramya Olichandran, Joel Scherpelz, Guoliang Jin, Shan Lu, and Thomas Reps. Conseq: detecting concurrency bugs through sequential errors. _SIGPLAN Not._, 46(3):251–264, March 2011.

- [58] Mai Zheng, Vignesh T. Ravi, Feng Qin, and Gagan Agrawal. Grace: a low-overhead mechanism for detecting data races in gpu programs. _SIGPLAN Not._, 46(8):135–146, February 2011.

- [59] Mai Zheng, Vignesh T. Ravi, Feng Qin, and Gagan Agrawal. Gmrace: Detecting data races in gpu programs via a low-overhead scheme. _IEEE Trans. Parallel Distrib. Syst._, 25(1):104–115, January 2014.

- [60] Pin Zhou, Radu Teodorescu, and Yuanyuan Zhou. Hard: Hardware-assisted lockset-based race detection. In _2007 IEEE 13th International Symposium on High Performance Computer Architecture_, pages 121–132, 2007.

## A Supporting Scoped Operations

## A.1 Background on scopes

Synchronizing across all the threads of a GPU kernel is slow and often unnecessary due to the GPU’s hierarchical programming paradigm. Modern GPUs thus support _scopes_ that enable programmers to qualify synchronization operations ( _e.g.,_ fence, atomic) with a scope qualifier. CUDA exposes three scopes to the programmer – block, device, and system. The scope of an operation is the set of threads that are guaranteed to observe the effect of that operation. For example, block-scoped operations ( _e.g.,_ atomicCAS_block) synchronize threads within the threadblock of the issuing thread. In contrast, device-scoped operations ( _e.g.,_ atomicCAS) synchronize all the threads of a GPU kernel. The system scope synchronizes threads across all the GPUs ( _i.e.,_ multi-GPU systems) and CPUs. HGRD focuses on programs that run on a single GPU. Thus, it limits the scope qualifier to block and device.

**Table 5:** Scope-extended methods to detect races.

| **Method**    | **Expectation**                                                    |
| ------------- | ------------------------------------------------------------------ |
| syn(A, scope) | get acquire-release for access A that is at least as wide as scope |

## A.2 Extending HGRD with scoped operations

**_Preliminary race checks C1_ :** In this step, HGRD checks if the constituent accesses of an access pair are both atomic operations. It extends these checks to consider scope, which is set based on the type of race that the access pair may not participate in. For example, to avoid all race checks ( **Trivially race-free** condition, Section 6.1 of the main paper) for an access pair, HGRD uses device scope. This checks if the constituent accesses are both device-scoped atomic operations. Further, it uses block scope to avoid intra-threadblock and intra-warp race checks for an access pair ( **Avoiding intrathreadblock and intra-warp checks** condition). This checks if the constituent accesses are both either block- or devicescoped atomic operations.

**_Scoped acquire-release_ :** HGRD associates a scope qualifier with acquire-release synchronization operations. The scope of acquire or release operations is the narrower of the scopes of its constituent atomic and fence operations. For example, if an acquire is implemented using a block-scoped atomic and a device-scoped fence, the scope of acquire is block.

Similarly, the scope of a lock is the narrower scope of its acquire and release operations. For example, if a lock has a device-scoped acquire and a block-scoped release, the scope of the lock is considered to be block.

HGRD enhances the conditions for checking races in the presence of acquire-release to be aware of scopes. For example, to prevent an inter-threadblock conflict between an access pair, the constituting data accesses _must_ be guarded by an acquire-release with device scope. If HGRD finds a block-scoped acquire-release guarding these data accesses, it declares a race due to _insufficient_ scope.

**_Scoped synchronization C5_ :** If HGRD finds a conflicting access pair (Section 6.4, main paper), it then checks if the race exists in the presence of _scoped_ acquire-release synchronization. Recall that this involves synchronization, typically achieved through locks or a producer-consumer pattern. This step additionally receives the type of conflict found in the previous step (edge from ‘conflict?’ to ‘Generate constraints for acquire-release’ in Figure 6, main paper). The scope of acquire-release operations must be at least as wide as the conflict detected for the access pair (discussed earlier). HGRD infers this from the type of conflict detected. The required scope of acquire-release is device for inter-threadblock races, and at least block for intra-threadblock and intra-warp races. With this, HGRD establishes the minimum (width) scope of acquire-release required to synchronize the access pair.

To find the scoped acquire-release (synchronization) accesses, HGRD extends the _syn_ method to receive the scope argument (Table 5). It returns the acquire/release operations with the required scope that guards the data access (if present). Specifically, it checks for the presence of atomic and fence operations that are at least as wide as the required scope. This check ensures that _syn_ never returns an insufficiently scoped acquire/release operation.

**Figure 10:** Getting scoped acquire/release for an access.

Let us trace the _syn_ function for an access to get a devicescoped lock access (Figure 10, line 15). First, HGRD invokes the getAcquire method to find a device scope acquire access (line 16). Recall that an acquire consists of an atomicCAS followed by a fence operation [44]. This _backward_ traces the kernel code’s MLIR from the data access to: First, it looks for a device-scoped fence that dominates the data access (lines 4-5). Next, it looks for a device-scoped atomicCAS that dominates the data access (lines 8-9), only if the required fence is found. If this pattern is found, HGRD returns the access corresponding to the atomicCAS (line 11). Otherwise, it returns a NULL access (line 13). Similarly, HGRD invokes the getRelease method to find the access corresponding to a device-scoped release operation (not shown). The rest of the _syn_ method is similar to Figure 9 in the main paper. The same extensions apply to the producer-consumer pattern (not shown in the figure).

Recall that, for a race to exist, the synchronization accesses corresponding to the conflicting access pair must map to different addresses (indices), _i.e.,_ inequality. HGRD generates constraints from the corresponding _scoped_ synchronization accesses (similar to Section 6.5 of the main paper). For example, if the detected race is inter-threadblock, HGRD checks if a device-scoped synchronization access is available. The inequality is considered trivially true if the synchronization accesses are not available. Otherwise, it generates constraints from the synchronization accesses.
