# GEMMbench: a framework for reproducible and collaborative benchmarking of matrix multiplication

> **Paper metadata**
>
> - **Authors:** Anton Lokhmotov
> - **Published:** 2015-11-12
> - **Venue:** arXiv (no publication venue in its registry records)
> - **Identifier:** `arXiv:1511.03742v2`
> - **Source URL:** https://arxiv.org/abs/1511.03742v2
> - **Edition:** arxiv:1511.03742v2
> - **Ingest source:** `README/Papers/pdfs/2015-lokhmotov-gemmbench-framework-reproducible-collaborative-benchmarki.pdf`
> - **PDF SHA-256:** `92b3cd3c30f9addde107b8685b60155dd440e08b74929834b1df9e46555f16b5`
> - **Evidence Digest:** `29f9a95da91ae7a32d5e0d10327740b71a3144a3dd34fbf6a697ad7eedf4f858`
> - **Ingested:** 2027-01-01
> - **Transcription method:** pymupdf4llm + clean-pdf-http.py (accounts/fireworks/routers/deepseek-v4p1-flash-1214-ultrafast, gated by check-cleanup.py)

## Related repository material

- **Plan & brief:** [Plan 002 — Verification pipeline](../Plans/002-verification-pipeline-and-ergonomics-plan.md) · [Research brief](../Guides/.briefs/inference-verification-methodology-find-papers-brief.md) — this search collected the paper for its kernel, scheduler or measurement verification method.

---

# GEMMbench: a framework for reproducible and collaborative benchmarking of matrix multiplication

```
https://github.com/dividiti/gemmbench
```

Anton Lokhmotov, `dividiti anton@dividiti.com`

ideaSpace West

3 Charles Babbage Road Cambridge, CB3 0GT

United Kingdom

## ABSTRACT

The generic matrix-matrix multiplication (GEMM) is arguably the most popular computational kernel of the 20th century. Yet, surprisingly, no common methodology for evaluating GEMM performance has been established over the many decades of using GEMM for comparing architectures, compilers and ninja-class programmers.

We introduce GEMMbench, a framework and methodology for evaluating performance of GEMM implementations. GEMMbench is implemented on top of Collective Knowledge (CK), a lightweight framework for reproducible and collaborative R&D in computer systems. Using CK allows the R&D community to crowdsource hand-written and compilergenerated GEMM implementations and to study their performance across multiple platforms, data sizes and data types. Our initial implementation supports hand-written OpenCL kernels operating on matrices consisting of single- and doubleprecision floating-point values, and producing single or multiple output elements per work-item (via thread coarsening and vectorization).

## General Terms

Software

## 1. MOTIVATION

The generic matrix-matrix multiplication (GEMM) is given by the equation:

$$C = \alpha A \times B + \beta C$$

where $A$, $B$ and $C$ are matrices, and $\alpha$ and $\beta$ are scalars.

GEMM is arguably the most popular computational kernel of the 20th century. The apparent simplicity of GEMM has haunted generation after generation of researchers who have evaluated its performance on generation after generation of computer systems,<sup>1</sup> while uncovering layer after layer of its hidden complexity. For example, discovering the beneficial effects of cache blocking on GEMM performance [7] has fuelled research on locality optimizations in compilers for many years.

Yet, surprisingly, no common methodology for evaluating GEMM performance has been established over the many decades of using this kernel for comparing architectures, compilers and ninja-class programmers. Consequently, the reader of a report presenting GEMM results is often left wondering:

- Was the kernel specialized, for example, to _C_ = _A×B_ ? (In other words, _α_ = 1 and _β_ = 0.)

- Which of the data types were used: single precision (SGEMM), double precision (DGEMM), complex single precision (CGEMM), or complex double precision (ZGEMM)?

- Which data layouts were used: normal (N) or transposed (T)?<sup>2</sup> If transposed, did the execution time include the overhead for transposition?

- Which data shapes were used: square or rectangular? If rectangular, did the execution time depend on the ratio between the dimensions?

- Which data sizes were used: small or large?

- On a system with caches, did ‘large’ result in cache thrashing; did ‘small’ result in good locality (no thrashing)?

- On a heterogeneous system equipped with a discrete accelerator, did the execution time include the overhead for copying the data to the accelerator and back, or only the kernel execution time?

1Conveniently, both for researchers and computer systems a generation means 3–4 years.

> 2For matrices stored in row-major order, _C_ = _αA×BT_ + _βC_ typically results in better locality, because _B_<sup>_T_</sup> is read rowwise.

- Did the evaluation include power or energy measurements?

- If a diesel generator was used to get the system running, how many megaflops per gallon were they getting?<sup>3</sup>

- More seriously, have we achieved significant improvements in energy efficiency of floating-point operations over the last decade?<sup>4</sup>

- How much human effort and ingenuity was involved in writing the kernel or in implementing the compiler that generated the kernel?

- Can we compare the generators, for example, based on polyhedral compilation [1] and functional expression rewriting [9] in a fair way (including code quality, code generation time and robustness)?

- Can we evaluate the generators against ninja-class programmers [5] or vendor libraries?

- Have we used all the tricks up our sleeves to get the fastest GEMM implementation for our hardware and problem at hand?

- Can we _adapt_ our GEMM implementations to work well across a range of architectures, data types, data sizes, etc.?

## 2. IMPLEMENTATION

The GEMMbench framework reads from a JSON file the metadata describing a kernel. The JSON file specifies the data type (`S` or `D`), the layout of the matrices (`N` or `T`), the thread-coarsening configuration (`di` for the number of rows and `dj` for the number of columns in a block computed by a single work-item), and so on.

For example, the SGEMM kernel that assumes that _A_ is non-transposed and _B_ is transposed and outputs a single element per work-item:

```
kernel void gemm(
global float const * restrict A,
global float const * restrict B,
global float * restrict C,
float alpha, float beta, uint n)
{
const uint j = get_global_id(0);
const uint i = get_global_id(1);
float ABij = 0.0f;
for (uint k = 0; k < n; k += 1)
{
ABij += A[i*n + k] * B[j*n + k];
}
C[i*n + j] = alpha * ABij + beta * C[i*n + j];
}
```

is described by the following metadata:

```
{
"name" : "SGEMM_NT_1x1",
"file" : "SGEMM_NT_1x1.cl",
"type" : "S",
"transA" : "N",
"transB" : "T",
"dj" : 1,
"di" : 1
}
```

See further examples in the `dataset` entries of the GEMMbench repository.<sup>6</sup>

## 3. INSTALLATION

## 3.1 Install Collective Knowledge

Install Collective Knowledge (CK) _e.g._ :<sup>7</sup>

```
$ export CK_REPOS=~/CK
$ mkdir $CK_REPOS
$ export CK_ROOT=$CK_REPOS/ck
$ git clone https://github.com/ctuning/ck.git $CK_ROOT
$ export PATH=$CK_ROOT/bin:$PATH
$ ck status
Your version is up-to-date: V1.6.12
```

> 6 `https://github.com/dividiti/gemmbench/tree/master/dataset`

> 7See `http://github.com/ctuning/ck` for alternative instructions.

For using CK in Python scripts (_e.g._ with IPython Notebook):

```
$ cd $CK_ROOT && sudo python setup.py install
$ python -c "import ck.kernel as ck; print ck.version({})[’version_str’]"
1.6.12
```

## 3.2 Install GEMMbench

Install GEMMbench along with other CK repositories it depends upon: `ck-autotuning`, `ck-env`, _etc._

```
$ ck pull repo:gemmbench \
--url=https://github.com/dividiti/gemmbench
```

## 3.3 Register OpenCL driver

Register an (already installed) OpenCL driver _e.g._:

```
$ ck find soft:lib.opencl*
~/CK/ck-env/soft/lib.opencl.linux
...
$ ck setup soft:lib.opencl.linux
```

Enter the OpenCL driver version (a string to identify it later). Enter the path to `libOpenCL.so` without `lib` _e.g._ `/usr` for `libOpenCL.so` in `/usr/lib`.

## 3.4 Customize platform scripts

Take a look at one of the available scripts for disabling frequency and voltage scaling (DVFS) and fixing the frequencies:

```
$ ck find platform.init:*
~/CK/ck-autotuning/platform.init/generic-android
~/CK/ck-autotuning/platform.init/chromebook-ubuntu
~/CK/ck-autotuning/platform.init/generic-odroid
~/CK/ck-autotuning/platform.init/generic-linux
```

Customize the scripts called from `ck-set-performance` (you may leave them blank initially) and add them to the system path _e.g._:

```
$ cp ~/CK/ck-autotuning/platform.init/generic-linux \
~/CK/ck-autotuning/platform.init/my-linux-platform
...
$ export PATH=$PATH:\
~/CK/ck-autotuning/platform.init/my-linux-platform
```

(Ensure the scripts are executable.)

## 3.6 Run GEMMbench

To run GEMMbench with the default parameters:

```
$ ck run program:gemmbench-cl-launcher-1.0
```

Select the default command (press “Enter”), one of the four currently supported “flavours” (SGEMM NN, SGEMM NT, DGEMM NN, DGEMM NT), and finally one of the kernel variants.

To override the default parameters, use _e.g._

```
$ ck run program:gemmbench-cl-launcher-1.0 \
--extra_run_cmd="-p 1 -d 1 -n 512 -lws 4,16"
```

to run on platform 1, device 1, with the matrix order of 512 and the local work size of `(4,16)`.

## 3.7 Run SGEMM experiments

```
$ ck find script:SGEMM*
~/CK/gemmbench/script/SGEMM_NT
$ cd ~/CK/gemmbench/script/SGEMM_NT
$ ./_clean_program_pipeline.sh
$ ./_setup_program_pipeline.sh
...
Pipeline is ready!
$ ./explore-f-n.sh
$ ./explore-n-lws.sh
```

## 3.8 How to reproduce?

To replay our experiments, obtain our experimental data for this paper:

- `$ ck pull repo:gemmbench-adapt16 \`

- `--url=https://github.com/dividiti/gemmbench-adapt16`

- `$ ck find experiment:SGEMM_NT*`

- `~/CK/gemmbench-adapt16/experiment/SGEMM_NT-explore-f-n ~/CK/gemmbench-adapt16/experiment/SGEMM_NT-explore-n-lws`

Start the CK web server:

- `$ ck start web`

Open `http://localhost:3344` in a web browser. Select `gemmbench-adapt16` in the “Repository” dropdown menu. Open `SGEMM_NT-explore-f-n` or `SGEMM_NT-explore-n-lws` .<sup>8</sup> Select `gemmbench-view` in the“Select experiment view”menu under a QR code.

## 3.5 Compile GEMMbench

To compile GEMMbench:

- `$ ck compile program:gemmbench-cl-launcher-1.0`

(The cJSON and xOpenME libraries should be installed automatically the first time you compile GEMMbench.)

The table shows one experiment (with a number of statistical repetitions) per row. Click on a “Copy to clipboard” button in the rightmost column to obtain a command to replay

> 8You can also go directly to `http://localhost: 3344/?wcid=bc0409fb61f0aa82:8bcbe025bd8803c2` or `http://localhost:3344/?wcid=bc0409fb61f0aa82: a697f73cf4392f23` .

the corresponding experiment.<sup>9</sup> For example, to replay the intermittently failing experiment mentioned in Section 4.6, run:

### `$ ck replay \ experiment:8bcbe025bd8803c2 --point=ca4a5dbe25613c7d`

## 4. EVALUATION

We demonstrate using the GEMMbench framework for evaluating 3 SGEMM NT OpenCL kernels on a Hardkernel Odroid XU3 board (Table 1).<sup>10</sup>

## 4.1 Evaluation platform

The Odroid XU3 board has 4 integrated power consumption sensors:

- for the LPDDR3 RAM;

- for the CPU cluster 0 comprised of 4 ARM Cortex-A7 (“LITTLE”) cores;

- for the CPU cluster 1 comprised of 4 ARM Cortex-A15 (“big”) cores;

- for both the GPU cluster 0 and the GPU cluster 1 comprised respectively of 4 and 2 ARM Mali-T628 cores.

We reused the _pipeline_ functionality of the underlying Collective Knowledge framework to conduct experiments under controlled conditions. We ran the SGEMM kernels on the GPU cluster 0 (OpenCL device 0); we disabled dynamic voltage and frequency scaling (DVFS) and set the frequency to the maximum of 600 MHz. Likewise, we set the CPU governors to the performance mode and the CPU frequencies to the maximum.

## 4.2 OpenCL kernels

The SGEMM NT kernels are contained in 3 separate files:

- `SGEMM_NT_1x1.cl`: a naïve version shown in Section 2 which computes a single element of matrix _C_ per work-item;
- `SGEMM_NT_4x1.cl`: a vectorised version which computes a vector of four adjacent elements of matrix _C_ per work-item;
- `SGEMM_NT_4x1_barrier.cl`: a similarly vectorised version which synchronises work-items in a work-group with a barrier to improve cache utilisation [6].<sup>11</sup>

> 9Section 4 explains the meaning of most other columns.

> 10 `http://www.hardkernel.com/main/products/prdt_info.php?g_code=G140448267127`

> 11 `http://malideveloper.arm.com/downloads/GPU_Pro_5/GronqvistLokhmotov_white_paper.pdf`

## 4.3 Varying the matrix order

For the first set of experiments (using the `explore-f-n` script), we varied the matrix order from 64 to 1024, _i.e._ performed experiments for the matrix dimensions ranging from 64 _×_ 64 to 1024 _×_ 1024. We fixed the OpenCL local work size (work-group size) to (8, 8), which, depending on the register usage, supports up to four concurrently executing work-groups per Mali-T628 core [6].

Columns 0–3 of Table 2 show the raw results in Gflops/s from 4 statistical repetitions (under the same experimental conditions); column 4 shows the mean for each experiment (computed using `pandas.mean()`); column 5 shows the standard deviation (computed using `pandas.std()`). Figure 1 shows the means as a bar plot with the error bars taken from the standard deviations.

Across the matrix orders, the `SGEMM_NT_1x1.cl` program achieved low but stable performance up to 3 Gflops/s. The `SGEMM_NT_4x1.cl` program achieved over 12 Gflops/s but its performance dropped dramatically for the matrix orders that were a multiple of 256: 256, 512, 768 and 1024. In addition, it exhibited high performance variation for the matrix orders of 256 and 896. The `SGEMM_NT_4x1_barrier.cl` program achieved up to 11.5 Gflops/s. Importantly, it maintained high performance of 9–10 Gflops/s for the matrix orders above 256.

## 4.4 Varying the local work size

For the second set of experiments (using the `explore-n-lws` script), we varied the local work size (work-group size) for the `SGEMM_NT_4x1_barrier.cl` program and 4 values of the matrix order. Table 2 shows a bar plot with the local work size varied from 16 to 128 work-items per work-group. For page size limits, Figure 3 shows the raw data only for the local work size of up to 64 work-items per work-group.

Overall, by exploring the local work size space we were able to achieve up to 20% performance improvement over our default of (8, 8). But rather than using exhaustive search we could guide it from a small number of experiments, as motivated by the following observations.

Initially, we started exploring the local work size space with the first dimension _j ≥_ 2. We then noticed that using the local work size of (_sl, sh_), where _sl < sh_, was faster than using (_sh, sl_). For example, using (2, 16) was 1.5 −−3 times faster than using (16, 2); using (1, 16) even resulted in the record 11.9 Gflops/s for this program. We run more experiments with _sl_ = 1, 2 and discerned an interesting pattern: for small local work sizes (16 and 32), we got the best performance with _sl_ = 1; for larger local work sizes (64 and 128), we got the best performance with _sl_ = 4. We could use “predictive analytics” to discern at least the “first-order” effect of the preference for using (_sl, sh_), where _sl < sh_, but perhaps also the “second-order” effect.<sup>12</sup>

## 4.5 Comparing energy consumption

Using the integrated sensors on the Odroid XU3 board, we estimated energy consumption for the program region that

> 12This is left as an exercise for the reader.

**Table 1: Experimental platform: Hardkernel Odroid XU3 board.**

| Hardware                    |                                      |
| --------------------------- | ------------------------------------ |
| System-on-chip (SoC)        | Samsung Exynos 5422                  |
| GPU cluster 0 (“device 0”)  | ARM Mali-T628, 4 cores, _≤_600 MHz   |
| GPU cluster 1 (“device 1”)  | ARM Mali-T628, 2 cores, _≤_600 MHz   |
| CPU cluster 0 (“LITTLE”)    | ARM Cortex-A7, 4 cores, _≤_1400 MHz  |
| CPU cluster 1 (“big”)       | ARM Cortex-A15, 4 cores, _≤_2000 MHz |
| LPDDR3 RAM                  | 2 GiB, _≤_14.9 Gbytes/s              |
| **Software**                |                                      |
| Board support package (BSP) | 2015-02-25                           |
| Ubuntu Linux                | 14.04.1 (updated to 14.04.3)         |
| Linux kernel                | 3.10.69                              |
| OpenCL version              | 1.1 Full Profile                     |
| OpenCL driver               | 4.0 (BSP default)                    |
| Host compiler               | Clang++ 3.6                          |

**Table 2: The <u>performance</u> of 3 SGEMM NT kernels.**

| **OpenCL program**      | **Local work size** | **Matrix order** | 0      | 1      | 2      | 3      | mean     | std      |
| ----------------------- | ------------------- | ---------------- | ------ | ------ | ------ | ------ | -------- | -------- |
| SGEMM NT 1x1.cl         | (8, 8)              | 64               | 2.954  | 2.966  | 2.957  | 2.958  | 2.95875  | 0.005123 |
|                         |                     | 96               | 2.687  | 2.709  | 2.655  | 2.684  | 2.68375  | 0.022172 |
|                         |                     | 128              | 3.086  | 2.863  | 3.030  | 3.071  | 3.01250  | 0.102439 |
|                         |                     | 192              | 2.947  | 2.954  | 2.962  | 2.966  | 2.95725  | 0.008461 |
|                         |                     | 256              | 2.792  | 2.765  | 2.791  | 2.843  | 2.79775  | 0.032653 |
|                         |                     | 384              | 2.846  | 2.820  | 2.783  | 2.819  | 2.81700  | 0.025884 |
|                         |                     | 512              | 2.532  | 2.382  | 2.474  | 2.431  | 2.45475  | 0.063757 |
|                         |                     | 640              | 2.741  | 2.788  | 2.746  | 2.749  | 2.75600  | 0.021587 |
|                         |                     | 768              | 2.769  | 2.747  | 2.779  | 2.758  | 2.76325  | 0.013817 |
|                         |                     | 896              | 2.726  | 2.659  | 2.732  | 2.739  | 2.71400  | 0.037050 |
|                         |                     | 1024             | 2.663  | 2.591  | 2.614  | 2.606  | 2.61850  | 0.031161 |
| SGEMM NT 4x1.cl         |                     | 64               | 10.393 | 10.207 | 10.130 | 10.299 | 10.25725 | 0.113855 |
|                         |                     | 96               | 10.726 | 10.596 | 10.429 | 10.494 | 10.56125 | 0.129567 |
|                         |                     | 128              | 12.115 | 12.139 | 12.141 | 12.225 | 12.15500 | 0.048139 |
|                         |                     | 192              | 8.952  | 11.737 | 11.070 | 11.340 | 10.77475 | 1.245662 |
|                         |                     | 256              | 4.038  | 4.002  | 4.026  | 3.363  | 3.85725  | 0.329840 |
|                         |                     | 384              | 10.412 | 10.350 | 10.373 | 10.339 | 10.36850 | 0.032275 |
|                         |                     | 512              | 1.863  | 1.821  | 1.824  | 1.858  | 1.84150  | 0.022068 |
|                         |                     | 640              | 2.932  | 10.388 | 2.886  | 2.886  | 4.77300  | 3.743396 |
|                         |                     | 768              | 1.982  | 1.916  | 2.818  | 1.960  | 2.16900  | 0.433536 |
|                         |                     | 896              | 10.337 | 10.336 | 1.990  | 8.916  | 7.89475  | 3.993049 |
|                         |                     | 1024             | 1.531  | 1.575  | 1.539  | 1.572  | 1.55425  | 0.022500 |
| SGEMM NT 4x1 barrier.cl |                     | 64               | 5.742  | 5.746  | 5.833  | 5.728  | 5.76225  | 0.047794 |
|                         |                     | 96               | 7.680  | 7.840  | 7.867  | 7.835  | 7.80550  | 0.084839 |
|                         |                     | 128              | 10.969 | 11.587 | 11.722 | 11.280 | 11.38950 | 0.335844 |
|                         |                     | 192              | 8.580  | 8.180  | 8.413  | 8.165  | 8.33450  | 0.199193 |
|                         |                     | 256              | 9.053  | 9.263  | 9.772  | 9.530  | 9.40450  | 0.313252 |
|                         |                     | 384              | 10.075 | 9.997  | 9.991  | 9.989  | 10.01300 | 0.041473 |
|                         |                     | 512              | 9.327  | 9.263  | 9.272  | 9.109  | 9.24275  | 0.093546 |
|                         |                     | 640              | 9.895  | 9.875  | 9.822  | 9.798  | 9.84750  | 0.045141 |
|                         |                     | 768              | 9.817  | 9.869  | 9.882  | 9.809  | 9.84425  | 0.036619 |
|                         |                     | 896              | 9.840  | 9.781  | 9.806  | 9.800  | 9.80675  | 0.024595 |
|                         |                     | 1024             | 9.829  | 9.855  | 9.765  | 9.780  | 9.80725  | 0.041955 |

**Figure 1: The performance of 3 SGEMM NT kernels.**

**Table 3: The <u>performance</u> of `SGEMM_NT_4x1_barrier.cl` work-group sizes with up to 64 work-items.**

| **LWS** _j × i_ | **LWS** _j_ | **LWS** _i_ | **Order** | 0      | 1      | 2      | 3      | mean     | std      |
| --------------- | ----------- | ----------- | --------- | ------ | ------ | ------ | ------ | -------- | -------- |
| 16              | 1           | 16          | 128       | 11.833 | 11.689 | 11.880 | 11.754 | 11.78900 | 0.084542 |
|                 |             |             | 256       | 10.670 | 10.562 | 10.198 | 10.800 | 10.55750 | 0.258665 |
|                 |             |             | 384       | 10.853 | 10.633 | 10.732 | 10.800 | 10.75450 | 0.094940 |
|                 |             |             | 512       | 10.035 | 10.103 | 10.311 | 10.067 | 10.12900 | 0.124472 |
|                 | 4           | 4           | 128       | 8.486  | 10.376 | 11.008 | 7.944  | 9.45350  | 1.469935 |
|                 |             |             | 256       | 7.748  | 7.828  | 8.131  | 7.843  | 7.88750  | 0.167604 |
|                 |             |             | 384       | 7.451  | 7.722  | 7.369  | 7.428  | 7.49250  | 0.156849 |
|                 |             |             | 512       | 6.648  | 6.653  | 6.597  | 6.603  | 6.62525  | 0.029330 |
| 32              | 1           | 32          | 128       | 11.225 | 10.983 | 10.969 | 10.737 | 10.97850 | 0.199328 |
|                 |             |             | 256       | 10.741 | 10.896 | 10.764 | 10.666 | 10.76675 | 0.095789 |
|                 |             |             | 384       | 10.886 | 10.828 | 10.848 | 10.918 | 10.87000 | 0.040033 |
|                 |             |             | 512       | 10.604 | 10.511 | 10.657 | 10.233 | 10.50125 | 0.188740 |
|                 | 2           | 16          | 128       | 10.183 | 10.987 | 11.149 | 11.251 | 10.89250 | 0.485330 |
|                 |             |             | 256       | 10.236 | 10.243 | 10.098 | 10.318 | 10.22375 | 0.091682 |
|                 |             |             | 384       | 10.773 | 10.654 | 10.705 | 10.664 | 10.69900 | 0.054043 |
|                 |             |             | 512       | 10.111 | 9.992  | 10.170 | 10.063 | 10.08400 | 0.075344 |
|                 | 4           | 8           | 128       | 10.424 | 11.690 | 11.045 | 10.785 | 10.98600 | 0.533961 |
|                 |             |             | 256       | 9.224  | 9.408  | 9.894  | 9.404  | 9.48250  | 0.287441 |
|                 |             |             | 384       | 10.033 | 9.849  | 9.897  | 9.937  | 9.92900  | 0.078111 |
|                 |             |             | 512       | 9.290  | 9.284  | 9.234  | 9.268  | 9.26900  | 0.025113 |
|                 | 8           | 4           | 128       | 8.766  | 10.441 | 8.472  | 9.847  | 9.38150  | 0.921097 |
|                 |             |             | 256       | 8.177  | 7.898  | 8.701  | 8.077  | 8.21325  | 0.345041 |
|                 |             |             | 384       | 7.450  | 7.408  | 8.062  | 7.712  | 7.65800  | 0.301051 |
|                 |             |             | 512       | 6.638  | 6.886  | 6.680  | 6.714  | 6.72950  | 0.108865 |
|                 | 16          | 2           | 128       | 6.986  | 6.005  | 7.991  | 6.799  | 6.94525  | 0.816642 |
|                 |             |             | 256       | 4.361  | 4.440  | 4.181  | 4.268  | 4.31250  | 0.112370 |
|                 |             |             | 384       | 3.986  | 3.871  | 4.051  | 3.840  | 3.93700  | 0.098593 |
|                 |             |             | 512       | 3.145  | 3.181  | 3.101  | 3.118  | 3.13625  | 0.034903 |
| 64              | 1           | 64          | 128       | 9.883  | 9.635  | 9.516  | 9.302  | 9.58400  | 0.242315 |
|                 |             |             | 256       | 10.119 | 10.210 | 10.266 | 10.147 | 10.18550 | 0.065790 |
|                 |             |             | 384       | 10.360 | 10.279 | 10.303 | 10.196 | 10.28450 | 0.068081 |
|                 |             |             | 512       | 10.047 | 9.286  | 9.982  | 10.081 | 9.84900  | 0.377574 |
|                 | 2           | 32          | 128       | 10.674 | 10.077 | 10.607 | 10.692 | 10.51250 | 0.292628 |
|                 |             |             | 256       | 10.264 | 10.707 | 10.419 | 10.335 | 10.43125 | 0.194443 |
|                 |             |             | 384       | 10.766 | 10.840 | 10.800 | 10.853 | 10.81475 | 0.039559 |
|                 |             |             | 512       | 10.426 | 10.548 | 10.636 | 10.535 | 10.53625 | 0.086110 |
|                 | 4           | 16          | 128       | 10.968 | 10.927 | 11.710 | 11.538 | 11.28575 | 0.397192 |
|                 |             |             | 256       | 9.831  | 9.857  | 10.084 | 10.328 | 10.02500 | 0.231769 |
|                 |             |             | 384       | 10.748 | 10.690 | 10.754 | 10.703 | 10.72375 | 0.032004 |
|                 |             |             | 512       | 10.057 | 10.341 | 9.944  | 10.293 | 10.15875 | 0.189481 |
|                 | 8           | 8           | 128       | 10.113 | 10.789 | 10.852 | 11.248 | 10.75050 | 0.471062 |
|                 |             |             | 256       | 9.211  | 9.021  | 8.993  | 9.329  | 9.13850  | 0.159711 |
|                 |             |             | 384       | 9.953  | 9.945  | 9.857  | 9.878  | 9.90825  | 0.047940 |
|                 |             |             | 512       | 9.253  | 8.939  | 9.097  | 9.237  | 9.13150  | 0.146218 |
|                 | 16          | 4           | 128       | 10.681 | 8.777  | 7.442  | 7.878  | 8.69450  | 1.436247 |
|                 |             |             | 256       | 7.134  | 7.419  | 7.597  | 7.564  | 7.42850  | 0.211008 |
|                 |             |             | 384       | 7.863  | 7.455  | 7.525  | 7.666  | 7.62725  | 0.180004 |
|                 |             |             | 512       | 6.591  | 6.447  | 6.691  | 6.584  | 6.57825  | 0.100224 |
|                 | 32          | 2           | 128       | 8.237  | 9.574  | 7.350  | 8.075  | 8.30900  | 0.927334 |
|                 |             |             | 256       | 4.351  | 3.869  | 4.520  | 3.943  | 4.17075  | 0.314849 |
|                 |             |             | 384       | 4.163  | 4.365  | 4.321  | 4.375  | 4.30600  | 0.098177 |
|                 |             |             | 512       | 3.075  | 2.934  | 2.944  | 3.145  | 3.02450  | 0.102861 |

launches a kernel and waits for its completion.<sup>13</sup>

give us a clue to what goes wrong here.

Table 4 shows the estimated GPU and memory energy consumption in Joules across the 3 kernels and 11 matrix orders in our first set of experiments (Section 4.3). Figure 3 focusses on the energy consumption for the orders from 384 to 1024.

For the orders of 128 and 384, when the vectorised kernels match in performance, they also match in energy consumption. For the order of 1024, however, the non-cache optimised kernel is a disaster: the cache-optimised vectorised kernel is 6 times faster and 40 times more energy efficient both for the GPU and the RAM; even the non-vectorised kernel is 75% faster, 10% more energy efficient for the GPU and 5 times for the RAM.

## 4.6 Validating the results

No benchmark should be complete without checking the results for correctness. GEMMbench includes a reference CPU implementation that an OpenCL implementation’s results are compared against. Since GEMM operates on floating-point data, the results cannot be expected to be bit-exact. Instead, the results are compared element-wise using a small _epsilon_ value _ϵ_.

Initially, we chose _ϵ_ = 10<sup>−5</sup>. Early in the development, we accidentally used the integer `abs()` function instead of the floating-point `fabs()` function. As a result, element-wise discrepancies not exceeding 1.0 would frequently go unnoticed. Once that issue was fixed, we realised that _ϵ_ = 10<sup>−5</sup> was too small a value when operating on single-precision floating-point data. Empirically, we found that _ϵ_ = 0.1 worked well in practice when the elements of the input matrices were drawn from the uniform distribution over the range (−0.5, +0.5).

Table 5 shows the maximum absolute difference found via the element-wise comparison and whether the results match under the chosen _ϵ_ = 0.1 for our first set of experiments (Section 4.3).

For the `SGEMM_NT_1x1.cl` program and the matrix order of 64, no results matched. In fact, the maximum absolute differences suggest a possible bug in either the OpenCL or the reference implementation. (Neither has been around for long or code-reviewed.)

For the `SGEMM_NT_4x1.cl` program and the matrix order of 64, the results are mixed: they twice matched and twice did not. The failures may be difficult to debug, since they are intermittent. Luckily, replaying an experimental point under the Collective Knowledge framework is a matter of running a single command<sup>14</sup> which would help investigate the failures and quickly test potential solutions.

For the `SGEMM_NT_4x1_barrier.cl` program, the results show repeatable failures for the orders of 64, 96, 192. This may

13We used a rather crude method of averaging the power consumption measurements at the start and end of the region and multiplying the average by the execution time.

> 14See the end of Section 3.8 for the command to replay this very experiment.

Returning to choosing the value of _ϵ_, we note that these results would pass under _ϵ_ = 0.2. It is likely, however, that even this _ϵ_ would need to be changed had the input values been drawn from a different distribution _e.g._ the uniform distribution over the range (−5.0, +5.0).

Rather than making an arbitrary choice of _ϵ_ for an arbitrary choice of the random distribution, we could look into defining representative datasets. Ideally, they would come from real-world problems along with precision requirements.

## 5. CONCLUSION AND OUTLOOK

We have presented GEMMbench, a framework and methodology for systematically evaluating performance of matrix multiplication implementations. Our initial implementation supports hand-written OpenCL kernels, producing single or multiple output elements per work-item (via thread coarsening and vectorization).

Our goal is to involve the community to extend GEMMbench to evaluate performance of compiler-generated OpenCL kernels, non-OpenCL implementations, library implementations and so on, across many target platforms. To this end, the underlying Collective Knowledge framework provides unique opportunities for the community to gradually gather and share valuable knowledge for optimizing performance of matrix multiplication and other programs, as well as of compilers and processors. We will build upon other strengths of the Collective Knowledge framework including support for multiple operating systems (Windows, Linux, Android and MacOS), compilers (LLVM, GCC, ICC, MSVC, _etc._ ) and interfaces to packages for data mining and predictive analytics.

Where do we start? First, we encourage the interested reader help us investigate the failures reported in Section 4.6. Eric S. Raymond’s proposition that “given enough eyeballs, all bugs are shallow”<sup>15</sup> should apply well in this case. Indeed, some of the failures may have nothing to do with numerical (in)stability. Programming errors (such as tacit assumptions) may be detected with static and dynamic analysis tools such as GPUVerify [2] and Oclgrind [8]. In the final version of this article, we will acknowledge those who help us explain the existing failures and perhaps find new ones, and of course fix them.

Second, we welcome contributions in the form of experimental data in the Collective Knowledge format. The contributors should acknowledge their compliance with the terms of use of their systems, specifically that they do not breach confidentiality.<sup>16</sup>

> 15 `https://en.wikipedia.org/wiki/The_Cathedral_and_the_Bazaar`

> 16Note that such terms are easy to overlook. For example, from a vendor’s click-through end-user license agreement: “BENCHMARKING: This Licence does not prevent you from using the Software for internal benchmarking purposes. However, you shall treat any and all benchmarking data relating to the Software, and any other results of your use or testing of the Software which are indicative of its performance, efficacy, reliability or quality, as confidential

**Table 4: The GPU & memory energy consumption of 3 SGEMM NT kernels.**

| OpenCL program | SGEMM NT 1x1.cl |                | SGEMM NT 4x1.cl |                | SGEMM NT 4x1 barrier.cl |                |
| -------------- | --------------- | -------------- | --------------- | -------------- | ----------------------- | -------------- |
| Metric         | GPU, Joules     | Memory, Joules | GPU, Joules     | Memory, Joules | GPU, Joules             | Memory, Joules |
| Matrix order   |                 |                |                 |                |                         |                |
| 64             | 0.000171        | 0.000051       | 0.000151        | 0.000044       | 0.000155                | 0.000046       |
| 96             | 0.000225        | 0.000066       | 0.000162        | 0.000048       | 0.000169                | 0.000050       |
| 128            | 0.000299        | 0.000086       | 0.000178        | 0.000054       | 0.000183                | 0.000055       |
| 192            | 0.000736        | 0.000216       | 0.000287        | 0.000107       | 0.000346                | 0.000122       |
| 256            | 0.001643        | 0.000419       | 0.001052        | 0.000403       | 0.000520                | 0.000172       |
| 384            | 0.004275        | 0.001199       | 0.001281        | 0.000360       | 0.001325                | 0.000372       |
| 512            | 0.014602        | 0.003964       | 0.015229        | 0.005248       | 0.003184                | 0.001125       |
| 640            | 0.020130        | 0.008426       | 0.015811        | 0.017664       | 0.005807                | 0.002202       |
| 768            | 0.078699        | 0.034993       | 0.230128        | 0.108379       | 0.010011                | 0.004053       |
| 896            | 0.677710        | 0.063592       | 0.163536        | 0.069416       | 0.015879                | 0.006794       |
| 1024           | 1.088290        | 0.113272       | 1.176622        | 0.497578       | 0.029643                | 0.011166       |

**Figure 3: The GPU & memory energy consumption of 3 SGEMM NT kernels.**

**Table 5: The validation of 3 SGEMM NT kernels: pandas DataFrame with raw results.**

|                         |      | Max abs diff | Match? | Max abs diff | Match? | Max abs diff | Match? | Max abs diff | Match? |
| ----------------------- | ---- | ------------ | ------ | ------------ | ------ | ------------ | ------ | ------------ | ------ |
| SGEMM NT 1x1.cl         | 64   | 4.694088e+09 | 0      | 4.694088e+09 | 0      | 2.079083e+05 | 0      | 8.029115e+31 | 0      |
|                         | 96   | 5.013380e-02 | 1      | 5.013380e-02 | 1      | 5.013380e-02 | 1      | 5.013380e-02 | 1      |
|                         | 128  | 5.014443e-02 | 1      | 5.014443e-02 | 1      | 5.014443e-02 | 1      | 5.014443e-02 | 1      |
|                         | 192  | 5.016088e-02 | 1      | 5.016088e-02 | 1      | 5.016088e-02 | 1      | 5.016088e-02 | 1      |
|                         | 256  | 5.016087e-02 | 1      | 5.016087e-02 | 1      | 5.016087e-02 | 1      | 5.016087e-02 | 1      |
|                         | 384  | 5.016086e-02 | 1      | 5.016086e-02 | 1      | 5.016086e-02 | 1      | 5.016086e-02 | 1      |
|                         | 512  | 5.016118e-02 | 1      | 5.016118e-02 | 1      | 5.016118e-02 | 1      | 5.016118e-02 | 1      |
|                         | 640  | 5.016124e-02 | 1      | 5.016124e-02 | 1      | 5.016124e-02 | 1      | 5.016124e-02 | 1      |
|                         | 768  | 5.016124e-02 | 1      | 5.016124e-02 | 1      | 5.016124e-02 | 1      | 5.016124e-02 | 1      |
|                         | 896  | 5.016124e-02 | 1      | 5.016124e-02 | 1      | 5.016124e-02 | 1      | 5.016124e-02 | 1      |
|                         | 1024 | 5.016124e-02 | 1      | 5.016124e-02 | 1      | 5.016124e-02 | 1      | 5.016124e-02 | 1      |
| SGEMM NT 4x1.cl         | 64   | 1.780926e+27 | 0      | 5.013123e-02 | 1      | 8.069804e+19 | 0      | 5.013123e-02 | 1      |
|                         | 96   | 8.397023e-02 | 1      | 7.735449e-02 | 1      | 9.320402e-02 | 1      | 7.827297e-02 | 1      |
|                         | 128  | 5.014434e-02 | 1      | 5.014434e-02 | 1      | 5.872607e-02 | 1      | 7.191819e-02 | 1      |
|                         | 192  | 5.016094e-02 | 1      | 5.016094e-02 | 1      | 5.016094e-02 | 1      | 5.016094e-02 | 1      |
|                         | 256  | 5.016080e-02 | 1      | 5.016080e-02 | 1      | 5.016080e-02 | 1      | 5.016080e-02 | 1      |
|                         | 384  | 5.016074e-02 | 1      | 5.016074e-02 | 1      | 5.016074e-02 | 1      | 5.016074e-02 | 1      |
|                         | 512  | 5.016108e-02 | 1      | 5.016108e-02 | 1      | 5.016108e-02 | 1      | 5.016108e-02 | 1      |
|                         | 640  | 5.016237e-02 | 1      | 5.016237e-02 | 1      | 5.016237e-02 | 1      | 5.016237e-02 | 1      |
|                         | 768  | 5.016196e-02 | 1      | 5.016196e-02 | 1      | 5.016196e-02 | 1      | 5.016196e-02 | 1      |
|                         | 896  | 5.016166e-02 | 1      | 5.016166e-02 | 1      | 5.016166e-02 | 1      | 5.016166e-02 | 1      |
|                         | 1024 | 5.016184e-02 | 1      | 5.016184e-02 | 1      | 5.016184e-02 | 1      | 5.016184e-02 | 1      |
| SGEMM NT 4x1 barrier.cl | 64   | 1.390356e-01 | 0      | 1.074878e-01 | 0      | 1.390356e-01 | 0      | 1.390356e-01 | 0      |
|                         | 96   | 1.927244e-01 | 0      | 1.927244e-01 | 0      | 1.927244e-01 | 0      | 1.927244e-01 | 0      |
|                         | 128  | 9.780534e-02 | 1      | 7.548014e-02 | 1      | 7.864504e-02 | 1      | 8.155191e-02 | 1      |
|                         | 192  | 5.630336e-01 | 0      | 5.630336e-01 | 0      | 5.630336e-01 | 0      | 5.630336e-01 | 0      |
|                         | 256  | 5.016080e-02 | 1      | 5.016080e-02 | 1      | 5.016080e-02 | 1      | 5.016080e-02 | 1      |
|                         | 384  | 5.016074e-02 | 1      | 5.016074e-02 | 1      | 5.016074e-02 | 1      | 5.016074e-02 | 1      |
|                         | 512  | 5.016108e-02 | 1      | 5.016108e-02 | 1      | 5.016108e-02 | 1      | 5.016108e-02 | 1      |
|                         | 640  | 5.016237e-02 | 1      | 5.016237e-02 | 1      | 5.016237e-02 | 1      | 5.016237e-02 | 1      |
|                         | 768  | 5.016196e-02 | 1      | 5.016196e-02 | 1      | 5.016196e-02 | 1      | 5.016196e-02 | 1      |
|                         | 896  | 5.016166e-02 | 1      | 5.016166e-02 | 1      | 5.016166e-02 | 1      | 5.016166e-02 | 1      |
|                         | 1024 | 5.016184e-02 | 1      | 5.016184e-02 | 1      | 5.016184e-02 | 1      | 5.016184e-02 | 1      |

Third, we welcome contributions in the form of improvements for the core GEMMbench code _e.g._ support for rectangular matrices and complex floating-point numbers.

Fourth, we welcome contributions in the form of OpenCL kernels or other implementations. The initial set of kernels optimised for the ARM Mali-T600 architecture is intentionally small. We would like to see contributed kernels optimised for different architectures. The contributors should acknowledge their copyright in the source code<sup>17</sup> and specify the licensing terms.<sup>18</sup>

Fifth, we welcome contributions in the form of representative datasets or their descriptions.

We envision GEMMbench to inspire community-driven development of other representative workloads for use in performance evaluation and optimisation of computer systems.

## 6. ACKNOWLEDGMENTS AND MORE

We thank Grigori Fursin, CTO of `dividiti` and Chief Scientist of the cTuning foundation, for designing and implementing the Collective Knowledge framework, on top of which we implemented GEMMbench.

We look forward to the public discussion of this draft and hope to get useful feedback and contributions from the community, which will be acknowledged in the final version of this article.

## 7. REFERENCES

- [1] U. Beaugnon, A. Kravets, S. van Haastregt, R. Baghdadi, D. Tweed, J. Absar, and A. Lokhmotov. VOBLA: A vehicle for optimized basic linear algebra. In _Proceedings of the 2014 SIGPLAN/SIGBED Conference on Languages, Compilers and Tools for Embedded Systems_ , LCTES ’14, pages 115–124, New York, NY, USA, 2014. ACM.

- [2] A. Betts, N. Chong, A. Donaldson, S. Qadeer, and P. Thomson. Gpuverify: A verifier for GPU kernels. In _Proceedings of the ACM International Conference on Object Oriented Programming Systems Languages and Applications_ , OOPSLA ’12, pages 113–132, New York, NY, USA, 2012. ACM.

- [3] G. Fursin, A. Memon, C. Guillon, and A. Lokhmotov. Collective Mind, Part II: Towards performance- and cost-aware software engineering as a natural science. 2015.

- [4] G. Fursin, R. Miceli, A. Lokhmotov, M. Gerndt, M. Baboulin, D. Malony, Allen, Z. Chamski, D. Novillo, and D. D. Vento. Collective Mind: Towards practical and collaborative auto-tuning. _Scientific Programming_ , 22(4):309–329, July 2014.

information and you shall not disclose such information to any third party without the express written permission of VENDOR.” Similar terms have prevented us from sharing results from other platforms in Section 4. As far as we are aware, the standard Hardkernel BSP is distributed without such limitations.

> 17No direct copying from vendors’ SDKs or programming guides please.

> 18The standard Collective Knowledge license (3-clause BSD) is preferred.

- [5] K. Goto and R. A. v. d. Geijn. Anatomy of high-performance matrix multiplication. _ACM Trans. Math. Softw._ , 34(3):12:1–12:25, May 2008.

- [6] J. Gronqvist and A. Lokhmotov. Optimizing OpenCL kernels for the ARM Mali-T600 GPUs. In _GPU Pro 5: Advanced Rendering Techniques_ . 2014.

- [7] M. D. Lam, E. E. Rothberg, and M. E. Wolf. The cache performance and optimizations of blocked algorithms. In _Proceedings of the Fourth International Conference on Architectural Support for Programming Languages and Operating Systems_ , ASPLOS IV, pages 63–74, New York, NY, USA, 1991. ACM.

- [8] J. Price and S. McIntosh-Smith. Oclgrind: An extensible OpenCL device simulator. In _Proceedings of the 3rd International Workshop on OpenCL_ , 2015.

- [9] M. Steuwer, C. Fensch, S. Lindley, and C. Dubach. Generating performance portable code using rewrite rules: From high-level functional expressions to high-performance opencl code. In _Proceedings of the 20th ACM SIGPLAN International Conference on Functional Programming_ , ICFP 2015, pages 205–217, New York, NY, USA, 2015. ACM.

## APPENDIX

## A. SHARING EXPERIMENTAL RESULTS

Sharing GEMMbench experimental results is easy!

First, run a GEMMbench script _e.g._ `explore-f-n`, creating locally an experiment entry in `~/CK/local/experiment` _e.g._ `SGEMM_NT_explore-f-n`.

Second, create an empty Git repository on GitHub or elsewhere, and pull from its URL _e.g._

```
$ ck pull repo:gemmbench-new \
--url=<new repository’s URL>
```

Third, move or copy your experiments from the local repository to the new repository _e.g._

```
$ ck mv experiment:SGEMM_NT_explore-f-n \
gemmbench-new:experiment:SGEMM_NT_explore-f-n
```

Optionally, provide a license file and update further details in `.cm/info.json` and `.cm/meta.json` in your experimental entries. (If not provided, the standard CK license and copyright details will apply.)

Finally, commit all the files:

```
$ cd ‘ck find repo:gemmbench-new‘
$ git add -A
$ git commit -m "New GEMMbench experiments."
```

Please do not forget to send us a link to your new repository! We will maintain a list of such repositories for the community to access, similarly to this paper’s repository (Section 3.8).
