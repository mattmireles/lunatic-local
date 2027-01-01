# Hardware-to-Software Interface Tutorial for Processing In Memory

> **Paper metadata**
>
> - **Authors:** Bonan Yan
> - **Published:** 2026-12-06
> - **Venue:** arXiv (no publication venue in its registry records)
> - **Identifier:** `arXiv:2612.09519v1`
> - **Source URL:** https://arxiv.org/abs/2612.09519v1
> - **Edition:** arxiv:2612.09519v1
> - **Ingest source:** `README/Papers/pdfs/2026-yan-hardware-software-interface-tutorial-processing-memory.pdf`
> - **PDF SHA-256:** `17ce006c7952972bf552d2c367df7bcbc320904393abaf3033697d140262548d`
> - **HTML SHA-256:** `fa2f1ddcc62fef5fe02d964fa3fde97cfe9480e34d513ebf2f17b2d55a4d01b1`
> - **Evidence Digest:** `50204ab442dffc4850c6e680729f625133b022f612dd11e2d3ab65a52e24118b`
> - **Ingested:** 2027-01-01
> - **Transcription method:** arxiv-html-to-md.py (exact-version HTML5 AST, gated by check-cleanup.py --mode pdf-html --html-source)

## Related repository material

- **Papers:** [GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers](./gptq-accurate-post-training-quantization-for-generative-pre-trained-transformers.md) — cited in references (arXiv:2210.17323)

- **Plan & brief:** [Plan 002 — Verification pipeline](../Plans/002-verification-pipeline-and-ergonomics-plan.md) · [Research brief](../Guides/.briefs/inference-verification-methodology-find-papers-brief.md) — this search collected the paper for its kernel, scheduler or measurement verification method.

---

**JOURNEY TO COMPUTING**

**Hardware-to-Software Interface Tutorial for Processing In Memory**

**Bonan Yan**

Institute for Artificial Intelligence & School of Integrated Circuits, Peking University, Beijing, China  bonanyan@pku.edu.cn

**Abstract** A memory array can return the correct dot product while an application reads the wrong output row or uses a result before it is ready. Six executable labs follow these failures across the interface between processing-in-memory (PIM) hardware and software. In one series of experiments, RISC-V firmware drives a digital memory macro and a C++ model replays its bus transactions. In the other, four analogue arrays supply signed integer sums to a tensor library that runs the projections of a Qwen3-4B decoder layer. Two successive token positions test whether the decoder preserves its attention state. Each lab pairs a calculation that can be checked independently with an observation at the interface, from a converter code to a cached value or a completion event. Source code and instructions for all six labs are available at `https://github.com/bonanyan/journey-to-computing`.

Figure 1: **Where a PIM operation takes place.** **a** Analogue columns sum currents, digital lanes combine bits, and bank-local processors operate on words. Compute logic can share an array periphery, a die or a package with memory. **b** A projection passes through seven levels from the storage device to the application. The hardware abstraction layer (HAL) describes the commands, data layout and completion event that a software kernel can use.

## Introduction

Figure 2: **The six labs and their hardware dependencies.** **a** Lab 1 compares scalar memory, a digital PIM macro (DPIM) and an analogue PIM macro (APIM). **b** Lab 4 couples four APIM arrays to a matrix processing unit (MPU). **c** Labs 2 and 3 run the same digital-peripheral firmware in RTL and C++. **d** Lab 5 combines MPU projections with a programmable vector processing unit (VPU). **e** Lab 6 uses both engines for one decoder layer.

A matrix with $K$ inputs and $N$ outputs offers a simple reason to compute in memory. Moving all $NK$ weights to a processor for every new vector consumes bandwidth and energy. If the weights stay in an array, the host may only need to send $K$ inputs and receive $N$ outputs. Whether that saving materializes depends on which intermediate sums leave the array, how often the weights are reloaded and where the next operator runs [1, 2, 3, 4, 5, 6, 7].

Consider $y_{n}=\sum_{k}W_{nk}x_{k}$. One row of the software matrix can occupy one physical _column_ of an analogue array. Input $x_{k}$ drives physical row $k$, and a converter digitizes the column sum. A digital array can instead apply the same Boolean operation to many stored words. A processor beside a bank can fetch words into local registers and run a program. All three designs place arithmetic close to data, but each gives software a different operand layout, command and return value (Fig. 1) [8, 9, 10, 11, 12].

Even a copy exposes this dependence on layout. RowClone copies a DRAM row within a subarray by opening the source and then the destination on the same row buffer. A copy between banks uses an internal bus. The application receives identical bytes in both cases, yet the allocator has already influenced how long the copy takes [13]. For a projection, comparable placement decisions recur at every level. Devices retain weights, circuits produce column codes, a controller accumulates tiles, a driver issues commands, and a kernel and runtime reconstruct the tensor that the application consumes.

The six labs in Fig. 2 follow two paths through these levels. Labs 1–3 use a memory macro, a peripheral and a transaction trace to establish what a digital command does and when its result becomes visible. Labs 4–6 return to the analogue macro from Lab 1, assemble four instances into a matrix processor, and use its integer results in a decoder. Both paths run on commodity CPUs. Verilator simulates register-transfer-level (RTL) designs, and scalar calculations or NumPy supply reference values from unpacked operands [14, 15]. If the driver and the reference shared the same packing routine, both could silently exchange two rows.

Each lab first describes the simulated hardware and then gives a command to run from its own directory in the _Journey to Computing_ repository after its documented setup. For RTL work, install GNU Make, Verilator 5 and a native C++ compiler. The Lab 3 models can run independently with C++17. Labs 5 and 6 also use NumPy and an RV32I firmware toolchain and share operator sources across sibling directories. The code archive and checkpoint are linked at the end of the tutorial.

Figure 3: **Following an operand from software into an array.** **a** Each software weight row contributes one output of a matrix–vector product. **b** The corresponding APIM weights lie in a physical column. Multiplexers select four stored weights for a dot product, and a sum of 480 produces ADC code 1. **c** A shared offset selects one word in each DPIM compartment. The scalar address and the lane inputs together determine which two words reach each local processing unit.

## LAB 1Model a memory macro

### Simulated hardware

Two clocked Verilog modules implement the three cases in this lab (Fig. 2a). The digital module, `DPIM`, stores 4,096 words of 32 bits. A scalar port addresses any word. In compute mode, 32 lanes each read one word from their own 128-word compartment and combine it with a lane input. The ordinary-memory test uses the scalar port of this same module. The analogue module, `Basic_GeMM_CIM`, holds 1,024 weight bytes. Four 4-bit inputs drive eight modelled columns, each with a 14-bit sum and a six-bit converter output. Verilator clocks the RTL while two SystemVerilog testbenches drive the pins directly. Integer arithmetic in the analogue module represents column summation and conversion at the digital interface.

### Read a word, then compute across lanes

Run `make` in `lab1-MacroModel`. Look for `PASS MEM`, `PASS DPIM` and `PASS APIM`. Open the waveforms and inspect the address and control signals on the edge that produces each result.

First write a word to an address and read it back. Scalar word address $128i+r$ selects offset $r$ in compartment $i$. A compute command instead supplies one offset to all 32 lanes. For $r=\texttt{0x12}$, lanes 0, 1 and 31 select word addresses `0x012`, `0x092` and `0xF92`, respectively (Fig. 3). Each lane combines its stored word with its own input by AND, OR, XOR or multiplication. The product occupies the low 32 bits. For example, XOR of `0x80000010` and `0x13` must yield `0x80000003`. A check confined to lane zero would miss an error in the compartment address.

For the analogue macro, place the first software weight row $(16,32,48,64)$ down column zero and drive the four rows with $(1,2,3,4)$. Its sum is

$$
1(16)+2(32)+3(48)+4(64)=480.
$$

The ideal analogue-to-digital converter (ADC) returns bits 13 through 8 of the unsigned sum, so the first code is $\lfloor 480/256\rfloor=1$. The eight columns return codes 1 through 8 on the same edge. A second pair of inputs puts the sum at 255 and 256. The expected transition from 0 to 1 tests the converter threshold independently of column ordering. This waveform defines the behaviour later used to count matching bits in Lab 4.

### Related work

What constitutes a correct column output depends on the circuit. Ambit uses a three-row majority operation in DRAM to implement bulk AND and OR [8]. XNOR-SRAM digitizes a shared read bitline with 11 levels for ternary computation [16]. ISAAC combines crossbar outputs digitally to recover higher-precision products [10]. SRAM, resistive memory, phase-change memory, magnetoresistive devices and ferroelectric transistors offer different ways to encode and sense a stored operand [17, 18, 19, 20, 21]. A differential resistive-memory column, for example, senses a voltage difference across a device pair [22].

Encoding can change latency as well as accuracy. RAELLA places likely analogue sums near zero and can repeat an out-of-range conversion in smaller pieces. AIM changes the mapping and monitors supply-voltage drop under load [23, 24]. An informative test of the former design records which inputs need another conversion. A test of the latter records voltage over a sequence of inputs. Time since programming is another variable. With drift compensation, Joshi and colleagues retained over 93.5% CIFAR-10 accuracy for one day in their phase-change-memory ResNet-32 experiment [19].

A macro can also change the unit of work. NAND flash supports bitwise operations and integer arithmetic, whereas pLUTo and LoCaLUT use DRAM capacity for lookup tables. BAAP couples compute-in-SRAM to DRAM banks, and stacked lookup tables introduce thermal constraints [25, 26, 27, 28, 29, 30]. MIMDRAM operates independently on row segments, DARTH-PUM combines mechanisms, and a pipelined SRAM macro accepts successive inputs [31, 32, 33]. These designs call for tests that mark each operation’s destination and completion edge.

Physical characterization extends the threshold test. Repeated reads at fixed voltage and temperature yield a distribution of codes that can inform a circuit model such as NeuroSim [6, 34, 35]. DRAM measurements document read disturbance and computation corruption. Error-correcting codes and computation remapping address other failure modes in nonvolatile PIM [36, 37, 38, 39, 40]. The statistic to carry into a software model is the resulting distribution of numerical errors for the operation it actually invokes.

## LAB 2Drive digital PIM from RISC-V

### Simulated hardware

The Lab 2 Verilator test harness contains the X-HEEP system-on-chip and an external digital PIM peripheral (Fig. 2c). The CV32E20 RISC-V core executes firmware from on-chip SRAM [41, 42]. A load or store to the peripheral crosses the on-chip interconnect and the external crossbar, which routes a 32-bit Open Bus Interface (OBI) request to the `dpim_obi` wrapper. Inside the wrapper, 32 operand registers feed the Lab 1 digital macro. Its 32 registered outputs feed a read multiplexer, so firmware can retrieve one lane at a time. The wrapper grants bus requests, drives the macro’s scalar and compute ports, and exposes the completion bit. The waveform captures the processor request and the macro response on the same clock.

### Issue a command and observe completion

From `lab2-CPU+PIM`, run `make test-row_switch` after setting up X-HEEP. Follow lane 31 in the resulting waveform. It exercises the first and last offsets in one compartment as well as a write too narrow to launch a command.

With peripheral base `0xC0030000`, weight $(i,r)$ resides at byte offset $4(128i+r)$. Operand and result offsets are $\texttt{0x4100}+4i$ and $\texttt{0x4200}+4i$. A 32-bit store at offset `0x4000` sets the opcode in bits 9–8 and the row offset in bits 6–0. The wrapper clears `DONE` when it accepts the command and sets it when the result is ready. Poll bit zero at offset `0x4004` before reading a lane.

The first row-zero multiply gives $16\times 3=48$. Change the weights and operand, then issue a byte store to the command register. The result stays at 48. For the next multiply, the firmware has placed 67 at `0xC0033FFC` (lane 31, offset 127) and 5 at `0xC003417C`. A full-word command selecting offset 127 now gives $67\times 5=335$ at `0xC003427C`. Selecting the updated row zero produces $32\times 5=160$. The sequence distinguishes three possible faults. A change at the byte store implicates command decoding, a wrong product after switching implicates addressing, and a stale product following a successful poll implicates the completion signal.

### Related work

The register map fixes where this program executes and what it must move. UPMEM transfers data to bank-local memory, then dispatches programs to processors at the banks [9]. Locality-aware instructions can choose the execution site from the location of their operands [43]. Commercial DRAM-PIM stacks, shared address spaces and configurable address mappings give the host different ways to reach the same tensor [44, 45, 46, 47]. FACIL makes weights distributed across banks appear contiguous to the processor. That matters when batched prompt processing gives way to a single-vector decode using the same weights [46].

A single completion bit suffices for this lab’s serial driver. Generalized execution interfaces, distributed offload models and coordinated processor–PIM protocols must also specify which operations can be outstanding [48, 49, 50]. AESPA allows another bank to prepare a row while one bank computes. AsyncDIMM distinguishes exclusive from concurrent access at the module. Configurable functional units further expand the operations a command may request [51, 52, 53]. If several requests can complete independently, the driver needs a way to associate each result with its request. Consistency, memory ordering and transactional PIM also govern when a second requester may observe a first requester’s writes [54, 55, 56].

A database bitmap illustrates why the interface must specify the return value. AND on `1100` and `1010` selects `1000`. A count query can return one subtotal per bank. A request for record identifiers requires the selected positions as well [8, 43]. Near-data database operators, memory-centric instructions and shared formats for transactional and analytical processing change which intermediate records cross this boundary [57, 58, 59, 60]. For a name–value lookup or graph search in storage, the response can instead be a value or a candidate list [61, 62, 63]. Such kernels can perform identical local comparisons while imposing quite different readback costs.

## LAB 3Replay the bus and model array timing

### Simulated hardware

Lab 3 models two machines in C++. The firmware model comprises an RV32 instruction interpreter, a byte-addressed SRAM image and a model of the Lab 2 digital peripheral. Loads and stores drive a four-state controller through idle, access, an optional read–modify–write step and response. It models the 32 lanes and advances the peripheral clock for an access. Instruction fetch and execution are functional, so the trace gives timing at the OBI interface. The reference RTL waveform comes from Lab 2.

The standalone array model stores a signed eight-bit weight matrix and produces one 64-bit sum per column. Its timing model assumes sequential tiles, parallel columns within a tile, eight activation-bit steps and one merge per tile. The example uses $64\times 32$ tiles and a bus that moves 16 bytes per cycle. This second model estimates how a schedule and transfer width affect latency without simulating a processor or an analogue converter.

### Compare transactions before counting cycles

Run `make run` in `lab3-cppSim`. The firmware model executes the four bundled binaries, and the standalone model reports array cycles for two vectors.

The four images exercise row switching, vector multiplication, bit masks and a memory sweep. To compare with RTL, give `compare_obi.py` the firmware image and FST waveform from the same Lab 2 run. For each transaction, pair the grant with its response and compare direction, address, byte enables, data and elapsed peripheral edges. The C++ model takes an extra edge for a partial weight write so that it can read the old word, merge the enabled bytes and write it back.

In the row-switch replay, the peripheral grants the command at edge 37, captures the 32 products at edge 38 and responds to the store at edge 39. The processor subsequently reads `DONE` and `0x14F` (335). These edge numbers count activity at the peripheral. Across the four images, the archived comparison matched all 8,488 accesses in order, data and response latency. Comparing only final memory would have missed a model that returned the correct merged word one edge early. To reproduce the comparison, retain the reset rules, byte enables, ELF or hex image, tool versions and both transaction streams [64, 65, 66, 67, 68].

The standalone array example with a three-input, two-output matrix gives $(7,-10)$ on the first vector and $(-10,28)$ on the second. At the specified bandwidth, programming costs three cycles. Each vector takes one input-transfer cycle, nine compute cycles and one readout cycle. Retaining the weights therefore costs $3+11+11=25$ modelled cycles. Reloading them would add three cycles with exactly the same numerical outputs. Changing the assumed bus width or tile schedule changes this estimate.

### Related work

The event of interest determines the model’s required resolution. gem5 follows processor and cache behaviour, and Ramulator, Ramulator 2.0 and DRAMSim2 resolve controller and DRAM timing [69, 70, 71, 72]. FireSim uses FPGA-accelerated cycle-exact simulation [73]. Timeloop and MAESTRO estimate the effect of data reuse and tiling, whereas SCALE-Sim models a systolic array [74, 75, 76]. Comparison against measurement requires a matched workload and start and stop events, as in Accel-Sim’s validation on GPUs [77].

OpenPIM models how an accelerator obtains its weights. In a double-buffered schedule, weights for job B can arrive while job A computes. Reducing link bandwidth eventually delays B even though its array computation takes exactly as many cycles [78]. gem5-ndp follows near-data work through the cache hierarchy to DRAM. PNMAX and PIM-AutoDSE explore mappings and architecture choices, and Swordfish models device nonidealities for basecalling [79, 80, 81, 82]. For hardware comparison, uPIMulator follows UPMEM machine instructions, and characterization of a commercial compute-in-SRAM device attributes costs to realistic kernels [83, 84, 85]. A complete vector or query gives these platforms a comparable unit of work.

A trace can also explain costs that disappear from the final data. Logging-on-write for nonvolatile checkpoints defers logging until an update occurs. On the multicore workloads studied, it reduced the number of log entries by an average of 42% [86]. Reproducing that result requires the access sequence. Two programs can leave identical memory contents after issuing quite different numbers of writes.

## LAB 4Build a signed matrix processor

### Simulated hardware

The Verilator model of the matrix processing unit (MPU) contains a memory-mapped host port, a four-entry first-in, first-out command queue, an activation buffer and a sequencer (Fig. 2b). The sequencer fetches a packed weight tile into a 64-byte buffer and programs four instances of the Lab 1 analogue macro. All four receive the same four activation bits. Their eight columns apiece feed 32 signed accumulators. After the final tile, a ready/valid handshake commits each output to result memory for the host to read. A SystemVerilog testbench drives the host and weight-memory ports in the small test and can stall writeback. In the full-width run, a C driver and a C++ test harness drive the same RTL ports and model the external memory responses.

### Reconstruct the sign and follow the writeback

Run `make -C design smoke` in `lab4-Macro2Accelerator`. The small projection uses 16 inputs and 64 outputs. Adding `SMOKE_ARGS=+show_tile` exposes the first column code and the final writeback so both can be checked by hand.

Write activations to the input buffer and enqueue a linear command. The matrix processing unit (MPU) fetches 64 bytes for each $4\times 32$ tile, with the earlier input index in the low nibble of each packed weight byte. The sequencer presents one activation bit and one weight bit at a time. Set bits are encoded as 8 and 32, respectively. A matching pair contributes $8\times 32=256$ before conversion, so the ADC code counts matching rows. The first pair of least significant planes has two matches in column zero and gives code 2.

For signed four-bit integers (INT4), the place values of the four planes are $(1,2,4,-8)$. Multiply each count by the two selected place values, then accumulate across all 16 plane pairs. Exactly one sign plane makes the contribution negative. For output zero the first four inputs contribute 54. The next three groups contribute 10, $-36$ and 13, bringing the signed 32-bit accumulator to 41. Delay a weight response or hold the result consumer’s ready signal low. The output must survive the stall until the consumer accepts the write.

The full test uses synthetic weights with the dimensions of the Qwen3-4B query projection [87]. Run `make -C design qwen3-q-projection`. The test compares all 4,096 output words with scalar dot products over 2,560 inputs. At two weights per byte, a single matrix read requires $4{,}096\times 2{,}560/2=5{,}242{,}880$ bytes, the number accepted by the simulated interface. The recorded 29,446,391 cycles extend through the final host read and include memory delays and result stalls.

### Related work

How a design partitions a matrix determines where its partial sums must meet. DaDianNao keeps weights near distributed compute nodes, Eyeriss exploits reuse across processing elements, PUMA maps graphs to programmable crossbar cores, and Bit Fusion combines units according to operand precision [11, 88, 89, 90]. Partitioning by output gives each bank complete rows of $W$. Partitioning by input gives several banks a contribution to the same output. Exchanging those contributions can involve the host on UPMEM. DIMM-Link connects modules, PIMnet connects banks, and CoCoTree combines partial values as they traverse a tree [9, 91, 92, 93].

Uneven work changes the best partition. SparseP showed on UPMEM that keeping a long sparse row together can leave another core idle, while splitting it incurs a reduction [94]. Partial bank synchronization and access-aware load balancing address related costs [95, 96]. Similar choices recur in graph traversal, graph-neural-network aggregation and recommendation, where the indices and communication pattern determine how much work a bank receives [97, 98, 99, 100, 101, 102]. In bit-serial arithmetic, DB-PIM exploits sparse digit patterns and can skip all-zero bit columns. Two weight matrices with the same number of nonzero entries can therefore require different numbers of steps [103, 104].

The Lab 4 trace suggests a specific extension. Fetch the next weight tile into a second buffer while the arrays consume the current one, then compare weight-wait cycles and time to the last accepted result for the same matrix [74, 75, 88, 105]. Turning a cycle saving into an energy estimate requires a separate account of fetches, conversions and writes. Accelergy associates each of these actions with a characterized cost [106]. A fabricated 64-core phase-change-memory chip demonstrates how converter read modes affect measured throughput and energy efficiency [107]. One broadcast input can serve four arrays even though each active column still needs its own readout.

## LAB 5Expose a quantized tensor operator

### Simulated hardware

Two independently clocked Verilator executables implement the tensor operators (Fig. 2d). One contains the four-array MPU configured for jobs with 128 inputs and 128 outputs. Its C++ harness supplies the packed weight bytes and drives the memory-mapped host port through the C driver. The other executable instantiates eight DarkRISCV cores. Each core fetches RV32I firmware from its own modelled RAM, which also holds the operator arguments, inputs, completion word and result. Each core has its own program counter and can branch independently [41, 108].

A Python process connects the engines. It sends packed tiles to the MPU, receives signed integer sums and rescales them. For a vector operation, Python copies a slice into one core’s memory and waits for its firmware to complete. Data movement between MPU and lanes therefore takes place in host software. This dispatch sequence determines which work the counters in Lab 6 can observe.

### Tile, rescale and restore tensor order

In `lab5-HelloPIMOperator`, run `make operators ONLY=linear` to check 128 signed outputs. Run `make operators ONLY=add` to exercise the residual-add kernel on all eight cores. The two checks report `PASS linear` and `PASS add`, respectively.

Split the input features into groups of 128 and the outputs into blocks of 128 rows. Zero-pad a short group or block. Let $s^{x}_{g}$ be the largest absolute activation in group $g$ divided by seven, and $s^{w}_{ng}$ the corresponding scale for weights in output row $n$ and group $g$. Use a scale of one for an all-zero group. Divide by the scale, round ties to even and clip to $[-7,7]$. The raw hardware also represents $-8$ in two’s complement. The host packs even input indices in the low nibble. For example, the weights $(-1,2,-3,4)$ occupy the two bytes `0x2F` and `0x4D`.

For each group, the MPU returns one signed 32-bit partial sum $a_{ng}$ for each of 128 rows. The host reconstructs the floating-point output in FP32 as

$$
y_{n}=\sum_{g}(s^{x}_{g}s^{w}_{ng})\,a_{ng},\qquad a_{ng}=\sum_{k\in g}q^{x}_{k}q^{w}_{nk}.
$$

A single scale applied after summing the raw integers would give the wrong answer whenever the group scales differ. Drop padded output rows and restore each valid row to its original tensor index.

One end-to-end fixture uses $x=(7,0,0,0)$ and weight rows $(2,-7,0,0)$ and $(-3,0,7,0)$. Both row scales and the input scale are one, so the returned outputs must be $(14,-21)$ in that order. Reversing the sign of the first input reverses both outputs. For residual addition, send the rescaled projection and its saved residual to the eight RV32I lanes. In this single-program, multiple-data organization, the firmware on each lane adds its two local slices. The host gathers the results after completion. Matching integer outputs but failing this final comparison narrows the fault to rescaling, gathering or the vector routine.

### Related work

A tensor expression leaves the compiler several decisions. TVM separates the expression from its schedule [109]. For digital in-DRAM execution, SIMDRAM decomposes arithmetic into majority and inversion operations on rows, while CHOPPER assigns temporaries and accounts for copies and spills [110, 111]. PyPIM translates Python expressions into instructions and then array micro-operations. CIM-MLC and CINM expose compilation stages for mapping operations to different memory targets, while C4CAM targets content-addressable memory [112, 113, 114, 115]. Inspecting the instructions reveals which tensors must be copied or transposed to make the same expression legal.

ATiM autotunes DRAM tensor programs, OptiPIM formulates mapping as an integer optimization problem, and data-centric compilation places operands around the work that uses them [116, 117, 118]. Infinity Stream explores portable fusion, PIM-DL adapts deep learning operators to commodity DRAM-PIM, and PipeDRAM pipelines transposition [119, 120, 121]. Host transfers and allocation can dominate even with a good mapping. PIM-MMU reported 4.1-fold higher mean throughput for the transfers it evaluated. Stream-based placement, affinity-aware allocation and PIM-Malloc attack related costs [122, 123, 124, 125]. Time an operator from input packing through delivery to its consumer. If loading the weights costs $T_{L}$ and retaining them saves $\Delta t>0$ per call, more than $T_{L}/\Delta t$ calls are needed to recover that load cost [9, 126].

Reproducing a quantized model requires the transformations used to export its weights. Integer-only inference specifies accumulation and rescaling [127]. GPTQ compensates for weight errors using approximate second-order information, activation-aware weight quantization rescales sensitive channels, and QuaRot rotates representations to reduce outliers [128, 129, 130]. Activations entering a rotated matrix must use the same basis. Dynamic precision in SRAM, in-memory activation quantization, near-data low-bit floating point and hybrid NPU–PIM formats each change what the next engine needs to interpret its input [131, 132, 133, 134]. To reproduce an operator, archive its scales and transformations alongside the packed weights.

## LAB 6Run one Qwen3-4B decoder layer

### Simulated hardware

One Qwen3-4B decoder layer reuses the two Lab 5 engines (Fig. 4a). The four-array MPU executes the seven matrix projections as a sequence of INT4 tile jobs. Eight independently clocked RV32I cores execute normalization, rotary embeddings, attention dot products, softmax, weighted sums, gating and residual addition in firmware. Python acts as the layer controller. It holds weights, the two input vectors and the key–value cache in host memory, supplies tiles and vector slices to the engines, rescales returned sums and schedules each dependent operation. A separate NumPy program evaluates the layer in software to supply reference values [135, 87, 136].

The cache contains one rotated key and one unrotated value per position, both in FP32. For eight key/value heads of width 128, one position occupies $2\times 8\times 128\times 4=8{,}192$ bytes. The host supplies the earlier entries to the vector cores on the next call. In the timing build, counters attached to the MPU and each core count their respective clock edges. This organization lets the experiment measure the extra lane work caused by a longer prefix while keeping the projection hardware fixed.

### Use the first token to check the second

In `lab6-HelloQwen`, start with `make smoke` and the small synthetic tensors. The two positions complete in 14 MPU jobs and 108 vector dispatches. Use `make layer` for the full-width synthetic case. To use published weights, export the seven matrices and four normalization gains from checkpoint layer zero and pass their directory as `WEIGHTS` to the same target.

The full layer maps 2,560 hidden features onto 32 query heads and eight key/value heads, each 128 elements wide. Four query heads therefore share one key/value head [137, 138]. The MPU runs the query, key and value projections after input normalization. The vector cores normalize each query and key head and apply its rotary position embedding. Retain the rotated key and the unrotated value. After attention, the MPU applies the output projection. A residual addition and a second normalization supply the gate and up projections. A SiLU gate weights the up branch before the down projection and final residual addition [139, 140, 141]. This accounts for all seven matrices (Fig. 4a).

Figure 4: **Numerical agreement and cycle accounting for one decoder layer.** **a** Seven INT4 projections run on the MPU. The vector lanes handle normalization, position encoding, attention, gating and residuals. The host holds the key–value cache. **b** With checkpoint layer-0 weights, the largest absolute difference from the quantized causal reference is $7.15\times 10^{-7}$ over both output vectors. **c** The cycle counts use full-width _synthetic_ weights. The projection count stays fixed, while vector dispatches rise from 202 to 266 when the second query reads the first key and value.

At position zero each head sees one key. Its softmax weight must equal one, so its context must equal the corresponding value vector. At position one the head scores both visible keys, normalizes across the two positions and combines their values. NumPy evaluates both positions in one batch using a causal mask. The incremental hardware path and the batched reference share the quantization rule. If their projections agree but the second context differs, compare the saved key, its head index and the axis used for softmax before examining the feed-forward block.

Using the published layer-0 weights, the maximum absolute difference across the two 2,560-element outputs was $7.15\times 10^{-7}$. With synthetic weights it was $1.67\times 10^{-6}$ at position zero and $7.15\times 10^{-7}$ at position one. The tests use absolute and relative tolerances of 0.006 and 0.002. This comparison measures agreement between two implementations of the same quantized layer. Estimating the loss from INT4 itself requires an original-precision reference [127, 128, 142, 143]. A replay should retain the checkpoint revision, export command, tensor hashes, two inputs and initial cache. The key and value saved at position zero are valuable intermediate outputs [64, 144, 145, 146].

### Account for an additional token

Use `make perf TOKENS=1` and `make perf TOKENS=2` from an empty cache and with identical seeds. The reported full-width runs used synthetic weights from seed 304, inputs from seed 2026, Verilator 5.054 and Zig 0.14.1 for RV32I firmware. Each position issues 6,160 MPU jobs at 28,955 cycles per job, or 178,362,800 MPU cycles. Each of the 32 query heads needs one additional key dot product and one weighted-value update at position one. Those 64 extra calls increase vector dispatches from 202 to 266.

At position zero the eight lane counts sum to 168,007,205 cycles. The serial MPU-plus-lane total is 346,370,005. Subtract this from the two-position total of 703,739,610 to obtain 357,369,605 cycles for position one. MPU cycles include staging, computation, status polling and readback. Lane cycles include reset and firmware execution through completion. The counters omit host quantization, rescaling, cache management and scheduling. Wall-clock latency for a generated token would also include the other layers and the output head.

### Related work

The unit of offload determines how much of attention crosses memory. STAR implements softmax on a resistive crossbar, so another unit must supply scores and consume probabilities. AttAcc performs attention near memory and can return a fixed-width context vector. TransPIM and IANUS partition Transformer work across compute and memory, and M3DKV places computation beside a gain-cell key–value cache [147, 148, 149, 150, 151]. In NeuPIMs, a neural processor projects inputs for one group of requests while PIM processes attention for another [152]. Other systems distribute inference across CXL-attached PIM resources [153]. Concurrency across requests can improve throughput even when the dependency within each request is unchanged.

PagedAttention allows logically consecutive cache entries to occupy different physical blocks and lets requests share a prefix [154]. A PIM attention engine then needs a block mapping and a rule for releasing a block after the last reader. Long-context designs attack complementary bottlenecks. PIMphony addresses bandwidth and capacity, STARC clusters similar keys and selects groups, and CHIME separates attention and fully connected work [155, 156, 157]. In retrieval-augmented generation, HeterRAG assigns retrieval and generation to different memory resources. Meridian computes per-module attention summaries before a global reduction. Other designs combine in-memory and near-memory retrieval or place long-context inference near storage [158, 159, 160, 161].

Serving also changes the denominator of a performance claim. Batch schedulers adapt to the parallelism available at each stage [162, 163, 164]. With speculative decoding, work per _accepted_ token depends on draft length and acceptance [165, 166]. Memory offload, continuous batching, IO-aware attention and splitting prefill from decode all alter the cost seen by a user [167, 168, 169, 170]. For the same prompts, precision and request rate, report time to first token, the inter-token interval, cache bytes moved and requests meeting their latency target. For quality, run all layers and evaluate perplexity or a task score under matched prompts and generation settings [130, 171, 172, 173, 174].

## Conclusion and outlook

A useful interface specifies where an operand resides, how to interpret the result and when the consumer may read it. The six labs make those obligations observable at successive levels. A converter code of two can be traced through signed bit-plane accumulation to a result of 41. A command that returns 335 can be traced back to its byte enables and its grant, capture and response edges. In the decoder, matching the first token’s output leaves a further question. Did the host keep the key and value that the second query needs? These intermediate observations give a designer a place to resume debugging when the application and reference first disagree.

### Measure the interval the application uses

The same projection can serve a detector that wakes briefly or a language model that keeps its weights resident for thousands of calls (Fig. 5). For an always-on detector, include wake-up, input preparation and any weight reload in the energy per decision. Match sensitivity and false-trigger rate to the reference detector [175, 176, 177, 178]. For a robot, timestamp the observation and the action it produces. For a neural decoder, retain electrode order, recording-session identity and acquisition time so latency and held-out accuracy refer to the same decision [179, 180]. Table 1 gives comparable endpoints for these workloads.

Figure 5: **Systems and application endpoints.** **a** A GPU, NPU or both can cooperate with PIM. **b** Inference, robot control, neural decoding, sampling and circuit analysis each have a different consumer for the result. Its first use defines the end of a latency measurement.

Table 1: **Match the baseline to the application.** Include work on the host and compare at the same output quality or deadline.

| **Workload**           | **Work and data near memory**                                   | **Host work and matched baseline**                                                                         | **Endpoint to report**                                                                   |
| ---------------------- | --------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------- |
| Language model serving | Fixed weights for projections, or keys and values for attention | Include batching, cache allocation, quantization and transfers. Match model, precision, batch and context. | Time to first token, inter-token latency, tokens per second and requests meeting target. |
| Always-on sensing      | Retain filter weights and state across windows                  | Include wake-up, preprocessing and reloads. Match input, sensitivity and false-trigger rate.               | Sensor-to-decision time, energy per duty cycle and detection quality.                    |
| Closed-loop control    | Reuse perception or policy weights between observations         | Include capture, synchronization and action delivery. Match control task and deadline.                     | Age of observation at action, missed deadlines and task performance.                     |
| Neural decoding        | Keep decoder parameters and selected features local             | Include acquisition, filtering and readback. Use the same decoder, held-out sessions and preprocessing.    | Acquisition-to-decision time and decoding quality on held-out sessions.                  |
| Bulk analytics         | Filter bitmaps, form histograms or multiply sparse partitions   | Include indexing, global reductions and readback. Match input, query and requested output.                 | Completed queries per second, bytes moved and scaling with bank count.                   |

Table 2: **Information needed to replay the six labs.** Preserve the configuration that produced each result and an observable at the point where its correctness can be tested.

| **Experiment**         | **Inputs and configuration**                                                           | **Outputs to archive**                                                           | **Replay comparison**                                                                            |
| ---------------------- | -------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------ |
| Macro and bus          | RTL revision, parameters, register map, reset and byte-enable rules, tool versions     | Test vectors, firmware, waveforms and both transaction traces                    | Check arithmetic and grant-to-response latency for the same access.                              |
| Firmware               | Source revision, toolchain, flags, linker map, binary, symbols and seed                | Build log, executable image, exit status and bus trace                           | Run the identical image on the RTL and independent peripheral model.                             |
| Accelerator controller | RTL and testbench, tile sizes, signed packing, latency, bandwidth and stalls           | Unpacked inputs, packed weights, accepted bytes, signed outputs and cycles       | Recompute a small projection from unpacked operands. Compare each output.                        |
| Tensor operators       | Source, firmware, shapes, layouts, scales, rounding, accumulator and lane count        | Fixtures, build files, operator outputs, tolerances and dispatch log             | Compare integer sums exactly and floating-point outputs at stated tolerances.                    |
| Decoder layer          | Checkpoint revision, layer, export command and hashes, gains, inputs and initial cache | Projections, contexts, cache entries, hidden states, errors and dispatch counts  | Replay positions incrementally against the batched causal reference with identical quantization. |
| Performance counters   | Counter RTL, firmware, simulator, clock, reset, polling and lane-count rules           | Raw logs, seeds, job and dispatch counts, serial schedule and excluded host work | Subtract matched one-position counts from two-position counts from empty caches.                 |

The useful output can be much smaller than an intermediate tensor. PointCIM maps point-distance calculations and can stop bit-serial work early. Other designs use spike speculation, combine matrix and maximum operations for object detection, or trace rays near memory [181, 182, 183, 184]. A projection-only timing omits the cost of delivering its feature map to the next stage. In nearest-neighbour search, stopping the distance calculation as soon as a lower bound exceeds a threshold saves bytes per candidate. The host may still visit many candidates. Measuring recall, candidates visited and bytes fetched distinguishes those effects [61, 185, 186].

### Extend the interface across engines

A common projection interface would let a compiler place consecutive operators on a GPU, a neural processing unit or PIM. Its descriptor would need the input and output addresses, shape, padding, signed encoding, scales and a completion event. Lab 5’s two-row fixture supplies a portable numerical test. Once every engine returns $(14,-21)$ in order, a compiler can measure the cost of delivering that output to the next operator [109, 187, 188]. Dynamic operator scheduling, dual memory views and hybrid Mamba–Transformer inference make those transfer costs part of engine selection [189, 190, 191].

An asynchronous implementation could send the first block of a completed projection to the vector lanes while the MPU computes the next. A shared-clock trace would show when the producer released each block, when the consumer first read it and when its buffer could be reused. AXLE streams results back asynchronously, COSM schedules PIM activity around CPU accesses, and work on CXL memory expanders and cache-local computation exposes other places to dispatch work [192, 193, 194, 195]. In the decoder, hold the weights and batch size fixed and extend the prefix. Tracking cache bytes, lane dispatches and host time would show when attention overtakes the fixed projection work.

Physical calibration and a matched comparison are needed before drawing conclusions about deployment. Converter variability needs repeated measurements under stated conditions. Translating modelled cycles into elapsed time needs a feasible clock period. Energy accounting needs measured or characterized costs for the actions in the trace [6, 126, 35, 106]. Table 2 specifies the inputs and observables that let another group reproduce the functional and timing comparisons before attempting that calibration.

Beyond neural inference, the same method can ask whether a circuit timing engine returns updated path delays sooner after a design change, or whether a sampler reaches a target distribution at lower cost. SPARK moves sparse optimization near cache. SRAM-based Markov chain Monte Carlo uses device stochasticity, and SACHI and ReAIM implement Ising updates in cache and resistive memory, respectively [196, 197, 198, 199]. A sampler can be checked against known state probabilities. An Ising solver can be timed to a known energy at a stated success probability. In each case, the trace should end when the application receives a result that meets its own numerical criterion.

### Code and data availability

The _Journey to Computing_ repository provides source, build instructions and worked examples for all six labs. The six lab directories form Supplementary Data 1. Replaying the checkpoint experiment also requires the pinned Qwen3-4B snapshot, including its configuration, weight index and layer-0 tensors.

- •

Lab repository

- •

Figshare archive

- •

Qwen3-4B snapshot

- •

Verilator guide

### Acknowledgment

This work is supported by National Natural Science Foundation of China (U26A202569), and the 111 Project under Grant B18001. This work is supported by High-performance Computing Platform of Peking University.

## References

[1] Wulf, W. A. & McKee, S. A. Hitting the memory wall: implications of the obvious. _ACM SIGARCH Comput. Archit. News_ **23**, 20–24 (1995).
[2] Horowitz, M. 1.1 Computing’s energy problem (and what we can do about it). In _2014 IEEE International Solid-State Circuits Conference Digest of Technical Papers (ISSCC)_ 10–14 (2014).
[3] Karunaratne, G. et al. In-memory hyperdimensional computing. _Nat. Electron._ **3**, 327–337 (2020).
[4] Kwon, Y.-C. et al. 25.4 A 20nm 6GB Function-In-Memory DRAM, Based on HBM2 with a 1.2TFLOPS Programmable Computing Unit Using Bank-Level Parallelism, for Machine Learning Applications. In _2021 IEEE International Solid-State Circuits Conference (ISSCC)_ 350–352 (2021).
[5] Mutlu, O., Ghose, S., Gómez-Luna, J. & Ausavarungnirun, R. A Modern Primer on Processing in Memory. In _Emerging Computing: From Devices to Systems_ 171–243 (Springer, 2023).
[6] Sebastian, A., Le Gallo, M., Khaddam-Aljameh, R. & Eleftheriou, E. Memory devices and applications for in-memory computing. _Nat. Nanotechnol._ **15**, 529–544 (2020).
[7] Hennessy, J. L. & Patterson, D. A. _Computer Architecture: A Quantitative Approach_. 6th edn (Morgan Kaufmann, 2017).
[8] Seshadri, V. et al. Ambit: in-memory accelerator for bulk bitwise operations using commodity DRAM technology. In _Proc. International Symposium on Microarchitecture_ 273–287 (2017).
[9] Gomez-Luna, J. et al. Benchmarking a New Paradigm: Experimental Analysis and Characterization of a Real Processing-in-Memory System. _IEEE Access_ **10**, 52565–52608 (2022).
[10] Shafiee, A. et al. ISAAC: A Convolutional Neural Network Accelerator with In-Situ Analog Arithmetic in Crossbars. In _Proc. International Symposium on Computer Architecture_ 14–26 (2016).
[11] Chen, Y. et al. DaDianNao: A Machine-Learning Supercomputer. In _Proc. International Symposium on Microarchitecture_ 609–622 (2014).
[12] Elliott, D. G., Stumm, M., Snelgrove, W. M., Cojocaru, C. & Mckenzie, R. Computational RAM: implementing processors in memory. _IEEE Des. Test Comput._ **16**, 32–41 (1999).
[13] Seshadri, V. et al. RowClone: fast and energy-efficient in-DRAM bulk data copy and initialization. In _Proc. International Symposium on Microarchitecture_ 185–197 (2013).
[14] Snyder, W. et al. Verilator. Version 5.054. https://github.com/verilator/verilator/tree/v5.054 (2026).
[15] Harris, C. R. et al. Array programming with NumPy. _Nature_ **585**, 357–362 (2020).
[16] Yin, S., Jiang, Z., Seo, J.-S. & Seok, M. XNOR-SRAM: In-Memory Computing SRAM Macro for Binary/Ternary Deep Neural Networks. _IEEE J. Solid-State Circuits_ **55**, 1733–1743 (2020).
[17] Chen, Z., Jin, Q., Yu, Z., Wang, Y. & Yang, K. DCT-RAM: A Driver-Free Process-In-Memory 8T SRAM Macro with Multi-Bit Charge-Domain Computation and Time-Domain Quantization. In _2022 IEEE Custom Integrated Circuits Conference (CICC)_ 1–2 (2022).
[18] Wan, W. et al. A compute-in-memory chip based on resistive random-access memory. _Nature_ **608**, 504–512 (2022).
[19] Joshi, V. et al. Accurate deep neural network inference using computational phase-change memory. _Nat. Commun._ **11**, 2473 (2020).
[20] Jung, S. et al. A crossbar array of magnetoresistive memory devices for in-memory computing. _Nature_ **601**, 211–216 (2022).
[21] Park, S., Lee, D., Kang, J., Choi, H. & Park, J.-H. Laterally gated ferroelectric field effect transistor (LG-FeFET) using $\alpha$-In2Se3 for stacked in-memory computing array. _Nat. Commun._ **14**, 6778 (2023).
[22] Jing, Z., Yan, B., Yang, Y. & Huang, R. VSDCA: A Voltage Sensing Differential Column Architecture Based on 1T2R RRAM Array for Computing-in-Memory Accelerators. _IEEE Trans. Circuits Syst. I Regul. Pap._ **69**, 4028–4041 (2022).
[23] Andrulis, T., Emer, J. S. & Sze, V. RAELLA: Reforming the Arithmetic for Efficient, Low-Resolution, and Low-Loss Analog PIM: No Retraining Required! In _Proc. International Symposium on Computer Architecture_ 1–16 (2023).
[24] Zhang, Y. et al. AIM: Software and Hardware Co-design for Architecture-level IR-drop Mitigation in High-performance PIM. In _Proc. International Symposium on Computer Architecture_ 849–866 (2025).
[25] Kim, H. et al. CrossBit: Bitwise Computing in NAND Flash Memory with Inter-Bitline Data Communication. In _Proc. International Symposium on Microarchitecture_ 1193–1206 (2025).
[26] Chen, J., Gao, C., Lu, Y., Zhang, Y. & Shu, J. Ares-Flash: Efficient Parallel Integer Arithmetic Operations Using NAND Flash Memory. In _Proc. International Symposium on Microarchitecture_ 1489–1503 (2024).
[27] Ferreira, J. D. et al. pLUTo: Enabling Massively Parallel Computation in DRAM via Lookup Tables. In _Proc. International Symposium on Microarchitecture_ 900–919 (2022).
[28] Hong, J. et al. LoCaLUT: Harnessing Capacity–Computation Tradeoffs for LUT-Based Inference in DRAM-PIM. In _Proc. International Symposium on High-Performance Computer Architecture_ 1–16 (2026).
[29] Tamarit, C. C., Wong, S. S., Vaishnav, A. & Martínez, J. F. BAAP: Coupling Compute-in-SRAM with DRAM Banks for Near-Memory Processing. In _Proc. International Symposium on Computer Architecture_ 416–430 (2026).
[30] Yue, Z. et al. 3D-PATH: A Hierarchy LUT Processing-in-memory Accelerator with Thermal-aware Hybrid Bonding Integration. In _Proc. International Symposium on Microarchitecture_ 78–93 (2025).
[31] Oliveira, G. F. et al. MIMDRAM: An End-to-End Processing-Using-DRAM System for High-Throughput, Energy-Efficient and Programmer-Transparent Multiple-Instruction Multiple-Data Computing. In _Proc. International Symposium on High-Performance Computer Architecture_ 186–203 (2024).
[32] Wong, R., Feinberg, B. & Ghose, S. DARTH-PUM: A Hybrid Processing-Using-Memory Architecture. In _Proc. International Conference on Architectural Support for Programming Languages and Operating Systems_ Vol. 2 563–582 (2026).
[33] Cui, Y. et al. PipeIMC: A Pipelined In-SRAM Computing Architecture. In _Proc. International Symposium on Computer Architecture_ 402–415 (2026).
[34] Xu, Y. et al. Memristors. _Nat. Rev. Methods Primers_ **6**, 87 (2026).
[35] Chen, P.-Y., Peng, X. & Yu, S. NeuroSim: A Circuit-Level Macro Model for Benchmarking Neuro-Inspired Architectures in Online Learning. _IEEE Trans. Comput.-Aided Des. Integr. Circuits Syst._ **37**, 3067–3080 (2018).
[36] Yuksel, I. E. et al. PuDHammer: Experimental Analysis of Read Disturbance Effects of Processing-using-DRAM in Real DRAM Chips. In _Proc. International Symposium on Computer Architecture_ 757–775 (2025).
[37] Tokuda, D. et al. PuDghost: Experimental Analysis of Computation Result Corruption in Processing-Using-Dram Operations on Real Dram Chips and Implications for Future Systems. In _Proc. International Symposium on Computer Architecture_ 370–386 (2026).
[38] Cılasun, H. et al. On Error Correction for Nonvolatile Processing-In-Memory. In _Proc. International Symposium on Computer Architecture_ 678–692 (2024).
[39] Shi, D. et al. Correcting processing-in-memory multiply-accumulate arithmetic errors with LDPC. _npj Unconv. Comput._ **3**, 14 (2026).
[40] Zhou, H. et al. DRCTL: A Disorder-Resistant Computation Translation Layer Enhancing the Lifetime and Performance of Memristive CIM Architecture. In _Proc. International Symposium on Microarchitecture_ 263–277 (2024).
[41] Waterman, A. & Asanović, K. (eds) _The RISC-V Instruction Set Manual, Volume I: Unprivileged ISA_. Document version 20191213 (RISC-V Foundation, 2019).
[42] Machetti, S., Schiavone, P. D., Ansaloni, G., Peón-Quirós, M. & Atienza, D. X-HEEP: An Open-Source, Configurable and Extendible RISC-V Platform for TinyAI Applications. In _2025 IEEE Computer Society Annual Symposium on VLSI (ISVLSI)_ 1–6 (2025).
[43] Ahn, J., Yoo, S., Mutlu, O. & Choi, K. PIM-enabled instructions: a low-overhead, locality-aware processing-in-memory architecture. In _Proc. International Symposium on Computer Architecture_ 336–348 (2015).
[44] Lee, S. et al. Hardware Architecture and Software Stack for PIM Based on Commercial DRAM Technology : Industrial Product. In _Proc. International Symposium on Computer Architecture_ 43–56 (2021).
[45] Zhao, Y. et al. UM-PIM: DRAM-based PIM with Uniform & Shared Memory Space. In _Proc. International Symposium on Computer Architecture_ 644–659 (2024).
[46] Seo, S. H. et al. FACIL: Flexible DRAM Address Mapping for SoC-PIM Cooperative On-device LLM Inference. In _Proc. International Symposium on High-Performance Computer Architecture_ 1720–1733 (2025).
[47] Qiu, K., Zhang, Y., Yan, B. & Huang, R. Heterogeneous Memory Architecture Accommodating Processing-in-Memory on SoC for AIoT Applications. In _2022 27th Asia and South Pacific Design Automation Conference (ASP-DAC)_ 383–388 (2022).
[48] Truong, M. S. Q. et al. The Memory Processing Unit: A Generalized Interface for End-to-End In-Memory Execution. In _Proc. International Symposium on High-Performance Computer Architecture_ 1–16 (2026).
[49] Baskaran, S., Kandemir, M. T. & Sampson, J. An architecture interface and offload model for low-overhead, near-data, distributed accelerators. In _Proc. International Symposium on Microarchitecture_ 1160–1177 (2022).
[50] Yu, S. et al. ComPASS: A Compatible PIM Protocol Architecture and Scheduling Solution for Processor-PIM Collaboration. In _Proc. International Symposium on Microarchitecture_ 49–62 (2025).
[51] Chen, L. et al. AsyncDIMM: Achieving Asynchronous Execution in DIMM-Based Near-Memory Processing. In _Proc. International Symposium on High-Performance Computer Architecture_ 518–532 (2025).
[52] Kal, H., Yoo, C. & Ro, W. W. AESPA: Asynchronous Execution Scheme to Exploit Bank-Level Parallelism of Processing-in-Memory. In _Proc. International Symposium on Microarchitecture_ 815–827 (2023).
[53] Kim, J. et al. PIM-CCA: An Efficient PIM Architecture with Optimized Integration of Configurable Functional Units. In _Proc. International Symposium on Microarchitecture_ 63–77 (2025).
[54] Perach, B., Ronen, R. & Kvatinsky, S. On Consistency for Bulk-Bitwise Processing-in-Memory. In _Proc. International Symposium on High-Performance Computer Architecture_ 705–717 (2023).
[55] Nag, A. & Balasubramonian, R. OrderLight: Lightweight Memory-Ordering Primitive for Efficient Fine-Grained PIM Computations. In _Proc. International Symposium on Microarchitecture_ 298–310 (2021).
[56] Lopes, A., Castro, D. & Romano, P. PIM-STM: Software Transactional Memory for Processing-In-Memory Systems. In _Proc. International Conference on Architectural Support for Programming Languages and Operating Systems_ Vol. 2 897–911 (2024).
[57] Gu, B. et al. Biscuit: A Framework for Near-Data Processing of Big Data Workloads. In _Proc. International Symposium on Computer Architecture_ 153–165 (2016).
[58] Zhu, Y. et al. MeMCISA: Memristor-Enabled Memory-Centric Instruction-Set Architecture for Database Workloads. In _Proc. International Symposium on Microarchitecture_ 1678–1692 (2024).
[59] Santos, S., Kepe, T. R. & Alves, M. A. Z. Improved Computation of Database Operators via Vector Processing Near-Data. In _Proc. IEEE International Symposium on Computer Architecture and High Performance Computing (SBAC-PAD)_ 1–11 (2023).
[60] Zhao, Y. et al. PUSHtap: PIM-based In-Memory HTAP with Unified Data Storage Format. In _Proc. International Conference on Architectural Support for Programming Languages and Operating Systems_ Vol. 3 179–194 (2025).
[61] Wang, Y. et al. NDSEARCH: Accelerating Graph-Traversal-Based Approximate Nearest Neighbor Search through Near Data Processing. In _Proc. International Symposium on Computer Architecture_ 368–381 (2024).
[62] Wong, R. et al. ANVIL: An In-Storage Accelerator for Name–Value Data Stores. In _Proc. International Symposium on Computer Architecture_ 388–404 (2025).
[63] Nadig, R. et al. Conduit: Programmer-Transparent Near-Data Processing Using Multiple Compute-Capable Resources in Solid State Drives. In _Proc. International Symposium on High-Performance Computer Architecture_ 1–20 (2026).
[64] Wilkinson, M. D. et al. The FAIR Guiding Principles for scientific data management and stewardship. _Sci. Data_ **3**, 160018 (2016).
[65] Collberg, C. & Proebsting, T. A. Repeatability in computer systems research. _Commun. ACM_ **59**, 62–69 (2016).
[66] Di Cosmo, R. & Zacchiroli, S. Software Heritage: Why and How to Preserve Software Source Code. In _iPRES 2017 - 14th International Conference on Digital Preservation_ 1–10 (2017).
[67] Sandve, G. K., Nekrutenko, A., Taylor, J. & Hovig, E. Ten Simple Rules for Reproducible Computational Research. _PLoS Comput. Biol._ **9**, e1003285 (2013).
[68] Peng, R. D. Reproducible Research in Computational Science. _Science_ **334**, 1226–1227 (2011).
[69] Binkert, N. et al. The gem5 simulator. _ACM SIGARCH Comput. Archit. News_ **39**, 1–7 (2011).
[70] Kim, Y., Yang, W. & Mutlu, O. Ramulator: A Fast and Extensible DRAM Simulator. _IEEE Comput. Archit. Lett._ **15**, 45–49 (2016).
[71] Luo, H. et al. Ramulator 2.0: A Modern, Modular, and Extensible DRAM Simulator. Preprint at https://arxiv.org/abs/2308.11030 (2023).
[72] Rosenfeld, P., Cooper-Balis, E. & Jacob, B. DRAMSim2: A Cycle Accurate Memory System Simulator. _IEEE Comput. Archit. Lett._ **10**, 16–19 (2011).
[73] Karandikar, S. et al. FireSim: FPGA-Accelerated Cycle-Exact Scale-Out System Simulation in the Public Cloud. In _Proc. International Symposium on Computer Architecture_ 29–42 (2018).
[74] Parashar, A. et al. Timeloop: A Systematic Approach to DNN Accelerator Evaluation. In _2019 IEEE International Symposium on Performance Analysis of Systems and Software (ISPASS)_ 304–315 (2019).
[75] Kwon, H. et al. Understanding Reuse, Performance, and Hardware Cost of DNN Dataflow: A Data-Centric Approach. In _Proc. International Symposium on Microarchitecture_ 754–768 (2019).
[76] Samajdar, A., Zhu, Y., Whatmough, P., Mattina, M. & Krishna, T. SCALE-Sim: Systolic CNN Accelerator Simulator. Preprint at https://arxiv.org/abs/1811.02883 (2018).
[77] Khairy, M., Shen, Z., Aamodt, T. M. & Rogers, T. G. Accel-Sim: An Extensible Simulation Framework for Validated GPU Modeling. In _Proc. International Symposium on Computer Architecture_ 473–486 (2020).
[78] Wang, R., Yue, W., Shi, D., Yang, Y. & Yan, B. OpenPIM: An Open-Source Programmable Processing-In-Memory Accelerator Design & Pipeline Simulation Framework. In _2025 10th International Conference on Integrated Circuits and Microsystems (ICICM)_ 824–829 (2025).
[79] Vieira, J., Roma, N., Falcao, G. & Tomas, P. gem5-ndp: Near-Data Processing Architecture Simulation From Low Level Caches to DRAM. In _Proc. IEEE International Symposium on Computer Architecture and High Performance Computing (SBAC-PAD)_ 41–50 (2022).
[80] Yang, C.-Y. et al. PNMAX: Mapping-Architecture Co-Exploration Framework for Processing near Memory. In _Proc. 59th IEEE/ACM International Symposium on Microarchitecture (MICRO)_ (2026).
[81] Noor, A. R. et al. PIM-AutoDSE: Automated ISA and Design Space Exploration for PIM. In _Proc. 59th IEEE/ACM International Symposium on Microarchitecture (MICRO)_ (2026).
[82] Shahroodi, T. et al. Swordfish: A Framework for Evaluating Deep Neural Network-based Basecalling using Computation-In-Memory with Non-Ideal Memristors. In _Proc. International Symposium on Microarchitecture_ 1437–1452 (2023).
[83] Hyun, B., Kim, T., Lee, D. & Rhu, M. Pathfinding Future PIM Architectures by Demystifying a Commercial PIM Technology. In _Proc. International Symposium on High-Performance Computer Architecture_ 263–279 (2024).
[84] Zhang, N. et al. Characterizing and Optimizing Realistic Workloads on a Commercial Compute-in-SRAM Device. In _Proc. International Symposium on Microarchitecture_ 1011–1025 (2025).
[85] Devic, A. et al. To PIM or not for emerging general purpose processing in DDR memory systems. In _Proc. International Symposium on Computer Architecture_ 231–244 (2022).
[86] Kruger, K., Pannain, R. & Azevedo, R. Using Logging-on-Write to Improve Non-Volatile Memory Checkpoints via Processing-in-Memory. In _Proc. IEEE International Symposium on Computer Architecture and High Performance Computing (SBAC-PAD)_ 68–77 (2023).
[87] Yang, A. et al. Qwen3 Technical Report. Preprint at https://arxiv.org/abs/2505.09388 (2025).
[88] Chen, Y.-H., Emer, J. & Sze, V. Eyeriss: A Spatial Architecture for Energy-Efficient Dataflow for Convolutional Neural Networks. In _Proc. International Symposium on Computer Architecture_ 367–379 (2016).
[89] Ankit, A. et al. PUMA: A Programmable Ultra-efficient Memristor-based Accelerator for Machine Learning Inference. In _Proc. International Conference on Architectural Support for Programming Languages and Operating Systems_ 715–731 (2019).
[90] Sharma, H. et al. Bit Fusion: Bit-Level Dynamically Composable Architecture for Accelerating Deep Neural Network. In _Proc. International Symposium on Computer Architecture_ 764–775 (2018).
[91] Zhou, Z., Li, C., Yang, F. & Sun, G. DIMM-Link: Enabling Efficient Inter-DIMM Communication for Near-Memory Processing. In _Proc. International Symposium on High-Performance Computer Architecture_ 302–316 (2023).
[92] Son, H. et al. PIMnet: A Domain-Specific Network for Efficient Collective Communication in Scalable PIM. In _Proc. International Symposium on High-Performance Computer Architecture_ 1557–1572 (2025).
[93] Shi, S. et al. CoCoTree: A Computation-Capable Architecture for Collective Communication in Scalable PIM. In _Proc. International Symposium on High-Performance Computer Architecture_ 1–16 (2026).
[94] Giannoula, C. et al. SparseP: Towards Efficient Sparse Matrix Vector Multiplication on Real Processing-In-Memory Architectures. _Proc. ACM Meas. Anal. Comput. Syst._ **6**, 1–49 (2022).
[95] Baek, D., Hwang, S. & Huh, J. pSyncPIM: Partially Synchronous Execution of Sparse Matrix Operations for All-Bank PIM Architectures. In _Proc. International Symposium on Computer Architecture_ 354–367 (2024).
[96] Tian, B., Chen, Q. & Gao, M. ABNDP: Co-optimizing Data Access and Load Balance in Near-Data Processing. In _Proc. International Conference on Architectural Support for Programming Languages and Operating Systems_ Vol. 3 3–17 (2023).
[97] Ahn, J., Hong, S., Yoo, S., Mutlu, O. & Choi, K. A scalable processing-in-memory accelerator for parallel graph processing. In _Proc. International Symposium on Computer Architecture_ 105–117 (2015).
[98] Yenimol, A. S., Nag, A., Park, C. H. & Black-Schaffer, D. CoGraf: Fully Accelerating Graph Applications with Fine-Grained PIM. In _Proc. International Conference on Architectural Support for Programming Languages and Operating Systems_ Vol. 2 409–425 (2026).
[99] Shin, C. et al. FALA: Locality-Aware PIM-Host Cooperation for Graph Processing with Fine-Grained Column Access. In _Proc. International Symposium on Microarchitecture_ 1520–1534 (2025).
[100] Yang, S. et al. GoPIM: GCN-Oriented Pipeline Optimization for PIM Accelerators. In _Proc. International Symposium on High-Performance Computer Architecture_ 657–670 (2025).
[101] Kim, T., Han, Y., Ha, S., Kim, J. & Kim, L.-S. EOD: Enabling Low Latency GNN Inference via Near-Memory Concatenate Aggregation. In _Proc. International Symposium on Computer Architecture_ 1125–1139 (2025).
[102] Liu, H. et al. Accelerating Personalized Recommendation with Cross-level Near-Memory Processing. In _Proc. International Symposium on Computer Architecture_ 1–13 (2023).
[103] Duan, C. et al. Towards Efficient SRAM-PIM Architecture Design by Exploiting Unstructured Bit-Level Sparsity. In _Proceedings of the 61st ACM/IEEE Design Automation Conference_ 1–6 (2024).
[104] Duan, C. et al. Efficient SRAM-PIM Co-Design by Joint Exploration of Value-Level and Bit-Level Sparsity. _IEEE Trans. Comput.-Aided Des. Integr. Circuits Syst._ **45**, 246–259 (2026).
[105] Aga, S. et al. Compute Caches. In _Proc. International Symposium on High-Performance Computer Architecture_ 481–492 (2017).
[106] Wu, Y. N., Emer, J. S. & Sze, V. Accelergy: An Architecture-Level Energy Estimation Methodology for Accelerator Designs. In _2019 IEEE/ACM International Conference on Computer-Aided Design (ICCAD)_ 1–8 (2019).
[107] Le Gallo, M. et al. A 64-core mixed-signal in-memory compute chip based on phase-change memory for deep neural network inference. _Nat. Electron._ **6**, 680–693 (2023).
[108] Flynn, M. J. Some Computer Organizations and Their Effectiveness. _IEEE Trans. Comput._ **C-21**, 948–960 (1972).
[109] Chen, T. et al. TVM: An Automated End-to-End Optimizing Compiler for Deep Learning. In _13th USENIX Symposium on Operating Systems Design and Implementation (OSDI 18)_ 578–594 (2018).
[110] Hajinazar, N. et al. SIMDRAM: a framework for bit-serial SIMD processing using DRAM. In _Proc. International Conference on Architectural Support for Programming Languages and Operating Systems_ 329–345 (2021).
[111] Peng, X., Wang, Y. & Yang, M.-C. CHOPPER: A Compiler Infrastructure for Programmable Bit-serial SIMD Processing Using Memory in DRAM. In _Proc. International Symposium on High-Performance Computer Architecture_ 1275–1288 (2023).
[112] Qu, S. et al. CIM-MLC: A Multi-level Compilation Stack for Computing-In-Memory Accelerators. In _Proc. International Conference on Architectural Support for Programming Languages and Operating Systems_ Vol. 2 185–200 (2024).
[113] Khan, A. A. et al. CINM (Cinnamon): A Compilation Infrastructure for Heterogeneous Compute In-Memory and Compute Near-Memory Paradigms. In _Proc. International Conference on Architectural Support for Programming Languages and Operating Systems_ Vol. 4 31–46 (2024).
[114] Leitersdorf, O., Ronen, R. & Kvatinsky, S. PyPIM: Integrating Digital Processing-in-Memory from Microarchitectural Design to Python Tensors. In _Proc. International Symposium on Microarchitecture_ 1632–1647 (2024).
[115] Farzaneh, H. et al. C4CAM: A Compiler for CAM-based In-memory Accelerators. In _Proc. International Conference on Architectural Support for Programming Languages and Operating Systems_ Vol. 3 164–177 (2024).
[116] Shin, Y., Kang, D. & Sung, H. ATiM: Autotuning Tensor Programs for Processing-in-DRAM. In _Proc. International Symposium on Computer Architecture_ 899–915 (2025).
[117] Liu, J. et al. OptiPIM: Optimizing Processing-in-Memory Acceleration Using Integer Linear Programming. In _Proc. International Symposium on Computer Architecture_ 867–883 (2025).
[118] Yang, P. et al. DCC: Data-Centric Compilation of Machine Learning Kernels for Processing-In-Memory Architectures. In _Proc. International Symposium on Computer Architecture_ 2582–2599 (2026).
[119] Wang, Z., Liu, C., Arora, A., John, L. & Nowatzki, T. Infinity Stream: Portable and Programmer-Friendly In-/Near-Memory Fusion. In _Proc. International Conference on Architectural Support for Programming Languages and Operating Systems_ Vol. 3 359–375 (2023).
[120] Li, C. et al. PIM-DL: Expanding the Applicability of Commodity DRAM-PIMs for Deep Learning via Algorithm-System Co-Optimization. In _Proc. International Conference on Architectural Support for Programming Languages and Operating Systems_ Vol. 2 879–896 (2024).
[121] De Oliveira Junior, G. F. et al. PipeDRAM: Eliminating Runtime Data Transposition Requirements for In-DRAM Computation via Hardware/Software Pipelining. In _Proc. 59th IEEE/ACM International Symposium on Microarchitecture (MICRO)_ (2026).
[122] Lee, D., Hyun, B., Kim, T. & Rhu, M. PIM-MMU: A Memory Management Unit for Accelerating Data Transfers in Commercial PIM Systems. In _Proc. International Symposium on Microarchitecture_ 627–642 (2024).
[123] Li, Y., Tian, B., Ren, Y. & Gao, M. Stream-Based Data Placement for Near-Data Processing with Extended Memory. In _Proc. International Symposium on Microarchitecture_ 1648–1662 (2024).
[124] Wang, Z., Liu, C., Beckmann, N. & Nowatzki, T. Affinity Alloc: Taming Not-So Near-Data Computing. In _Proc. International Symposium on Microarchitecture_ 784–799 (2023).
[125] Lee, D., Hyun, B., Kwon, Y. & Rhu, M. PIM-Malloc: A Fast and Scalable Dynamic Memory Allocator for Processing-In-Memory (PIM) Architectures. In _Proc. International Symposium on High-Performance Computer Architecture_ 1–17 (2026).
[126] Williams, S., Waterman, A. & Patterson, D. Roofline: an insightful visual performance model for multicore architectures. _Commun. ACM_ **52**, 65–76 (2009).
[127] Jacob, B. et al. Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference. In _2018 IEEE/CVF Conference on Computer Vision and Pattern Recognition_ 2704–2713 (2018).
[128] Frantar, E., Ashkboos, S., Hoefler, T. & Alistarh, D. GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers. Preprint at https://arxiv.org/abs/2210.17323 (2022).
[129] Lin, J. et al. AWQ: Activation-aware Weight Quantization for On-Device LLM Compression and Acceleration. _Proc. Mach. Learn. Syst._ **6**, 87–100 (2024).
[130] Ashkboos, S. et al. QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs. Preprint at https://arxiv.org/abs/2404.00456 (2024).
[131] Li, Y. et al. SRAM-Based Processing-In-Memory Design with Kullback-Leibler Divergence-Based Dynamic Precision Quantization. In _Proceedings of the Great Lakes Symposium on VLSI 2023_ 189–192 (2023).
[132] Matsushima, K., Okoshi, Y., Motomura, M. & Fujiki, D. AQPIM: Breaking the PIM Capacity Wall for LLMs with in-Memory Activation Quantization. In _Proc. International Symposium on High-Performance Computer Architecture_ 1–17 (2026).
[133] Xie, T. et al. Bringing Near Data Processing Into the Low-Bit Floating-Point Era. In _Proc. International Symposium on Computer Architecture_ 1383–1399 (2026).
[134] Chen, Y. et al. P^3-LLM: An Integrated NPU-PIM Accelerator for Edge LLM Inference Using Hybrid Numerical Formats. In _Proc. International Symposium on Computer Architecture_ 604–619 (2026).
[135] Vaswani, A. et al. Attention is All you Need. _Adv. Neural Inf. Process. Syst._ **30** (2017).
[136] Wolf, T. et al. Transformers: State-of-the-Art Natural Language Processing. In _Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing: System Demonstrations_ 38–45 (2020).
[137] Shazeer, N. Fast Transformer Decoding: One Write-Head is All You Need. Preprint at https://arxiv.org/abs/1911.02150 (2019).
[138] Ainslie, J. et al. GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints. In _Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing_ 4895–4901 (2023).
[139] Su, J. et al. RoFormer: Enhanced transformer with Rotary Position Embedding. _Neurocomputing_ **568**, 127063 (2024).
[140] Zhang, B. & Sennrich, R. Root Mean Square Layer Normalization. _Adv. Neural Inf. Process. Syst._ **32** (2019).
[141] Shazeer, N. GLU Variants Improve Transformer. Preprint at https://arxiv.org/abs/2002.05202 (2020).
[142] Goldberg, D. What every computer scientist should know about floating-point arithmetic. _ACM Comput. Surv._ **23**, 5–48 (1991).
[143] Higham, N. J. _Accuracy and Stability of Numerical Algorithms: Second Edition_. (Society for Industrial and Applied Mathematics, 2002).
[144] Mitchell, M. et al. Model Cards for Model Reporting. In _Proceedings of the Conference on Fairness, Accountability, and Transparency_ 220–229 (2019).
[145] Gebru, T. et al. Datasheets for datasets. _Commun. ACM_ **64**, 86–92 (2021).
[146] Smith, A. M., Katz, D. S., Niemeyer, K. E. & FORCE11 Software Citation Working Group Software citation principles. _PeerJ Comput. Sci._ **2**, e86 (2016).
[147] Park, J. et al. AttAcc! Unleashing the Power of PIM for Batched Transformer-based Generative Model Inference. In _Proc. International Conference on Architectural Support for Programming Languages and Operating Systems_ Vol. 2 103–119 (2024).
[148] Zhou, M., Xu, W., Kang, J. & Rosing, T. TransPIM: A Memory-based Acceleration via Software-Hardware Co-Design for Transformer. In _Proc. International Symposium on High-Performance Computer Architecture_ 1071–1085 (2022).
[149] Seo, M. et al. IANUS: Integrated Accelerator based on NPU-PIM Unified Memory System. In _Proc. International Conference on Architectural Support for Programming Languages and Operating Systems_ Vol. 3 545–560 (2024).
[150] Zhai, Y., Li, B., Yan, B. & Wang, J. STAR: An Efficient Softmax Engine for Attention Model with RRAM Crossbar. In _2023 Design, Automation & Test in Europe Conference & Exhibition (DATE)_ 1–2 (2023).
[151] Yang, J., Su, Y., Fu, Y., Tang, J. & Yan, B. M3DKV: Monolithic 3D Gain Cell Memory Enabled Efficient KV Cache & Processing. In _2026 31st Asia and South Pacific Design Automation Conference (ASP-DAC)_ 674–680 (2026).
[152] Heo, G. et al. NeuPIMs: NPU-PIM Heterogeneous Acceleration for Batched LLM Inferencing. In _Proc. International Conference on Architectural Support for Programming Languages and Operating Systems_ Vol. 3 722–737 (2024).
[153] Gu, Y. et al. PIM Is All You Need: A CXL-Enabled GPU-Free System for Large Language Model Inference. In _Proc. International Conference on Architectural Support for Programming Languages and Operating Systems_ Vol. 2 862–881 (2025).
[154] Kwon, W. et al. Efficient Memory Management for Large Language Model Serving with PagedAttention. In _Proceedings of the 29th Symposium on Operating Systems Principles_ 611–626 (2023).
[155] Kwon, H. et al. PIMphony: Overcoming Bandwidth and Capacity Inefficiency in PIM-Based Long-Context LLM Inference System. In _Proc. International Symposium on High-Performance Computer Architecture_ 1–21 (2026).
[156] Fan, Z. et al. STARC: Selective Token Access with Remapping and Clustering for Efficient LLM Decoding on PIM Systems. In _Proc. International Conference on Architectural Support for Programming Languages and Operating Systems_ Vol. 2 1863–1879 (2026).
[157] Liu, Q. et al. CHIME: A Case for Efficient Long-Context Attention-FC Disaggregated Inference with DIMM-PIM. In _Proc. International Symposium on Computer Architecture_ 1–17 (2026).
[158] Liu, C. et al. HeterRAG: Heterogeneous Processing-in-Memory Acceleration for Retrieval-augmented Generation. In _Proc. International Symposium on Computer Architecture_ 884–898 (2025).
[159] Liu, C. et al. Meridian: In-Memory Acceleration for RAG with Document Attention Decomposition. In _Proc. International Symposium on Computer Architecture_ 387–401 (2026).
[160] Jang, J.-W. et al. Accelerating Retrieval Augmented Language Model via PIM and PNM Integration. In _Proc. International Symposium on Microarchitecture_ 246–262 (2025).
[161] Jang, H. et al. A Cost-Effective Near-Storage Processing Solution for Offline Inference of Long-Context LLMs. In _Proc. International Conference on Architectural Support for Programming Languages and Operating Systems_ Vol. 2 5–24 (2026).
[162] Choi, J., Park, J., Kyung, K., Kim, N. S. & Ho Ahn, J. Unleashing the Potential of PIM: Accelerating Large Batched Inference of Transformer-Based Generative Models. In _Proc. International Symposium on High-Performance Computer Architecture_ 614 (2024).
[163] Lee, H. et al. PAISE: PIM-Accelerated Inference Scheduling Engine for Transformer-based LLM. In _Proc. International Symposium on High-Performance Computer Architecture_ 1707–1719 (2025).
[164] He, Y. et al. PAPI: Exploiting Dynamic Parallelism in Large Language Model Decoding with a Processing-In-Memory-Enabled Computing System. In _Proc. International Conference on Architectural Support for Programming Languages and Operating Systems_ Vol. 2 766–782 (2025).
[165] Li, C. et al. SpecPIM: Accelerating Speculative Inference on PIM-Enabled System via Architecture-Dataflow Co-Exploration. In _Proc. International Conference on Architectural Support for Programming Languages and Operating Systems_ Vol. 3 950–965 (2024).
[166] Wang, R. et al. Adaptive Draft Sequence Length: Enhancing Speculative Decoding Throughput on PIM-Enabled Systems. In _Proc. International Symposium on High-Performance Computer Architecture_ 1–15 (2026).
[167] Sheng, Y. et al. FlexGen: High-Throughput Generative Inference of Large Language Models with a Single GPU. In _International Conference on Machine Learning_ 31094–31116 (2023).
[168] Yu, G.-I., Jeong, J. S., Kim, G.-W., Kim, S. & Chun, B.-G. Orca: A Distributed Serving System for Transformer-Based Generative Models. In _16th USENIX Symposium on Operating Systems Design and Implementation (OSDI 22)_ 521–538 (2022).
[169] Dao, T., Fu, D., Ermon, S., Rudra, A. & Ré, C. FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness. _Adv. Neural Inf. Process. Syst._ **35**, 16344–16359 (2022).
[170] Patel, P. et al. Splitwise: Efficient Generative LLM Inference Using Phase Splitting. In _Proc. International Symposium on Computer Architecture_ 118–132 (2024).
[171] Reddi, V. J. et al. MLPerf Inference Benchmark. In _Proc. International Symposium on Computer Architecture_ 446–459 (2020).
[172] Xiao, G. et al. SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models. In _International Conference on Machine Learning_ 38087–38099 (2023).
[173] Grattafiori, A. et al. The Llama 3 Herd of Models. Preprint at https://arxiv.org/abs/2407.21783 (2024).
[174] Holtzman, A., Buys, J., Du, L., Forbes, M. & Choi, Y. The Curious Case of Neural Text Degeneration. Preprint at https://arxiv.org/abs/1904.09751 (2019).
[175] Zhang, Y., Suda, N., Lai, L. & Chandra, V. Hello Edge: Keyword Spotting on Microcontrollers. Preprint at https://arxiv.org/abs/1711.07128 (2017).
[176] Lai, L., Suda, N. & Chandra, V. CMSIS-NN: Efficient Neural Network Kernels for Arm Cortex-M CPUs. Preprint at https://arxiv.org/abs/1801.06601 (2018).
[177] Lin, J. et al. MCUNet: Tiny Deep Learning on IoT Devices. _Adv. Neural Inf. Process. Syst._ **33**, 11711–11722 (2020).
[178] Banbury, C. et al. MLPerf Tiny Benchmark. In _Proceedings of the Neural Information Processing Systems Track on Datasets and Benchmarks_ 1 (2021).
[179] Kim, M. J. et al. OpenVLA: An Open-Source Vision-Language-Action Model. Preprint at https://arxiv.org/abs/2406.09246 (2024).
[180] Lawhern, V. J. et al. EEGNet: a compact convolutional neural network for EEG-based brain–computer interfaces. _J. Neural Eng._ **15**, 056013 (2018).
[181] Chen, X.-J., Chen, H.-P. & Yang, C.-L. PointCIM: A Computing-in-Memory Architecture for Accelerating Deep Point Cloud Analytics. In _Proc. International Symposium on Microarchitecture_ 1309–1322 (2024).
[182] Wang, Z. et al. COMPASS: SRAM-Based Computing-in-Memory SNN Accelerator with Adaptive Spike Speculation. In _Proc. International Symposium on Microarchitecture_ 1090–1106 (2024).
[183] Xie, C. et al. Memristive In-Memory Object Detection with 128 Mb C-Doped Ge_2Sb_2Te_5PCM Chip. _Adv. Sci._ **12**, e05678 (2025).
[184] Saed, M., Nair, P. J. & Aamodt, T. M. RayN: Ray Tracing Acceleration with Near-memory Computing. In _Proc. International Symposium on Microarchitecture_ 277–291 (2025).
[185] Li, Y., Jin, Y., Tian, B., Zhang, H. & Gao, M. ANSMET: Approximate Nearest Neighbor Search with Near-Memory Processing and Hybrid Early Termination. In _Proc. International Symposium on Computer Architecture_ 1093–1107 (2025).
[186] Zou, C. et al. NasZip: Software and Hardware Co-Design to Accelerate Approximate Nearest Neighbor Search with DIMM-Based Near-Data Processing. In _Proc. International Symposium on Computer Architecture_ 1400–1416 (2026).
[187] Lattner, C. et al. MLIR: Scaling Compiler Infrastructure for Domain Specific Computation. In _2021 IEEE/ACM International Symposium on Code Generation and Optimization (CGO)_ 2–14 (2021).
[188] Grosser, T., Groesslinger, A. & Lengauer, C. Polly: Performing Polyhedral Optimizations on a Low-Level Intermediate Representation. _Parallel Process. Lett._ **22**, 1250010 (2012).
[189] Yang, J. et al. Beyond Prefill-Decode Disaggregation: Dissecting LLM Inference for Heterogeneous Platforms via Dynamic Operator Scheduling. In _Proc. 59th IEEE/ACM International Symposium on Microarchitecture (MICRO)_ (2026).
[190] Zhao, S. et al. Rethinking Unified Memory for NPU–PIM Systems: Dual-View Memory for Dynamic Inference of LLM. In _Proc. 59th IEEE/ACM International Symposium on Microarchitecture (MICRO)_ (2026).
[191] Park, H., Jeong, I., Lim, J., Hyun, J. & Lee, H.-J. HyPIM: A Unified PIM Architecture for Accelerating Mamba-Transformer Hybrid Model Inference. In _Proc. 59th IEEE/ACM International Symposium on Microarchitecture (MICRO)_ (2026).
[192] Lee, S., Park, K., Shin, K. & Gavrilovska, A. AXLE: Coordinated Offloading with Asynchronous Back-Streaming in Computational Memory Systems. In _Proc. International Symposium on Computer Architecture_ 2567–2581 (2026).
[193] Zhao, Y. et al. COSM: A Cooperative Scheduling Framework for Concurrent PIM and CPU Execution on Mobile Devices. In _Proc. International Symposium on Computer Architecture_ 34–51 (2026).
[194] Ham, H. et al. Low-Overhead General-Purpose Near-Data Processing in CXL Memory Expanders. In _Proc. International Symposium on Microarchitecture_ 594–611 (2024).
[195] Schwedock, B. C. & Beckmann, N. Leviathan: A Unified System for General-Purpose Near-Data Computing. In _Proc. International Symposium on Microarchitecture_ 1278–1294 (2024).
[196] Raman, S. R. S., John, L. & Kulkarni, J. P. SPARK: Sparsity Aware, Low Area, Energy-Efficient, Near-memory Architecture for Accelerating Linear Programming Problems. In _Proc. International Symposium on High-Performance Computer Architecture_ 99–112 (2025).
[197] Fu, Y. et al. Probabilistic Compute-in-Memory Design for Efficient Markov Chain Monte Carlo Sampling. _IEEE Trans. Circuits Syst. I Regul. Pap._ **71**, 703–716 (2024).
[198] Sundara Raman, S. R., John, L. K. & Kulkarni, J. P. SACHI: A Stationarity-Aware, All-Digital, Near-Memory, Ising Architecture. In _Proc. International Symposium on High-Performance Computer Architecture_ 719–731 (2024).
[199] Chiang, H.-W., Nien, C.-F., Cheng, H.-Y. & Huang, K.-P. ReAIM: A ReRAM-based Adaptive Ising Machine for Solving Combinatorial Optimization Problems. In _Proc. International Symposium on Computer Architecture_ 58–72 (2024).
