# One Checkpoint, Four Converters: Per Input Disagreement After On Device Conversion and a Probe Set That Catches It

> **Paper metadata**
>
> - **Authors:** Sharven Rane
> - **Published:** 2026-11-22
> - **Venue:** arXiv (no publication venue in its registry records)
> - **Identifier:** `arXiv:2611.29661v1`
> - **Source URL:** https://arxiv.org/abs/2611.29661v1
> - **Edition:** arxiv:2611.29661v1
> - **Ingest source:** `README/Papers/pdfs/2026-rane-one-checkpoint-four-converters-per-input.pdf`
> - **PDF SHA-256:** `6e00522c3cc40f9576f870b930375d5799a1e24b078e7747f3b65219b50f475c`
> - **Evidence Digest:** `dc7b36ca7fe8ab79fc405ac1e396dbff3fd3bad5acfdd5c81e6720b71b4f9cd5`
> - **Ingested:** 2027-01-01
> - **Transcription method:** pymupdf4llm + clean-pdf-http.py (accounts/fireworks/routers/deepseek-v4p1-flash-1214-ultrafast, gated by check-cleanup.py)

## Related repository material

- **Papers:** [Fault Localization for Buggy Deep Learning Framework Conversions in Image Recognition](./2023-louloudakis-fault-localization-buggy-deep-learning-framework.md) — cited in references (arXiv:2023.00147)

- **Plan & brief:** [Plan 002 — Verification pipeline](../Plans/002-verification-pipeline-and-ergonomics-plan.md) · [Research brief](../Guides/.briefs/inference-verification-methodology-find-papers-brief.md) — this search collected the paper for its kernel, scheduler or measurement verification method.

---

**One Checkpoint, Four Converters: Per Input Disagreement After On Device Conversion and a Probe Set That Catches It**

**Sharven Rane**<sup>1</sup>

# Abstract

A model converted for on device or accelerated inference ships once its top 1 accuracy matches the source model. Accuracy can match while individual decisions change, and the converter, its INT8 recipe and its calibration draw each move them. We convert 5 public checkpoints (four ImageNet classifiers and a sentiment model) with the documented FP32 and INT8 recipes of ExecuTorch, LiteRT, ONNX Runtime and TensorRT and compare every top 1 decision with the PyTorch source on 7,854 images and 1,938 sentences. All 34 strict FP32 conversions reproduce every decision, yet each of the 4 vision INT8 recipes that keeps accuracy equivalent flips more than 1% of decisions: ONNX Runtime static INT8 flips 4.07% (95% CI [3.65, 4.53]) of ResNet 50 decisions while accuracy moves by _−_ 0.15 points, and two builds of that recipe from different calibration draws disagree on 3.44% [3.06, 3.88]. Where accuracy is kept, the flipped inputs are the ones the source model barely decides (AUROC of the source margin 0.90 to 0.97 on ResNet 50, every 95% CI inside [0.89, 0.98]), but our preregistered claim that this holds for every recipe fails on the two mobile networks, where INT8 breaks accuracy outright. A probe set of the 200 training inputs with the smallest source margin, chosen before any conversion, flags all 40 vision stacks (recall 95% CI [0.91, 1.00]) and all 6 text stacks that flip at least 0.5% of decisions and none of the exact FP32 conversions, so conversion checks should compare decisions on such a probe set, not accuracy.

> 1Independent Researcher. Correspondence to: Sharven Rane <sharvenrane7@gmail.com>.

_Preprint. November 2026._

# 1. Introduction

A trained model rarely runs where it was trained. Phones run it through LiteRT, Core ML or ExecuTorch, servers through ONNX Runtime or TensorRT, and the step that gets it there is a converter followed, more often than not, by INT8 post training quantization. Teams accept a converted model when its top 1 accuracy on a held out set matches the source model within a tolerance. That check is cheap and it is what the converters’ own tutorials show.

Accuracy can match while the decisions underneath it change. Take one ResNet 50 image from our evaluation set: PyTorch calls it a golden retriever with probability 0.14 against 0.12 for cocker spaniel; the same checkpoint converted with LiteRT’s documented static INT8 recipe calls it a cocker spaniel (0.16 against 0.12). The image is not exotic: it is the median of the 74 such swaps that recipe makes on this model. Every one of them is a user who sees a different answer after the update, and accuracy hides them because swaps in both directions cancel: the ONNX Runtime INT8 build of ResNet 50 fixes 102 source errors and introduces 114.

We measure this per input disagreement for one fixed checkpoint across four converters. The measurement is easy to get wrong in both directions. A harness that is not bitwise reproducible invents flips; on the conversion side, a TF32 default silently changes FP32 numerics and an INT8 build depends on which 256 calibration inputs were drawn. We therefore show first that the instrument reads zero where it should (Section 3), report every rate with an interval next to a calibration redraw floor, and fixed the claims, thresholds and stacks in a preregistration before the main runs.

Strict FP32 conversions reproduce all decisions. The INT8 recipes split into two groups: on MobileNetV3 and EfficientNet they lose accuracy outright, which any accuracy check catches; on ResNet 50 and DeiT they keep accuracy equivalent and flip 2.42% to 4.07% of decisions, which no accuracy check catches. A probe set picked from the source model alone catches both.

## Contributions.

- **Every vision INT8 recipe that keeps accuracy flips more than 1% of decisions**: 4 of 4 equivalent primary recipes, up to 4.07% [3.65, 4.53] at an accuracy change of −0.15 points, while all 34 strict FP32 conversions flip none (Figure 1a, Table 2, Section 4.1).

- **The source margin locates the flips only where accuracy is kept**: the preregistered claim that it predicts flips for every recipe (AUROC at least 0.85) and that flip sets overlap across converters (lift at least 3) is refuted on MobileNetV3 and EfficientNet and holds on ResNet 50 and DeiT (Figure 1b, Figure 2, Section 4.2).

- **200 low margin probes chosen before conversion flag every nonconformant stack**: recall 40 of 40 vision stacks (95% CI [0.91, 1.00]) and 6 of 6 text stacks ([0.54, 1.00]), no false alarm on 27 plus 8 exact conversions, and probe flip rates rank stacks like the full evaluation set (Spearman 0.988 for vision) (Figure 3, Section 4.3).

We also report five converter defects found while running the documented recipes, two of which pass export and fail only when the runtime loads the model (Table 3).

_Figure 1._ INT8 conversions that keep top 1 accuracy within 1 point still flip 2.42 to 4.07% of decisions, and the flips sit where the source model barely decides. (a) Every converted vision stack of four models: top 1 accuracy change against the share of inputs whose decision differs from PyTorch FP32; bars are 95% bootstrap intervals over 7,854 images; the shaded band is the preregistered equivalence margin. Strict FP32 conversions sit at the origin. (b) DeiT tiny, share of inputs flipped by the two INT8 recipes that run on it, by decile of the source margin (top 1 minus top 2 probability); bands are 95% bootstrap intervals.

# 2. Setup

**Models and inputs.** We convert 5 public checkpoints: MobileNetV3 Large, EfficientNet B0 and ResNet 50 from torchvision, DeiT tiny, and DistilBERT fine tuned on SST-2. Vision models are scored on the validation splits of Imagenette and Imagewoof (7,854 images of ten easy and ten fine grained ImageNet classes) with their full 1000 way output; DistilBERT on SST-2 validation and Rotten Tomatoes test (1,938 sentences). Preprocessing is computed once in numpy, so every runtime receives the same float32 tensor bit for bit. Calibration uses two disjoint draws of 256 training inputs; a further 2,000 training inputs form the probe pool of Section 4.3. All three sets are disjoint from evaluation.

**Decisions and flips.** The decision is the top 1 class. The reference stack is PyTorch 2.11 eager on CPU in FP32 at batch size 1. A flip is an input whose decision under a converted stack differs from the reference decision on the same input; the flip rate is flips over inputs. Inputs are independent, so intervals are a bootstrap over inputs (2000 resamples) and zero counts get the exact one sided 95% Clopper Pearson bound. Accuracy is called equivalent when the paired 95% interval of its change lies within ±1 percentage point (pp).

**Converters and recipes.** Each converter runs its documented path and, for INT8, its documented post training recipe: ONNX Runtime 1.29 static QDQ (per channel, MinMax) and dynamic quantization; TensorRT 10.16 FP32, TF32, FP16 and explicit INT8 from a symmetric QDQ graph; ExecuTorch 1.2 with the XNNPACK delegate in FP32 and PT2E INT8, plus its portable kernels; LiteRT through litert_torch in FP32, PT2E static and dynamic INT8, and the LiteRT Quantizer recipe with int8 weights and float activations. The primary INT8 recipe of each converter is fixed in advance (static per channel for vision; dynamic for text, where it is the documented transformer recipe). Core ML models convert with coremltools but cannot run off macOS, so Core ML enters only as conversion success. ExecuTorch and LiteRT run their x86 CPU kernels, the kernel families phones use; this is a CPU proxy, not a phone measurement. In total we evaluate 116 stacks; stacks that fail to build or load are listed in Table 3 and excluded from rates. ExecuTorch portable kernels need hours per pass, so

# One Checkpoint, Four Converters

they ran on four of the five models (not ResNet 50).

**Claims and decision rules.** The preregistration fixes three claims. C1: among vision INT8 primary recipes with equivalent accuracy, at least half have a flip rate whose lower bound exceeds 1% and 5 times the FP32 noise floor. C2: (a) the AUROC of the negative source margin for predicting a flip is at least 0.85 for every vision INT8 primary recipe; (b) every pair of primary recipes on a model shares flips at least 3 times more often than independence predicts (lift). C3: a probe set of the 200 lowest margin inputs from the probe pool ranks stacks like the evaluation set (Spearman at least 0.9), and the rule “flag a stack if any probe flips” catches every stack with an evaluation flip rate of at least 0.5% with at most one false alarm among the exact FP32 conversions, while 200 random probes catch fewer.

## 3. The instrument works

Table 1 shows the controls before any claim. A rerun of the reference gives bitwise identical logits on all five models (K1). Batch size 32, one thread, PyTorch 2.14 and CUDA FP32 without TF32 flip no decision on any model, so the FP32 noise floor is zero (K2). All 34 strict FP32 conversions also flip no decision (K3); with 7,854 images the one sided bound is 0.04% per vision stack and 0.15% for text. The largest logit difference among them is 4.5×10⁻³, too small to cross a decision on this data.

One preregistered FP32 stack does flip. TensorRT’s default build allows TF32 matrix units, and it flips 9 MobileNetV3 decisions (0.11%, bound 0.20%): above the 0.1% line, below the 0.3% bound, and the documented behaviour of that flag rather than a defect. A team that converts “in FP32” with defaults has already flipped decisions. TensorRT FP16 flips at most 0.33% [0.22, 0.47] (MobileNetV3) and none on DistilBERT.

The last floor is the calibration draw (K4). Two builds of the same INT8 recipe from two disjoint 256 input draws disagree with each other on 3.44% [3.06, 3.88] of ResNet 50 inputs (ONNX Runtime) and 4.16% [3.74, 4.63] of DeiT inputs (LiteRT), about as often as either disagrees with the source (last column of Table 2). An INT8 flip rate is therefore a property of a recipe and a calibration sample, not of the converter alone.

# 4. Results

## 4.1. INT8 conversions flip decisions that accuracy does not show

Table 2 and Figure 1a give every INT8 primary recipe. On MobileNetV3 and EfficientNet no INT8 recipe is equivalent: accuracy changes by _−_ 2.57 to _−_ 55.35 points on MobileNetV3 and _−_ 9.33 to _−_ 84.25 on EfficientNet. These conversions are broken in a way an accuracy check sees, and C1 conditions on equivalence, so they neither support nor refute it. The spread across converters on the same checkpoint is itself large: the same EfficientNet weights keep 16.97% flips with ExecuTorch and 98.13% with TensorRT.

_Table 1._ Every strict FP32 conversion reproduces every PyTorch decision. Cells: flips against PyTorch CPU FP32 (7,854 images per vision model, 1,938 sentences); last row: exact one sided 95% Clopper Pearson bound at 0 flips. n/r: not run (B4, B5, run time). ORT ONNX Runtime, TRT TensorRT, ET ExecuTorch.

| Stack                   | MNv3 | EffB0 | R50  | DeiT | DBERT |
| ----------------------- | ---- | ----- | ---- | ---- | ----- |
| _Controls (K1, K2)_     |      |       |      |      |       |
| PyTorch rerun (K1)      | 0    | 0     | 0    | 0    | 0     |
| PyTorch batch 32        | 0    | 0     | 0    | 0    | 0     |
| PyTorch 1 thread        | 0    | 0     | 0    | 0    | 0     |
| PyTorch 2.14            | 0    | 0     | 0    | 0    | 0     |
| PyTorch CUDA FP32       | 0    | 0     | 0    | 0    | 0     |
| _FP32 conversions (K3)_ |      |       |      |      |       |
| ORT CPU                 | 0    | 0     | 0    | 0    | 0     |
| ORT CPU, no opt.        | 0    | 0     | 0    | 0    | 0     |
| ORT CUDA                | 0    | 0     | 0    | 0    | 0     |
| TRT FP32                | 0    | 0     | 0    | 0    | 0     |
| ET XNNPACK              | 0    | 0     | 0    | 0    | 0     |
| ET portable             | 0    | 0     | n/r  | 0    | 0     |
| LiteRT                  | 0    | 0     | 0    | 0    | 0     |
| TRT default (TF32)      | 9    | 3     | 1    | 5    | 0     |
| TRT FP16                | 26   | 20    | 10   | 11   | 0     |
| Bound at 0 flips (%)    | 0.04 | 0.04  | 0.04 | 0.04 | 0.15  |

On ResNet 50 and DeiT, 4 of the 14 vision primary recipes are equivalent, and all 4 have a flip rate lower bound above 1% with a noise floor of zero, so C1 holds. ONNX Runtime flips 4.07% [3.65, 4.53] of ResNet 50 decisions at _−_ 0.15 points, ExecuTorch 2.48% [2.16, 2.84] and LiteRT 2.42% [2.10, 2.78]; LiteRT flips 3.65% [3.28, 4.07] of DeiT decisions at _−_ 0.06 points. On text, the dynamic recipes of ExecuTorch and LiteRT stay equivalent and flip 0.26% [0.05, 0.52] and 0.67% [0.31, 1.03]; ONNX Runtime static QDQ breaks DistilBERT ( _−_ 38.49 points).

## 4.2. The margin locates flips only where accuracy is kept (C2 refuted)

C2 is refuted as preregistered. Part (a) required an AUROC of at least 0.85 for every vision primary recipe; it fails on MobileNetV3 (0.68 to 0.92, every 95% CI inside [0.67, 0.92]) and EfficientNet (0.63 to 0.84, inside [0.61, 0.85]). Part (b) required a lift of at least 3 for every pair of primary recipes; it fails on the same two models, where pairs reach lifts as low as 1.2 [1.2, 1.3] and 1.0 [1.0, 1.0] and only the ExecuTorch and LiteRT pair, the two recipes with the fewest flips, passes (Figure 2). Both failures come from recipes that flip a large share of inputs: a recipe that flips most inputs flips confident ones too, and the lift of two flip sets cannot exceed one over the larger flip rate, so near 1 is the only possible value.

_Table 2._ Vision INT8 recipes either break accuracy or keep it while flipping 2.4 to 4.1% of decisions; builds from two disjoint 256 input calibration draws disagree about as often (K4, last column). 95% bootstrap CIs over 7,854 images or 1,938 sentences. EQ: accuracy change CI inside _±_ 1 pp. Bold: EQ and flip rate lower bound above 1% (C1). n/a: no calibration; missing rows: B4, B5.

| Model             | INT8 recipe          | Flip rate (%)<br>[95% CI] | Accuracy change (pp)<br>[95% CI] | EQ  | Calibration redraw (%)<br>[95% CI] |
| ----------------- | -------------------- | ------------------------- | -------------------------------- | --- | ---------------------------------- |
| MobileNetV3 Large | ORT static QDQ       | 26.48 [25.54, 27.46]      | _−*13.81 [*−*14.77,*−_12.92]     | no  | 29.25 [28.25, 30.25]               |
|                   | TRT explicit INT8    | 73.07 [72.10, 74.05]      | _−*55.35 [*−*56.46,*−_54.20]     | no  | 76.17 [75.20, 77.09]               |
|                   | ET XNNPACK PT2E      | 10.19 [9.50, 10.90]       | _−*2.57 [*−*3.12,*−_2.02]        | no  | 9.33 [8.70, 10.00]                 |
|                   | LiteRT PT2E static   | 10.68 [9.99, 11.40]       | _−*2.76 [*−*3.34,*−_2.16]        | no  | 9.63 [8.95, 10.29]                 |
| EfficientNet B0   | ORT static QDQ       | 72.93 [72.00, 73.95]      | _−*59.69 [*−*60.85,*−_58.65]     | no  | 67.90 [66.86, 68.89]               |
|                   | TRT explicit INT8    | 98.13 [97.84, 98.43]      | _−*84.25 [*−*85.04,*−_83.44]     | no  | 93.54 [93.01, 94.08]               |
|                   | ET XNNPACK PT2E      | 16.97 [16.14, 17.85]      | _−*9.33 [*−*10.12,*−_8.54]       | no  | 12.55 [11.84, 13.38]               |
|                   | LiteRT PT2E static   | 17.44 [16.67, 18.30]      | _−*9.60 [*−*10.42,*−_8.85]       | no  | 12.29 [11.55, 13.06]               |
| ResNet 50         | ORT static QDQ       | **4.07 [3.65, 4.53]**     | _−*0.15 [*−_0.51, +0.22]         | yes | 3.44 [3.06, 3.88]                  |
|                   | TRT explicit INT8    | 8.11 [7.50, 8.73]         | _−*1.86 [*−*2.41,*−_1.34]        | no  | 6.57 [6.01, 7.13]                  |
|                   | ET XNNPACK PT2E      | **2.48 [2.16, 2.84]**     | _−*0.48 [*−*0.76,*−_0.19]        | yes | 1.73 [1.48, 2.04]                  |
|                   | LiteRT PT2E static   | **2.42 [2.10, 2.78]**     | _−*0.42 [*−*0.71,*−_0.14]        | yes | 1.60 [1.32, 1.90]                  |
| DeiT tiny         | ORT static QDQ       | 9.73 [9.07, 10.38]        | _−*0.80 [*−*1.31,*−_0.32]        | no  | 11.18 [10.49, 11.88]               |
|                   | LiteRT PT2E static   | **3.65 [3.28, 4.07]**     | _−*0.06 [*−_0.38, +0.25]         | yes | 4.16 [3.74, 4.63]                  |
| DistilBERT SST-2  | ORT dynamic          | 1.75 [1.19, 2.37]         | _−*0.93 [*−*1.50,*−_0.36]        | no  | n/a                                |
|                   | ET XNNPACK dynamic   | 0.26 [0.05, 0.52]         | +0.05 [_−_0.15, +0.31]           | yes | n/a                                |
|                   | LiteRT Quantizer wi8 | 0.67 [0.31, 1.03]         | +0.05 [_−_0.31, +0.41]           | yes | n/a                                |
|                   | LiteRT PT2E static   | 2.12 [1.50, 2.79]         | _−*0.26 [*−_0.93, +0.36]         | yes | 1.91 [1.34, 2.53]                  |
|                   | ORT static QDQ       | 47.16 [44.99, 49.43]      | _−*38.49 [*−*41.02,*−_35.96]     | no  | 26.63 [24.66, 28.64]               |

Where accuracy is kept, both parts hold. On ResNet 50 the margin AUROC is 0.90 to 0.97 for every primary recipe (every 95% CI inside [0.89, 0.98]) and 0.92 to 0.96 on DeiT ([0.91, 0.96]); on DeiT 84% [80, 88] of the LiteRT flips fall in the lowest margin decile (Figure 1b). Flip sets are shared: ExecuTorch and LiteRT, which both lower PT2E graphs to XNNPACK style kernels, share ResNet 50 flips 31.8 [28.2, 36.0] times more often than independence predicts, and every ResNet 50 pair has a lift of at least 6.8 [6.0, 7.6]. On text the margin AUROC of the three dynamic recipes is 0.98 [0.96, 0.99] or higher. We read this as: the margin predicts which inputs a well behaved INT8 recipe flips, and does not describe a broken one.

**Exploratory: no single op type carries most flips.** For ONNX Runtime QDQ we kept one op type at a time in float, leaving every other scale unchanged, on up to 600 flipped evaluation inputs and as many unflipped ones per model. The sanity check passes on all four vision models: keeping every quantized op in float repairs 95.7% (DeiT), 96.9% (ResNet 50), 99.0% (MobileNetV3) and 99.5% (EfficientNet) of flips and adds at most 0.5% new ones. No single op type repairs more than 61% on any model. As a null we use the share of flips that the calibration redraw alone repairs. On DeiT the best type (Add, 55%) is close to that null (46%), so its flips are spread over the graph. On the CNNs one type does beat the null: the residual Add on ResNet 50 (61% against 41%), the Mul nodes of hard swish and squeeze and excitation on MobileNetV3 (61% against 31%), and Conv on EfficientNet (49% against 10%); Conv alone repairs about half of the flips on every CNN (50%, 49%, 49%). Flips are therefore partly localized on CNNs but never to one op type. Two caveats: keeping one type in float against scales calibrated for the quantized graph also creates new flips (about half of the unflipped inputs for EfficientNet Sigmoid), and the MobileNetV3 and EfficientNet INT8 recipes are not accuracy equivalent.

## 4.3. A probe set from the source model alone

C3 holds. The probe set is the 200 inputs of the probe pool with the smallest source margin, chosen from PyTorch outputs before any conversion. Across the 75 non control vision stacks its flip rate ranks stacks like the full evaluation set (Spearman 0.988; text 0.999), and the rule “flag if any probe flips” catches all 40 vision and 6 text stacks with an evaluation flip rate of at least 0.5% (recall 95% CI [0.91, 1.00] and [0.54, 1.00], exact over stacks; Figure 3). It raises no false alarm on the 27 vision and 8 text FP32 conversions that flip nothing, because a stack that flips no decision on 7,854 images also flips none on 200 others. Two hundred random probes do worse: recall 0.95 [0.83, 0.99] on vision and 0.67 [0.22, 0.96] on text, Spearman 0.958 and 0.838; with 40 and 6 positive stacks the recall intervals overlap, so the ranking is the clearer difference. The low margin

_Figure 2._ Converters share flipped inputs when INT8 keeps accuracy and stop sharing them when it breaks it. Each cell is the lift of two primary INT8 recipes’ flip sets on the 7,854 evaluation images (inputs flipped by both over the count expected if flips were independent); in parentheses, the overlap coefficient (shared flips over the smaller flip set, exploratory). Bold: 95% bootstrap lower bound of the lift at least 3, the preregistered threshold. n/a: recipe does not build or load (B4, B5). ORT ONNX Runtime, TRT TensorRT, ET ExecuTorch.

_Figure 3._ Two hundred low margin probes rank and flag stacks like 7,854 evaluation images. Points: the 75 non control vision stacks; zero has its own shaded row and column. Bars: 95% intervals (bootstrap over images; exact for 200 probes), drawn to the shaded band when they include zero. Every stack right of the dashed 0.5% line flips at least one probe; no FP32 conversion does.

_Table 3._ Five converter defects met while running documented recipes; two pass export and fail only at load. Minimal repros are in the companion code; none changes a reported rate, they remove rows.

|     | Converter                          | Defect                                                                                                  | Surfaces                       |
| --- | ---------------------------------- | ------------------------------------------------------------------------------------------------------- | ------------------------------ |
| B1  | ExecuTorch 1.2.0, XNNPACKQuantizer | integer scalars lifted to float tensors, index op fails; fixed on main; patched at run time             | loud, calibration              |
| B2  | litert_torch main, dynamic PT2E    | int8 embedding with nonzero zero point; runtime rejects it; no LiteRT dynamic row for DistilBERT        | silent at export, loud at load |
| B3  | coremltools 9.0                    | new_ones, where not converted; no Core ML DistilBERT; DeiT only via TorchScript                         | loud, conversion               |
| B4  | ExecuTorch 1.2.0, XNNPACK INT8     | ViT patch embedding lowers, XNNPACK refuses a transpose; no ExecuTorch INT8 row for DeiT                | silent at export, loud at load |
| B5  | TensorRT 10.16 ONNX parser         | per tensor DequantizeLinear on a 0-d scale rejected (axis check); no TensorRT INT8 for DeiT, DistilBERT | loud, parse                    |

probes are effective because they concentrate flips: LiteRT INT8 flips 51 of the 200 ResNet 50 probes against 10 of 200 random ones.

## 4.4. Converter defects met along the way

Running only documented recipes we met five defects (Table 3), each logged with a minimal repro. Two are silent at export and loud at load: ExecuTorch lowers a quantized ViT patch embedding that XNNPACK then refuses (B4), and the LiteRT dynamic recipe emits an embedding table with a nonzero zero point that the runtime rejects (B2). A deployment hazard that is not a bug: LiteRT static INT8 returns an int8 output tensor, and a caller that reads it as float without its scale and zero point receives raw codes. None of the defects changes a reported rate; each removes rows.

Table 3. Five converter defects met while running documented recipes; two pass export and fail only at load. Minimal repros are in the companion code; none changes a reported rate, they remove rows.

| Converter                             | Defect                                                                                                  | Surfaces                       |
| ------------------------------------- | ------------------------------------------------------------------------------------------------------- | ------------------------------ |
| B1 ExecuTorch 1.2.0, XNNPACKQuantizer | integer scalars lifted to float tensors, index op fails; fixed on main; patched at run time             | loud, calibration              |
| B2 litert_torch main, dynamic PT2E    | int8 embedding with nonzero zero point; runtime rejects it; no LiteRT dynamic row for DistilBERT        | silent at export, loud at load |
| B3 coremltools 9.0                    | new_ones, where not converted; no Core ML DistilBERT; DeiT only via TorchScript                         | loud, conversion               |
| B4 ExecuTorch 1.2.0, XNNPACK INT8     | ViT patch embedding lowers, XNNPACK refuses a transpose; no ExecuTorch INT8 row for DeiT                | silent at export, loud at load |
| B5 TensorRT 10.16 ONNX parser         | per tensor DequantizeLinear on a 0-d scale rejected (axis check); no TensorRT INT8 for DeiT, DistilBERT | loud, parse                    |

## 5. Related work

The closest work holds one INT8 artifact fixed and varies the hardware. Shin (2026) runs one ONNX QDQ model with fixed scales on seven hardware classes and finds FP32 top 1 identical everywhere and INT8 decisions identical only when two targets share an integer kernel, with accuracy preserved. We hold the hardware class fixed and vary the converter and its own documented recipe, which is the choice a deployment team makes, compare against the PyTorch source rather than between targets, add a vision transformer and a text model with intervals and a calibration redraw floor, and test a probe set. Chen (2026a) swap only the INT8 GEMM kernel inside an LLM serving engine, find that flips concentrate at small logit margins, and propose kernel conformance tests; Chen (2026b) add power of two scales and tolerance based conformance. Our C2 result tests their margin mechanism for whole model converters and finds it holds only where accuracy is kept.

Software engineering work treats converter disagreement as a fault. Louloudakis et al. (2023) localize and repair label differences between source and converted image models; Jajal et al. (2024) survey ONNX converter failures and find a third are semantically incorrect models; Openja et al. (2022) report that ONNX and Core ML conversions keep accuracy; Chen et al. (2021) build a taxonomy of mobile deployment faults; DiffChaser (Xie et al., 2019) searches for synthetic inputs on which converted or quantized models disagree; Li (2025) verify cross backend consistency at tensor and task level. We measure, on natural held out inputs and with intervals, the disagreement that remains when every converter works as documented, and how well a cheap probe set detects it.

# 6. Limitations

1. **CPU proxy for phone kernels.** ExecuTorch and LiteRT ran their x86 kernels; ARM kernels may round differently. Direction unknown; a phone run would remove it.

2. **Core ML not executed.** Core ML is conversion only; its flip rate is unmeasured.

3. **One recipe per converter is ours to choose.** We used each converter’s documented default; tuned recipes (per layer exclusion, more calibration data) would likely flip fewer inputs.

4. **Calibration noise is as large as the effect.** With two draws we can bound but not average it; flip rates of single builds may be biased in either direction by up to the K4 rate.

5. **Data.** Twenty ImageNet classes and a binary sentiment task; per class difficulty differs on the full 1000 classes, likely raising flip rates there.

6. **Missing rows.** Defects B4 and B5 remove three primary recipes on DeiT and TensorRT INT8 on DistilBERT; ExecuTorch portable kernels did not run on ResNet 50.

We do not claim that any converter is wrong or that its INT8 models are inaccurate; we claim that accuracy does not certify a conversion and that a 200 input probe set chosen from the source model does.

# Impact Statement

On device models make decisions for individual users, and a conversion that keeps accuracy can still flip those decisions for a few percent of them without anyone noticing. The probe set we propose is cheap enough to run in a release pipeline and makes such flips visible before they ship. We see no negative use specific to this work.

# AI Disclosure Statement

An AI assistant was used to write and debug experiment code, to draft and edit the text, and to search for related work. Every number in the paper is generated by scripts from saved outputs; every reference was opened at its source and checked by the author.

# References

- Chen, T.-R. The integer alibi: Localizing cross-kernel divergence in INT8-quantized LLM inference. _arXiv preprint arXiv:2608.13756_ , 2026a.

- Chen, T.-R. Deterministic LLM inference across GPU kernels: Power-of-two INT8 quantization scales and the limits of tolerance-based conformance. _arXiv preprint arXiv:2609.00363_ , 2026b.

- Chen, Z., Yao, H., Lou, Y., Cao, Y., Liu, Y., Wang, H., and Liu, X. An empirical study on deployment faults of deep learning based mobile applications. In _ICSE_ , pp. 674–685, 2021. doi: 10.1109/ICSE43902.2021.00068.

- Jajal, P., Jiang, W., Tewari, A., Kocinare, E., Woo, J., Sarraf, A., Lu, Y.-H., Thiruvathukal, G. K., and Davis, J. C. Interoperability in deep learning: A user survey and failure analysis of ONNX model converters. In _ISSTA_ , pp. 1466–1478, 2024. doi: 10.1145/3650212.3680374.

- Li, Z. Toward reproducible cross-backend compatibility for deep learning: A configuration-first framework with three-tier verification. _arXiv preprint arXiv:2509.06977_ , 2025.

- Louloudakis, N., Gibson, P., Cano, J., and Rajan, A. Fault localization for buggy deep learning framework conversions in image recognition. In _ASE_ , pp. 1795–1799, 2023. doi: 10.1109/ASE56229.2023.00147.

- Openja, M., Nikanjam, A., Haj Yahmed, A., Khomh, F., and Jiang, Z. M. An empirical study of challenges in converting deep learning models. In _ICSME_ , pp. 13–23, 2022. doi: 10.1109/ICSME55016.2022.00010.

- Shin, Y. Is INT8 portable? A cross-platform measurement study of quantized inference on embedded and automotive accelerators. _arXiv preprint arXiv:2609.16085_ , 2026.

- Xie, X., Ma, L., Wang, H., Li, Y., Liu, Y., and Li, X. DiffChaser: Detecting disagreements for deep neural networks. In _IJCAI_ , pp. 5772–5778, 2019. doi: 10.24963/ijcai.2019/800.
