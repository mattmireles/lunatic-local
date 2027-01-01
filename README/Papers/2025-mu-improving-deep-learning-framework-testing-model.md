# Improving Deep Learning Framework Testing with Model-Level Metamorphic Testing

> **Paper metadata**
>
> - **Authors:** Yanzhou Mu, Juan Zhai, Chunrong Fang, Xiang Chen, Zhixiang Cao, Peiran Yang, Kexin Zhao, An Guo, Zhenyu Chen
> - **Published:** 2025-07-06
> - **Venue:** arXiv (no publication venue in its registry records)
> - **Identifier:** `arXiv:2507.04354v1`
> - **Source URL:** https://arxiv.org/abs/2507.04354v1
> - **Edition:** arxiv:2507.04354v1
> - **Ingest source:** `README/Papers/pdfs/2025-mu-improving-deep-learning-framework-testing-model.pdf`
> - **PDF SHA-256:** `7d6698cb6de8b42e906e9371ced907920939026ac46ee6482eecb7332290919a`
> - **HTML SHA-256:** `fe4ac2ba7ea7a5a9c47602d9696e4e596f1bb3bf8b527cb270c8e285c17a2094`
> - **Evidence Digest:** `7dcc7e922fc097339a57a13829df97235730247a17f607e9bd9c514347616cbc`
> - **Ingested:** 2027-01-01
> - **Transcription method:** arxiv-html-to-md.py (exact-version HTML5 AST, gated by check-cleanup.py --mode pdf-html --html-source)

## Related repository material

- **Papers:** [A Tale of Two DL Cities: When Library Tests Meet Compiler](./2025-shen-tale-two-dl-cities-when-library.md) — cited in references (arXiv:2407.16626)
- **Papers:** [DocTer: Documentation Guided Fuzzing for Testing Deep Learning API Functions](./2021-xie-docter-documentation-guided-fuzzing-testing-deep.md) — cited in references (arXiv:2109.01002)

- **Plan & brief:** [Plan 002 — Verification pipeline](../Plans/002-verification-pipeline-and-ergonomics-plan.md) · [Research brief](../Guides/.briefs/inference-verification-methodology-find-papers-brief.md) — this search collected the paper for its kernel, scheduler or measurement verification method.

---

DOI: 10.1145/3728972Journal: PACMSEVolume: 2ISSTAISSTA0957CCS: Software and its engineering Software testing and debugging

## Abstract.

Deep learning (DL) frameworks are essential to DL-based software systems, and framework bugs may lead to substantial disasters, thus requiring effective testing. Researchers adopt DL models or single interfaces as test inputs and analyze their execution results to detect bugs. However, floating-point errors, inherent randomness, and the complexity of test inputs make it challenging to analyze execution results effectively, leading to existing methods suffering from a lack of suitable test oracles. Some researchers utilize metamorphic testing to tackle this challenge. They design Metamorphic Relations (MRs) based on input data and parameter settings of a single framework interface to generate equivalent test inputs, ensuring consistent execution results between original and generated test inputs. Despite their promising effectiveness, they still face certain limitations. (1) Existing MRs overlook structural complexity, limiting test input diversity. (2) Existing MRs focus on limited interfaces, which limits generalization and necessitates additional adaptations. (3) Their detected bugs are related to the result consistency of single interfaces and far from those exposed in multi-interface combinations and runtime metrics (e.g., resource usage). To address these limitations, we propose ModelMeta, a model-level metamorphic testing method for DL frameworks with four MRs focused on the structure characteristics of DL models. ModelMeta augments seed models with diverse interface combinations to generate test inputs with consistent outputs, guided by the QR-DQN strategy. It then detects bugs through fine-grained analysis of training loss/gradients, memory/GPU usage, and execution time. We evaluate the effectiveness of ModelMeta on three popular DL frameworks (i.e., MindSpore, PyTorch, and ONNX) with 17 DL models from ten real-world tasks ranging from image classification to object detection. Results demonstrate that ModelMeta outperforms state-of-the-art baselines from the perspective of test coverage and diversity of generated test inputs. Regarding bug detection, ModelMeta has identified 31 new bugs, of which 27 have been confirmed, and 11 have been fixed. Among them, seven bugs existing methods cannot detect, i.e., five wrong resource usage bugs and two low-efficiency bugs. These results demonstrate the practicality of our method.

###### Keywords:

Deep Learning, Metamorphic Testing, Bug Detection

(Footnote †: cc-license: by-nc)

## 1. Introduction

Modern software systems powered by deep learning (DL) models have been widely applied in various industry domains, such as autonomous driving (Chen et al., 2015), machine translation (Gao et al., 2019), medical diagnosis (Obermeyer and Emanuel, 2016), and software engineering (Chen et al., 2021; Chen et al., 2019). To enable efficient development, execution, and deployment of these systems, DL frameworks provide standard interfaces, optimize resource scheduling, and support compatibility migration for DL models. Therefore, the quality assurance of DL frameworks has attracted significant attention, as their bugs are often subtle but may cause harmful effects on DL models, even leading to serious real-world accidents (teslanews, 2023). Until now, researchers have proposed different DL framework testing methods (Pham et al., 2019; Guo et al., 2020; Wang et al., 2020; Li et al., 2023; Deng et al., 2022; Xiao et al., 2022; Chen et al., 2024; Wei et al., 2022; Zhang et al., 2021b; Liu et al., 2023; Shen et al., 2024).

Researchers often use DL models (Pham et al., 2019; Guo et al., 2020; Wang et al., 2020; Li et al., 2023) or single framework interfaces (Deng et al., 2022; Xie et al., 2021; Xie et al., 2024; Wei et al., 2022; Zhang et al., 2021b) as inputs to test DL frameworks. However, floating-point errors (Zhou et al., 2024), inherent randomness, and test input complexity (e.g., large-scale weights) complicate the analysis of execution behaviors for bug detection, resulting in a lack of reliable test oracles. To alleviate this challenge, researchers (Wang et al., 2022; Ding et al., 2017; Chen et al., 2024) resort to metamorphic testing (Chen et al., 1998). Specifically, these studies design Metamorphic Relations (MRs) based on the characteristics of single interfaces, including the input data or parameter settings, to generate new test inputs. The newly generated input should remain consistent with the original one, and any violation is deemed to expose bugs. Based on MRs, these methods achieve test oracles and conduct certain bug detection. However, they still have the following limitations.

**Limitation 1: Shallow Metamorphic Relations.** They propose interface-level MRs based on input data (e.g., shape and dimension) and parameter settings (e.g., value type) but overlook the structure complexity of interface combinations, which often triggers bugs. For instance, a TensorFlow bug involving a model with “Conv3D” and “SVD” interfaces (BugCase, 2022) causes gradient calculations to return “NaN” in TensorFlow 2.5 and “Segmentation Fault” in TensorFlow 2.8. These errors stem from data interaction between multiple interfaces, though each interface can execute correctly and separately.

**Limitation 2: Limited Generalization Ability.** Since existing MRs typically rely on parameters or input characteristics specific to certain interfaces, they only cover a limited subset of framework interfaces. Testing new interfaces often demands substantial manual effort to design new MRs, including analysis of parameter ranges and other properties. This constraint limits the generalization of MRs to new interfaces and reduces their practical applicability.

**Limitation 3: Restricted Detected Bug Types.** Existing methods have limited scope and can detect only a narrow range of bugs. They struggle to identify bugs that arise within groups of multiple interfaces since they primarily focus on detecting output inconsistencies and implementation error bugs at the single interface level, overlooking bugs related to abnormal runtime metrics (e.g., resource usage, and execution efficiency), which are also commonly encountered in real applications.

To overcome the above limitations, we propose ModelMeta, a novel model-level metamorphic testing method for DL frameworks. It designs four MRs based on the structural characteristics of DL models to generate new equivalent DL models. These MRs are implemented as specific interface groups (e.g., complete square calculation as shown in the motivating example in Section 3.2) to ensure output consistency after inserting various external structures into the original model. This makes the model structure more complex, while the new model should produce the same output as the original one. ModelMeta can detect bugs by analyzing the generated models’ outputs. Specifically, our designed MRs have the following advantages. First, these MRs are related to the structure characteristics, which can improve the diversity of various groups of different interfaces (addressing **Limitation 1**). Second, common external structures of various interfaces or a single interface can be inserted to generate new models without designing new MRs or adaptations, as our MRs can ensure equivalence between the original and generated models regardless of the inserted structures (addressing **Limitation 2**). Finally, by introducing diverse interface groups based on these MRs, ModelMeta effectively detects bugs exposed in multiple interfaces. Moreover, it monitors and analyzes various runtime metrics, including resource usage, execution time, and training loss/gradients, enhancing its ability to detect new bugs (addressing **Limitation 3**). We further utilize guidance strategies to effectively generate more diverse and valuable test inputs (especially those that can trigger bugs), i.e., ModelMeta adopts the QR-DQN strategy (Dabney et al., 2018), combined with the $\epsilon$-greedy strategy (Mnih et al., 2015) and Thompson Sampling strategy (Thompson, 1933) to select MRs and seed models, respectively. Besides, ModelMeta also migrates interface MRs on the models after applying structure MRs to improve the diversity of generated test inputs. Finally, ModelMeta analyzes the memory/GPU resource misuse, inconsistent output of loss/gradient, crashes, and execution time of the generated test inputs to detect more diverse bugs.

To evaluate ModelMeta, we conduct large-scale experiments on three popular DL frameworks: PyTorch (PyTorch, 2019), MindSpore (MindSpore, 2020), and ONNX (ONNX, 2019). We collect 17 popular DL models from ten industry tasks, ranging from image classification to semantic segmentation. These models include various interface combinations for different functionalities (e.g., residual structures (He et al., 2016) for image feature extraction). ModelMeta detects 31 bugs; 27 have been confirmed, and 11 bugs have been fixed. Among the 31 detected bugs, ModelMeta detects two new kinds of bugs that existing methods cannot detect, including five unreasonable resource usage bugs and two low-efficiency bugs. This demonstrates the effectiveness of ModelMeta .

In summary, the main contributions of our work are summarized as follows:

- •

**Innovative Approach.** We propose ModelMeta, the first model-level metamorphic testing method for DL frameworks. Based on our newly designed MRs, it can improve test input diversity by covering new interfaces and their groups without restrictions like interface type. Besides, it introduces the QR-DQN (Dabney et al., 2018) combined with the $\epsilon$-greedy (Mnih et al., 2015) and Thompson Sampling strategy (Thompson, 1933) to guide the test input generation, which can effectively explore the test input space and trigger bugs.

- •

**Comprehensive Evaluation.** Experimental results show promising performance of ModelMeta in generating diverse test inputs and also excels in bug detection. It has detected 31 new bugs, with 27 confirmed and 11 fixed. Besides, ModelMeta can detect two new kinds of bugs, such as memory leaks and low-efficiency bugs.

- •

**Promising Practicality.** The executable version of ModelMeta and all experimental results are available on our website (sharelink, 2024). Researchers can run it on target DL frameworks to detect bugs, with easy modifications guided by our instructions. Furthermore, we apply ModelMeta to the daily tasks of our industry partners and receive high recognition from them.

## 2. Background

### 2.1. Metamorphic Testing

Chen et al. (Chen et al., 1998) propose metamorphic testing (MT) to address the challenge of the lack of test oracles (Barr et al., 2014), where constructing the expected output to verify the program’s execution is complex. It generates new test inputs based on those passed test inputs that do not trigger bugs and further detects whether there are violations among the execution results between the new test inputs and the original ones based on the preset MRs, regardless of checking the correctness of each test input. MRs reflect the constraint relationships between the original and generated test inputs. If the results of the generated test inputs violate the MR, one bug is reported. For instance, the MR can be defined as $f(x)=-f(-x)$, where $x$ is the original test input, $-x$ is the generated new test input, and $f$ is the program to be tested. The constraint of the MR is the execution result of $x$, which must equal the opposite execution result of $-x$ in program $f$.

### 2.2. Reinforcement Learning

Reinforcement Learning (RL) (Jay et al., 2019) is one type of machine learning algorithm where an agent learns to optimize its decision-making by interacting with the environment. A key feature of RL is its feedback loop, where the agent continuously updates its policy based on received rewards and observed state transitions, aiming to maximize cumulative future rewards. Such a process is formalized by the Markov Decision Process (MDP) (Świechowski et al., 2023), which models the agent-environment interaction. MDP consists of four key components: **(1) State**, representing the environment’s condition at a given time; **(2) Action,** defining the possible behaviors an agent can take in a given state to affect the environment and obtain rewards; **(3) Reward,** which provides feedback on the evaluation of an agent’s action; and **(4) Policy,** the strategy guiding the agent’s actions to maximize cumulative rewards over time. RL has proven effective in complex decision-making tasks and is widely applied in areas such as financial forecasting (Moody and Saffell, 2001), game strategy optimization (Silver et al., 2016), and network traffic management (Mnih et al., 2016).

As one popular RL method, the QR-DQN strategy integrates quantile regression (Dabney et al., 2018) with the DQN algorithm (Mnih et al., 2013) to dynamically evaluate global rewards by learning value distributions. It remains effective with sparse or imperfect rewards, minimizing sensitivity to reward design. It accurately approximates values with limited early data, adapting and guiding action and state selections in complex, uncertain environments while dynamically adjusting the discount factor to address information scarcity during early exploration.

## 3. Approach

### 3.1. Overview

Our proposed method, ModelMeta, comprises two main components, as shown in Fig. 1: (1) _Model Generation_ and (2) _Bug Detection_. During _Model Generation_, ModelMeta employs the QR-DQN algorithm (Dabney et al., 2018) combined with the $\epsilon$-greedy strategy (Mnih et al., 2015) to select structure MR (SMR) and generate a new model $MRModel^{\prime}$. To further enhance the diversity of internal layers, ModelMeta adopts random selection for the interface MR (IMR) and applies it on $MRModel^{\prime}$ to generate $MRModel$. If it crashes, ModelMeta uses the Thompson Sampling strategy (Thompson, 1933) to select one new seed from the previously generated model pool for the next iteration. The process finishes when the execution rounds reach the specified number and enter bug detection. During _Bug Detection_, ModelMeta analyzes all valid generated models to detect resource, efficiency, accuracy, and crash bugs by monitoring memory/GPU resource usage, execution time, model outputs, training loss, gradients, and execution logs. In the rest of Section 3, we first introduce the details of the adopted MRs (Section 3.2), then present the model generation process of ModelMeta (Section 3.3, Lines $1$-$22$ in Algorithm 1), and finally introduce the bug detection process, including the test oracles (Section 3.4, Lines $23$-$27$ in Algorithm 1).

Figure 1. Workflow of ModelMeta

**Algorithm 1** The ModelMeta Algorithm

**Input : $M$: the original DL model; $InsertPool$: the insert layer pool; $\epsilon$, $\epsilon\_end$, $\epsilon\_decay$: the parameters that control the randomness degree during execution; $N$: the number of execution rounds;**

**Output :** $BugList$: List of all detected bugs;

**1** $n\leftarrow 0$, d $\leftarrow M$, $BugList\leftarrow\emptyset$ $ReplayPool$ $\leftarrow\emptyset$, Init($QuantumQ$, $TargetQ$); // $QuantumQ$ is the quantum deep Q-network used for MRs selection, while $TargetQ$ is another quantum deep Q-network used for updating $QuantumQ$’s weights.

**2** **foreach** _n in $Range(1,N)$_ **do**

**3** $p$ $\leftarrow$ $UniformSampling(0,1)$;

**4** **if** _$p$ $\leq\epsilon$_ **then**

**5** $MR_{Structure}$ $\leftarrow RandomSelect(MRPool_{structure})$;

**6** **else**

**7** $MR_{Structure}$ $\leftarrow MRPool_{Structure}[\arg\max(QuantumQ.calculate(d,*))]$;

**8** $InsertLayer$ $\leftarrow$ $RandomSelect(InsertPool)$;

**9** $MR_{Interface}$ $\leftarrow RandomSelect(MRPool_{Interface})$;

**10** $d^{\prime}$ $\leftarrow$ $MR_{Interface}.transform(MR_{Structure}.transform(d,InsertLayer))$;

**11** **if** _Judge($d^{\prime}$) == -1_ **then**

**12** r $\leftarrow$ -1, Done $\leftarrow$ True;

**13** $d^{\prime}$ $\leftarrow ThompsonSampling(ReplayPool)$;

**14** **else**

**15** r $\leftarrow$ $CalDiversity(d^{\prime})$, Done $\leftarrow$ False;

**16** $ReplayPool$.add(($d^{\prime}$, r));

**17** $QuantumQvalue$ $\leftarrow$ $QuantumQ.calculate(d,MR_{Structure})$;

**18** $TargetQvalue$ $\leftarrow$ $r$+ $\gamma$ * $\max(TargetQ.calculate(d^{\prime},*))$ * (1-Done);

**19** $Update(QuantumQ,TargetQvalue,QuantumQvalue)$;

**20** $TargetQ$ $\leftarrow$ $QuantumQ.copy()$;

**21** $\epsilon$ $\leftarrow$ $\max(\epsilon_{end},\epsilon_{decay}*\epsilon)$;

**22** d $\leftarrow$ d’.copy();

**23** $LeftModels$ $\leftarrow ReplayPool.getmodels()$;

**24** **foreach** _$d$ in $LeftModels$_ **do**

**25** $NewBug\leftarrow DetectBug$($d$);

**26** $BugList$.add($NewBug$);

**27** return $BugList$

### 3.2. Design of Metamorphic Relations

As shown in Algorithm 1 (Line $10$), ModelMeta first applies the selected SMR and then applies the selected IMR to generate new models. Next, we introduce the two kinds of MRs, respectively.

**Structure MRs.** To promote the structural diversity of the test inputs and detect more diverse bugs related to different interface combinations, we design four SMRs to insert external structures consisting of single interfaces or groups of interfaces into the seed model. Based on the SMRs, the generated model with inserted structures must produce the same output as the original seed model. We present four examples to show how to generate new models based on the SMRs in Fig. 2. We record the output of the node $n_{x}$ in Fig. 2 as $O_{n_{x}}$.

**SMR1: Complete Square Transformation.** Fig. 2(a) shows how ModelMeta implements the cascade structure of the complete square equation (yellow and green nodes) to ensure output consistency between the new model and the original one after adding external structures (red nodes). The motivation for this MR comes from the following properties: (1) Given two constants $a$ and $b$, the result of $(a+b)^{2}$ is always bigger than zero. (2) Some specific activation layers (e.g., the “ReLU” activation) output zero when the input is non-positive values. Therefore, we combine these two properties and design SMR1. As shown in Fig. 2(a), ModelMeta performs a complete square on $O_{n_{2}}$ and $O_{n_{4}}$ except for the original connection and multiplies the result by -1 as shown in Fig. 2(a). Please note that if the shape and dimension of $O_{n_{2}}$ and $O_{n_{4}}$ are different, ModelMeta pads the small one with “zero” value to align them. Since a squared value is always non-negative (i.e., $(O_{n_{2}}+O_{n_{4}})^{2}\geq 0$), multiplying by -1 guarantees a non-positive result. ModelMeta then inputs the result into an activation layer $n_{11}$ and the outputs are all zero. Meanwhile, ModelMeta inserts external structure $n_{13}$ (e.g., one single DL operator or cascade structure) into the seed model. Then, ModelMeta multiplies the output of inserted layers with zero output (i.e., $O_{n_{11}}$) and adds it to the original layer $n_{5}$ of the seed model. The output of the transformed model should be consistent with the original one.

**SMR2: Absolute Inequality Transformation.** Fig. 2(b) shows how ModelMeta implements SMR2 related to the absolute inequality (yellow nodes) to ensure output consistency between the new model and the original one after adding external structures (red nodes). The motivation for this MR comes from the following property. Given two constants $a$ and $b$, the inequality $|a|+|b|\geq|a+b|$ always holds true. Therefore, the opposite result of $|a|+|b|-|a+b|$ is always less than zero. Like SMR1, we combine such inequality with the activation layers that convert non-positive input to 0 and design SMR2. As shown in Fig. 2(b), ModelMeta first adds the absolute calculation after $n_{1}$ and $n_{2}$ and then adds their result, i.e., adds $O_{n_{5}}$ and $O_{n_{6}}$ to layer $n_{7}$. Besides, ModelMeta calculates the sum of $O_{n_{1}}$ and $O_{n_{2}}$ (i.e., $O_{n_{8}}$). Then ModelMeta subs $O_{n_{9}}$ with $O_{n_{7}}$ and inputs the result to the activation layer $n_{11}$. Based on the absolute inequality, i.e., $|O_{n_{1}}|+|O_{n_{2}}|\geq|O_{n_{1}}+O_{n_{2}}|$, $O_{n_{10}}$ is always less than or equal to zero. Therefore, $O_{n_{11}}$ is zero. Finally, ModelMeta multiplies $O_{n_{11}}$ with $O_{n_{12}}$ to eliminate the effects on the original model calculation. The output of the transformed model should be consistent with that before the transformation.

(a) SMR1

(b) SMR2

(c) SMR3

(d) SMR4

Figure 2. Simplified View of Structure MRs

- The blue nodes represent the original layers of the seed model, the red nodes represent the externally inserted structures, the yellow nodes represent the structure MR, and the green nodes represent the tensors with constant values. Besides, the dashed lines represent the original connection between layers, while the connection is removed after transformation.

**SMR3: Triangle Inequality Transformation.** Fig. 2(c) shows how ModelMeta implements the cascade structure of the triangle inequality (yellow nodes) to ensure output consistency between the new model and the original one after adding external structures (red nodes). The motivation for the MRs comes from the following property. Given two constants $a$ and $b$, the inequality $||a|-|b||\leq|a+b|$ always holds true. Therefore, the result of $||a|-|b||-|a+b|$ is always smaller than zero. Like SMR1, we combine such inequality with the activation layers and design SMR3. The details of SMR3 are shown in Fig. 2(c). ModelMeta first subs the absolute output of $n_{1}$ and $n_{2}$, then achieves its absolute value, i.e., $O_{n_{9}}$. Besides, ModelMeta adds $O_{n_{1}}$ and $O_{n_{2}}$ and achieves its absolute value, i.e., $O_{n_{10}}$. Then, ModelMeta subs $O_{n_{9}}$ with $O_{n_{10}}$ and inputs the result (i.e., $O_{n_{11}}$) to the activation layer $n_{13}$. Based on the triangle inequality, i.e., $||O_{n_{1}}|-|O_{n_{2}}||\leq|O_{n_{1}}+O_{n_{2}}|$, $O_{n_{11}}$ is always less than or equal to zero and $O_{n_{13}}$ is zero. ModelMeta further multiplies $O_{n_{13}}$ with the output of the inserted structure $n_{12}$ to eliminate the effects on the original model calculation. The output of the transformed model should be consistent with that before the transformation.

**SMR4: Inverse Number Transformation.** Fig. 2(d) shows how ModelMeta implements SMR4 related to “additive inverse” (yellow and green nodes) to ensure output consistency between the new model and the original one after adding external structures (red nodes). The motivation for the MRs comes from the following property. Given a constant $a$, its opposite number is $-a$, and the result of $a+(-a)$ is also zero. Based on this, we design SMR4, and the details are shown in Fig. 2(d). Given one layer $n_{2}$ of the seed model, ModelMeta first multiplies $O_{n_{2}}$ with -1 and then adds the result (i.e., $O_{n_{6}}$) with $O_{n_{2}}$. Then, ModelMeta multiplies the result with the output of the inserted structures to keep the output consistent with the original model.

**Interface MRs.** In addition to SMRs, we migrate two kinds of IMRs focused on (1) input data and (2) parameter settings of single interfaces from existing work (Wang et al., 2022; Xiao et al., 2022), to enhance test input diversity after applying SMRs. Details of the IMRs are as follows.

**IMR1: Data Transformation.** These MRs involve equivalent value changes to input data of interfaces, including eight MRs from Chen et al. (Xiao et al., 2022) related to “Conv”, “Batchnorm”, “Tanh”, “ReLU”, etc. More specifically, these MRs add some minimum constants or transpose the original input, etc, to ensure consistency between the new and the original output.

**IMR2: Parameter Transformation.** Such kind of MRs focuses on changing the values of interface parameters to generate specific outputs, including ten MRs, where six are from Chen et.al (Xiao et al., 2022) and four MRs are from Wang et.al (Wang et al., 2022). For example, one IMR changes the value of parameters like “padding” of “Conv2d” to ensure the output consistency between the original interface and the changed interface under the same input.

Figure 3. Motivating Example of ModelMeta

**Motivating Example.** To illustrate how ModelMeta applies designed MRs to generate new models and detect bugs, we use a motivating example (bug, 2023) of an accuracy bug (shown in Fig. 3) detected by ModelMeta while existing methods cannot. The blue nodes represent the layers of the original model, the yellow and green nodes represent the layers to implement our MR, and the red nodes represent the inserted external structure (i.e., one “DownSample” (He et al., 2016) cascade structure). As shown in Fig. 3, SMR1 implements the equivalent transformation based on the complete square calculation. The output of the new model must remain consistent with that of the original one based on SMR1. Model layers $n_{6}$, $n_{7}$, $n_{8}$, and $n_{9}$ perform complete square calculation on the outputs of nodes $n_{2}$, $n_{3}$, and $n_{4}$. According to the mathematical properties of complete square calculation, the output value of node $n_{9}$ should be non-negative, and its negation result is always non-positive (the output of $n_{10}$). After the “ReLU” calculation ($n_{11}$), any non-positive number becomes 0 (the output of $n_{11}$). Then the output of $n_{11}$ multiplies with the output of the inserted external structure ($n_{13}$) and achieves 0. Since adding any number to 0 will not change the original value, the output of $n_{14}$ must equal the output of $n_{5}$. However, we find that the generated model violates the constraint of the MRs while the max absolute value of the output of $n_{12}$ is -1048576. The feedback from developers shows that the output accuracy of the “Mul” interface of MindSpore cannot correctly express the output value, which causes an accuracy error. ModelMeta can effectively induce diverse interface groups to trigger such bugs. However, existing metamorphic testing-based methods focus on testing different features of single interfaces and cannot detect such bugs exposed by different interfaces.

### 3.3. Model Generation

This section explains how to select MRs, external structures, and seed models to generate new models. ModelMeta selects SMRs and IMRs and applies them to the seed model, which is enhanced with external structures. If it crashes, it selects a new model from the previously generated models for the next iteration. The above process can be modeled through the MDP definition as introduced in Section 2.2.

**Definition 1. (State).** One state $s$ in the model generation process represents one DL model, and the whole test input space is the set of all generated models ${D=\{D_{1},D_{2},...,D_{n}\}}$.

**Definition 2 (Action).** Since one “state” is a DL model, an action $a$ is the transformation of the MRs, including the SMRs we designed and the IMRs from previous studies. The MRs insert new layers, change the parameter settings, and equivalently modify the value of input data of the existing model to generate new models, i.e., transform one “state” to a new “state”.

**Definition 3 (Policy).** A policy $\pi$ decides how to select the MRs. We adopt the QR-DQN strategy with the $\epsilon$-greedy strategy as the policy $\pi$. The QR-DQN strategy efficiently captures valuable “states”, i.e., those models that can trigger bugs across the entire test input space. Based on this, ModelMeta can adapt to the vast and unstable test input space of extensive DL models with complex structures, diverse interface groups, varying parameter settings, and large-scale weights. Besides, the $\epsilon$-greedy strategy introduces randomness to avoid local optima by dynamically adjusting epsilon, accelerating convergence, and enhancing the bug detection performance of ModelMeta. Besides, we take the random strategy for selecting IMRs.

**Definition 4 (Reward).** ModelMeta focuses on exploring, i.e., more diverse interface combinations, parameter settings, and data shapes, of the “states” and calculates the arithmetic average of three diversity metrics used in the previous studies (Li et al., 2023) as the “reward” function.

As defined above, ModelMeta selects one seed model, SMR, IMR, and external structures in each round, requiring multiple choices. These choices serve different purposes, e.g., selecting MRs enhances model diversity while selecting models identifies valuable historical models for further testing. Therefore, ModelMeta employs different strategies for each factor, rather than using one single strategy, which may limit the diversity of generated test inputs (e.g., one strategy that effectively selects historical models might repeatedly choose the same MRs). We comprehensively adopt three different strategies, i.e., combining the QR-DQN (Dabney et al., 2018) and $\epsilon$-greedy strategy (Mnih et al., 2015) for selecting SMRs and adopting the Thompson Sampling strategy (Thompson, 1933) for selecting seed models, respectively. Specifically, the seed model is input into the neural network of QR-DQN, which calculates the mean quantile for all SMRs. The SMR with the highest value is selected and applied to the seed model. The generated model is then evaluated by calculating its reward and updating its value. By further combining with the $\epsilon$-greedy strategy, ModelMeta can introduce randomness and avoid local optima (i.e., always selecting the MR with the maximum reward but ignoring exploring other buggy branches). Furthermore, the Thompson Sampling strategy can accurately prioritize unexplored valuable generated models by dynamically updating the reward distribution based on the posterior probability distributions (e.g., beta distribution (Kotz and van Dorp, 2004) in our study), further improving the stability and efficiency of ModelMeta.

The details of the whole model generation process are shown in Algorithm 1. ModelMeta first initializes the parameters (Line $1$), including (1) the seed model $d$, (2) the experience pool $ReplayPool$ that stores the history generation experience, i.e., the generated model and relevant reward in one iteration, (3) the quantum Q-network $QunantumQ$ and its copy $TargetQ$ which is used to guide the selection of MRs, and (4) the list $BugList$ stores all the detected bugs. Then it executes $N$ rounds (Line $2$) to generate models based on the MRs iteratively. ModelMeta utilizes the prediction of $QunantumQ$ combined with the $\epsilon$-greedy strategy to select the SMR $MR_{Structure}$: it generates a probability $p$ (Line $3$) from the symmetric distribution (average is 0, and the standard deviation is 1) and compares it with the preset threshold $\epsilon$ (Line $4$). If $p$ is smaller than $\epsilon$, ModelMeta randomly selects the SMR $MR_{Structure}$ (Line $5$). Otherwise, it selects the SMR $MR_{Structure}$ based on the prediction of $QuantumQ$ (Line $7$). Meanwhile, ModelMeta randomly selects one candidate layer $InsertLayer$ for $MR_{Structure}$ (Line $8$). and one IMR $MR_{Interface}$ to promote the diversity of generated new model (Line $9$). Then ModelMeta first applies $MR_{Structure}$ and insert $InsertLayer$ to $d$. Then $MR_{Interface}$ is applied on $d$ by randomly selecting one layer to generate $d^{\prime}$ (Line $10$).

If it crashes (Line $11$), ModelMeta assigns the reward with -1 to penalize the selection of $MR_{Structure}$ and $MR_{Interface}$ in the current iteration (Line $12$), then select a new seed model from the experience pool $ReplayPool$ using the Thompson Sampling strategy (Thompson, 1933) (Line $13$), which is effective for exploration in uncertain spaces. It assigns the _Beta_ distribution (Johnson et al., 1995) to conduct sampling for each non-crash generated model and then update its parameters. If the generated $d^{\prime}$ does not crash (Line $14$), ModelMeta calculates the average value of three diversity metrics (as introduced in Section 4.4) as the reward $r$ and records it as a non-terminating state, i.e., $Done$ is set to “False” (Line $15$). Besides, all the key parameters, including the reward $r$, generated model $d^{\prime}$, are recorded in the pool $ReplayPool$ (Line $16$). ModelMeta updates $QuantumQ$ by minimizing the difference between its prediction of $QuantumQvalue$ and the reward value $TargetQvalue$ predicted by $TargetQ$ about $d^{\prime}$ (Lines $17$-$19$). It also updates $TargetQ$ by copying the weight of $QuantumQ$ (Line $20$). Besides, ModelMeta dynamically reduces $\epsilon$ to converge the model generation (Line $21$). At the end of each iteration, ModelMeta adopts $d^{\prime}$ as the seed model for the next round (Line $22$).

### 3.4. Bug Detection

Detecting diverse kinds of bugs is critical to the effectiveness of the testing methods. However, existing methods (Wang et al., 2022; Ding et al., 2017; Chen et al., 2024) only analyze if the original and generated test inputs achieve consistent execution results, ignoring bugs that may appear in intermediate execution states, like resource usage and execution time, or in combinations of multiple interfaces. To overcome this limitation, ModelMeta detects bugs based on all the generated models by analyzing resource (i.e., memory and GPU) usage, execution time, model outputs, training loss, gradients, and crashes (Lines $23$-$26$). Finally, ModelMeta returns the detected bugs $BugList$ (Line $27$). Please note that the thresholds related to detecting bugs are different for different kinds of bugs and models with different scene tasks (e.g., image classification). Therefore, we run all the seed models, collect preliminary results, and analyze the typical cases to determine the specific values for thresholds. The specific values for different bugs on each model can be found on our website (sharelink, 2024). Test oracles for these bugs are as follows.

**Resource Bugs.** We monitor the memory usage of each model in $LeftModels$ across CPU and GPU modes. Particularly, we calculate the ratio of memory and GPU usage size of each model and detect whether the ratio is larger than others or fails to release resources after execution, which means the model uses unreasonable resources.

**Efficiency Bugs.** We record the execution time of each generated model in $LeftModels$ on CPU and GPU modes. Specifically, we calculate the time ratio each model spends on CPU and GPU and check if it exceeds that of other models, indicating abnormal computing behavior.

**Crash Bugs.** Models meet crash when applying MRs or calculating input data, excluding false positives caused by unreasonable executions.

**Accuracy Bugs.** We record the (1) forward outputs, (2) training loss, and (3) gradients of each generated model, and calculate the differences between them. Specifically, we adopt the Chebyshev distance (Deza and Deza, 2009) as the difference metric for model outputs. The definition is as follows.

$$
D^{M,N}_{f_{L_{i}}}(x)=Max(|M_{f_{L_{i}}}(x)-N_{f_{L_{i}}}(x)|) \tag{1}
$$

Given a DL model with $n$ layers $f=\langle L_{0},L_{1},\cdots,L_{n}\rangle$ and an input tensor $x$, the output of the $i$-th layer is recorded as $f_{L_{i}}(x)$. $D^{M,N}_{f_{L_{i}}}(x)$ measures the output distance of the model $M$ and the model $M^{\prime}$ on layer $i$. An accuracy bug is detected when the value of $D^{M,N}_{f_{L_{i}}}(x)$ exceeds the preset thresholds. For the loss and gradient, we follow the settings of Gu et al. (Gu et al., 2022) to detect the accuracy bugs in them. Besides, if inconsistent outliers exist (e.g., NaN or Inf) across different generated models, we consider it to expose an accuracy bug.

## 4. Experiment Design

### 4.1. Research Questions

In this study, we aim to investigate the following research questions:

$\bullet$ **RQ1: How does ModelMeta perform when compared with the SOTA baselines?** We compare ModelMeta with selected baseline methods from the diversity generated test inputs, test coverage, detected bugs, and execution time to evaluate its effectiveness.

$\bullet$ **RQ2: What types of bugs does ModelMeta detect?** We investigate the root causes, symptoms, and trigger conditions of the bugs detected by ModelMeta to further analyze the bug detection ability of ModelMeta.

$\bullet$ **RQ3: How do different MRs contribute to ModelMeta ?** We conduct an ablation experiment to investigate the effects of different structure MRs on ModelMeta based on the generated test inputs.

$\bullet$ **RQ4: How does the QR-DQN strategy contribute to ModelMeta ?** We conduct an ablation experiment to investigate whether the QR-DQN strategy can effectively and efficiently guide the model generation process based on the generated test inputs.

### 4.2. Benchmark

**DL Frameworks.** We select three popular DL frameworks (i.e., MindSpore 2.2.0 (MindSpore, 2020), PyTorch 2.3.0 (PyTorch, 2019), and ONNX 1.14.0 (ONNX, 2019)). They are widely adopted under testing in previous DL framework testing studies (Wang et al., 2020; Guo et al., 2020; Li et al., 2023). Specifically, PyTorch is a well-known DL framework that has outstanding characteristics like dynamic computation graphs and user-friendly design, enabling rapid prototyping and seamless platform deployment. MindSpore is an innovative DL framework tailored for diverse environments, with an efficient execution engine that optimizes resource management and task execution. ONNX is an open-source framework offering interoperability between DL models, enabling stable integration and deployment across different platforms.

**DL Models and Datasets.** To evaluate ModelMeta comprehensively, we consider 17 DL models with ten kinds of tasks, ranging from image classification and object detection to scene recognition, as shown in Table 1. Specifically, for image classification, we choose four common DL models (i.e., VGG16, ResNet50, Mobilenetv2, and Vision Transformer (VIT)); For object detection, we choose four models (i.e., Yolov3-DarkNet53, Yolov4, SSD-ResNet50-FPN, SSD-Mobilenetv1); For semantic segmentation, we choose two models (i.e., Unet and Deeplabv3). We also chose one text classification model (TextCNN), one anomaly detection model (Patchcore), one defect detection model (SSIM-AE), one key point detection model (OpenPose), and one scene recognition model (CRNN). Furthermore, we add one image generation model (i.e., SRGAN (Ledig et al., 2017)) and one text generation model (i.e., GPT-2 (Radford et al., 2019)) into our benchmark since the generation-based DL models have become popular in real industry applications. Please note that the depth of GPT-2 is adjustable, and we set its depth based on the resource constraints of our execution environment.

Table 1. Statistics of Original DL models

| **Scene Task**        | **Model**        | **Depth** | **Width** | **Parameters** |
| --------------------- | ---------------- | --------- | --------- | -------------- |
| Image classification  | VGG16            | 53        | 4096      | 134,314,186    |
| Image classification  | ResNet50         | 126       | 2048      | 23,581,642     |
| Image classification  | MobileNetv2      | 141       | 1280      | 2,270,794      |
| Image classification  | VIT              | 150       | 3072      | 87,423,754     |
| Object Detection      | SSD-ResNet50-FPN | 232       | 2048      | 33,370,814     |
| Object Detection      | SSD-MobilenetV1  | 143       | 1024      | 11,329,461     |
| Object Detection      | Yolov3-Darknet53 | 222       | 1024      | 62,001,757     |
| Object Detection      | Yolov4           | 334       | 1024      | 65,741,916     |
| Semantic Segmentation | Deeplabv3        | 263       | 2048      | 58,149,077     |
| Semantic Segmentation | Unet             | 53        | 1024      | 31,029,698     |
| Text Classification   | TextCNN          | 12        | 96        | 859,146        |
| Anomaly Detection     | PatchCore        | 129       | 2048      | 68,951,464     |
| Defect Detection      | SSIM-AE          | 39        | 500       | 2,720,768      |
| Key Point Detection   | OpenPose         | 112       | 512       | 52,311,446     |
| Scene Recognition     | CRNN             | 29        | 512       | 4,339,621      |
| Text Generation       | GPT-2            | 112       | 768       | 175,620,108    |
| Image Generation      | SRGAN            | 117       | 1024      | 1,554,691      |

### 4.3. Baseline Methods

We adopt two state-of-the-art DL framework testing methods based on metamorphic testing as baselines, i.e., EAGLE (Wang et al., 2022) and Meta (Chen et al., 2024). We also select two popular model-level differential-based methods, i.e., COMET (Li et al., 2023) and Muffin (Gu et al., 2022) as baselines. Specifically, EAGLE designs 16 equivalence rules based on optimization, data formats, and specific interface characteristics to detect bugs by checking the inconsistencies between original and equivalent test inputs. Meta is the metamorphic testing-based method that designs 18 MRs based on 10 interfaces’ input data and parameters to effectively explore the high-dimensional input tensors and the discrete parameter settings. COMET employs a variety of mutation operators, including weight, input, parameter, and structure mutations guided by the MCMC strategy to generate more new models with diverse structures. Muffin generates models by using two preset model structure templates. It detects bugs during training stages, including forward computation, loss calculation, and backpropagation.

### 4.4. Measurements

We evaluate ModelMeta’s performance based on the diversity of generated test inputs, test coverage, bug detection, and test efficiency.

**Measurements for the Diversity of Generated Test Inputs.** Specifically, we adopt three diversity metrics that are widely adopted in previous studies (Li et al., 2023) to evaluate the generated models.

$\bullet$ _Layer Input Coverage (LIC)._ It measures the diversity of the input data of one layer from the perspective of the input shape, dimension, and data types. The input information of the middle layer includes shape, dimension, and data type. Supposing the total number of data types is $N_{type}$, the total number of dimensions is $N_{dim}$, and the total number of shapes is $N_{shape}$. The number of data types covered is $n_{type}$, the number of dimensions covered is $n_{dim}$, and the number of shapes covered is $n_{shape}$. The layer input coverage $LIC$ is calculated as the result of the sum of $N_{type}$, $N_{dim}$, and $N_{shape}$, divided by the sum of $n_{type}$, $n_{dim}$, and $n_{shape}$, i.e., $LIC=\frac{n_{type}+n_{dim}+n_{shape}}{N_{type}+N_{dim}+N_{shape}}$.

$\bullet$ _Layer Parameter Coverage (LPC)._ It measures the diversity of parameter settings, i.e., the layers with different values of parameters. Supposing the middle layers $l$ and $l^{\prime}$, and only when their internal parameters (e.g., “in/out channels”, “kernel_size”, and “stride” of Conv2d) are the same, $l$ is considered equivalent to $l^{\prime}$. Therefore, the number of different middle layers in the current models is $n_{ut}$, and the number of different edges in all models is $N_{ut}$. Therefore, the $LPC$ is calculated as the result of $N_{ut}$ divided by $n_{ut}$, i.e., $LPC=\frac{n_{ut}}{N_{ut}}$.

$\bullet$ _Layer Sequence Coverage (LSC)._ It measures the diversity of the layer sequence, i.e., the combinations of different layers in models. In the definition of $LSC$, the layer sequence refers to groups of two different framework interfaces. Supposing the total number of all the interface groups that appeared in the execution is $AP_{sum}$ and the number of the interface groups of the current generated models is $AP_{cur}$. The layer sequence coverage $LSC$ is calculated as the result of $AP_{sum}$ divided by $AP_{cur}$, i.e., $LSC=\frac{AP_{cur}}{AP_{sum}}$.

**Measurements for Test Coverage. We use API and code coverage to assess whether ModelMeta can thoroughly cover testing the implementations of DL frameworks. API coverage is essential since bugs are triggered only when the corresponding interfaces are covered, measured using the “Coverage.py” tool. Code coverage, a standard metric in traditional software testing (Brosgol, 2011; Legunsen et al., 2016; Zhang, 2018), focuses on tracing C/C++ code using LCOV (lco, 2025) and GCOV (gco, 2021). This emphasis on C/C++ is due to its foundational role in operator implementation, as most high-level Python interfaces eventually invoke underlying C/C++ code.**

**Measurements for Bug Detection.** We first analyze the detected bugs of ModelMeta, i.e., the number and types of bugs. Then, we compare with existing methods from the following perspectives: (1) the confirmed and fixed bugs and (2) the bugs ModelMeta can detect while baseline methods cannot. Three authors involved in implementing ModelMeta and baseline methods manually review all reported bugs to verify their status (e.g., confirmed or fixed) and filter out false positives. For bugs identified in prior studies, we first validate open bug links and analyze recent developer comments to update their status. Each author independently assesses comments, developer feedback, and root causes. If the authors cannot agree on the bug state, they will discuss it and make a final decision. A bug is marked as “rejected” if all three authors agree that the developers’ comments indicate rejection. Confirmed bugs with fixes or PR links are labeled fixed; others are categorized as “waiting for fix”. For bugs detected by existing methods or ModelMeta on our benchmark, the authors reproduce the cases, analyze symptoms, and exclude false positives. The remaining cases are compiled with code snippets and symptom descriptions and then submitted to framework communities for developer review. After receiving developer feedback, authors verify the bug status based on report comments and decide the final bug state when they reach a consensus. Bugs with confirmed or rejected comments from developers checked by the three authors are marked as “confirmed” or “rejected”. Bugs with unclear comments are marked as “waiting for confirmation”. Confirmed bugs with explicit fix responses checked by the three authors are marked as “fixed”; others are marked as “waiting for fix”.

**Measurements for Test Efficiency.** We count the average execution time of each method to compare the test efficiency of each method, ranging from test input generation to bug detection.

### 4.5. Implementations

To fairly evaluate the performance of ModelMeta and baseline methods, we implement them on the same version of MindSpore 2.2.0, PyTorch 2.3.0, and ONNX 1.14.0. Specifically, we reimplement the original COMET and Muffin on PyTorch and MindSpore based on their original tools and convert the generated models to ONNX. Additionally, we reimplement EAGLE for MindSpore and ONNX, and Meta for ONNX. All experiments are conducted on the Intel(R) Xeon(R) Gold 6226R CPU @2.90GHz machine with 256GB of RAM, Ubuntu 20.04.4 LTS, and eight 24GB Nvidia GTX 3090. The CUDA version is 11.1, and the Anaconda and Python versions are 4.14.0 and 3.7, respectively.

The parameters of ModelMeta include execution rounds, QR-DQN settings, and bug detection thresholds. We set the execution round limit to 100, following prior work (Wang et al., 2020), meaning ModelMeta terminates after 100 rounds of model generation. As the rounds increase, more complex models are generated, enhancing test input diversity. However, this also increases the risk of generating invalid models (e.g., the outputs of such models exceed the framework’s effective accuracy range). The increased complexity demands more time for both model generation (selecting appropriate seed model layers for applying MRs) and bug detection (executing the generated models). We find that 100 rounds strike the best balance, achieving significant model diversity with fewer invalid models and optimal performance across all metrics. Thus, we set 100 as the execution limit. For the QR-DQN’s settings, like the number of quantiles, we follow the recommendations from previous studies (Dabney et al., 2018) to achieve robust and effective performance. For the thresholds of bug detection, we conduct large-scale experiments, manually analyze the results, and conclude an entire list of the specific values for each model and each defect type, which can be found on our repositories (sharelink, 2024). All internal parameter settings of baseline methods follow the default recommendation in their previous studies (Gu et al., 2022; Li et al., 2023; Xiao et al., 2022) and we set the execution round to 100 for all baseline methods.

## 5. Result Analysis

### 5.1. RQ1: Performance Evaluation

**Design.** We evaluate the performance of ModelMeta and baseline methods from the following aspects: (1) the diversity of generated models, (2) test coverage (API and code coverage), (3) detected bugs, and (4) execution time.

Table 2. Comparative Results across ModelMeta and Baseline Methods

| Method    | Model Diversity on Average |       |       | Code Coverage (total 124216) | API Coverage (total 1131) | Execution Time (Seconds) |           | False Positive |
| --------- | -------------------------- | ----- | ----- | ---------------------------- | ------------------------- | ------------------------ | --------- | -------------- |
| Method    | LSC                        | LIC   | LPC   |                              |                           | Generation               | Detection |                |
| EAGLE     | -                          | -     | -     | 28783 (23.172%)              | 637 (56.322%)             | 1.141                    | 1.456     | 36.364%        |
| Meta      | -                          | -     | -     | 23421 (18.855%)              | 589 (52.078%)             | -                        | 0.011     | 33.333%        |
| Muffin    | 0.001                      | 0.060 | 0.018 | 29123 (23.445%)              | 660 (58.355%)             | 14.45                    | 1.857     | -              |
| COMET     | 0.002                      | 0.058 | 0.021 | 31594 (25.435%)              | 759 (67.109%)             | 6.316                    | 1.441     | 40.000%        |
| ModelMeta | 0.002                      | 0.062 | 0.023 | 35746 (28.777%)              | 890 (78.691%)             | 5.997                    | 11.07     | 27.910%        |

Table 3. Bugs Detected by Different MRs

| MRs            | SMR1 | SMR2 | SMR3 | SMR4 | IMR | Confirmed | Fixed |
| -------------- | ---- | ---- | ---- | ---- | --- | --------- | ----- |
| Resource Bug   | 3    | 1    | 1    | 0    | 0   | 4         | 4     |
| Efficiency Bug | 1    | 0    | 0    | 1    | 0   | 2         | 0     |
| Crash Bug      | 3    | 3    | 4    | 3    | 1   | 12        | 6     |
| Accuracy Bug   | 1    | 2    | 4    | 1    | 2   | 9         | 1     |
| Total          | 8    | 6    | 9    | 5    | 3   | 27        | 11    |

**Comparative Study on the Diversity of Generated Test Inputs. Notice that EAGLE and Meta cannot calculate the value of LSC, LIC, and LPC since their test inputs are single interfaces. Therefore, we only compare them with ModelMeta based on the covered interfaces. As shown in the sixth column of Table 2, ModelMeta achieves a 51.1% and 39.7% improvement over Meta and EAGLE, respectively, in terms of the number of covered interfaces. This is because ModelMeta covers more interfaces related to calculating loss and gradients. Compared to the two model-level baseline methods, ModelMeta achieves an average improvement of 5.5% (no improvement on $LSC$, $\uparrow$6.9% on LIC, and $\uparrow$9.5% on LPC) and 43.7% ($\uparrow$100% on LSC, $\uparrow$3.33% on LIC, and $\uparrow$27.8% on LPC) over COMET and Muffin, as shown in the second to fourth columns of Table 2.**

**Comparative Study on Test Coverage.** Please note that given the high cost of collecting coverage across different DL frameworks and the commonality of testing practices and bugs across DL frameworks (Chen et al., 2023; Jia et al., 2021; Nejadgholi and Yang, 2019; Yang et al., 2022), we focus on collecting API and line coverage from PyTorch to evaluate each method. As shown in the fifth and sixth columns of Table 2, ModelMeta achieves the highest line coverage and API coverage compared with the baseline methods. Specifically, ModelMeta outperforms existing methods with an average 28.2% improvement in code coverage and an average 35.7% improvement in API coverage. This is because ModelMeta can cover more interfaces related to the model training process, including calculating loss and gradients, which cannot be covered by existing methods.

Table 4. Bug Detection Results across Different DL Frameworks

| Method    | PyTorch       | MindSpore     | ONNX         |
| --------- | ------------- | ------------- | ------------ |
| ModelMeta | (10, 2, 3, 7) | (13, 0, 8, 5) | (4, 2, 0, 4) |
| EAGLE     | (2, 2, 0, 2)  | (2, 8, 2, 0)  | (0, 0, 0, 0) |
| Meta      | (1, 0, 1, 0)  | (1, 2, 1, 0)  | (0, 0, 0, 0) |
| COMET     | (2, 2, 1, 1)  | (3, 1, 1, 2)  | (0, 1, 0, 0) |
| Muffin    | (0, 0, 0, 0)  | (0, 0, 0, 0)  | (0, 0, 0, 0) |

**Comparative Study on Bug Detection.** Table 4 shows the bug detection results on our benchmark for ModelMeta and other baseline methods (excluding bugs detected in previous studies). Each cell of Table 4 presents a quadruple: (confirmed bugs, bugs awaiting confirmation, fixed bugs, and bugs awaiting fix). COMET reports two NaN bugs and two crash bugs in PyTorch. Of these, two NaN bugs related to the “ReLU” and “Depthwise Conv2d” interfaces and the two crash bugs related to parameter implementation errors are waiting for confirmation. In MindSpore, two crash bugs (unsupported data type) and one accuracy bug (inconsistent output across CPU and GPU) are confirmed. Besides, COMET reports four crash bug cases in ONNX, all stemming from conversion failures of models generated by MindSpore or PyTorch. Three of them have been excluded by manual inspection, and the remaining one, related to incomplete ONNX functionality, is awaiting confirmation. Muffin reports no bugs in our benchmarks. EAGLE identifies four confirmed output outlier bugs across CPU and GPU, with ten additional bugs involving inconsistencies between generated and original inputs. Meta detects two bugs in the “torch.nn.functional.max_pool2d” interface and “mindspore.ops.tanh” interface when switching data formats from “NHWC” to “NCHW”, which are both confirmed. Two crash bugs related to MindSpore’s unsupported CPU data format are awaiting confirmation. ModelMeta reports 43 error cases, 39 of which are submitted for developer confirmation (four excluded after manual review). Among them, eight are rejected, 27 confirmed, and 11 fixed. Specifically, for the seven resource bug cases, two are false positives (one due to a non-reproducible memory leak and another from environment setup errors), with four confirmed and one awaiting confirmation. Of the three efficiency bugs, one is a false positive (its time cost is deemed acceptable by developers), with two confirmed. Six of the 20 crash bugs are false positives (four due to wrong environment setup and two from framework safety checks), with 12 confirmed and two awaiting confirmation. Of the 13 accuracy bugs, three are false positives (related to abnormal values), with nine confirmed and one awaiting confirmation. Besides, the false positive results for other baseline methods are shown in the final column of Table 2: EAGLE (36.36%, reporting 22 bugs, with eight rejected), Meta (33.3%, reporting six bugs, with two rejected), and COMET (40%, reporting 15 bugs, with six rejected).

We also analyze the bugs detected by baseline methods as reported in their previous studies. Meta identifies 41 bugs, including unsupported mode errors, input validation errors, and precision errors. EAGLE detects 25 bugs; after excluding one false positive, 24 remain, comprising 19 inconsistency bugs (e.g., differing outputs under different precision settings) and five crash bugs. Muffin reports 39 bugs after excluding five false positives, including 18 inconsistency bugs (12 in forward outputs, two in loss computation, three in backward computation, and one NaN bug) and 21 crash bugs. However, detailed information is unavailable on their website. COMET identifies 32 bugs, covering conversion tool bugs, wrong output bugs, NaN bugs, resource bugs (e.g., core dumps from DL operators), and interface implementation bugs.

Compared with existing methods, ModelMeta can detect crash bugs and output accuracy bugs that arise from complex interface interactions, as identified by tools like COMET and Muffin, while reducing false positives caused by framework conversion thanks to our designed MRs. Besides, ModelMeta is also effective at detecting accuracy and single-interface implementation bugs like Meta and EAGLE, due to the incorporation of interface-level MRs that enhance test input diversity.

**Comparative Study on Execution Time.** ModelMeta takes an average of 17.1 seconds, compared to EAGLE (2.6s), Meta (0.01s), COMET (7.7s), and Muffin (16.3s), as shown in the seventh and eighth columns of Table 2. ModelMeta takes longer than existing approaches due to additional bug detection steps, including monitoring memory usage, execution time, and analyzing loss and gradient calculations. However, the extra time is worthwhile because ModelMeta detects new bug types that existing baselines cannot.

**Answer to RQ1.** Though ModelMeta requires more time, it provides higher test coverage by introducing model training interfaces related to loss and gradient calculations. It can detect new bugs, such as resource and efficiency bugs, that existing methods cannot.

### 5.2. RQ2: Bug Study

We present the typical cases under four kinds of bugs as introduced in Section 3.4 and analyze the symptoms, trigger conditions, and root causes. The counts of the detected, confirmed, and fixed bugs with different types and their triggered MRs are shown in Table. 3.

**Resource Bugs.** Among the five resource bugs, one involves illegal memory access, one is related to memory leaks, and the remaining three involve abnormal behaviors in GPU/memory allocation. For example, ModelMeta detects a bug (res, 2023) in the “mindspore.ops.slice” interface, where it fails to allocate GPU resources. Specifically, during the model generation process for the “VIT” model, the fifth generated model logs the exception: “For SliceGrad, the CUDA kernel fails to run, error number 9.” This occurs during gradient calculation in back-propagation. The bug is traced to the interfaces of “SMR2” where outputs are aligned, specifically within the “mindspore.ops.slice” interface, which extracts values from the given data dimension. Interestingly, the generated model executes correctly and the bug cannot be reproduced in the CPU environment. Developers have confirmed this bug and plan to update the interface. Existing metamorphic-based methods cannot detect this bug, as the trigger condition is related to incorrect resource allocation during the gradient calculation process of the generated models.

**Efficiency Bugs.** One of the two efficiency bugs concerns the optimization mechanism of PyTorch, while another is related to the implementation error of MindSpore’s single interface, i.e., the “mindspore.nn.Flatten”. For example, ModelMeta detects one bug in the interface of “torch.compile”, which is used to optimize the execution of the PyTorch programs. Specifically, we execute “VGG16” for five iterations and invoke “torch.compile” (one kind of IMR) to optimize the calculation efficiency of the generated model. However, we find that the new model, after applying the IMRs, executes slower than the original one, i.e., the original model executes 0.04 seconds while the new model executes 11.59 seconds under the same data input. While the IMR triggers this bug, we argue that our SMR4 is crucial for triggering this bug, as the fifth model generated by SMR4 successfully triggers the framework optimization and exposes the bug. Existing metamorphic testing-based methods, which focus on single interfaces, cannot detect this bug or generate test inputs that effectively trigger framework optimization on diverse interface groups. When we report it to developers, they acknowledge that the invoking mechanism of the JIT, i.e., the compiler of PyTorch, needs to improve. Specifically, when executing “torch.compile”, the JIT needs to further compile other programs among other kernels like oneDNN (Intel Corporation, 2021a) and oneMKL (Intel Corporation, 2021b). They have confirmed this bug, and it needs to be fixed.

**Crash Bugs.** Among 14 crash bugs, five bugs are related to the conversion or export failure, three bugs are related to the execution failure of single interfaces on specific environments, and the remaining six bugs are involved in implementation errors or incomplete functionality of the whole framework. For example, when applying SMR3 with an external structure inserted, i.e., the single interface “mindspore.ops.ResizeBilinear”, the generated model crashes during input data calculation (cra, 2023). The incomplete implementation of this interface causes this crash, i.e., it cannot execute under the setting of “Dynamic Shape”, which is one novel feature of MindSpore for dynamically adjusting the shape of layer output. Developers from MindSpore confirmed this bug, and we provided fixed solutions for it, i.e., adopting the specific parameter settings of the interface “mindspore.ops.interpolate” to replace it. Developers have accepted this pull request. This bug cannot be detected by existing metamorphic-based methods, as they generate test inputs through parameter and data transformations of single interfaces. They are unable to trigger specifics, such as “Dynamic Shape”, when optimizing multiple interfaces through their MRs.

**Accuracy Bugs.** Among the ten accuracy bugs, two are related to the conversion of different data types (e.g., float64), four are about wrong outputs that do not meet expectations, and the remaining four are related to outliers exposed in the output of specific groups of interfaces. For example, ModelMeta detects an output error in PyTorch’s “ReLU6” interface (acc, 2023). While executing the “ResNet-50” model for 47 iterations, we observed that its complexity increased excessively. Additionally, the output from the middle layers contains outlier values, such as “NaN”. Notably, after processing through one “ReLU6” interface in the layers of SMR1, the output becomes zero. After reviewing the functionality, we consider an implementation error in PyTorch’s “ReLU6” when calculating “NaN” inputs. After reporting this to the PyTorch community, a developer promptly confirmed our report, screened the bug, and classified it under the “module: NaNs and Infs” tag. The bug-triggering output arises from combinations of inserted structures and SMR1, which existing metamorphic testing-based methods fail to address due to their limited MRs.

Among the 31 detected bugs, 28 of them are detected by our proposed SMRs, and IMRs detect the remaining three. Specifically, all of them are triggered by the IMR, i.e., IMR2, related to the transformation of data type (e.g., the “Sqrt” interface of MindSpore does not support int32 data type on CPU). The number of bugs triggered by different SMRs is shown in Table 3.

**Answer to RQ2.** Our proposed MRs can trigger: (1) resource and efficiency bugs across multiple interfaces, (2) bugs in loss and gradient calculations, and (3) model structure optimization bugs. Existing methods have detected none of these.

### 5.3. RQ3: Ablation Study on MRs

**Design.** To investigate the effect of our proposed MRs on improving model diversity, we separately apply each SMR to ModelMeta and apply three MRs to ModelMeta while disabling the IMRs for executing 100 rounds. The first kind of variants is denoted as $ModelMeta_{SMR1}$, $ModelMeta_{SMR2}$, $ModelMeta_{SMR3}$, $ModelMeta_{SMR4}$. And the second kind of variants is denoted as $ModelMeta_{SMR1,2,3}$, $ModelMeta_{SMR2,3,4}$, $ModelMeta_{SMR1,2,4}$, and $ModelMeta_{SMR1,3,4}$. We compare the diversity of generated models during execution.

(a) LIC

(b) LPC

(c) LSC

Figure 4. Results about the Ablation Study on Different SMRs

**Results about Different SMRs.** Fig. 4(a),  4(b) and  4(c) show the results of four SMRs on three diversity metrics, while the $x$ axis represents the execution rounds and the $y$ axis represents the metric values. Experiments show that the original ModelMeta outperforms all variants, achieving the highest values across the three model diversity metrics. The variants $ModelMeta_{SMR1,2,3}$, $ModelMeta_{SMR1,2,4}$, $ModelMeta_{SMR2,3,4}$, and $ModelMeta_{SMR1,3,4}$ perform better than those with single SMR, i.e., $ModelMeta_{SMR1}$, $ModelMeta_{SMR2}$, $ModelMeta_{SMR3}$, and $ModelMeta_{SMR4}$. Specifically, ModelMeta, with the most MRs, achieves higher model diversity earlier. For example, it surpasses other variants around the 18th round on the $LIC$ metric and the 15th round on the $LSC$ metric, ultimately achieving an average improvement of 10.8% and 9.6% than other variants, respectively. Additionally, as shown in Fig. 4(b), variants with more MRs, such as ModelMeta and $ModelMeta_{SMR1,2,3}$, continue generating new diverse models even after other variants with single MRs have converged. From the 74th to the 80th round, ModelMeta and $ModelMeta_{SMR1,2,3}$ achieve further improvements of 11.2% and 8.2% on the $LPC$ metric, respectively. Moreover, variants with the same number of MRs yield similar performance across the metrics, but this does not indicate redundancy. The interface sequences, parameter settings, and input shapes/dimensions differ between variants like $ModelMeta_{SMR1}$, $ModelMeta_{SMR2}$, $ModelMeta_{SMR3}$, and $ModelMeta_{SMR4}$. This highlights how our MRs contribute to increased model diversity by introducing new structures. All our proposed MRs are necessary since they can contribute to different model diversity improvements for ModelMeta. Finally, variants with more MRs cover results from those with fewer MRs, demonstrating the benefits of combining different MRs for greater model structure diversity.

**Answer to RQ3.** Our proposed MRs can introduce different covered model structures, thereby improving the diversity of models generated by ModelMeta . Moreover, incorporating more MRs into ModelMeta generates even more diverse models.

### 5.4. RQ4: Ablation Study on QR-DQN Strategy

**Design.** The QR-DQN strategy is designed to guide the selection of the model generation process of ModelMeta . To thoroughly investigate its contribution, we design its three variants with different guideline strategies, i.e., $ModelMeta_{random}$ with random strategy, $ModelMeta_{mcmc}$ with MCMC strategy (Brooks et al., 2011) that has been applied in existing methods (Wang et al., 2020; Li et al., 2023), and $ModelMeta_{dqn}$ with DQN strategy (Mnih et al., 2015) that is the general version compared with QR-DQN strategy. We execute ModelMeta and these methods for 100 rounds to compare the diversity of the generated models, execution time, and the count of invalid generated models.

(a) LIC

(b) LPC

(c) LSC

Figure 5. Results about the Ablation Study on Different Guiding Strategies

**Results.** We present the result of three strategies on three diversity metrics in Fig. 5(a), 5(b) and  5(c). The $x$ axis represents the execution rounds, while the $y$ axis represents the value of different diverse metrics. As shown in Fig. 5(a), 5(b), and  5(c), ModelMeta achieves higher model diversity more quickly than the other variants, $ModelMeta_{random}$, $ModelMeta_{mcmc}$, and $ModelMeta_{dqn}$ (e.g., ModelMeta surpasses the others starting at the 20th round based on the $LSC$ metric). Additionally, ModelMeta continues generating diverse models even after other variants have converged. For example, ModelMeta improves the $LPC$ metric by 9.3% from the 70th to 80th round, while the other variants either show continued improvement (e.g., $ModelMeta_{mcmc}$) or only slight improvements (e.g., $ModelMeta_{random}$ and $ModelMeta_{dqn}$ improve by 1.9% and 3.1%, respectively). We find that ModelMeta performs similarly to the other two strategies on simpler models with lower complexity (11 models in our benchmark) based on the three model diversity metrics. Specifically, ModelMeta shows average improvements of 1.4%, 2.3%, and 2.8% over $ModelMeta_{mcmc}$, $ModelMeta_{dqn}$, and $ModelMeta_{random}$, respectively. However, on more complex models (e.g., Deeplabv3, SSD-ResNet50-FPN, Yolov3-DarkNet53, and Yolov4), ModelMeta outperforms both strategies, with average improvements of 16.9% over $ModelMeta_{mcmc}$, 18.2% over $ModelMeta_{dqn}$, and 21.2% over $ModelMeta_{random}$. Additionally, ModelMeta excels on models for new tasks (e.g., GPT-2 and SRGAN), achieving average improvements of 9.4%, 11.1%, and 13.8% over the same variants. This demonstrates ModelMeta ’s superiority with larger, more complex models and its adaptability to new tasks like image and text generation.

Besides, ModelMeta takes the most execution time (17.1 seconds) compared to the other variants: $ModelMeta_{mcmc}$ (15.8 seconds), $ModelMeta_{random}$ (12.6 seconds), and $ModelMeta_{dqn}$ (12.0 seconds). However, the extra time spent is worthwhile, as ModelMeta significantly improves model diversity, as shown by $LIC$, $LPC$, and $LSC$ results. Additionally, ModelMeta generates fewer invalid models (9.4%) than $ModelMeta_{mcmc}$ (12.6%), $ModelMeta_{dqn}$ (13.2%), and $ModelMeta_{random}$ (16.8%), demonstrating its effectiveness in selecting appropriate MRs for seed models.

**Answer to RQ4.** The QR-DQN strategy can generate more valid and diverse models, particularly for complex models, and adapts to new tasks without significantly increasing time.

## 6. Threats to Validity

**Internal Threats to Validity.** It comes from the bias of the ModelMeta implementation, which affects the reliability of our study. To overcome this kind of threat, all authors reviewed the ModelMeta design to ensure theoretical soundness in model generation and bug detection. One author implements it independently, and the other authors perform cross-validation to verify correctness.

**External Threats to Validity.** It arises from the adopted benchmark, which affects the scalability of our study. To address this, we use three popular DL frameworks and 17 models across ten task types from real-world scenarios, covering typical interface combinations and ensuring the generalization ability of ModelMeta . Besides, ModelMeta already achieves high API, code coverage, and test input diversity based on our proposed MRs. Additionally, we provide extension abilities to introduce new diverse structure MRs and diverse groups of interfaces.

**Construct Threats to Validity.** It mainly comes from the experimental parameter settings and affects the correctness of the experimental result. To address this, we follow recommended defaults from prior studies, including bug detection thresholds and runtime parameters, ensuring accurate reproduction of baseline methods. ModelMeta’s execution parameters and detection thresholds are optimized based on large-scale experiments for minimal false positives and high diversity of test inputs.

## 7. Related Work

Existing methods adopt the DL models or single interfaces as test inputs and conduct differential testing on their execution results across multiple frameworks to alleviate the challenge of lacking test oracles. However, the performance of such methods is limited by the implementation differences of DL frameworks and version upgrades. Therefore, researchers further apply metamorphic testing, generating new test inputs and detecting bugs based on designed MRs (Wang et al., 2022; Ding et al., 2017; Chen et al., 2024). Overall, existing methods can be divided into (1) API-level, (2) model-level, and (3) metamorphic testing-based methods.

**API-Level Testing Methods.** DL frameworks encapsulate complex algorithms into various interfaces, offering users a common development platform. Therefore, some researchers (Wei et al., 2022; Zhang et al., 2021b; Zhang et al., 2021a) focus on analyzing these interfaces and examining parameter settings and inputs under constrained conditions to detect bugs. Wei et al. (Wei et al., 2022) propose Freefuzz, which mines the input of the framework interface from technical communities and wild code fragments. Then, it mutates the collected original inputs and tests the target frameworks by checking the consistency of the execution result across CPU and GPU. Zhang et al. (Zhang et al., 2021b) propose Predoo, a DL operator accuracy testing method that mutates the test input of DL operators to extend the numerical accuracy to maximize the detection of accuracy errors in DL frameworks across CPU and GPU. Duo (Zhang et al., 2021a) optimizes test input generation and testing by adopting nine mutation operators to evaluate DL framework interfaces on TensorFlow, PyTorch, MNN, and MXNet for detecting bugs.

**Model-Level Testing Methods.** Since DL models deeply rely on DL frameworks, any framework bugs can adversely affect DL models in their development, execution, and deployment. Therefore, researchers adopt DL models as test inputs for DL frameworks and analyze the model outputs across different frameworks. CRADLE (Pham et al., 2019) is the first method to analyze the output consistency of publicly available models across different Keras (Keras, 2020) backends (i.e., TensorFlow, CNTK, Theano). Muffin (Gu et al., 2022) designs preset structure templates combined with evolutionary algorithms to generate new models and detect inconsistency bugs during training, leveraging Keras on different backends. LEMON (Wang et al., 2020) introduces structure and weight mutations to create diverse models, conducting testing consistent with CRADLE. COMET  (Li et al., 2023) adds two new kinds of mutation operators (parameter and input mutation) and three diversity metrics compared to LEMON, using MCMC (Andrieu et al., 2003) to guide mutations and performs differential testing between TensorFlow (Tensorflow, 2019) and PyTorch (PyTorch, 2019) by third-party tools like TF2ONNX (TF2ONNX, 2024) to convert models. Mu et al. (Mu et al., 2024) propose DevMuT, which adopts developers’ expertise to design mutation operators and constraints for generating new diverse models close to real development. It adopts the Double-Q learning strategy (Hasselt, 2010) to guide the mutation and detect bugs among the training and inference process of generated models.

**Metamorphic Testing-based Methods.** Wang et al. (Wang et al., 2022) propose EAGLE, which generates equivalent test inputs based on 16 MRs for framework interfaces, and then detects bugs by analyzing the consistency of the execution results between equivalent test inputs. Chen et al. (Chen et al., 2024) propose Meta, which can efficiently detect interface implementation errors and accuracy bugs guided with 18 MRs designed for modifying interface parameters and input tensors. Ding et al. (Ding et al., 2017) propose 11 MRs related to data transformation from the train, validation, and test set. The MRs require that the classification accuracy of DL models remain consistent after training or inference using the modified data.

Compared to existing methods, ModelMeta introduces three key innovations. (1) Existing MRs focus on input tensor properties (e.g., shape, dimensions) and layer parameters (e.g., value types), targeting accuracy and crash bugs within a single framework interface. In contrast, our MRs leverage structural diversity in test inputs, enabling the detection of bugs arising from combinations of multiple interfaces. (2) Methods like EAGLE and Meta apply MRs randomly, without utilizing historical execution data, leading to unstable performance and limited test input diversity. In contrast, ModelMeta combines QR-DQN with $\epsilon$-greedy and Thompson Sampling strategies to optimize test input generation, ensuring stable performance by selecting diverse MRs each round and revisiting previous models to explore diverse spaces. (3) While existing methods focus on single-interface inference results and detect inconsistency and crash bugs, ModelMeta monitors execution time and resource usage to detect abnormal behaviors (e.g., increasing memory usage). This allows it to identify resource bugs (e.g., memory leaks) and efficiency bugs (e.g., excessive execution time due to poor optimization). Additionally, ModelMeta detects crash and accuracy bugs related to incorrect framework optimizations and complex execution stages (e.g., loss calculation and back-propagation during training), highlighting the effectiveness of our MRs in bug detection.

## 8. Conclusion

Existing DL framework testing methods using metamorphic testing face challenges such as limited MRs, generalization ability, and bug detection types. To address these limitations, we propose ModelMeta, a model-level DL framework metamorphic testing method. ModelMeta incorporates four structure MRs and can introduce diverse interface combinations while integrating interface MRs to enhance test input diversity. It also introduces new test oracles to detect a broader range of bugs, including accuracy, efficiency, crash, and resource bugs. Finally, ModelMeta leverages the QR-DQN strategy combined with the $\epsilon$-greedy and Thompson Sampling strategy to guide test input generation effectively. Our extensive evaluation demonstrates ModelMeta’s promising performance in generating valuable test inputs and detecting new bugs.

## 9. Data Availability

The executable codes and all the experimental results are available on our website (sharelink, 2024). We also encourage researchers to contribute new MRs by following our study.

## Acknowledgement

This work is partially supported by the National Natural Science Foundation of China (U24A20337, 62372228), the Shenzhen-Hong Kong-Macau Technology Research Programme (Type C) (Grant No.SGDX20230821091559018), the Open Project of State Key Laboratory for Novel Software Technology at Nanjing University (Grant No. KFKT2024B21) and the Fundamental Research Funds for the Central Universities (14380029).

## References

- gco (2021) 2021. GCOV. `https://gcc.gnu.org/onlinedocs/gcc/Gcov.html.`.
- lco (2025) 2025. LCOV - A graphical front-end for gcov. `http://ltp.sourceforge.net/coverage/lcov.php`.
- acc (2023) Accessed: 2023. Accuracy bug case. `https://github.com/pytorch/pytorch/issues/106604`.
- bug (2023) Accessed: 2023. Bug Link in the motivating example. `https://gitee.com/mindspore/mindspore/issues/I7S7KP`.
- cra (2023) Accessed: 2023. Crash bug case. `https://gitee.com/mindspore/mindspore/issues/I7N3UY`.
- res (2023) Accessed: 2023. Resource bug case. `https://e.gitee.com/mind_spore/dashboard?issue=I7VVFN`.
- Andrieu et al. (2003) Christophe Andrieu, Nando De Freitas, Arnaud Doucet, and Michael I Jordan. 2003. An introduction to MCMC for machine learning. _Machine learning_ 50 (2003), 5–43.
- Barr et al. (2014) Earl T Barr, Mark Harman, Phil McMinn, Muzammil Shahbaz, and Shin Yoo. 2014. The oracle problem in software testing: A survey. _IEEE transactions on software engineering_ 41, 5 (2014), 507–525.
- Brooks et al. (2011) Steve Brooks, Andrew Gelman, Galin Jones, and Xiao-Li Meng (Eds.). 2011. _Handbook of Markov Chain Monte Carlo_. Chapman and Hall/CRC.
- Brosgol (2011) Benjamin Brosgol. 2011. Do-178c: the next avionics safety standard. _ACM SIGAda Ada Letters_ 31, 3 (2011), 5–6.
- BugCase (2022) BugCase Accessed: 2022. A TensorFlow bug related to multiple interfaces. `https://github.com/tensorflow/tensorflow/issues/55840`.
- Chen et al. (2015) Chenyi Chen, Ari Seff, Alain Kornhauser, and Jianxiong Xiao. 2015. Deepdriving: Learning affordance for direct perception in autonomous driving. In _Proceedings of the IEEE international conference on computer vision_. 2722–2730.
- Chen et al. (2019) Junjie Chen, Xiaoting He, Qingwei Lin, Hongyu Zhang, Dan Hao, Feng Gao, Zhangwei Xu, Yingnong Dang, and Dongmei Zhang. 2019. Continuous incident triage for large-scale online service systems. In _2019 34th IEEE/ACM International Conference on Automated Software Engineering (ASE)_. IEEE, 364–375.
- Chen et al. (2024) Jinyin Chen, Chengyu Jia, Yunjie Yan, Jie Ge, Haibin Zheng, and Yao Cheng. 2024. A Miss Is as Good as A Mile: Metamorphic Testing for Deep Learning Operators. _Proceedings of the ACM on Software Engineering_ 1, FSE (2024), 2005–2027.
- Chen et al. (2023) Junjie Chen, Yihua Liang, Qingchao Shen, Jiajun Jiang, and Shuochuan Li. 2023. Toward understanding deep learning framework bugs. _ACM Transactions on Software Engineering and Methodology_ 32, 6 (2023), 1–31.
- Chen et al. (1998) Tsong Yueh Chen, Shing Chi Cheung, and Shiu Ming Yiu. 1998. _Metamorphic testing: a new approach for generating next test cases. Department of Computer Science, Hong Kong University of Science and Technology_. Technical Report. Tech. Rep. HKUST-CS98-01.
- Chen et al. (2021) Zhuangbin Chen, Jinyang Liu, Yuxin Su, Hongyu Zhang, Xuemin Wen, Xiao Ling, Yongqiang Yang, and Michael R Lyu. 2021. Graph-based incident aggregation for large-scale online service systems. In _2021 36th IEEE/ACM International Conference on Automated Software Engineering (ASE)_. IEEE, 430–442.
- Dabney et al. (2018) Will Dabney, Mark Rowland, Marc Bellemare, and Rémi Munos. 2018. Distributional reinforcement learning with quantile regression. In _Proceedings of the AAAI conference on artificial intelligence_, Vol. 32.
- Deng et al. (2022) Yinlin Deng, Chenyuan Yang, Anjiang Wei, and Lingming Zhang. 2022. Fuzzing deep-learning libraries via automated relational API inference. _Proceedings of the 30th ACM Joint European Software Engineering Conference and Symposium on the Foundations of Software Engineering_ (2022). `https://api.semanticscholar.org/CorpusID:250451527`
- Deza and Deza (2009) Michel Marie Deza and Elena Deza. 2009. _Encyclopedia of Distances_ (1st ed.). Springer. 308–309 pages. `https://doi.org/10.1007/978-3-642-00234-2`
- Ding et al. (2017) Junhua Ding, Xiaojun Kang, and Xin-Hua Hu. 2017. Validating a deep learning framework by metamorphic testing. In _2017 IEEE/ACM 2nd International Workshop on Metamorphic Testing (MET)_. IEEE, 28–34.
- Gao et al. (2019) Fei Gao, Jinhua Zhu, Lijun Wu, Yingce Xia, Tao Qin, Xueqi Cheng, Wengang Zhou, and Tie-Yan Liu. 2019. Soft contextual data augmentation for neural machine translation. In _Proceedings of the 57th Annual Meeting of the Association for Computational Linguistics_. 5539–5544.
- Gu et al. (2022) Jiazhen Gu, Xuchuan Luo, Yangfan Zhou, and Xin Wang. 2022. Muffin: Testing deep learning libraries via neural architecture fuzzing. In _Proceedings of the 44th International Conference on Software Engineering_. 1418–1430.
- Guo et al. (2020) Qianyu Guo, Xiaofei Xie, Yi Li, Xiaoyu Zhang, Yang Liu, Xiaohong Li, and Chao Shen. 2020. Audee: Automated testing for deep learning frameworks. In _Proceedings of the 35th IEEE/ACM International Conference on Automated Software Engineering_. 486–498.
- Hasselt (2010) Hado Hasselt. 2010. Double Q-learning. _Advances in neural information processing systems_ 23 (2010).
- He et al. (2016) Kaiming He, Xiangyu Zhang, Shaoqing Ren, and Jian Sun. 2016. Deep residual learning for image recognition. In _Proceedings of the IEEE conference on computer vision and pattern recognition_. 770–778.
- Intel Corporation (2021a) Intel Corporation. 2021a. oneDNN: Deep Neural Network Library. `https://github.com/oneapi-src/oneDNN`. Version 2.6.
- Intel Corporation (2021b) Intel Corporation. 2021b. oneMKL: Math Kernel Library. `https://github.com/oneapi-src/oneMKL`. Version 2021.4.
- Jay et al. (2019) Nathan Jay, Noga Rotman, Brighten Godfrey, Michael Schapira, and Aviv Tamar. 2019. A deep reinforcement learning perspective on internet congestion control. In _International Conference on Machine Learning_. PMLR, 3050–3059.
- Jia et al. (2021) Li Jia, Hao Zhong, and Linpeng Huang. 2021. The unit test quality of deep learning libraries: A mutation analysis. In _2021 IEEE international conference on software maintenance and evolution (ICSME)_. IEEE, 47–57.
- Johnson et al. (1995) Norman L. Johnson, Samuel Kotz, and N. Balakrishnan. 1995. _Continuous Univariate Distributions, Volume 2_ (2nd ed.). John Wiley & Sons.
- Keras (2020) Keras Accessed: 2020. Keras. `http://keras.io/`.
- Kotz and van Dorp (2004) Samuel Kotz and Johan Rene van Dorp. 2004. _Beyond Beta: Other Continuous Families of Distributions with Bounded Support and Applications_. World Scientific.
- Ledig et al. (2017) Christian Ledig, Lucas Theis, Ferenc Huszár, Jose Caballero, Andrew Cunningham, Alejandro Acosta, Andrew Aitken, Alykhan Tejani, Johannes Totz, Zehan Wang, et al. 2017. Photo-realistic single image super-resolution using a generative adversarial network. In _Proceedings of the IEEE conference on computer vision and pattern recognition_. 4681–4690.
- Legunsen et al. (2016) Owolabi Legunsen, Farah Hariri, August Shi, Yafeng Lu, Lingming Zhang, and Darko Marinov. 2016. An extensive study of static regression test selection in modern software evolution. In _Proceedings of the 2016 24th ACM SIGSOFT International Symposium on Foundations of Software Engineering_. 583–594.
- Li et al. (2023) Meiziniu Li, Jialun Cao, Yongqiang Tian, Tsz On Li, Ming Wen, and Shing-Chi Cheung. 2023. Comet: Coverage-guided model generation for deep learning library testing. _ACM Transactions on Software Engineering and Methodology_ 32, 5 (2023), 1–34.
- Liu et al. (2023) Jiawei Liu, Yuheng Huang, Zhijie Wang, Lei Ma, Chunrong Fang, Mingzheng Gu, Xufan Zhang, and Zhenyu Chen. 2023. Generation-based Differential Fuzzing for Deep Learning Libraries. _ACM Transactions on Software Engineering and Methodology_ 33, 2 (2023), 1–28.
- MindSpore (2020) MindSpore Accessed: 2020. MindSpore. `https://www.mindspore.cn/`.
- Mnih et al. (2016) V. Mnih, A. P. Badia, M. Mirza, et al. 2016. Asynchronous methods for deep reinforcement learning. In _Proceedings of the 33rd International Conference on Machine Learning (ICML)_, Vol. 28. 1928–1937.
- Mnih et al. (2013) Volodymyr Mnih, Koray Kavukcuoglu, David Silver, Alex Graves, Ioannis Antonoglou, Daan Wierstra, and Martin Riedmiller. 2013. Playing Atari with deep reinforcement learning. _arXiv preprint arXiv:1312.5602_ (2013).
- Mnih et al. (2015) Volodymyr Mnih, Koray Kavukcuoglu, David Silver, Andrei A Rusu, Joel Veness, Marc G Bellemare, Alex Graves, Martin Riedmiller, Andreas K Fidjeland, Georg Ostrovski, et al. 2015. Human-level control through deep reinforcement learning. _nature_ 518, 7540 (2015), 529–533.
- Moody and Saffell (2001) J. Moody and M. Saffell. 2001. Learning to trade via direct reinforcement. _IEEE Transactions on Neural Networks_ 12, 4 (2001), 875–889.
- Mu et al. (2024) Yanzhou Mu, Juan Zhai, Chunrong Fang, Xiang Chen, Zhixiang Cao, Peiran Yang, Yinglong Zou, Tao Zheng, and Zhenyu Chen. 2024. DevMuT: Testing Deep Learning Framework via Developer Expertise-Based Mutation. In _Proceedings of the 39th IEEE/ACM International Conference on Automated Software Engineering_. 1533–1544.
- Nejadgholi and Yang (2019) Mahdi Nejadgholi and Jinqiu Yang. 2019. A study of oracle approximations in testing deep learning libraries. In _2019 34th IEEE/ACM International Conference on Automated Software Engineering (ASE)_. IEEE, 785–796.
- Obermeyer and Emanuel (2016) Ziad Obermeyer and Ezekiel J Emanuel. 2016. Predicting the future—big data, machine learning, and clinical medicine. _The New England journal of medicine_ 375, 13 (2016), 1216.
- ONNX (2019) ONNX Accessed: 2019. ONNX. `https://onnx.ai/`.
- Pham et al. (2019) Hung Viet Pham, Thibaud Lutellier, Weizhen Qi, and Lin Tan. 2019. CRADLE: cross-backend validation to detect and localize bugs in deep learning libraries. In _2019 IEEE/ACM 41st International Conference on Software Engineering (ICSE)_. IEEE, 1027–1038.
- PyTorch (2019) PyTorch Accessed: 2019. Pytorch. `https://pytorch.org/`.
- Radford et al. (2019) Alec Radford, Jeffrey Wu, Rewon Child, David Luan, Dario Amodei, and Ilya Sutskever. 2019. Language Models are Unsupervised Multitask Learners. _OpenAI Blog_ (2019). `https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf`
- sharelink (2024) sharelink Accessed: 2024. Data Avaiable. `https://github.com/anonymous-tai/ModelMeta`.
- Shen et al. (2024) Qingchao Shen, Yongqiang Tian, Haoyang Ma, Junjie Chen, Lili Huang, Ruifeng Fu, Shing-Chi Cheung, and Zan Wang. 2024. A Tale of Two DL Cities: When Library Tests Meet Compiler. _arXiv preprint arXiv:2407.16626_ (2024).
- Silver et al. (2016) D. Silver, A. Huang, C. J. Maddison, et al. 2016. Mastering the game of Go with deep neural networks and tree search. _Nature_ 529, 7587 (2016), 484–489.
- Świechowski et al. (2023) Maciej Świechowski, Konrad Godlewski, Bartosz Sawicki, and Jacek Mańdziuk. 2023. Monte Carlo tree search: A review of recent modifications and applications. _Artificial Intelligence Review_ 56, 3 (2023), 2497–2562.
- Tensorflow (2019) Tensorflow Accessed: 2019. Tensorflow. `https://www.tensorflow.org/`.
- teslanews (2023) teslanews Accessed: 2023. teslanews. `https://www.tesladeaths.com/`.
- TF2ONNX (2024) TF2ONNX Accessed: 2024. TF2ONNX. `https://pypi.org/project/tf2onnx/`.
- Thompson (1933) William R. Thompson. 1933. On the likelihood that one unknown probability exceeds another in view of the evidence of two samples. _Biometrika_ 25, 3/4 (1933), 285–294.
- Wang et al. (2022) Jiannan Wang, Thibaud Lutellier, Shangshu Qian, Hung Viet Pham, and Lin Tan. 2022. EAGLE: creating equivalent graphs to test deep learning libraries. In _Proceedings of the 44th International Conference on Software Engineering_. 798–810.
- Wang et al. (2020) Zan Wang, Ming Yan, Junjie Chen, Shuang Liu, and Dongdi Zhang. 2020. Deep learning library testing via effective model generation. In _Proceedings of the 28th ACM Joint Meeting on European Software Engineering Conference and Symposium on the Foundations of Software Engineering_. 788–799.
- Wei et al. (2022) Anjiang Wei, Yinlin Deng, Chenyuan Yang, and Lingming Zhang. 2022. Free lunch for testing: Fuzzing deep-learning libraries from open source. In _Proceedings of the 44th International Conference on Software Engineering_. 995–1007.
- Xiao et al. (2022) Dongwei Xiao, Zhibo Liu, Yuanyuan Yuan, Qi Pang, and Shuai Wang. 2022. Metamorphic testing of deep learning compilers. _Proceedings of the ACM on Measurement and Analysis of Computing Systems_ 6, 1 (2022), 1–28.
- Xie et al. (2021) Danning Xie, Yitong Li, Mijung Kim, Hung Viet Pham, Lin Tan, Xiangyu Zhang, and Michael Godfrey. 2021. Leveraging documentation to test deep learning library functions. _arXiv preprint arXiv:2109.01002_ (2021).
- Xie et al. (2024) Danning Xie, Jiannan Wang, Hung Viet Pham, Lin Tan, Yu Guo, Adnan Aziz, and Erik Meijer. 2024. CEDAR: Continuous Testing of Deep Learning Libraries. In _International Conference on Software Analysis, Evolution, and Reengineering,_. IEEE.
- Yang et al. (2022) Yilin Yang, Tianxing He, Zhilong Xia, and Yang Feng. 2022. A comprehensive empirical study on bug characteristics of deep learning frameworks. _Information and Software Technology_ 151 (2022), 107004.
- Zhang (2018) Lingming Zhang. 2018. Hybrid regression test selection. In _Proceedings of the 40th International Conference on Software Engineering_. 199–209.
- Zhang et al. (2021a) Xufan Zhang, Jiawei Liu, Ning Sun, Chunrong Fang, Jia Liu, Jiang Wang, Dong Chai, and Zhenyu Chen. 2021a. Duo: Differential fuzzing for deep learning operators. _IEEE Transactions on Reliability_ 70, 4 (2021), 1671–1685.
- Zhang et al. (2021b) Xufan Zhang, Ning Sun, Chunrong Fang, Jiawei Liu, Jia Liu, Dong Chai, Jiang Wang, and Zhenyu Chen. 2021b. Predoo: precision testing of deep learning operators. In _Proceedings of the 30th ACM SIGSOFT International Symposium on Software Testing and Analysis_. 400–412.
- Zhou et al. (2024) Chijin Zhou, Bingzhou Qian, Gwihwan Go, Quan Zhang, Shanshan Li, and Yu Jiang. 2024. PolyJuice: Detecting Mis-compilation Bugs in Tensor Compilers with Equality Saturation Based Rewriting. _Proceedings of the ACM on Programming Languages_ 8, OOPSLA2 (2024), 1309–1335.
