Graph Optimization Contributions to Single- and Multithreaded CPU Inference

Author 1 (студент)DepartmentUniversityMoscow, Russiae-mail | Author 2 (научный руководитель)DepartmentUniversityMoscow, Russiae-mail

Abstract—Inference runtimes bundle graph rewrites, obscuring their individual contributions. We study six optimizations using an offline ONNX optimizer, cumulative and leave-one-out ablation, and ONNX Runtime with graph optimizations disabled. Five convolutional and transformer models are evaluated at one and four intra-operator threads with paired bootstrap confidence intervals. Constant folding removes up to 39.3% of DistilBERT's original latency. Combined operator-removing point estimates increase from one to four threads; for ResNet-18, they change from 1.4% to 9.7%. Identity elimination enables later rewrites, while invalid ablations expose incomplete opset conversion. The full pipeline accelerates DistilBERT by up to 1.73×. A first-order model offers a qualitative interpretation. The findings are restricted to the measured configurations; archived data do not establish CPU pinning or general thread-scaling behavior.

Index Terms—graph optimization, neural networks, CPU inference, ONNX, multithreading

I. Introduction

General-purpose CPUs serve neural network models in data centers and on devices without dedicated accelerators. Inference latency depends on arithmetic work, memory access, kernel selection and runtime overhead. An unfused chain can require separate operator dispatches and intermediate tensors. Intra-operator parallelism can add scheduling and synchronization costs, whose importance depends on the operator and its implementation.

Graph-level optimizations rewrite a model before execution: constant subexpressions are evaluated ahead of time, operator chains are fused, and redundant nodes are removed [1], [2], [3]. These techniques form part of modern compiler pipelines [4]. Inference runtimes such as ONNX Runtime (ORT) [5] apply rewrites in bundles organized into optimization levels. The combined effect of a level is observable, but the contribution of an individual rewrite and its dependence on thread count require controlled experiments.

This paper studies these questions experimentally. Its contributions are as follows.

An offline optimizer for graphs in the ONNX format [6] that applies six graph-level optimizations independently and serves as a controlled instrument for ablation.

A measurement methodology that combines cumulative and leave-one-out ablation with paired bootstrap confidence intervals and output equivalence checks.

An empirical comparison of individual rewrites on convolutional and transformer models at one and four intra-operator threads, organized by their primary effects: computation removal, operator removal and enabling later rewrites.

A first-order latency model that offers a qualitative interpretation of the observations, together with recommendations restricted to the measured configurations.

Section II reviews related work. Section III states the research questions and theoretical assumptions. Sections IV and V describe the optimizer and methodology. Sections VI and VII present and discuss the results, and Section VIII concludes.

II. Related Work

TVM [1] fuses operator patterns before kernel generation. TASO [2] generates verified substitutions and searches their combinations; DNNFusion [3] broadens fusion opportunities on mobile devices. The compiler survey [4] describes this wider design space. ORT [5] provides basic, extended and layout levels, including a CPU NCHWc transformation. TensorFlow [7] supplies a dataflow execution framework, Glow [8] separates graph and lower-level optimization, and MLIR [9] supports transformations at multiple abstraction levels. These systems motivate distinguishing graph structure from the kernels and runtime that execute it.

These systems establish graph rewriting as an effective optimization technique. Our narrower aim is to attribute latency changes to selected rewrites under a fixed pipeline and to compare two execution configurations. Interactions between compiler optimizations are studied as the phase-ordering problem [10]. Here, cumulative and leave-one-out ablations reveal enabling interactions and failures caused by incomplete opset conversion. A simple cost model, motivated by Amdahl's law [11] and the distinction between compute and bandwidth limits [12], is used as an interpretation rather than a fitted predictor.

III. Problem Statement and Theoretical Framework

We ask three questions for a fixed export and runtime: RQ1, how much latency does each rewrite remove in pipeline order? RQ2, how does its measured contribution differ between one and four intra-operator threads? RQ3, which passes enable other rewrites or affect validity? The unit of comparison is a model configuration. The estimands are end-to-end speedup, cumulative latency reduction and leave-one-out loss, defined in Section V-C. The study is descriptive for these configurations rather than a search for a universally optimal pipeline.

A. Theoretical Rationale

A first-order model offers a possible interpretation, not a causal result. Assume the effective compute cost scales ideally with N and that the residual overhead is independent of N. With sequential operator execution, write

T(N) ≈ Σi (Wi/N + ci) = W/N + C,(1)

where Wi is the effective single-thread time of the ideally parallelizable component of operator i and ci is its residual time. C can approximate dispatch and some memory or scheduling costs, although their dependence on N is ignored here. Under these assumptions, a rewrite that removes only parallelizable cost ΔW has fractional latency saving

sC(N) = (ΔW/N) / (W/N + C) = ΔW / (W + N·C),(2)

which decreases with N, whereas an optimization that removes per-operator cost ΔC reduces it by

sO(N) = ΔC / (W/N + C) = N·ΔC / (W + N·C),(3)

Under these assumptions, computation removal and overhead removal have opposite dependence on N. This motivates RQ2 without establishing its outcome. Actual rewrites can change both terms and select different kernels. Memory bandwidth, scheduling and parallel efficiency need not remain constant with N. Two thread counts cannot validate a two-parameter fit because they leave no residual degrees of freedom. We therefore use the model only as a qualitative hypothesis, and report neither fitted parameters nor causal attribution to barriers or memory traffic.

IV. The Optimizer

A. Architecture

The optimizer, onnx-opt, is implemented in Rust with 88 unit tests in the current source tree. It imports an ONNX model into an intermediate representation (IR) with explicit producers and consumers, runs a pipeline of passes, and exports the graph in topological order. On import, supported Constant nodes become initializers, so the passes use a single representation of constants. This normalization also occurs in the no-pass control. Exported configurations are checked for ONNX validity before timing; the implementation does not perform general opset conversion.

Fusions are written as declarative patterns. A name that occurs twice in a pattern must bind the same value, which is how a pattern states that one value feeds two of its nodes; the commutative operators Add and Mul match their inputs in either order. A match is accepted only if no intermediate value it deletes is read outside the match or is a graph output, so a rewrite never changes the rest of the graph. The pipeline repeats all passes until an iteration changes nothing, at most ten times.

B. Optimizations

The optimizer implements six optimizations and a cleanup pass (Table I).

eliminate-identity removes Identity nodes by redirecting their consumers to the Identity input. Exporters use Identity to give a tensor a second name, e.g., for deduplicated initializers, which hides constants from the passes that expect an initializer.

fold-constants evaluates every node whose inputs are all initializers (Transpose, Sqrt, Relu and broadcasting arithmetic on FP32 tensors) and replaces its output with an initializer. With exporter-side folding disabled, every linear layer reads its weight through a Transpose executed on every inference; folding leaves the MatMul reading a pre-transposed constant.

fold-conv-bn folds inference-mode batch normalization [13] into the preceding convolution. With s = γ/√(σ2 + ε) applied per output channel, the folded weight and bias are

W′ = W·s,    b′ = (b − μ)·s + β.(4)

fuse-conv-relu replaces a convolution followed by ReLU with the ORT operator FusedConv (com.microsoft domain), since standard ONNX has no fused convolution; a model containing it runs only in ORT.

fuse-layer-norm collapses the nine-node decomposition of layer normalization [14] that exporters produce below opset 17 into a single LayerNormalization operator. It checks that both ReduceMean nodes reduce the same trailing axes, that the exponent equals 2, that ε is a scalar, and that γ and β span exactly the normalized axes.

fuse-gelu collapses the exact GELU [15], y = x·(erf(x/√2) + 1)·0.5, written as five nodes below opset 20, into a Gelu operator; the tanh approximation is left intact.

dce removes, by mark-and-sweep from the graph outputs, unused nodes and initializers. It runs in cumulative and leave-one-out configurations, but not in the no-pass round-trip control. It removes graph elements left unused by the other rewrites.

LayerNormalization requires opset 17 and Gelu requires opset 20. Updating the default opset also changes how remaining nodes are interpreted. ONNX provides version-conversion adapters for supported transitions [16]; onnx-opt does not apply them. Section VI-D describes invalid ablations caused by this limitation.

C. Classes of Optimizations

We group the optimizations by what they remove from the execution (Table I).

Computation-removing (C): removes input-independent work that is otherwise performed on every inference. Here this is fold-constants.

Operator-removing (O): reduces the number of input-dependent operators and can remove dispatches and intermediate tensors: fold-conv-bn, fuse-conv-relu, fuse-layer-norm and fuse-gelu. This grouping identifies a primary structural effect, not an exclusive cost mechanism: folding batch normalization also removes arithmetic, and a fused operator may select a different kernel.

Enabling and cleanup (E): exposes patterns to later passes or removes unused graph elements: eliminate-identity and dce. These passes may also affect latency directly; their enabling role is assessed by leave-one-out ablation.

Table I

Optimizations and Their Classes

Pass | Rewrite | Class

eliminate-identity | Identity → its input | E

fold-constants | constant subgraph → initializer | C

fold-conv-bn | Conv + BatchNorm → Conv | O

fuse-conv-relu | Conv + Relu → FusedConv | O

fuse-layer-norm | 9 nodes → LayerNormalization | O

fuse-gelu | 5 nodes → Gelu | O

dce | unused nodes and initializers removed | E

V. Methodology

A. Models

The study uses three real networks and two synthetic micro-models (Table II): ResNet-18 and ResNet-50 [17] with pretrained torchvision weights; DistilBERT [18] (distilbert-base-uncased) with a sequence length of 128; TinyCNN, two Conv–BN–ReLU blocks with freshly initialized batch normalization; and TinyTransformer, four post-norm encoder blocks of width 256 with four heads, a feed-forward size of 1024 and a sequence length of 128. In the micro-models, per-operator overhead is a larger share of latency than in the real networks. All models are exported from PyTorch [19] with the TorchScript-based exporter at opset 13, with batch size 1 and FP32 precision. At this opset, LayerNorm and GELU are exported in decomposed form.

Exporter-side constant folding is disabled to expose constant subexpressions to the optimizer under study. This is a controlled experimental setting rather than an optimized export baseline. With exporter folding enabled, some of the measured benefit would occur before onnx-opt runs. The three pretrained networks provide application examples, while the two synthetic models expose behavior that may be less visible in larger networks; this set does not represent all CPU inference workloads.

Table II

Models

Model | Input | Nodes: original / imported / optimized | Torig, ms: N = 1 / 4

ResNet-18 | 1×3×224×224 | 72 / 72 / 40 | 58.5 / 29.1

ResNet-50 | 1×3×224×224 | 177 / 177 / 89 | 135.2 / 65.7

DistilBERT | 1×128 tokens | 664 / 493 / 329 | 243.9 / 94.2

TinyCNN | 1×3×224×224 | 10 / 10 / 2 | 12.2 / 6.5

TinyTransformer | 1×128×256 | 352 / 254 / 144 | 20.9 / 13.0

B. Execution Environment

Models are executed with the CPU execution provider. The original study environment is reported as ONNX Runtime 1.23.2 on a KVM virtual machine with eight AMD EPYC 7642 vCPUs, 15 GB RAM and Linux 5.15. The archived CSVs do not include an environment manifest or CPU-affinity record, so pinning during those runs cannot be independently confirmed. For the original model and optimizer outputs, ORT graph optimizations are disabled (ORT_DISABLE_ALL). Operators execute sequentially with one inter-operator thread and N ∈ {1, 4} intra-operator threads. The original model at ORT extended and all levels provides reference configurations. Environment and affinity uncertainty is a limitation of these archived measurements.

C. Ablation Design

Let p1, …, p6 be the passes in pipeline order (Table I without dce). For every model we time the original model; a round trip through onnx-opt without passes, which serves as a control; six cumulative configurations with passes p1, …, pk; and six leave-one-out configurations with all passes except pk. dce is included in every optimized configuration. The contribution of pk is measured as the latency it removes, relative to the latency of the original model Torig:

Δk = (Tk−1 − Tk) / Torig · 100%,(5)

Λk = (T−k − T6) / Torig · 100%,(6)

Here Tk is the median latency with the first k passes, T0 is the no-pass round trip, and T−k is the median latency of the pipeline without pk. The cumulative contributions sum to the latency removed relative to the round trip, with Torig used only as the common denominator. Thus their sum can differ from the end-to-end saving relative to the original file. Since the control omits dce, the first cumulative step includes cleanup as well as identity elimination. A larger leave-one-out contribution can indicate an enabling interaction, but attribution depends on pipeline order and timing uncertainty; it is not a unique allocation of the total gain.

D. Measurement Protocol

Configurations that produce byte-identical files at the same ORT optimization level are timed once. Each session is warmed up with 20 runs. For N = 1, 200 rounds each execute every distinct configuration once in a shuffled order. For N = 4, each configuration instead executes a block of 13 runs per round; the first three are discarded and the median of the remaining ten is recorded, over 30 rounds. ORT exposes per-session thread pools and worker spinning [20]. Blocking is intended to reduce cross-session interference from spinning ORT workers, but the archived data do not establish that it eliminates that interference. Reported latency is the median over rounds. The 95% CIs use 2000 percentile bootstrap resamplings of rounds, paired across configurations [21]. These intervals describe within-run variability and do not quantify between-run or between-machine variation.

E. Correctness

Each distinct optimizer output is validated with the ONNX checker in full-check mode before timing. Valid configurations, including ORT reference levels, are compared against the original using one saved input per model with absolute and relative tolerances of 10−4. The harness compares the first output tensor, which is the sole output of the models in this study. A configuration that fails ONNX validation is reported and not timed; an output mismatch aborts the benchmark. These checks establish agreement on the tested inputs, not task-level accuracy or equivalence for all inputs.

VI. Results

A. Overall Speedup

Table III compares the full pipeline with the ORT reference levels. DistilBERT reaches 1.54× with one thread and 1.73× with four, versus 1.55× and 1.79× for ORT extended. These are similar point estimates; no equivalence test is performed. The convolutional network gains are smaller: 1.01× and 1.10× for ResNet-18, and 1.04× and 1.07× for ResNet-50. ORT all reaches 2.16× on ResNet-18 with four threads. ORT documents a CPU NCHWc layout optimization at the all level [5], whereas onnx-opt performs no layout transformation. The contribution of that transformation is not separately isolated here.

Table III

Speedup over the Original Model (95% CI)

Model | N | onnx-opt | ORT ext. | ORT all

ResNet-18 | 1 | 1.01 [1.00, 1.02] | 1.01 [1.00, 1.02] | 1.28 [1.26, 1.29]

 | 4 | 1.10 [1.05, 1.16] | 1.04 [0.99, 1.10] | 2.16 [2.09, 2.23]

ResNet-50 | 1 | 1.04 [1.03, 1.05] | 1.03 [1.02, 1.04] | 1.31 [1.30, 1.32]

 | 4 | 1.07 [1.03, 1.11] | 1.04 [1.01, 1.08] | 1.97 [1.88, 2.05]

DistilBERT | 1 | 1.54 [1.53, 1.55] | 1.55 [1.53, 1.57] | 1.56 [1.55, 1.58]

 | 4 | 1.73 [1.67, 1.82] | 1.79 [1.74, 1.87] | 1.74 [1.68, 1.82]

TinyCNN | 1 | 1.19 [1.17, 1.20] | 1.21 [1.19, 1.22] | 1.71 [1.69, 1.73]

 | 4 | 1.90 [1.63, 2.18] | 1.59 [1.27, 1.93] | 2.21 [1.74, 2.59]

TinyTransformer | 1 | 1.55 [1.53, 1.57] | 1.51 [1.49, 1.53] | 1.52 [1.50, 1.54]

 | 4 | 1.60 [1.53, 1.65] | 1.67 [1.54, 1.75] | 1.60 [1.48, 1.64]

B. Contribution of Individual Optimizations

Table IV lists cumulative contributions for passes that change the exported graph. In the transformer models, fold-constants dominates: with one thread it removes 39.3% of DistilBERT's original latency and 32.8% of TinyTransformer's. DistilBERT has 36 weight Transpose nodes folded into initializers, removing runtime transposes and making the resulting constant weights available to runtime initialization. The measurements do not separate the transpose cost from any resulting change in weight prepacking or kernel selection. In the convolutional networks, fold-conv-bn and fuse-conv-relu account for most of the measured cumulative gain.

The number of removed nodes is a poor proxy for the gain. In DistilBERT, fold-constants removes 36 of 493 nodes and 39.3% of the latency, whereas fuse-layer-norm removes 104 nodes and has no measurable effect with one thread (−0.1%, CI [−0.6, 0.4]).

Table IV

Cumulative Contribution Δk, % of Original Latency (95% CI)

Model | Pass | N = 1 | N = 4

ResNet-18 | eliminate-identity | −0.2 [−1.4, 0.7] | −0.9 [−5.9, 5.2]

 | fold-conv-bn | +1.1 [0.2, 1.8] | +4.2 [−1.7, 11.2]

 | fuse-conv-relu | +0.3 [−0.4, 1.1] | +5.5 [−0.9, 10.6]

ResNet-50 | eliminate-identity | +0.7 [−0.5, 1.7] | −2.9 [−6.8, 0.5]

 | fold-conv-bn | +1.2 [0.2, 2.2] | +6.9 [0.6, 8.7]

 | fuse-conv-relu | +1.7 [0.8, 2.6] | +2.3 [−0.4, 10.0]

DistilBERT | fold-constants | +39.3 [38.6, 40.1] | +36.7 [32.5, 39.8]

 | fuse-layer-norm | −0.1 [−0.6, 0.4] | +1.7 [−1.2, 5.2]

 | fuse-gelu | −0.6 [−1.1, −0.2] | +4.0 [1.8, 7.0]

TinyCNN | eliminate-identity | +3.1 [1.6, 4.2] | −0.7 [−6.9, 11.1]

 | fold-conv-bn | +7.4 [6.4, 8.5] | +32.5 [18.6, 42.7]

 | fuse-conv-relu | +5.3 [4.5, 6.4] | +15.4 [4.3, 25.2]

TinyTransformer | eliminate-identity | +0.4 [−0.7, 1.7] | +5.6 [−1.5, 11.5]

 | fold-constants | +32.8 [31.7, 33.9] | +20.4 [16.1, 25.4]

 | fuse-layer-norm | +2.2 [1.2, 3.1] | +9.3 [5.5, 13.2]

 | fuse-gelu | +1.9 [1.1, 2.9] | +5.9 [3.5, 10.0]

C. Dependence on the Number of Threads

Fig. 1 sums the cumulative contributions by structural class. From one to four threads, the fold-constants point estimate falls from 32.8% to 20.4% for TinyTransformer and from 39.3% to 36.7% for DistilBERT; the DistilBERT intervals overlap. The combined operator-removing point estimates rise from 1.4% to 9.7% for ResNet-18, from 2.9% to 9.2% for ResNet-50, from 4.1% to 15.3% for TinyTransformer, and from 12.7% to 47.9% for TinyCNN. These sums use the archived point estimates. Raw paired rounds were not archived, so a joint CI for each class sum or a direct test of its change across thread counts cannot be recovered from the CSVs alone.

Fig. 1. Sums of cumulative contributions for (a) fold-constants and (b) the operator-removing passes at one and four intra-operator threads, as a percentage of original latency. Point estimates are descriptive; individual-pass intervals appear in Table IV. The figure does not establish a continuous dependence on thread count.

GELU fusion in DistilBERT changes sign between the two configurations: −0.6% with one thread (CI [−1.1, −0.2]) and +4.0% with four (CI [1.8, 7.0]). A fused kernel can differ from the decomposed chain in vectorization, memory access and parallel scheduling. No operator profiles were archived, so the present results do not identify the mechanism of this reversal.

Four-thread intervals are wider, and several individual ResNet pass contributions include zero. The full-pipeline saving relative to the original ResNet-18 file is 1.3% (CI [0.0, 2.0]) at one thread and 8.8% (CI [4.6, 13.7]) at four. These within-configuration intervals support a gain at four threads; a denser thread grid and independent repetitions are needed to assess scaling and reproducibility.

D. Interactions Between Optimizations

Identity elimination illustrates why cumulative and leave-one-out contributions can differ (Table V). Its direct cumulative contribution is not always negligible: TinyCNN gains 3.1% with one thread (CI [1.6, 4.2]). In that model, the exporter deduplicates freshly initialized batch-normalization parameters using Identity nodes. Without eliminate-identity, neither of the two Conv–BN patterns is matched, which also prevents the subsequent Conv–ReLU fusions. Leaving out the pass loses 15.7% of original latency with one thread and 47.2% with four. In ResNet-18 and ResNet-50, three of 20 and two of 53 batch normalizations remain unfolded when the pass is omitted; the measured leave-one-out intervals include zero.

Table V

eliminate-identity: Cumulative vs. Leave-One-Out, % (95% CI)

Model | Δ, N = 1 | Λ, N = 1 | Δ, N = 4 | Λ, N = 4

ResNet-18 | -0.2 [-1.4, +0.7] | -0.4 [-1.3, +0.3] | -0.9 [-5.9, +5.2] | +5.9 [-0.7, +12.1]

ResNet-50 | +0.7 [-0.5, +1.7] | -0.1 [-1.2, +0.8] | -2.9 [-6.8, +0.5] | +3.7 [-2.2, +8.8]

TinyCNN | +3.1 [+1.6, +4.2] | +15.7 [+14.7, +16.8] | -0.7 [-6.9, +11.1] | +47.2 [+38.6, +54.0]

TinyTransformer | +0.4 [-0.7, +1.7] | invalid | +5.6 [-1.5, +11.5] | invalid

Some ablations expose a limitation of the optimizer's opset handling. In TinyTransformer without eliminate-identity, only one of eight LayerNorm decompositions is fused because the other parameters are hidden behind Identity nodes. Raising the default opset to 20 for Gelu leaves ReduceMean nodes with an axes attribute, which is invalid from opset 18 onward. Validation also fails when fuse-layer-norm is omitted in both transformer models. This is a dependency of the current implementation on complete fusion, not an inherent requirement that GELU and LayerNorm be fused together. General opset conversion or an opset-compatible replacement could avoid it. Invalid configurations cannot yield a latency contribution and are excluded from timing.

VII. Discussion

A. Recommendations

The results suggest the following.

For the tested transformer exports at one thread, first check whether weight transposes and other constant subexpressions remain at runtime. Constant folding provides the largest measured contribution in that setting. Measure fusions individually: the DistilBERT GELU fusion has a small negative contribution at one thread.

For multithreaded deployment, benchmark candidate fusions at the intended thread count. Their combined point estimates are larger at four threads in this study, but the two-point comparison does not establish that the benefit grows monotonically or transfers to other CPUs.

Include leave-one-out configurations when studying enabling passes. Cumulative attribution can underestimate their role, and a zero direct contribution does not imply that a pass is dispensable.

When a fusion requires a newer opset, convert and validate the remaining graph or use a replacement compatible with the original opset. Merely updating the model's opset number can invalidate unrelated operators.

B. Limitations

The study covers one reported CPU model in a virtual machine, one runtime, batch size 1, FP32, two thread counts and one fixed input per model. The archived CSVs omit raw rounds, affinity and an environment manifest; CIs therefore cannot resolve all questions about interference, temporal dependence or reproducibility. FusedConv is ORT-specific, and exporter folding was disabled. The round-trip control slows DistilBERT at one thread (speedup 0.966, CI [0.957, 0.975]). Import changes Constant nodes to initializers and export sorts nodes topologically, so the control is structurally different from the original. The cause of its slowdown is unresolved; cumulative effects are measured from this control, while end-to-end speedups use the original model. Memory use, task accuracy, energy and model-loading time were not measured. Invalid opset ablations further limit the available leave-one-out comparisons.

VIII. Conclusion

This paper compared six graph-level optimizations through cumulative and leave-one-out ablation at one and four CPU intra-operator threads. In the recorded configurations, constant folding provides the largest transformer contribution, up to 39.3% of original DistilBERT latency. Combined operator-removing point estimates are larger at four threads, and DistilBERT GELU fusion changes from a small slowdown to a gain. Identity elimination can enable later fusions despite a small direct contribution, while invalid ablations expose incomplete opset conversion in the implementation. The full pipeline reaches 1.73× speedup on DistilBERT. A first-order model provides a qualitative hypothesis for the observed differences. Denser thread measurements, independent repetitions, profiling and other processors are needed to establish their mechanisms and generality.

References

[1] T. Chen et al., “TVM: An automated end-to-end optimizing compiler for deep learning,” in Proc. 13th USENIX Symp. Operating Systems Design and Implementation (OSDI), 2018, pp. 578–594.

[2] Z. Jia, O. Padon, J. Thomas, T. Warszawski, M. Zaharia, and A. Aiken, “TASO: Optimizing deep learning computation with automatic generation of graph substitutions,” in Proc. 27th ACM Symp. Operating Systems Principles (SOSP), 2019, pp. 47–62.

[3] W. Niu, J. Guan, Y. Wang, G. Agrawal, and B. Ren, “DNNFusion: Accelerating deep neural networks execution with advanced operator fusion,” in Proc. 42nd ACM SIGPLAN Int. Conf. Programming Language Design and Implementation (PLDI), 2021, pp. 883–898.

[4] M. Li et al., “The deep learning compiler: A comprehensive survey,” IEEE Trans. Parallel Distrib. Syst., vol. 32, no. 3, pp. 708–727, 2021.

[5] ONNX Runtime developers, “Graph optimizations,” ONNX Runtime documentation. [Online]. Available: https://onnxruntime.ai/docs/performance/model-optimizations/graph-optimizations.html. Accessed: Nov. 1, 2026.

[6] ONNX contributors, “Open Neural Network Exchange (ONNX).” [Online]. Available: https://onnx.ai. Accessed: Nov. 1, 2026.

[7] M. Abadi et al., “TensorFlow: A system for large-scale machine learning,” in Proc. 12th USENIX Symp. Operating Systems Design and Implementation (OSDI), 2016, pp. 265–283.

[8] N. Rotem et al., “Glow: Graph lowering compiler techniques for neural networks,” arXiv:1805.00907, 2018.

[9] C. Lattner et al., “MLIR: A compiler infrastructure for the end of Moore’s law,” arXiv:2002.11054, 2020.

[10] S. Kulkarni and J. Cavazos, “Mitigating the compiler optimization phase-ordering problem using machine learning,” in Proc. ACM Int. Conf. Object Oriented Programming Systems Languages and Applications (OOPSLA), 2012, pp. 147–162.

[11] G. M. Amdahl, “Validity of the single processor approach to achieving large scale computing capabilities,” in Proc. AFIPS Spring Joint Computer Conf., 1967, pp. 483–485.

[12] S. Williams, A. Waterman, and D. Patterson, “Roofline: An insightful visual performance model for multicore architectures,” Commun. ACM, vol. 52, no. 4, pp. 65–76, 2009.

[13] S. Ioffe and C. Szegedy, “Batch normalization: Accelerating deep network training by reducing internal covariate shift,” in Proc. 32nd Int. Conf. Machine Learning (ICML), 2015, pp. 448–456.

[14] J. L. Ba, J. R. Kiros, and G. E. Hinton, “Layer normalization,” arXiv:1607.06450, 2016.

[15] D. Hendrycks and K. Gimpel, “Gaussian error linear units (GELUs),” arXiv:1606.08415, 2016.

[16] ONNX contributors, “ONNX version converter.” [Online]. Available: https://onnx.ai/onnx/repo-docs/VersionConverter.html. Accessed: Nov. 1, 2026.

[17] K. He, X. Zhang, S. Ren, and J. Sun, “Deep residual learning for image recognition,” in Proc. IEEE Conf. Computer Vision and Pattern Recognition (CVPR), 2016, pp. 770–778.

[18] V. Sanh, L. Debut, J. Chaumond, and T. Wolf, “DistilBERT, a distilled version of BERT: Smaller, faster, cheaper and lighter,” arXiv:1910.01108, 2019.

[19] A. Paszke et al., “PyTorch: An imperative style, high-performance deep learning library,” in Advances in Neural Information Processing Systems 32 (NeurIPS), 2019, pp. 8024–8035.

[20] ONNX Runtime developers, “Thread management.” [Online]. Available: https://onnxruntime.ai/docs/performance/tune-performance/threading.html. Accessed: Nov. 1, 2026.

[21] B. Efron and R. J. Tibshirani, An Introduction to the Bootstrap. New York, NY, USA: Chapman & Hall, 1993.
