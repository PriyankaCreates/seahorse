---
title: "Seahorse: a hippocampus-inspired episodic memory for continual learning under label noise"
author: 'Priyanka Banik`\\`{=latex} Birla Institute of Technology and Science, Pilani`\\`{=latex} <https://github.com/PriyankaCreates/seahorse>'
date: "30 December 2026"
abstract: |
  Neural networks trained on a sequence of tasks forget earlier ones. Complementary learning systems theory explains how the brain avoids this: a fast hippocampal store replays episodes to a slow neocortex, and individual memories are strengthened by successful recall or fade along a forgetting curve. I implement that life cycle in the episodic memory of a replay-based continual learner. Every stored example carries a stability that grows when the network recalls it during replay and shrinks when it fails; the stability drives an optional spaced-repetition replay schedule and a rule for what to forget when the memory is full. On five benchmarks (split MNIST, split Fashion-MNIST, permuted MNIST, split MNIST with 30% label noise, and split sequential MNIST on an LSTM), with 13 methods, 5 seeds and settings chosen on held-out validation data, the memory ties DER++ and class-balanced experience replay on clean streams and is far more robust on the noisy stream: 89.6% final accuracy against 77.3% for DER++ (p = 0.002), level with joint i.i.d. training. Ablations show that the gain comes entirely from recall-driven forgetting, which keeps the share of mislabelled examples in memory at 9% instead of the stream's 30%. The spaced-repetition schedule never helped.
---

# Motivation

Replay with a small episodic memory is among the most reliable defences against catastrophic forgetting (Rolnick et al., 2019; Chaudhry et al., 2019; Buzzega et al., 2020). Most replay methods treat the memory as a uniform sample of the past: reservoir sampling decides what enters, and replay draws uniformly. Memory research suggests a different picture. In complementary learning systems theory (McClelland et al., 1995; Kumaran et al., 2016) the hippocampus stores episodes quickly and replays them to the neocortex; memories that are reactivated and recalled stabilise, others decay (Ebbinghaus, 1885), and once the neocortex holds a memory the hippocampus no longer needs to. This note asks which parts of that life cycle improve an artificial continual learner.

# Method

**Stores and clocks.** The learner is a network (the "neocortex") plus a memory of M = 500 examples (the "hippocampus"). Time is counted in optimiser steps. Each trace i keeps its stability $S_i$, initialised to $S_0 = M/b$ (the mean gap between reviews when b = 32 traces are replayed uniformly per step), and the step $\tau_i$ of its last review. Its predicted retention is $R_i = \exp(-(t-\tau_i)/S_i)$.

**Recall and reinforcement.** At each step the network is trained on 32 new examples and 32 replayed traces. Every replayed trace is also a recall test: if the network classifies it correctly, $S_i \leftarrow 2S_i$; otherwise $S_i \leftarrow \max(1, S_i/2)$. Both update $\tau_i$.

**Scheduled replay (optional).** Replay samples traces without replacement with probability proportional to $1 - R_i + \epsilon$, so traces closest to being forgotten come first, as in spaced-repetition systems (Amiri et al., 2017).

**Controlled forgetting.** New examples are admitted by reservoir sampling, exactly as in ER, so every method sees the same number of new memories. When a new trace is admitted into a full memory, the victim comes from the class with the most traces. Three rules were compared: forget the *weakest* trace (lowest S), the most *consolidated* (highest S, the systems-consolidation analogy), and a *hybrid* that forgets a trace once it has failed recall three times in a row ($S \le S_0/8$) and otherwise the most consolidated one.

**Learners.** "Seahorse" adds this memory to ER (cross-entropy on replayed traces); "Seahorse + DER++" adds it to DER++ (Buzzega et al., 2020), which also matches stored logits.

**Tuning.** On a 10% validation split of each training set, with seeds 100 to 102, a grid over the forgetting rule, the stability growth factor (1.5, 2, 4) and $\epsilon$ (0.1, 1) was scored by mean accuracy on clean and 30%-noise split MNIST. The hybrid rule with growth 2 and $\epsilon = 1$ won (0.855 clean, 0.822 noisy). The best weak-only setting scored 0.816 / 0.812, the best consolidated-only 0.865 / 0.565. Online EWC's $\lambda$ was tuned the same way. Test sets were used once.

# Experimental setup

Five benchmarks, all with a single shared 10-way head, one pass over the stream and batch size 32: split MNIST and split Fashion-MNIST (5 two-class tasks, class-incremental); split MNIST with 10, 30 or 50% of training labels flipped to the other class of the same task; permuted MNIST (10 tasks of 10,000 images, domain-incremental); and split MNIST read row by row by a 128-unit LSTM. The MLP is 784-256-256-10 trained with SGD at 0.05; the LSTM uses Adam at $10^{-3}$. Baselines: fine-tuning, joint i.i.d. training, online EWC (Kirkpatrick et al., 2017; Schwarz et al., 2018), ER with a reservoir buffer, ER with a class-balanced buffer, and DER++ ($\alpha = 0.3$, $\beta = 1$). All replay methods store 500 examples and replay 32 per step. Every cell is 5 seeds; intervals are 95% t-intervals and comparisons are paired t-tests across seeds.

# Results

**Noisy stream.** With 30% label noise, Seahorse + DER++ ends at 89.6% [87.5, 91.6] against 77.3% [74.4, 80.1] for DER++ and 70.8% [64.1, 77.5] for ER; joint training on the same noisy data reaches 90.0%. Hippocampal replay without logit matching reaches 84.9%, +14.1 points over ER (p = 0.002). Forgetting falls from 21.5 to 7.2 points. At 10% noise the gain is smaller (90.4 vs 89.1 for DER++); at 50% noise, where within-task labels are uninformative, every method ends near 45%.

![Final accuracy against label-noise rate (left), and the share of mislabelled examples held in memory during training at 30% noise (right).](figures/headline.png)

**Why.** Matching each stored image to its source shows that ER's memory stays a copy of the stream (28% mislabelled at the end) while the hippocampal memory holds 9%. Networks fit clean labels before noisy ones (Arpit et al., 2017), so a mislabelled trace fails recall repeatedly, its stability collapses, and the hybrid rule forgets it.

**Clean streams.** Final accuracy (%) after the last task, 5 seeds:

| Benchmark | ER | ER bal. | DER++ | Seahorse | Seahorse + DER++ | Joint |
|---|---:|---:|---:|---:|---:|---:|
| Split MNIST | 85.1 | 86.3 | 90.5 | 86.3 | 90.9 | 93.5 |
| Split Fashion-MNIST | 76.5 | 76.7 | 79.1 | 77.5 | 79.5 | 81.8 |
| Permuted MNIST | 86.5 | 85.7 | 89.1 | 86.5 | 89.3 | 88.1 |
| Seq. MNIST (LSTM) | 89.3 | 88.7 | 89.6 | 89.3 | 90.9 | 95.6 |

The hippocampal memory ties its matched baseline everywhere; the only significant difference is +0.3 points over DER++ on permuted MNIST (p = 0.02). The same holds at memory sizes of 200, 1,000 and 2,000. Fine-tuning and online EWC end at 19 to 20% on every class-incremental benchmark: a plain LSTM remembers only its last task.

**Ablations.** Final accuracy (%) of Seahorse with one mechanism changed:

| Variant | Split MNIST | Fashion | 30% noise | Permuted | LSTM |
|---|---:|---:|---:|---:|---:|
| Full model | 86.3 | 77.5 | 84.9 | 86.5 | 89.3 |
| No replay schedule | 87.0 | 78.1 | 85.3 | 86.6 | 89.6 |
| No reinforcement | 86.3 | 77.3 | 73.7 | 86.4 | 89.5 |
| Forget at random | 86.3 | 77.8 | 70.1 | 86.5 | 88.2 |
| Forget weakest only | 82.0 | 73.4 | 83.3 | 85.0 | 84.3 |
| Forget consolidated only | 87.0 | 76.4 | 54.2 | 86.8 | 89.8 |

Three things stand out. The replay schedule never helps (removing it changes accuracy by $+0.1$ to $+0.7$ points, never significantly). Reinforcement matters only through forgetting: without it, stabilities never move and the noisy-stream gain disappears. And the two intuitive forgetting rules fail in opposite settings: forgetting the weakest traces discards hard but correct examples on clean streams ($-1.6$ to $-5.0$ points), while forgetting the consolidated ones lets mislabelled examples take over the memory under noise ($-30.7$ points). The hybrid rule, which forgets a weak trace only after repeated failures, retains the benefit of both rules.

# Discussion

The biological analogy identified a useful quantity, a per-memory strength driven by recall, but not every use of it helped. The choice of what to forget mattered more than the replay schedule: what stays in a 500-example memory has a large effect on a noisy stream, while the order in which those examples are replayed has none on these benchmarks. Validation chose a near-uniform schedule ($\epsilon = 1$), and sharper schedules scored lower, plausibly because they concentrate replay on the traces most likely to be mislabelled or atypical.

The resulting filter is inexpensive and does not reduce accuracy on clean data: it needs no extra network or forward passes, only three numbers per stored example. Purpose-built noisy-stream methods (SPR, Kim et al., 2021; CNLL, Karim et al., 2022) use self-supervised purification and were not reproduced here; a comparison at matched compute is left for future work.

**Limitations.** MNIST-scale data and small networks; symmetric within-task label noise only; one pass over each stream; online EWC was tuned on clean data and diverges under noise (9.4%). The model is inspired by hippocampal function, not fitted to neural or behavioural data.

# References {-}

Amiri, Miller and Savova (2017), EMNLP. Arpit et al. (2017), ICML. Buzzega et al. (2020), NeurIPS. Chaudhry et al. (2018), ECCV; (2019), arXiv:1902.10486. Ebbinghaus (1885). Karim et al. (2022), CVPR Workshops. Kim et al. (2021), ICCV. Kirkpatrick et al. (2017), PNAS. Kumaran, Hassabis and McClelland (2016), Trends in Cognitive Sciences. McClelland, McNaughton and O'Reilly (1995), Psychological Review. Rolnick et al. (2019), NeurIPS. Schwarz et al. (2018), ICML. Full list in the repository README.

Code, raw results and figures: this repository. Every number is reproduced by `make all`.
