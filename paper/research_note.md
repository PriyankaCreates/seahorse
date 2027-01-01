---
title: "Seahorse: a hippocampus-inspired episodic memory for continual learning under label noise"
author: 'Priyanka Banik`\\`{=latex} Birla Institute of Technology and Science, Pilani`\\`{=latex} <https://github.com/PriyankaCreates/seahorse>'
date: "31 December 2026"
abstract: |
  Neural networks trained on a sequence of tasks forget earlier ones. Complementary learning systems theory explains how the brain avoids this: a fast hippocampal store replays episodes to a slow neocortex, and individual memories are strengthened by successful recall or fade along a forgetting curve. I implement that life cycle in the episodic memory of a replay-based continual learner. Every stored example carries a stability that grows when the network recalls it during replay and shrinks when it fails; the stability drives an optional spaced-repetition replay schedule and a rule for what to forget when the memory is full. On five MNIST-scale benchmarks, with 13 methods, 5 seeds and settings chosen on held-out validation data, the memory ties DER++ and class-balanced experience replay on clean streams and is far more robust on a noisy stream: with 30% of labels flipped it lifts DER++ from 77.3% to 89.6% final accuracy (p = 0.002), level with joint training, by keeping the share of mislabelled examples in memory at 9% instead of 30%. On split CIFAR-10 trained with the human annotations of CIFAR-10N the gain is smaller, 3.7 points at 17% and 40% wrong labels over 10 paired seeds (p = 0.048 and 0.012). With the standard reduced ResNet-18 the gain does not carry over: Seahorse + DER++ is 4.5 points below DER++ on the original labels (p = 0.017) and 1 to 2 points below under noise, because the larger network recalls nearly every stored example and the forgetting rule rarely fires. On CIFAR-100N, where a small network reaches only 10 to 13% accuracy, there is no gain. Ablations show that the gain comes from recall-driven forgetting; the spaced-repetition schedule never helped. The rules for choosing what to keep from two noise-robust methods, SPR and CNLL, score lower than Seahorse on four noisy streams, significantly only on MNIST.
---

# Motivation

Replay with a small episodic memory is among the most reliable defences against catastrophic forgetting (Rolnick et al., 2019; Chaudhry et al., 2019; Buzzega et al., 2020). Most replay methods treat the memory as a uniform sample of the past: reservoir sampling decides what enters, and replay draws uniformly. Memory research suggests a different picture. In complementary learning systems theory (McClelland et al., 1995; Kumaran et al., 2016) the hippocampus stores episodes quickly and replays them to the neocortex; memories that are reactivated and recalled stabilise, others decay (Ebbinghaus, 1885), and once the neocortex holds a memory the hippocampus no longer needs to. This note asks which parts of that life cycle improve an artificial continual learner, and where the answer stops holding.

# Method

**Stores and clocks.** The learner is a network (the "neocortex") plus a memory of M examples (the "hippocampus"). Time is counted in optimiser steps. Each trace i keeps its stability $S_i$, initialised to $S_0 = M/b$ (the mean gap between reviews when b = 32 traces are replayed uniformly per step), and the step $\tau_i$ of its last review. Its predicted retention is $R_i = \exp(-(t-\tau_i)/S_i)$.

**Recall and reinforcement.** At each step the network is trained on 32 new examples and 32 replayed traces. Every replayed trace is also a recall test: if the network classifies it correctly, $S_i \leftarrow 2S_i$; otherwise $S_i \leftarrow \max(1, S_i/2)$. Both update $\tau_i$.

**Scheduled replay (optional).** Replay samples traces without replacement with probability proportional to $1 - R_i + \epsilon$, so traces closest to being forgotten come first, as in spaced-repetition systems (Amiri et al., 2017).

**Controlled forgetting.** New examples are admitted by reservoir sampling, exactly as in ER, so every method sees the same number of new memories. When a new trace is admitted into a full memory, the victim comes from the class with the most traces. Three rules were compared: forget the *weakest* trace (lowest S), the most *consolidated* (highest S, the systems-consolidation analogy), and a *hybrid* that forgets a trace once it has failed recall three times in a row ($S \le \max(1, S_0/8)$) and otherwise the most consolidated one.

**Learners.** "Seahorse" adds this memory to ER (cross-entropy on replayed traces); "Seahorse + DER++" adds it to DER++ (Buzzega et al., 2020), which also matches stored logits. The memory costs 24 bytes per stored example and no extra forward or backward passes, since the recall test reuses the replay forward pass.

**Tuning.** On a 10% validation split of each training set, with seeds 100 to 102, a grid over the forgetting rule, the stability growth factor (1.5, 2, 4) and $\epsilon$ (0.1, 1) was scored by mean accuracy on clean and 30%-noise split MNIST. The hybrid rule with growth 2 and $\epsilon = 1$ won (0.855 clean, 0.822 noisy). The best weak-only setting scored 0.816 / 0.812, the best consolidated-only 0.865 / 0.565. Online EWC's $\lambda$ was tuned the same way. These settings are used unchanged on every other benchmark, including CIFAR. Test sets were used once.

# Experimental setup

All streams use a single shared head, one pass and batch size 32. **MNIST scale:** split MNIST and split Fashion-MNIST (5 two-class tasks, class-incremental); split MNIST with 10, 30 or 50% of training labels flipped to the other class of the same task; permuted MNIST (10 tasks of 10,000 images, domain-incremental); and split MNIST read row by row by a 128-unit LSTM. The MLP is 784-256-256-10 trained with SGD at 0.05; the LSTM uses Adam at $10^{-3}$; memory 500. **Real label noise:** split CIFAR-10 trained on the human annotations of CIFAR-10N (Wei et al., 2022), with the original labels and the aggregate (9% wrong), one-annotator (17%) and worst (40%) label sets. Each task holds the images whose *annotated* label is in its pair, so a mislabelled image can belong to another task; test labels are CIFAR-10's own. A 4-layer CNN (0.6 M parameters, SGD at 0.03) and the reduced ResNet-18 of Lopez-Paz and Ranzato (2017) (1.1 M parameters); memory 1,000. Split CIFAR-100 (10 tasks of 10 classes) with the CIFAR-100N labels (40% wrong), CNN, memory 2,000. **Baselines:** fine-tuning, joint i.i.d. training on the same data, online EWC (Kirkpatrick et al., 2017; Schwarz et al., 2018), ER with a reservoir buffer, ER with a class-balanced buffer, and DER++ ($\alpha = 0.3$, $\beta = 1$). All replay methods share memory size, replay batch and network. Cells use 5 seeds (10 for DER++ and Seahorse + DER++ on CIFAR-10N with the CNN, 3 for the other CIFAR-10N baselines); intervals are 95% t-intervals and comparisons are paired t-tests across seeds.

# Results

**Noisy stream.** With 30% label noise on split MNIST, Seahorse + DER++ ends at 89.6% [87.5, 91.6] against 77.3% [74.4, 80.1] for DER++ and 70.8% [64.1, 77.5] for ER; joint training on the same noisy data reaches 90.0%. Seahorse without logit matching reaches 84.9%, +14.1 points over ER (p = 0.002). At 10% noise the gain is smaller (90.4 vs 89.1 for DER++); at 50% noise, where within-task labels are uninformative, every method ends near 45%.

![Final accuracy against label-noise rate (left), and the share of mislabelled examples held in memory during training at 30% noise (right).](figures/headline.png)

**Clean streams.** Final accuracy (%) after the last task, 5 seeds:

| Benchmark | ER | ER bal. | DER++ | Seahorse | Seahorse + DER++ | Joint |
|---|---:|---:|---:|---:|---:|---:|
| Split MNIST | 85.1 | 86.3 | 90.5 | 86.3 | 90.9 | 93.5 |
| Split Fashion-MNIST | 76.5 | 76.7 | 79.1 | 77.5 | 79.5 | 81.8 |
| Permuted MNIST | 86.5 | 85.7 | 89.1 | 86.5 | 89.3 | 88.1 |
| Seq. MNIST (LSTM) | 89.3 | 88.7 | 89.6 | 89.3 | 90.9 | 95.6 |

The hippocampal memory ties its matched baseline everywhere; the only significant difference is +0.3 points over DER++ on permuted MNIST (p = 0.02). The same holds at memory sizes of 200, 1,000 and 2,000. Fine-tuning and online EWC end at 19 to 20% on every class-incremental benchmark.

**Ablations on MNIST.** Final accuracy (%) of Seahorse with one mechanism changed:

| Variant | Split MNIST | Fashion | 30% noise | Permuted | LSTM |
|---|---:|---:|---:|---:|---:|
| Full model | 86.3 | 77.5 | 84.9 | 86.5 | 89.3 |
| No replay schedule | 87.0 | 78.1 | 85.3 | 86.6 | 89.6 |
| No reinforcement | 86.3 | 77.3 | 73.7 | 86.4 | 89.5 |
| Forget at random | 86.3 | 77.8 | 70.1 | 86.5 | 88.2 |
| Forget weakest only | 82.0 | 73.4 | 83.3 | 85.0 | 84.3 |
| Forget consolidated only | 87.0 | 76.4 | 54.2 | 86.8 | 89.8 |

The replay schedule never helps. Reinforcement matters only through forgetting: without it, stabilities never move and the noisy-stream gain disappears. The two intuitive forgetting rules fail in opposite settings: forgetting the weakest traces discards hard but correct examples on clean streams ($-1.6$ to $-5.0$ points), while forgetting the consolidated ones lets mislabelled examples take over the memory under noise ($-30.7$ points).

**Real human label noise (CIFAR-10N).** Final accuracy (%), CNN; DER++ and Seahorse + DER++ over 10 seeds, the others over 3:

| Labels (wrong) | ER | DER++ | Seahorse | Seahorse + DER++ | Difference (p) |
|---|---:|---:|---:|---:|---:|
| Original (0%) | 34.2 | 44.4 | 41.3 | 44.6 | +0.2 (0.85) |
| Aggregate (9%) | 35.9 | 40.3 | 37.9 | 42.6 | +2.3 (0.10) |
| One annotator (17%) | 31.3 | 37.5 | 33.6 | 41.2 | +3.7 (0.048) |
| Worst (40%) | 29.0 | 31.4 | 29.3 | 35.1 | +3.7 (0.012) |

The direction of the MNIST result holds, at about a third of its size. Seahorse + DER++ is ahead on 7, 7 and 8 of 10 seeds on the three noisy sets; with a Holm correction across the four label sets only the 40% result remains significant. Plain Seahorse shows no consistent gain over ER.

**Reduced ResNet-18 on CIFAR-10N.** Final accuracy (%), 5 seeds, same streams and memory, settings unchanged:

| Labels (wrong) | DER++ | Seahorse + DER++ | Difference (p) |
|---|---:|---:|---:|
| Original (0%) | 47.2 | 42.7 | $-4.5$ (0.017) |
| One annotator (17%) | 34.5 | 32.7 | $-1.9$ (0.30) |
| Worst (40%) | 27.8 | 26.6 | $-1.2$ (0.64) |

With the standard backbone the result reverses. Seahorse + DER++ is below DER++ on every label set, significantly on the original labels (all 5 seeds), and its memory ends with more wrong labels, not fewer (21.4% against 16.3% with one annotator's labels, 44.8% against 40.3% on the worst labels). The failed-recall rule still removes mostly mislabelled examples (59% and 77%), but it accounts for only 8 to 12% of all forgetting, against 39 to 48% with the CNN: the larger network appears to recall almost every stored example after a few reviews, wrong labels included. Nearly all forgetting then goes through the fallback, which removes the most consolidated trace of the largest class; with this network that is mostly a correctly labelled example it has already learned. On the original labels the fallback also removes examples of the earliest tasks that still need replay, and first-task accuracy ends at 20.7% against 36.3% for DER++.

**Why it helps: what the memory forgets.** Tagging every stored image with whether its label is wrong (used only for analysis) shows what each forgetting rule removes. On MNIST at 30% noise, 96 to 97% of the images removed after three failed recalls are mislabelled, and the memory ends 8 to 9% mislabelled against 28 to 30% for ER and DER++. On CIFAR-10N the rule is much less precise: 32% (one annotator) and 59% (worst labels) of its removals are mislabelled, against 17% and 40% in the stream. The final memory is still cleaner than DER++'s (12.8% against 16.1%, and 31.0% against 40.0%). A plausible reading is that a CNN fits a believable human mistake more easily than a random flip, so such an image fails recall less often.

![Share of mislabelled images in memory, and the share of failed-recall removals that are mislabelled.](figures/forgetting.png)

**Ablations on CIFAR-10N.** Removing reinforcement costs 3.7 points with one annotator's labels and 6.4 on the worst labels; removing controlled forgetting costs 4.7 and 4.6 (all p < 0.05, 5 seeds). The replay schedule again does not matter (1.3 and 1.7 points, not significant). Forgetting only the most consolidated traces is the worst choice, by about 10 points. On a single CPU thread Seahorse + DER++ takes 346 s per CIFAR run against 345 s for DER++.

**Against noise-robust buffer purification.** SPR (Kim et al., 2021) and CNLL (Karim et al., 2022) clean the stored set: SPR keeps the images most central to their class in feature space, CNLL the images with the smallest loss. Both also add a self- or semi-supervised training stage that is out of reach on a CPU, so only their purification rules were run, on top of DER++ with the same network, memory and budget. Final accuracy (%), 5 seeds; the last column is Seahorse + DER++ minus the better of the two rules, and the Fashion-MNIST stream has 30% of labels swapped between similar classes:

| Stream | DER++ | SPR | CNLL | Seahorse + DER++ | Gain (p) |
|---|---:|---:|---:|---:|---:|
| MNIST, 30% flips | 77.3 | 79.0 | 82.2 | 89.6 | +7.3 (< 0.001) |
| Fashion, similar classes | 68.1 | 65.8 | 65.5 | 68.5 | +2.7 (0.60) |
| CIFAR-10N, one annot. | 36.7 | 40.7 | 39.5 | 41.7 | +1.0 (0.41) |
| CIFAR-10N, worst | 31.7 | 32.6 | 34.1 | 36.2 | +2.1 (0.33) |

Seahorse + DER++ has the highest mean on all four streams, significantly only on MNIST. On CIFAR-10N the purification rules end with cleaner memories (7 to 9% mislabelled against 13% with one annotator's labels) yet score lower, plausibly because they also discard correct but hard images, which Seahorse keeps as long as they are eventually recalled.

**Harder streams.** When wrong labels go to a similar class rather than a random one, the gain survives on MNIST (+5.9 points over DER++, p < 0.001) but disappears on Fashion-MNIST, where shirts and T-shirts really do look alike (+0.4 at 30%, $-1.6$ at 45%, not significant). On 20-task streams in which every class comes back several times, the gain under 30% noise grows to 11.3 points on MNIST and 7.3 on Fashion-MNIST, and the clean recurring streams are a tie.

**Sensitivity.** With Seahorse + DER++ on split MNIST, accuracy stays within about a point of the tuned value for growth factors from 1.25 to 4, stability cuts from 0.25 to 0.75 and forgetting after 2 to 5 failed recalls, clean or noisy. Forgetting after a single failed recall costs 2.5 points under noise, and a sharp replay schedule ($\epsilon$ = 0.1 or 0.3) 2.5 to 3. This sweep found a bug, since fixed: the failing threshold could drop below the stability floor of 1, which silently switched forgetting off for a memory of 200 images. The fix changes none of the tuned results.

**CIFAR-100N.** On split CIFAR-100 with CIFAR-100N labels, Seahorse + DER++ is 0.2 points above DER++ (10.5% against 10.3%, p = 0.31), and 0.8 above on the original labels (13.0% against 12.2%, p = 0.23). Its memory ends slightly cleaner (35% mislabelled against 40%). Every method, joint training included, stays between 10 and 13%, so this network and budget learn too little for recall to separate correct from wrong labels.

# Discussion

The biological analogy identified a useful quantity, a per-memory strength driven by recall, but not every use of it helped. The choice of what to forget mattered more than the replay schedule: what stays in a small memory has a large effect on a noisy stream, while the order in which it is replayed had none on any benchmark here. Validation chose a near-uniform schedule ($\epsilon = 1$), and sharper schedules scored lower, plausibly because they concentrate replay on the traces most likely to be mislabelled or atypical.

The resulting filter is cheap and does not reduce accuracy on clean data. Its strength depends on how well the network can tell a wrong label from a hard one. With random flips on MNIST almost everything it forgets is mislabelled and the gain is 12 points; with plausible human mistakes on CIFAR-10 it is far less precise and the gain is 3.7; when wrong labels are near-duplicates of the right class, or when the network learns so little that it fails on everything (CIFAR-100 with a small CNN in one pass), the gain disappears. The ResNet-18 result shows the opposite failure: a network that memorises quickly passes recall on nearly everything, the failure signal goes quiet, and the fallback rule of forgetting the most consolidated trace then does harm. Together these results suggest that recall-driven forgetting helps only while the network fits clean labels well before noisy ones.

**Limitations.** The gain does not carry over to the reduced ResNet-18 with the settings tuned on MNIST, which is the most serious limitation found. Small networks and one pass over each stream, so that the whole study runs on a CPU. The CIFAR-10N gains are modest and only the worst-label result survives a multiple-comparison correction. SPR and CNLL were compared through their purification rules only, without their extra training stages, so the full methods may do better. Settings were tuned on MNIST and transferred unchanged; tuning on CIFAR might change the picture in either direction. Online EWC was tuned on clean data and diverges under noise (9.4%). The model is inspired by hippocampal function, not fitted to neural or behavioural data.

# References {-}

Amiri, Miller and Savova (2017), EMNLP. Arpit et al. (2017), ICML. Buzzega et al. (2020), NeurIPS. Chaudhry et al. (2018), ECCV; (2019), arXiv:1902.10486. Ebbinghaus (1885). Karim et al. (2022), CVPR Workshops. Kim et al. (2021), ICCV. Kirkpatrick et al. (2017), PNAS. Kumaran, Hassabis and McClelland (2016), Trends in Cognitive Sciences. Lopez-Paz and Ranzato (2017), NeurIPS. McClelland, McNaughton and O'Reilly (1995), Psychological Review. Rolnick et al. (2019), NeurIPS. Schwarz et al. (2018), ICML. Wei et al. (2022), ICLR. Full list in the repository README.

Code, raw results and figures: this repository. Every number is rebuilt from the saved runs by `make tables`, and from scratch by `make reproduce`.
