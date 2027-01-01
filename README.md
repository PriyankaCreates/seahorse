# Seahorse

*Hippocampus-inspired continual learning that forgets bad memories. (Hippocampus is Greek for seahorse, after the shape of the brain region.)*

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/PriyankaCreates/seahorse/blob/main/notebooks/seahorse_demo.ipynb) ![Tests](https://img.shields.io/badge/tests-22%20passing-brightgreen) ![Data](https://img.shields.io/badge/data-MNIST%20%7C%20Fashion--MNIST%20%7C%20CIFAR--10N%20%7C%20CIFAR--100N-blue) ![License](https://img.shields.io/badge/license-MIT-lightgrey)

**A neural network with a hippocampus. A small episodic memory sits beside the network, gives every stored experience a memory strength that grows when the network recalls it and shrinks when it fails, and uses that strength to decide what to forget. I tested it against strong continual-learning baselines on five benchmarks plus real human label noise (CIFAR-10N and CIFAR-100N), with ablations of every mechanism, and report where it stops working.**

![On a clean stream the hippocampal memory matches DER++. When 30% of training labels are wrong it keeps accuracy at 90%, 12 points above DER++, because it forgets the memories the network can never recall and keeps the mislabelled share of its memory near 9% instead of 30%.](figures/headline.png)

**Try it:** the [Colab demo](https://colab.research.google.com/github/PriyankaCreates/seahorse/blob/main/notebooks/seahorse_demo.ipynb) trains ER, DER++ and Seahorse on a noisy stream on a free CPU runtime in a few minutes, and shows what each memory keeps.

## Headline findings

1. **Selective forgetting is what pays off, and it pays off most on a messy stream.** When 30% of training labels are wrong, the hippocampal memory added to DER++ reaches **89.6%** final accuracy on split MNIST against **77.3%** for DER++ (+12.3 points, p = 0.002 over 5 paired seeds) and 70.8% for experience replay (ER). That is level with joint i.i.d. training on the same noisy data (90.0%). The plain hippocampal replay version beats ER by 14.1 points. The reason is visible in the memory itself: ER's memory is 28% mislabelled, a copy of the stream; the hippocampal memory is 9%.
2. **On clean streams it ties the strongest baseline, it does not beat it.** Seahorse + DER++ vs DER++: split MNIST 90.9 vs 90.5, split Fashion-MNIST 79.5 vs 79.1, sequential MNIST on an LSTM 90.9 vs 89.6 (none significant), permuted MNIST 89.3 vs 89.1 (+0.3, p = 0.02). With plain replay, the hippocampal memory matches a class-balanced ER buffer to within a point. Across 200 to 2,000 stored images the picture holds.
3. **Which memories to forget is the whole question, and the two obvious answers each fail somewhere.** Forgetting the *weakest* traces (the ones the network keeps getting wrong) costs 1.6 to 5 points on clean streams, because it throws away the hard but correct examples. Forgetting the most *consolidated* traces (the ones the network already knows, the way memories leave the hippocampus once the neocortex has them) is fine on clean streams but collapses to 54% under label noise, because the memory fills up with mislabelled images. The rule picked on validation data does both: it forgets a trace once it has failed recall three times running, and otherwise forgets the most consolidated one.
4. **What did not work: the spaced-repetition replay schedule.** Replaying the traces closest to being forgotten (Ebbinghaus-style) made no measurable difference in any benchmark (removing it changes accuracy by +0.1 to +0.7 points, never significant). Reinforcement matters only because it feeds the forgetting rule: take it away and the noisy-stream gain disappears (-11.2 points).
5. **On real human label noise the gain holds with a small CNN, smaller.** On split CIFAR-10 trained with CIFAR-10N's human annotations and a 4-layer CNN, Seahorse + DER++ beats DER++ by 3.7 points both when one annotator's labels are used (17% wrong; 41.2% vs 37.5%, p = 0.048) and on the worst label set (40% wrong; 35.1% vs 31.4%, p = 0.012), on 7 and 8 of 10 paired seeds. Only the worst-label result survives a Holm correction for the four label sets. With 9% wrong labels the gap is +2.3 (p = 0.10) and on the original labels the two tie. Plain Seahorse shows no clear gain over ER on CIFAR-10N.
6. **It breaks on a larger network and on CIFAR-100N.** With the standard reduced ResNet-18 on CIFAR-10N, Seahorse + DER++ is 4.5 points below DER++ on the original labels (p = 0.017) and 1 to 2 points below with noise. Only 8 to 12% of its forgetting goes through the failed-recall rule, because the larger network appears to recall almost every stored image, so the fallback rule removes well-learned correct images instead. On CIFAR-100N every method stays at 10 to 13% and there is no gain.
7. **Against plain recurrent networks the gap is large, as expected.** An LSTM that reads MNIST row by row and learns five tasks in sequence ends at 19.8% (it remembers only the last task); with the hippocampal memory it ends at 89.3 to 90.9%. Online EWC does not help in the class-incremental setting (20.0%), in line with published results.

All numbers come from code in this repo: 13 methods x 5 benchmarks x 5 seeds, settings chosen on a held-out validation split with separate seeds, test sets touched once. See [Limitations](#limitations-and-where-it-breaks).

## The idea

Deep networks trained on one task after another overwrite what they learned before (catastrophic forgetting; McCloskey and Cohen, 1989). The brain's answer, in complementary learning systems theory (McClelland, McNaughton and O'Reilly, 1995; Kumaran, Hassabis and McClelland, 2016), is two systems: a fast hippocampus that stores specific episodes, and a slow neocortex that learns general structure by having those episodes replayed to it. Not every episode survives. Memories that are recalled and reinforced stabilise; the rest fade along a forgetting curve (Ebbinghaus, 1885).

This repo turns that into an algorithm and tests whether each piece earns its place.

| Brain | This model |
|---|---|
| Neocortex: slow, general learner | The network being trained (an MLP, or an LSTM that reads images row by row) |
| Hippocampus: fast episodic store | A memory of 500 past examples, each with a *stability* S and the time of its last review |
| Forgetting curve | Predicted retention R = exp(-(now - last review) / S) |
| Reactivation and replay | Each training step replays 32 stored examples alongside 32 new ones |
| Reinforcement through successful recall | Each replay is a recall test: correct recall multiplies S by 2, a failure halves it |
| Spaced repetition | Optional: replay the traces with the lowest predicted retention first |
| Selective forgetting | When the memory is full, forget a trace that has failed recall 3 times running; if none, the most consolidated trace in the largest class |

Every method admits new examples by reservoir sampling, so they all see the same number of new memories and differ only in what they replay and what they forget. The memory size, replay batch and network are identical for every replay method.

### Related work and what is new here

- **Replay with a small episodic memory** (ER: Rolnick et al., 2019; Chaudhry et al., 2019) and **DER++** (Buzzega et al., 2020), which also replays stored logits, are the baselines here, and DER++ is among the strongest simple methods on these benchmarks.
- **Brain-inspired replay and complementary learning systems:** generative and brain-inspired replay (Shin et al., 2017; van de Ven, Siegelmann and Tolias, 2020), REMIND (Hayes et al., 2020) and CLS-ER (Arani, Sarfraz and Zonooz, 2022), which keeps fast and slow copies of the network itself. Those papers model the hippocampus as a store or a second network; this repo models the *life cycle of individual memories* inside the store.
- **Choosing what to replay or store:** MIR (Aljundi et al., 2019a) replays the samples most hurt by the next update; GSS (Aljundi et al., 2019b) stores gradient-diverse samples; CORE (Zhang et al., 2024) sizes each task's share of the buffer by how fast it is forgotten.
- **Forgetting curves and spaced repetition in training:** Amiri, Miller and Savova (2017) schedule training examples with Leitner queues; FOREVER (Feng et al., 2026) times replay for language models by an Ebbinghaus-style schedule. Here the schedule is tested in isolation, and it did not help.
- **Noisy streams:** SPR (Kim et al., 2021) and CNLL (Karim et al., 2022) purify noisy continual-learning buffers with self-supervised learning. Their full training is not reproduced here; their buffer purification rules are compared in section 10. The filtering in this repo comes for free from recall tracking and relies on the fact that networks fit clean labels before memorising noisy ones (Arpit et al., 2017).
- **Regularisation:** EWC (Kirkpatrick et al., 2017), in its online form (Schwarz et al., 2018), is the regularisation baseline.

**The contribution** is a controlled answer to one question: *if each memory carries a strength that is reinforced by successful recall and decays with time, which uses of that strength help a continual learner?* Answer: using it to decide what to forget helps a lot when the stream is noisy and costs nothing when it is clean; using it to schedule replay does not help.

## Setup

- **Benchmarks** (one shared 10-way output head, no task labels at test time, a single pass over the stream, batch 32):
  - *Split MNIST* and *split Fashion-MNIST*: five tasks of two classes each, class-incremental.
  - *Split MNIST with label noise*: the same stream with 10, 30 or 50% of training labels flipped to the other class of the same task. Test labels are clean.
  - *Permuted MNIST*: ten tasks, each a fixed pixel shuffle, 10,000 training images per task, domain-incremental.
  - *Split sequential MNIST*: split MNIST read one row per time step by an LSTM (128 units), the recurrent-network benchmark.
- **Networks:** MLP 784-256-256-10 (SGD, learning rate 0.05) and LSTM-128 (Adam, 1e-3), fixed before any results were seen.
- **Methods:** fine-tuning (lower bound), joint i.i.d. training over all tasks (upper bound), online EWC, ER with a reservoir buffer, ER with a class-balanced buffer, DER++ (alpha 0.3, beta 1), and the hippocampal memory added to ER and to DER++. All replay methods store 500 examples and replay 32 per step.
- **Tuning:** [`scripts/tune.py`](scripts/tune.py) holds out 10% of each training set and uses seeds 100 to 102. It picked the forgetting rule, stability growth and schedule floor for the hippocampal memory (scored on clean and 30%-noise split MNIST together, so one setting has to work on both) and EWC's lambda. The full grid is in [`results/tuning.json`](results/tuning.json).
- **Statistics:** 5 seeds per cell. Brackets are 95% confidence intervals across seeds; p-values are paired t-tests on the same seeds (same data order and initialisation).

## Results

Final accuracy is the mean test accuracy over all tasks after the last one. Forgetting is the average drop from each task's best accuracy to its final accuracy (Chaudhry et al., 2018).

### 1. Split MNIST with 30% label noise

| Method | Final accuracy (%) | Forgetting (pts) | vs ER | vs DER++ |
|---|---:|---:|---:|---:|
| Fine-tuning | 18.6 [17.0, 20.2] | 93.9 [89.4, 98.4] | -52.2 (p=0.000) | -58.7 (p=0.000) |
| Online EWC | 9.4 [8.9, 10.0] | 28.1 [0.3, 56.0] | -61.3 (p=0.000) | -67.8 (p=0.000) |
| ER (reservoir) | 70.8 [64.1, 77.5] | 26.0 [21.3, 30.8] |  | -6.5 (p=0.087) |
| ER (balanced) | 72.0 [70.1, 73.9] | 25.0 [18.1, 31.9] | +1.2 (p=0.624) | -5.3 (p=0.017) |
| DER++ | 77.3 [74.4, 80.1] | 21.5 [17.9, 25.0] | +6.5 (p=0.087) |  |
| **Seahorse** | 84.9 [83.4, 86.3] | 10.0 [6.5, 13.5] | +14.1 (p=0.002) | +7.6 (p=0.004) |
| **Seahorse + DER++** | 89.6 [87.5, 91.6] | 7.2 [4.5, 9.8] | +18.8 (p=0.001) | +12.3 (p=0.002) |
| Joint (upper bound) | 90.0 [84.2, 95.8] |  |  |  |
### 2. Clean benchmarks

**Split MNIST**

| Method | Final accuracy (%) | Forgetting (pts) | vs ER | vs DER++ |
|---|---:|---:|---:|---:|
| Fine-tuning | 19.2 [18.5, 19.9] | 99.0 [98.7, 99.2] | -65.9 (p=0.000) | -71.3 (p=0.000) |
| Online EWC | 19.0 [18.1, 20.0] | 98.9 [98.7, 99.2] | -66.1 (p=0.000) | -71.5 (p=0.000) |
| ER (reservoir) | 85.1 [83.3, 87.0] | 15.8 [13.8, 17.8] |  | -5.4 (p=0.000) |
| ER (balanced) | 86.3 [84.3, 88.2] | 14.2 [11.9, 16.5] | +1.1 (p=0.031) | -4.2 (p=0.001) |
| DER++ | 90.5 [89.3, 91.7] | 8.7 [7.5, 9.8] | +5.4 (p=0.000) |  |
| **Seahorse** | 86.3 [84.6, 88.0] | 14.0 [12.4, 15.7] | +1.2 (p=0.023) | -4.2 (p=0.000) |
| **Seahorse + DER++** | 90.9 [89.8, 91.9] | 8.3 [7.1, 9.4] | +5.7 (p=0.000) | +0.3 (p=0.271) |
| Joint (upper bound) | 93.5 [93.0, 94.0] |  |  |  |
**Split Fashion-MNIST**

| Method | Final accuracy (%) | Forgetting (pts) | vs ER | vs DER++ |
|---|---:|---:|---:|---:|
| Fine-tuning | 19.9 [19.9, 20.0] | 98.5 [98.2, 98.8] | -56.6 (p=0.000) | -59.1 (p=0.000) |
| Online EWC | 19.9 [19.9, 20.0] | 98.5 [98.2, 98.7] | -56.6 (p=0.000) | -59.1 (p=0.000) |
| ER (reservoir) | 76.5 [74.3, 78.7] | 24.7 [21.9, 27.6] |  | -2.6 (p=0.044) |
| ER (balanced) | 76.7 [75.0, 78.4] | 24.6 [21.8, 27.4] | +0.2 (p=0.847) | -2.4 (p=0.059) |
| DER++ | 79.1 [77.2, 81.0] | 19.8 [17.4, 22.1] | +2.6 (p=0.044) |  |
| **Seahorse** | 77.5 [76.9, 78.1] | 24.0 [22.8, 25.1] | +1.0 (p=0.292) | -1.6 (p=0.044) |
| **Seahorse + DER++** | 79.5 [78.4, 80.6] | 18.9 [16.3, 21.5] | +3.0 (p=0.006) | +0.4 (p=0.398) |
| Joint (upper bound) | 81.8 [79.7, 84.0] |  |  |  |
**Permuted MNIST (10 tasks)**

| Method | Final accuracy (%) | Forgetting (pts) | vs ER | vs DER++ |
|---|---:|---:|---:|---:|
| Fine-tuning | 73.1 [72.0, 74.2] | 17.6 [16.5, 18.8] | -13.4 (p=0.000) | -16.0 (p=0.000) |
| Online EWC | 77.5 [75.5, 79.4] | 11.2 [9.5, 13.0] | -9.0 (p=0.000) | -11.6 (p=0.000) |
| ER (reservoir) | 86.5 [86.2, 86.8] | 4.5 [4.2, 4.8] |  | -2.6 (p=0.000) |
| ER (balanced) | 85.7 [84.6, 86.8] | 5.3 [4.0, 6.5] | -0.8 (p=0.093) | -3.3 (p=0.001) |
| DER++ | 89.1 [88.9, 89.2] | 2.1 [2.0, 2.2] | +2.6 (p=0.000) |  |
| **Seahorse** | 86.5 [86.2, 86.9] | 4.6 [4.3, 4.9] | +0.1 (p=0.508) | -2.5 (p=0.000) |
| **Seahorse + DER++** | 89.3 [89.1, 89.5] | 1.6 [1.5, 1.8] | +2.9 (p=0.000) | +0.3 (p=0.019) |
| Joint (upper bound) | 88.1 [87.3, 88.9] |  |  |  |
On permuted MNIST the replay methods finish above joint training, because in a single pass they make two gradient updates per step (new and replayed data) against joint training's one.

**Split sequential MNIST on an LSTM**

| Method | Final accuracy (%) | Forgetting (pts) | vs ER | vs DER++ |
|---|---:|---:|---:|---:|
| Fine-tuning | 19.8 [19.2, 20.4] | 97.8 [96.6, 99.0] | -69.5 (p=0.000) | -69.8 (p=0.000) |
| Online EWC | 20.0 [18.9, 21.2] | 97.8 [96.0, 99.7] | -69.3 (p=0.000) | -69.6 (p=0.000) |
| ER (reservoir) | 89.3 [88.1, 90.6] | 10.9 [9.2, 12.6] |  | -0.3 (p=0.467) |
| ER (balanced) | 88.7 [86.6, 90.7] | 11.1 [8.1, 14.2] | -0.6 (p=0.438) | -0.9 (p=0.312) |
| DER++ | 89.6 [87.8, 91.4] | 10.8 [8.2, 13.5] | +0.3 (p=0.467) |  |
| **Seahorse** | 89.3 [87.8, 90.8] | 10.8 [9.4, 12.3] | -0.1 (p=0.954) | -0.4 (p=0.737) |
| **Seahorse + DER++** | 90.9 [89.1, 92.7] | 9.0 [6.7, 11.3] | +1.6 (p=0.141) | +1.3 (p=0.227) |
| Joint (upper bound) | 95.6 [95.3, 95.9] |  |  |  |
![Final accuracy on all five benchmarks](figures/benchmarks.png)

### 3. Ablations: which mechanism does the work?

Each row removes or swaps one mechanism of the hippocampal replay model. Final accuracy, %, mean of 5 seeds; full tables with intervals and p-values are in [`results/tables`](results/tables).

| Variant | Split MNIST | Split Fashion | 30% noise | Permuted | Sequential (LSTM) |
|---|---:|---:|---:|---:|---:|
| **Full model** | 86.3 | 77.5 | 84.9 | 86.5 | 89.3 |
| without the spaced-repetition schedule | 87.0 | 78.1 | 85.3 | 86.6 | 89.6 |
| without reinforcement (stability never changes) | 86.3 | 77.3 | 73.7 | 86.4 | 89.5 |
| without the forgetting rule (forget at random) | 86.3 | 77.8 | 70.1 | 86.5 | 88.2 |
| forget the weakest traces only | 82.0 | 73.4 | 83.3 | 85.0 | 84.3 |
| forget the most consolidated traces only | 87.0 | 76.4 | 54.2 | 86.8 | 89.8 |
| class-balanced ER (no hippocampal mechanism) | 86.3 | 76.7 | 72.0 | 85.7 | 88.7 |

The spaced-repetition schedule never matters. On clean streams no single mechanism matters either, as long as the forgetting rule is not "forget the weakest". Under label noise, reinforcement and the forgetting rule are both essential: they are what lets the memory notice that a trace keeps failing recall.

![What the memory keeps](figures/memory_contents.png)

### 4. More label noise, and other memory sizes

| Method | 0% noise | 10% noise | 30% noise | 50% noise |
|---|---:|---:|---:|---:|
| ER (reservoir) | 85.1 [83.3, 87.0] | 82.7 [80.6, 84.7] | 70.8 [64.1, 77.5] | 44.6 [40.1, 49.0] |
| ER (balanced) | 86.3 [84.3, 88.2] | 83.8 [81.2, 86.3] | 72.0 [70.1, 73.9] | 40.6 [37.7, 43.4] |
| DER++ | 90.5 [89.3, 91.7] | 89.1 [88.6, 89.6] | 77.3 [74.4, 80.1] | 45.9 [40.9, 51.0] |
| Seahorse | 86.3 [84.6, 88.0] | 86.7 [85.2, 88.2] | 84.9 [83.4, 86.3] | 44.1 [26.2, 61.9] |
| Seahorse + DER++ | 90.9 [89.8, 91.9] | 90.4 [89.7, 91.1] | 89.6 [87.5, 91.6] | 44.8 [39.8, 49.8] |
At 50% noise the labels inside each task carry no information about which of its two classes an image belongs to, so no method can learn the tasks and all of them end near 45%. The hippocampal memory has nothing to filter there and its runs vary widely.

**Memory size, split MNIST**

| Method | 200 traces | 500 traces | 1000 traces | 2000 traces |
|---|---:|---:|---:|---:|
| ER (reservoir) | 76.9 [73.9, 80.0] | 85.1 [83.3, 87.0] | 88.5 [87.4, 89.5] | 90.6 [89.1, 92.1] |
| ER (balanced) | 78.5 [75.3, 81.6] | 86.3 [84.3, 88.2] | 87.7 [85.5, 89.9] | 90.8 [89.5, 92.0] |
| DER++ | 86.4 [85.3, 87.4] | 90.5 [89.3, 91.7] | 91.9 [91.2, 92.7] | 92.9 [92.4, 93.4] |
| Seahorse | 78.6 [75.7, 81.5] | 86.3 [84.6, 88.0] | 89.2 [88.3, 90.1] | 91.0 [89.6, 92.3] |
| Seahorse + DER++ | 87.4 [86.4, 88.4] | 90.9 [89.8, 91.9] | 91.9 [91.0, 92.8] | 92.6 [91.7, 93.6] |
**Memory size, split Fashion-MNIST**

| Method | 200 traces | 500 traces | 1000 traces | 2000 traces |
|---|---:|---:|---:|---:|
| ER (reservoir) | 72.7 [71.1, 74.4] | 76.5 [74.3, 78.7] | 79.7 [78.4, 81.0] | 80.7 [79.8, 81.7] |
| ER (balanced) | 73.8 [72.9, 74.6] | 76.7 [75.0, 78.4] | 79.1 [77.0, 81.2] | 80.8 [79.6, 82.0] |
| DER++ | 76.9 [75.7, 78.1] | 79.1 [77.2, 81.0] | 81.0 [79.9, 82.0] | 81.7 [80.7, 82.7] |
| Seahorse | 73.0 [71.4, 74.7] | 77.5 [76.9, 78.1] | 79.1 [78.5, 79.7] | 79.9 [79.3, 80.6] |
| Seahorse + DER++ | 76.8 [76.1, 77.4] | 79.5 [78.4, 80.6] | 80.8 [80.1, 81.5] | 81.7 [80.4, 82.9] |
![Memory size sweep](figures/buffer_sweep.png)

![Forgetting curve of the first task](figures/forgetting_curves.png)

### 5. Real human label noise: CIFAR-10N

The noise above is synthetic. CIFAR-10N (Wei et al., 2022) re-labelled the CIFAR-10 training set with human annotators on Amazon Mechanical Turk, so its mistakes are the ones people actually make rather than random flips. Split CIFAR-10: five tasks of two classes, each task holding the images whose *annotated* label is in its pair, so a mislabelled image can belong to a class from another task. Test labels are CIFAR-10's own. A 4-layer CNN (0.6 M parameters), one pass, 1,000 stored images. The Seahorse settings are the ones tuned on MNIST validation data, used unchanged. DER++ and Seahorse + DER++ have 10 seeds, the rest 3.

| Labels (share wrong) | Fine-tuning | ER (reservoir) | DER++ | Seahorse | Seahorse + DER++ | Joint (upper bound) |
|---|---:|---:|---:|---:|---:|---:|
| Original labels (0%) | 14.4 [12.0, 16.8] | 34.2 [27.6, 40.8] | 44.4 [42.7, 46.0] | 41.3 [28.6, 54.0] | 44.6 [42.3, 47.0] | 49.4 [45.0, 53.8] |
| Aggregate (3 annotators) (9%) | 15.5 [14.4, 16.6] | 35.9 [27.4, 44.3] | 40.3 [37.2, 43.5] | 37.9 [30.8, 44.9] | 42.6 [40.0, 45.2] | 49.3 [43.8, 54.7] |
| One annotator (17%) | 13.1 [6.2, 20.0] | 31.3 [23.7, 38.9] | 37.5 [33.7, 41.2] | 33.6 [32.0, 35.3] | 41.2 [39.8, 42.5] | 47.1 [44.4, 49.8] |
| Worst of 3 annotators (40%) | 10.8 [7.2, 14.4] | 29.0 [11.7, 46.4] | 31.4 [29.3, 33.4] | 29.3 [21.0, 37.7] | 35.1 [32.6, 37.7] | 42.6 [34.3, 50.8] |

| Labels | Seahorse + DER++ minus DER++ (pts) | Seahorse minus ER (pts) |
|---|---:|---:|
| Original labels (0%) | +0.2 (p=0.848, better on 7/10 seeds) | +7.1 (p=0.047) |
| Aggregate (3 annotators) (9%) | +2.3 (p=0.099, better on 7/10 seeds) | +2.0 (p=0.316) |
| One annotator (17%) | +3.7 (p=0.048, better on 7/10 seeds) | +2.4 (p=0.384) |
| Worst of 3 annotators (40%) | +3.7 (p=0.012, better on 8/10 seeds) | +0.3 (p=0.943) |

![CIFAR-10N results](figures/cifar10n.png)

The pattern matches the MNIST study: the gain over DER++ appears as the share of wrong labels grows and disappears on the original labels. It is smaller than with synthetic noise. Single-pass training of a CNN on CIFAR-10 varies a lot from seed to seed, which is why 10 seeds were needed: with the first 5 seeds the gaps were 4.6 to 4.9 points but not significant (p = 0.07 to 0.09); the 5 added seeds brought them to 3.7 points with p = 0.048 and 0.012. Seahorse + DER++ also varies less across seeds than DER++ with 9% and 17% wrong labels, though not on the worst set. Reproduce with `make cifar10n` (about 3 hours on 4 CPU cores).

### 6. Why it helps: what the memory forgets

Every stored image carries a flag saying whether its label is wrong, used only for this analysis. Each time a memory is full and an image must go, we record why it went and whether it was mislabelled. Seahorse forgets an image in one of two ways: after three failed recalls in a row, or, when no image is failing, by removing the most consolidated image of the largest class.

| Stream | Method | Stream noise | Mislabelled in final memory | Share of forgetting triggered by failed recall | Mislabelled among those |
|---|---|---:|---:|---:|---:|
| MNIST, 10% flips | DER++ | 9.9% | 9.8% |  |  |
| MNIST, 10% flips | ER (reservoir) | 9.9% | 9.2% |  |  |
| MNIST, 10% flips | ER (balanced) | 9.9% | 9.0% |  |  |
| MNIST, 10% flips | Seahorse | 9.9% | 1.5% | 13% | 92% |
| MNIST, 10% flips | Seahorse + DER++ | 9.9% | 1.4% | 13% | 95% |
| MNIST, 30% flips | DER++ | 29.9% | 29.8% |  |  |
| MNIST, 30% flips | ER (reservoir) | 29.9% | 28.4% |  |  |
| MNIST, 30% flips | ER (balanced) | 29.9% | 30.3% |  |  |
| MNIST, 30% flips | Seahorse | 29.9% | 8.2% | 33% | 96% |
| MNIST, 30% flips | Seahorse + DER++ | 29.9% | 9.1% | 35% | 97% |
| CIFAR-10N, one annotator | DER++ | 17.2% | 16.1% |  |  |
| CIFAR-10N, one annotator | Seahorse + DER++ | 17.2% | 12.8% | 39% | 32% |
| CIFAR-10N, worst labels | DER++ | 39.9% | 40.0% |  |  |
| CIFAR-10N, worst labels | Seahorse + DER++ | 39.9% | 31.0% | 48% | 59% |

![What the memory forgets](figures/forgetting.png)

On MNIST the failed-recall rule is very precise: 92 to 97% of the images it removes are mislabelled, so the memory ends with 8 to 9% wrong labels at 30% noise, against about 30% for DER++ and reservoir replay. On CIFAR-10N the rule is much less precise (32% and 59% of its removals are mislabelled, against 17% and 40% in the stream), yet the final memory is still cleaner than DER++'s (12.8% against 16.1%, and 31.0% against 40.0%). Only a third to a half of all forgetting goes through the failed-recall rule; the rest removes consolidated images, which are mislabelled at roughly the memory's own, already lower, rate (about 5% on MNIST at 30% noise, 13% and 36% on the two CIFAR-10N sets). A plausible reading is that a CNN fits a believable human mistake more easily than a random flip, so such an image fails recall less often. Reproduce with `python scripts/forgetting_analysis.py`.

### 7. Ablations on CIFAR-10N, and what Seahorse costs

Each row switches off or swaps one mechanism of Seahorse + DER++, with everything else fixed, over seeds 0 to 4. Differences are paired against the full model.

| Variant | One annotator (17% wrong) | Worst labels (40% wrong) |
|---|---:|---:|
| Full model (Seahorse + DER++) | 41.7 [39.3, 44.1] | 36.2 [34.2, 38.3] |
| without scheduled replay | 40.4 [37.9, 42.9], -1.3 (p=0.332) | 34.6 [30.0, 39.1], -1.7 (p=0.427) |
| without reinforcement | 38.0 [35.9, 40.1], -3.7 (p=0.032) | 29.9 [24.7, 35.1], -6.4 (p=0.025) |
| without controlled forgetting | 37.0 [34.0, 40.0], -4.7 (p=0.004) | 31.7 [28.8, 34.6], -4.6 (p=0.014) |
| forget weakest traces only | 41.4 [40.2, 42.5], -0.3 (p=0.767) | 35.4 [31.8, 39.0], -0.9 (p=0.469) |
| forget consolidated traces only | 31.3 [29.4, 33.3], -10.3 (p<0.001) | 25.6 [21.4, 29.8], -10.6 (p<0.001) |
| DER++ (no Seahorse memory) | 36.7 [29.0, 44.5], -4.9 (p=0.091) | 31.7 [26.8, 36.6], -4.6 (p=0.070) |

Strengthening recalled memories and forgetting failing ones both matter on real human noise: removing either costs 4 to 6 points. The replay schedule does not (1 to 2 points, not significant), which matches the MNIST result. Forgetting only the weakest traces does about as well as the full rule here, unlike on clean MNIST, where it hurt. Forgetting only the most consolidated traces is the worst choice by 10 points, presumably because, as on MNIST, it throws away the images the network has learned best and keeps the mislabelled ones.

| Benchmark | DER++ time per run | Seahorse + DER++ time per run | Extra time | ER | Seahorse |
|---|---:|---:|---:|---:|---:|
| Split MNIST (MLP) | 5.6 s | 6.4 s | +16% | 4.0 s | 4.6 s |
| CIFAR-10N (CNN) | 344.7 s | 345.6 s | +0% | 236.0 s | 245.4 s |

Extra memory: 24 bytes per stored image (stability, last review, review count), 0.8% of an MNIST image and 0.20% of a CIFAR image as stored (float32). No extra forward or backward passes: the recall test reuses the replay forward pass.

### 8. Sensitivity to Seahorse's own settings

Seahorse + DER++ on split MNIST, 5 seeds, changing one setting at a time around the tuned values.

| Setting | Value | Clean split MNIST | 30% label noise |
|---|---:|---:|---:|
| grow | 1.25 | 90.9 [89.9, 91.9] | 89.0 [87.0, 90.9] |
| grow | 1.5 | 91.3 [90.3, 92.2] | 89.1 [87.1, 91.0] |
| grow | 2.0 (tuned) | 90.9 [89.8, 91.9] | 89.6 [87.5, 91.6] |
| grow | 3.0 | 90.9 [90.1, 91.6] | 89.6 [88.7, 90.6] |
| grow | 4.0 | 91.2 [90.0, 92.4] | 89.3 [88.6, 90.1] |
| eps | 0.1 | 90.9 [90.3, 91.6] | 86.7 [84.9, 88.6] |
| eps | 0.3 | 90.5 [89.6, 91.4] | 87.1 [85.9, 88.4] |
| eps | 1.0 (tuned) | 90.9 [89.8, 91.9] | 89.6 [87.5, 91.6] |
| eps | 3.0 | 90.8 [89.5, 92.0] | 89.4 [88.7, 90.1] |
| fail_streak | 1 | 90.9 [90.4, 91.4] | 87.1 [83.7, 90.5] |
| fail_streak | 2 | 91.2 [90.4, 92.0] | 89.0 [87.9, 90.0] |
| fail_streak | 3 (tuned) | 90.9 [89.8, 91.9] | 89.6 [87.5, 91.6] |
| fail_streak | 4 | 90.8 [90.1, 91.5] | 89.1 [87.9, 90.3] |
| fail_streak | 5 | 90.8 [90.1, 91.5] | 89.1 [87.9, 90.3] |
| lapse | 0.25 | 90.8 [90.4, 91.2] | 88.9 [88.0, 89.8] |
| lapse | 0.5 (tuned) | 90.9 [89.8, 91.9] | 89.6 [87.5, 91.6] |
| lapse | 0.75 | 90.6 [89.0, 92.1] | 88.8 [87.3, 90.3] |
| buffer | 200 | 87.4 [86.4, 88.4] | 79.9 [75.8, 84.0] |
| buffer | 500 (tuned) | 90.9 [89.8, 91.9] | 89.6 [87.5, 91.6] |
| buffer | 1000 | 91.9 [91.0, 92.8] | 91.4 [90.4, 92.4] |

![Sensitivity to settings](figures/sensitivity.png)

On clean data no setting matters by more than a point, except the memory size. Under 30% noise the results stay within about a point of the tuned value for growth from 1.25 to 4, for a stability cut from 0.25 to 0.75 and for forgetting after 2 to 5 failed recalls. Two settings matter: forgetting after a single failed recall costs 2.5 points, presumably because it also throws away correct but hard images, and a sharp replay schedule (a floor of 0.1 or 0.3) costs about 3 points.

This sweep found a bug, now fixed. A trace's stability never drops below 1, but the failing threshold, the starting stability times the cut to the power of the number of failures, could. With a small memory (200 images) or a long failure count (4 or 5), the threshold fell below 1 and the forgetting rule silently switched off: accuracy under 30% noise dropped to 53 to 60%. The threshold is now capped at 1, which changes nothing for the settings used in every other result here (the threshold there is 1.95 on MNIST and 3.9 on CIFAR). The memory-size sweep in section 4 was rerun with the fix; only the Seahorse rows at 200 images changed, by 0.8 points or less.

### 9. Harder streams: confusable classes and classes that come back

Two kinds of stream closer to practice, 5 seeds each, settings unchanged.

- **Class-dependent noise.** Wrong labels go to a similar class rather than a random one: on Fashion-MNIST, T-shirt and shirt, pullover and coat, sneaker and ankle boot are swapped; on MNIST, 2 becomes 7, 7 becomes 1, 3 becomes 8, and 5 and 6 swap. Tasks are formed by the given label, as on CIFAR-10N.
- **Recurring classes.** 20 tasks of two classes, drawn on a fixed schedule so that every class comes back several times, scored on the full test set.

| Stream | Fine-tuning | ER (reservoir) | ER (balanced) | DER++ | Seahorse | Seahorse + DER++ | Seahorse+DER++ minus DER++ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fashion, similar classes confused (30%) | 19.9 | 64.4 | 64.2 | 68.1 | 68.6 | 68.5 | +0.4 (p=0.936) |
| Fashion, similar classes confused (45%) | 19.9 | 60.5 | 61.8 | 62.6 | 63.5 | 61.0 | -1.6 (p=0.530) |
| MNIST, similar digits confused (30%) | 19.5 | 72.7 | 71.7 | 73.9 | 74.5 | 79.8 | +5.9 (p<0.001) |
| MNIST, 20 tasks, classes recur (clean) | 23.9 | 90.6 | 89.8 | 92.0 | 90.7 | 92.2 | +0.2 (p=0.630) |
| MNIST, 20 tasks, classes recur (30% noise) | 15.2 | 72.2 | 73.4 | 77.8 | 83.2 | 89.1 | +11.3 (p<0.001) |
| Fashion, 20 tasks, classes recur (clean) | 23.4 | 76.4 | 77.5 | 78.7 | 77.3 | 78.2 | -0.4 (p=0.749) |
| Fashion, 20 tasks, classes recur (30% noise) | 19.7 | 65.5 | 67.3 | 70.6 | 73.5 | 77.8 | +7.3 (p=0.018) |

On streams where classes come back, the gain under noise is larger than on the standard split (11.3 points on MNIST, 7.3 on Fashion-MNIST), and on clean recurring streams Seahorse ties DER++ as before. Confusable-class noise is the hardest case. On MNIST the gain survives (5.9 points), but on Fashion-MNIST, where the confused pairs really do look alike, there is none: a shirt labelled as a T-shirt is easy for the network to fit, so it presumably rarely fails recall and the forgetting rule does not pick it out. This matches the smaller gain on CIFAR-10N and is the method's main limitation.

### 10. Against noise-robust buffer purification (SPR and CNLL style)

SPR (Kim et al., 2021) and CNLL (Karim et al., 2022) are continual learning methods built for noisy labels. Both clean the stored set: SPR keeps the images most central to their class in feature space, and CNLL keeps the images with the smallest loss. Both also add a heavy self-supervised or semi-supervised training stage that is out of reach on a CPU. So these are the purification rules alone, run on top of DER++ with the same network, memory size and training budget, re-scoring the memory every 50 steps. This tests the selection rules, not the full published methods.

Final accuracy (%), mean of 5 seeds. In brackets, the share of mislabelled images in the final memory (for DER++ and Seahorse + DER++ on CIFAR-10N, from seeds 0 to 2 of the forgetting analysis).

| Stream | DER++ | SPR-style purification | CNLL-style purification | Seahorse + DER++ | Seahorse minus best purifier |
|---|---:|---:|---:|---:|---:|
| MNIST, 30% flips | 77.3 (30%) | 79.0 (10%) | 82.2 (6%) | 89.6 (9%) | +7.3 (p<0.001) |
| Fashion, similar classes (30%) | 68.1 (17%) | 65.8 (10%) | 65.5 (9%) | 68.5 (14%) | +2.7 (p=0.596) |
| CIFAR-10N, one annotator | 36.7 (16%) | 40.7 (9%) | 39.5 (7%) | 41.7 (13%) | +1.0 (p=0.413) |
| CIFAR-10N, worst labels | 31.7 (40%) | 32.6 (30%) | 34.1 (24%) | 36.2 (31%) | +2.1 (p=0.332) |

Seahorse + DER++ has the highest mean accuracy on all four streams, but beats the better purifier significantly only on MNIST (7.3 points). On CIFAR-10N it is 1.0 and 2.1 points ahead, which is not significant with 5 seeds. On CIFAR-10N the purifiers end with cleaner memories than Seahorse (7 to 9% mislabelled against 13% with one annotator's labels, 24 to 30% against 31% on the worst labels), yet score lower. A plausible reason is that removing every image that looks unusual or has a high loss also removes correct but hard images, which Seahorse keeps as long as they are eventually recalled. On Fashion-MNIST with confusable classes, both purifiers do worse than plain DER++.

### 11. A second real human-noise dataset: CIFAR-100N

CIFAR-100N (Wei et al., 2022) gives one human label per CIFAR-100 training image, about 40% of them wrong. Split CIFAR-100 into 10 tasks of 10 classes, small CNN, memory of 2,000 images, one pass, 5 seeds, settings unchanged.

Final accuracy (%), mean [95% CI] over 5 seeds.

| Labels | Seahorse + DER++ | DER++ | Seahorse | ER (reservoir) | Fine-tuning | Joint (one pass) |
|---|---:|---:|---:|---:|---:|---:|
| CIFAR-100N human labels | 10.5 [8.7, 12.3] | 10.3 [8.9, 11.7] | 7.8 [4.2, 11.5] | 8.4 [6.1, 10.6] | 1.6 [0.8, 2.3] | 10.2 [8.5, 12.0] |
| Original labels | 13.0 [11.5, 14.4] | 12.2 [10.3, 14.1] | 10.8 [8.5, 13.2] | 9.9 [8.6, 11.2] | 1.3 [0.5, 2.0] | 11.7 [10.2, 13.2] |

There is no gain here: Seahorse + DER++ is 0.2 points above DER++ on the human labels (p = 0.31) and 0.8 above on the original labels (p = 0.23). Its memory ends a little cleaner (35% mislabelled against 40% for DER++), but that does not show in accuracy. The more telling number is the level: every method, joint training included, stays between 10 and 13%. A small CNN seeing each image once cannot learn 100 classes well, so it fails to recall correct and wrong images alike, and failed recall no longer separates them. This benchmark is too hard for this network and budget to say much either way; it needs a larger network and several passes, which is beyond a CPU run.

### 12. The standard backbone: reduced ResNet-18 on CIFAR-10N

The CIFAR results above use a small 4-layer CNN. Most continual learning papers use the reduced ResNet-18 of Lopez-Paz and Ranzato (2017), 1.1 M parameters. Same streams, memory of 1,000 images, one pass, settings unchanged, 5 seeds.

| Labels (share wrong) | DER++ | Seahorse + DER++ | Seahorse + DER++ minus DER++ |
|---|---:|---:|---:|
| Original labels (0%) | 47.2 [45.3, 49.2] | 42.7 [40.3, 45.1] | -4.5 (p=0.017, better on 0/5 seeds) |
| One annotator (17%) | 34.5 [30.8, 38.3] | 32.7 [27.1, 38.3] | -1.9 (p=0.303, better on 2/5 seeds) |
| Worst of 3 annotators (40%) | 27.8 [26.9, 28.8] | 26.6 [20.6, 32.7] | -1.2 (p=0.639, better on 3/5 seeds) |

| Labels | Mislabelled in final memory, DER++ | Mislabelled in final memory, Seahorse + DER++ | Seahorse forgetting by failed recall | Mislabelled among those |
|---|---:|---:|---:|---:|
| One annotator (17%) | 16.3% | 21.4% | 8% | 59% |
| Worst of 3 annotators (40%) | 40.3% | 44.8% | 12% | 77% |

With this network Seahorse does not help. It is 4.5 points below DER++ on the original labels, on all 5 seeds, and 1 to 2 points below on the two noisy label sets, which is not significant. Its memory also ends with more wrong labels than DER++'s, not fewer.

The memory records show why. The failed-recall rule still picks out wrong labels (59% and 77% of what it removes are mislabelled), but it now accounts for only 8 to 12% of all forgetting, against 39 to 48% with the CNN. A larger network recalls almost every stored image after a few reviews, presumably including the mislabelled ones it has memorised, so few images fail three times in a row. Nearly all forgetting then goes through the fallback, which removes the most consolidated image of the largest class. With this network that is mostly a correctly labelled image it has already learned, so the memory loses clean images and keeps a larger share of wrong ones. On the original labels the same fallback throws away images of the earliest tasks that still need replay: accuracy on the first task ends at 20.7% against 36.3% for DER++.

The settings were tuned on MNIST with a small MLP and not retuned here. A failure rule or fallback suited to a network that memorises quickly might change this, but as it stands the gain does not carry over to the standard backbone. Reproduce with `python scripts/run_resnet.py` (about 3 hours on 4 cores).

## Limitations and where it breaks

- **It does not carry over to a larger network.** With the reduced ResNet-18 most stored images, wrong ones included, pass recall, so Seahorse forgets mostly through its fallback rule, which removes well-learned correct images (section 12). This is the most serious limitation found so far.
- **No gain on clean data.** On every clean benchmark the hippocampal memory ties the matched baseline. Its value is robustness to a noisy stream, not higher accuracy in general.
- **Small benchmarks.** MNIST-scale data, CIFAR-10 and CIFAR-100 with small networks and one pass, chosen so that everything runs on a laptop CPU. On CIFAR-10N the gain over DER++ is significant on the worst label set with 10 seeds and borderline with one annotator's labels. With the standard reduced ResNet-18 the gain disappears and Seahorse is 4.5 points below DER++ on clean labels (section 12). On CIFAR-100N there is no gain, but there every method stays between 10 and 13%, too low to test the idea (section 11); several passes and a larger network would be needed.
- **Structured noise is harder.** When wrong labels go to a similar-looking class, a mislabelled image is easy to fit and rarely fails recall. On Fashion-MNIST with confusable pairs swapped there is no gain over DER++ (section 9), and on CIFAR-10N the gain is smaller than with random flips; the forgetting rule picks out 32 to 59% mislabelled images there, against 92 to 97% on MNIST (section 6).
- **Purpose-built noisy-stream methods only in part.** SPR and CNLL are compared through their buffer purification rules on top of DER++ (section 10), without their self-supervised and semi-supervised training stages. The full methods may do better than the versions run here.
- **Online EWC was tuned on clean split MNIST** and becomes unstable on the noisy stream (9.4%). It does not change any conclusion, since EWC fails in the class-incremental setting anyway.
- **The schedule was tuned to near-uniform.** Validation preferred a large uniform floor in the replay schedule, which explains why it hardly differs from uniform replay ([`figures/replay_share.png`](figures/replay_share.png)). Sharper schedules scored lower on validation.
- **A biological analogy, not a model of the hippocampus.** Stability, recall tests and forgetting rules are inspired by memory research; nothing here is fitted to neural or behavioural data.

## Reproduce

```bash
pip install -r requirements.txt   # or the exact versions in requirements-lock.txt
make test       # 22 unit tests (one needs the CIFAR data), ~15 s
make synthetic  # 1-minute end-to-end dry run on synthetic images, no download
make data       # MNIST + Fashion-MNIST, ~41 MB, checksummed
make tune       # settings picked on validation data (~4 min on 4 CPU cores)
make run        # all experiments (~35 min on 4 CPU cores)
make diagnose summary figures
make cifar10n    # real human label noise on CIFAR-10N (~3 h on 4 cores, downloads CIFAR-10 and CIFAR-100 with their human labels, about 330 MB)
make studies     # follow-up studies: forgetting analysis, CIFAR-10N ablations and cost, sensitivity, harder streams (~2 h)
make robustness  # SPR and CNLL purification rules, CIFAR-100N, reduced ResNet-18 (~6 h on 4 cores)
make paper       # research note PDF (needs pandoc and LaTeX)
```

Two shortcuts. `make tables` rebuilds every table and figure from the saved results in `results/raw`, with no training, in a few minutes. `make reproduce` runs everything above from scratch, then the tables, figures and research note (about 12 hours on 4 CPU cores).

Set `SEAHORSE_DATA` to keep the data elsewhere and `SEAHORSE_WORKERS` to change the number of parallel runs. Raw per-run results (accuracy matrices, forgetting curves, memory contents) are in [`results/raw`](results/raw).

## Repository layout

```
src/seahorse/
  memory.py      the hippocampus: stability, recall-driven reinforcement, scheduling, forgetting rules
  methods.py     fine-tuning, online EWC, ER, DER++, the hippocampal learners and their ablations
  models.py      the neocortex: MLP, row-by-row LSTM, a small CNN and the reduced ResNet-18
  data.py        MNIST / Fashion-MNIST / CIFAR-10N / CIFAR-100N readers and the benchmarks
  train.py       one pass over a task stream, accuracy matrix and forgetting curve
  evaluation.py  average accuracy, forgetting, backward transfer, intervals and paired tests
scripts/         download, tune, run, diagnose, summarise, plot
results/         tables (CSV + Markdown), key numbers, tuning grid, raw runs
paper/           short research note (Markdown and PDF)
notebooks/       Colab demo
```

## Research note

A seven-page write-up with the method, every result including the ones where Seahorse fails, and the discussion is in [`paper/research_note.pdf`](paper/research_note.pdf) ([Markdown](paper/research_note.md)).

## References

- Aljundi, R. et al. (2019a). Online continual learning with maximally interfered retrieval. NeurIPS.
- Aljundi, R., Lin, M., Goujaud, B. and Bengio, Y. (2019b). Gradient based sample selection for online continual learning. NeurIPS.
- Amiri, H., Miller, T. and Savova, G. (2017). Repeat before forgetting: spaced repetition for efficient and effective training of neural networks. EMNLP.
- Arani, E., Sarfraz, F. and Zonooz, B. (2022). Learning fast, learning slow: a general continual learning method based on complementary learning system. ICLR.
- Arpit, D. et al. (2017). A closer look at memorization in deep networks. ICML.
- Buzzega, P. et al. (2020). Dark experience for general continual learning: a strong, simple baseline. NeurIPS.
- Chaudhry, A. et al. (2018). Riemannian walk for incremental learning. ECCV.
- Chaudhry, A. et al. (2019). On tiny episodic memories in continual learning. arXiv:1902.10486.
- Ebbinghaus, H. (1885). Über das Gedächtnis.
- Krizhevsky, A. (2009). Learning multiple layers of features from tiny images. Technical report, University of Toronto.
- Feng, Y. et al. (2026). FOREVER: forgetting curve-inspired memory replay for language model continual learning. arXiv:2601.03938.
- Hayes, T. L. et al. (2020). REMIND your neural network to prevent catastrophic forgetting. ECCV.
- Karim, N. et al. (2022). CNLL: a semi-supervised approach for continual noisy label learning. CVPR Workshops.
- Kim, C. D., Jeong, J., Moon, S. and Kim, G. (2021). Continual learning on noisy data streams via self-purified replay. ICCV.
- Kirkpatrick, J. et al. (2017). Overcoming catastrophic forgetting in neural networks. PNAS.
- Kumaran, D., Hassabis, D. and McClelland, J. L. (2016). What learning systems do intelligent agents need? Trends in Cognitive Sciences.
- McClelland, J. L., McNaughton, B. L. and O'Reilly, R. C. (1995). Why there are complementary learning systems in the hippocampus and neocortex. Psychological Review.
- McCloskey, M. and Cohen, N. J. (1989). Catastrophic interference in connectionist networks. Psychology of Learning and Motivation.
- Rolnick, D. et al. (2019). Experience replay for continual learning. NeurIPS.
- Schwarz, J. et al. (2018). Progress & compress: a scalable framework for continual learning. ICML.
- Shin, H., Lee, J. K., Kim, J. and Kim, J. (2017). Continual learning with deep generative replay. NeurIPS.
- van de Ven, G. M., Siegelmann, H. T. and Tolias, A. S. (2020). Brain-inspired replay for continual learning with artificial neural networks. Nature Communications.
- Wei, J., Zhu, Z., Cheng, H., Liu, T., Niu, G. and Liu, Y. (2022). Learning with noisy labels revisited: a study using real-world human annotations. ICLR.
- Zhang, J. et al. (2024). CORE: mitigating catastrophic forgetting in continual learning through cognitive replay. arXiv:2402.01348.

## License

MIT. MNIST (LeCun, Cortes and Burges), Fashion-MNIST (Xiao, Rasul and Vollgraf, 2017, MIT license), CIFAR-10 (Krizhevsky, 2009) and the CIFAR-10N annotations (Wei et al., 2022) are downloaded from their public sources and not redistributed here.
