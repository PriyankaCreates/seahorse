| Method | Final accuracy (%) | Forgetting (pts) | vs full model |
|---|---:|---:|---:|
| **Hippocampal replay (ours)** | 86.5 [86.2, 86.9] | 4.6 [4.3, 4.9] |  |
| without scheduled replay | 86.6 [86.0, 87.2] | 4.3 [3.8, 4.8] | +0.1 (p=0.689) |
| without reinforcement | 86.4 [85.7, 87.1] | 4.5 [3.7, 5.3] | -0.1 (p=0.698) |
| without controlled forgetting | 86.5 [85.9, 87.1] | 4.5 [3.7, 5.3] | -0.0 (p=0.942) |
| forget weakest traces only | 85.0 [84.6, 85.3] | 5.6 [5.1, 6.2] | -1.6 (p=0.000) |
| forget consolidated traces only | 86.8 [86.1, 87.5] | 4.5 [3.7, 5.4] | +0.3 (p=0.353) |
| ER (balanced) | 85.7 [84.6, 86.8] | 5.3 [4.0, 6.5] | -0.8 (p=0.088) |
