| Method | Final accuracy (%) | Forgetting (pts) | vs full model |
|---|---:|---:|---:|
| **Hippocampal replay (ours)** | 84.9 [83.4, 86.3] | 10.0 [6.5, 13.5] |  |
| without scheduled replay | 85.3 [82.7, 88.0] | 9.9 [7.2, 12.6] | +0.5 (p=0.589) |
| without reinforcement | 73.7 [68.6, 78.7] | 23.4 [17.5, 29.4] | -11.2 (p=0.001) |
| without controlled forgetting | 70.1 [64.6, 75.6] | 24.3 [21.5, 27.1] | -14.7 (p=0.001) |
| forget weakest traces only | 83.3 [79.0, 87.6] | 12.9 [10.6, 15.3] | -1.5 (p=0.245) |
| forget consolidated traces only | 54.2 [49.9, 58.5] | 32.6 [21.4, 43.8] | -30.7 (p=0.000) |
| ER (balanced) | 72.0 [70.1, 73.9] | 25.0 [18.1, 31.9] | -12.8 (p=0.000) |
