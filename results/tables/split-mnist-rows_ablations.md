| Method | Final accuracy (%) | Forgetting (pts) | vs full model |
|---|---:|---:|---:|
| **Hippocampal replay (ours)** | 89.3 [87.8, 90.8] | 10.8 [9.4, 12.3] |  |
| without scheduled replay | 89.6 [87.5, 91.6] | 10.2 [7.7, 12.6] | +0.3 (p=0.503) |
| without reinforcement | 89.5 [87.3, 91.7] | 10.5 [7.2, 13.8] | +0.3 (p=0.745) |
| without controlled forgetting | 88.2 [86.9, 89.4] | 12.3 [10.6, 14.0] | -1.1 (p=0.149) |
| forget weakest traces only | 84.3 [82.2, 86.4] | 17.4 [15.0, 19.8] | -5.0 (p=0.002) |
| forget consolidated traces only | 89.8 [89.0, 90.5] | 10.0 [9.1, 10.9] | +0.5 (p=0.190) |
| ER (balanced) | 88.7 [86.6, 90.7] | 11.1 [8.1, 14.2] | -0.6 (p=0.645) |
