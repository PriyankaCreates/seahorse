| Method | Final accuracy (%) | Forgetting (pts) | vs full model |
|---|---:|---:|---:|
| **Hippocampal replay (ours)** | 86.3 [84.6, 88.0] | 14.0 [12.4, 15.7] |  |
| without scheduled replay | 87.0 [85.4, 88.6] | 13.2 [11.5, 14.9] | +0.7 (p=0.298) |
| without reinforcement | 86.3 [84.8, 87.8] | 14.1 [12.1, 16.2] | +0.0 (p=0.992) |
| without controlled forgetting | 86.3 [85.1, 87.5] | 14.2 [12.9, 15.4] | -0.0 (p=0.979) |
| forget weakest traces only | 82.0 [78.8, 85.1] | 19.7 [16.7, 22.7] | -4.3 (p=0.008) |
| forget consolidated traces only | 87.0 [86.1, 88.0] | 13.0 [12.5, 13.5] | +0.7 (p=0.142) |
| ER (balanced) | 86.3 [84.3, 88.2] | 14.2 [11.9, 16.5] | -0.0 (p=0.961) |
